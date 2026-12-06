"""任务 20（v9.24 R110）：只含小时项的 OQT 消融。

oqt_hour = 主算法的引擎、分数、起点、暖启动与冻结 γ_hour，组族为空（只有 24 个小时系数）。
主设定：主骨干 TFT（DE、ES、FR），主算法与对照读取测试期原运行的 lu.npz；先重算 main[G_D] 与原运行逐元素核对。
次要设定：LEAR-QRA，按冻结参数重放主算法、非对称 ACI、非对称滚动 CQR 与 oqt_hour。
判定规则见 docs/protocol_v9.24.md R110；本模块的 verdict() 逐条实现，不含任何其他取舍。
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import common as CM
from . import sets as ST
from . import t13_descriptive as T13
from . import t16_holm as T16

ALPHA = 0.10
TOL = 1e-9
GRID = (0.02, 0.05, 0.1, 0.2, 0.5)
MAIN_ROW = "main[G_D+G_L]"
LEAR_METHODS = ("aci_asym", "rolling_cqr_asym")


# ------------------------------------------------------------------ 校准
def _frozen(market):
    import exp1 as E1
    fz = json.load(open(E1.freeze_path(market, "scaled"), encoding="utf-8"))
    return fz["chosen"]


def hour_only(D, prm, s, gamma_hour=None, alpha=ALPHA):
    """主算法引擎，组族为空。直接调用 calib，不经过 bench_deep.cal（它把空字典换成 G_D）。"""
    import calib as K
    import exp1 as E1
    p = dict(prm)
    gh = p.pop("gamma_hour", None)
    gg = p.pop("gamma_group", None)
    g = p.pop("gamma", None)
    gh = gamma_hour if gamma_hour is not None else (gh if gh is not None else g)
    gg = gg if gg is not None else gh                  # 组族为空时不起作用，只为满足引擎签名
    return K.calibrate("mgoqt_pooled", E1.make_score(D, "scaled", E1.MAIN), start=s, groups={},
                       gamma_hour=gh, gamma_group=gg, alpha=alpha, **p)


def main_gd(D, prm, s, alpha=ALPHA):
    """按同一入口重算 main[G_D]，供复现核对。"""
    import calib as K
    import exp1 as E1
    p = dict(prm)
    gh, gg = p.pop("gamma_hour"), p.pop("gamma_group")
    gd = {k: D["G"][k] for k in E1.CAL_AXES if k in D["G"]}
    return K.calibrate("mgoqt_pooled", E1.make_score(D, "scaled", E1.MAIN), start=s, groups=gd,
                       gamma_hour=gh, gamma_group=gg, alpha=alpha, **p)


def same_intervals(A, B, tol=TOL):
    """NaN 与 ±∞ 位置完全相同，有限端点最大绝对差 ≤ tol。返回 (是否一致, 最大差)。"""
    A, B = np.asarray(A, float), np.asarray(B, float)
    if A.shape != B.shape:
        return False, np.inf
    if not (np.array_equal(np.isnan(A), np.isnan(B)) and np.array_equal(np.isposinf(A), np.isposinf(B))
            and np.array_equal(np.isneginf(A), np.isneginf(B))):
        return False, np.inf
    f = np.isfinite(A)
    d = float(np.max(np.abs(A[f] - B[f]))) if f.any() else 0.0
    return d <= tol, d


# ------------------------------------------------------------------ 指标
def metrics(mk, setting, method, L, U, y, V, G):
    """返回 (一行指标, 逐日平均 IS)。口径与论文表 6、表 8 相同（集合语义；任务 13、16 的实现）。"""
    import exp1 as E1
    Ls, Us, kind = ST.as_sets(L, U)
    ST.assert_no_nan(kind, V, f"{mk} {setting} {method}")
    gd = [g for g in E1.GD if g in G]
    ge = [g for g in E1.GE if g in G]
    s, _ = ST.evaluate(Ls, Us, kind, y, V, ALPHA, G, gd, ge)
    t = T16.row(mk, setting, method, Ls, Us, kind, y, V, ALPHA)
    ok = V & (kind != ST.NAN)
    cov = ST.covered(Ls, Us, y) & ok
    axes = [g for g in E1.GD[1:] if g in G and (G[g] & V).any()]
    roll = {g: T13.rolling(cov, G[g] & ok, 90, 0.85)[0] for g in ["全样本"] + axes}
    mad = [roll[g].get("mean_abs_dev_pp", np.nan) for g in axes]
    row = {"market": mk, "setting": setting, "method": method,
           "picp": s["picp"], "mpiw": s["mpiw_finite"], "is": s["is_finite"],
           "wgce_joint_pp": s["wgce_joint"] * 100, "joint_mean_pp": s["joint_mean"] * 100,
           "wgce_hour_pp": s["wgce_hour"] * 100, "wgce_gd_pp": s["wgce_gd"] * 100, "wgce_ge_pp": s["wgce_ge"] * 100,
           "cc_raw": t["cc_raw"], "cc_holm": t["cc_holm"], "kupiec_raw": t["kupiec_raw"],
           "roll90_mad_all_pp": roll["全样本"].get("mean_abs_dev_pp", np.nan),
           "roll90_mad_gd_mean_pp": float(np.nanmean(mad)) if mad else np.nan,
           "roll90_mad_gd_max_pp": float(np.nanmax(mad)) if mad else np.nan,
           "roll90_min_all": roll["全样本"].get("min_cov", np.nan),
           "roll90_below85_all": roll["全样本"].get("share_below_thr", np.nan)}
    fin = ok & (kind == ST.FIN)
    with np.errstate(invalid="ignore"):
        isc = np.where(fin, ST.interval_score(Ls, Us, y, ALPHA), np.nan)
        daily = np.nanmean(isc, axis=1)
    return row, daily


def dm_row(mk, setting, a, b, da, db):
    import evalstats as ES
    stat, p, mean = ES.diebold_mariano(da, db, lag=7)
    return {"market": mk, "setting": setting, "a": a, "b": b, "dm_stat": stat, "p": p, "mean_daily_is_diff": mean}


# ------------------------------------------------------------------ 判定（R110 的解读规则，逐条实现）
def verdict(pairs):
    """pairs: {市场: {"main": 指标行, "hour": 指标行}}，只含主设定（TFT）。"""
    k = len(pairs)
    need = k // 2 + 1                                   # 「多数市场」：三个中至少两个
    q1, q2 = {}, {}
    for mk, r in pairs.items():
        q1[mk] = int(r["hour"]["cc_raw"] - r["main"]["cc_raw"])
        q2[mk] = {"d1_gd_pp": float(r["hour"]["wgce_gd_pp"] - r["main"]["wgce_gd_pp"]),
                  "d2_roll_pp": float(r["hour"]["roll90_mad_gd_mean_pp"] - r["main"]["roll90_mad_gd_mean_pp"])}
    big = sum(d >= 5 for d in q1.values())
    small = sum(d <= 2 for d in q1.values())
    v1 = "状态系数有实质贡献" if big >= need else ("主要来自逐小时分位跟踪" if small >= need else "混合")
    need_s = sum(v["d1_gd_pp"] >= 1.0 or v["d2_roll_pp"] >= 0.5 for v in q2.values())
    no_s = sum(v["d1_gd_pp"] < 0.5 and v["d2_roll_pp"] < 0.25 for v in q2.values())
    v2 = "状态覆盖需要状态系数" if need_s >= need else ("状态覆盖不依赖状态系数" if no_s >= need else "混合")
    return {"markets": list(pairs), "majority": need,
            "Q1_temporal": {"delta_cc": q1, "n_ge5": big, "n_le2": small, "verdict": v1},
            "Q2_state": {"per_market": q2, "n_needed": need_s, "n_not_needed": no_s, "verdict": v2}}


# ------------------------------------------------------------------ 主流程
def _tft(mk, rows, dms, grid_rows):
    lu = CM.load_lu(CM.find_original("tft_full", mk, None))
    D0, D, s, ea, ee = CM.test_data(mk, "tft_full")
    days = np.asarray(pd.DatetimeIndex(D0["days"][ea:ee]).values, dtype="datetime64[D]")
    if not np.array_equal(days, np.asarray(lu["days"].values, dtype="datetime64[D]")):
        raise SystemExit(f"{mk}：lu.npz 的日期与测试期数据不一致")
    G = CM.groups_on(D0, lu["days"])
    y, V = lu["y"], lu["exists"] & np.isfinite(lu["y"])
    prm = _frozen(mk)["mgoqt_dual_asym"]
    # (c) 复现核对
    L, U, _ = main_gd(D, prm, s)
    i = lu["methods"].index("main[G_D]")
    okL, dL = same_intervals(L[ea:ee], lu["L"][i])
    okU, dU = same_intervals(U[ea:ee], lu["U"][i])
    print(f"  {mk} TFT 复现核对 main[G_D]：下界最大差 {dL:.2e}，上界 {dU:.2e}")
    if not (okL and okU):
        raise SystemExit(f"{mk}：重算的 main[G_D] 与原运行不一致，按 R110 (c) 中止")
    daily = {}
    for j, m in enumerate(lu["methods"]):
        r, daily[m] = metrics(mk, "TFT", m, lu["L"][j], lu["U"][j], y, V, G)
        rows.append(r)
    L, U, _ = hour_only(D, prm, s)
    r, daily["oqt_hour"] = metrics(mk, "TFT", "oqt_hour", L[ea:ee], U[ea:ee], y, V, G)
    rows.append(r)
    for m in ("oqt_hour", "aci_asym"):
        dms.append(dm_row(mk, "TFT", MAIN_ROW, m, daily[MAIN_ROW], daily[m]))
    for gh in GRID:                                     # (e) 步长敏感性，描述性
        L, U, _ = hour_only(D, prm, s, gamma_hour=gh)
        r, _ = metrics(mk, "TFT", f"oqt_hour[γ={gh}]", L[ea:ee], U[ea:ee], y, V, G)
        grid_rows.append({**r, "gamma_hour": gh, "frozen": bool(np.isclose(gh, prm["gamma_hour"]))})


def _lear(mk, rows, dms):
    import exp1 as E1
    chosen = _frozen(mk)
    D0, D, s, ea, ee = CM.test_data(mk, "lear_qra")
    y = D["y"][ea:ee]
    V = D["G"]["全样本"][ea:ee] & np.isfinite(y)
    G = {g: m[ea:ee] for g, m in D["G"].items()}
    daily = {}
    for m in (E1.MAIN,) + LEAR_METHODS:
        L, U, _ = E1.run_method(m, chosen[m], D, "scaled", s, ea)
        name = MAIN_ROW.replace("+G_L", "") if m == E1.MAIN else m          # LEAR-QRA 上主算法只用 G_D
        r, daily[name] = metrics(mk, "LEAR-QRA", name, L[ea:ee], U[ea:ee], y, V, G)
        rows.append(r)
    L, U, _ = hour_only(D, chosen[E1.MAIN], s)
    r, daily["oqt_hour"] = metrics(mk, "LEAR-QRA", "oqt_hour", L[ea:ee], U[ea:ee], y, V, G)
    rows.append(r)
    dms.append(dm_row(mk, "LEAR-QRA", "main[G_D]", "oqt_hour", daily["main[G_D]"], daily["oqt_hour"]))


def run(markets, out, **_):
    rows, dms, grid_rows = [], [], []
    for mk in markets:
        _tft(mk, rows, dms, grid_rows)
        _lear(mk, rows, dms)
        print(f"  {mk} 完成")
    df, dm, gr = pd.DataFrame(rows), pd.DataFrame(dms), pd.DataFrame(grid_rows)
    CM.write_csv(df, out, "ablation_metrics.csv")
    CM.write_csv(dm, out, "dm_tests.csv")
    CM.write_csv(gr, out, "hour_step_grid.csv")
    tft = df[df["setting"] == "TFT"].set_index(["market", "method"])
    v = verdict({mk: {"main": tft.loc[(mk, MAIN_ROW)].to_dict(), "hour": tft.loc[(mk, "oqt_hour")].to_dict()}
                 for mk in markets})
    lear = df[df["setting"] == "LEAR-QRA"].set_index(["market", "method"])
    v["secondary_LEAR"] = verdict({mk: {"main": lear.loc[(mk, "main[G_D]")].to_dict(),
                                        "hour": lear.loc[(mk, "oqt_hour")].to_dict()} for mk in markets})
    json.dump(v, open(os.path.join(out, "verdict.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2,
              default=float)
    cols = ["market", "setting", "method", "cc_raw", "cc_holm", "wgce_joint_pp", "wgce_gd_pp", "wgce_ge_pp",
            "roll90_mad_gd_mean_pp", "mpiw", "is"]
    keep = df["method"].isin([MAIN_ROW, "main[G_D]", "oqt_hour", "aci_asym", "rolling_cqr_asym"])
    with pd.option_context("display.width", 220, "display.float_format", "{:.2f}".format):
        print("\n主算法、oqt_hour 与小时型对照（全部方法见 ablation_metrics.csv）")
        print(df.loc[keep, cols].to_string(index=False))
        print("\n日均 IS 的 Diebold–Mariano 检验（负的平均差表示 a 更好）")
        print(dm.to_string(index=False))
        print("\n步长敏感性（描述性，TFT）")
        print(gr[["market", "gamma_hour", "frozen", "cc_raw", "wgce_gd_pp", "roll90_mad_gd_mean_pp", "mpiw", "is"]]
              .to_string(index=False))
    print("\n判定（R110）：")
    print(json.dumps(v, ensure_ascii=False, indent=2, default=float))
    return {"verdict_Q1": v["Q1_temporal"]["verdict"], "verdict_Q2": v["Q2_state"]["verdict"]}
