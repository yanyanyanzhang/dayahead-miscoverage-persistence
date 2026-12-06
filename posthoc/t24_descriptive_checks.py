"""任务 24（v9.28 R114）：投稿前的描述性核对。只对已登记的方法重算与补报，不新增校准方法、组族或步长，
不含任何判定规则（见 docs/protocol_v9.28.md）。

(a) 带符号的状态组覆盖：全部基础预测（LEAR-QRA、DDNN、TFT、TFT 梯度路径消融、TCN、MLP；FR 只有 LEAR-QRA 与 TFT）
    上的非对称 ACI 与非对称滚动 CQR，按冻结参数重放；每组报告 PICP、带符号偏差、下漏、上漏，另报 ACI 截断次数。
    核对：TFT（及其他有 lu.npz 的骨干）与原运行逐元素一致；DDNN 与 bench_base 的 summary.csv 一致；
    LEAR-QRA 与 TFT 与测试期日志的带符号偏差（一位小数）一致。前两项不一致即中止；第三项只记录。
(b) 主骨干 TFT 上全部方法（原运行 + 只含小时项 + 共享截距 + 步长网格）的带符号状态组覆盖。
(c) 聚集效应量 Δ 的成对区间：块长 7、14、28 天；比较对含任务 23 的四项、共享截距 − 只含小时项、
    仅 G_D − 共享截距、规则组版 − 共享截距。块长 7 的四项须与任务 23 的 paired.csv 一致，否则中止。
(d) 逐小时的 Δ_h、等权平均，以及「各小时漏覆盖率不同」本身造成的合并偏差（各小时内独立时的期望值）。
(e) 状态项的代价：仅 G_D、规则组版、主配置、只含小时项（选参）、非对称 ACI 相对共享截距的
    IS、MPIW、G_D 最大偏差之差（7 天块成对区间）与日均 IS 的 DM 检验。
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import common as CM
from . import sets as ST
from . import t20_hour_only as T20
from . import t23_temporal_effect as T23

ALPHA = 0.10
SEED, N_BOOT = 0, 1000
BLOCKS = (7, 14, 28)
LOG_TOL_PP = 0.06                       # 日志里的 PICP 只有一位小数
REQUIRE_T23 = True                      # 单元测试中关闭
MAIN = T20.MAIN_ROW
SHARED = "oqt_shared"
BASES = {"DE": ("lear_qra", "ddnn_jsu", "tft_full", "tft_sg", "tcn_full", "mlp_full"),
         "ES": ("lear_qra", "ddnn_jsu", "tft_full", "tft_sg", "tcn_full", "mlp_full"),
         "FR": ("lear_qra", "tft_full"),
         "BE": ("lear_qra", "tft_full")}                  # v9.36 R137（只在任务 39 中使用）
HOURLY = ("aci_asym", "rolling_cqr_asym")
PAIRS = {"Q1": (MAIN, "aci_asym"), "Q2": (SHARED, MAIN),
         "hour_frozen": ("oqt_hour", MAIN), "hour_tuned": ("oqt_hour_tuned", MAIN),
         "shared_vs_hour_frozen": (SHARED, "oqt_hour"), "shared_vs_hour_tuned": (SHARED, "oqt_hour_tuned"),
         "gd_vs_shared": ("main[G_D]", SHARED), "rule_vs_shared": ("main[G_D+规则]", SHARED)}
T23_KEYS = ("Q1", "Q2", "hour_frozen", "hour_tuned")
COST_VS_SHARED = ("main[G_D]", "main[G_D+规则]", MAIN, "oqt_hour_tuned", "aci_asym")

# 测试期日志中的带符号偏差（百分点，组顺序同 exp1.CAL_AXES）。来源：test_run/*_exp1_scaled.log、
# *_deep_tft_full.log、*_deep_tft_sg.log、confirm_FR/exp1.log、confirm_FR/bench_deep.log 的「各组 PICP」表。
LOGGED = {
    ("DE", "lear_qra", "aci_asym"): (-2.7, -0.8, -3.9, 0.2, 2.2),
    ("DE", "lear_qra", "rolling_cqr_asym"): (-2.8, -1.5, -2.7, 0.5, 2.5),
    ("ES", "lear_qra", "aci_asym"): (-2.8, -0.6, -0.8, 0.7, 0.5),
    ("ES", "lear_qra", "rolling_cqr_asym"): (-3.2, -0.8, -0.6, 0.7, 0.6),
    ("FR", "lear_qra", "aci_asym"): (-3.0, 4.0, -1.6, 0.5, -0.5),
    ("FR", "lear_qra", "rolling_cqr_asym"): (-3.1, 3.8, -0.6, 0.8, -0.6),
    ("DE", "tft_full", "aci_asym"): (-2.2, -0.9, 0.8, -0.3, 0.3),
    ("ES", "tft_full", "aci_asym"): (0.9, -0.4, 1.5, 0.0, 0.1),
    ("FR", "tft_full", "aci_asym"): (-0.1, -0.7, 2.1, -0.3, -0.4),
    ("DE", "tft_sg", "aci_asym"): (-1.9, -0.8, 0.7, -0.4, 0.4),
    ("ES", "tft_sg", "aci_asym"): (0.0, 0.1, 0.2, -0.1, 0.1),
}


# ------------------------------------------------------------------ 纯函数
def group_rows(L, U, y, V, G, groups, alpha=ALPHA):
    """每组：n、PICP、带符号偏差（pp）、下漏 / 上漏 / 空集率（%）。集合语义，与任务 20、23 相同。"""
    Ls, Us, kind = ST.as_sets(L, U)
    ok = np.asarray(V, bool) & (kind != ST.NAN)
    cov = ST.covered(Ls, Us, y) & ok
    emp = ok & (kind == ST.EMPTY)
    with np.errstate(invalid="ignore"):
        below = ok & ~cov & ~emp & (y < Ls)
        above = ok & ~cov & ~emp & (y > Us)
    rows = []
    for g in groups:
        m = ok & np.asarray(G[g], bool)
        n = int(m.sum())
        if n == 0:
            continue
        p = cov[m].mean()
        rows.append({"group": g, "n": n, "picp": float(p), "dev_pp": float(100 * (p - (1 - alpha))),
                     "below_pct": float(100 * below[m].mean()), "above_pct": float(100 * above[m].mean()),
                     "empty_pct": float(100 * emp[m].mean())})
    return rows


def hour_transitions(miss, ok):
    """逐小时的转移计数：返回 (24, 4) 数组，列为 n00、n01、n10、n11（只计相邻两天都有效的转移）。"""
    m0, m1, both = miss[:-1], miss[1:], ok[:-1] & ok[1:]
    out = np.zeros((miss.shape[1], 4), dtype=np.int64)
    for j, (a, b) in enumerate(((False, False), (False, True), (True, False), (True, True))):
        out[:, j] = (both & (m0 == a) & (m1 == b)).sum(axis=0)
    return out


def _delta(n00, n01, n10, n11):
    p01 = n01 / (n00 + n01) if n00 + n01 > 0 else np.nan
    p11 = n11 / (n10 + n11) if n10 + n11 > 0 else np.nan
    return p11 - p01


def per_hour(miss, ok):
    """返回 (逐小时表, 汇总)。汇总含合并 Δ、Δ_h 的等权平均与中位数，以及小时间漏覆盖率差异造成的合并偏差：
    假设每个小时内各日独立、漏覆盖率等于该小时的经验漏覆盖率，按各小时的转移数算出的合并 Δ 的期望值。"""
    H = hour_transitions(miss, ok)
    rows, d_h = [], []
    exp = np.zeros(4)
    for h in range(H.shape[0]):
        n00, n01, n10, n11 = H[h]
        N = H[h].sum()
        if N == 0:
            continue
        r = (n01 + n11) / N                       # 该小时（转移终点日）的漏覆盖率
        d = _delta(n00, n01, n10, n11)
        d_h.append(d)
        rows.append({"hour": h, "n_trans": int(N), "miss_rate": float(r), "delta_h_pp": float(100 * d)})
        exp += N * np.array([(1 - r) ** 2, (1 - r) * r, r * (1 - r), r * r])
    pooled = _delta(*H.sum(axis=0))
    bias = _delta(*exp)
    d_h = np.array(d_h, float)
    summ = {"delta_pooled_pp": float(100 * pooled), "delta_h_mean_pp": float(100 * np.nanmean(d_h)),
            "delta_h_median_pp": float(100 * np.nanmedian(d_h)), "heterogeneity_bias_pp": float(100 * bias),
            "n_hours": int(np.isfinite(d_h).sum())}
    return pd.DataFrame(rows), summ


def day_table(L, U, y, V, G, groups, alpha=ALPHA):
    """逐日的分组覆盖计数与有限部分的 IS、宽度之和，供成对块 bootstrap 使用。"""
    Ls, Us, kind = ST.as_sets(L, U)
    ok = np.asarray(V, bool) & (kind != ST.NAN)
    cov = ST.covered(Ls, Us, y) & ok
    C = np.stack([(cov & G[g]).sum(axis=1) for g in groups], axis=1)
    N = np.stack([(ok & G[g]).sum(axis=1) for g in groups], axis=1)
    fin = ok & (kind == ST.FIN)
    with np.errstate(invalid="ignore"):
        isc = np.where(fin, ST.interval_score(Ls, Us, y, alpha), 0.0)
        wid = np.where(fin, Us - Ls, 0.0)
    return C, N, isc.sum(axis=1), wid.sum(axis=1), fin.sum(axis=1)


def day_stats(t, idx=None, alpha=ALPHA):
    C, N, IS, W, n = (x if idx is None else x[idx] for x in t)
    Ns = N.sum(axis=0)
    p = C.sum(axis=0)[Ns > 0] / Ns[Ns > 0]                     # 与 sets.evaluate 相同：空组不计入
    return {"gd_max_pp": float(100 * np.max(np.abs(p - (1 - alpha)))),
            "is": float(IS.sum() / max(n.sum(), 1)), "mpiw": float(W.sum() / max(n.sum(), 1))}


def paired_day(ta, tb, boots):
    """a − b 的点估计与 95% 百分位区间（同一组重抽样）。"""
    a0, b0 = day_stats(ta), day_stats(tb)
    bs = {k: [] for k in a0}
    for idx in boots:
        sa, sb = day_stats(ta, idx), day_stats(tb, idx)
        for k in bs:
            bs[k].append(sa[k] - sb[k])
    return {k: (a0[k] - b0[k], *np.quantile(bs[k], [0.025, 0.975])) for k in a0}


# ------------------------------------------------------------------ (a) 各基础预测上的小时型强基线
def _replay_hourly(mk, base):
    import exp1 as E1
    D0, D, s, ea, ee = CM.test_data(mk, base)
    chosen = T20._frozen(mk)
    LU, clip = {}, {}
    for m in HOURLY:
        L, U, info = E1.run_method(m, chosen[m], D, "scaled", s, ea)
        LU[m] = (L, U)
        clip[m] = info.get("clipped") if isinstance(info, dict) else None
    return D, ea, ee, LU, clip


def _check_against_lu(mk, base, LU, ea, ee, checks):
    try:
        run = CM.find_original(base, mk, None)
    except SystemExit:
        checks.append({"market": mk, "base": base, "check": "lu.npz（缺失）", "status": "无原运行 lu.npz，未逐元素核对"})
        return
    lu = CM.load_lu(run)
    for m, (L, U) in LU.items():
        if m not in lu["methods"]:
            continue
        i = lu["methods"].index(m)
        okL, dL = T20.same_intervals(L[ea:ee], lu["L"][i])
        okU, dU = T20.same_intervals(U[ea:ee], lu["U"][i])
        checks.append({"market": mk, "base": base, "method": m, "check": "lu.npz", "max_diff": max(dL, dU),
                       "status": "一致" if okL and okU else "不一致"})
        if not (okL and okU):
            raise SystemExit(f"{mk} {base} {m}：重放与原运行 lu.npz 不一致（最大差 {max(dL, dU):.2e}），按 R114 (a) 中止")


def _check_against_bench_base(mk, LU, D, ea, ee, checks):
    from . import t22_ddnn_pipeline as T22
    ok, rep = T22.reproduction(LU, D, ea, ee, os.path.join(T22.find_bench_base(mk), "summary.csv"))
    checks.append({"market": mk, "base": "ddnn_jsu", "check": "bench_base summary.csv",
                   "max_diff": float(rep["abs_diff"].max()), "status": "一致" if ok else "不一致"})
    if not ok:
        raise SystemExit(f"{mk} DDNN：重放与 bench_base 的 summary.csv 不一致，按 R114 (a) 中止")


def _check_against_log(mk, base, m, rows, checks):
    ref = LOGGED.get((mk, base, m))
    if ref is None:
        return
    import exp1 as E1
    got = {r["group"]: r["dev_pp"] for r in rows}
    diff = max(abs(got[g] - v) for g, v in zip(E1.CAL_AXES, ref))
    checks.append({"market": mk, "base": base, "method": m, "check": "测试期日志（一位小数）", "max_diff": diff,
                   "status": "一致" if diff <= LOG_TOL_PP else "不一致（只记录）"})


def signed_by_base(mk, rows, checks, clips):
    import exp1 as E1
    for base in BASES.get(mk, ()):
        try:
            D, ea, ee, LU, clip = _replay_hourly(mk, base)
        except (SystemExit, FileNotFoundError, KeyError, ValueError) as e:
            checks.append({"market": mk, "base": base, "check": "数据", "status": f"跳过：{e}"})
            print(f"  {mk} {base}：跳过（{e}）")
            continue
        if base == "ddnn_jsu":
            _check_against_bench_base(mk, LU, D, ea, ee, checks)
        elif base != "lear_qra":
            _check_against_lu(mk, base, LU, ea, ee, checks)
        y = D["y"][ea:ee]
        V = np.asarray(D["exists"][ea:ee], bool) & np.isfinite(y)
        G = {g: np.asarray(v[ea:ee], bool) for g, v in D["G"].items()}
        for m, (L, U) in LU.items():
            r = group_rows(L[ea:ee], U[ea:ee], y, V, G, E1.CAL_AXES)
            rows.extend({"market": mk, "base": base, "method": m, **x} for x in r)
            _check_against_log(mk, base, m, r, checks)
            clips.append({"market": mk, "base": base, "method": m, "aci_clipped": clip[m]})
        print(f"  {mk} {base}：完成")


# ------------------------------------------------------------------ (b)–(e) 主骨干 TFT
def _tft_intervals(mk, g_tuned):
    """与任务 23 相同的入口：原运行全部方法 + 只含小时项（冻结、选参、网格）+ 共享截距；先核对 main[G_D]。"""
    lu = CM.load_lu(CM.find_original("tft_full", mk, None))
    D0, D, s, ea, ee = CM.test_data(mk, "tft_full")
    days = np.asarray(pd.DatetimeIndex(D0["days"][ea:ee]).values, dtype="datetime64[D]")
    if not np.array_equal(days, np.asarray(lu["days"].values, dtype="datetime64[D]")):
        raise SystemExit(f"{mk}：lu.npz 的日期与测试期数据不一致")
    G = CM.groups_on(D0, lu["days"])
    y, V = lu["y"], lu["exists"] & np.isfinite(lu["y"])
    prm = T20._frozen(mk)["mgoqt_dual_asym"]
    L, U, _ = T20.main_gd(D, prm, s)
    i = lu["methods"].index("main[G_D]")
    okL, dL = T20.same_intervals(L[ea:ee], lu["L"][i])
    okU, dU = T20.same_intervals(U[ea:ee], lu["U"][i])
    print(f"  {mk} TFT 复现核对 main[G_D]：下界最大差 {dL:.2e}，上界 {dU:.2e}")
    if not (okL and okU):
        raise SystemExit(f"{mk}：重算的 main[G_D] 与原运行不一致，按 R114 中止")
    LU = {m: (lu["L"][j], lu["U"][j]) for j, m in enumerate(lu["methods"])}
    for name, g in [("oqt_hour", None), ("oqt_hour_tuned", g_tuned)] + [(f"oqt_hour[γ={g}]", g) for g in T20.GRID]:
        Lh, Uh, _ = T20.hour_only(D, prm, s, gamma_hour=g)
        LU[name] = (Lh[ea:ee], Uh[ea:ee])
    Ls_, Us_, _ = T23.shared_intercept(D, prm, s)
    LU[SHARED] = (Ls_[ea:ee], Us_[ea:ee])
    return LU, y, V, G, ee - ea


def _check_t23(mk, res7, checks):
    d = CM.latest_out("t23_temporal_effect")
    if d is None or not os.path.exists(os.path.join(d, "paired.csv")):
        if REQUIRE_T23:
            raise SystemExit("找不到任务 23 的 paired.csv：R114 (c) 要求先与其核对")
        checks.append({"market": mk, "check": "任务 23 paired.csv", "status": "未找到（测试）"})
        return
    ref = pd.read_csv(os.path.join(d, "paired.csv"), encoding="utf-8-sig")
    ref = ref[ref["market"] == mk].set_index("comparison")
    diff = 0.0
    for k in T23_KEYS:
        d0, lo, hi = res7[k]
        diff = max(diff, abs(100 * d0 - ref.loc[k, "delta_diff_pp"]), abs(100 * lo - ref.loc[k, "lo_pp"]),
                   abs(100 * hi - ref.loc[k, "hi_pp"]))
    ok = diff <= 1e-6
    checks.append({"market": mk, "check": "任务 23 paired.csv（块长 7）", "max_diff": diff,
                   "status": "一致" if ok else "不一致"})
    if not ok:
        raise SystemExit(f"{mk}：块长 7 的成对区间与任务 23 不一致（最大差 {diff:.2e} pp），按 R114 (c) 中止")


def tft_market(mk, g_tuned, out_rows, checks, n_boot=N_BOOT):
    import exp1 as E1
    LU, y, V, G, n_days = _tft_intervals(mk, g_tuned)
    groups = [g for g in E1.GD if g in G]
    signed, hours, hsum, trans, tables, daily, metr = [], [], [], {}, {}, {}, {}
    for name, (L, U) in LU.items():
        signed.extend({"market": mk, "method": name, **r}
                      for r in group_rows(L, U, y, V, G, ["全样本"] + list(E1.CAL_AXES)))
        miss, ok = T23.miss_matrix(L, U, y, V)
        trans[name] = T23.transitions(miss, ok)
        tab, summ = per_hour(miss, ok)
        hours.append(tab.assign(market=mk, method=name))
        hsum.append({"market": mk, "method": name, **summ})
        tables[name] = day_table(L, U, y, V, G, groups)
        r, daily[name] = T20.metrics(mk, "TFT", name, L, U, y, V, G)
        metr[name] = r
        own = day_stats(tables[name])["gd_max_pp"]
        if abs(own - r["wgce_gd_pp"]) > 1e-6:
            checks.append({"market": mk, "method": name, "check": "G_D 最大偏差（本任务 vs 任务 20 的 metrics）",
                           "max_diff": abs(own - r["wgce_gd_pp"]), "status": "不一致（只记录）"})
    # (c) 成对 Δ，三种块长
    paired, res7 = [], {}
    for b in BLOCKS:
        boots = E1.boot_sets(n_days, n_boot, b, seed=SEED)
        for key, (a, c) in PAIRS.items():
            if a not in trans or c not in trans:
                continue
            d0, lo, hi = T23.paired_ci(trans[a], trans[c], boots)
            if b == 7:
                res7[key] = (d0, lo, hi)
            paired.append({"market": mk, "block": b, "comparison": key, "a": a, "b": c,
                           "delta_diff_pp": 100 * d0, "lo_pp": 100 * lo, "hi_pp": 100 * hi})
    _check_t23(mk, res7, checks)
    # (e) 状态项的代价（块长 7）
    boots = E1.boot_sets(n_days, n_boot, 7, seed=SEED)
    cost = []
    for m in COST_VS_SHARED:
        if m not in tables:
            continue
        pdiff = paired_day(tables[m], tables[SHARED], boots)
        dm = T20.dm_row(mk, "TFT", m, SHARED, daily[m], daily[SHARED])
        row = {"market": mk, "a": m, "b": SHARED, "dm_stat": dm["dm_stat"], "dm_p": dm["p"]}
        for k, (d0, lo, hi) in pdiff.items():
            row.update({f"d_{k}": d0, f"d_{k}_lo": lo, f"d_{k}_hi": hi})
        row["d_delta_pp"] = 100 * (T23.clustering(trans[m])[0] - T23.clustering(trans[SHARED])[0])
        cost.append(row)
    out_rows["signed_tft"].extend(signed)
    out_rows["hours"].extend(hours)
    out_rows["hour_summary"].extend(hsum)
    out_rows["paired"].extend(paired)
    out_rows["cost"].extend(cost)


# ------------------------------------------------------------------ 主流程
def run(markets, out, n_boot=N_BOOT, **_):
    from . import t21_hour_tuned as T21
    checks, clips = [], []
    rows = {"signed_base": [], "signed_tft": [], "hours": [], "hour_summary": [], "paired": [], "cost": []}
    print("\n(a) 各基础预测上的小时型强基线：带符号的状态组覆盖")
    for mk in markets:
        signed_by_base(mk, rows["signed_base"], checks, clips)
    print("\n(b)–(e) 主骨干 TFT")
    sel = T21.select_all(markets)                                   # 与任务 21、23 相同：只用开发期数据
    for mk in markets:
        tft_market(mk, sel[mk]["gamma_hour"], rows, checks, n_boot=n_boot)
        print(f"  {mk} 完成")
    sb = pd.DataFrame(rows["signed_base"])
    st = pd.DataFrame(rows["signed_tft"])
    hrs = pd.concat(rows["hours"], ignore_index=True) if rows["hours"] else pd.DataFrame()
    hs = pd.DataFrame(rows["hour_summary"])
    pr = pd.DataFrame(rows["paired"])
    cs = pd.DataFrame(rows["cost"])
    for df, name in ((sb, "signed_state_by_base.csv"), (st, "signed_state_tft_methods.csv"),
                     (hrs, "per_hour_delta.csv"), (hs, "per_hour_summary.csv"), (pr, "paired_delta_blocks.csv"),
                     (cs, "cost_vs_shared.csv"), (pd.DataFrame(clips), "aci_clipping.csv"),
                     (pd.DataFrame(checks), "checks.csv")):
        CM.write_csv(df, out, name)
    _print_summary(sb, st, hs, pr, cs, pd.DataFrame(checks), pd.DataFrame(clips))
    bad = [c for c in checks if str(c.get("status", "")).startswith("不一致")]
    json.dump({"n_checks": len(checks), "logged_mismatches": bad, "selected_gamma_hour":
               {mk: sel[mk]["gamma_hour"] for mk in markets}},
              open(os.path.join(out, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=float)
    return {"n_checks": len(checks), "n_logged_mismatches": len(bad)}


def _print_summary(sb, st, hs, pr, cs, ck, cl):
    with pd.option_context("display.width", 230, "display.max_rows", 400, "display.float_format", "{:.2f}".format):
        if len(sb):
            print("\n(a) 小时型强基线的带符号偏差（pp）；每格为该组 PICP − 90%")
            print(sb.pivot_table(index=["market", "base", "method"], columns="group", values="dev_pp")
                  .to_string())
            print("\nACI 截断次数（含暖启动期）")
            print(cl.to_string(index=False))
        if len(st):
            keep = st["method"].isin(["aci_asym", "oqt_hour", "oqt_hour_tuned", SHARED, "main[G_D]", "main[G_D+规则]", MAIN])
            print("\n(b) TFT：带符号偏差（pp）")
            print(st[keep].pivot_table(index=["market", "method"], columns="group", values="dev_pp").to_string())
        if len(hs):
            print("\n(d) 逐小时 Δ 与小时间漏覆盖率差异造成的合并偏差（pp）")
            print(hs.to_string(index=False))
        if len(pr):
            print("\n(c) Δ(a) − Δ(b) 的成对区间（pp），块长 7 / 14 / 28")
            print(pr.to_string(index=False))
        if len(cs):
            print("\n(e) 相对共享截距的代价（a − 共享截距；7 天块区间；DM 为日均 IS）")
            cols = ["market", "a", "d_is", "d_is_lo", "d_is_hi", "dm_p", "d_mpiw", "d_mpiw_lo", "d_mpiw_hi",
                    "d_gd_max_pp", "d_gd_max_pp_lo", "d_gd_max_pp_hi", "d_delta_pp"]
            print(cs[cols].to_string(index=False))
        print("\n核对")
        print(ck.to_string(index=False))
