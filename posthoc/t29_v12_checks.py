"""任务 29（v9.33 R119）：投稿前针对 v12 审查的补充计算。见 docs/protocol_v9.33.md。

(a) 嵌套结构：小时项 + 共享截距 + G_D 五组（oqt_nested），步长取 MG-OQT 冻结值，不选参。
(b) AgACI 型对照：逐小时、逐侧的 ACI 专家在线聚合（posthoc/agaci.py），不选参。
(c) 带符号状态覆盖：14 个组合 × {ACI、AgACI、只含小时项（选定步长）、共享截距、main[G_D]、嵌套}，
    另含有原运行 lu.npz 的骨干上原运行的全部方法；同时给出「五组最大偏差」与「全样本 + 五组最大偏差」两种口径。
    高波动组覆盖差（共享 − ACI、共享 − 只含小时项、嵌套 − ACI）的 7 天块自助区间，用于检验
    「共享反馈同时缩小状态欠覆盖」这一说法的推广性。
(d) 增益曲线：LEAR-QRA 与 TFT，校准开发期（2020-07 至 12）、测试期之前一年与测试期三个窗口；
    只含小时项的步长网格与共享截距的 γ_group 网格（γ_hour 取冻结值）；Δ、IS、MPIW 与日级增益
    γ_hour + 24·γ_group。只作描述。
(e) 滞后 1–7 天的 Δ_k 与分尾（下漏 / 上漏）的 Δ_k，核心方法，14 个组合。只作描述。

Δ 的转移计数与成对自助法与任务 23、28 完全相同（先在原序列上按「相邻两天都有效」计数，再按天块重抽）。
复现核对（不通过即中止）：TFT 上 ACI 与 main[G_D] 与原运行 lu.npz 逐元素一致；全部 14 个组合上 ACI、只含小时项（选定步长）、
共享截距、main[G_D] 的测试期 Δ 与任务 28 的 decomposition_all_bases.csv 相差 ≤ 1e−9 个百分点。
LEAR-QRA 校准开发期上只含小时项的 IS 与任务 21 选参日志比对，只记录。
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import agaci as AG
from . import common as CM
from . import sets as ST
from . import t20_hour_only as T20
from . import t21_hour_tuned as T21
from . import t23_temporal_effect as T23
from . import t24_descriptive_checks as T24
from . import t28_decomposition_checks as T28

ALPHA = T20.ALPHA
BLOCKS = (7, 14, 28)
N_BOOT, SEED = 1000, 0
TOL_PP = 1e-9
REQUIRE_T28 = True                                   # 单元测试中可关闭
ACI, HOUR, SHARED, GD = T28.ACI, T28.HOUR, T28.SHARED, T28.GD
NESTED, AGACI = "oqt_nested", "agaci"
CORE = (ACI, AGACI, HOUR, SHARED, GD, NESTED)
COMPARISONS = {"nested_vs_shared": (NESTED, SHARED), "nested_vs_gd": (NESTED, GD),
               "agaci_vs_aci": (AGACI, ACI), "agaci_vs_hour_tuned": (AGACI, HOUR),
               "agaci_vs_shared": (AGACI, SHARED)}
STATE_PAIRS = ((NESTED, GD), (NESTED, SHARED), (SHARED, ACI), (SHARED, HOUR),
               # 表 6 Panel B（相对共享截距），五组口径；main[G_D+G_L] 与规则组版只在有原运行 lu.npz 的骨干上
               ("main[G_D+G_L]", SHARED), ("main[G_D+规则]", SHARED), (GD, SHARED), (HOUR, SHARED), (ACI, SHARED))
HV = "高波动"
HV_PAIRS = ((SHARED, ACI), (SHARED, HOUR), (NESTED, ACI))
DM_PAIRS = ((NESTED, SHARED), (NESTED, GD), (AGACI, ACI), (AGACI, SHARED))
LAGS = tuple(range(1, 8))
GAIN_BASES = ("lear_qra", "tft_full")
SHARED_GRID = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1)
HV_SHORTFALL_PP = -1.5                               # (c) 的适用组合：ACI 在高波动组的偏差 ≤ −1.5 个百分点


# ------------------------------------------------------------------ 校准
def nested(D, prm, s, alpha=ALPHA):
    """小时项 + 全时段共享截距 + G_D 五组，同一引擎、冻结步长与暖启动。"""
    import calib as K
    import exp1 as E1
    p = dict(prm)
    gh, gg = p.pop("gamma_hour"), p.pop("gamma_group")
    groups = {"共享截距": np.asarray(D["G"]["全样本"], bool)}
    groups.update({k: D["G"][k] for k in E1.CAL_AXES if k in D["G"]})
    return K.calibrate("mgoqt_pooled", E1.make_score(D, "scaled", E1.MAIN), start=s, groups=groups,
                       gamma_hour=gh, gamma_group=gg, alpha=alpha, **p)


def intervals(mk, D, s, ea, sel_h):
    import exp1 as E1
    chosen = T20._frozen(mk)
    prm = chosen[E1.MAIN]
    LU = {ACI: E1.run_method(ACI, chosen[ACI], D, "scaled", s, ea)[:2],
          HOUR: T20.hour_only(D, prm, s, gamma_hour=sel_h)[:2],
          SHARED: T28.shared(D, prm, s)[:2],
          GD: T20.main_gd(D, prm, s)[:2],
          NESTED: nested(D, prm, s)[:2]}
    La, Ua, info = AG.agaci(D, chosen[ACI], s)
    LU[AGACI] = (La, Ua)
    return LU, info


# ------------------------------------------------------------------ 纯函数
def tail_miss(L, U, y, V):
    """返回 (任一侧漏覆盖, 下漏, 上漏, 有效)。集合语义；空集只计入「任一侧」。"""
    Ls, Us, kind = ST.as_sets(L, U)
    ok = np.asarray(V, bool) & (kind != ST.NAN)
    cov = ST.covered(Ls, Us, y) & ok
    emp = ok & (kind == ST.EMPTY)
    with np.errstate(invalid="ignore"):
        below = ok & ~cov & ~emp & (y < Ls)
        above = ok & ~cov & ~emp & (y > Us)
    return ok & ~cov, below, above, ok


def lag_delta(miss, ok, k):
    """同一交付小时、相隔 k 天的 Δ_k = P(漏 | k 天前漏) − P(漏 | k 天前未漏)；只计两天都有效的配对。"""
    if k >= miss.shape[0]:
        return np.nan, np.nan, np.nan
    a, b, both = miss[:-k], miss[k:], ok[:-k] & ok[k:]
    n10 = int((both & a & ~b).sum())
    n11 = int((both & a & b).sum())
    n00 = int((both & ~a & ~b).sum())
    n01 = int((both & ~a & b).sum())
    p11 = n11 / (n10 + n11) if n10 + n11 else np.nan
    p01 = n01 / (n00 + n01) if n00 + n01 else np.nan
    return p11 - p01, p01, p11


def hv_table(L, U, y, V, G):
    C, N, *_ = T24.day_table(L, U, y, V, G, [HV])
    return C[:, 0], N[:, 0]


def paired_cov(ta, tb, boots):
    """两种方法在同一组上的覆盖差（百分点）：点估计与 95% 百分位区间。"""
    def cov(t, idx=None):
        c, n = (t[0], t[1]) if idx is None else (t[0][idx], t[1][idx])
        return c.sum() / n.sum() if n.sum() else np.nan
    d0 = cov(ta) - cov(tb)
    ds = np.array([cov(ta, i) - cov(tb, i) for i in boots])
    ds = ds[np.isfinite(ds)]
    return 100 * d0, 100 * float(np.quantile(ds, 0.025)), 100 * float(np.quantile(ds, 0.975))


def gd_summary(signed):
    """signed：group_rows 的输出（含「全样本」）。返回五组最大偏差、全样本偏差与两者合并的最大值。"""
    import exp1 as E1
    five = [abs(r["dev_pp"]) for r in signed if r["group"] in E1.CAL_AXES]
    allr = [r["dev_pp"] for r in signed if r["group"] == "全样本"]
    g5 = max(five) if five else np.nan
    a = allr[0] if allr else np.nan
    return {"gd5_max_pp": g5, "all_slots_dev_pp": a,
            "gd_all_max_pp": np.nanmax([g5, abs(a)]) if np.isfinite(a) else g5,
            "overall_is_max": bool(np.isfinite(a) and abs(a) > g5)}


# ------------------------------------------------------------------ 一个组合的测试期评价
def evaluate_combo(mk, base, LU, D, ea, ee, extra=None, n_boot=N_BOOT):
    """LU 为未截断区间；extra 为原运行 lu.npz 中已截到测试期的区间（只进入带符号覆盖表）。"""
    import exp1 as E1
    y = D["y"][ea:ee]
    V = np.asarray(D["exists"][ea:ee], bool) & np.isfinite(y)
    G = {g: np.asarray(v[ea:ee], bool) for g, v in D["G"].items()}
    rows, signed, lags, trans, daily, tabs, hv = [], [], [], {}, {}, {}, {}
    for m, (L, U) in LU.items():
        L, U = L[ea:ee], U[ea:ee]
        anym, below, above, ok = tail_miss(L, U, y, V)
        trans[m] = T23.transitions(anym, ok)
        r, daily[m] = T20.metrics(mk, base, m, L, U, y, V, G)
        sg = T24.group_rows(L, U, y, V, G, ["全样本"] + list(E1.CAL_AXES))
        signed += [{"market": mk, "base": base, "method": m, "source": "replay", **x} for x in sg]
        rows.append({**r, "base": base, "source": "replay", **T28.user_metrics(anym, ok), **gd_summary(sg)})
        for k in LAGS:
            for tail, mm in (("any", anym), ("below", below), ("above", above)):
                d, p01, p11 = lag_delta(mm, ok, k)
                lags.append({"market": mk, "base": base, "method": m, "lag": k, "tail": tail,
                             "delta_pp": 100 * d, "p01_pct": 100 * p01, "p11_pct": 100 * p11,
                             "miss_rate_pct": 100 * float(mm.sum() / max(ok.sum(), 1))})
        tabs[m] = T24.day_table(L, U, y, V, G, list(E1.CAL_AXES))
        hv[m] = hv_table(L, U, y, V, G) if HV in G else None
    for m, (L, U) in (extra or {}).items():
        if m in LU:
            continue
        sg = T24.group_rows(L, U, y, V, G, ["全样本"] + list(E1.CAL_AXES))
        signed += [{"market": mk, "base": base, "method": m, "source": "lu.npz", **x} for x in sg]
        rows.append({"market": mk, "base": base, "method": m, "source": "lu.npz", **gd_summary(sg)})
        tabs[m] = T24.day_table(L, U, y, V, G, list(E1.CAL_AXES))
    n = ee - ea
    pairs, spairs = [], []
    for blk in BLOCKS:
        boots = E1.boot_sets(n, n_boot, blk, seed=SEED)
        for key, (a, b) in COMPARISONS.items():
            d, lo, hi = T23.paired_ci(trans[a], trans[b], boots)
            pairs.append({"market": mk, "base": base, "block": blk, "comparison": key, "a": a, "b": b,
                          "delta_diff_pp": 100 * d, "lo_pp": 100 * lo, "hi_pp": 100 * hi})
        if blk == 7:
            for a, b in STATE_PAIRS:
                if a not in tabs or b not in tabs:
                    continue
                pdiff = T24.paired_day(tabs[a], tabs[b], boots)
                spairs.append({"market": mk, "base": base, "a": a, "b": b, "metric": "gd5_max_pp",
                               "d": pdiff["gd_max_pp"][0], "lo": pdiff["gd_max_pp"][1], "hi": pdiff["gd_max_pp"][2]})
                for k in ("is", "mpiw"):
                    spairs.append({"market": mk, "base": base, "a": a, "b": b, "metric": k,
                                   "d": pdiff[k][0], "lo": pdiff[k][1], "hi": pdiff[k][2]})
            for a, b in HV_PAIRS:
                if hv[a] is not None:
                    d, lo, hi = paired_cov(hv[a], hv[b], boots)
                    spairs.append({"market": mk, "base": base, "a": a, "b": b, "metric": "hv_cov_pp",
                                   "d": d, "lo": lo, "hi": hi})
    dms = [T20.dm_row(mk, base, a, b, daily[a], daily[b]) for a, b in DM_PAIRS]
    return rows, signed, lags, pairs, spairs, dms


# ------------------------------------------------------------------ (d) 增益曲线
def gain_configs(prm):
    gh0 = prm["gamma_hour"]
    cfg = [("hour_only", g, 0.0) for g in T21.GRID_H]
    cfg += [("shared", gh0, g) for g in SHARED_GRID]
    return cfg


def gain_curve(mk, base, D0, D, s, ea, ee):
    """一次运行覆盖全部窗口（方法只用过去，窗口切片不改变结果）。"""
    import exp1 as E1
    prm = T20._frozen(mk)[E1.MAIN]
    b = D0["bounds"]
    windows = {"calib": b["calib"], "pretest": (b["calib"][0], b["warmup"][1]), "test": (ea, ee)}
    rows = []
    for struct, gh, gg in gain_configs(prm):
        if struct == "hour_only":
            L, U, _ = T20.hour_only(D, prm, s, gamma_hour=gh)
        else:
            L, U, _ = T28.shared(D, prm, s, gamma_hour=gh, gamma_group=gg)
        for period, (a, e) in windows.items():
            y = D["y"][a:e]
            V = np.asarray(D["exists"][a:e], bool) & np.isfinite(y)
            anym, _, _, ok = tail_miss(L[a:e], U[a:e], y, V)
            d, p01, p11 = T23.clustering(T23.transitions(anym, ok))
            Ls, Us, kind = ST.as_sets(L[a:e], U[a:e])
            fin = V & (kind == ST.FIN)
            with np.errstate(invalid="ignore"):
                isc = ST.interval_score(Ls, Us, y, ALPHA)[fin]
            rows.append({"market": mk, "base": base, "period": period, "structure": struct,
                         "gamma_hour": gh, "gamma_group": gg, "day_gain": gh + 24 * gg, "hour_gain": gh,
                         "frozen": bool(struct == "shared" and np.isclose(gg, prm["gamma_group"])),
                         "delta_pp": 100 * d, "p01_pct": 100 * p01, "p11_pct": 100 * p11,
                         "picp": float((~anym & ok).sum() / max(ok.sum(), 1)),
                         "is": float(isc.mean()) if isc.size else np.nan,
                         "mpiw": float((Us - Ls)[fin].mean()) if fin.any() else np.nan})
    df = pd.DataFrame(rows)
    df["is_rel_pct"] = df.groupby("period")["is"].transform(lambda x: 100 * (x / x.min() - 1))
    return df


def gain_figure(gc, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mks = list(dict.fromkeys(gc["market"]))
    fig, ax = plt.subplots(2, len(mks), figsize=(3.8 * len(mks), 6.2), squeeze=False)
    sty = {"hour_only": ("-o", "#2c7fb8", "Hour-only (hour step)"), "shared": ("-s", "#7b3294", "Shared intercept")}
    for j, mk in enumerate(mks):
        x = gc[gc["market"] == mk]
        for st, (ls, col, lab) in sty.items():
            t = x[(x["structure"] == st) & (x["base"] == "tft_full") & (x["period"] == "test")].sort_values("day_gain")
            ax[0, j].plot(t["day_gain"], t["delta_pp"], ls, color=col, ms=3, lw=1, label=lab)
            for per, base, dash in (("calib", "lear_qra", ":"), ("test", "tft_full", "-")):
                u = x[(x["structure"] == st) & (x["base"] == base) & (x["period"] == per)].sort_values("day_gain")
                ax[1, j].plot(u["day_gain"], u["is_rel_pct"], dash, color=col, marker=ls[-1], ms=3, lw=1,
                              label=f"{lab}: {'LEAR-QRA, Jul–Dec 2020' if per == 'calib' else 'TFT, test'}")
        ax[0, j].axhline(0, color="#999999", lw=0.6)
        ax[0, j].set_title(mk)
        for a in ax[:, j]:
            a.set_xscale("log")
            a.grid(alpha=0.3)
        ax[1, j].set_xlabel("Gain on the day-level error")
    ax[0, 0].set_ylabel("Clustering Δ, test, TFT (pp)")
    ax[1, 0].set_ylabel("Mean interval score above minimum (%)")
    ax[0, 0].legend(fontsize=6.5)
    ax[1, 0].legend(fontsize=6)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig_gain_curve.{ext}"), dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ 复现核对
def check_t28(mk, base, rows, t28, checks):
    if t28 is None:
        if REQUIRE_T28:
            raise SystemExit("找不到任务 28 的 decomposition_all_bases.csv：R119 要求先与其核对")
        checks.append({"market": mk, "base": base, "check": "任务 28 Δ", "status": "未找到（测试）"})
        return
    ref = t28[(t28["market"] == mk) & (t28["base"] == base) & (t28["period"] == "test")].set_index("method")
    got = {r["method"]: r for r in rows}
    for m in (ACI, HOUR, SHARED, GD):
        if m not in ref.index:
            raise SystemExit(f"{mk} {base}：任务 28 输出中缺少 {m}")
        dif = abs(got[m]["delta_pp"] - float(ref.loc[m, "delta_pp"]))
        checks.append({"market": mk, "base": base, "method": m, "check": "任务 28 Δ", "max_diff": dif,
                       "status": "一致" if dif <= TOL_PP else "不一致"})
        if dif > TOL_PP:
            raise SystemExit(f"{mk} {base} {m}：Δ 与任务 28 不一致（差 {dif:.2e} pp），按 R119 中止")


def check_tft_lu(mk, LU, ea, ee, checks):
    lu = CM.load_lu(CM.find_original("tft_full", mk, None))
    for m in (ACI, GD):
        i = lu["methods"].index(m)
        okL, dL = T20.same_intervals(LU[m][0][ea:ee], lu["L"][i])
        okU, dU = T20.same_intervals(LU[m][1][ea:ee], lu["U"][i])
        checks.append({"market": mk, "base": "tft_full", "method": m, "check": "lu.npz", "max_diff": max(dL, dU),
                       "status": "一致" if okL and okU else "不一致"})
        if not (okL and okU):
            raise SystemExit(f"{mk} TFT {m}：重算区间与原运行 lu.npz 不一致，按 R119 中止")
    return {m: (lu["L"][j], lu["U"][j]) for j, m in enumerate(lu["methods"])}


def original_lu(mk, base, ea, ee, D):
    """非 TFT 骨干若有原运行 lu.npz，读出全部方法（只进入带符号覆盖表）；日期须与测试期一致。"""
    try:
        lu = CM.load_lu(CM.find_original(base, mk, None))
    except (SystemExit, FileNotFoundError):
        return None
    days = np.asarray(pd.DatetimeIndex(D["days"][ea:ee]).values, dtype="datetime64[D]") if "days" in D else None
    if days is not None and not np.array_equal(days, np.asarray(lu["days"].values, dtype="datetime64[D]")):
        return None
    return {m: (lu["L"][j], lu["U"][j]) for j, m in enumerate(lu["methods"])}


def check_dev_is(gc, sel_h, checks):
    """LEAR-QRA 校准开发期上只含小时项的 IS 与任务 21 的选参日志比对（只记录）。"""
    for mk, sel in sel_h.items():
        if sel.get("copied_from"):
            continue
        x = gc[(gc["market"] == mk) & (gc["base"] == "lear_qra") & (gc["period"] == "calib")
               & (gc["structure"] == "hour_only")].set_index("gamma_hour")
        for r in sel.get("log", []):
            g = r["gamma_hour"]
            if g in x.index:
                d = abs(float(x.loc[g, "is"]) - r["is"])
                checks.append({"market": mk, "base": "lear_qra", "method": f"oqt_hour[γ={g}]",
                               "check": "任务 21 选参日志 IS（校准开发期）", "max_diff": d,
                               "status": "一致" if d <= 1e-9 * max(1.0, abs(r["is"])) else "不一致（只记录）"})


# ------------------------------------------------------------------ 报告规则（R119，写定于运行之前）
def verdict(pairs, spairs, rows, gc):
    p7 = pairs[pairs["block"] == 7]
    out = {}
    x = p7[p7["comparison"] == "nested_vs_shared"]
    n = len(x)
    lower, higher = int((x["hi_pp"] < 0).sum()), int((x["lo_pp"] > 0).sum())
    maj = n // 2 + 1
    if lower >= maj:
        w = "adding state terms to shared feedback further lowers persistence"
    elif higher >= maj:
        w = "adding state terms to shared feedback raises persistence"
    else:
        w = "no consistent change in persistence when state terms are added to shared feedback"
    r = pd.DataFrame(rows)
    nest = r[r["method"] == NESTED]
    n_bound = int((nest["gd5_max_pp"] <= 1.0).sum())
    comp_ok = (n - higher >= n - 2) and (n_bound >= len(nest) - 2)
    out["a_nested"] = {"n": n, "n_nested_lower": lower, "n_nested_higher": higher, "wording": w,
                       "n_nested_gd5_le_1pp": n_bound, "complementary_claim_allowed": bool(comp_ok)}
    a1 = p7[p7["comparison"] == "agaci_vs_aci"]
    a2 = p7[p7["comparison"] == "agaci_vs_shared"]
    na = len(a1)
    m1 = int((a1["hi_pp"] < 0).sum())
    s_not_worse = int((a2["lo_pp"] <= 0).sum())
    s_worse = int((a2["lo_pp"] > 0).sum())
    if m1 >= na // 2 + 1 and s_not_worse >= na // 2 + 1:
        w2 = "adaptive-step aggregation reduces persistence comparably to shared feedback: two routes"
    elif s_worse >= na // 2 + 1:
        w2 = "adaptive-step aggregation leaves persistence above shared feedback"
    else:
        w2 = "mixed: report by market and base forecaster"
    out["b_agaci"] = {"n": na, "n_agaci_below_aci": m1, "n_agaci_not_above_shared": s_not_worse,
                      "n_agaci_above_shared": s_worse, "wording": w2,
                      "count_agaci_among_external_comparators": True}
    sg = spairs[(spairs["metric"] == "hv_cov_pp") & (spairs["a"] == SHARED) & (spairs["b"] == ACI)]
    elig, hit = [], []
    for _, q in sg.iterrows():
        hvdev = q.get("aci_hv_dev_pp", np.nan)
        if np.isfinite(hvdev) and hvdev <= HV_SHORTFALL_PP:
            elig.append((q["market"], q["base"]))
            if q["lo"] > 0:
                hit.append((q["market"], q["base"]))
    keep = len(elig) > 0 and len(hit) * 3 >= 2 * len(elig)
    out["c_bridge"] = {"eligible": [f"{a}/{b}" for a, b in elig], "shared_closes_hv_gap": [f"{a}/{b}" for a, b in hit],
                       "general_claim_allowed": bool(keep),
                       "wording": ("pooled feedback also narrows the high-volatility shortfall" if keep else
                                   "restrict to the listed combinations; drop 'two views of the same errors'")}
    t = []
    for mk in sorted(set(gc["market"])):
        g = gc[(gc["market"] == mk) & (gc["structure"] == "hour_only")]
        dev = g[(g["base"] == "lear_qra") & (g["period"] == "calib")]
        tst = g[(g["base"] == "tft_full") & (g["period"] == "test")]
        if len(dev) and len(tst):
            gd_, gt_ = float(dev.loc[dev["is"].idxmin(), "gamma_hour"]), float(tst.loc[tst["is"].idxmin(), "gamma_hour"])
            mid = dev[(dev["gamma_hour"] >= 0.05) & (dev["gamma_hour"] <= 0.2)]
            t.append({"market": mk, "argmin_dev_lear": gd_, "argmin_test_tft": gt_, "test_faster": gt_ > gd_,
                      "dev_is_range_005_02_pct": float(100 * (mid["is"].max() / mid["is"].min() - 1)) if len(mid) else np.nan})
    nf = sum(v["test_faster"] for v in t)
    out["d_tuning"] = {"by_market": t, "n_markets_test_argmin_faster": nf,
                       "add_period_sentence": nf >= 2,
                       "flat_claim_allowed": bool(t) and all((v["dev_is_range_005_02_pct"] <= 1.0) for v in t
                                                             if np.isfinite(v["dev_is_range_005_02_pct"]))}
    return out


# ------------------------------------------------------------------ 主流程
def run(markets, out, n_boot=N_BOOT, **_):
    sel_h = T21.select_all(markets)
    json.dump(sel_h, open(os.path.join(out, "selection_hour_only.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2, default=float)
    d28 = CM.latest_out("t28_decomposition_checks")
    p28 = None if d28 is None else os.path.join(d28, "decomposition_all_bases.csv")
    t28 = pd.read_csv(p28, encoding="utf-8-sig") if p28 and os.path.exists(p28) else None
    rows, signed, lags, pairs, spairs, dms, gcs, checks, ag_info = [], [], [], [], [], [], [], [], []
    for mk in markets:
        for base in T24.BASES.get(mk, ()):
            try:
                D0, D, s, ea, ee = CM.test_data(mk, base)
            except (SystemExit, FileNotFoundError, KeyError, ValueError) as e:
                checks.append({"market": mk, "base": base, "check": "数据", "status": f"跳过：{e}"})
                print(f"  {mk} {base}：跳过（{e}）")
                continue
            LU, info = intervals(mk, D, s, ea, sel_h[mk]["gamma_hour"])
            ag_info.append({"market": mk, "base": base, **{k: v for k, v in info.items()}})
            extra = check_tft_lu(mk, LU, ea, ee, checks) if base == "tft_full" else original_lu(mk, base, ea, ee, D0)
            r, sg, lg, pr, sp, dm = evaluate_combo(mk, base, LU, D, ea, ee, extra, n_boot)
            check_t28(mk, base, r, t28, checks)
            aci_hv = next((x["dev_pp"] for x in sg if x["method"] == ACI and x["group"] == HV), np.nan)
            for q in sp:
                q["aci_hv_dev_pp"] = aci_hv
            rows += r
            signed += sg
            lags += lg
            pairs += pr
            spairs += sp
            dms += dm
            if base in GAIN_BASES:
                gcs.append(gain_curve(mk, base, D0, D, s, ea, ee))
            print(f"  {mk} {base}：完成")
    df, sgd, lgd, prd = pd.DataFrame(rows), pd.DataFrame(signed), pd.DataFrame(lags), pd.DataFrame(pairs)
    spd, dmd = pd.DataFrame(spairs), pd.DataFrame(dms)
    gc = pd.concat(gcs, ignore_index=True) if gcs else pd.DataFrame()
    if len(gc):
        check_dev_is(gc, sel_h, checks)
        gain_figure(gc, out)
    for x, name in ((df, "metrics_all_bases.csv"), (sgd, "signed_state_all.csv"), (lgd, "lag_tail_delta.csv"),
                    (prd, "paired_delta.csv"), (spd, "paired_state_is.csv"), (dmd, "dm_tests.csv"),
                    (gc, "gain_curve.csv"), (pd.DataFrame(checks), "checks.csv"),
                    (pd.DataFrame(ag_info), "agaci_info.csv")):
        CM.write_csv(x, out, name)
    v = verdict(prd, spd, rows, gc)
    json.dump(v, open(os.path.join(out, "verdict.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2,
              default=float)
    show = df[df["method"].isin(CORE)][["market", "base", "method", "delta_pp", "gd5_max_pp", "gd_all_max_pp",
                                        "wgce_joint_pp", "mpiw", "is"]]
    with pd.option_context("display.width", 220, "display.float_format", "{:.2f}".format, "display.max_rows", 300):
        print(show.to_string(index=False))
        print(json.dumps(v, ensure_ascii=False, indent=1, default=float))
    return {"n_rows": len(df), "verdict": v}
