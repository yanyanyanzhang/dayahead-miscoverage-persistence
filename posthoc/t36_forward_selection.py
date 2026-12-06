"""任务 36（v9.35 R127 与 R127a）：只用过去数据选参时控制持续性的代价；昨日失误族的直接控制。见 docs/protocol_v9.35.md。

前向折：测试期按半年切为 9 折（FOLD_STARTS），第 k 折的选参数据为 [2020-07-01, 折起点)（扩展窗口）；
辅助描述另用滚动 365 天窗口。全部配置都从同一起点连续运行（任务 33 的逐日数组），每折只改变「发布哪一个配置的区间」，
不重置任何校准状态。9 折发布的区间拼成一条前向序列，在整个测试期上计算 Δ、IS 与其余指标；折与折之间的转移照常计入。

选参规则（每折在选参数据上执行）：
    R_IS   区间得分最小
    R_COV  24 个小时覆盖率与 90% 的平均绝对偏差最小；平局取区间得分小者
    R_B4   |Δ| ≤ 4 pp 的配置中区间得分最小
    R_B3   |Δ| ≤ 3 pp 的配置中区间得分最小
    选参数据上没有配置满足上限时取 |Δ| 最小者（平局取 IS 小者），并计数。
主判定只在 U0 上、扩展窗口下执行；辅助描述：每个族内部的 R_IS、R_B3（含 lag1），U1 上的 R_IS、R_B3，
滚动 365 天窗口下 U0 的 R_IS、R_B3。

指标（前向序列，测试期）：Δ、p01、p11（「上限被突破」= |Δ| > 4 pp）；前向代价 IS(规则)/IS(R_IS) − 1 及 7 天块自助区间；
相对「事后最优」（测试期 U0 中 IS 最小的配置）的代价；区间抖动（同一交付小时相邻两天有限宽度之差的绝对值的均值）；
每折所选配置与每折评价段上的 Δ。

R127a：lag1 族内部的前向 R_IS 与 hour 族内部的前向 R_IS 成对比较（Δ、1 − p11、IS 百分比差及自助区间、日均 IS 的
Diebold–Mariano 检验、抖动之比），并给出两族前向 R_B3 的同样比较作描述；lag1 所选配置的四个滞后系数按折取平均。

保守信息集：DE、ES 的 TFT 与 LEAR-QRA，用任务 30 的 conservative_data 按任务 33 的入口重算全部配置
（保存为 daily_cons_<市场>_<基础预测>.npz），再执行同样的前向规则。复现核对：ACI 冻结配置、agaci 与 OQT 四族
冻结配置的测试期 Δ、IS 与任务 30 的 conservative_metrics.csv 一致，否则中止。

(e) 理论预测：只用 hour_fine 一维路径（测试期样本内）检验 P1；D2 只作描述；aci 冻结窗口的一维路径作对照。

复现核对（不通过即中止）：每个组合上，把冻结 ACI 配置作为 9 折都发布的「常数选择」，前向序列的 Δ 与 IS 须与任务 33 的
configs.csv 一致；前向序列用到的配置在测试期有效时段上不得有 NaN 端点（n_nan_on_V_test = 0）。
报告规则见登记文件 R127、R127a；verdict() 逐条实现，numbers.json 写入摘要与 Highlights 需要的数字。
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import common as CM
from . import t20_hour_only as T20
from . import t21_hour_tuned as T21
from . import t23_temporal_effect as T23
from . import t30_conservative_structures as T30
from . import t33_benchmark_frontier as T33

FOLD_STARTS = ("2021-07-01", "2022-01-01", "2022-07-01", "2023-01-01", "2023-07-01", "2024-01-01", "2024-07-01",
               "2025-01-01", "2025-07-01")
RULES = ("R_IS", "R_COV", "R_B4", "R_B3")
BOUND = {"R_B4": 4.0, "R_B3": 3.0}
BREACH = 4.0
NOMINAL = 0.90
N_BOOT, SEED, BLOCK = 1000, 0, 7
ROLL_DAYS = 365
TOL_PP, TOL_REL = 1e-9, 1e-9
CONS_MARKETS, CONS_BASES = ("DE", "ES"), ("tft_full", "lear_qra")
T30_NAMES = {("aci", "frozen"): "aci_asym", ("agaci", "frozen"): "agaci", ("hour", "selected"): "oqt_hour_tuned",
             ("shared", "mgoqt"): "oqt_shared", ("gd", "mgoqt"): "main[G_D]", ("nested", "mgoqt"): "oqt_nested"}
REQUIRE_REFS = True


# ------------------------------------------------------------------ 折与选参
def folds(days, t0):
    """返回 [(折号, 起点日期, a, b)]，a、b 为数组下标（含 a 不含 b）。"""
    days = pd.DatetimeIndex(pd.to_datetime(days))
    starts = [int(days.searchsorted(pd.Timestamp(x))) for x in FOLD_STARTS]
    if starts[0] != t0:
        raise SystemExit(f"第一折起点（下标 {starts[0]}）与测试期起点（{t0}）不一致")
    ends = starts[1:] + [len(days)]
    return [(k, FOLD_STARTS[k], a, b) for k, (a, b) in enumerate(zip(starts, ends))]


def selection_window(a, mode):
    return (0, a) if mode == "expanding" else (max(0, a - ROLL_DAYS), a)


def hourly_cov_mad(miss, V):
    """miss (C, n, 24)、V (n, 24) → 每个配置 24 个小时覆盖率与 90% 的平均绝对偏差 (C,)。"""
    nv = V.sum(axis=0).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = 1.0 - miss.sum(axis=1) / nv[None, :]
    return np.nanmean(np.abs(cov - NOMINAL), axis=1)


def pick_rule(rule, d, is_, mad, mask):
    """返回 (下标, 是否退回到 |Δ| 最小)。"""
    ok = mask & np.isfinite(is_) & np.isfinite(d)
    idx = np.where(ok)[0]
    if not len(idx):
        raise SystemExit("选参集合为空")
    if rule == "R_IS":
        return int(idx[np.argmin(is_[idx])]), False
    if rule == "R_COV":
        m = mad[idx]
        best = np.nanmin(m)
        tie = idx[np.abs(m - best) <= 1e-12]
        return int(tie[np.argmin(is_[tie])]), False
    b = BOUND[rule]
    inb = idx[np.abs(d[idx]) <= b]
    if len(inb):
        return int(inb[np.argmin(is_[inb])]), False
    ad = np.abs(d[idx])
    tie = idx[np.abs(ad - ad.min()) <= 1e-12]
    return int(tie[np.argmin(is_[tie])]), True


def choose(arr, fam, mask, rule, fl, mode):
    """每折的选择：[(折号, 起点, a, b, 下标, 是否退回, 选参 Δ, 选参 IS)]。"""
    out = []
    for k, start, a, b in fl:
        lo, hi = selection_window(a, mode)
        TR, ISS, ISN = T33.window(arr["TR"], arr["ISS"], arr["ISN"], lo, hi)
        d, _, _, is_ = T33.stats(TR, ISS, ISN)
        mad = hourly_cov_mad(arr["miss_any"][:, lo:hi], arr["V"][lo:hi]) if rule == "R_COV" else None
        j, fb = pick_rule(rule, d, is_, mad, mask)
        out.append((k, start, a, b, j, fb, float(d[j]), float(is_[j])))
    return out


# ------------------------------------------------------------------ 前向序列
def per_day_choice(ch, t0, n):
    sel = np.full(n - t0, -1, int)
    for _, _, a, b, j, *_ in ch:
        sel[a - t0:b - t0] = j
    if (sel < 0).any():
        raise SystemExit("前向序列有未覆盖的测试日")
    return sel


def forward(arr, sel, t0):
    """按逐日的配置下标拼出测试期序列。返回 dict：miss、width、iss、isn（逐日）与转移计数。"""
    n = arr["TR"].shape[2]
    rows = np.arange(t0, n)
    miss = arr["miss_any"][sel, rows, :]
    width = arr["width"][sel, rows, :]
    V = arr["V"][t0:]
    tr = T23.transitions(miss, V)
    return {"miss": miss, "width": width, "V": V, "iss": arr["ISS"][sel, rows], "isn": arr["ISN"][sel, rows].astype(float),
            "tr": tr}


def seq_stats(f):
    d, p01, p11 = T23.clustering(f["tr"])
    return 100 * d, p01, p11, float(f["iss"].sum() / f["isn"].sum())


def jitter(width, V):
    w = width.astype(float)
    both = V[1:] & V[:-1] & np.isfinite(w[1:]) & np.isfinite(w[:-1])
    return float(np.abs(w[1:] - w[:-1])[both].mean()) if both.any() else np.nan


def cost_ci(f, g, boots):
    """IS(f)/IS(g) − 1（%）的点估计与 95% 百分位区间（同一组按天块重抽样）。"""
    c0 = 100 * ((f["iss"].sum() / f["isn"].sum()) / (g["iss"].sum() / g["isn"].sum()) - 1)
    cs = np.array([100 * ((f["iss"][i].sum() / f["isn"][i].sum()) / (g["iss"][i].sum() / g["isn"][i].sum()) - 1)
                   for i in boots]) if boots else np.array([])
    cs = cs[np.isfinite(cs)]
    if len(cs) < 20:
        return c0, np.nan, np.nan
    return c0, float(np.quantile(cs, 0.025)), float(np.quantile(cs, 0.975))


def daily_is(f):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(f["isn"] > 0, f["iss"] / f["isn"], np.nan)


def fold_deltas(f, fl, t0):
    out = []
    for k, start, a, b in fl:
        miss, V = f["miss"][a - t0:b - t0], f["V"][a - t0:b - t0]
        d = T23.clustering(T23.transitions(miss, V))[0]
        out.append((k, start, 100 * d))
    return out


# ------------------------------------------------------------------ (e) 一维路径
def path_metrics(steps, deltas, iss):
    """沿一维步长路径（步长升序）。返回 Δ*、IS*、Δ 减半时的 IS 增幅（%）、c(4)、c(2)。"""
    o = np.argsort(steps)
    g, d, s = np.asarray(steps, float)[o], np.asarray(deltas, float)[o], np.asarray(iss, float)[o]
    j = int(np.nanargmin(s))
    ds, is_s = float(d[j]), float(s[j])

    def is_at(target):
        if ds <= target:
            return is_s
        for k in range(j + 1, len(g)):
            if d[k] <= target:
                d0, d1, s0, s1 = d[k - 1], d[k], s[k - 1], s[k]
                return float(s0 + (target - d0) * (s1 - s0) / (d1 - d0)) if d1 != d0 else float(s1)
        return np.nan

    half = is_at(ds / 2) if ds > 0 else np.nan
    c = {t: 100 * (is_at(t) / is_s - 1) for t in (4.0, 2.0)}
    return {"step_opt": float(g[j]), "delta_star_pp": ds, "is_star": is_s,
            "is_increase_half_pct": 100 * (half / is_s - 1) if np.isfinite(half) else np.nan,
            "c4_pct": c[4.0], "c2_pct": c[2.0]}


def paths(arr, c, mk, base, info_set):
    t0, n = int(arr["test_start"]), arr["TR"].shape[2]
    TR, ISS, ISN = T33.window(arr["TR"], arr["ISS"], arr["ISN"], t0, n)
    d, _, _, is_ = T33.stats(TR, ISS, ISN)
    aci_w = float(c.loc[T33.frozen_idx(c, "aci", "frozen"), "window"])
    out = []
    for name, mask, col in (("hour_fine", c["family"] == "hour_fine", "gamma_hour"),
                            ("aci_frozen_window", (c["family"] == "aci") & np.isclose(c["window"], aci_w), "gamma")):
        idx = c.index[mask].to_numpy()
        m = path_metrics(c.loc[idx, col].to_numpy(float), d[idx], is_[idx])
        lin = ((m["delta_star_pp"] - 2) / (m["delta_star_pp"] - 4)) if m["delta_star_pp"] > 4 else np.nan
        ratio = (m["c2_pct"] / m["c4_pct"]) if (np.isfinite(m["c4_pct"]) and m["c4_pct"] > 0
                                                 and np.isfinite(m["c2_pct"]) and m["c2_pct"] > 0) else np.nan
        out.append({"info_set": info_set, "market": mk, "base": base, "path": name, **m,
                    "P1_ok": bool(m["delta_star_pp"] >= 2 and np.isfinite(m["is_increase_half_pct"])
                                  and m["is_increase_half_pct"] <= 1.0),
                    "D2_eligible": bool(m["delta_star_pp"] > 4 and np.isfinite(ratio)),
                    "D2_ratio": ratio, "D2_linear": lin,
                    "D2_superlinear": bool(np.isfinite(ratio) and ratio > lin)})
    return out


# ------------------------------------------------------------------ 一个组合
def _cfg_desc(c, j):
    r = c.loc[j]
    return {k: r[k] for k in ("family", "gamma_hour", "gamma_group", "gamma", "window", "lr", "KI", "gamma_lag")}


def check_constant(arr, c, mk, base, t0, n, checks, info_set):
    """冻结 ACI 作为常数选择时，前向序列须与任务 33 的配置行一致。"""
    j = T33.frozen_idx(c, "aci", "frozen")
    f = forward(arr, np.full(n - t0, j), t0)
    d, _, _, is_ = seq_stats(f)
    dd = abs(d - float(c.loc[j, "delta_pp"]))
    di = abs(is_ - float(c.loc[j, "is"])) / max(1.0, abs(float(c.loc[j, "is"])))
    ok = dd <= TOL_PP and di <= TOL_REL
    checks.append({"info_set": info_set, "market": mk, "base": base, "check": "常数选择 = 任务 33 配置行",
                   "max_diff": max(dd, di), "status": "一致" if ok else "不一致"})
    if not ok:
        raise SystemExit(f"{info_set} {mk} {base}：前向序列的常数选择与任务 33 不一致（{dd:.2e}，{di:.2e}），中止")


def check_nan(c, used, mk, base, info_set):
    bad = [int(j) for j in used if int(c.loc[j, "n_nan_on_V_test"]) != 0]
    if bad:
        raise SystemExit(f"{info_set} {mk} {base}：前向序列用到的配置 {bad} 在测试期有效时段上有 NaN 端点，中止")


def evaluate_combo(mk, base, c, arr, info_set="snapshot", n_boot=N_BOOT, aux=True):
    import exp1 as E1
    days = pd.DatetimeIndex(pd.to_datetime(arr["days"]))
    t0, n = int(arr["test_start"]), arr["TR"].shape[2]
    fl = folds(days, t0)
    fam = c["family"].to_numpy()
    M = T33.masks(fam)
    boots = E1.boot_sets(n - t0, n_boot, BLOCK, seed=SEED) if n_boot else None
    TRt, ISSt, ISNt = T33.window(arr["TR"], arr["ISS"], arr["ISN"], t0, n)
    _, _, _, is_test = T33.stats(TRt, ISSt, ISNt)
    u0 = np.where(M["U0"] & np.isfinite(is_test))[0]
    hind = int(u0[np.argmin(is_test[u0])])                    # 事后最优：测试期 U0 中 IS 最小的配置

    specs = [("U0", r, "expanding") for r in RULES]
    if aux:
        specs += [(f, r, "expanding") for f in T33.U1_FAMILIES for r in ("R_IS", "R_B3")]
        specs += [("U1", r, "expanding") for r in ("R_IS", "R_B3")]
        specs += [("U0", r, "rolling365") for r in ("R_IS", "R_B3")]
    seqs, choices, metrics, fdel = {}, [], [], []
    for st, rule, mode in specs:
        ch = choose(arr, fam, M[st], rule, fl, mode)
        check_nan(c, [x[4] for x in ch], mk, base, info_set)
        f = forward(arr, per_day_choice(ch, t0, n), t0)
        seqs[(st, rule, mode)] = f
        for k, start, a, b, j, fb, sd, si in ch:
            choices.append({"info_set": info_set, "market": mk, "base": base, "set": st, "rule": rule, "sel_window": mode,
                            "fold": k, "fold_start": start, "idx": j, **_cfg_desc(c, j), "fallback": fb,
                            "sel_delta_pp": sd, "sel_is": si})
        for k, start, d in fold_deltas(f, fl, t0):
            fdel.append({"info_set": info_set, "market": mk, "base": base, "set": st, "rule": rule, "sel_window": mode,
                         "fold": k, "fold_start": start, "delta_fold_pp": d})
    for (st, rule, mode), f in seqs.items():
        d, p01, p11, is_ = seq_stats(f)
        ref = seqs.get((st, "R_IS", mode))
        c0, lo, hi = cost_ci(f, ref, boots) if ref is not None else (np.nan, np.nan, np.nan)
        jr = jitter(ref["width"], ref["V"]) if ref is not None else np.nan
        jt = jitter(f["width"], f["V"])
        metrics.append({"info_set": info_set, "market": mk, "base": base, "set": st, "rule": rule, "sel_window": mode,
                        "delta_pp": d, "p01_pct": 100 * p01, "p11_pct": 100 * p11,
                        "cov_after_miss_pct": 100 * (1 - p11), "breach": bool(abs(d) > BREACH), "is": is_,
                        "cost_vs_RIS_pct": c0, "cost_lo": lo, "cost_hi": hi,
                        "cost_vs_hindsight_pct": 100 * (is_ / is_test[hind] - 1),
                        "jitter": jt, "jitter_ratio_vs_RIS": jt / jr if jr else np.nan,
                        "n_fallback_folds": int(sum(x["fallback"] for x in choices if x["set"] == st and
                                                    x["rule"] == rule and x["sel_window"] == mode))})
    lag = []
    if aux:
        for rule in ("R_IS", "R_B3"):
            a, b = seqs[("lag1", rule, "expanding")], seqs[("hour", rule, "expanding")]
            da, p01a, p11a, isa = seq_stats(a)
            db, p01b, p11b, isb = seq_stats(b)
            c0, lo, hi = cost_ci(a, b, boots)
            dm = T20.dm_row(mk, f"{info_set} {base}", "lag1", "hour", daily_is(a), daily_is(b))
            ja, jb = jitter(a["width"], a["V"]), jitter(b["width"], b["V"])
            lag.append({"info_set": info_set, "market": mk, "base": base, "rule": rule,
                        "delta_lag1_pp": da, "delta_hour_pp": db, "p01_lag1_pct": 100 * p01a, "p11_lag1_pct": 100 * p11a,
                        "p01_hour_pct": 100 * p01b, "p11_hour_pct": 100 * p11b,
                        "cov_after_miss_lag1_pct": 100 * (1 - p11a), "cov_after_miss_hour_pct": 100 * (1 - p11b),
                        "is_lag1": isa, "is_hour": isb, "is_diff_pct": c0, "is_diff_lo": lo, "is_diff_hi": hi,
                        "dm_stat": dm["dm_stat"], "dm_p": dm["p"], "jitter_ratio": ja / jb if jb else np.nan,
                        "breach_lag1": bool(abs(da) > BREACH)})
    theta = []
    if aux and len(arr["lag_rows"]):
        pos = {int(r): k for k, r in enumerate(arr["lag_rows"])}
        cols = ("same_lo", "opp_lo", "same_hi", "opp_hi")
        for x in choices:
            if x["set"] == "lag1" and x["rule"] == "R_IS" and x["sel_window"] == "expanding":
                fold = [f for f in fl if f[0] == x["fold"]][0]
                th = arr["lag_theta"][pos[x["idx"]], fold[2]:fold[3]]
                theta.append({"info_set": info_set, "market": mk, "base": base, "fold": x["fold"], "idx": x["idx"],
                              **{f"theta_{cc}": float(np.nanmean(th[:, q])) for q, cc in enumerate(cols)}})
    return choices, metrics, fdel, lag, theta


# ------------------------------------------------------------------ 保守信息集
def conservative_combo(mk, base, sel_h, out, t30, checks):
    D0, D, s, ea, ee = T30.conservative_data(mk, base)
    cfg, arr = T33.compute_combo(mk, base, D, s, ea, ee, sel_h, G=D["G"], progress=False)
    rows, _ = T33.test_period_tables(mk, base, cfg, arr)
    c = pd.DataFrame(rows).sort_values("idx").reset_index(drop=True)
    check_t30(mk, base, c, t30, checks)
    np.savez_compressed(os.path.join(out, f"daily_cons_{mk}_{base}.npz"), **arr)
    print(f"  @cons {mk} {base}：{len(c)} 个配置完成")
    return c, arr


def check_t30(mk, base, c, t30, checks):
    if t30 is None:
        if REQUIRE_REFS:
            raise SystemExit("找不到任务 30 的 conservative_metrics.csv：保守信息集须先与其核对")
        checks.append({"info_set": "conservative", "market": mk, "base": base, "check": "任务 30",
                       "status": "未找到（测试）"})
        return
    ref = t30[(t30["market"] == mk) & (t30["base"] == base)].set_index("method")
    for (fam, kind), m in T30_NAMES.items():
        j = T33.frozen_idx(c, fam, kind)
        if m not in ref.index:
            raise SystemExit(f"@cons {mk} {base}：任务 30 缺少 {m}")
        dd = abs(float(c.loc[j, "delta_pp"]) - float(ref.loc[m, "delta_pp"]))
        di = abs(float(c.loc[j, "is"]) - float(ref.loc[m, "is"])) / max(1.0, abs(float(ref.loc[m, "is"])))
        ok = dd <= TOL_PP and di <= TOL_REL
        checks.append({"info_set": "conservative", "market": mk, "base": base, "check": f"任务 30：{m}",
                       "max_diff": max(dd, di), "status": "一致" if ok else "不一致"})
        if not ok:
            raise SystemExit(f"@cons {mk} {base} {m}：与任务 30 不一致（{dd:.2e} pp，{di:.2e}），中止")


# ------------------------------------------------------------------ 报告规则（R127、R127a）
def verdict(metrics, lag, pth, cf_cost_median=None):
    m = pd.DataFrame(metrics)
    out = {}
    snap = m[(m["info_set"] == "snapshot") & (m["set"] == "U0") & (m["sel_window"] == "expanding")]
    b3 = snap[snap["rule"] == "R_B3"]
    nb = int(b3["breach"].sum())
    med = float(b3["cost_vs_RIS_pct"].median()) if len(b3) else np.nan
    branch = "B" if nb > 3 else ("A" if med <= 1.0 else "A_prime")
    out["rule1_branch"] = {"n": int(len(b3)), "n_breach": nb, "k_within": int(len(b3) - nb),
                           "median_cost_pct": med, "branch": branch,
                           "R_B4": {"n_breach": int(snap[snap["rule"] == "R_B4"]["breach"].sum()),
                                    "median_cost_pct": float(snap[snap["rule"] == "R_B4"]["cost_vs_RIS_pct"].median())
                                    if len(snap) else None}}
    r2 = {}
    for rule in ("R_IS", "R_COV"):
        x = snap[snap["rule"] == rule]["delta_pp"]
        r2[rule] = {"n": int(len(x)), "k_delta_ge_2": int((x >= 2.0).sum())}
    ok2 = all(v["k_delta_ge_2"] >= 10 for v in r2.values())
    out["rule2_past_data"] = {**r2, "holds": ok2,
                              "wording": ("selected on past data by the interval score or by hourly coverage, "
                                          "calibrators still leave persistence") if ok2 else "report rule by rule"}
    cons = m[(m["info_set"] == "conservative") & (m["set"] == "U0") & (m["sel_window"] == "expanding")
             & (m["rule"] == "R_B3")]
    if len(cons):
        ncb = int(cons["breach"].sum())
        cm = float(cons["cost_vs_RIS_pct"].median())
        out["rule3_conservative"] = {"n": int(len(cons)), "n_breach": ncb, "median_cost_pct": cm,
                                     "holds": bool(ncb <= 1 and cm <= 1.0)}
    p = pd.DataFrame(pth)
    hf = p[(p["info_set"] == "snapshot") & (p["path"] == "hour_fine")]
    kp1 = int(hf["P1_ok"].sum())
    el = hf[hf["D2_eligible"]]
    out["rule4_P1"] = {"n": int(len(hf)), "k": kp1, "holds": kp1 >= 10}
    out["D2_descriptive"] = {"n_eligible": int(len(el)), "n_superlinear": int(el["D2_superlinear"].sum())}
    out["c_cf_from_t33"] = cf_cost_median
    lg = pd.DataFrame(lag)
    if len(lg):
        L = lg[(lg["info_set"] == "snapshot") & (lg["rule"] == "R_IS")]
        k1 = int((L["delta_lag1_pp"].abs() <= 2.0).sum())
        l1 = k1 >= 10
        k_low = int((L["is_diff_hi"] < 0).sum())
        k_high = int((L["is_diff_lo"] > 0).sum())
        l2 = "L+" if k_low >= 8 else ("L-" if k_high >= 8 else "L0")
        nbl = int(L["breach_lag1"].sum())
        jr = float(L["jitter_ratio"].median())
        out["R127a"] = {"L1": {"n": int(len(L)), "k_abs_delta_le_2": k1, "holds": l1},
                        "L2": {"k_low": k_low, "k_high": k_high, "variant": l2 if l1 else "L-fail",
                               "median_is_diff_pct": float(L["is_diff_pct"].median()),
                               "reported_in": "abstract" if l1 else "appendix only"},
                        "L3": {"n_breach": nbl, "k_within": int(len(L) - nbl), "holds": nbl <= 3,
                               "used": branch == "B"},
                        "L4": {"median_jitter_ratio": jr, "flag_widening_after_miss": bool(jr > 1.5)}}
    return out


def numbers(v, metrics):
    m = pd.DataFrame(metrics)
    b = v["rule1_branch"]
    nb = {"branch": b["branch"], "k": b["k_within"], "c": b["median_cost_pct"], "c_cf": v.get("c_cf_from_t33"),
          "P1_holds": v["rule4_P1"]["holds"], "rule2_wording": v["rule2_past_data"]["wording"]}
    if "R127a" in v:
        r = v["R127a"]
        nb.update({"L_variant": r["L2"]["variant"], "l": r["L2"]["median_is_diff_pct"],
                   "L3_clause": bool(r["L3"]["holds"] and r["L3"]["used"]), "k_L": r["L3"]["k_within"]})
    if "rule3_conservative" in v:
        nb["conservative_holds"] = v["rule3_conservative"]["holds"]
    return nb


# ------------------------------------------------------------------ 主流程
def _t33_cf_median(d33):
    p = os.path.join(d33, "numbers.json")
    if not os.path.exists(p):
        return None
    x = json.load(open(p, encoding="utf-8"))
    try:
        return x["cost_U0_crossfit"]["d4"]["median_pct"]
    except (KeyError, TypeError):
        return None


def run(markets, out, n_boot=N_BOOT, **_):
    d33, cfg = T33.load_t33()
    choices, metrics, fdel, lag, theta, pth, checks = [], [], [], [], [], [], []
    for mk, base in T33.combos(cfg):
        if mk not in markets:
            continue
        c = T33.combo_cfg(cfg, mk, base)
        arr = T33.load_daily(os.path.join(d33, f"daily_{mk}_{base}.npz"))
        t0, n = int(arr["test_start"]), arr["TR"].shape[2]
        check_constant(arr, c, mk, base, t0, n, checks, "snapshot")
        a, b, f, l, th = evaluate_combo(mk, base, c, arr, "snapshot", n_boot)
        choices += a
        metrics += b
        fdel += f
        lag += l
        theta += th
        pth += paths(arr, c, mk, base, "snapshot")
        print(f"  {mk} {base}：完成")
    cm = [m for m in markets if m in CONS_MARKETS]
    if cm:
        d30 = CM.latest_out("t30_conservative_structures")
        p30 = None if d30 is None else os.path.join(d30, "conservative_metrics.csv")
        t30 = pd.read_csv(p30, encoding="utf-8-sig") if p30 and os.path.exists(p30) else None
        sel = T21.select_all(cm)
        for mk in cm:
            for base in CONS_BASES:
                c, arr = conservative_combo(mk, base, sel[mk]["gamma_hour"], out, t30, checks)
                t0, n = int(arr["test_start"]), arr["TR"].shape[2]
                check_constant(arr, c, mk, base, t0, n, checks, "conservative")
                a, b, f, l, th = evaluate_combo(mk, base, c, arr, "conservative", n_boot)
                choices += a
                metrics += b
                fdel += f
                lag += l
                theta += th
                pth += paths(arr, c, mk, base, "conservative")
    for x, name in ((choices, "forward_choices.csv"), (metrics, "forward_metrics.csv"), (fdel, "fold_delta.csv"),
                    (lag, "lag_compare.csv"), (theta, "lag_theta_by_fold.csv"), (pth, "paths_P1_D2.csv"),
                    (checks, "checks.csv")):
        CM.write_csv(pd.DataFrame(x), out, name)
    v = verdict(metrics, lag, pth, _t33_cf_median(d33)) if metrics else {}
    nb = numbers(v, metrics) if v else {}
    for obj, name in ((v, "verdict.json"), (nb, "numbers.json")):
        json.dump(obj, open(os.path.join(out, name), "w", encoding="utf-8"), ensure_ascii=False, indent=2,
                  default=float)
    json.dump({"t33_output": os.path.relpath(d33, CM.ROOT)}, open(os.path.join(out, "inputs.json"), "w"), indent=2)
    if metrics:
        m = pd.DataFrame(metrics)
        main = m[(m["set"] == "U0") & (m["sel_window"] == "expanding")]
        with pd.option_context("display.width", 220, "display.float_format", "{:.2f}".format, "display.max_rows", 400):
            print(main[["info_set", "market", "base", "rule", "delta_pp", "breach", "cost_vs_RIS_pct", "cost_lo",
                        "cost_hi", "jitter_ratio_vs_RIS", "n_fallback_folds"]].to_string(index=False))
    print(json.dumps(v, ensure_ascii=False, indent=1, default=float))
    return {"verdict": v}
