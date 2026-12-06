"""任务 28（v9.32 R118）：反馈结构分解的补充核查。见 docs/protocol_v9.32.md。

(a) 全部基础预测上的分解：ACI、只含小时项（开发期选定步长）、共享截距（MG-OQT 冻结步长）、
    共享截距（自行选参）与 main[G_D]，在 14 个「市场 × 基础预测」组合上计算 Δ、覆盖、宽度与 IS，
    并给出成对差值的块自助区间（7、14、28 天）与 IS 的 DM 检验。
(b) 共享截距按全部方法的统一规则自行选参：LEAR-QRA、校准开发期、平均 IS，网格与 MG-OQT 相同
    （γ_hour × γ_group），落在可外延边界时外延一轮；DE、ES 各自选，FR 沿用 DE。选参在任何测试期计算之前落盘。
(c) 同等持续性下的锐度：只含小时项在整个步长网格上与共享截距成对比较（Δ 的块自助区间、IS 的 DM 检验），
    并给出只含小时项在共享截距的 Δ 处的 IS（沿网格线性插值，只作描述）。
(d) 测试期之前的证据：2020-07 至 2021-06（校准开发期 + 暖启动期），同一组方法与比较。
    此期间的数据只用于按平均 IS 选参，从未用于 Δ 或任何反馈结构的选择。
(e) 面向用户的量：p01、p11 及其比值、漏覆盖连续段的平均长度、长度 ≥ 3 天的连续段占比、最长连续段、
    当天至少 6 个小时漏覆盖的天数占比。

复现核对（不通过即中止）：TFT 上 ACI 与 main[G_D] 与原运行 lu.npz 逐元素一致；TFT 上 ACI、只含小时项（选定步长）与
共享截距的 Δ 与任务 23 的 frontier.csv 相差 ≤ 1e−9 个百分点；DDNN 上 ACI 与主算法与 bench_base 的 summary.csv 一致；
LEAR-QRA 上只含小时项（选定步长）的 IS 与任务 21 的结果一致。其余基础预测上的 ACI 与测试期日志比对，只记录。
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import common as CM
from . import sets as ST
from . import t20_hour_only as T20
from . import t21_hour_tuned as T21
from . import t23_temporal_effect as T23
from . import t24_descriptive_checks as T24

ALPHA = T20.ALPHA
BLOCKS = (7, 14, 28)
N_BOOT, SEED = 1000, 0
GRID_H = T21.GRID_H
GRID_G = (0.005, 0.01, 0.02, 0.05)
EXT_H = {0.02: 0.01, 0.5: 1.0}
EXT_G = {0.005: 0.002, 0.05: 0.1}
SOURCE = {"DE": "DE", "ES": "ES", "FR": "DE"}
TOL_PP = 1e-9
TOL_IS = 1e-9
ACI, HOUR, SHARED, SHARED_T, GD = "aci_asym", "oqt_hour_tuned", "oqt_shared", "oqt_shared_tuned", "main[G_D]"
CORE = (ACI, HOUR, SHARED, SHARED_T, GD)
COMPARISONS = {"shared_vs_hour_tuned": (SHARED, HOUR), "shared_tuned_vs_hour_tuned": (SHARED_T, HOUR),
               "gd_vs_shared": (GD, SHARED), "shared_vs_aci": (SHARED, ACI), "hour_tuned_vs_aci": (HOUR, ACI)}
DAYS_MANY = 6                                      # 「当天至少 6 个小时漏覆盖」


def grid_name(g):
    return f"oqt_hour[γ={g}]"


# ------------------------------------------------------------------ 校准
def shared(D, prm, s, gamma_hour=None, gamma_group=None, alpha=ALPHA):
    """共享截距：主算法引擎 + 一个在全部有效时段都激活的组。未给步长时沿用 prm（MG-OQT 冻结值）。"""
    import calib as K
    import exp1 as E1
    p = dict(prm)
    gh, gg = p.pop("gamma_hour"), p.pop("gamma_group")
    gh = gamma_hour if gamma_hour is not None else gh
    gg = gamma_group if gamma_group is not None else gg
    allg = {"共享截距": np.asarray(D["G"]["全样本"], bool)}
    return K.calibrate("mgoqt_pooled", E1.make_score(D, "scaled", E1.MAIN), start=s, groups=allg,
                       gamma_hour=gh, gamma_group=gg, alpha=alpha, **p)


def intervals(mk, D, s, ea, sel_h, sel_sh, with_grid=True):
    """全部方法的区间（未截断，长度与 D 相同）。"""
    import exp1 as E1
    chosen = T20._frozen(mk)
    prm = chosen[E1.MAIN]
    LU = {}
    L, U, _ = E1.run_method(ACI, chosen[ACI], D, "scaled", s, ea)
    LU[ACI] = (L, U)
    LU[HOUR] = T20.hour_only(D, prm, s, gamma_hour=sel_h)[:2]
    LU[SHARED] = shared(D, prm, s)[:2]
    LU[SHARED_T] = shared(D, prm, s, *sel_sh)[:2]
    LU[GD] = T20.main_gd(D, prm, s)[:2]
    if with_grid:
        for g in GRID_H:
            LU[grid_name(g)] = T20.hour_only(D, prm, s, gamma_hour=g)[:2]
    return LU


# ------------------------------------------------------------------ (b) 共享截距自行选参
def choose2(grid_h, grid_g, ext_h, ext_g, score):
    """两维网格上取平均 IS 最小者（平局取网格靠前者）；最优点落在可外延边界时，沿该维外延一档，只做一轮。"""
    log, seen = [], {}

    def ev(h, g, ext):
        if (h, g) not in seen:
            seen[(h, g)] = float(score(h, g))
            log.append({"gamma_hour": h, "gamma_group": g, "is": seen[(h, g)], "extension": ext})

    for h in grid_h:
        for g in grid_g:
            ev(h, g, False)
    best = min(log, key=lambda r: r["is"])
    hs, gs = list(grid_h), list(grid_g)
    if best["gamma_hour"] in ext_h:
        hs.append(ext_h[best["gamma_hour"]])
    if best["gamma_group"] in ext_g:
        gs.append(ext_g[best["gamma_group"]])
    if len(hs) > len(grid_h) or len(gs) > len(grid_g):
        for h in hs:
            for g in gs:
                ev(h, g, True)
        best = min(log, key=lambda r: r["is"])
    return (best["gamma_hour"], best["gamma_group"]), log


def dev_scorer(market):
    import exp1 as E1
    prm = T20._frozen(market)[E1.MAIN]
    D0 = E1.load_data(market)                                   # LEAR-QRA、快照，与 exp1.py tune 相同
    s, e = D0["bounds"]["calib"]
    D = dict(E1.cut(D0, e))

    def score(h, g):
        L, U, _ = shared(D, prm, s, h, g)
        _, sm = E1.evaluate(L, U, D["y"], {"全样本": D["G"]["全样本"]}, s, e)
        return sm["is"]

    return score


def select_shared(markets):
    sel, done = {}, {}
    for mk in markets:
        src = SOURCE.get(mk, mk)
        if src not in done:
            (h, g), log = choose2(GRID_H, GRID_G, EXT_H, EXT_G, dev_scorer(src))
            done[src] = {"gamma_hour": h, "gamma_group": g, "log": log, "tuned_market": src}
        sel[mk] = {**done[src], "market": mk, "copied_from": src if src != mk else None}
    return sel


# ------------------------------------------------------------------ (e) 面向用户的量
def run_lengths(miss, ok):
    out = []
    for h in range(miss.shape[1]):
        r = 0
        for d in range(miss.shape[0]):
            if ok[d, h] and miss[d, h]:
                r += 1
            else:
                if r:
                    out.append(r)
                r = 0
        if r:
            out.append(r)
    return np.asarray(out, int)


def user_metrics(miss, ok):
    d, p01, p11 = T23.clustering(T23.transitions(miss, ok))
    lens = run_lengths(miss, ok)
    k = (miss & ok).sum(axis=1)
    vd = ok.any(axis=1)
    return {"miss_rate_pct": 100 * float(miss.sum() / max(ok.sum(), 1)), "p01_pct": 100 * p01, "p11_pct": 100 * p11,
            "delta_pp": 100 * d, "p11_over_p01": p11 / p01 if p01 else np.nan,
            "mean_run": float(lens.mean()) if len(lens) else np.nan,
            "share_runs_ge3_pct": 100 * float((lens >= 3).mean()) if len(lens) else np.nan,
            "longest_run": int(lens.max()) if len(lens) else 0,
            "days_many_missed_pct": 100 * float((k[vd] >= DAYS_MANY).mean()) if vd.any() else np.nan}


# ------------------------------------------------------------------ 评价一个窗口
def evaluate_window(mk, base, period, LU, D, a, e, blocks, full_metrics=True):
    import exp1 as E1
    y = D["y"][a:e]
    V = np.asarray(D["exists"][a:e], bool) & np.isfinite(y)
    G = {g: np.asarray(v[a:e], bool) for g, v in D["G"].items()}
    rows, trans, daily = [], {}, {}
    for m, (L, U) in LU.items():
        miss, ok = T23.miss_matrix(L[a:e], U[a:e], y, V)
        trans[m] = T23.transitions(miss, ok)
        um = user_metrics(miss, ok)
        if full_metrics:
            r, daily[m] = T20.metrics(mk, base, m, L[a:e], U[a:e], y, V, G)
        else:
            Ls, Us, kind = ST.as_sets(L[a:e], U[a:e])
            fin = V & (kind == ST.FIN)
            with np.errstate(invalid="ignore"):
                isc = np.where(fin, ST.interval_score(Ls, Us, y, ALPHA), np.nan)
            daily[m] = np.nanmean(isc, axis=1)
            r = {"mpiw": float(np.nanmean(np.where(fin, Us - Ls, np.nan))), "is": float(np.nanmean(isc))}
        rows.append({"market": mk, "base": base, "period": period, "method": m, **r, **um})
    pairs = []
    n = e - a
    for blk in blocks:
        boots = E1.boot_sets(n, N_BOOT, blk, seed=SEED)
        for key, (x, z) in COMPARISONS.items():
            d, lo, hi = T23.paired_ci(trans[x], trans[z], boots)
            pairs.append({"market": mk, "base": base, "period": period, "block": blk, "comparison": key, "a": x, "b": z,
                          "delta_diff_pp": 100 * d, "lo_pp": 100 * lo, "hi_pp": 100 * hi})
    dms = [T20.dm_row(mk, base, x, z, daily[x], daily[z]) | {"period": period, "comparison": key}
           for key, (x, z) in COMPARISONS.items()]
    return rows, pairs, dms, trans, daily


# ------------------------------------------------------------------ (c) 同等持续性
def matched(mk, base, rows, trans, daily, n_days):
    import exp1 as E1
    t = {r["method"]: r for r in rows}
    boots = E1.boot_sets(n_days, N_BOOT, 7, seed=SEED)
    out = []
    pts = sorted((t[grid_name(g)]["delta_pp"], t[grid_name(g)]["is"], g) for g in GRID_H)
    for ref in (SHARED, SHARED_T):
        dref = t[ref]["delta_pp"]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        interp = float(np.interp(dref, xs, ys)) if xs[0] <= dref <= xs[-1] else np.nan
        near = min(GRID_H, key=lambda g: abs(t[grid_name(g)]["delta_pp"] - dref))
        for g in GRID_H:
            m = grid_name(g)
            d, lo, hi = T23.paired_ci(trans[ref], trans[m], boots)
            dm = T20.dm_row(mk, base, ref, m, daily[ref], daily[m])
            out.append({"market": mk, "base": base, "ref": ref, "gamma_hour": g, "nearest_delta": g == near,
                        "delta_ref_pp": dref, "delta_hour_pp": t[m]["delta_pp"],
                        "d_delta_pp": 100 * d, "d_delta_lo_pp": 100 * lo, "d_delta_hi_pp": 100 * hi,
                        "is_ref": t[ref]["is"], "is_hour": t[m]["is"], "d_is": dm["mean_daily_is_diff"],
                        "dm_stat": dm["dm_stat"], "dm_p": dm["p"], "is_hour_interp_at_ref_delta": interp})
    return out


# ------------------------------------------------------------------ 复现核对
def checks_test(mk, base, LU, D, ea, ee, rows, fr, t21, checks):
    t = {r["method"]: r for r in rows}
    if base == "tft_full":
        T24._check_against_lu(mk, base, {ACI: LU[ACI]}, ea, ee, checks)
        lu = CM.load_lu(CM.find_original("tft_full", mk, None))
        i = lu["methods"].index(GD)
        okL, dL = T20.same_intervals(LU[GD][0][ea:ee], lu["L"][i])
        okU, dU = T20.same_intervals(LU[GD][1][ea:ee], lu["U"][i])
        checks.append({"market": mk, "base": base, "method": GD, "check": "lu.npz", "max_diff": max(dL, dU),
                       "status": "一致" if okL and okU else "不一致"})
        if not (okL and okU):
            raise SystemExit(f"{mk} TFT：重算的 main[G_D] 与原运行不一致，按 R118 中止")
        f = fr[fr["market"] == mk].set_index("method")
        for m in (ACI, HOUR, SHARED):
            ref = float(f.loc[m, "delta_pp"])
            dif = abs(t[m]["delta_pp"] - ref)
            checks.append({"market": mk, "base": base, "method": m, "check": "任务 23 frontier.csv Δ", "max_diff": dif,
                           "status": "一致" if dif <= TOL_PP else "不一致"})
            if dif > TOL_PP:
                raise SystemExit(f"{mk} TFT {m}：Δ 与任务 23 不一致（差 {dif:.2e}），按 R118 中止")
    elif base == "ddnn_jsu":
        import exp1 as E1
        T24._check_against_bench_base(mk, {ACI: LU[ACI], E1.MAIN: LU[GD]}, D, ea, ee, checks)
    elif base == "lear_qra":
        if t21 is not None:
            x = t21[(t21["market"] == mk) & (t21["setting"] == "LEAR-QRA") & (t21["method"] == HOUR)]
            if len(x):
                dif = abs(float(x["is"].iloc[0]) - t[HOUR]["is"])
                ok = dif <= TOL_IS * max(1.0, abs(t[HOUR]["is"]))
                checks.append({"market": mk, "base": base, "method": HOUR, "check": "任务 21 IS", "max_diff": dif,
                               "status": "一致" if ok else "不一致"})
                if not ok:
                    raise SystemExit(f"{mk} LEAR-QRA：只含小时项的 IS 与任务 21 不一致，按 R118 中止")
    if base != "tft_full" and base != "ddnn_jsu":
        import exp1 as E1
        y = D["y"][ea:ee]
        V = np.asarray(D["exists"][ea:ee], bool) & np.isfinite(y)
        G = {g: np.asarray(v[ea:ee], bool) for g, v in D["G"].items()}
        r = T24.group_rows(LU[ACI][0][ea:ee], LU[ACI][1][ea:ee], y, V, G, E1.CAL_AXES)
        T24._check_against_log(mk, base, ACI, r, checks)


# ------------------------------------------------------------------ 判定（R118 的报告规则）
def verdict(pairs, mt, dev, markets):
    p7 = pairs[(pairs["period"] == "test") & (pairs["block"] == 7)]
    out = {}
    x = p7[p7["comparison"] == "shared_vs_hour_tuned"]
    k = int((x["hi_pp"] < 0).sum())
    n = len(x)
    out["a_shared_below_hour"] = {"n_upper_below_0": k, "n": n,
                                 "wording": ("all or nearly all" if k >= n - 1 else "most" if k >= int(np.ceil(0.7 * n))
                                             else "some")}
    g = p7[p7["comparison"] == "gd_vs_shared"]
    fam = {}
    for base, gb in g.groupby("base"):
        fam[base] = {"n_lower_above_0": int((gb["lo_pp"] > 0).sum()), "n_upper_below_0": int((gb["hi_pp"] < 0).sum()),
                     "n": len(gb)}
    out["a_state_beyond_shared"] = {"by_base": fam,
                                    "bases_where_state_adds_reduction": [b for b, v in fam.items()
                                                                         if v["n_upper_below_0"] * 2 > v["n"]]}
    m = mt[(mt["base"] == "tft_full") & (mt["ref"] == SHARED) & (mt["nearest_delta"])]
    wins = int(((m["dm_p"] < 0.05) & (m["d_is"] < 0)).sum())
    out["c_pooling_sharper_at_matched_persistence"] = {"n_markets_shared_sharper_p05": wins, "n": len(m),
                                                       "claim_allowed": wins >= 2}
    res = {}
    for base in ("tft_full", "lear_qra"):
        d = dev[(dev["base"] == base) & (dev["period"] == "dev_all")].pivot_table(index="market", columns="method",
                                                                                  values="delta_pp")
        if len(d):
            res[base] = int((d[SHARED] < d[HOUR]).sum())
    nmk = len(markets)
    out["d_pretest"] = {"n_markets_shared_below_hour": res, "need": 2 if nmk >= 3 else nmk,
                        "wording": "consistent" if res and all(v >= (2 if nmk >= 3 else nmk) for v in res.values())
                        else "no clear difference"}
    return out


# ------------------------------------------------------------------ 主流程
def run(markets, out, **_):
    import exp1 as E1
    # ---- (b) 选参先于任何测试期计算
    sel_h = T21.select_all(markets)
    sel_s = select_shared(markets)
    json.dump({"hour_only": sel_h, "shared": sel_s}, open(os.path.join(out, "selection.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2, default=float)
    for mk in markets:
        print(f"  {mk}：只含小时项 γ_hour = {sel_h[mk]['gamma_hour']}；共享截距 γ_hour = {sel_s[mk]['gamma_hour']}，"
              f"γ_group = {sel_s[mk]['gamma_group']}" + (f"（沿用 {sel_s[mk]['copied_from']}）" if sel_s[mk]["copied_from"] else ""))
    d23 = CM.latest_out("t23_temporal_effect")
    if d23 is None or not os.path.exists(os.path.join(d23, "frontier.csv")):
        raise SystemExit("找不到任务 23 的 frontier.csv：先运行任务 23")
    fr = pd.read_csv(os.path.join(d23, "frontier.csv"), encoding="utf-8-sig")
    d21 = CM.latest_out("t21_hour_tuned")
    p21 = None if d21 is None else os.path.join(d21, "ablation_tuned_metrics.csv")
    t21 = pd.read_csv(p21, encoding="utf-8-sig") if p21 and os.path.exists(p21) else None
    rows, pairs, dms, mts, dev_rows, dev_pairs, checks = [], [], [], [], [], [], []
    for mk in markets:
        sh = (sel_s[mk]["gamma_hour"], sel_s[mk]["gamma_group"])
        for base in T24.BASES.get(mk, ()):
            # ---- 测试期：(a)、(c)、(e)
            try:
                D0, D, s, ea, ee = CM.test_data(mk, base)
            except (SystemExit, FileNotFoundError, KeyError, ValueError) as e:
                checks.append({"market": mk, "base": base, "check": "数据", "status": f"跳过：{e}"})
                print(f"  {mk} {base}：跳过（{e}）")
                continue
            LU = intervals(mk, D, s, ea, sel_h[mk]["gamma_hour"], sh)
            r, p, dm, tr, da = evaluate_window(mk, base, "test", LU, D, ea, ee, BLOCKS)
            checks_test(mk, base, LU, D, ea, ee, r, fr, t21, checks)
            rows += r
            pairs += p
            dms += dm
            mts += matched(mk, base, r, tr, da, ee - ea)
            # ---- 测试期之前：(d)
            b = D0["bounds"]
            e_dev = b["warmup"][1]
            Dd = dict(E1.cut(D0, e_dev))
            LUd = intervals(mk, Dd, s, b["calib"][0], sel_h[mk]["gamma_hour"], sh, with_grid=False)
            for period, (a, e) in (("dev_all", (b["calib"][0], e_dev)), ("calib", b["calib"]), ("warmup", b["warmup"])):
                r2, p2, _, _, _ = evaluate_window(mk, base, period, LUd, Dd, a, e,
                                                  (7,) if period == "dev_all" else (), full_metrics=False)
                dev_rows += r2
                dev_pairs += p2
            print(f"  {mk} {base}：完成")
    df, pr, dm = pd.DataFrame(rows), pd.DataFrame(pairs), pd.DataFrame(dms)
    mt, dv, dp = pd.DataFrame(mts), pd.DataFrame(dev_rows), pd.DataFrame(dev_pairs)
    for x, name in ((df, "decomposition_all_bases.csv"), (pr, "paired_all_bases.csv"), (dm, "dm_all_bases.csv"),
                    (mt, "matched_grid.csv"), (dv, "pretest_metrics.csv"), (dp, "pretest_paired.csv"),
                    (pd.DataFrame(checks), "checks.csv")):
        CM.write_csv(x, out, name)
    v = verdict(pd.concat([pr, dp], ignore_index=True) if len(dp) else pr, mt, dv, markets)
    v["selection"] = {mk: {"hour_only": sel_h[mk]["gamma_hour"],
                           "shared": [sel_s[mk]["gamma_hour"], sel_s[mk]["gamma_group"]],
                           "shared_same_as_frozen": bool(
                               np.isclose(sel_s[mk]["gamma_hour"], T20._frozen(mk)[E1.MAIN]["gamma_hour"])
                               and np.isclose(sel_s[mk]["gamma_group"], T20._frozen(mk)[E1.MAIN]["gamma_group"]))}
                      for mk in markets}
    json.dump(v, open(os.path.join(out, "verdict.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2,
              default=float)
    show = df[df["method"].isin(CORE)][["market", "base", "method", "delta_pp", "p11_over_p01", "mean_run",
                                        "wgce_gd_pp", "wgce_ge_pp", "mpiw", "is"]]
    with pd.option_context("display.width", 220, "display.float_format", "{:.2f}".format, "display.max_rows", 200):
        print(show.to_string(index=False))
        print(json.dumps(v, ensure_ascii=False, indent=1, default=float))
    return {"n_rows": len(df), "verdict": v}
