"""任务 31（v9.33 R121）：储能应用补入反馈结构变体。见 docs/protocol_v9.33.md。

与任务 6、17 相同的模型：1 MW / 2 MWh、η = 0.95、整数约束、每日固定 1 MWh 起止、实现收益按真实价格；名义 90%，主骨干 TFT。
策略：完美预知、中位数点预测、原运行 lu.npz 中的全部方法，以及重放的只含小时项（选定步长）、共享截距、嵌套结构与 AgACI。
c_deg = 10 时全部策略；c_deg = 5、20 时只算完美预知、ACI、主配置与四个新增方法。
输出：收益占完美预知的比例、交易日数、亏损日数、平均宽度；新增方法与主配置相对 ACI 的日收益差（7 天块自助区间）；
全部校准器（不含原始分位、完美预知、中位数）收益与平均宽度的 Spearman 秩相关，含与不含新增方法各一次。
只作描述：储能在论文中移入附录，不用于任何关于持续性经济价值的说法。
复现核对：TFT 上 ACI 与 main[G_D] 与 lu.npz 一致（不一致即中止）；lu 方法在 c_deg = 10 的收益占比与任务 6 的
battery_fixed_soc.csv 比对（找到时，只记录）。
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import common as CM
from . import sets as ST
from . import t21_hour_tuned as T21
from . import t29_v12_checks as T29

C_MAIN, C_EXTRA = 10.0, (5.0, 20.0)
MAIN_CFG = "main[G_D+G_L]"
NEW = (T29.HOUR, T29.SHARED, T29.NESTED, T29.AGACI)
EXCLUDE_RHO = ("raw", "raw_qr", "完美预知", "中位数点预测")


def daily_revenue(Ls, Us, K, y, ex, c_deg, days=None):
    import battery as B
    from .t06_battery import optimize_day
    T = len(y) if days is None else min(days, len(y))
    rev, vol = np.zeros(T), np.zeros(T)
    for d in range(T):
        pc, pd_, _ = optimize_day(Ls[d], Us[d], K[d], ex[d], c_deg, True)
        rev[d] = B.realized(pc, pd_, y[d], c_deg).sum()
        vol[d] = (pc + pd_).sum()
    return rev, vol


def strategies(lu, LUnew):
    y, med, ex = lu["y"], lu["med"], lu["exists"].astype(bool)
    out = {"完美预知": ST.as_sets(y, y), "中位数点预测": ST.as_sets(med, med)}
    for j, m in enumerate(lu["methods"]):
        out[m] = ST.as_sets(lu["L"][j], lu["U"][j])
    for m, (L, U) in LUnew.items():
        out[m] = ST.as_sets(L, U)
    return out, y, ex


def summarize(name, rev, vol, Ls, Us, K, ex, pf_total):
    fin = ex & (K == ST.FIN)
    width = float(np.nanmean(np.where(fin, Us - Ls, np.nan)[: len(rev)])) if name not in ("完美预知", "中位数点预测") else np.nan
    return {"strategy": name, "total": float(rev.sum()), "share_pf": float(rev.sum() / pf_total) if pf_total else np.nan,
            "trading_days": int((vol > 1e-6).sum()), "loss_days": int((rev < -1e-9).sum()), "mpiw": width}


def spearman(df, with_new):
    from scipy.stats import spearmanr
    x = df[~df["strategy"].isin(EXCLUDE_RHO)]
    if not with_new:
        x = x[~x["strategy"].isin(NEW)]
    x = x.dropna(subset=["mpiw", "share_pf"])
    if len(x) < 3:
        return np.nan, len(x)
    r = spearmanr(x["share_pf"], x["mpiw"])
    return float(r[0] if not hasattr(r, "statistic") else r.statistic), len(x)


def check_t06(mk, df, checks):
    d = CM.latest_out("t06_battery")
    p = None if d is None else os.path.join(d, "battery_fixed_soc.csv")
    if p is None or not os.path.exists(p):
        checks.append({"market": mk, "check": "任务 6 收益占比", "status": "未找到，未核对"})
        return
    ref = pd.read_csv(p, encoding="utf-8-sig")
    ref = ref[(ref["market"] == mk) & (ref["soc"] == "固定 1 MWh") & (ref["c_deg"] == C_MAIN)
              & (ref["level"].isna() | (ref["level"] == 0.90))].set_index("strategy")
    for _, r in df.iterrows():
        if r["strategy"] in ref.index:
            dif = abs(float(ref.loc[r["strategy"], "占完美预知"]) - r["share_pf"])
            checks.append({"market": mk, "strategy": r["strategy"], "check": "任务 6 收益占比", "max_diff": dif,
                           "status": "一致" if dif <= 1e-9 else "不一致（只记录）"})


def run(markets, out, n_boot=1000, days=None, **_):
    from .t17_battery_test import block_ci
    sel_h = T21.select_all(markets)
    rows, pairs, rhos, checks = [], [], [], []
    for mk in markets:
        lu = CM.load_lu(CM.find_original("tft_full", mk, None))
        D0, D, s, ea, ee = CM.test_data(mk, "tft_full")
        LU, _ = T29.intervals(mk, D, s, ea, sel_h[mk]["gamma_hour"])
        T29.check_tft_lu(mk, LU, ea, ee, checks)
        LUnew = {m: (LU[m][0][ea:ee], LU[m][1][ea:ee]) for m in NEW}
        strat, y, ex = strategies(lu, LUnew)
        V = ex & np.isfinite(y)
        for name, (_, _, K) in strat.items():
            ST.assert_no_nan(K, V, f"{mk} {name}")
        res = {}
        for c in (C_MAIN,) + C_EXTRA:
            names = list(strat) if c == C_MAIN else ["完美预知", "aci_asym", MAIN_CFG, *NEW]
            rev = {n: daily_revenue(*strat[n], y, ex, c, days) for n in names if n in strat}
            pf = rev["完美预知"][0].sum()
            for n, (r, v) in rev.items():
                Ls, Us, K = strat[n]
                rows.append({"market": mk, "c_deg": c, **summarize(n, r, v, Ls, Us, K, ex, pf)})
            res[c] = rev
            print(f"  {mk} c_deg {c:g}：{len(rev)} 个策略完成")
        rv = res[C_MAIN]
        for n in NEW + (MAIN_CFG,):
            if n in rv and "aci_asym" in rv:
                dlt = rv[n][0] - rv["aci_asym"][0]
                lo, hi = block_ci(dlt, n_boot)
                pairs.append({"market": mk, "a": n, "b": "aci_asym", "mean_daily_diff": float(dlt.mean()),
                              "ci_lo": lo, "ci_hi": hi, "significant": not (lo <= 0 <= hi)})
        dfm = pd.DataFrame([r for r in rows if r["market"] == mk and r["c_deg"] == C_MAIN])
        for w in (False, True):
            rho, k = spearman(dfm, w)
            rhos.append({"market": mk, "with_new_methods": w, "spearman_revenue_width": rho, "n_calibrators": k})
        if days is None:
            check_t06(mk, dfm, checks)
    df, pr, rh = pd.DataFrame(rows), pd.DataFrame(pairs), pd.DataFrame(rhos)
    for x, name in ((df, "battery_structures.csv"), (pr, "battery_paired_vs_aci.csv"), (rh, "battery_rank_corr.csv"),
                    (pd.DataFrame(checks), "checks.csv")):
        CM.write_csv(x, out, name)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(df[df["c_deg"] == C_MAIN].to_string(index=False))
        print(pr.to_string(index=False))
        print(rh.to_string(index=False))
    return {"rows": len(df)}
