"""
sim_summary.py — 实验 2 结果的二次汇总（只读 sim_results.csv，不重跑仿真）
======================================================================
    python sim_summary.py data/meta/runs/exp2_sim_dev_20260923_162240
    python sim_summary.py data/meta/runs/exp2_sim_frozen_20260923_163545

补两样 sim_exp2.py 的表里没有的东西：

1. 声明组 WGCE：max over {24 个小时} ∪ {交给校准器的组}，与真实数据的主指标（v9 R10，
   小时 ∪ G_D）同口径。sim_exp2 的「联合 WGCE」还包含未交给校准器的格子（S1 的低风险补集、
   S4 的交集），那是机制检验，不是方法自己承诺的对象，两者要分开报告。
   S5 的格子按真实隐状态定义，而校准器拿到的是带误判的观测组，声明组不可从 CSV 还原，故不算。
2. 主算法对每个对照的逐重复成对比较：20 次重复相互独立，差值的均值给 t 区间，
   另报主算法占优的重复数（符号检验的直观版本）。
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

MAIN = "mgoqt_dual_asym"
COMPARE = ["rolling_cqr_asym", "aci_asym", "mondrian_Z1", "mondrian_Z2", "mondrian_product",
           "shrink_asym", "mvp_pooled_asym", "mgoqt_pairs_diag", "oracle_mgoqt"]
NOM = 0.90


def declared_wgce(d):
    """{24 个小时} ∪ {观测轴=1 的组}；只对观测组等于真实组的情形定义。"""
    out = pd.Series(np.nan, index=d.index)
    dev = lambda c: (d[c] - NOM).abs()                                    # noqa: E731
    s4 = d["case"].isin(["S4", "S4-K5"])
    out[s4] = np.maximum.reduce([d.loc[s4, "wgce_hour"], dev("picp|Z1")[s4], dev("picp|Z2")[s4]])
    s1 = d["case"].isin(["S1", "S2", "S3-5", "S3-10", "S3-20"])
    out[s1] = np.maximum(d.loc[s1, "wgce_hour"], dev("picp|高风险 Z1=1")[s1])
    s0 = d["case"] == "S0"
    out[s0] = np.maximum(d.loc[s0, "wgce_hour"], dev("picp|Z1=1")[s0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    a = ap.parse_args()
    d = pd.read_csv(os.path.join(a.run_dir, "sim_results.csv"), encoding="utf-8-sig")
    d["wgce_declared"] = declared_wgce(d)

    print("声明组 WGCE（小时 ∪ 交给校准器的组；均值 ± 标准差，20 次重复）")
    cases = list(dict.fromkeys(d["case"]))
    tab = (d.groupby(["case", "method"])["wgce_declared"].agg(["mean", "std"])
           .dropna().reset_index())
    for c in cases:
        t = tab[tab["case"] == c].sort_values("mean")
        if t.empty:
            continue
        cells = "  ".join(f"{r.method}={r['mean']:.1%}±{r['std']:.1%}" for _, r in t.iterrows())
        print(f"  {c:6s} {cells}")

    rows = []
    for c in cases:
        g = d[d["case"] == c]
        for metric in ("wgce_declared", "wgce_joint", "joint_mean"):
            p = g.pivot(index="rep", columns="method", values=metric)
            if MAIN not in p or p[MAIN].isna().all():
                continue
            for comp in COMPARE:
                if comp not in p:
                    continue
                diff = (p[MAIN] - p[comp]).dropna()
                n = len(diff)
                m, se = diff.mean(), diff.std(ddof=1) / np.sqrt(n)
                h = stats.t.ppf(0.975, n - 1) * se if n > 1 and se > 0 else 0.0
                rows.append({"case": c, "metric": metric, "vs": comp, "n": n,
                             "diff_pp": 100 * m, "ci_lo_pp": 100 * (m - h), "ci_hi_pp": 100 * (m + h),
                             "main_better": int((diff < 0).sum()), "tie": int((diff == 0).sum())})
    r = pd.DataFrame(rows)
    out = os.path.join(a.run_dir, "summary_paired.csv")
    r.to_csv(out, index=False, encoding="utf-8-sig")

    print(f"\n主算法 {MAIN} 减对照（pp，负数 = 主算法更好；[95% t 区间]；主算法占优的重复数）")
    for metric, lab in (("wgce_declared", "声明组 WGCE"), ("joint_mean", "联合平均偏差"),
                        ("wgce_joint", "联合 WGCE（含未声明格子）")):
        print(f"\n  ── {lab}")
        sub = r[r["metric"] == metric]
        for c in cases:
            s = sub[sub["case"] == c]
            if s.empty:
                continue
            cells = "  ".join(f"{x.vs}:{x.diff_pp:+.1f}[{x.ci_lo_pp:+.1f},{x.ci_hi_pp:+.1f}]"
                              f"{x.main_better}/{x.n}" for x in s.itertuples())
            print(f"  {c:6s} {cells}")
    print(f"\n成对比较 → {out}")


if __name__ == "__main__":
    main()
