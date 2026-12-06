"""任务 10（R68 (h)）：仿真 S4-K5 用原种子、两种参数模式重跑，声明组 WGCE 纳入 Z1–Z5。

原 sim_summary 的声明组 WGCE 在 S4-K5 上只取 {24 小时} ∪ {Z1, Z2}，漏了交给校准器的 Z3–Z5。
这里逐重复复现 sim_exp2.one_rep（同一随机种子、同一基础预测、同一参数），评估格另加 Z3、Z4、Z5（S4-K5 无误判，
观测组即真实组），并保存各格样本数与异常区间计数。先核对：按原评估格得到的指标必须与原 sim_results.csv 一致。
dev 模式的参数由 sim_exp2.tune_case 在独立开发重复上重新选出（确定性种子），并与原 manifest 中的参数核对。
声明组上的成对比较与 sim_summary 同法：20 次重复的差值均值、t 区间、主算法占优次数。
dev 与 frozen 两模式共用同一批 20 条评价轨迹，不是 40 次独立重复。
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

from . import common as CM
from . import sets as ST

CASE = "S4-K5"
MAIN = "mgoqt_dual_asym"
NOM = 0.90


def one_rep(rep, params):
    import sim_exp2 as S
    spec = S.case_spec(CASE)
    rng = np.random.default_rng(10_000 * S.ALL_CASES.index(CASE) + rep)
    sim = S.simulate(spec, rng)
    lo, med, hi = S.base_forecast(sim["y"])
    ctx = S.context(sim, lo, med, hi)
    a, e, y = ctx["s"], sim["y"].shape[0], sim["y"]
    cm0 = S.cells(sim, spec)
    cm = {**cm0, **{f"Z{k + 1}": sim["Z_true"][k] for k in range(2, len(sim["Z_true"]))}}
    rows = []
    for m in S.methods_for(ctx):
        L, U = S.apply(m, params.get(m), ctx)
        orig = S.evaluate(L, U, y, cm0, a, e, spec)
        full = S.evaluate(L, U, y, cm, a, e, spec)
        Ls, Us, kind = ST.as_sets(L[a:e], U[a:e])
        v = np.isfinite(y[a:e])
        decl = max([full["wgce_hour"]] + [abs(full[f"picp|Z{k}"] - NOM) for k in range(1, 6)])
        rows.append({"rep": rep, "method": m, **{f"orig|{k}": v_ for k, v_ in orig.items()},
                     **{k: v_ for k, v_ in full.items() if k.startswith("picp|Z") or k == "wgce_hour"},
                     **{f"n|Z{k}": int(cm[f"Z{k}"][a:e].sum()) for k in range(1, 6)},
                     "wgce_declared_K5": decl,
                     "wgce_declared_Z12": max(full["wgce_hour"], abs(full["picp|Z1"] - NOM), abs(full["picp|Z2"] - NOM)),
                     "n_empty": int((v & (kind == ST.EMPTY)).sum()), "n_unbounded": int((v & (kind == ST.UNB)).sum()),
                     "n_nan": int((v & (kind == ST.NAN)).sum())})
    return rows


def paired(df, metric):
    p = df.pivot(index="rep", columns="method", values=metric)
    out = []
    for comp in p.columns:
        if comp == MAIN:
            continue
        d = (p[MAIN] - p[comp]).dropna()
        n = len(d)
        mu, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
        h = stats.t.ppf(0.975, n - 1) * se if n > 1 and se > 0 else 0.0
        out.append({"metric": metric, "vs": comp, "n": n, "diff_pp": 100 * mu, "ci_lo_pp": 100 * (mu - h),
                    "ci_hi_pp": 100 * (mu + h), "main_better": int((d < 0).sum())})
    return out


def check_against_original(df, mode):
    runs = sorted(glob.glob(os.path.join(CM.RUNS, f"exp2_sim_{mode}_*")))
    if not runs:
        return "没有原运行目录，未核对"
    old = pd.read_csv(os.path.join(runs[-1], "sim_results.csv"), encoding="utf-8-sig")
    old = old[old["case"] == CASE].set_index(["rep", "method"])
    new = df.set_index(["rep", "method"])
    cols = [c for c in old.columns if c.startswith(("picp|", "wgce_", "joint_mean")) and f"orig|{c}" in new.columns]
    worst = 0.0
    for c in cols:
        a = old[c].reindex(new.index)
        b = new[f"orig|{c}"]
        diff = (a - b).abs().max()
        worst = max(worst, float(diff) if pd.notna(diff) else 0.0)
    return f"与 {os.path.basename(runs[-1])} 比较 {len(cols)} 列，最大绝对差 {worst:.2e}"


def run(markets=None, out=None, reps=20, n_jobs=1, **_):
    import sim_exp2 as S
    fz = S.load_frozen()
    summary, all_rows, checks = [], [], {}
    for mode in ("dev", "frozen"):
        if mode == "dev":
            params = S.tune_case(CASE, fz)[1]
            ms = sorted(glob.glob(os.path.join(CM.RUNS, "exp2_sim_dev_*", "manifest.json")))
            if ms:
                old = json.load(open(ms[-1], encoding="utf-8"))["params"].get(CASE)
                checks["dev_params_match"] = (old == json.loads(json.dumps(params, default=float))) if old else None
        else:
            params = S.frozen_params(fz)
        if n_jobs == 1:
            res = [one_rep(r, params) for r in range(reps)]
        else:
            from joblib import Parallel, delayed
            res = Parallel(n_jobs=n_jobs)(delayed(one_rep)(r, params) for r in range(reps))
        df = pd.DataFrame([x for rows in res for x in rows])
        df.insert(0, "mode", mode)
        checks[f"{mode}_reproduction"] = check_against_original(df, mode)
        all_rows.append(df)
        for metric in ("wgce_declared_K5", "wgce_declared_Z12"):
            for r in paired(df, metric):
                summary.append({"mode": mode, **r})
        tab = df.groupby("method")[["wgce_declared_Z12", "wgce_declared_K5"]].agg(["mean", "std"])
        print(f"\n  S4-K5 {mode}：声明组 WGCE（旧口径只含 Z1、Z2 → 新口径含 Z1–Z5），20 次重复均值 ± 标准差")
        for m, r in tab.iterrows():
            print(f"    {m:18s} {r[('wgce_declared_Z12', 'mean')]:6.2%} ± {r[('wgce_declared_Z12', 'std')]:5.2%}  →  "
                  f"{r[('wgce_declared_K5', 'mean')]:6.2%} ± {r[('wgce_declared_K5', 'std')]:5.2%}")
        print(f"    核对：{checks[f'{mode}_reproduction']}")
    CM.write_csv(pd.concat(all_rows), out, "s4k5_reps.csv")
    CM.write_csv(pd.DataFrame(summary), out, "s4k5_paired.csv")
    json.dump(checks, open(os.path.join(out, "checks.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2,
              default=str)
    return checks
