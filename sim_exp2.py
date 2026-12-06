"""
sim_exp2.py — 实验 2：可控仿真，隔离状态校准机制（方案第八节，RQ1 / RQ3）
==========================================================================
    python sim_exp2.py                       # 全部情形，每种 20 次重复
    python sim_exp2.py --reps 3 --cases S1,S4  # 快速试跑
    python sim_exp2.py --n-jobs 8

数据生成（方案原文）：Y_t = 0.6·Y_{t−1} + 2·sin(2πt/24) + σ(R_t)·ε_t，ε_t ~ t_5；
状态由可观测的二元特征 Z_k 决定，Z_k 为带持续性的两状态马尔可夫链（逐小时切换）。

情形
    S0      σ 恒为 1                                    负对照：复杂方法是否无故加宽
    S1      Z1=0 → σ=1，Z1=1 → σ=3，高风险占 20%        状态信息能否改善组内校准
    S2      同 S1，评估期中点高风险 σ 由 3 变为 5         在线方法对漂移的恢复速度
    S3-5/10/20  同 S1，高风险占比 5% / 10% / 20%        稀疏状态下的稳定性
    S4      Z1、Z2 独立（各占 30%），σ = 1 / 1.5 / 4（都不在 / 只在其一 / 交集）
                                                        重叠组相对互斥分组是否必要
    S4-K5   同 S4，另加 3 个与 σ 无关的观测轴（共 5 轴，对应真实数据的 5 个 G_D 轴）
                                                        轴数增加时乘积划分是否变稀疏
    S5-0/10/30  同 S1，校准器看到的 Z1 带 0% / 10% / 30% 逐小时误判
                                                        分组不准时的稳健性

基础预测器：逐小时线性分位数回归（特征：截距、前一日最后一小时的价格），只用训练段，
不知道状态——因而状态间天然误校准。方案原文写「简单的分位数 MLP」；这里改用线性分位数
回归，理由是真实条件均值对 y_last 本就是线性的（0.6^{h+1}），MLP 只会增加训练噪声而
不改变机制，且 20 次 × 11 种情形需要确定性、可复现的基础预测。须写进 v9 修订记录。

超参数（--params）：
    dev（主）    每种情形另生成一个独立的「开发重复」（不参与评估），每个方法用 exp1 的同一网格、
                 同一准则（平均区间得分）选参——每个方法都得到同等的最佳机会；
    frozen       直接使用 DE 已冻结的参数（exp1_calib_DE_scaled.json），作稳健性。
分数为 scaled（v9 0.2）。分组方法只看观测到的 Z（S5 中带误判）；
两个理想参照只用于参照（方案原文要求）：oracle_mondrian 按真实隐状态划分；
oracle_mgoqt 为主算法换成真实隐状态的各水平作组——它与主算法之差就是「不知道真实状态」的代价。
机制诊断臂 mgoqt_pairs_diag（S4 / S4-K5）：主算法的组族加上观测轴的两两交集。它不是候选方法
（候选集已按 v9 R12 冻结），只用来检验「交集欠覆盖是否源于可加的组函数类」这一机制解释。
乘积划分 Mondrian（Z 的全部组合为互斥类）是事先加入的对照：它在轴数少时可与多组方法相当，
这一点须如实报告。

时间线（天）：训练 365 → 历史 365（只产出基础预测与分数，供滚动窗口与暖启动）→ 评估 540。
校准器状态在评估起点初始化，与真实实验「状态起点 = 评估起点」一致。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor

import calib as K

ROOT = os.path.dirname(os.path.abspath(__file__))
FROZEN = os.path.join(ROOT, "data", "splits", "exp1_calib_DE_scaled.json")
RUNS = os.path.join(ROOT, "data", "meta", "runs")
ALPHA = K.ALPHA
N_TRAIN, N_HIST, N_EVAL = 365, 365, 540
QS = (0.05, 0.5, 0.95)
MEAN_DWELL = 48                                # 高风险状态平均持续 48 小时


# ================================================================ 情形定义
def case_spec(name):
    base = {"pi": [0.2], "sigma": "s1", "shift": False, "noise": 0.0, "n_axes": 1}
    if name == "S0":
        return {**base, "sigma": "flat"}
    if name == "S1":
        return base
    if name == "S2":
        return {**base, "shift": True}
    if name.startswith("S3-"):
        return {**base, "pi": [int(name[3:]) / 100]}
    if name == "S4":
        return {**base, "pi": [0.3, 0.3], "sigma": "s4", "n_axes": 2}
    if name == "S4-K5":
        return {**base, "pi": [0.3, 0.3, 0.3, 0.3, 0.3], "sigma": "s4", "n_axes": 5}
    if name.startswith("S5-"):
        return {**base, "noise": int(name[3:]) / 100}
    raise ValueError(name)


ALL_CASES = ["S0", "S1", "S2", "S3-5", "S3-10", "S3-20", "S4", "S4-K5", "S5-0", "S5-10", "S5-30"]


def markov(n, pi, rng, dwell=MEAN_DWELL):
    """两状态马尔可夫链：状态 1 平均持续 dwell 小时，平稳占比 pi。"""
    b = 1.0 / dwell
    a = b * pi / (1 - pi)
    z = np.zeros(n, bool)
    z[0] = rng.random() < pi
    u = rng.random(n)
    for t in range(1, n):
        z[t] = (u[t] >= b) if z[t - 1] else (u[t] < a)
    return z


def simulate(spec, rng):
    n_days = N_TRAIN + N_HIST + N_EVAL
    burn = 48
    n = n_days * 24 + burn
    Z = [markov(n, p, rng) for p in spec["pi"]]
    if spec["sigma"] == "flat":
        sig = np.ones(n)
        hidden = np.zeros(n, int)
    elif spec["sigma"] == "s1":
        sig = np.where(Z[0], 3.0, 1.0)
        hidden = Z[0].astype(int)
        if spec["shift"]:
            t_shift = burn + (N_TRAIN + N_HIST + N_EVAL // 2) * 24
            sig[t_shift:] = np.where(Z[0][t_shift:], 5.0, 1.0)
    else:                                                   # s4：σ 只由 Z1、Z2 决定
        k = Z[0].astype(int) + Z[1].astype(int)
        sig = np.choose(k, [1.0, 1.5, 4.0])
        hidden = k
    eps = rng.standard_t(5, size=n)
    y = np.zeros(n)
    t = np.arange(n)
    for i in range(1, n):
        y[i] = 0.6 * y[i - 1] + 2 * np.sin(2 * np.pi * t[i] / 24) + sig[i] * eps[i]
    sl = slice(burn, None)
    shape = (n_days, 24)
    obs = []
    for k, z in enumerate(Z):
        z = z[sl].copy()
        if k == 0 and spec["noise"] > 0:                      # 分类器误判：逐小时独立翻转
            z ^= rng.random(z.shape) < spec["noise"]
        obs.append(z.reshape(shape))
    return {"y": y[sl].reshape(shape), "sigma": sig[sl].reshape(shape),
            "hidden": hidden[sl].reshape(shape),
            "Z_true": [z[sl].reshape(shape) for z in Z], "Z_obs": obs}


# ================================================================ 基础预测器
def base_forecast(y):
    """逐小时线性分位数回归：只用训练段拟合；第 d 天的预测只用第 d−1 天最后一小时的价格。"""
    y_last = np.r_[np.nan, y[:-1, 23]]                       # 第 d 天可用的最新价格
    out = {q: np.full(y.shape, np.nan) for q in QS}
    tr = np.arange(1, N_TRAIN)
    for h in range(24):
        X = y_last[tr, None]
        for q in QS:
            m = QuantileRegressor(quantile=q, alpha=0.0, solver="highs").fit(X, y[tr, h])
            out[q][N_TRAIN:, h] = m.predict(y_last[N_TRAIN:, None])
    lo, med, hi = out[0.05], out[0.5], out[0.95]
    med = np.clip(med, lo, hi)
    return lo, med, np.maximum(hi, lo)


# ================================================================ 方法
def load_frozen():
    if not os.path.exists(FROZEN):
        raise SystemExit(f"缺少 {FROZEN}：仿真使用 DE 已冻结的超参数")
    return json.load(open(FROZEN, encoding="utf-8"))["chosen"]


def context(sim, lo, med, hi, eps=0.05):
    y = sim["y"]
    ex = np.isfinite(lo)
    sc = K.Score("scaled", lo, hi, np.where(ex, y, np.nan), ex, med=med, eps=eps)
    Zo = sim["Z_obs"]
    prod = np.zeros(y.shape, int)
    for k, z in enumerate(Zo):
        prod += z.astype(int) << k
    hid = sim["hidden"]
    s = N_TRAIN + N_HIST
    return {"sc": sc, "s": s, "horizon": y.shape[0] - s, "lo": lo, "hi": hi,
            "groups": {f"Z{k + 1}": z for k, z in enumerate(Zo)}, "Zo": Zo, "prod": prod,
            "hidden": hid, "oracle_groups": {f"R={k}": hid == k for k in np.unique(hid) if k > 0},
            # 机制诊断臂：观测轴 + 两两交集。不是候选方法（候选集已冻结），只用于说明
            # 「可加的组函数类表示不了交集上的额外风险，把交集放进组族即可」这一机制。
            "pair_groups": {**{f"Z{k + 1}": z for k, z in enumerate(Zo)},
                            **{f"Z{i + 1}∩Z{j + 1}": Zo[i] & Zo[j]
                               for i in range(len(Zo)) for j in range(i + 1, len(Zo))}}}


# 方法名 → 在 exp1 网格里对应的超参数族
PARAM_OF = {"aci_asym": "aci_asym", "rolling_cqr_asym": "rolling_cqr_asym",
            "mondrian_Z1": "mondrian_asym", "mondrian_Z2": "mondrian_asym",
            "mondrian_product": "mondrian_asym", "oracle_mondrian": "mondrian_asym",
            "shrink_asym": "shrink_asym", "mgoqt_dual_asym": "mgoqt_dual_asym",
            "oracle_mgoqt": "mgoqt_dual_asym", "mgoqt_pairs_diag": "mgoqt_dual_asym",
            "mvp_pooled_asym": "mvp_pooled_asym"}


def methods_for(ctx):
    ms = ["raw_qr", "rolling_cqr_asym", "aci_asym", "mondrian_Z1"]
    if len(ctx["Zo"]) > 1:
        ms += ["mondrian_Z2", "mondrian_product"]
    ms += ["shrink_asym", "mvp_pooled_asym", "mgoqt_dual_asym"]
    if len(ctx["Zo"]) > 1:
        ms.append("mgoqt_pairs_diag")
    return ms + ["oracle_mondrian", "oracle_mgoqt"]


def apply(method, prm, ctx):
    sc, s = ctx["sc"], ctx["s"]
    p = dict(prm or {})
    if method == "raw_qr":
        return ctx["lo"].copy(), ctx["hi"].copy()
    if method == "aci_asym":
        out = K.calibrate("aci", sc, start=s, **p)
    elif method == "rolling_cqr_asym":
        out = K.calibrate("rolling", sc, start=s, **p)
    elif method.startswith("mondrian_") or method == "oracle_mondrian":
        part = {"mondrian_Z1": ctx["Zo"][0].astype(int),
                "mondrian_Z2": ctx["Zo"][1].astype(int) if len(ctx["Zo"]) > 1 else None,
                "mondrian_product": ctx["prod"], "oracle_mondrian": ctx["hidden"]}[method]
        out = K.calibrate("mondrian", sc, start=s, part=part, **p)
    elif method == "shrink_asym":
        out = K.calibrate("shrink", sc, start=s, groups=ctx["groups"], **p)
    elif method in ("mgoqt_dual_asym", "oracle_mgoqt", "mgoqt_pairs_diag"):
        g = {"mgoqt_dual_asym": ctx["groups"], "oracle_mgoqt": ctx["oracle_groups"],
             "mgoqt_pairs_diag": ctx["pair_groups"]}[method]
        out = K.calibrate("mgoqt_pooled", sc, start=s, groups=g,
                          gamma_hour=p.pop("gamma_hour"), gamma_group=p.pop("gamma_group"), **p)
    elif method == "mvp_pooled_asym":
        out = K.calibrate("mvp", sc, start=s, groups=ctx["groups"], mode="pooled",
                          horizon=ctx["horizon"], seed=0, **p)
    else:
        raise ValueError(method)
    return out[0], out[1]


def tune_case(case, fz_frozen):
    """在一个独立的开发重复上，对每个方法用 exp1 的同一网格按平均区间得分选参（与真实实验同一准则）。"""
    import exp1 as E1                                   # 只读网格定义，不改动已冻结的代码
    spec = case_spec(case)
    rng = np.random.default_rng(10_000 * ALL_CASES.index(case) + 999_999)
    sim = simulate(spec, rng)
    lo, med, hi = base_forecast(sim["y"])
    ctx = context(sim, lo, med, hi)
    a, e, y = ctx["s"], sim["y"].shape[0], sim["y"]
    chosen = {}
    for m in methods_for(ctx):
        if m == "raw_qr":
            continue
        best = None
        for prm in E1.grid_for(PARAM_OF[m], "scaled"):
            L, U = apply(m, prm, ctx)
            v = np.isfinite(L[a:e])
            isc = K.interval_score(L[a:e], U[a:e], y[a:e])[v].mean()
            if best is None or isc < best[0]:
                best = (isc, prm)
        chosen[m] = best[1]
    return case, chosen


# ================================================================ 评估
def cells(sim, spec):
    Zt = sim["Z_true"]
    c = {"全体": np.ones(sim["y"].shape, bool)}
    if spec["sigma"] == "flat":
        c["Z1=1"] = Zt[0]
        c["Z1=0"] = ~Zt[0]
    elif spec["sigma"] == "s1":
        c["低风险 Z1=0"] = ~Zt[0]
        c["高风险 Z1=1"] = Zt[0]
    else:
        z1, z2 = Zt[0], Zt[1]
        c["都不在"] = ~z1 & ~z2
        c["只在 Z1"] = z1 & ~z2
        c["只在 Z2"] = ~z1 & z2
        c["交集 Z1∩Z2"] = z1 & z2
        c["Z1"] = z1
        c["Z2"] = z2
    return c


def evaluate(L, U, y, cellmap, a, e, spec):
    cov = (L[a:e] <= y[a:e]) & (y[a:e] <= U[a:e])
    v = np.isfinite(L[a:e])
    out = {}
    for name, m in cellmap.items():
        mm = m[a:e] & v
        out[f"picp|{name}"] = cov[mm].mean() if mm.any() else np.nan
        out[f"mpiw|{name}"] = (U[a:e] - L[a:e])[mm].mean() if mm.any() else np.nan
    hours = [abs(cov[:, h][v[:, h]].mean() - (1 - ALPHA)) for h in range(24)]
    grp = [abs(out[f"picp|{k}"] - (1 - ALPHA)) for k in cellmap if k != "全体"
           and np.isfinite(out[f"picp|{k}"])]
    out["wgce_hour"] = max(hours)
    out["wgce_cells"] = max(grp) if grp else np.nan
    out["wgce_joint"] = max(hours + grp)
    out["joint_mean"] = float(np.mean(hours + grp))
    if spec["shift"]:
        mid = a + N_EVAL // 2
        hi_ = [k for k in cellmap if k.startswith("高风险")][0]
        for lab, (s0, s1) in {"漂移后 0–60 天": (mid, mid + 60),
                              "漂移后 60 天以后": (mid + 60, e)}.items():
            m = cellmap[hi_][s0:s1] & np.isfinite(L[s0:s1])
            c = (L[s0:s1] <= y[s0:s1]) & (y[s0:s1] <= U[s0:s1])
            out[f"picp|高风险 {lab}"] = c[m].mean()
    return out


def one_rep(case, rep, params):
    """params: {方法名: 超参数}，来自逐情形开发重复选参（主）或 DE 冻结参数（稳健性）。"""
    spec = case_spec(case)
    rng = np.random.default_rng(10_000 * ALL_CASES.index(case) + rep)
    sim = simulate(spec, rng)
    lo, med, hi = base_forecast(sim["y"])
    ctx = context(sim, lo, med, hi)
    a, e = ctx["s"], sim["y"].shape[0]
    cm = cells(sim, spec)
    rows = []
    for m in methods_for(ctx):
        L, U = apply(m, params.get(m), ctx)
        rows.append({"case": case, "rep": rep, "method": m,
                     **evaluate(L, U, sim["y"], cm, a, e, spec)})
    return rows


def frozen_params(fz):
    return {m: fz[PARAM_OF[m]] for m in PARAM_OF}


# ================================================================ 主程序
ORDER = ["raw_qr", "rolling_cqr_asym", "aci_asym", "mondrian_Z1", "mondrian_Z2",
         "mondrian_product", "shrink_asym", "mvp_pooled_asym", "mgoqt_dual_asym",
         "mgoqt_pairs_diag", "oracle_mondrian", "oracle_mgoqt"]


def report(df, case):
    d = df[df["case"] == case].dropna(axis=1, how="all")
    cols = [c for c in d.columns if c.startswith("picp|")] + ["wgce_joint", "joint_mean"]
    mcols = [c for c in d.columns if c.startswith("mpiw|")]
    g = d.groupby("method")
    mean, sd = g[cols + mcols].mean(), g[cols + mcols].std()
    methods = [m for m in ORDER if m in mean.index]
    print(f"\n== {case} ==  （{d['rep'].nunique()} 次重复，均值 ± 标准差；名义覆盖 90%）")
    head = [c.split("|")[1] if "|" in c else {"wgce_joint": "联合WGCE", "joint_mean": "联合均"}[c]
            for c in cols]
    print(f"{'方法':18s}" + "".join(f"{h:>16s}" for h in head))
    for m in methods:
        cells_ = "".join(f"{mean.loc[m, c]:>9.1%}±{sd.loc[m, c]:<5.1%}" for c in cols)
        print(f"{m:18s}{cells_}")
    print(f"{'平均宽度':18s}" + "".join(f"{c.split('|')[1]:>16s}" for c in mcols))
    for m in methods:
        print(f"{m:18s}" + "".join(f"{mean.loc[m, c]:>10.2f}±{sd.loc[m, c]:<5.2f}" for c in mcols))


def mechanism_figure(df, case, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  （没有 matplotlib，跳过机制图）")
        return
    import warnings
    warnings.filterwarnings("ignore", message="Glyph")
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    d = df[df["case"] == case].dropna(axis=1, how="all")
    cell_names = [c.split("|")[1] for c in d.columns if c.startswith("picp|")
                  and c != "picp|全体" and not c.startswith("picp|高风险 漂移")
                  and c not in ("picp|Z1", "picp|Z2")]
    methods = [m for m in ["aci_asym", "mondrian_Z1", "mondrian_product", "shrink_asym",
                           "mgoqt_dual_asym", "oracle_mgoqt"] if m in set(d["method"])]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(len(cell_names))
    for i, m in enumerate(methods):
        dm = d[d["method"] == m]
        pc = np.array([dm[f"picp|{c}"].to_numpy() for c in cell_names])
        wc = np.array([dm[f"mpiw|{c}"].to_numpy() for c in cell_names])
        off = (i - len(methods) / 2) * 0.06
        ax1.errorbar(x + off, pc.mean(1), yerr=[pc.mean(1) - np.quantile(pc, 0.05, 1),
                                               np.quantile(pc, 0.95, 1) - pc.mean(1)],
                     fmt="o-", capsize=3, label=m)
        ax2.plot(x + off, wc.mean(1), "o-", label=m)
    ax1.axhline(1 - ALPHA, color="k", ls="--", lw=1)
    ax1.set_xticks(x, cell_names)
    ax1.set_ylabel("分组覆盖率（误差棒：重复间 5%–95%）")
    ax2.set_xticks(x, cell_names)
    ax2.set_ylabel("分组平均宽度")
    ax1.legend(fontsize=7)
    fig.suptitle(f"实验 2 机制图 {case}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=",".join(ALL_CASES))
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--params", default="dev", choices=["dev", "frozen"],
                    help="dev（主）：每种情形在独立的开发重复上用 exp1 同一网格按 IS 选参；"
                         "frozen（稳健性）：直接用 DE 冻结参数")
    a = ap.parse_args()
    fz = load_frozen()
    cases = a.cases.split(",")
    t0 = time.time()

    def par(fn, args):
        if a.n_jobs == 1:
            return [fn(*x) for x in args]
        from joblib import Parallel, delayed
        return Parallel(n_jobs=a.n_jobs, verbose=5)(delayed(fn)(*x) for x in args)

    if a.params == "dev":
        print(f"选参：{len(cases)} 种情形各用一个独立开发重复，网格与准则同 exp1（平均区间得分）")
        P = dict(par(tune_case, [(c, fz) for c in cases]))
    else:
        P = {c: frozen_params(fz) for c in cases}
    tasks = [(c, r, P[c]) for c in cases for r in range(a.reps)]
    print(f"实验 2 仿真：{len(cases)} 种情形 × {a.reps} 次重复 = {len(tasks)} 次；超参数：{a.params}")
    out = par(one_rep, tasks)
    df = pd.DataFrame([row for rows in out for row in rows])
    run = os.path.join(RUNS, f"exp2_sim_{a.params}_{_dt.datetime.now():%Y%m%d_%H%M%S}")
    os.makedirs(run, exist_ok=True)
    df.to_csv(os.path.join(run, "sim_results.csv"), index=False, encoding="utf-8-sig")
    for c in cases:
        report(df, c)
        if c in ("S1", "S4", "S4-K5", "S2"):
            mechanism_figure(df, c, os.path.join(run, f"mechanism_{c}.png"))
    json.dump({"cases": cases, "reps": a.reps, "params_mode": a.params, "params": P,
               "timeline_days": [N_TRAIN, N_HIST, N_EVAL],
               "run_at": _dt.datetime.now().isoformat(timespec="seconds"),
               "seconds": round(time.time() - t0)},
              open(os.path.join(run, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n用时 {time.time() - t0:.0f}s   结果 → {os.path.relpath(run, ROOT)}")


if __name__ == "__main__":
    main()
