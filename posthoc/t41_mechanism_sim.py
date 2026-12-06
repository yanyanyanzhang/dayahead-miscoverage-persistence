"""任务 41（v9.36 R140）：在合成数据上演示第 2.3 节的"一个步长做两件事"。不使用任何市场数据。

设定：对每个交付小时 h（24 个小时独立、参数相同），标准化误差 z[t, h] = b[t] + ε[t, h]：
    b[t]     慢变水平，随机游走，增量标准差 σ_b ∈ {0, 0.02}，24 个小时共用
    ε[t, h]  短期偏差，AR(1)，系数 φ ∈ {0, 0.3, 0.6}，边际标准差 1
两侧分数 S_hi = z、S_lo = −z（基础区间即 ±1.645 处的阈值由校准器自行学习），全部时段有效。
每个设定 20 条序列（种子 0–19），每条 182 天暖启动 + 1,500 天评价。

校准器：只含小时项 OQT 在 v9.35 的 15 个小时步长（任务 33 的 HOUR_FINE）上，以及加入昨日失误项（γ_lag = 0.05）后的同样结果；
两者都用 lagmiss.eng_hour_lag1（γ_lag = 0 即只含小时项），与实证部分同一份代码。
指标：Δ（失误指示的转移，24 个小时合并）与区间得分（z 的尺度），对 20 条序列取平均。

事先写下的预期（R140），只用于判断演示是否与第 2.3 节一致，不作为论文的检验：
    E1  φ = 0 且 σ_b = 0 时，只含小时项在区间得分最优步长处的 |Δ| ≤ 1 pp（过大的步长会使失误交替，不计入）；
    E2  φ > 0 时，只含小时项在区间得分最优步长处的 Δ > 0，且随 φ 增大（σ_b 两个取值分别检查）；
    E3  加入昨日失误项后，区间得分最优步长处的 |Δ| ≤ 1 pp（全部 6 个设定）。
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import common as CM
from . import lagmiss as LM
from . import t23_temporal_effect as T23
from . import t33_benchmark_frontier as T33

SIGMA_B = (0.0, 0.02)
PHI = (0.0, 0.3, 0.6)
SEEDS = tuple(range(20))
WARM, N_EVAL = 182, 1500
GAMMA_LAG = 0.05
ALPHA = 0.10
TOL_E1, TOL_E3 = 1.0, 1.0


def simulate(sigma_b, phi, seed, warm=WARM, n_eval=N_EVAL):
    rng = np.random.default_rng(seed)
    T = warm + n_eval
    b = np.cumsum(rng.normal(0.0, sigma_b, T)) if sigma_b > 0 else np.zeros(T)
    eps = np.zeros((T, 24))
    sd = np.sqrt(1 - phi ** 2)
    eps[0] = rng.standard_normal(24)
    for t in range(1, T):
        eps[t] = phi * eps[t - 1] + sd * rng.standard_normal(24)
    return b[:, None] + eps


def evaluate_path(z, gamma_hour, gamma_lag, warm=WARM, alpha=ALPHA):
    ex = np.ones(z.shape, bool)
    C_lo, C_hi, _ = LM.eng_hour_lag1(-z, z, ex, warm, gamma_hour, gamma_lag, warm, alpha / 2)
    L, U = -C_lo[warm:], C_hi[warm:]
    zz = z[warm:]
    miss = (zz < L) | (zz > U)
    d = T23.clustering(T23.transitions(miss, np.ones(miss.shape, bool)))[0]
    isc = (U - L) + (2 / alpha) * np.maximum(L - zz, 0) + (2 / alpha) * np.maximum(zz - U, 0)
    return 100 * d, float(isc.mean()), float(miss.mean())


def run_grid(sigmas=SIGMA_B, phis=PHI, seeds=SEEDS, steps=T33.HOUR_FINE, n_eval=N_EVAL):
    rows = []
    for sb in sigmas:
        for ph in phis:
            for sd in seeds:
                z = simulate(sb, ph, sd, n_eval=n_eval)
                for gl in (0.0, GAMMA_LAG):
                    for gh in steps:
                        d, is_, mr = evaluate_path(z, gh, gl)
                        rows.append({"sigma_b": sb, "phi": ph, "seed": sd, "gamma_lag": gl, "gamma_hour": gh,
                                     "delta_pp": d, "is": is_, "miss_rate": mr})
    return pd.DataFrame(rows)


def summarize(df):
    m = df.groupby(["sigma_b", "phi", "gamma_lag", "gamma_hour"], as_index=False)[["delta_pp", "is", "miss_rate"]].mean()
    opt = m.loc[m.groupby(["sigma_b", "phi", "gamma_lag"])["is"].idxmin()].reset_index(drop=True)
    return m, opt


def expectations(m, opt):
    base = opt[(opt["sigma_b"] == 0) & (opt["phi"] == 0) & (opt["gamma_lag"] == 0)]
    e1 = bool(len(base) == 1 and abs(float(base["delta_pp"].iloc[0])) <= TOL_E1)
    e2 = {}
    for sb in sorted(opt["sigma_b"].unique()):
        o = opt[(opt["sigma_b"] == sb) & (opt["gamma_lag"] == 0)].sort_values("phi")
        pos = o[o["phi"] > 0]
        e2[str(sb)] = bool((pos["delta_pp"] > 0).all() and np.all(np.diff(o["delta_pp"].to_numpy()) > 0))
    lag = opt[opt["gamma_lag"] > 0]
    e3 = bool((lag["delta_pp"].abs() <= TOL_E3).all())
    holds = e1 and all(e2.values()) and e3
    return {"E1": e1, "E2": e2, "E3": e3, "consistent_with_section_2_3": holds,
            "wording": ("加一句并引用附录图" if holds else "第 2.3 节的语气降为一种解释，附录如实报告")}


def figure(m, opt, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import figstyle as S
        S.setup()
        cols = {0.0: S.SW["ice_blue"], 0.3: S.SW["lake_blue"], 0.6: S.SW["deep_sea"]}
        lagc = "#8E86D6"
    except Exception:
        cols, lagc = {0.0: "#A5CDE2", 0.3: "#5FA3CB", 0.6: "#006BAD"}, "#8E86D6"
    fig, axs = plt.subplots(2, 2, figsize=(6.3, 4.2), sharex=True)
    for j, sb in enumerate(sorted(m["sigma_b"].unique())):
        for ph in sorted(m["phi"].unique()):
            for gl, ls in ((0.0, "-"), (GAMMA_LAG, "--")):
                x = m[(m["sigma_b"] == sb) & (m["phi"] == ph) & (m["gamma_lag"] == gl)].sort_values("gamma_hour")
                c = cols.get(ph, "#555555") if gl == 0 else lagc
                lab = (f"φ = {ph}" if gl == 0 else ("with lag term" if ph == max(m["phi"]) else None))
                axs[0, j].plot(x["gamma_hour"], x["delta_pp"], ls=ls, color=c, lw=1.0, label=lab)
                axs[1, j].plot(x["gamma_hour"], 100 * (x["is"] / x["is"].min() - 1), ls=ls, color=c, lw=1.0)
        axs[0, j].set_title(f"σ_b = {sb}", loc="left")
        axs[0, j].axhline(0, color="#999999", lw=0.6)
    for ax in axs.ravel():
        ax.set_xscale("log")
    axs[0, 0].set_ylabel("Δ (pp)")
    axs[1, 0].set_ylabel("Interval score above\nminimum of path (%)")
    for ax in axs[1]:
        ax.set_xlabel("Hour step")
        ax.set_ylim(-0.5, 10)
    axs[0, 0].legend(fontsize=6.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig_mechanism_sim.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def run(markets=None, out=".", **_):
    df = run_grid()
    m, opt = summarize(df)
    v = expectations(m, opt)
    CM.write_csv(df, out, "sim_runs.csv")
    CM.write_csv(m, out, "sim_mean.csv")
    CM.write_csv(opt, out, "sim_is_optimum.csv")
    json.dump(v, open(os.path.join(out, "verdict.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    figure(m, opt, out)
    print(opt.to_string(index=False))
    print(json.dumps(v, ensure_ascii=False, indent=1))
    return v
