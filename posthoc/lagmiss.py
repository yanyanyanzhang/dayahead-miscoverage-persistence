"""昨日失误族 lag1（v9.35 R127a）：只含小时项的 OQT，加两个由校准器自己上一天的失误决定的组。

两侧（下界 lo、上界 hi）在同一个日循环里运行，每侧有自己的系数：

    c_lo[t, h] = θ_hour,lo[h] + θ_same,lo · g_lo[t, h] + θ_opp,lo · g_hi[t, h]
    c_hi[t, h] = θ_hour,hi[h] + θ_same,hi · g_hi[t, h] + θ_opp,hi · g_lo[t, h]

    g_lo[t, h] = 1{同一交付小时在第 t−1 天低于下界}，g_hi[t, h] = 1{同一交付小时在第 t−1 天高于上界}

更新与 calib.eng_mgoqt_pooled 相同（Eq. 6–7），每侧：
    e[t, h]  = 1{S[t, h] > c[t, h]} − α/2               （只在有效时段；其余为 0）
    θ_hour  += γ_hour · e[t]
    θ_same  += γ_lag  · Σ_h g_same[t, h] · e[t, h]
    θ_opp   += γ_lag  · Σ_h g_opp[t, h]  · e[t, h]

为什么每侧要两个组：Δ 按「任一侧」失误计算。若每侧只有同侧组，Eq. (8) 只把「昨天同侧失误后今天同侧失误」
的频率拉到 α/2；持续的偏差会让另一侧在这些日子里过覆盖，于是失误之后的总失误率低于 α，Δ 变负（合成数据上
约 −3 至 −10 pp）。加上异侧组后，失误之后两侧各自被拉到 α/2，总失误率回到 α。这一点是在合成数据的单元测试
中发现的，早于任何真实数据上的运行（见 docs/protocol_v9.35.md R127a）。

g 由第 t−1 天实际发布的阈值与第 t−1 天的分数决定。第 t−1 天的价格在第 t 天区间发布之前已经公布，
因此不构成前视。暖启动重放中 g 按同一规则逐日生成，重放第一天 g = 0。

不修改任何锁定文件（calib.py、exp1.py、evalstats.py、make_table1.py），只复用其中的函数。
γ_lag = 0 时两侧互不影响，且与 calib.eng_mgoqt_pooled（空组族）逐元素相同；tests/test_lagmiss.py 检查这一点。
"""

from __future__ import annotations

import numpy as np

ALPHA = 0.10
GAMMA_LAG_GRID = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5)          # R124：γ_hour ∈ H × γ_lag ∈ 本网格，共 42 个配置
SIDES = ("lo", "hi")


def eng_hour_lag1(S_lo, S_hi, exists, start, gamma_hour, gamma_lag, window, level):
    """两侧联合引擎。level 为每侧目标漏覆盖（α/2）。返回 (C_lo, C_hi, info)。

    C_lo、C_hi : T × 24 的阈值，start 之前与不存在的时段为 NaN（与 eng_mgoqt_pooled 相同）。
    info       : g_lo、g_hi       — 第 t 天的组成员（T × 24，布尔，从暖启动起点 a0 起有定义）；
                 tau_lo、tau_hi   — 第 t 天实际使用的阈值（T × 24，从 a0 起有定义，含暖启动重放）；
                 theta            — 第 t 天发布区间时的 (θ_same,lo, θ_opp,lo, θ_same,hi, θ_opp,hi)（T × 4，start 之前为 NaN）；
                 a0               — 暖启动起点。
    """
    import calib as K

    S = {"lo": S_lo, "hi": S_hi}
    ok = {k: exists & np.isfinite(S[k]) for k in SIDES}
    a0 = max(0, start - window)
    hour = {}
    for k in SIDES:
        hour[k] = np.array([K.conformal_q(S[k][a0:start, h], level) for h in range(24)])
        if not np.isfinite(hour[k]).all():
            raise ValueError("lag1 初始化窗口内分数不足")
    T = S_lo.shape[0]
    opp = {"lo": "hi", "hi": "lo"}
    th_same = {"lo": 0.0, "hi": 0.0}
    th_opp = {"lo": 0.0, "hi": 0.0}
    g = {k: np.zeros((T, 24), bool) for k in SIDES}
    tau_all = {k: np.full((T, 24), np.nan) for k in SIDES}
    C = {k: np.full((T, 24), np.nan) for k in SIDES}
    TH = np.full((T, 4), np.nan)

    for t in range(a0, T):
        miss = {}
        tau = {}
        for k in SIDES:
            # γ_lag = 0 时两项系数恒为 0.0，tau 与 hour 逐位相同
            tau[k] = hour[k] + (th_same[k] * g[k][t] + th_opp[k] * g[opp[k]][t])
            tau_all[k][t] = tau[k]
            if t >= start:
                C[k][t, exists[t]] = tau[k][exists[t]]
            miss[k] = ok[k][t] & (S[k][t] > tau[k])
        if t >= start:
            TH[t] = (th_same["lo"], th_opp["lo"], th_same["hi"], th_opp["hi"])
        for k in SIDES:
            e = np.where(ok[k][t], miss[k].astype(float) - level, 0.0)
            hour[k] = hour[k] + gamma_hour * e
            th_same[k] = th_same[k] + gamma_lag * float(e[g[k][t]].sum())
            th_opp[k] = th_opp[k] + gamma_lag * float(e[g[opp[k]][t]].sum())
        if t + 1 < T:
            for k in SIDES:
                g[k][t + 1] = miss[k]                 # 第 t 天收盘后确定，作用于第 t+1 天
    info = {"g_lo": g["lo"], "g_hi": g["hi"], "tau_lo": tau_all["lo"], "tau_hi": tau_all["hi"],
            "theta": TH, "theta_cols": ("same_lo", "opp_lo", "same_hi", "opp_hi"), "a0": a0}
    return C["lo"], C["hi"], info


def calibrate_lag1(score, start, gamma_hour, gamma_lag, window=182, alpha=ALPHA):
    """返回 (L, U, info)；每侧目标漏覆盖 α/2。"""
    C_lo, C_hi, info = eng_hour_lag1(score.S_lo, score.S_hi, score.exists, start,
                                     gamma_hour, gamma_lag, window, alpha / 2)
    L, U = score.interval(C_lo, C_hi)
    info = dict(info, C_lo=C_lo, C_hi=C_hi)
    return L, U, info


def hour_lag1(D, prm, s, gamma_hour=None, gamma_lag=None, alpha=ALPHA):
    """与 T20.hour_only 相同的入口与参数约定（缩放分数、182 天暖启动）。

    prm 为冻结参数字典（含 window，可能含 gamma_hour、gamma_group、gamma）；显式给出的 gamma_hour 优先。
    gamma_lag 必须显式给出（lag1 没有冻结值）。
    """
    import exp1 as E1

    if gamma_lag is None:
        raise ValueError("lag1 须显式给出 gamma_lag（网格见 GAMMA_LAG_GRID）")
    p = dict(prm)
    gh = p.pop("gamma_hour", None)
    p.pop("gamma_group", None)
    g = p.pop("gamma", None)
    gh = gamma_hour if gamma_hour is not None else (gh if gh is not None else g)
    window = p.pop("window", 182)
    return calibrate_lag1(E1.make_score(D, "scaled", E1.MAIN), s, gh, gamma_lag, window=window, alpha=alpha)
