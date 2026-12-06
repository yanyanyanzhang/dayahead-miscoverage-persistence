"""DtACI（v9.37 R147）：Gibbs & Candès (2024, JMLR 25(162)) 的算法 2，逐小时、逐侧运行。

参数按原文第 3、4 节：
    步长集合  γ ∈ {0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128}
    区间长度  |I| = 500
    σ = 1/(2|I|)
    η = sqrt(3/|I|) · sqrt((log(k|I|) + 2) / ((1−α)² α²))，α 为该侧的目标漏覆盖率
输出  ᾱ_t = Σ p_t^i α_t^i（算法 2，不随机抽取专家）。
分位与越界处理与 calib.eng_aci 相同（calib._level_q），所以只有一个专家时与 ACI 逐元素一致。
时点：第 t 天的阈值由第 t−1 天收盘后的状态给出；第 t 天价格公布后更新，与其余方法相同。
只读冻结参数（窗口取冻结 ACI 的窗口），不在任何数据上选参。
"""

from __future__ import annotations

import math

import numpy as np

GAMMAS = (0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128)
I_LEN = 500


def weights_params(level, k, I=I_LEN):
    sigma = 1.0 / (2 * I)
    eta = math.sqrt(3.0 / I) * math.sqrt((math.log(k * I) + 2.0) / ((1.0 - level) ** 2 * level ** 2))
    return sigma, eta


def beta_of(s_sorted, score):
    """β_t：使 score ≤ Quantile(1−β) 成立的最大 β，与 _level_q 的分位定义一致。"""
    n = len(s_sorted)
    return 1.0 - float(np.searchsorted(s_sorted, score, side="left")) / (n + 1)


def pinball(beta, theta, level):
    return level * (beta - theta) - np.minimum(0.0, beta - theta)


def eng_dtaci(S, exists, start, level, window, min_n=None, gammas=GAMMAS, I=I_LEN):
    """返回 (C, info)。C 与 S 同形；未输出的时段为 NaN。"""
    import calib as K
    min_n = min_n or window // 2
    gam = np.asarray(gammas, float)
    k = len(gam)
    sigma, eta = weights_params(level, k, I)
    T, H = S.shape
    C = np.full(S.shape, np.nan)
    a = np.full((H, k), float(level))
    w = np.ones((H, k))
    clipped = 0
    for t in range(start, T):
        win = S[max(0, t - window):t]
        for h in range(H):
            s = win[:, h]
            if not exists[t, h] or np.isfinite(s).sum() < min_n:
                continue
            p = w[h] / w[h].sum()
            abar = float(p @ a[h])
            C[t, h], c = K._level_q(s, abar)
            clipped += c
            if not np.isfinite(S[t, h]):
                continue
            ss = np.sort(s[np.isfinite(s)])
            ce = np.array([K._level_q(ss, x)[0] for x in a[h]])
            beta = beta_of(ss, S[t, h])
            wb = w[h] * np.exp(-eta * pinball(beta, a[h], level))
            tot = wb.sum()
            w[h] = (1.0 - sigma) * wb + tot * sigma / k
            w[h] /= w[h].sum()
            a[h] = a[h] + gam * (level - (S[t, h] > ce).astype(float))
    return C, {"clipped": clipped, "sigma": sigma, "eta": eta, "k": k}
