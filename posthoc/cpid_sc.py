"""带 scorecasting 的 conformal PID（Angelopoulos, Candès & Tibshirani, 2023），v9.36 R132 (b)。

每一侧（下界 lo、上界 hi）、每个交付小时 h：

    c[t, h] = ŝ[t, h] + θ[t, h] + I[t, h]

    ŝ  预测项：线性分位回归（水平 1 − α/2），回归量为 R[t−1, h]、R[t−2, h]、R[t−7, h] 与 24 个小时虚拟变量
       （无截距）；滚动 182 天，从暖启动起点起每 7 天重拟合一次。24 个小时共用一个模型。
    θ  比例项：与 OQT 相同的规则 θ ← θ + η · e，e = 1{R > c} − α/2（只在有效时段）；
       初值为暖启动窗口 [a0, s) 内 R − ŝ 的共形分位，与 lag1 / hour_only 的初始化同一写法。
    I  积分项：与现有 CPI 基准（calib_ext.cpid_series）相同的饱和正切积分，
       I = K_I · tan((Σ 失误 − n · α/2) · ln(n+1) / (Csat · (n+1)))，n 为该小时已处理的有效天数；越界取 ±∞。

时点：第 t 天的 c 只用第 t−1 天及以前的分数（预测项的训练样本截至重拟合日的前一天）。
在线过程从 a0 = s − 182 开始，暖启动期间只推进、不输出（与其他引擎相同）。

K_I = 0 且 ŝ ≡ 0 时，本引擎与 hour_only（lagmiss.eng_hour_lag1，γ_lag = 0）逐元素相同；tests/test_cpid_sc.py 检查。
预测项不依赖 η、K_I，因此一个组合的 8 个设置共用同一组 ŝ（scorecasts）。
"""

from __future__ import annotations

import math

import numpy as np

ALPHA = 0.10
ETA_GRID = (0.01, 0.02, 0.05, 0.1)
KI_GRID = (0.0, 10.0)
SC_LAGS = (1, 2, 7)
SC_WINDOW = 182
REFIT = 7
WARM = 182
MIN_TRAIN_DAYS = 28


def _tan_sat(x):
    if x >= np.pi / 2:
        return np.inf
    if x <= -np.pi / 2:
        return -np.inf
    return math.tan(x)


def _design_rows(S, rows, lags):
    """rows 为天的下标数组；返回 X (len(rows)·24, len(lags)+24)。"""
    n = len(rows)
    cols = []
    for k in lags:
        lag = np.full((n, 24), np.nan)
        ok = rows - k >= 0
        lag[ok] = S[rows[ok] - k]
        cols.append(lag.reshape(-1, 1))
    dummies = np.tile(np.eye(24), (n, 1))
    return np.concatenate(cols + [dummies], axis=1)


def _fit_qr(X, y, q):
    import statsmodels.api as sm
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sm.QuantReg(y, X).fit(q=q, max_iter=5000)
    return np.asarray(res.params, float)


def scorecast(S, exists, start, level, window=SC_WINDOW, lags=SC_LAGS, refit=REFIT, warm=WARM, fit=None):
    """单侧预测项 ŝ（T × 24），从 a0 = start − warm 起有定义。返回 (ŝ, info)。"""
    import calib as K

    fit = fit or _fit_qr
    T = S.shape[0]
    a0 = max(0, start - warm)
    ok = np.asarray(exists, bool) & np.isfinite(S)
    shat = np.full(S.shape, np.nan)
    beta = None
    n_fit = n_fb = 0
    maxlag = max(lags)
    for t in range(a0, T):
        if (t - a0) % refit == 0:
            lo = max(maxlag, t - window)
            beta = None
            if t - lo >= MIN_TRAIN_DAYS:
                rows = np.arange(lo, t)
                X = _design_rows(S, rows, lags)
                y = S[lo:t].reshape(-1)
                m = ok[lo:t].reshape(-1) & np.isfinite(X).all(axis=1)
                if m.sum() >= MIN_TRAIN_DAYS * 12:
                    try:
                        beta = fit(X[m], y[m], 1 - level)
                        n_fit += 1
                    except Exception:                       # 不收敛时沿用退回规则
                        beta = None
        x = _design_rows(S, np.array([t]), lags)
        pred = x @ beta if beta is not None else np.full(24, np.nan)
        for h in np.flatnonzero(~np.isfinite(pred)):
            past = S[max(0, t - window):t, h][ok[max(0, t - window):t, h]]
            pred[h] = K.conformal_q(past, level) if len(past) >= 7 else 0.0
            n_fb += 1
        shat[t] = pred
    return shat, {"n_fit": n_fit, "n_fallback": n_fb}


def csat(Tin=1e9, delta=0.05):
    return (2 / np.pi) * (np.ceil(np.log(Tin) * delta) - (1 / np.log(Tin)))


def eng_cpid_sc(S, exists, start, level, eta, KI, shat, window=WARM, Tin=1e9, delta=0.05):
    """单侧引擎。shat 为预测项（T × 24，从 a0 起有限）。返回 (C, info)。"""
    import calib as K

    T = S.shape[0]
    a0 = max(0, start - window)
    ok = np.asarray(exists, bool) & np.isfinite(S)
    resid = S - shat
    theta = np.array([K.conformal_q(resid[a0:start, h], level) for h in range(24)])
    if not np.isfinite(theta).all():
        raise ValueError("cpid_sc 初始化窗口内分数不足")
    Cs = csat(Tin, delta)
    n_valid = np.zeros(24)
    misses = np.zeros(24)
    C = np.full(S.shape, np.nan)
    n_inf = 0
    for t in range(a0, T):
        if KI == 0:
            integ = np.zeros(24)
        else:
            integ = np.array([KI * _tan_sat((misses[h] - n_valid[h] * level) * np.log(n_valid[h] + 1)
                                            / (Cs * (n_valid[h] + 1))) for h in range(24)])
        tau = shat[t] + theta + integ
        if t >= start:
            ex = np.asarray(exists[t], bool)
            C[t, ex] = tau[ex]
            n_inf += int(np.isinf(tau[ex]).sum())
        miss = ok[t] & (S[t] > tau)
        e = np.where(ok[t], miss.astype(float) - level, 0.0)
        theta = theta + eta * e
        misses = misses + miss
        n_valid = n_valid + ok[t]
    return C, {"n_inf": n_inf, "Csat": float(Cs), "a0": a0}


def scorecasts(score, start, alpha=ALPHA, fit=None):
    """两侧的预测项；一个组合只算一次，供 8 个设置共用。"""
    lo, i_lo = scorecast(score.S_lo, score.exists, start, alpha / 2, fit=fit)
    hi, i_hi = scorecast(score.S_hi, score.exists, start, alpha / 2, fit=fit)
    return (lo, hi), {"lo": i_lo, "hi": i_hi}


def calibrate_cpid_sc(score, start, eta, KI, shat, alpha=ALPHA):
    """shat = (ŝ_lo, ŝ_hi)。返回 (L, U, info)，并按 CPI 的做法消除上下界交叉。"""
    C_lo, i_lo = eng_cpid_sc(score.S_lo, score.exists, start, alpha / 2, eta, KI, shat[0])
    C_hi, i_hi = eng_cpid_sc(score.S_hi, score.exists, start, alpha / 2, eta, KI, shat[1])
    L, U = score.interval(C_lo, C_hi)
    swap = np.isfinite(L) & np.isfinite(U) & (L > U)
    L2, U2 = np.where(swap, U, L), np.where(swap, L, U)
    return L2, U2, {"lo": i_lo, "hi": i_hi, "crossed": int(swap.sum())}
