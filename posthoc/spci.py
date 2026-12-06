"""SPCI（Xu & Xie, 2023），按本文设定改写（v9.36 R132 (a)）。

每一侧（下界 lo、上界 hi）一个分位回归森林，预测缩放分数 R[t, h] 的 1 − α/2 分位数，预测值直接作为阈值 c[t, h]：

    特征   同一交付小时最近 p 天的分数 R[t−1, h], …, R[t−p, h]，加交付小时（整数特征）
    样本   滚动窗口 [t − w, t) 内全部有效时段（24 个小时共用一个模型）
    重拟合 从校准起点 s 起每 REFIT = 7 天在滚动窗口上重新拟合一次，其间逐日预测

时点：第 t 天的阈值只用第 t−1 天及以前的分数；模型的训练样本截至重拟合日的前一天。
与原文的差别（写入论文附录 A.3）：两侧分开且不优化 β；24 个小时共用一个模型；每 7 天重拟合。
特征不全（如夏令时缺失的小时）或训练样本不足时，阈值沿用该小时上一天的值；该小时尚无阈值时，取窗口内
该小时分数的共形分位（与 lag1 的初始化同一函数）。这两种退回只在数据缺口处发生，次数写入 info。

不修改任何锁定文件；随机性只来自森林，random_state 固定。
"""

from __future__ import annotations

import numpy as np

ALPHA = 0.10
WINDOWS = (182, 365)
LAGS = (1, 2, 7)
REFIT = 7
MIN_TRAIN_DAYS = 28
QRF_PARAMS = {"n_estimators": 100, "min_samples_leaf": 20, "max_features": 1.0, "random_state": 0}


def default_model(n_jobs=1):
    from quantile_forest import RandomForestQuantileRegressor
    return RandomForestQuantileRegressor(n_jobs=n_jobs, **QRF_PARAMS)


def lag_stack(S, p):
    """(T, 24, p)：第 k 列为 S 向后平移 k+1 天（前 k+1 天为 NaN）。"""
    T = S.shape[0]
    out = np.full((T, 24, p), np.nan)
    for k in range(1, p + 1):
        out[k:, :, k - 1] = S[:-k]
    return out


def design(lagS, rows):
    """rows 为天的切片；返回 (X, 行对应的 (天, 小时))，X 的列为 p 个滞后与交付小时。"""
    L = lagS[rows]
    n, _, p = L.shape
    hours = np.broadcast_to(np.arange(24, dtype=float), (n, 24))
    return np.concatenate([L.reshape(-1, p), hours.reshape(-1, 1)], axis=1)


def predict_q(model, X, q):
    y = model.predict(X, quantiles=float(q))
    return np.asarray(y, float).reshape(-1)


def eng_spci(S, exists, start, level, window, lags, refit=REFIT, model_factory=None, n_jobs=1):
    """单侧引擎。返回 (C, info)；C 为 T × 24 的阈值，start 之前与不存在的时段为 NaN。"""
    import calib as K

    make = model_factory or (lambda: default_model(n_jobs))
    T = S.shape[0]
    ok = np.asarray(exists, bool) & np.isfinite(S)
    lagS = lag_stack(S, lags)
    C = np.full(S.shape, np.nan)
    prev = np.full(24, np.nan)
    model = None
    n_fit = n_carry = n_conf = 0
    for t in range(start, T):
        if (t - start) % refit == 0:
            lo = max(lags, t - window)
            model = None
            if t - lo >= MIN_TRAIN_DAYS:
                X = design(lagS, slice(lo, t))
                y = S[lo:t].reshape(-1)
                m = ok[lo:t].reshape(-1) & np.isfinite(X).all(axis=1)
                if m.sum() >= MIN_TRAIN_DAYS * 12:
                    model = make()
                    model.fit(X[m], y[m])
                    n_fit += 1
        x = np.concatenate([lagS[t], np.arange(24, dtype=float)[:, None]], axis=1)
        fin = np.isfinite(x).all(axis=1)
        q = np.full(24, np.nan)
        if model is not None and fin.any():
            q[fin] = predict_q(model, x[fin], 1 - level)
        for h in np.flatnonzero(~np.isfinite(q)):
            if np.isfinite(prev[h]):
                q[h] = prev[h]
                n_carry += 1
            else:
                past = S[max(0, t - window):t, h][ok[max(0, t - window):t, h]]
                q[h] = K.conformal_q(past, level) if len(past) else np.nan
                n_conf += 1
        ex = np.asarray(exists[t], bool)
        C[t, ex] = q[ex]
        prev = np.where(np.isfinite(q), q, prev)
    return C, {"n_fit": n_fit, "n_carry": n_carry, "n_conformal_fallback": n_conf}


def calibrate_spci(score, start, window, lags, alpha=ALPHA, model_factory=None, n_jobs=1):
    """两侧各跑一次；返回 (L, U, info)，每侧目标漏覆盖 α/2。"""
    C_lo, i_lo = eng_spci(score.S_lo, score.exists, start, alpha / 2, window, lags,
                          model_factory=model_factory, n_jobs=n_jobs)
    C_hi, i_hi = eng_spci(score.S_hi, score.exists, start, alpha / 2, window, lags,
                          model_factory=model_factory, n_jobs=n_jobs)
    L, U = score.interval(C_lo, C_hi)
    return L, U, {"lo": i_lo, "hi": i_hi}


def spci(D, s, window, lags, alpha=ALPHA, model_factory=None, n_jobs=1):
    """与 T20.hour_only 相同的入口约定（缩放分数）。"""
    import exp1 as E1
    return calibrate_spci(E1.make_score(D, "scaled", E1.MAIN), s, int(window), int(lags), alpha,
                          model_factory=model_factory, n_jobs=n_jobs)
