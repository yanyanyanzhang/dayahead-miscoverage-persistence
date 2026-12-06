"""
evalstats.py — 方案 9.2 规定的统计量与检验
============================================
    block_indices     移动块（循环）bootstrap 的日索引，块长 7 天（主）/ 14 天（稳健性）
    wilson            二项比例的 Wilson 区间（组 PICP，方案 5.3 / 9.2）
    kupiec            无条件覆盖检验 LR_uc ~ χ²(1)
    christoffersen    独立性检验 LR_ind ~ χ²(1) 与条件覆盖检验 LR_cc = LR_uc + LR_ind ~ χ²(2)
    diebold_mariano   日均损失差的 DM 检验，Newey–West 长期方差

Wilson 区间假定观测独立，电价覆盖事件按天聚集，它会偏窄；方案要求报告它，
但方法比较以时间块 bootstrap 为准。
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import chi2, norm


def block_indices(n, block, rng):
    """长度为 n 的移动块 bootstrap 重抽样（循环接续）。block=1 即按日独立重抽样。"""
    if block < 1:
        raise ValueError("块长须 ≥ 1")
    k = math.ceil(n / block)
    starts = rng.integers(0, n, size=k)
    idx = (starts[:, None] + np.arange(block)[None, :]) % n
    return idx.ravel()[:n]


def wilson(x, n, conf=0.95):
    if n == 0:
        return (np.nan, np.nan)
    z = norm.ppf(0.5 + conf / 2)
    p = x / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def _xlogy(x, y):
    return 0.0 if x == 0 else x * math.log(y)


def kupiec(miss, alpha):
    """miss：0/1 漏覆盖序列。返回 (LR_uc, p 值)。"""
    miss = np.asarray(miss, dtype=int)
    n, x = len(miss), int(miss.sum())
    if n == 0:
        return (np.nan, np.nan)
    ph = x / n
    ll0 = _xlogy(n - x, 1 - alpha) + _xlogy(x, alpha)
    ll1 = _xlogy(n - x, 1 - ph) + _xlogy(x, ph)
    lr = max(0.0, -2 * (ll0 - ll1))
    return (lr, float(chi2.sf(lr, 1)))


def christoffersen(miss, alpha):
    """返回 {LR_ind, p_ind, LR_cc, p_cc}。miss 须按时间顺序排列。"""
    m = np.asarray(miss, dtype=int)
    if len(m) < 2:
        return {"LR_ind": np.nan, "p_ind": np.nan, "LR_cc": np.nan, "p_cc": np.nan}
    a, b = m[:-1], m[1:]
    n00 = int(((a == 0) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum())
    n11 = int(((a == 1) & (b == 1)).sum())
    p01 = n01 / max(n00 + n01, 1)
    p11 = n11 / max(n10 + n11, 1)
    p = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    ll0 = _xlogy(n00 + n10, 1 - p) + _xlogy(n01 + n11, p)
    ll1 = _xlogy(n00, 1 - p01) + _xlogy(n01, p01) + _xlogy(n10, 1 - p11) + _xlogy(n11, p11)
    lr_ind = max(0.0, -2 * (ll0 - ll1))
    lr_uc, _ = kupiec(m, alpha)
    lr_cc = lr_uc + lr_ind
    return {"LR_ind": lr_ind, "p_ind": float(chi2.sf(lr_ind, 1)),
            "LR_cc": lr_cc, "p_cc": float(chi2.sf(lr_cc, 2))}


def newey_west_var(d, lag):
    d = np.asarray(d, dtype=float) - np.mean(d)
    n = len(d)
    v = d @ d / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * (d[k:] @ d[:-k]) / n
    return v


def diebold_mariano(loss_a, loss_b, lag=7):
    """d_t = loss_a − loss_b（按日）。返回 (DM 统计量, 双侧 p 值, 平均差)。负值表示 a 更好。"""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 10:
        return (np.nan, np.nan, np.nan)
    v = newey_west_var(d, lag)
    if v <= 0:
        return (np.nan, np.nan, float(d.mean()))
    stat = d.mean() / math.sqrt(v / n)
    return (float(stat), float(2 * norm.sf(abs(stat))), float(d.mean()))


def hourly_coverage_tests(L, U, y, valid, alpha, level=0.05):
    """逐小时序列的 Kupiec / Christoffersen 检验，返回各检验在 level 下被拒绝的小时数。"""
    rej = {"kupiec": 0, "ind": 0, "cc": 0, "hours": 0}
    for h in range(L.shape[1]):
        v = valid[:, h]
        if v.sum() < 30:
            continue
        miss = ~((L[v, h] <= y[v, h]) & (y[v, h] <= U[v, h]))
        rej["hours"] += 1
        rej["kupiec"] += int(kupiec(miss, alpha)[1] < level)
        c = christoffersen(miss, alpha)
        rej["ind"] += int(c["p_ind"] < level)
        rej["cc"] += int(c["p_cc"] < level)
    return rej
