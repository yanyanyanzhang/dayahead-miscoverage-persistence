"""
calib_ext.py — 冻结之后新增的对照引擎（不修改 calib.py；导入时注册进 calib.TWO_SIDED）
=====================================================================================
    import calib as K, calib_ext            # noqa: F401  导入即注册
    L, U, info = K.calibrate("cpid", score, start=s, **calib_ext.CPID_DEFAULT)

cpid — Brusaferri 等（2025, Applied Energy 398: 126412）的在线共形层（论文中的 OCQ）：
    逐小时、两侧分开的 conformal PID 控制（Angelopoulos 等 2023「Quantile + Integrator (log)」），
    作者代码见 github.com/bruale/PefCodeBench（tools/cp_pi.py 与 tools/quant_proc_tools.py
    的 __compute_pid__）。这里是逐行对应的数组版，逐位复现由 tests/repro_brusaferri.py 检查。

    每个交付小时 h、每一侧，按天推进（t 为该小时序列中的第 t 个有效日）：
        lr_t      = lr · (max − min)(最近 T_burnin 天的分数)          （t = 0 时为 lr）
        covered_t = 1{ q_t ≥ s_t }
        qt_{t+1}  = qt_t − lr_t · (a if covered_t else −(1 − a))       a = 本侧目标漏覆盖 α/2
        I_{t+1}   = KI · tan( (Σ_{j<t} miss_j − t·a) · ln(t+1) / (Csat·(t+1)) )，越界取 ±∞
        q_{t+1}   = qt_{t+1} + I_{t+1}，       q_0 = 0（即基础区间）
    Csat = (2/π)(⌈ln(Tin)·δ⌉ − 1/ln(Tin))。作者默认 lr = 0.01、KI = 10、T_burnin = 7、
    Tin = 1e9、δ = 0.05；在线过程从评估起点前 warm = 182 天开始（作者的 num_cali_samples），
    前 warm 天只推进、不输出。

与作者代码的两处对接约定（不改变算法）：
    1. 作者的数据是朴素的 24 点小时网格；这里按 exists 掩码逐小时压缩序列，不存在的时段
       （春季 DST）既不输出也不推进 t。
    2. 作者最后对全部分位列做排序以消除交叉；本框架只有一对 (q05, q95)，下界大于上界时
       同样交换两者（与排序等价）。

时点：q_t 只用第 t−1 天及以前的分数（与其他引擎同一信息约定：t−1 日价格早于 t 的闸门公布）。
"""

from __future__ import annotations

import math

import numpy as np

import calib as K

CPID_DEFAULT = {"lr": 0.01, "KI": 10.0, "T_burnin": 7, "Tin": 1e9, "delta": 0.05, "warm": 182}


def csat(Tin=1e9, delta=0.05):
    return (2 / np.pi) * (np.ceil(np.log(Tin) * delta) - (1 / np.log(Tin)))


def _tan_sat(x):
    if x >= np.pi / 2:
        return np.inf
    if x <= -np.pi / 2:
        return -np.inf
    return math.tan(x)


def cpid_series(s, a, lr=0.01, KI=10.0, T_burnin=7, Tin=1e9, delta=0.05):
    """一条分数序列 s（长度 n）上的 conformal PID，返回阈值 q（长度 n），q[t] 只用 s[:t]。"""
    n = len(s)
    Cs = csat(Tin, delta)
    q = np.zeros(n)
    qt = 0.0
    misses = 0.0
    for t in range(n):
        lo_ = max(t - T_burnin, 0)
        lr_t = lr * (s[lo_:t].max() - s[lo_:t].min()) if t > 0 else lr
        cov = q[t] >= s[t]
        grad = a if cov else -(1 - a)
        integ = 0.0 if KI == 0 else KI * _tan_sat((misses - t * a) * np.log(t + 1) / (Cs * (t + 1)))
        misses += 0.0 if cov else 1.0             # 作者的积分项只用 [:t]，本步漏覆盖在下一步才计入
        if t < n - 1:
            qt = qt - lr_t * grad
            q[t + 1] = qt + integ
    return q


def eng_cpid(S, exists, start, level, lr=0.01, KI=10.0, T_burnin=7, Tin=1e9, delta=0.05, warm=182):
    C = np.full(S.shape, np.nan)
    a0 = max(0, start - warm)
    n_inf = 0
    for h in range(24):
        days = np.flatnonzero(exists[a0:, h]) + a0
        s = S[days, h]
        if not np.isfinite(s).all():
            raise ValueError("cpid：存在的时段分数不应缺失")
        if len(s) == 0:
            continue
        q = cpid_series(s, level, lr, KI, T_burnin, Tin, delta)
        C[days, h] = q
        n_inf += int(np.isinf(q[days >= start]).sum())
    C[:start] = np.nan
    return C, {"cpid_inf": n_inf, "Csat": float(csat(Tin, delta))}


def calibrate_cpid(score, start, alpha=K.ALPHA, **kw):
    """两侧各跑一次 cpid，并按作者做法消除上下界交叉。"""
    L, U, info = K.calibrate("cpid", score, start=start, alpha=alpha, **{**CPID_DEFAULT, **kw})
    swap = np.isfinite(L) & np.isfinite(U) & (L > U)
    L2, U2 = np.where(swap, U, L), np.where(swap, L, U)
    info["crossed"] = int(swap.sum())
    return L2, U2, info


K.TWO_SIDED.setdefault("cpid", eng_cpid)
