"""
calib.py — 校准方法（作用于 交付日 × 24 槽 的数组）
====================================================
结构（方案 v9，0.2 第 2 条）：分数层与阈值引擎分离。

    分数层   把基础分位数与实际价格变成每侧一个分数数组 S_lo、S_hi，
             并给出「阈值 → 区间」的映射。两种口径：
               scaled    （正式）  S_lo = (m − y)/a，S_hi = (y − m)/b，
                                    a = max(m − q05, ε)，b = max(q95 − m, ε)，
                                    区间 [m − a·c_lo, m + b·c_hi]；c = 1 即基础区间
               additive  （附录）  S_lo = q05 − y，S_hi = y − q95，
                                    区间 [q05 − c_lo, q95 + c_hi]
             「共用阈值」版（v8 原文的单一 c）使用 S = max(S_lo, S_hi)，两侧同一个 c。

    阈值引擎 只看一侧的分数数组 S（T × 24，缺失为 NaN），输出该侧阈值 C（T × 24）。
             每个引擎第 t 天只用第 t−1 天及以前的分数：t−1 日价格在 t−2 日约 12:45
             公布，早于 t 的闸门（t−1 日 12:00）。同一交付日内不用早些小时的结果去
             修正晚些小时。

引擎：rolling、split、aci、mondrian、shrink、mgoqt_hourly、mgoqt_pooled、mvp。
所有分组引擎只接收事前组（G_D，将来加 G_L），拒绝事后组 G_E。

旧接口（rolling_cqr、aci_asym、mgoqt_pooled_asym …，参数为 lo、hi、y）保留为薄包装，
行为与重构前逐位一致（tests/test_calib.py 有回归测试）。
"""

from __future__ import annotations

import math

import numpy as np

ALPHA = 0.10


# ====================================================================== 基础工具
def conformal_q(s, alpha=ALPHA):
    """有限样本修正的共形分位：第 ⌈(n+1)(1−α)⌉ 小的分数；超出 n 返回 +inf。"""
    s = s[np.isfinite(s)]
    n = len(s)
    if n == 0:
        return np.nan
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return np.inf
    return float(np.partition(s, k - 1)[k - 1])


def _level_q(s, a):
    """ACI 用：在名义水平 a 下取分位，并返回是否被截断。"""
    s = s[np.isfinite(s)]
    n = len(s)
    if a <= 0:
        return float(s.max()), 1
    if a >= 1:
        return float(s.min()), 1
    k = math.ceil((n + 1) * (1 - a))
    if k > n:
        return float(s.max()), 1
    if k < 1:
        return float(s.min()), 1
    return float(np.partition(s, k - 1)[k - 1]), 0


def interval_score(L, U, y, alpha=ALPHA):
    return ((U - L) + (2 / alpha) * np.maximum(L - y, 0)
            + (2 / alpha) * np.maximum(y - U, 0))


def _check_groups(groups):
    for k in groups:
        if str(k).startswith("[G_E]"):
            raise ValueError(f"事后组 {k} 不得参与校准")


def _stack(groups, shape):
    _check_groups(groups)
    names = list(groups)
    if not names:                                    # 没有状态组：退化为只含「全体 / 小时」的版本
        return names, np.zeros((0,) + tuple(shape), bool)
    return names, np.stack([np.asarray(groups[k], bool) for k in names])


# ====================================================================== 分数层
class Score:
    """把 (q05, 中位数, q95, y) 变成两侧分数，并把两侧阈值映射回区间。"""

    def __init__(self, kind, lo, hi, y, exists, med=None, eps=None, w_floor=1.0):
        self.kind, self.lo, self.hi, self.exists = kind, lo, hi, exists
        if kind == "scaled":
            if med is None or eps is None:
                raise ValueError("scaled 分数需要中位数 med 与尺度下限 eps")
            self.m = med
            self.a = np.maximum(med - lo, eps)
            self.b = np.maximum(hi - med, eps)
            s_lo, s_hi = (med - y) / self.a, (y - med) / self.b
        elif kind == "additive":
            s_lo, s_hi = lo - y, y - hi
        elif kind == "additive_w":            # 旧 MG-OQT：按基础宽度归一的加性分数
            self.w = np.maximum(hi - lo, w_floor)
            s_lo, s_hi = (lo - y) / self.w, (y - hi) / self.w
        else:
            raise ValueError(kind)
        s_lo = np.where(exists, s_lo, np.nan)
        s_hi = np.where(exists, s_hi, np.nan)
        self.S_lo, self.S_hi = s_lo, s_hi
        both = np.isfinite(s_lo) & np.isfinite(s_hi)
        self.S_shared = np.where(both, np.maximum(s_lo, s_hi), np.nan)

    def interval(self, c_lo, c_hi):
        if self.kind == "scaled":
            return self.m - self.a * c_lo, self.m + self.b * c_hi
        if self.kind == "additive":
            return self.lo - c_lo, self.hi + c_hi
        return self.lo - c_lo * self.w, self.hi + c_hi * self.w


# ====================================================================== 阈值引擎（单侧）
def eng_rolling(S, exists, start, window, level, min_n=None):
    min_n = min_n or window // 2
    C = np.full(S.shape, np.nan)
    for t in range(start, S.shape[0]):
        win = S[max(0, t - window):t]
        for h in range(24):
            if not exists[t, h]:
                continue
            s = win[:, h]
            if np.isfinite(s).sum() < min_n:
                continue
            C[t, h] = conformal_q(s, level)
    return C, {}


def eng_split(S, exists, eval_start, window, level):
    a = max(0, eval_start - window)
    cal = S[a:eval_start][exists[a:eval_start]]
    Q = conformal_q(cal, level)
    C = np.full(S.shape, np.nan)
    C[eval_start:][exists[eval_start:]] = Q
    return C, {"Q": Q, "n_cal": int(np.isfinite(cal).sum())}


def eng_aci(S, exists, start, gamma, window, level, min_n=None):
    """逐小时 ACI：名义水平 a_h 在 start 日初始化为 level，此后每天按前一天的漏覆盖更新。"""
    min_n = min_n or window // 2
    C = np.full(S.shape, np.nan)
    a = np.full(24, level)
    A = np.full(S.shape, np.nan)
    clipped = 0
    for t in range(start, S.shape[0]):
        win = S[max(0, t - window):t]
        for h in range(24):
            s = win[:, h]
            if not exists[t, h] or np.isfinite(s).sum() < min_n:
                continue
            C[t, h], c = _level_q(s, a[h])
            clipped += c
            A[t, h] = a[h]
        for h in range(24):                          # 第 t 天收盘后更新，作用于 t+1
            if np.isfinite(C[t, h]) and np.isfinite(S[t, h]):
                a[h] += gamma * (level - float(S[t, h] > C[t, h]))
    return C, {"clipped": clipped, "alpha_path": A}


def eng_mondrian(S, exists, start, part, window, level, n_min=30, min_n=None):
    """每个 (小时, 互斥类) 各自滚动取分位；类内样本 < n_min 时退回该小时的全体分数。"""
    min_n = min_n or window // 2
    C = np.full(S.shape, np.nan)
    fallback = 0
    for t in range(start, S.shape[0]):
        a0 = max(0, t - window)
        for h in range(24):
            s = S[a0:t, h]
            if not exists[t, h] or np.isfinite(s).sum() < min_n:
                continue
            m = part[a0:t, h] == part[t, h]
            if np.isfinite(s[m]).sum() >= n_min:
                s = s[m]
            else:
                fallback += 1
            C[t, h] = conformal_q(s, level)
    return C, {"fallback": fallback}


def eng_shrink(S, exists, start, groups, window, kappa, agg, level, min_n=None):
    """全局—局部收缩：c(h,g) = λ·Q(R_{h,g}) + (1−λ)·Q(R_h)，λ = n/(n+κ)；重叠组按 agg 合并。"""
    min_n = min_n or window // 2
    _, Gs = _stack(groups, S.shape)
    C = np.full(S.shape, np.nan)
    f = max if agg == "max" else (lambda v: sum(v) / len(v))
    for t in range(start, S.shape[0]):
        a0 = max(0, t - window)
        for h in range(24):
            s = S[a0:t, h]
            ok = np.isfinite(s)
            if not exists[t, h] or ok.sum() < min_n:
                continue
            q = conformal_q(s, level)
            cand = []
            for k in np.where(Gs[:, t, h])[0]:
                m = Gs[k, a0:t, h] & ok
                n = int(m.sum())
                if n == 0:
                    continue
                lam = n / (n + kappa)
                gq = conformal_q(s[m], level)
                if np.isfinite(gq):
                    cand.append(lam * gq + (1 - lam) * q)
            C[t, h] = f(cand) if cand else q
    return C, {}


def eng_mgoqt_hourly(S, exists, start, groups, gamma, window, level):
    """逐小时 MG-OQT（v8 原文写法，v9 中为消融）：每小时一套 θ = [θ_0, θ_g…]。"""
    names, Gs = _stack(groups, S.shape)
    K_ = len(names)
    th = np.zeros((24, K_ + 1))
    a0 = max(0, start - window)
    for h in range(24):
        th[h, 0] = conformal_q(S[a0:start, h], level)
    if not np.isfinite(th[:, 0]).all():
        raise ValueError("MG-OQT 初始化窗口内分数不足")
    for t in range(a0, start):                       # 暖启动重放
        act = np.concatenate([np.ones((1, 24), bool), Gs[:, t, :]])
        for h in range(24):
            if not (exists[t, h] and np.isfinite(S[t, h])):
                continue
            a = act[:, h]
            th[h, a] += gamma * (float(S[t, h] > th[h, a].sum()) - level)
    C = np.full(S.shape, np.nan)
    for t in range(start, S.shape[0]):
        act = np.concatenate([np.ones((1, 24), bool), Gs[:, t, :]])
        for h in range(24):
            if exists[t, h]:
                C[t, h] = th[h, act[:, h]].sum()
        for h in range(24):
            if not (np.isfinite(C[t, h]) and np.isfinite(S[t, h])):
                continue
            a = act[:, h]
            th[h, a] += gamma * (float(S[t, h] > th[h, a].sum()) - level)
    return C, {"groups": names}


def eng_mgoqt_pooled(S, exists, start, groups, gamma_hour, gamma_group, window, level):
    """同池 MG-OQT：函数类 = 24 个小时指示 ∪ 状态组指示；每天用 24 个时段的梯度一次更新。"""
    names, Gs = _stack(groups, S.shape)
    Gs = Gs.astype(float)
    ok_all = exists & np.isfinite(S)
    a0 = max(0, start - window)
    hour = np.array([conformal_q(S[a0:start, h], level) for h in range(24)])
    if not np.isfinite(hour).all():
        raise ValueError("同池 MG-OQT 初始化窗口内分数不足")
    gth = np.zeros(len(names))

    def update(t, hour, gth):
        tau = hour + gth @ Gs[:, t, :]
        g = np.where(ok_all[t], (S[t] > tau).astype(float) - level, 0.0)
        return hour + gamma_hour * g, gth + gamma_group * (Gs[:, t, :] @ g)

    for t in range(a0, start):                       # 暖启动重放，只更新、不输出
        hour, gth = update(t, hour, gth)
    C = np.full(S.shape, np.nan)
    GT = np.full((S.shape[0], len(names)), np.nan)
    for t in range(start, S.shape[0]):
        tau = hour + gth @ Gs[:, t, :]
        C[t, exists[t]] = tau[exists[t]]
        GT[t] = gth
        hour, gth = update(t, hour, gth)             # 第 t 天收盘后更新，作用于 t+1
    return C, {"group_theta": GT, "groups": names}


def mvp_eta(n_groups, n_buckets, rounds):
    """η 的基准量级 √(ln(2|G|(m+1)) / (4R))，R 为该状态在整个在线期内的轮数。
    常数由网格上的倍数 {0.5, 1, 2} 吸收；定稿前与 Bastani 等（2022）Algorithm 1 核对。"""
    return math.sqrt(math.log(2 * n_groups * (n_buckets + 1)) / (4 * max(rounds, 1)))


def eng_mvp(S, exists, start, groups, level, n_buckets=40, eta_mult=1.0, mode="pooled",
            window=182, horizon=None, seed=0):
    """MultiValid Prediction（Bastani 等 2022）单侧版本。

    分数先截到 [0, ∞) 再映射到 [0, 1)：s = S⁺/(1+S⁺)；阈值 v 取网格 {0, 1/m, …, 1}，
    c = v/(1−v)。c ≥ 0 时「s ≤ v」与「S ≤ c」等价，截断不改变覆盖事件。
    对每个「组 × 网格点」维护 V[g,i] = Σ(1{s ≤ v_i} − q)（V > 0 表示该处过覆盖），
    C_i = Σ_{g 活跃} (e^{ηV[g,i]} − e^{−ηV[g,i]})；
      C_0 ≥ 0     → 取 v_0；
      C_m ≤ 0     → 取 v_m（记为顶格，c 截到 2m − 1）；
      否则取第一个 C_i < 0 ≤ C_{i+1} 的 i，以概率 p = C_{i+1}/(C_{i+1} − C_i) 取 v_i，否则 v_{i+1}。
    mode="hourly"：24 个小时各一套状态，组族 = {全体} ∪ 状态组（v8 原文）。
    mode="pooled"：一套状态，组族 = {全体} ∪ {24 个小时} ∪ 状态组（v9 R9）。
    时点：同一交付日 24 个区间由当日开盘时的状态给出，出清后批量更新（延迟反馈）。
    暖启动：在 start 前 window 天的真实分数上按同一规则重放（含随机选择），只更新、不输出。
    """
    names, Gs = _stack(groups, S.shape)
    K_ = len(names)
    T = S.shape[0]
    m = int(n_buckets)
    q = 1.0 - level
    grid = np.arange(m + 1) / m
    v_cap = 1 - 1 / (2 * m)
    Sp = np.where(np.isfinite(S), np.maximum(S, 0.0), np.nan)
    s01 = Sp / (1 + Sp)
    horizon = horizon or (T - start)
    if mode == "hourly":
        n_fam = 1 + K_
        V = np.zeros((24, n_fam, m + 1))
        eta = eta_mult * mvp_eta(n_fam, m, horizon)
    elif mode == "pooled":
        n_fam = 1 + 24 + K_
        V = np.zeros((n_fam, m + 1))
        eta = eta_mult * mvp_eta(n_fam, m, horizon * 24)
    else:
        raise ValueError(mode)
    rng = np.random.default_rng(seed)
    top = 0

    def active(t, h):
        g = np.where(Gs[:, t, h])[0]
        if mode == "hourly":
            return np.concatenate([[0], 1 + g])
        return np.concatenate([[0, 1 + h], 25 + g])

    def choose(Vg):
        x = np.clip(eta * Vg, -700, 700)
        Cc = (np.exp(x) - np.exp(-x)).sum(axis=0)
        if Cc[0] >= 0:
            return 0, False
        if Cc[-1] <= 0:
            return m, True
        i = int(np.argmax((Cc[:-1] < 0) & (Cc[1:] >= 0)))
        p = Cc[i + 1] / (Cc[i + 1] - Cc[i])
        return (i if rng.random() < p else i + 1), False

    def day(t, record):
        nonlocal top
        picks = []
        for h in range(24):
            if not exists[t, h]:
                continue
            act = active(t, h)
            Vg = V[h][act] if mode == "hourly" else V[act]
            i, is_top = choose(Vg)
            top += int(is_top and record)
            picks.append((h, act, i))
        out = {}
        for h, act, i in picks:                      # 选择全部完成后才更新（延迟反馈）
            out[h] = grid[i]
            if np.isfinite(s01[t, h]):
                upd = float(s01[t, h] <= grid[i]) - q
                if mode == "hourly":
                    V[h][act, i] += upd
                else:
                    V[act, i] += upd
        return out

    for t in range(max(0, start - window), start):  # 暖启动重放
        day(t, record=False)
    Cth = np.full(S.shape, np.nan)
    for t in range(start, T):
        for h, v in day(t, record=True).items():
            v = min(v, v_cap)
            Cth[t, h] = v / (1 - v)
    return Cth, {"eta": eta, "top_capped": top, "groups": names}


# ====================================================================== 统一入口
TWO_SIDED = {"rolling": eng_rolling, "aci": eng_aci, "mondrian": eng_mondrian,
             "shrink": eng_shrink, "mgoqt_hourly": eng_mgoqt_hourly,
             "mgoqt_pooled": eng_mgoqt_pooled, "mvp": eng_mvp, "split": eng_split}


def calibrate(engine, score, shared=False, alpha=ALPHA, **kw):
    """对一个分数对象运行一个引擎。shared=True 为共用阈值（v8 的单一 c），否则两侧分开。"""
    fn = TWO_SIDED[engine]
    if shared:
        C, info = fn(score.S_shared, score.exists, level=alpha, **kw)
        L, U = score.interval(C, C)
        return L, U, info
    kw_lo, kw_hi = dict(kw), dict(kw)
    if engine == "mvp":                               # 两侧用不同的随机流
        kw_hi["seed"] = kw.get("seed", 0) + 1
    C_lo, info_lo = fn(score.S_lo, score.exists, level=alpha / 2, **kw_lo)
    C_hi, info_hi = fn(score.S_hi, score.exists, level=alpha / 2, **kw_hi)
    L, U = score.interval(C_lo, C_hi)
    info = {}
    for k in set(info_lo) | set(info_hi):
        a, b = info_lo.get(k), info_hi.get(k)
        info[k] = a + b if isinstance(a, (int, float)) and isinstance(b, (int, float)) else a
    if "Q" in info_lo:
        info["Q"], info["Q_hi"] = info_lo["Q"], info_hi["Q"]
        info["n_cal"] = info_lo["n_cal"]
    return L, U, info


# ====================================================================== 旧接口（薄包装）
def scores(lo, hi, y):
    return np.maximum(lo - y, y - hi)


def raw_qr(lo, hi, *_, **__):
    return lo.copy(), hi.copy(), {}


def _add(lo, hi, y, exists):
    return Score("additive", lo, hi, y, exists)


def split_cqr(lo, hi, y, exists, eval_start, window=365, alpha=ALPHA, **_):
    L, U, info = calibrate("split", _add(lo, hi, y, exists), shared=True, alpha=alpha,
                           eval_start=eval_start, window=window)
    return L, U, info


def rolling_cqr(lo, hi, y, exists, start, window=182, alpha=ALPHA, min_n=None, **_):
    return calibrate("rolling", _add(lo, hi, y, exists), shared=True, alpha=alpha,
                     start=start, window=window, min_n=min_n)


def aci(lo, hi, y, exists, start, gamma, window=182, alpha=ALPHA, min_n=None, **_):
    return calibrate("aci", _add(lo, hi, y, exists), shared=True, alpha=alpha,
                     start=start, gamma=gamma, window=window, min_n=min_n)


def rolling_cqr_asym(lo, hi, y, exists, start, window=182, alpha=ALPHA, min_n=None, **_):
    return calibrate("rolling", _add(lo, hi, y, exists), alpha=alpha,
                     start=start, window=window, min_n=min_n)


def aci_asym(lo, hi, y, exists, start, gamma, window=182, alpha=ALPHA, min_n=None, **_):
    return calibrate("aci", _add(lo, hi, y, exists), alpha=alpha,
                     start=start, gamma=gamma, window=window, min_n=min_n)


def mondrian_asym(lo, hi, y, exists, start, part, window=182, alpha=ALPHA,
                  n_min=30, min_n=None, **_):
    return calibrate("mondrian", _add(lo, hi, y, exists), alpha=alpha, start=start,
                     part=part, window=window, n_min=n_min, min_n=min_n)


def shrink_asym(lo, hi, y, exists, start, groups, window=182, kappa=100, agg="max",
                alpha=ALPHA, min_n=None, **_):
    return calibrate("shrink", _add(lo, hi, y, exists), alpha=alpha, start=start,
                     groups=groups, window=window, kappa=kappa, agg=agg, min_n=min_n)


def mgoqt_asym(lo, hi, y, exists, start, groups, gamma=0.01, window=182,
               alpha=ALPHA, w_floor=1.0, **_):
    sc = Score("additive_w", lo, hi, y, exists, w_floor=w_floor)
    return calibrate("mgoqt_hourly", sc, alpha=alpha, start=start, groups=groups,
                     gamma=gamma, window=window)


def mgoqt_pooled_asym(lo, hi, y, exists, start, groups, gamma=0.02, window=182,
                      alpha=ALPHA, w_floor=1.0, gamma_hour=None, gamma_group=None, **_):
    sc = Score("additive_w", lo, hi, y, exists, w_floor=w_floor)
    gh = gamma if gamma_hour is None else gamma_hour
    gg = gamma if gamma_group is None else gamma_group
    return calibrate("mgoqt_pooled", sc, alpha=alpha, start=start, groups=groups,
                     gamma_hour=gh, gamma_group=gg, window=window)


METHODS = {"raw_qr": raw_qr, "split_cqr": split_cqr,
           "rolling_cqr": rolling_cqr, "aci": aci,
           "rolling_cqr_asym": rolling_cqr_asym, "aci_asym": aci_asym,
           "mondrian_asym": mondrian_asym, "shrink_asym": shrink_asym,
           "mgoqt_asym": mgoqt_asym, "mgoqt_pooled_asym": mgoqt_pooled_asym,
           "mgoqt_dual_asym": mgoqt_pooled_asym}
