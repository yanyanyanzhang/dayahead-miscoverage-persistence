"""AgACI 型对照（v9.33 R119 (b)）：逐小时、逐侧的 ACI 专家在线聚合，不调参。

专家：calib.eng_aci（与冻结的非对称 ACI 完全相同的引擎、分数、窗口与起点），步长取 GAMMAS 中的每一个。
聚合：每个交付小时、每一侧各一套权重，ML-Poly（Gaillard, Stoltz & van Erven, 2014）加梯度技巧：
    损失     ρ_τ(S − C)，τ = 1 − level（level 为该侧的目标漏覆盖率 α/2）
    梯度     g_t = 1{S_t < C̄_t} − τ                               （对阈值 C 的次梯度）
    瞬时遗憾 r_k,t = g_t · (C̄_t − C_k,t)
    权重     p_k,t ∝ η_k,t−1 · (R_k,t−1)_+，   η_k,t = 1 / Σ_s≤t r_k,s²，  R_k,t = Σ_s≤t r_k,s
             全部 (R)_+ = 0 时取等权。
时点：第 t 天 24 个阈值由第 t−1 天收盘后的权重给出；第 t 天价格公布后整批更新（与其余方法相同）。
与 Zaffran 等（2022）的差别：他们在价格空间对区间端点做 BOA 聚合；这里在全文统一的缩放分数空间聚合阈值，
聚合规则用同样无需调参的 ML-Poly。区间仍是 [m − a·C̄_lo, m + b·C̄_hi]。
只读冻结参数，不在任何数据上选参；本模块不改动 calib.py。
"""

from __future__ import annotations

import numpy as np

GAMMAS = (0.0005, 0.001, 0.005, 0.01, 0.05, 0.1)   # 冻结 ACI 网格（含外延值 0.0005）再加一档快步长 0.1


def mlpoly(C, S, start, level):
    """C：(K, T, 24) 专家阈值；S：(T, 24) 该侧分数。返回 (聚合阈值 (T, 24), 权重路径 (T, 24, K))。
    t < start 的行不输出（NaN）。专家阈值缺失（NaN）的时段聚合结果为 NaN、且不更新。"""
    C = np.asarray(C, float)
    K_, T, H = C.shape
    tau = 1.0 - level
    R = np.zeros((H, K_))
    Q = np.zeros((H, K_))                                  # Σ r²
    Cbar = np.full((T, H), np.nan)
    W = np.full((T, H, K_), np.nan)
    for t in range(start, T):
        Ct = C[:, t, :].T                                  # (H, K)
        fin = np.isfinite(Ct).all(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            eta = np.where(Q > 0, 1.0 / Q, 0.0)
        w = eta * np.maximum(R, 0.0)
        tot = w.sum(axis=1, keepdims=True)
        w = np.where(tot > 0, w / np.where(tot > 0, tot, 1.0), 1.0 / K_)
        cb = np.where(fin, (w * np.where(fin[:, None], Ct, 0.0)).sum(axis=1), np.nan)
        Cbar[t], W[t] = cb, w
        s = S[t]
        upd = fin & np.isfinite(s)
        if not upd.any():
            continue
        g = (s < cb).astype(float) - tau
        r = g[:, None] * (cb[:, None] - np.where(fin[:, None], Ct, 0.0))
        r = np.where(upd[:, None], r, 0.0)
        R += r
        Q += r * r
    return Cbar, W


def experts(S, exists, start, window, level, gammas=GAMMAS, min_n=None):
    import calib as K
    out, clipped = [], 0
    for g in gammas:
        Cg, info = K.eng_aci(S, exists, start, g, window, level, min_n)
        out.append(Cg)
        clipped += int(info.get("clipped", 0))
    return np.stack(out), clipped


def agaci(D, prm_aci, s, alpha=0.10, gammas=GAMMAS):
    """返回 (L, U, info)，长度与 D 相同。prm_aci 为冻结的 aci_asym 参数（取其窗口与 min_n；步长由 gammas 给出）。"""
    import exp1 as E1
    sc = E1.make_score(D, "scaled", "aci_asym")
    window = prm_aci["window"]
    min_n = prm_aci.get("min_n")
    res, info = {}, {"gammas": list(gammas)}
    for side, S in (("lo", sc.S_lo), ("hi", sc.S_hi)):
        Cs, clip = experts(S, sc.exists, s, window, alpha / 2, gammas, min_n)
        Cb, W = mlpoly(Cs, S, s, alpha / 2)
        res[side] = Cb
        info[f"clipped_{side}"] = clip
        info[f"mean_weight_{side}"] = np.nanmean(W[s:], axis=(0, 1)).tolist()
    L, U = sc.interval(res["lo"], res["hi"])
    return L, U, info
