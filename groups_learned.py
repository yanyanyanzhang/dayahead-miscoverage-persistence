"""
groups_learned.py — 学习组 G_L 与「简单规则」组（方案 5.2；v9.4 R32、R33）
========================================================================
由深度预测缓存中已发布的风险概率确定学习组，只用预测发布时可得的信息：

  秩阈值   对每个交付小时 h、每个交付日 t：参照 = 该小时最近 90 个交付日（t−90 … t−1）已发布的概率，
           不论出自哪一版模型；参照中的有效值少于 60 个时该组当天为空；否则 p(t,h) ≥ 参照的 80% 分位
           即判入（即位于前 20%）。
  漂移检查 每个新模型版本（按月重训）在部署当天检查一次（v9.5 R35）：在部署前的参照日上，把新版本对自己
           早停验证集的回算概率与当时实际发布的概率成对比较（每小时约 90 对）。中位数偏移超过参照期
           四分位距，或四分位距之比超出 [0.5, 2]，则该小时在整个版本期内改用部署当天的阈值
           （上一个稳定阈值，R33 (b)）并标记。回算概率只用于这一诊断，不进入任何阈值的参照。
           （曾考虑在线检查：新版本只有 7 天输出时，这一判据在平稳数据上的误报率为 18%–35%，不可用。）
  未启用   风险头未启用（概率为空，例如 ES 在出现负价之前）的日子不判入，且不计入参照。
  交叠组   高波动 ∩ 高价风险、低残余负荷 ∩ 负价风险（与 G_D 的对应轴取交）。
  简单规则 实验 5 的对照（R32 (b)）：高价规则组 = 基础 90% 区间宽度按同一秩规则取前 20%；
           负价规则组 = 基础 5% 分位 < 0。

严禁用新模型回填过去 90 天：参照只取缓存里当时真实发布的值，本模块不做任何回算。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import cache as C

REF_DAYS, MIN_REF, TOP = 90, 60, 0.20
GL_NAMES = ("高价风险", "负价风险", "高波动∩高价风险", "低残余负荷∩负价风险")


def _iqr(v):
    q1, q3 = np.percentile(v, [25, 75])
    return q3 - q1


def rank_groups(P, versions=None, backcast=None, ref_days=REF_DAYS, min_ref=MIN_REF, top=TOP):
    """P: (T, 24) 已发布的概率（或其他打分），nan 表示不可用；行按交付日先后排列。
    versions: (T,) 模型版本号。backcast: {版本号: (T,24) 该版本在其早停验证集上的回算，其余为 nan}；
    为 None 或缺少某版本时不做该版本的漂移检查。返回 (member, flagged, threshold)，均为 (T,24)。"""
    P = np.asarray(P, dtype=float)
    T, H = P.shape
    q = 100 * (1 - top)
    thr = np.full((T, H), np.nan)
    for t in range(T):
        ref = P[max(0, t - ref_days):t]
        for h in range(H):
            r = ref[:, h]
            r = r[np.isfinite(r)]
            if len(r) >= min_ref:
                thr[t, h] = np.percentile(r, q)
    flagged = np.zeros((T, H), bool)
    if versions is not None and backcast:
        v = np.asarray(versions)
        starts = [t for t in range(T) if t == 0 or v[t] != v[t - 1]]
        ends = starts[1:] + [T]
        for s, e in zip(starts, ends):
            B = backcast.get(v[s])
            if B is None or s == 0:
                continue
            lo = max(0, s - ref_days)
            for h in range(H):
                pub, new = P[lo:s, h], np.asarray(B, float)[lo:s, h]
                ok = np.isfinite(pub) & np.isfinite(new)
                if ok.sum() < min_ref or not np.isfinite(thr[s, h]):
                    continue
                med_r, iqr_r = np.median(pub[ok]), _iqr(pub[ok])
                iqr_n = _iqr(new[ok])
                ratio = iqr_n / iqr_r if iqr_r > 0 else (1.0 if iqr_n == 0 else np.inf)
                if abs(np.median(new[ok]) - med_r) > iqr_r or not (0.5 <= ratio <= 2.0):
                    flagged[s:e, h] = True
                    thr[s:e, h] = thr[s, h]                       # 整个版本期沿用部署当天的阈值
    with np.errstate(invalid="ignore"):
        member = np.isfinite(P) & np.isfinite(thr) & (P >= thr)
    return member, flagged, thr


def learned_groups(P_high, P_neg, versions, G_D, exists, backcast=None, top=TOP):
    """返回 ({组名: (T,24) bool}, {组名: 漂移标记})。G_D 需含「高波动」「低残余负荷」。
    backcast: {"high": {版本: (T,24)}, "neg": {...}}，由 from_cache 读出。"""
    bc = backcast or {}
    mh, fh, _ = rank_groups(P_high, versions, bc.get("high"), top=top)
    mn, fn, _ = rank_groups(P_neg, versions, bc.get("neg"), top=top)
    ex = np.asarray(exists, bool)
    G = {"高价风险": mh & ex, "负价风险": mn & ex}
    G["高波动∩高价风险"] = G["高价风险"] & G_D["高波动"]
    G["低残余负荷∩负价风险"] = G["负价风险"] & G_D["低残余负荷"]
    return G, {"高价风险": fh, "负价风险": fn}


def rule_groups(lo, hi, versions, exists, top=TOP):
    """实验 5 的「简单规则代替风险头」组：宽度前 20%（同一秩规则，不做漂移检查）与基础 5% 分位 < 0。"""
    ex = np.asarray(exists, bool)
    width = np.where(ex, np.asarray(hi, float) - np.asarray(lo, float), np.nan)
    mw, fw, _ = rank_groups(width, versions, top=top)
    with np.errstate(invalid="ignore"):
        neg = ex & (np.asarray(lo, float) < 0)
    return {"高价规则": mw & ex, "负价规则": neg}, {"高价规则": fw}


def from_cache(market, method, days, info_set="snapshot", root=None):
    """把缓存中的 p_high、p_neg、模型版本与各版本的回算对齐到 days × 24。
    返回 (P_high, P_neg, versions, backcast)，backcast = {"high": {版本: (T,24)}, "neg": {...}}。"""
    import glob
    import os
    kw = {"root": root} if root else {}
    c = C.read(market, info_set, method, **kw)
    idx = pd.DatetimeIndex(days)
    T = len(idx)

    def place(df, col):
        A = np.full((T, 24), np.nan)
        pos = idx.get_indexer(pd.to_datetime(df["target_date"]))
        ok = pos >= 0
        A[pos[ok], df["hour"].to_numpy()[ok]] = df[col].to_numpy(float)[ok]
        return A

    Ph, Pn = place(c, "p_high"), place(c, "p_neg")
    ver = np.array([""] * T, dtype=object)
    pos = idx.get_indexer(pd.to_datetime(c["target_date"]))
    ok = pos >= 0
    ver[pos[ok]] = c["model_version"].astype(str).to_numpy()[ok]
    bc = {"high": {}, "neg": {}}
    bdir = os.path.join(C.method_dir(market, info_set, method, *([root] if root else [])), "_backcast")
    for f in sorted(glob.glob(os.path.join(bdir, "*.parquet"))):
        b = pd.read_parquet(f)
        v = str(b["model_version"].iloc[0])
        bc["high"][v], bc["neg"][v] = place(b, "p_high"), place(b, "p_neg")
    return Ph, Pn, ver, bc


def group_sizes(G, days, freq="MS"):
    """各组按月的占比（方案 5.2 要求报告各月组规模的时序图）。"""
    idx = pd.DatetimeIndex(days)
    out = {}
    for k, m in G.items():
        out[k] = pd.Series(m.mean(axis=1), index=idx).resample(freq).mean()
    return pd.DataFrame(out)
