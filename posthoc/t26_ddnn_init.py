"""任务 26（v9.30 R116）：DDNN 成员并行训练的初始化问题是否造成了极端预测。只重训三个月，不写正式缓存。

背景：dnn.StackedNet（正式缓存 ddnn_jsu 由它训练）每一层都用同一种子重建随机数生成器，第 2 层与输出层的
初始权重因此是第 1 层所用随机序列开头部分的缩放拷贝，与 Keras 各层独立的 Glorot 初始化不同（外部审查 B03）。
任务 19 发现 DDNN 有 82（DE）、84（ES）个极端时段（|中位数 − 价格| > 500 €/MWh），DE 有 71 个、ES 有 83 个
来自 2021-10、2021-11、2021-12 三个月的模型版本。本任务只回答一件事：这些极端预测是不是初始化问题造成的。

做法（事先固定，见 docs/protocol_v9.30.md）：
  · 市场 DE、ES；部署月份 2021-10、2021-11、2021-12；训练窗口、早停、超参数、输入与正式缓存完全相同
    （run_dnn 的 retrain_schedule、_rows、lear_inputs，JSU 头，4 个成员）。
  · 初始化 2 种（legacy = 原实现，independent = 修正后）× 种子组 3 组（k = 0 为正式缓存的种子
    yyyymm·10 + 成员号，k = 1、2 各加 k·10⁸）。同一种子组内两种初始化只差初始化：打乱顺序、早停规则都相同。
  · 主要量：集成中位数的极端时段数（门槛 500 €/MWh，与任务 19 相同），按市场把 3 个月合计。
  · 次要量（只报告）：各成员自身中位数的极端时段数；MAE、RMSE、共同分位 pinball（全部 / 去掉极端时段）；
    各成员早停轮数；legacy、k = 0 与正式缓存的逐元素差（GPU 浮点顺序可能使其不为 0，只记录）；
    带输入 BatchNorm 的变体 ddnn_jsu_bn（逐个成员训练，初始化本来就各层独立）在同三个月的极端时段数。
判定（只看主要量，按市场）：
  · legacy 三组合计 L ≥ 15，且 independent 三组合计 I ≤ L / 3 → 该市场「初始化是主要原因」；
  · 任一市场成立 → 结论 rebuild：两个市场都用 independent 重建 DDNN 缓存，并按协议列出的步骤重跑下游；
  · 否则 → 结论 disclose：保留现有缓存，在附录 A 披露实现差异与本任务的结果；
  · L < 15 时另记 not_reproduced：重新训练的 legacy 也不再稳定地产生极端预测，初始化无从归因，按 disclose 处理。
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd

from . import common as CM
from .t15_accuracy import COMMON_Q, pinball
from .t19_ddnn_diag import THRESH, find_extremes

MONTHS = ("2021-10", "2021-11", "2021-12")
SEED_SETS = (0, 1, 2)
SEED_OFFSET = 100_000_000
INITS = ("legacy", "independent")
MEMBERS = 4
HEAD = "JSU"
MIN_LEGACY = 15
RATIO = 1.0 / 3.0
DDNN_MARKETS = ("DE", "ES")


# ------------------------------------------------------------------ 纯函数（单元测试覆盖）
def seeds_for(month, k, members=MEMBERS):
    import run_dnn as RD
    return [RD.seed_of(month, j) + k * SEED_OFFSET for j in range(members)]


def accuracy(y, Q, V, qs, bad=None):
    """y、V 为 (n, 24)；Q 为 (n, 24, n_q)。bad 给出时只在 V & ~bad 上计算。"""
    m = V if bad is None else V & ~bad
    if not m.any():
        return {"n": 0}
    iq = {t: qs.index(t) for t in COMMON_Q}
    med = Q[..., iq[0.5]]
    e = (med - y)[m]
    return {"n": int(m.sum()), "mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean())),
            "pinball_common3": float(np.mean([pinball(y[m], Q[..., iq[t]][m], t).mean() for t in COMMON_Q]))}


def verdict(rows, min_legacy=MIN_LEGACY, ratio=RATIO):
    """rows：每行一次训练（market, init, seed_set, month, n_extreme）。返回 (逐市场表, 总结论)。"""
    d = pd.DataFrame(rows)
    out = []
    for mk, g in d.groupby("market"):
        L = int(g.loc[g["init"] == "legacy", "n_extreme"].sum())
        I = int(g.loc[g["init"] == "independent", "n_extreme"].sum())
        sets = lambda init: int((g[g["init"] == init].groupby("seed_set")["n_extreme"].sum() > 0).sum())
        out.append({"market": mk, "legacy_total": L, "independent_total": I,
                    "legacy_sets_with_extremes": sets("legacy"), "independent_sets_with_extremes": sets("independent"),
                    "reproduced": L >= min_legacy, "init_is_main_cause": bool(L >= min_legacy and I <= L * ratio)})
    per = pd.DataFrame(out)
    overall = "rebuild" if per["init_is_main_cause"].any() else "disclose"
    return per, overall


def layer_correlation(net):
    """各层初始权重（按 Glorot 界缩放后）与第 1 层所用随机序列开头部分的最大相关（成员平均），用于说明问题本身。"""
    import torch
    W = [w.detach() for w in net.W]
    r = []
    for j in range(1, len(W)):
        a, c = W[j].shape[1:]
        cs = []
        for m in range(W[0].shape[0]):
            b0 = (6.0 / (W[0].shape[1] + W[0].shape[2])) ** 0.5
            bj = (6.0 / (a + c)) ** 0.5
            n = min(W[0][m].numel(), W[j][m].numel())
            x = W[0][m].reshape(-1)[:n] / b0
            z = W[j][m].reshape(-1)[:n] / bj
            cs.append(float(torch.corrcoef(torch.stack([x, z]))[0, 1]))
        r.append({"layer": j + 1, "corr_with_layer1_stream": float(np.mean(cs))})
    return r


# ------------------------------------------------------------------ 数据
def _cached_quantiles(market, method, days, qs):
    """正式缓存中给定交付日的分位数 (n, 24, n_q)；读不到时返回 None。"""
    import cache as C
    try:
        c = C.read(market, "snapshot", method, start=days[0], end=days[-1])
    except Exception:
        return None
    Q = np.full((len(days), 24, len(qs)), np.nan)
    pos = pd.DatetimeIndex(days).get_indexer(pd.to_datetime(c["target_date"]))
    ok = pos >= 0
    hr = c["hour"].to_numpy()[ok]
    for j, q in enumerate(qs):
        Q[pos[ok], hr, j] = c[C.qcol(q)].to_numpy()[ok]
    return Q


def _config_of(market, method):
    import cache as C
    p = os.path.join(C.method_dir(market, "snapshot", method), "_config.json")
    if not os.path.exists(p):
        return {}
    return json.load(open(p, encoding="utf-8")).get("config", {})


# ------------------------------------------------------------------ 主流程
def run(markets, out, device=None, months=MONTHS, seed_sets=SEED_SETS, fit_kw=None, data_file=None, **_):
    import dataset as DS
    import dnn
    import lear as L
    import run_dnn as RD
    import torch

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    qs = list(L.QUANTILES)
    i50 = qs.index(0.5)
    rows, accs, repro, refs, corr = [], [], [], [], []
    for mk in markets:
        if mk not in DDNN_MARKETS:
            print(f"  {mk}：没有 DDNN，跳过")
            continue
        data = RD._load(mk, "snapshot", data_file)
        for w in DS.retrain_schedule(mk, months[0], months[-1], train_start=L.TRAIN_START):
            m = w.deploy_month
            tr = RD._rows(data, w.fit_start, w.fit_end)
            va = RD._rows(data, w.valid_start, w.valid_end)
            te = np.flatnonzero((data.days >= w.deploy_start) & (data.days <= w.deploy_end))
            days = pd.DatetimeIndex(data.days[te])
            y = data.Y[te]
            V = data.exists[te] & np.isfinite(y)
            # 参照：正式缓存与 BatchNorm 变体在同一月份的极端时段数
            for meth in ("ddnn_jsu", "ddnn_jsu_bn"):
                Qc = _cached_quantiles(mk, meth, days, qs)
                if Qc is not None:
                    refs.append({"market": mk, "month": f"{m:%Y-%m}", "cache": meth,
                                 "trainer": _config_of(mk, meth).get("trainer", "unknown"),
                                 "n_extreme": int(find_extremes(y, Qc[..., i50], V).sum())})
            Qcache = _cached_quantiles(mk, "ddnn_jsu", days, qs)
            for k in seed_sets:
                seeds = seeds_for(m, k)
                for init in INITS:
                    t0 = time.time()
                    mem, infos = dnn.fit_predict_members(data.X[tr], data.Y[tr], data.X[va], data.Y[va], data.X[te],
                                                         head=HEAD, qs=qs, seeds=seeds, device=dev, init=init,
                                                         **(fit_kw or {}))
                    E = dnn.ensemble(mem)
                    E[~data.exists[te]] = np.nan
                    bad = find_extremes(y, E[..., i50], V)
                    mem_bad = [int(find_extremes(y, Qm[..., i50], V).sum()) for Qm in mem]
                    sec = time.time() - t0
                    rows.append({"market": mk, "month": f"{m:%Y-%m}", "seed_set": k, "init": init,
                                 "n_extreme": int(bad.sum()), "n_extreme_days": int(bad.any(axis=1).sum()),
                                 **{f"n_extreme_m{j}": v for j, v in enumerate(mem_bad)},
                                 **{f"best_epoch_m{j}": inf.best_epoch for j, inf in enumerate(infos)},
                                 "seconds": round(sec, 1)})
                    for lab, b in (("all", None), ("excl_extreme_slots", bad)):
                        accs.append({"market": mk, "month": f"{m:%Y-%m}", "seed_set": k, "init": init,
                                     "subset": lab, **accuracy(y, E, V, qs, b)})
                    np.savez_compressed(os.path.join(out, f"q_{mk}_{m:%Y%m}_k{k}_{init}.npz"), Q=E,
                                        days=np.array(days.strftime("%Y-%m-%d")))
                    if k == 0 and init == "legacy" and Qcache is not None:
                        ok = data.exists[te]
                        cb = find_extremes(y, Qcache[..., i50], V)
                        repro.append({"market": mk, "month": f"{m:%Y-%m}",
                                      "max_abs_diff_eur": float(np.nanmax(np.abs(E[ok] - Qcache[ok]))),
                                      "n_extreme_rerun": int(bad.sum()), "n_extreme_cache": int(cb.sum()),
                                      "same_extreme_slots": bool((bad == cb).all())})
                    print(f"  {mk} {m:%Y-%m} 种子组 {k} {init:11s}：集成极端 {int(bad.sum()):3d}  "
                          f"成员 {'/'.join(map(str, mem_bad))}  最优轮 {'/'.join(str(i.best_epoch) for i in infos)}  "
                          f"{sec:5.0f}s", flush=True)
        # 说明问题本身：同一组种子下两种初始化各层与第 1 层随机序列的相关
        for init in INITS:
            net = dnn.StackedNet(MEMBERS, data.X.shape[1], HEAD, dnn.AUTHOR_HP[HEAD]["hidden"],
                                 dnn.AUTHOR_HP[HEAD]["layers"], n_q=len(qs),
                                 seeds=seeds_for(pd.Timestamp(months[0]), 0), init=init)
            corr += [{"market": mk, "init": init, **r} for r in layer_correlation(net)]

    per, overall = verdict(rows) if rows else (pd.DataFrame(), "no_data")
    for name, df in (("runs", pd.DataFrame(rows)), ("accuracy", pd.DataFrame(accs)),
                     ("reproduction_vs_cache", pd.DataFrame(repro)), ("cache_reference", pd.DataFrame(refs)),
                     ("layer_correlation", pd.DataFrame(corr)), ("verdict_by_market", per)):
        CM.write_csv(df, out, f"{name}.csv")
    res = {"overall": overall, "by_market": per.to_dict("records"), "device": str(dev),
           "rule": {"threshold_eur": THRESH, "min_legacy": MIN_LEGACY, "ratio": RATIO,
                    "months": list(months), "seed_sets": list(seed_sets), "seed_offset": SEED_OFFSET}}
    json.dump(res, open(os.path.join(out, "verdict.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    if len(per):
        print("\n逐市场判定：")
        print(per.to_string(index=False))
    if refs:
        print("\n缓存参照（同三个月）：")
        print(pd.DataFrame(refs).pivot_table(index=["market", "cache", "trainer"], values="n_extreme",
                                             aggfunc="sum").to_string())
    print(f"\n结论：{overall}")
    return res
