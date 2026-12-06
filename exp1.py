"""
exp1.py — 实验 1 诊断与实验 4 预览（方案 v9）
=============================================
    python exp1.py tune --market DE                      # 校准开发期上选参并冻结（正式分数 scaled）
    python exp1.py run  --market DE --period calib       # 校准开发期（选参所用，样本内）
    python exp1.py run  --market DE --period warmup      # 在线暖启动期（未参与选参）
    python exp1.py run  --market DE --period test --confirm-test   # 正式，仅在全部冻结后运行一次
    python exp1.py tune --market DE --score additive     # 附录稳健性：加性 CQR 分数（v8 期间的口径）
    python exp1.py lock --market DE                      # 冻结候选方法集与代码（v9 R12）；之后 DE 不得再选参

分数（v9 0.2 第 2 条）：正式实验所有方法统一用两侧尺度化分数
    S_lo = (m − y)/a，S_hi = (y − m)/b，a = max(m − q05, ε)，b = max(q95 − m, ε)，
    ε = 训练期（2015-04-01 至状态起点）价格 MAD 的 1%。
加性分数只作附录稳健性，冻结文件分开存放：
    data/splits/exp1_calib_{市场}_scaled.json   （正式）
    data/splits/exp1_calib_{市场}.json          （加性，沿用 v8 期间的冻结值）

评估（方案 9.2）：组 PICP 与方法差值用移动块 bootstrap（--block 7 为主、14 为稳健性）；
各组另报 Wilson 区间；逐小时 Kupiec / Christoffersen 检验；日均 IS 的 DM 检验。

选参：只在校准开发期上、按平均区间得分 IS；冻结后不得改写（--force 会留下改写记录）。
校准器状态自校准开发期起点起连续累积，贯穿暖启动期与测试期（方案 7.1）。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os

import numpy as np
import pandas as pd

import cache as C
import calib as K
import evalstats as ES
import make_table1 as MT
import periods as PER

ROOT = os.path.dirname(os.path.abspath(__file__))
SPLITS = os.path.join(ROOT, "data", "splits")
RUNS = os.path.join(ROOT, "data", "meta", "runs")
ALPHA = K.ALPHA
TRAIN_START = pd.Timestamp("2015-04-01")

# ---------------------------------------------------------------- 方法网格（v9 R6–R9）
WINDOWS = (60, 90, 182, 365)
_ACI_GRID = [{"gamma": g, "window": w} for g in (0.001, 0.005, 0.01, 0.05) for w in WINDOWS]
_MVP_GRID = [{"n_buckets": m, "eta_mult": e, "window": 182}
             for m in (20, 40, 80) for e in (0.5, 1.0, 2.0)]
GRID = {"rolling_cqr": [{"window": w} for w in WINDOWS],
        "aci": _ACI_GRID,
        "rolling_cqr_asym": [{"window": w} for w in WINDOWS],
        "aci_asym": _ACI_GRID,
        "mondrian_asym": [{"window": w} for w in WINDOWS],
        "shrink_asym": [{"window": w, "kappa": k, "agg": g} for w in WINDOWS
                        for k in (10, 30, 100, 300) for g in ("max", "mean")],
        "mgoqt_asym": [{"gamma": g, "window": 182} for g in (0.01, 0.05, 0.1, 0.2, 0.5)],
        "mondrian_vol_asym": [{"window": w} for w in WINDOWS],
        "mondrian_ramp_asym": [{"window": w} for w in WINDOWS],
        "mondrian_netimp_asym": [{"window": w} for w in WINDOWS],
        "mgoqt_pooled_asym": [{"gamma": g, "window": 182}
                              for g in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5)],
        "mgoqt_dual_asym": [{"gamma_hour": gh, "gamma_group": gg, "window": 182}
                            for gh in (0.02, 0.05, 0.1, 0.2, 0.5)
                            for gg in (0.005, 0.01, 0.02, 0.05)],
        # MVP 两版（v9 R9）：桶数 m 与 η 倍数；η 的基准量级见 calib.mvp_eta
        "mvp_hourly_asym": _MVP_GRID,
        "mvp_pooled_asym": _MVP_GRID}
# 网格边界规则（v9 R7，对所有方法一视同仁，只执行一轮）：选中值落在可延伸的边界上就
# 向外延一档，延伸后即冻结。窗口 365 不再上延（校准开发期起点之前只有 274 天缓存）。
# scaled 口径是一次新的选参，按 R7 对它同样执行一轮边界延伸（只此一轮，之后冻结）：
# 首次 scaled 选参落在可延伸边界上的有 aci 的 γ=0.001、shrink 的 κ=300、
# mvp_pooled 的 m=80 与 η 倍数 2、mvp_hourly 的 η 倍数 0.5。加性口径不受影响。
GRID_EXT = {"scaled": {
    "aci": [{"gamma": 0.0005, "window": w} for w in WINDOWS],
    "shrink_asym": [{"window": w, "kappa": 1000, "agg": g} for w in WINDOWS for g in ("max", "mean")],
    "mvp_pooled_asym": ([{"n_buckets": 160, "eta_mult": x, "window": 182} for x in (0.5, 1.0, 2.0, 4.0)]
                        + [{"n_buckets": m, "eta_mult": 4.0, "window": 182} for m in (20, 40, 80)]),
    "mvp_hourly_asym": [{"n_buckets": m, "eta_mult": 0.25, "window": 182} for m in (20, 40, 80)]}}


def grid_for(name, score):
    return GRID[name] + GRID_EXT.get(score, {}).get(name, [])


SPLIT_WINDOW = 365
STRONG = ("rolling_cqr", "aci", "rolling_cqr_asym", "aci_asym")
MONDRIAN = {"mondrian_asym": "残余负荷 低/中/高", "mondrian_vol_asym": "高波动 是/否",
            "mondrian_ramp_asym": "高爬坡 是/否", "mondrian_netimp_asym": "高净进口 是/否"}
MULTI = ("shrink_asym", "mgoqt_asym", "mgoqt_pooled_asym", "mgoqt_dual_asym")
MVP = ("mvp_hourly_asym", "mvp_pooled_asym")
GROUPWISE = tuple(MONDRIAN) + MULTI + MVP
UNIT_FREE = ("mgoqt_asym", "mgoqt_pooled_asym", "mgoqt_dual_asym") + MVP
CAL_AXES = ["高波动", "高残余负荷", "低残余负荷", "高爬坡", "高净进口"]
GD = ["全样本", "高波动", "高残余负荷", "低残余负荷", "高爬坡", "高净进口"]
GE = ["[G_E] 实际尖峰", "[G_E] 实际负价", "[G_E] 实际高净进口"]
MAIN = "mgoqt_dual_asym"        # 方案 A 主算法（6.3：MVP 与 MG-OQT 相当或更差时采用更简单的 MG-OQT）
LOCK = os.path.join(SPLITS, "candidate_lock.json")
SOURCES = ("exp1.py", "calib.py", "evalstats.py", "make_table1.py")
DEFAULT_COMPARE = ("mvp_pooled_asym:shrink_asym,mgoqt_dual_asym:shrink_asym,"
                   "mvp_pooled_asym:mgoqt_dual_asym,mvp_pooled_asym:mondrian_asym,"
                   "mgoqt_dual_asym:mondrian_asym")


# ================================================================ 数据
def load_data(market, info_set="snapshot", method="lear_qra"):
    qc = C.read(market, info_set, method)
    days = pd.date_range(qc["target_date"].min(), qc["target_date"].max(), freq="D")
    if len(days) * 24 != len(qc):
        raise ValueError("QRA 缓存的日子不连续")
    di = days.get_indexer(pd.to_datetime(qc["target_date"]))
    hi_ = qc["hour"].to_numpy()

    def arr(col, fill=np.nan, dtype=float):
        a = np.full((len(days), 24), fill, dtype=dtype)
        a[di, hi_] = qc[col].to_numpy()
        return a

    D = {"days": days, "lo": arr(C.qcol(0.05)), "med": arr(C.qcol(0.5)),
         "hi": arr(C.qcol(0.95)), "exists": arr("exists", False, bool)}
    path = os.path.join(MT.PROC, f"{market}_hourly.parquet")
    panel = pd.read_parquet(path)
    panel = panel[~panel["dst_dup"].astype(bool)].copy()
    masks, used, _ = MT.build_groups(panel, None, "rolling", 90, 90)
    ld = pd.to_datetime(panel["local_date"].astype(str))
    pd_ = days.get_indexer(ld)
    ph = panel["delivery_hour"].to_numpy()
    keep = pd_ >= 0
    y = np.full((len(days), 24), np.nan)
    y[pd_[keep], ph[keep]] = panel["price"].to_numpy(dtype=float)[keep]
    ex = D["exists"]
    G = {"全样本": ex.copy()}
    for name in GD[1:] + GE:
        if name not in masks:
            print(f"  （分组 {name} 不存在，跳过）")
            continue
        g = np.zeros((len(days), 24), bool)
        g[pd_[keep], ph[keep]] = masks[name].to_numpy(dtype=bool)[keep]
        G[name] = g & ex
    if not np.isfinite(y[ex]).all():
        raise ValueError("存在的交付时段缺实际价格")
    b = phase_bounds(days)
    state_start = days[b["calib"][0]]
    tr = panel.loc[((ld >= TRAIN_START) & (ld < state_start)).to_numpy(), "price"].to_numpy(float)
    mad = float(np.median(np.abs(tr - np.median(tr))))
    D.update({"y": y, "G": G, "bounds": b, "eps": 0.01 * mad,
              "horizon": len(days) - b["calib"][0],
              "meta": {"qra_config_hash": str(qc["config_hash"].iloc[0]),
                       "panel_sha": MT.sha256_of(path)[:16], "group_axes": used,
                       "eps": 0.01 * mad, "train_mad": mad}})
    return D


def phase_bounds(days):
    P = PER.load_periods()["phases"]
    cal, test = P["dev_calib"], P["test"]
    idx = lambda d: int(days.get_indexer([pd.Timestamp(d)])[0])   # noqa: E731
    b = {"calib": (idx(cal[0]), idx(cal[1])),
         "warmup": (idx(cal[1]), idx(test[0])),
         "test": (idx(test[0]), len(days) if pd.Timestamp(test[1]) > days[-1]
                  else idx(test[1]))}
    for k, (a, e) in b.items():
        if a < 0 or e < 0 or a >= e:
            raise ValueError(f"阶段 {k} 超出 QRA 缓存范围 {days[0].date()}..{days[-1].date()}")
    return b


def cut(D, e):
    """截到第 e 天为止。所有方法只用过去，截断不改变 e 之前的结果，只省算力。"""
    E = dict(D)
    for k in ("lo", "med", "hi", "exists", "y"):
        E[k] = D[k][:e]
    E["G"] = {k: v[:e] for k, v in D["G"].items()}
    return E


def rl_partition(G):
    """Mondrian 的残余负荷划分 低 / 中 / 高（两轴由同一变量的 20% 与 80% 滚动分位定义，天然互斥）。"""
    low, high = G["低残余负荷"], G["高残余负荷"]
    if (low & high).any():
        raise ValueError("低 / 高残余负荷出现重叠，无法作为 Mondrian 划分")
    return np.where(low, 1, np.where(high, 2, 0))


_PART = {"mondrian_asym": rl_partition,
         "mondrian_vol_asym": lambda G: G["高波动"].astype(int),
         "mondrian_ramp_asym": lambda G: G["高爬坡"].astype(int),
         "mondrian_netimp_asym": lambda G: G["高净进口"].astype(int)}


def make_score(D, kind, name):
    lo, hi, y, ex = D["lo"], D["hi"], D["y"], D["exists"]
    if kind == "scaled":
        return K.Score("scaled", lo, hi, y, ex, med=D["med"], eps=D["eps"])
    if name in UNIT_FREE:                     # 加性口径下的在线跟踪类：按基础宽度归一（v8 期间写法）
        return K.Score("additive_w", lo, hi, y, ex)
    return K.Score("additive", lo, hi, y, ex)


def run_method(name, prm, D, kind, s, ea):
    if name == "raw_qr":
        return D["lo"].copy(), D["hi"].copy(), {}
    sc = make_score(D, kind, name)
    groups = {k: D["G"][k] for k in CAL_AXES if k in D["G"]}
    p = dict(prm)
    if name == "split_cqr":
        return K.calibrate("split", sc, shared=True, eval_start=ea, window=SPLIT_WINDOW)
    if name in ("rolling_cqr", "aci"):
        return K.calibrate(name.replace("_cqr", ""), sc, shared=True, start=s, **p)
    if name in ("rolling_cqr_asym", "aci_asym"):
        return K.calibrate(name.replace("_cqr", "").replace("_asym", ""), sc, start=s, **p)
    if name in _PART:
        return K.calibrate("mondrian", sc, start=s, part=_PART[name](D["G"]), **p)
    if name == "shrink_asym":
        return K.calibrate("shrink", sc, start=s, groups=groups, **p)
    if name == "mgoqt_asym":
        return K.calibrate("mgoqt_hourly", sc, start=s, groups=groups, **p)
    if name in ("mgoqt_pooled_asym", "mgoqt_dual_asym"):
        gh = p.pop("gamma_hour", None)
        gg = p.pop("gamma_group", None)
        g = p.pop("gamma", None)
        return K.calibrate("mgoqt_pooled", sc, start=s, groups=groups,
                           gamma_hour=gh if gh is not None else g,
                           gamma_group=gg if gg is not None else g, **p)
    if name in MVP:
        mode = "hourly" if name == "mvp_hourly_asym" else "pooled"
        return K.calibrate("mvp", sc, start=s, groups=groups, mode=mode,
                           horizon=D["horizon"], seed=0, **p)
    raise ValueError(name)


# ================================================================ 评估
def width_cells(base_w, valid, a, e, n_bins=5):
    """每个交付小时内，把基础区间宽度在评估期内分成五档（只用于评估）。"""
    cell = np.full(base_w[a:e].shape, -1)
    for h in range(24):
        v = valid[:, h]
        if v.sum() < n_bins:
            continue
        w = base_w[a:e][:, h]
        edges = np.quantile(w[v], np.linspace(0, 1, n_bins + 1)[1:-1])
        cell[v, h] = h * n_bins + np.searchsorted(edges, w[v], side="right")
    return cell


def boot_sets(n_days, n_boot, block, seed=0):
    rng = np.random.default_rng(seed)
    return [ES.block_indices(n_days, block, rng) for _ in range(n_boot)]


def evaluate(L, U, y, G, a, e, boots=None, base_w=None):
    rows = {}
    cov = (L <= y) & (y <= U)
    below, above = y < L, y > U
    cells = None
    if base_w is not None:
        full_v = G["全样本"][a:e] & np.isfinite(L[a:e])
        cells = width_cells(base_w, full_v, a, e)
        ncell = cells.max() + 1
        c_ok = cells >= 0
        hit = np.bincount(cells[c_ok], weights=cov[a:e][c_ok], minlength=ncell)
        tot = np.bincount(cells[c_ok], minlength=ncell)
        cell_rate = hit / np.maximum(tot, 1)
    width = U - L
    IS = K.interval_score(L, U, y)
    B = np.array(boots) if boots else None
    for g, m in G.items():
        mm = m[a:e] & np.isfinite(L[a:e])
        n = int(mm.sum())
        if n == 0:
            rows[g] = {"n": 0}
            continue
        c = cov[a:e][mm]
        x = int(c.sum())
        wl, wh = ES.wilson(x, n)
        r = {"n": n, "picp": x / n, "wilson_lo": wl, "wilson_hi": wh,
             "mpiw": float(width[a:e][mm].mean()), "is": float(IS[a:e][mm].mean()),
             "miss_below": float(below[a:e][mm].mean()),
             "miss_above": float(above[a:e][mm].mean())}
        if cells is not None:
            mc = mm & (cells >= 0)
            r["expected_given_width"] = float(cell_rate[cells[mc]].mean())
            r["width_adj_dev"] = float(cov[a:e][mc].mean() - r["expected_given_width"])
            if B is not None:
                exp_rate = np.where(cells >= 0, cell_rate[np.maximum(cells, 0)], 0.0)
                dd = np.where(mc, cov[a:e] - exp_rate, 0.0).sum(axis=1)
                nd = mc.sum(axis=1)
                bs = dd[B].sum(axis=1) / np.maximum(nd[B].sum(axis=1), 1)
                r["adj_ci_lo"], r["adj_ci_hi"] = (float(v) for v in np.quantile(bs, [0.025, 0.975]))
        if B is not None:
            cd = (cov[a:e] & mm).sum(axis=1)
            nd = mm.sum(axis=1)
            bs = cd[B].sum(axis=1) / np.maximum(nd[B].sum(axis=1), 1)
            r["ci_lo"], r["ci_hi"] = (float(v) for v in np.quantile(bs, [0.025, 0.975]))
        rows[g] = r
    full = G["全样本"][a:e] & np.isfinite(L[a:e])
    hour_p = [cov[a:e][:, h][full[:, h]].mean() for h in range(24) if full[:, h].any()]
    hour_ce = [abs(p - (1 - ALPHA)) for p in hour_p]
    hour_wu = max(max(0.0, (1 - ALPHA) - p) for p in hour_p)
    ce = lambda gs: max(abs(rows[g]["picp"] - (1 - ALPHA)) for g in gs if rows.get(g, {}).get("n"))  # noqa: E731
    wu = lambda gs: max(max(0.0, (1 - ALPHA) - rows[g]["picp"]) for g in gs if rows.get(g, {}).get("n"))  # noqa: E731
    gd = [g for g in GD if g in rows]
    ge = [g for g in GE if g in rows]
    joint_dev = hour_ce + [abs(rows[g]["picp"] - (1 - ALPHA)) for g in gd if rows[g].get("n")]
    summ = {"picp": rows["全样本"]["picp"], "mpiw": rows["全样本"]["mpiw"],
            "is": rows["全样本"]["is"], "wgce_hour": float(max(hour_ce)),
            "wgce_gd": ce(gd), "wu_gd": wu(gd),
            "wgce_ge": ce(ge) if ge else np.nan, "wu_ge": wu(ge) if ge else np.nan,
            "miss_below": rows["全样本"]["miss_below"], "miss_above": rows["全样本"]["miss_above"]}
    summ["wgce_joint"] = max(summ["wgce_hour"], summ["wgce_gd"])        # v9 R10 主指标
    summ["wu_joint"] = max(hour_wu, summ["wu_gd"])
    summ["joint_mean"] = float(np.mean(joint_dev))
    return rows, summ


def _day_table(L, U, y, G, a, e):
    """每天、每个联合组（24 个小时 + G_D 各组）的覆盖数与样本数，以及每天的 IS、宽度合计。"""
    cov = (L[a:e] <= y[a:e]) & (y[a:e] <= U[a:e])
    v = np.isfinite(L[a:e]) & G["全样本"][a:e]
    Cc, N = [], []
    for h in range(24):
        Cc.append((cov[:, h] & v[:, h]).astype(float))
        N.append(v[:, h].astype(float))
    for g in GD:
        if g in G:
            m = G[g][a:e] & v
            Cc.append((cov & m).sum(axis=1).astype(float))
            N.append(m.sum(axis=1).astype(float))
    low = G["低残余负荷"][a:e] & v
    IS = np.where(v, K.interval_score(L[a:e], U[a:e], y[a:e]), 0.0).sum(axis=1)
    W = np.where(v, U[a:e] - L[a:e], 0.0).sum(axis=1)
    return (np.stack(Cc, 1), np.stack(N, 1), IS, W, v.sum(axis=1).astype(float),
            (cov & low).sum(axis=1).astype(float), low.sum(axis=1).astype(float))


def paired_compare(lu_a, lu_b, y, G, a, e, boots, dm_lag=7):
    """两方法在同一组块重抽样上的差值；另对日均 IS 做 DM 检验（Newey–West，滞后 dm_lag 天）。"""
    ta, tb = _day_table(*lu_a, y, G, a, e), _day_table(*lu_b, y, G, a, e)

    def stats(t, idx):
        Cc, N, IS, W, n, cl, nl = (x[idx] for x in t)
        p = Cc.sum(0) / np.maximum(N.sum(0), 1)
        dev = np.abs(p - (1 - ALPHA))
        return {"joint": dev.max(), "joint_mean": dev.mean(), "is": IS.sum() / n.sum(),
                "mpiw": W.sum() / n.sum(), "low_rl": cl.sum() / max(nl.sum(), 1)}

    full = np.arange(e - a)
    sa0, sb0 = stats(ta, full), stats(tb, full)
    base = {k: sa0[k] - sb0[k] for k in sa0}
    bs = {k: [] for k in base}
    for idx in boots:
        sa, sb = stats(ta, idx), stats(tb, idx)
        for k in bs:
            bs[k].append(sa[k] - sb[k])
    out = {k: (base[k], *np.quantile(bs[k], [0.025, 0.975])) for k in base}
    na, nb = np.maximum(ta[4], 1), np.maximum(tb[4], 1)
    out["dm"] = ES.diebold_mariano(ta[2] / na, tb[2] / nb, lag=dm_lag)
    return out


# ================================================================ 候选集冻结（v9 R12）
def _file_sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()[:16]


def _sources():
    return {f: _file_sha(os.path.join(ROOT, f)) for f in SOURCES}


def check_lock(a, for_tune):
    """冻结后：代码不得再改；锁定市场不得再选参；其他市场可以用同一代码独立选参（复验）。"""
    if not os.path.exists(LOCK):
        if not for_tune:
            print("  （候选方法集尚未冻结：本次结果只作开发期预览）")
        return None
    lk = json.load(open(LOCK, encoding="utf-8"))
    now = _sources()
    diff = [f for f in SOURCES if now.get(f) != lk["sources"].get(f)]
    if diff and not a.force:
        raise SystemExit(f"候选集冻结后以下代码已改动：{diff}。冻结后不得修改方法代码；"
                         f"若确需修改，加 --force 并在修订记录中说明。")
    if for_tune and a.market == lk["market"] and not a.force:
        raise SystemExit(f"{a.market} 的候选集已于 {lk['frozen_at']} 冻结，不得再选参。")
    if not for_tune and a.market == lk["market"] and a.score == lk["score"]:
        if _file_sha(freeze_path(a.market, a.score)) != lk["params_sha"]:
            raise SystemExit("冻结参数文件与候选集冻结时不同，拒绝运行")
    return lk


def cmd_lock(a):
    p = freeze_path(a.market, "scaled")
    if not os.path.exists(p):
        raise SystemExit(f"没有 {p}，先完成 scaled 口径的 tune")
    fz = json.load(open(p, encoding="utf-8"))
    need = [m for m in STRONG + GROUPWISE if m not in fz["chosen"]]
    if need:
        raise SystemExit(f"冻结参数里还缺 {need}")
    if os.path.exists(LOCK) and not a.force:
        raise SystemExit(f"{LOCK} 已存在")
    rec = {"market": a.market, "score": "scaled", "main": MAIN,
           "methods": list(STRONG + GROUPWISE), "params_file": os.path.relpath(p, ROOT),
           "params_sha": _file_sha(p), "sources": _sources(),
           "frozen_at": _dt.datetime.now().isoformat(timespec="seconds"),
           "note": "v9 R12：候选方法集冻结；此后不增加变体、不改方法代码；其他市场用同一代码独立选参复验"}
    json.dump(rec, open(LOCK, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"候选方法集已冻结 → {LOCK}\n  主算法 {MAIN}；参数文件 sha {rec['params_sha']}；"
          f"代码 {rec['sources']}")


# ================================================================ tune
def freeze_path(market, kind):
    suffix = "" if kind == "additive" else f"_{kind}"
    return os.path.join(SPLITS, f"exp1_calib_{market}{suffix}.json")


def cmd_tune(a):
    check_lock(a, for_tune=True)
    D0 = load_data(a.market)
    days = D0["days"]
    s, e = D0["bounds"]["calib"]
    D = cut(D0, e)
    print(f"分数口径 {a.score}（ε = {D0['eps']:.3f} €/MWh）  选参区间（校准开发期）"
          f"{days[s].date()}..{days[e - 1].date()}   准则：平均区间得分 IS\n")
    only = set(a.only.split(",")) if a.only else None
    chosen, log = {}, {}
    for name in GRID:
        grid = grid_for(name, a.score)
        if only and name not in only:
            continue
        res = []
        for p in grid:
            L, U, info = run_method(name, p, D, a.score, s, s)
            _, sm = evaluate(L, U, D["y"], {"全样本": D["G"]["全样本"]}, s, e)
            res.append((sm["is"], p, sm))
            extra = f"  截断 {info['clipped']}" if "clipped" in info else ""
            extra += f"  顶格 {info['top_capped']}" if "top_capped" in info else ""
            print(f"  {name:18s} {json.dumps(p):52s} IS {sm['is']:7.2f}  "
                  f"PICP {sm['picp']:.1%}  MPIW {sm['mpiw']:6.2f}{extra}")
        best = min(res, key=lambda r: r[0])
        chosen[name] = best[1]
        log[name] = [{"params": p, "is": v, "picp": sm["picp"], "mpiw": sm["mpiw"]}
                     for v, p, sm in res]
        edge = ""
        for k in best[1]:
            vals = sorted({p[k] for p in grid if isinstance(p[k], (int, float))})
            if len(vals) > 2 and best[1][k] in (vals[0], vals[-1]):
                edge += f"  ！{k}={best[1][k]} 落在网格边界"
        print(f"  → {name} 取 {json.dumps(best[1])}{edge}\n")
    meta = D0["meta"]
    rec = {"market": a.market, "score": a.score, "chosen": chosen, "split_window": SPLIT_WINDOW,
           "criterion": "mean interval score on dev_calib",
           "tuned_on": [str(days[s].date()), str(days[e - 1].date())],
           "state_start": str(days[s].date()), "grid": log, "data": meta,
           "frozen_at": _dt.datetime.now().isoformat(timespec="seconds")}
    p = freeze_path(a.market, a.score)
    if os.path.exists(p):
        old = json.load(open(p, encoding="utf-8"))
        same_data = old["data"]["qra_config_hash"] == meta["qra_config_hash"]
        changed = [k for k in chosen if k in old["chosen"] and chosen[k] != old["chosen"][k]]
        added = [k for k in chosen if k not in old["chosen"]]
        if same_data and not changed and not added:
            print(f"与已冻结的 {p} 一致，不改写")
            return
        if (not same_data or changed) and not a.force:
            raise SystemExit(f"{p} 已冻结，而 {changed or '数据'} 的结果不同。"
                             f"若确需改写，加 --force 并在论文里说明原因。")
        if added and same_data and not changed:
            for k in added:
                old["chosen"][k] = chosen[k]
                old["grid"][k] = log[k]
            old.setdefault("additions", []).append(
                {"methods": added, "at": _dt.datetime.now().isoformat(timespec="seconds")})
            json.dump(old, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=str)
            print(f"已追加冻结 {added} → {p}（原有方法不变）")
            return
        merged = dict(old["chosen"])
        merged.update(chosen)
        rec["chosen"] = merged
        rec["grid"] = {**old.get("grid", {}), **log}
        rec["supersedes"] = old
    os.makedirs(SPLITS, exist_ok=True)
    json.dump(rec, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=str)
    print(f"已冻结 → {p}")


# ================================================================ run
def cmd_run(a):
    p = freeze_path(a.market, a.score)
    if not os.path.exists(p):
        raise SystemExit(f"没有冻结的校准参数 {p}，先运行 python exp1.py tune --market {a.market}"
                         + ("" if a.score == "scaled" else f" --score {a.score}"))
    fz = json.load(open(p, encoding="utf-8"))
    lk = check_lock(a, for_tune=False)
    if a.period == "test" and not a.confirm_test:
        raise SystemExit("测试期结果只在全部设置冻结后查看一次。确认后加 --confirm-test。")
    D0 = load_data(a.market)
    if D0["meta"]["qra_config_hash"] != fz["data"]["qra_config_hash"]:
        raise SystemExit("QRA 缓存与冻结参数时所用的不是同一套，拒绝运行")
    days = D0["days"]
    s = D0["bounds"]["calib"][0]
    ea, ee = D0["bounds"][a.period]
    missing = [m for m in STRONG + GROUPWISE if m not in fz["chosen"]]
    if missing:
        raise SystemExit(f"冻结文件里还没有 {missing}：先运行 tune（只追加新方法，已冻结的参数不变）")
    D = cut(D0, ee)
    y, G = D["y"], D["G"]
    print(f"实验 1 / 4  {a.market}  分数 {a.score}  {a.period}  {days[ea].date()}..{days[ee - 1].date()}"
          f"  状态起点 {days[s].date()}  块 bootstrap {a.block} 天 × {a.n_boot}")
    boots = boot_sets(ee - ea, a.n_boot, a.block)
    base = [("raw_qr", {}), ("split_cqr", {})] + [(m, fz["chosen"][m]) for m in STRONG]
    methods = base + [(m, fz["chosen"][m]) for m in GROUPWISE]
    table, summ, LU, tests = {}, {}, {}, {}
    for name, prm in methods:
        L, U, info = run_method(name, prm, D, a.score, s, ea)
        LU[name] = (L, U)
        rows, sm = evaluate(L, U, y, G, ea, ee, boots=boots, base_w=D["hi"] - D["lo"])
        valid = G["全样本"][ea:ee] & np.isfinite(L[ea:ee])
        tests[name] = ES.hourly_coverage_tests(L[ea:ee], U[ea:ee], y[ea:ee], valid, ALPHA)
        table[name], summ[name] = rows, sm
        extra = ""
        if name == "split_cqr":
            extra = f"   Q={info['Q']:.3f} / {info.get('Q_hi', info['Q']):.3f}（{info['n_cal']} 个分数）"
        extra += f"   ACI 截断 {info['clipped']}" if "clipped" in info else ""
        extra += f"   类内回退 {info['fallback']}" if "fallback" in info else ""
        extra += f"   η={info['eta']:.4f} 顶格 {info['top_capped']}" if "top_capped" in info else ""
        print(f"  {name:20s} {json.dumps(prm)}{extra}")

    groups = [g for g in GD + GE if g in G]

    def picp_block(title, ms):
        print(f"\n{title}  各组 PICP（名义 {1 - ALPHA:.0%}），括号内为 {a.block} 天块 bootstrap 95% 区间")
        print(f"{'组':16s}{'n':>7s}" + "".join(f"{m:>22s}" for m in ms))
        for g in groups:
            n = table["raw_qr"][g]["n"]
            cells = []
            for m in ms:
                r = table[m][g]
                if not r.get("n"):
                    cells.append(f"{'—':>22s}")
                    continue
                ci = f"({r['ci_lo']:.1%},{r['ci_hi']:.1%})" if "ci_lo" in r else ""
                cells.append(f"{r['picp']:>8.1%} {ci:>13s}")
            print(f"{g:16s}{n:>7d}" + "".join(cells))
        print(f"{'':16s}{'':>7s}" + "".join(f"{m:>22s}" for m in ms))
        for k, lab in [("mpiw", "MPIW"), ("is", "IS"), ("wgce_hour", "逐小时 WGCE"),
                       ("wgce_gd", "WGCE (G_D)"), ("wgce_joint", "联合 WGCE ★"),
                       ("joint_mean", "联合平均偏差"), ("wu_joint", "联合 WU"), ("wgce_ge", "WGCE (G_E)")]:
            fmt = (lambda v: f"{v:>22.2f}") if k in ("mpiw", "is") else (lambda v: f"{v:>22.1%}")
            print(f"{lab:16s}{'':>7s}" + "".join(fmt(summ[m][k]) for m in ms))

    def direction_block(title, ms):
        print(f"\n{title}：低于下界 / 高于上界 / 控制基础宽度后的覆盖偏差（* = {a.block} 天块区间不含 0）")
        print(f"{'组':16s}" + "".join(f"{m:>30s}" for m in ms))
        for g in groups:
            cells = []
            for m in ms:
                r = table[m][g]
                if not r.get("n"):
                    cells.append(f"{'—':>30s}")
                    continue
                star = ("*" if "adj_ci_lo" in r and not (r["adj_ci_lo"] <= 0 <= r["adj_ci_hi"]) else " ")
                cells.append(f"{r['miss_below']:>9.1%} {r['miss_above']:>7.1%} "
                             f"{r.get('width_adj_dev', np.nan):>+10.1%}{star}")
            print(f"{g:16s}" + "".join(cells))

    picp_block("【一】基线", [m for m, _ in base])
    direction_block("漏覆盖方向与宽度调整（强基线）", list(STRONG))
    picp_block("【二】Mondrian 族（每个事前轴一种划分，事先规定、全部报告）", ["aci_asym"] + list(MONDRIAN))
    print("  划分：" + "；".join(f"{m} = {d}" for m, d in MONDRIAN.items()))
    picp_block("【三】收缩与 MG-OQT", ["aci_asym"] + list(MULTI))
    picp_block("【四】MVP（逐小时版 / 同池版）", ["aci_asym", "shrink_asym", "mgoqt_dual_asym"] + list(MVP))
    direction_block("漏覆盖方向与宽度调整（多组方法）",
                    ["shrink_asym", "mgoqt_dual_asym"] + list(MVP))

    print("\n【总览】★ 联合 WGCE = {24 个小时} ∪ {G_D 各组} 上的最大覆盖偏差（v9 R10）；"
          "K / CC = 逐小时 Kupiec / Christoffersen 条件覆盖检验在 5% 水平被拒绝的小时数")
    cols = [("picp", "PICP", "%"), ("mpiw", "MPIW", "f"), ("is", "IS", "f"),
            ("wgce_hour", "逐小时", "%"), ("wgce_gd", "G_D", "%"), ("wgce_joint", "联合★", "%"),
            ("joint_mean", "联合均", "%"), ("wgce_ge", "G_E", "%"),
            ("miss_below", "下漏", "%"), ("miss_above", "上漏", "%")]
    print(f"{'方法':22s}" + "".join(f"{c[1]:>8s}" for c in cols) + f"{'低残余':>8s}{'K':>8s}{'CC':>7s}")
    for m, _ in methods:
        sm = summ[m]
        cells = "".join(f"{sm[k]:>8.1%}" if f == "%" else f"{sm[k]:>8.2f}" for k, _, f in cols)
        t = tests[m]
        print(f"{m:22s}{cells}{table[m]['低残余负荷']['picp']:>8.1%}"
              f"{t['kupiec']:>5d}/{t['hours']:<2d}{t['cc']:>4d}/{t['hours']:<2d}")

    pairs = [q.split(":") for q in a.compare.split(",")] if a.compare else []
    if pairs:
        print(f"\n成对比较（{a.block} 天移动块 bootstrap {a.n_boot} 次，同一组重抽样；Δ = 前者 − 后者；"
              f"日均 IS 另做 DM 检验）")
        for A, B in pairs:
            if A not in LU or B not in LU:
                print(f"  跳过 {A}:{B}（方法不存在）")
                continue
            r = paired_compare(LU[A], LU[B], y, G, ea, ee, boots)
            print(f"  {A} vs {B}")
            for k, lab in (("joint", "联合 WGCE"), ("joint_mean", "联合平均偏差"), ("is", "IS"),
                           ("mpiw", "MPIW"), ("low_rl", "低残余负荷 PICP")):
                d, lo_, hi_ = r[k]
                fmt = (lambda v: f"{v:+.2f}") if k in ("is", "mpiw") else (lambda v: f"{v:+.1%}")
                sig = "*" if not (lo_ <= 0 <= hi_) else " "
                print(f"    Δ{lab:14s} {fmt(d):>8s}  ({fmt(lo_)}, {fmt(hi_)}){sig}")
            st, pv, md = r["dm"]
            print(f"    DM（日均 IS）     统计量 {st:+.2f}  p = {pv:.3f}")
        print("  * = 95% 区间不含 0。联合 WGCE 是最大值统计量，区间只作参考；"
              "方法间显著性以联合平均偏差与 DM 检验为准")

    # 降级 B 判定（v9 R11）：主算法 vs {Mondrian 族中联合 WGCE 最好者, 收缩} 中较强者
    rivals = list(MONDRIAN) + ["shrink_asym"]
    comp = min(rivals, key=lambda m: summ[m]["wgce_joint"])
    rb = paired_compare(LU[MAIN], LU[comp], y, G, ea, ee, boots)
    gap = summ[comp]["wgce_joint"] - summ[MAIN]["wgce_joint"]
    jm, jlo, jhi = rb["joint_mean"]
    trig_b = gap < 0.02 or (jlo <= 0 <= jhi)
    print(f"\n降级 B 判定（v9 R11）：主算法 {MAIN} vs 较强对照 {comp}")
    print(f"  联合 WGCE 差距（对照 − 主算法）{gap:+.1%}   联合平均偏差差值（主算法 − 对照）{jm:+.1%}"
          f"（{jlo:+.1%}, {jhi:+.1%}）")
    tagb = "" if a.period == "test" else "  ——预览，非正式判定"
    print(f"  结论：{'触发 B' if trig_b else '不触发 B'}{tagb}")

    print("\n敏感性：强基线在整个参数网格上的 G_D 最大覆盖偏差")
    sens = []
    for m in STRONG:
        for prm in grid_for(m, a.score):
            L, U, _ = run_method(m, prm, D, a.score, s, ea)
            _, sm = evaluate(L, U, y, G, ea, ee)
            sens.append({"method": m, **prm, **sm})
            print(f"  {m:18s} {json.dumps(prm):34s} PICP {sm['picp']:6.1%}  "
                  f"WGCE(G_D) {sm['wgce_gd']:5.1%}  MPIW {sm['mpiw']:7.2f}")
    grid_min = min(r["wgce_gd"] for r in sens)
    print(f"  网格内最小的 G_D 最大偏差：{grid_min:.1%}")

    print("\n判定规则（实验 1，v9 R2）：组偏差 ≥ 2 pp 且块 bootstrap 95% 区间不含 90% 才计为误校准")
    flagged = {}
    for m in STRONG:
        sig = [g for g in GD if g in table[m] and "ci_lo" in table[m][g]
               and abs(table[m][g]["picp"] - (1 - ALPHA)) >= 0.02
               and not (table[m][g]["ci_lo"] <= 1 - ALPHA <= table[m][g]["ci_hi"])]
        flagged[m] = sig
        print(f"  {m:18s} G_D 最大覆盖偏差 {summ[m]['wgce_gd']:.1%}   误校准组：{sig if sig else '无'}")
    trig = any(not v for v in flagged.values())
    verdict = ("触发 A（有强基线在所有 G_D 组上都不构成误校准）" if trig
               else "不触发 A（每个强基线都至少有一个误校准组）")
    if not trig and grid_min < 0.02:
        verdict += "；但网格内有参数使所有 G_D 组偏差 < 2 pp，须如实报告"
    tag = "" if a.period == "test" else "  ——预览，非正式判定"
    print(f"  结论：{verdict}{tag}")

    run_id = f"exp1_{a.market}_{a.score}_{a.period}_{_dt.datetime.now():%Y%m%d_%H%M%S}"
    out = os.path.join(RUNS, run_id)
    os.makedirs(out, exist_ok=True)
    long = pd.DataFrame([{"method": m, "group": g, **table[m][g]} for m, _ in methods for g in groups])
    long.to_csv(os.path.join(out, "group_coverage.csv"), index=False, encoding="utf-8-sig")
    sm_df = pd.DataFrame(summ).T
    for m in sm_df.index:
        for k, v in tests[m].items():
            sm_df.loc[m, f"test_{k}"] = v
    sm_df.to_csv(os.path.join(out, "summary.csv"), encoding="utf-8-sig")
    pd.DataFrame(sens).to_csv(os.path.join(out, "sensitivity.csv"), index=False, encoding="utf-8-sig")
    json.dump({"period": a.period, "score": a.score, "block": a.block, "n_boot": a.n_boot,
               "range": [str(days[ea].date()), str(days[ee - 1].date())],
               "frozen": fz["chosen"], "frozen_at": fz["frozen_at"], "data": D0["meta"],
               "sources": _sources(),
               "verdict": verdict, "rule_b": {"rival": comp, "gap": gap, "joint_mean_diff": [jm, jlo, jhi],
                                                "triggered": bool(trig_b)},
               "candidate_lock": lk, "run_at": _dt.datetime.now().isoformat(timespec="seconds")},
              open(os.path.join(out, "run_manifest.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2, default=str)
    print(f"\n结果 → {os.path.relpath(out, ROOT)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tune", "run", "lock"])
    ap.add_argument("--market", default="DE")
    ap.add_argument("--score", default="scaled", choices=["scaled", "additive"])
    ap.add_argument("--period", default="warmup", choices=["calib", "warmup", "test"])
    ap.add_argument("--confirm-test", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", default="", help="tune 只跑这些方法（逗号分隔），其余冻结值不变")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--block", type=int, default=7, help="移动块 bootstrap 块长（天）：7 为主，14 为稳健性")
    ap.add_argument("--compare", default=DEFAULT_COMPARE, help="成对比较 A:B,C:D；传空字符串关闭")
    a = ap.parse_args()
    {"tune": cmd_tune, "run": cmd_run, "lock": cmd_lock}[a.cmd](a)


if __name__ == "__main__":
    main()
