"""
run_tft.py — 风险辅助的深度多分位数预测器：逐月重训并写入缓存（v9.4 R31、R32）
===============================================================================
    python run_tft.py --market DE --kind TFT                 # 完整版（λ_risk 取网络开发期选定值）
    python run_tft.py --market DE --kind TFT --stop-grad     # stop-grad 版（= 仅分位数骨干 + 可分组的风险头）
    python run_tft.py --market DE --kind MLP
    python run_tft.py --market DE --kind TCN --jobs 8 --threads 1

前提：tft_dev.py 已为该市场、该骨干写出 data/splits/tft_dev_<市场>_<骨干>.json（网络开发期选参结果）。
写入 data/cache/<市场>/<信息集>/<骨干小写>_<full|sg>/，例如 tft_full、tft_sg、mlp_full。

协议（R31）：扩展窗口，训练起点 2015-04-01，最后 3 个月按时间顺序作早停验证，标签截止为上月末；
每月从头训练；AdamW，batch 64，最多 100 轮，验证集总损失 10 轮不降即停。三种骨干都用 5 个种子
（v9.6 R37），分位数取平均后排序、风险概率取平均；各种子的 5%/50%/95% 分位与
风险概率同存于缓存，供种子敏感性分析。缓存自 2019-10 起。
回算：每月另存新模型在早停验证集上的风险概率（<方法目录>/_backcast/），只供学习组漂移诊断（R35）。
风险标签：z_high = 1{Y > u_high_90d}，z_neg = 1{Y < 0}；正类权重 sqrt(N_neg/N_pos)，只按训练部分
（不含验证集）计算；训练部分正例少于 50 个时段的输出当月不启用，概率记为空（R32）。
价格变换（asinh，方案 3.2）与特征标准化的参数只在训练窗口（训练 + 验证，均不晚于标签截止）上拟合。
按样本归一化（cfg["revin"]，v9.7 R38）：每个样本用自己回看窗口内的历史价格均值 μ 与标准差 σ（下限 1 €/MWh）
把历史价格、目标与价格尺度的事前特征（u_high_* 取 (x−μ)/σ，price_vol_* 取 x/σ）变成相对量，μ、σ 本身不作输入；
输出分位 = μ + σ·q'。这是 TFT 参考实现（pytorch-forecasting 的 EncoderNormalizer）与 RevIN 的做法，
使模型能外推到训练期没见过的价格水平。μ、σ 只用零点之前的价格，没有前视。
测试期（2021-07 起）的月份照常生成，但不打印任何指标。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import torch

import cache as C
import dataset as DS
import nets as N
import periods as PER

TRAIN_START = pd.Timestamp("2015-04-01")
MAX_HIST = 336                                   # 网络开发期回看长度的上限，样本按此构造后再截取
LAST_DAY = "2025-09-30"
TRAIN = {"max_epochs": 100, "batch": 64, "patience": 10}
N_SEEDS = {"TFT": 5, "MLP": 5, "TCN": 5}        # v9.6 R37：三种骨干统一 5 个种子，集成之间才可比
MIN_POS = 50
SIGMA_FLOOR = 1.0                                # 按样本归一化时标准差的下限（€/MWh）
LEVEL_PREFIX, SPREAD_PREFIX = ("u_high_",), ("price_vol_",)   # 价格尺度的事前特征：水平型、离散型
SEED_COLS_Q = (0.05, 0.50, 0.95)
SPLITS = os.path.join(C.ROOT, "data", "splits")
SAMPLES = os.path.join(C.ROOT, "data", "cache", "_samples")


# ------------------------------------------------------------------ 样本数组
def _sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def build_arrays(market, info_set="snapshot", data_file=None, verbose=True, impute=True):
    """全部交付日的样本数组：XH (N, 336, Fh)、XF (N, 24, Ff)、Y (N, 24)、days。
    首次构造后按「面板哈希 + 特征表哈希」缓存为 npz。data_file 只供测试（合成数据）。"""
    if data_file:
        with open(data_file, "rb") as f:
            return pickle.load(f)
    path = os.path.join(DS.PROC, f"{market}_hourly.parquet")
    panel = DS.load_panel(market, info_set=info_set)
    spec = DS.SampleSpec.from_panel(panel, history_hours=MAX_HIST, info_set=info_set)
    key = f"{market}_{info_set}_{_sha(path)}_{spec.feature_schema_hash}"
    npz = os.path.join(SAMPLES, key + ".npz")
    if not os.path.exists(npz):
        if verbose:
            print(f"  构造样本 {market} {info_set}（首次运行，之后读缓存）…")
        ss = DS.build_samples(panel, spec, TRAIN_START, LAST_DAY, verbose=verbose)
        os.makedirs(SAMPLES, exist_ok=True)
        np.savez_compressed(
            npz, XH=np.stack([s.x_history for s in ss]).astype(np.float32),
            XF=np.stack([s.x_future for s in ss]).astype(np.float32),
            Y=np.stack([s.y for s in ss]).astype(np.float64),
            days=np.array([np.datetime64(s.target_date) for s in ss]),
            feat=np.array(spec.future_names), hist=np.array(spec.history_names))
    z = np.load(npz, allow_pickle=False)
    feat = [str(x) for x in z["feat"]]
    if "u_high_90d" not in feat:
        raise ValueError("事前特征里没有 u_high_90d，无法定义高价风险标签")
    if impute:
        XF, n_slot = fill_nonexistent_slots(z["XF"])
        XF, n_fill, n_miss = ffill_slot(XF)
    else:
        XF, n_slot, n_fill, n_miss = z["XF"], 0, 0, 0
    if verbose and (n_slot or n_miss):
        print(f"  不存在的时段 {n_slot} 个按当天相邻时段填补；其余缺失 {n_miss} 个值，按同时段向前填补 {n_fill} 个"
              f"（最多回溯 {FFILL_DAYS} 天）")
    return {"XH": z["XH"], "XF": XF, "Y": z["Y"], "days": pd.DatetimeIndex(z["days"]),
            "feat": feat, "hist": [str(x) for x in z["hist"]], "u_idx": feat.index("u_high_90d"),
            "key": key}


FFILL_DAYS = 7
IMPUTE_RULE = f"non-existent slot <- same-day adjacent slot (R43); slot forward-fill <= {FFILL_DAYS} days (R39)"


def fill_nonexistent_slots(XF):
    """当天不存在的时段（春季夏令时的 02:00：整行特征缺失）用同一天相邻的存在时段填补，先取前一个、否则取后一个
    （v9.9 R43）。这样星期、节假日等当天不变的特征在 24 个时段上保持一致。同一天的事前特征在闸门前都已发布，
    没有前视。返回 (填补后的数组, 填补的时段数)。"""
    X = XF.copy()
    empty = ~np.isfinite(X).any(-1)                         # (N, 24)：整行缺失 = 该时段不存在
    n = 0
    for i, h in zip(*np.nonzero(empty)):
        for hh in [h - k for k in range(1, 24) if h - k >= 0] + [h + k for k in range(1, 24) if h + k < 24]:
            if not empty[i, hh]:
                X[i, h] = X[i, hh]
                n += 1
                break
    return X, n


def ffill_slot(XF, max_days=FFILL_DAYS):
    """事前特征缺失时，用同一交付时段最近一次可得的值填补，只向过去取，最多回溯 max_days 天（v9.7 R39）。
    前几天的事前特征在当前闸门之前早已发布，没有前视。返回 (填补后的数组, 填补个数)。"""
    X = XF.copy()
    miss = ~np.isfinite(X)
    filled = 0
    for lag in range(1, max_days + 1):
        still = ~np.isfinite(X)
        if not still[lag:].any():
            break
        src = XF[:-lag]                                   # 始终取原始值，避免填补值被再次传递、突破回溯上限
        take = still[lag:] & np.isfinite(src)
        X[lag:][take] = src[take]
        filled += int(take.sum())
    return X, filled, int(miss.sum())


def pipeline_tag(A):
    """数据预处理管线的指纹：样本缓存、缺失填补规则、按样本归一化的设置。选参日志与选参文件都按它区分，
    管线一变，旧的选参成绩就不会被复用（v9.9 R44）。"""
    spec = {"samples": A["key"], "impute": IMPUTE_RULE, "sigma_floor": SIGMA_FLOOR,
            "level": list(LEVEL_PREFIX), "spread": list(SPREAD_PREFIX)}
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:10]


def labels(A):
    Y, u = A["Y"], A["XF"][..., A["u_idx"]].astype(np.float64)
    with np.errstate(invalid="ignore"):
        zh = (Y > u).astype(np.float32)
        zn = (Y < 0).astype(np.float32)
    valid = np.isfinite(Y) & np.isfinite(A["XF"]).all(-1) & np.isfinite(u)
    return np.stack([zh, zn], -1), valid


def rows_between(days, lo, hi):
    return np.flatnonzero((days >= pd.Timestamp(lo)) & (days <= pd.Timestamp(hi)))


# ------------------------------------------------------------------ 单个成员
class Design:
    """网络输入的预处理（按样本归一化或全局变换 + 特征标准化 + 可选截断）。参数只在训练窗口上拟合。
    arrays(idx) 返回送入网络的 numpy 数组 (xh, xf, y)；to_price(qz, idx) 把标准化尺度的分位还原成价格。"""

    def __init__(self, A, fit_idx, val_idx, cfg):
        self.A, self.cfg = A, cfg
        self.L = int(cfg["lookback"])
        self.revin = bool(cfg.get("revin", False))
        if self.revin and cfg.get("price_transform", False):
            raise ValueError("按样本归一化与价格变换不能同时开启")
        self.Z, self.valid = labels(A)
        fitval = np.r_[fit_idx, val_idx]
        Y, valid = A["Y"], self.valid
        XF = A["XF"].astype(np.float64)
        feat = A["feat"]
        lvl = [i for i, f in enumerate(feat) if f.startswith(LEVEL_PREFIX)]
        spr = [i for i, f in enumerate(feat) if f.startswith(SPREAD_PREFIX)]
        if self.revin:
            # 按样本的价格水平与尺度：取该样本回看窗口内的历史价格（只含零点之前，无前视）
            h = A["XH"][:, -self.L:, 0].astype(np.float64)
            self.mu = np.nanmean(h, axis=1)
            self.sd = np.maximum(np.nanstd(h, axis=1), SIGMA_FLOOR)
            XF = XF.copy()
            XF[..., lvl] = (XF[..., lvl] - self.mu[:, None, None]) / self.sd[:, None, None]
            XF[..., spr] = XF[..., spr] / self.sd[:, None, None]
            # 不把 μ、σ 本身作输入：新价格水平下它们经全局标准化后远超训练范围，会把外推问题带回来（RevIN 的做法）
            self.fwd = self.inv = None
        else:
            yv = Y[fitval][valid[fitval]]
            if cfg.get("price_transform", True):
                pt = DS.PriceTransform.fit(yv)
                self.fwd, self.inv = pt.forward, pt.inverse
            else:
                mu, sd = float(np.mean(yv)), float(np.std(yv)) or 1.0
                self.fwd, self.inv = (lambda v: (np.asarray(v) - mu) / sd), (lambda z: np.asarray(z) * sd + mu)
        fm = np.where(valid[fitval][..., None], XF[fitval], np.nan).reshape(-1, XF.shape[-1])
        self.fmu, fsd = np.nanmean(fm, 0), np.nanstd(fm, 0)
        self.fsd = np.where(fsd > 0, fsd, 1.0)
        self.XF = XF

    def arrays(self, idx, clip=True):
        A, Y, valid = self.A, self.A["Y"], self.valid
        if self.revin:
            m, s_ = self.mu[idx], self.sd[idx]
            xh = (A["XH"][idx, -self.L:, :].astype(np.float64) - m[:, None, None]) / s_[:, None, None]
            y = np.nan_to_num((np.where(valid[idx], Y[idx], 0.0) - m[:, None]) / s_[:, None])
        else:
            xh = self.fwd(A["XH"][idx, -self.L:, :].astype(np.float64))      # 历史只有价格：与目标同一变换
            y = np.nan_to_num(self.fwd(np.where(valid[idx], Y[idx], 0.0)))
        xh = np.nan_to_num(xh)
        xf = np.nan_to_num((self.XF[idx] - self.fmu) / self.fsd)
        c = self.cfg.get("input_clip")
        if clip and c:                                                    # v9.8 R40：MLP 没有归一化层，输入截断
            xh, xf = np.clip(xh, -c, c), np.clip(xf, -c, c)
        return xh, xf, y

    def to_price(self, qz, idx):
        if self.revin:
            m, s_ = self.mu[idx], self.sd[idx]
            return np.sort(m[:, None, None] + s_[:, None, None] * qz, axis=-1)
        return np.sort(self.inv(qz), axis=-1)


def fit_one(A, fit_idx, val_idx, te_idx, kind, cfg, seed, device, stop_grad=False, train=None):
    """训练一个成员，返回 (Q (n_te,24,7) 原始价格尺度, P (n_te,24,2) 或含 nan, info)。"""
    tr = {**TRAIN, **(train or {})}
    dev = torch.device(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    L = int(cfg["lookback"])
    ds = Design(A, fit_idx, val_idx, cfg)
    Z, valid = ds.Z, ds.valid

    def tens(idx):
        xh, xf, y = ds.arrays(idx)
        return (torch.as_tensor(xh, dtype=torch.float32, device=dev),
                torch.as_tensor(xf, dtype=torch.float32, device=dev),
                torch.as_tensor(y, dtype=torch.float32, device=dev),
                torch.as_tensor(Z[idx], device=dev),
                torch.as_tensor(valid[idx], device=dev))

    xh_tr, xf_tr, y_tr, z_tr, m_tr = tens(fit_idx)
    xh_va, xf_va, y_va, z_va, m_va = tens(val_idx)
    xh_te, xf_te, _, _, _ = tens(te_idx)
    pos = [float(z_tr[..., k][m_tr].sum()) for k in range(2)]
    active = [p >= MIN_POS for p in pos]
    pw = [N.pos_weight_of(z_tr[..., k], m_tr) if active[k] else float("nan") for k in range(2)]

    kw = {"hidden": 4 * int(cfg["d"])} if kind == "MLP" else {}
    net = N.build(kind, xh_tr.shape[-1], xf_tr.shape[-1], d=int(cfg["d"]), heads=int(cfg.get("heads", 4)),
                  dropout=float(cfg["dropout"]), stop_grad=stop_grad, history_hours=L, **kw).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=float(cfg["lr"]))
    lam = float(cfg["lam"])
    best, best_state, best_ep, wait, ep = float("inf"), None, 0, 0, 0
    n = xh_tr.shape[0]
    for ep in range(1, tr["max_epochs"] + 1):
        net.train()
        perm = torch.as_tensor(rng.permutation(n), device=dev)
        for b in range(0, n, tr["batch"]):
            i = perm[b:b + tr["batch"]]
            opt.zero_grad(set_to_none=True)
            loss, _, _ = N.total_loss(net(xh_tr[i], xf_tr[i]), y_tr[i], z_tr[i], m_tr[i], lam, pw, active)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v, _, _ = N.total_loss(net(xh_va, xf_va), y_va, z_va, m_va, lam, pw, active)
            v = float(v)
        if v < best:
            best, best_ep, wait = v, ep, 0
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            wait += 1
            if wait >= tr["patience"]:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        out = net(xh_te, xf_te)
        p_val = torch.sigmoid(net(xh_va, xf_va)["logits"]).cpu().double().numpy()
    Q = ds.to_price(out["q"].cpu().double().numpy(), te_idx)
    P = torch.sigmoid(out["logits"]).cpu().double().numpy()
    for k in range(2):
        if not active[k]:
            P[..., k] = np.nan
            p_val[..., k] = np.nan
    return Q, P, {"p_val": p_val, "best_epoch": best_ep, "stop_epoch": ep, "best_val": best, "active": active,
                  "pos": pos, "pos_weight": pw, "seconds": time.time() - t0}


# ------------------------------------------------------------------ 每月任务
_A = {}


def _arrays(market, info_set, data_file):
    key = (market, info_set, data_file)
    if key not in _A:
        _A[key] = build_arrays(market, info_set, data_file, verbose=False)
    return _A[key]


def _init_worker(market, info_set, threads, data_file):
    torch.set_num_threads(threads)
    _arrays(market, info_set, data_file)


def seed_of(month, k):
    return int(f"{month:%Y%m}") * 10 + k


def month_task(market, info_set, method, config, kind, cfg, stop_grad, n_seeds, dev, w, blind_from, src,
               cache_root=None, train=None, data_file=None):
    A = _arrays(market, info_set, data_file)
    root = cache_root or C.CACHE
    days = A["days"]
    fit_idx = rows_between(days, w.fit_start, w.fit_end)
    val_idx = rows_between(days, w.valid_start, w.valid_end)
    te_idx = rows_between(days, w.deploy_start, w.deploy_end)
    if days[val_idx].max() > w.train_label_cutoff:
        raise AssertionError("验证集越过了标签截止日")
    Z, valid = labels(A)
    exists = np.isfinite(A["Y"][te_idx])
    if (exists & ~valid[te_idx]).any():
        raise ValueError(f"{w.deploy_month:%Y-%m} 有存在的交付时段输入不完整")
    t0 = time.time()
    Qs, Ps, Vs, infos = [], [], [], []
    for k in range(n_seeds):
        Q, P, info = fit_one(A, fit_idx, val_idx, te_idx, kind, cfg, seed_of(w.deploy_month, k), dev,
                             stop_grad=stop_grad, train=train)
        Qs.append(Q)
        Ps.append(P)
        Vs.append(info.pop("p_val"))
        infos.append(info)
    E = np.sort(np.mean(np.stack(Qs), 0), axis=-1)
    Pm = np.mean(np.stack(Ps), 0)
    qcols = [C.qcol(t) for t in N.TAUS]
    frames = []
    for j, i in enumerate(te_idx):
        d = days[i]
        ex = exists[j]
        f = pd.DataFrame({"market": market, "target_date": d, "hour": np.arange(24), "exists": ex,
                          "origin_utc": DS.origin_of(d, market).tz_convert("UTC"),
                          "label_cutoff": w.train_label_cutoff, "model_version": w.model_version,
                          "info_set": info_set})
        for c, qc in enumerate(qcols):
            f[qc] = np.where(ex, E[j, :, c], np.nan)
        for r, name in enumerate(N.RISK_NAMES):
            f[f"p_{name}"] = np.where(ex, Pm[j, :, r], np.nan)
            f[f"risk_active_{name}"] = bool(infos[0]["active"][r])
        for k in range(n_seeds):
            for t in SEED_COLS_Q:
                f[f"{C.qcol(t)}_s{k}"] = np.where(ex, Qs[k][j, :, N.TAUS.index(t)], np.nan)
            for r, name in enumerate(N.RISK_NAMES):
                f[f"p_{name}_s{k}"] = np.where(ex, Ps[k][j, :, r], np.nan)
            f[f"best_epoch_s{k}"] = infos[k]["best_epoch"]
        f["n_train"], f["n_valid"], f["device"] = len(fit_idx), len(val_idx), str(dev)
        frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    df["source_hash"] = src
    # 回算：新版本在自己早停验证集（部署前约 90 天）上的风险概率。只供学习组的漂移诊断（v9.5 R35），
    # 不得作为秩阈值的参照（方案 5.2：严禁用新模型回填历史）。先写回算、再写缓存。
    Vm = np.mean(np.stack(Vs), 0)
    bc = pd.DataFrame({"target_date": np.repeat(days[val_idx], 24), "hour": np.tile(np.arange(24), len(val_idx)),
                       "p_high": Vm[..., 0].ravel(), "p_neg": Vm[..., 1].ravel(), "model_version": w.model_version})
    bdir = os.path.join(C.method_dir(market, info_set, method, root), "_backcast")
    os.makedirs(bdir, exist_ok=True)
    bc.to_parquet(os.path.join(bdir, f"{w.deploy_month:%Y%m}.parquet"), index=False)
    st = C.write_month(df, market, info_set, method, config, qcols, qcols, root=root)
    ep = "/".join(str(i["best_epoch"]) for i in infos)
    act = "".join("H" if infos[0]["active"][0] else "-") + ("N" if infos[0]["active"][1] else "-")
    head = (f"  {w.deploy_month:%Y-%m}  {st}  训练 {len(fit_idx)} 天 验证 {len(val_idx)} 天  最优轮 {ep}  "
            f"风险头 {act}  ")
    if w.deploy_month >= blind_from:
        return head + f"（测试期：不显示指标）  用时 {time.time() - t0:5.0f}s"
    y = A["Y"][te_idx][exists]
    lo, hi = E[..., N.TAUS.index(0.05)][exists], E[..., N.TAUS.index(0.95)][exists]
    med = E[..., N.TAUS.index(0.5)][exists]
    tq = np.asarray(N.TAUS)
    e = y[:, None] - E[exists]
    pin = float(np.maximum(tq * e, (tq - 1) * e).mean())
    return (head + f"90% 覆盖 {np.mean((y >= lo) & (y <= hi)):5.1%}  宽度 {np.mean(hi - lo):6.2f}  "
            f"pinball {pin:6.3f}  中位数 MAE {np.mean(np.abs(med - y)):6.2f}  用时 {time.time() - t0:5.0f}s")


def dev_path(market, kind):
    return os.path.join(SPLITS, f"tft_dev_{market}_{kind}.json")


def run(market, kind, stop_grad, info_set="snapshot", start="2019-10", end="2025-09", device=None,
        jobs=1, threads=1, cache_root=None, train=None, data_file=None, dev_file=None, n_seeds=None):
    p = dev_file or dev_path(market, kind)
    if not os.path.exists(p):
        raise SystemExit(f"没有 {p}：先运行 python tft_dev.py --market {market} --kind {kind}")
    dv = json.load(open(p, encoding="utf-8"))
    cfg = dv["chosen"]
    A = _arrays(market, info_set, data_file)
    tag = pipeline_tag(A)
    if dv.get("pipeline") is None:
        print(f"  注：{os.path.basename(p)} 早于管线指纹机制；其选参按 v9.9 R43 保留（受影响样本约 0.3%）")
    elif dv["pipeline"] != tag:
        raise SystemExit(f"{p} 的选参用的是另一版数据管线（{dv['pipeline']} ≠ {tag}），请先按当前管线重新选参")
    root = cache_root or C.CACHE
    n_seeds = n_seeds or N_SEEDS[kind]
    method = f"{kind.lower()}_{'sg' if stop_grad else 'full'}"
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    config = {"model": f"{kind} + 7-quantile non-crossing head + risk head (nets.py)", "kind": kind,
              "stop_grad": stop_grad, "cfg": cfg, "dev_file": os.path.basename(p), "dev_frozen_at": dv.get("frozen_at"),
              "seeds": n_seeds, "seed_rule": "yyyymm*10 + k", "aggregation": "quantile mean + sort; prob mean",
              "train": {**TRAIN, **(train or {})}, "min_pos": MIN_POS, "taus": list(N.TAUS),
              "features": A["feat"], "history": A["hist"], "samples_key": A["key"],
              "retrain": "monthly from scratch, expanding, 3-month chronological early-stop",
              "train_start": str(TRAIN_START.date()), "torch": torch.__version__.split("+")[0],
              "impute": IMPUTE_RULE, "pipeline": pipeline_tag(A)}
    mdir = C.method_dir(market, info_set, method, root)
    cfg_p = os.path.join(mdir, "_config.json")
    if os.path.exists(cfg_p):
        old = json.load(open(cfg_p, encoding="utf-8"))
        if old["config_hash"] != C.config_hash(config):
            diff = sorted(k for k in set(old["config"]) | set(config) if old["config"].get(k) != config.get(k))
            raise SystemExit(f"{mdir} 是另一套配置生成的（不同项：{diff}）。请先改名保留或删除未完成的目录。")
    C._ensure_config(mdir, config)
    lock = _acquire_lock(mdir)
    try:
        _run_months(market, info_set, method, config, kind, cfg, stop_grad, n_seeds, dev, start, end, jobs,
                    threads, root, cache_root, train, data_file)
    finally:
        _release_lock(lock)


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _acquire_lock(mdir):
    """同一个缓存目录只允许一个 run_tft 进程写入（v9.8：曾出现两个终端同时写同一目录的冲突）。"""
    lock = os.path.join(mdir, ".lock")
    if os.path.exists(lock):
        try:
            pid = int(open(lock).read().strip() or 0)
        except ValueError:
            pid = 0
        if pid and pid != os.getpid() and _pid_alive(pid):
            raise SystemExit(f"{mdir} 正被进程 {pid} 写入；请等它结束，或确认该进程已不存在后删除 {lock}")
    with open(lock, "w") as f:
        f.write(str(os.getpid()))
    return lock


def _release_lock(lock):
    try:
        os.remove(lock)
    except FileNotFoundError:
        pass


def _run_months(market, info_set, method, config, kind, cfg, stop_grad, n_seeds, dev, start, end, jobs,
                threads, root, cache_root, train, data_file):
    src = C.source_hash("nets.py", "run_tft.py", "dataset.py")
    blind_from = pd.Timestamp(PER.load_periods()["phases"]["test"][0])
    print(f"{method}  {market}  {info_set}  {start}..{end}  {n_seeds} 个种子  设备 {dev}  并行 {jobs}  "
          f"结构 {json.dumps(cfg)}")
    todo = []
    for w in DS.retrain_schedule(market, start, end, train_start=TRAIN_START):
        if C.has_month(market, info_set, method, w.deploy_month, root):
            print(f"  {w.deploy_month:%Y-%m}  已在缓存，跳过")
        else:
            todo.append(w)
    args = (market, info_set, method, config, kind, cfg, stop_grad, n_seeds, dev)
    extra = {"cache_root": cache_root, "train": train, "data_file": data_file}
    if jobs <= 1:
        for w in todo:
            print(month_task(*args, w, blind_from, src, **extra), flush=True)
        return
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=jobs, mp_context=ctx, initializer=_init_worker,
                             initargs=(market, info_set, threads, data_file)) as ex:
        futs = [ex.submit(month_task, *args, w, blind_from, src, **extra) for w in todo]
        for f in as_completed(futs):
            print(f.result(), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", default="DE")
    ap.add_argument("--kind", default="TFT", choices=["TFT", "MLP", "TCN"])
    ap.add_argument("--stop-grad", action="store_true")
    ap.add_argument("--info-set", default="snapshot", choices=["snapshot", "conservative"])
    ap.add_argument("--start", default="2019-10")
    ap.add_argument("--end", default="2025-09")
    ap.add_argument("--device", default=None)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    run(a.market, a.kind, a.stop_grad, a.info_set, a.start, a.end, a.device, a.jobs, a.threads)


if __name__ == "__main__":
    main()
