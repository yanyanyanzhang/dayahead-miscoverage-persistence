"""
run_dnn.py — 分布式 DNN 集成（DDNN / Brusaferri 等 2025 的基础预测层）逐月重训，写入缓存
==========================================================================================
    python run_dnn.py --market DE --start 2019-10 --end 2025-09                # JSU 头，4 个成员
    python run_dnn.py --market ES --start 2019-10 --end 2025-09 --device cuda
    python run_dnn.py --market DE --start 2019-10 --end 2020-01 --members 1    # 试跑
    python run_dnn.py --market DE --jobs 6                                     # 6 个月份同时训练
    python run_dnn.py --market DE --init independent                           # 修正初始化（v9.30 R116），写入 ddnn_jsu_ind

提速（不改变算法）：4 个成员在 GPU 上同时训练（dnn.fit_predict_members，成员之间完全独立）；
--jobs N 让 N 个月份在不同进程里同时训练（每月的扩展窗口互不依赖，缓存按月各自成文件）。

写入 data/cache/<市场>/snapshot/ddnn_<头小写>/（例如 ddnn_jsu）。按整月处理，已写入的月份自动
跳过，中断后重跑同一条命令即可续上；缓存只追加不覆盖（cache.py）。

协议（v9.2 R24，写定于运行之前）：
  · 输入与 LEAR 完全相同（lear.lear_inputs：D−1/2/3/7 价格，D/D−1/D−7 的负荷与风光预测，
    星期哑变量；epftoolbox 口径），因此 DDNN 与 LEAR-QRA 的信息集一致；作者的 DE 特征里
    有 TTF 气价，我们没有（已记录为不可得）。
  · 按方案 7.1 对全部深度模型的规定逐月重训：扩展窗口，训练起点 2015-04-01，最后 3 个月按
    时间顺序作早停验证集，标签截止 = 上月最后一天（dataset.retrain_schedule）。作者是逐日
    重训、滑动窗口、随机抽 291 天作验证——这是有意的偏离，理由是与 TFT 同协议、同算力口径。
  · 网络、损失、训练规则、超参数全部沿用作者（dnn.py，AUTHOR_HP）；4 个成员种子不同，
    分位数取平均后排序。
  · 输出分位与 LEAR-QRA 缓存相同（lear.QUANTILES），校准层可以直接换用这份缓存。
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
import dnn
import lear as L
import periods as PER


def _panel_hash(market):
    with open(os.path.join(DS.PROC, f"{market}_hourly.parquet"), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def _rows(data, lo_day, hi_day):
    """[lo_day, hi_day] 内输入完整的交付日行号。"""
    d = data.days
    idx = np.flatnonzero((d >= lo_day) & (d <= hi_day))
    return idx[np.isfinite(data.X[idx]).all(axis=1)]


def seed_of(month, member):
    return int(f"{month:%Y%m}") * 10 + member


_W = {}          # 每个工作进程只加载一次面板与 LEAR 输入


def _load(market, info_set, data_file=None):
    key = (market, info_set, data_file)
    if key not in _W:
        if data_file:                                      # 仅供测试：从文件读入合成的 LEARData
            with open(data_file, "rb") as f:
                _W[key] = pickle.load(f)
        else:
            _W[key] = L.lear_inputs(DS.load_panel(market, info_set=info_set), market)
    return _W[key]


def _init_worker(market, info_set, threads, data_file):
    torch.set_num_threads(threads)
    _load(market, info_set, data_file)


def month_task(market, info_set, method, config, head, members, dev, w, blind_from, src,
               cache_root=None, fit_kw=None, data_file=None):
    """训练并写入一个月；返回要打印的一行。可在主进程或工作进程里运行。
    cache_root / fit_kw / data_file 只供测试使用（工作进程是 spawn 出来的，拿不到主进程里的临时替换）。"""
    data = _load(market, info_set, data_file)
    root = cache_root or C.CACHE
    qs = list(L.QUANTILES)
    qcols = [C.qcol(q) for q in qs]
    m = w.deploy_month
    t0 = time.time()
    tr = _rows(data, w.fit_start, w.fit_end)
    va = _rows(data, w.valid_start, w.valid_end)
    te = np.flatnonzero((data.days >= w.deploy_start) & (data.days <= w.deploy_end))
    if not np.isfinite(data.X[te]).all():
        raise ValueError(f"{m:%Y-%m} 有交付日输入不完整")
    if data.days[va].max() > w.train_label_cutoff:
        raise AssertionError("验证集越过了标签截止日")
    mem, infos = dnn.fit_predict_members(data.X[tr], data.Y[tr], data.X[va], data.Y[va], data.X[te],
                                         head=head, qs=qs, seeds=[seed_of(m, k) for k in range(members)],
                                         device=dev, **(fit_kw or {}))
    E = dnn.ensemble(mem)                                        # (n_days, 24, n_q)
    frames = []
    for j, i in enumerate(te):
        d = data.days[i]
        f = pd.DataFrame({
            "market": market, "target_date": d, "hour": np.arange(24),
            "exists": data.exists[i],
            "origin_utc": DS.origin_of(d, market).tz_convert("UTC"),
            "label_cutoff": w.train_label_cutoff, "model_version": w.model_version,
            "info_set": info_set})
        Qd = E[j].copy()
        Qd[~data.exists[i]] = np.nan
        for c, qc in enumerate(qcols):
            f[qc] = Qd[:, c]
        f["n_train"], f["n_valid"] = len(tr), len(va)
        for k, info in enumerate(infos):
            f[f"best_epoch_m{k}"] = info.best_epoch
        f["device"] = str(dev)
        frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    df["source_hash"] = src
    st = C.write_month(df, market, info_set, method, config, qcols, qcols, root=root)
    ep = "/".join(str(i.best_epoch) for i in infos)
    head_ = f"  {m:%Y-%m}  {st}  训练 {len(tr)} 天 验证 {len(va)} 天  最优轮 {ep}  "
    if m >= blind_from:
        return head_ + f"（测试期：不显示指标）  用时 {time.time() - t0:5.0f}s"
    ok = df["exists"].to_numpy()
    y = data.Y[te].ravel()[ok]
    lo, hi = df.loc[ok, C.qcol(0.05)].to_numpy(), df.loc[ok, C.qcol(0.95)].to_numpy()
    med = df.loc[ok, C.qcol(0.5)].to_numpy()
    return (head_ + f"90% 覆盖 {np.mean((y >= lo) & (y <= hi)):5.1%}  宽度 {np.mean(hi - lo):6.2f}  "
            f"中位数 MAE {np.mean(np.abs(med - y)):6.2f}  用时 {time.time() - t0:5.0f}s")


def run(market, info_set, start, end, head, members, device, jobs=1, threads=2,
        cache_root=None, fit_kw=None, data_file=None, init="legacy"):
    data = _load(market, info_set, data_file)
    root = cache_root or C.CACHE
    qs = list(L.QUANTILES)
    if init not in dnn.INIT_MODES:
        raise SystemExit(f"--init 只能是 {dnn.INIT_MODES}")
    method = (f"ddnn_{head.lower()}" + ("" if members == 4 else f"_m{members}")      # 试跑不与正式缓存混写
              + ("" if init == "legacy" else "_ind"))                              # v9.30 R116：修正初始化另存一套缓存
    fit_kw = {**(fit_kw or {}), **({} if init == "legacy" else {"init": init})}
    config = {"model": f"DDNN-{head} ensemble (PyTorch port of PefCodeBench / distributionalnn)",
              "head": head, "hp": dnn.AUTHOR_HP[head], "train": dnn.TRAIN, "members": members,
              "seeds": "yyyymm*10 + member", "aggregation": "quantile averaging + sort",
              "trainer": "member-batched (dnn.fit_predict_members)",
              "features": "lear.lear_inputs (epftoolbox LEAR set)", "n_features": int(data.X.shape[1]),
              "exog": list(data.exog_cols), "retrain": "monthly, expanding, 3-month chronological early-stop",
              "train_start": str(L.TRAIN_START.date()), "quantiles": qs, "panel_sha": _panel_hash(market),
              "torch": torch.__version__.split("+")[0]}
    if init != "legacy":                                          # legacy 不写这一项，原缓存的配置哈希保持不变
        config["init"] = init
    src = C.source_hash("dnn.py", "lear.py", "dataset.py")
    blind_from = pd.Timestamp(PER.load_periods()["phases"]["test"][0])
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    # 已有月份按「文件存在」跳过；若目录里是另一套配置，必须先停下，否则会把旧配置的月份当成已完成
    mdir = C.method_dir(market, info_set, method, root)
    cfg_p = os.path.join(mdir, "_config.json")
    if os.path.exists(cfg_p):
        old = json.load(open(cfg_p, encoding="utf-8"))
        if old["config_hash"] != C.config_hash(config):
            diff = sorted(k for k in set(old["config"]) | set(config) if old["config"].get(k) != config.get(k))
            raise SystemExit(f"{mdir} 是另一套配置生成的（不同项：{diff}）。\n"
                             f"请先把该目录改名保留（例如加后缀 _bn），或删除未完成的目录，再重新运行。")
    C._ensure_config(mdir, config)                                # 先写配置，避免并行进程同时创建
    print(f"ddnn  {market}  {head} × {members}  {start}..{end}  设备 {dev}  并行 {jobs} 个进程  → {method}")

    todo = []
    for w in DS.retrain_schedule(market, start, end, train_start=L.TRAIN_START):
        if C.has_month(market, info_set, method, w.deploy_month, root):
            print(f"  {w.deploy_month:%Y-%m}  已在缓存，跳过")
        else:
            todo.append(w)
    args = (market, info_set, method, config, head, members, dev)
    extra = {"cache_root": cache_root, "fit_kw": fit_kw, "data_file": data_file}
    if jobs <= 1:
        for w in todo:
            print(month_task(*args, w, blind_from, src, **extra), flush=True)
        return
    # 一律用 spawn：主进程一旦跑过 autograd，PyTorch 就不允许 fork；CUDA 也只能用 spawn
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=jobs, mp_context=ctx, initializer=_init_worker,
                             initargs=(market, info_set, threads, data_file)) as ex:
        futs = {ex.submit(month_task, *args, w, blind_from, src, **extra): w for w in todo}
        for f in as_completed(futs):
            print(f.result(), flush=True)                        # 按完成先后打印；缓存按月份各自成文件


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", default="DE")
    ap.add_argument("--info-set", default="snapshot")
    ap.add_argument("--start", default="2019-10")
    ap.add_argument("--end", default="2025-09")
    ap.add_argument("--head", default="JSU", choices=list(dnn.HEADS))
    ap.add_argument("--members", type=int, default=4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--jobs", type=int, default=1, help="同时训练的月份数（进程数）；GPU 上建议 4–8")
    ap.add_argument("--threads", type=int, default=2, help="每个进程的 CPU 线程数")
    ap.add_argument("--init", default="legacy", choices=list(dnn.INIT_MODES),
                    help="成员并行训练的初始化（v9.30 R116）：legacy 复现正式缓存 ddnn_jsu；independent 写入 ddnn_jsu_ind")
    a = ap.parse_args()
    run(a.market, a.info_set, a.start, a.end, a.head, a.members, a.device, a.jobs, a.threads, init=a.init)


if __name__ == "__main__":
    main()
