"""
tft_dev.py — 网络开发期选参（v9.4 R31）
======================================
    python tft_dev.py --market DE --kind TFT --jobs 8          # 两阶段：结构 → λ_risk × 价格变换
    python tft_dev.py --market DE --kind MLP --jobs 8          # 需先完成 TFT（沿用其 λ_risk 与价格变换）
    python tft_dev.py --market DE --kind TCN --jobs 8
    python tft_dev.py --market ES --kind TFT --jobs 8          # 各市场用同一代码独立选参

协议：在 2015-04-01 至 2019-09-30 上训练、2019-10-01 至 2019-12-31 作早停验证，对 2020-01-01 至
2020-06-30 一次性预测（开发期内不逐月重训）；准则为原始价格尺度上 7 个分位的平均 pinball，
每组参数 3 个种子取平均。
  TFT 阶段一：回看 {72,168,336} × 隐藏维度 {32,64,128} × 注意力头 {2,4} × dropout {0.1,0.2} × 学习率 {3e−4,1e−3}，
              固定 λ_risk = 0.1；按样本归一化开启、价格变换关闭（v9.7 R38，固定设计，不参与选参）；
  TFT 阶段二：阶段一最优结构上 λ_risk {0.05,0.1,0.2}，3 组全部用 5 个新种子（3–7）
              重新评估，与阶段一最优组相同的那一组也不复用阶段一的成绩（v9.5 R34：阶段一的成绩是 72 组里的
              最小值，被抽样噪声压低，直接拿来与新训练的组比较会偏向它）；
  MLP / TCN：回看 168，隐藏维度 {32,64,128} × dropout {0.1,0.2} × 学习率 {3e−4,1e−3}，λ_risk 沿用 TFT，
              按样本归一化开启。
结果写入 data/splits/tft_dev_<市场>_<骨干>.json，写出后不带 --force 不改写。
每个 (参数, 种子) 的结果即时追加到 data/meta/runs/tft_dev_<市场>_<骨干>.jsonl，中断后重跑会跳过已完成的组合。
这一步只接触 2020-06-30 之前的数据。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import itertools
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch

import nets as N
import run_tft as RT

FIT = ("2015-04-01", "2019-09-30")
VAL = ("2019-10-01", "2019-12-31")
TEST = ("2020-01-01", "2020-06-30")
SEEDS = (0, 1, 2)
SEEDS2 = (3, 4, 5, 6, 7)          # 阶段二全部用新种子重新评估（R34：避免复用阶段一最优组的偏低成绩）
STAGE1_TFT = {"lookback": (72, 168, 336), "d": (32, 64, 128), "heads": (2, 4), "dropout": (0.1, 0.2),
              "lr": (3e-4, 1e-3)}
STAGE2 = {"lam": (0.05, 0.1, 0.2)}
BASE = {"price_transform": False, "revin": True}   # v9.9：撤回 R40 的 MLP 输入截断（诊断表明输入并不极端）  # v9.7 R38：按样本归一化为固定设计，不参与选参
GRID_SMALL = {"d": (32, 64, 128), "dropout": (0.1, 0.2), "lr": (3e-4, 1e-3)}


def grid(space, fixed):
    keys = list(space)
    return [{**fixed, **dict(zip(keys, v))} for v in itertools.product(*[space[k] for k in keys])]


def cfg_key(cfg, seed):
    return json.dumps({"cfg": cfg, "seed": seed}, sort_keys=True)


def dev_task(market, info_set, kind, cfg, seed, device, train, data_file):
    A = RT._arrays(market, info_set, data_file)
    d = A["days"]
    fi, vi, ti = (RT.rows_between(d, *r) for r in (FIT, VAL, TEST))
    Q, P, info = RT.fit_one(A, fi, vi, ti, kind, cfg, seed, device, train=train)
    Y = A["Y"][ti]
    _, valid = RT.labels(A)
    m = valid[ti]
    tq = np.asarray(N.TAUS)
    e = Y[m][:, None] - Q[m]
    pin = float(np.maximum(tq * e, (tq - 1) * e).mean())
    lo, hi = Q[m][:, N.TAUS.index(0.05)], Q[m][:, N.TAUS.index(0.95)]
    cov = float(np.mean((Y[m] >= lo) & (Y[m] <= hi)))
    return {"cfg": cfg, "seed": seed, "pinball": pin, "cov90": cov, "best_epoch": info["best_epoch"],
            "seconds": info["seconds"]}


def run_stage(tag, market, info_set, kind, cfgs, jobs, threads, device, log, train=None, data_file=None,
              seeds=None):
    seeds = SEEDS if seeds is None else seeds
    done = {}
    if os.path.exists(log):
        for line in open(log, encoding="utf-8"):
            r = json.loads(line)
            done[cfg_key(r["cfg"], r["seed"])] = r
    todo = [(c, s) for c in cfgs for s in seeds if cfg_key(c, s) not in done]
    print(f"  {tag}：{len(cfgs)} 组参数 × {len(seeds)} 个种子，已完成 {len(cfgs) * len(seeds) - len(todo)}，"
          f"待运行 {len(todo)}", flush=True)

    def record(r):
        done[cfg_key(r["cfg"], r["seed"])] = r
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps(r) + "\n")

    RT._arrays(market, info_set, data_file)          # 先在主进程构造样本缓存，避免多个工作进程同时构造
    if jobs <= 1:
        for c, s in todo:
            record(dev_task(market, info_set, kind, c, s, device, train, data_file))
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=jobs, mp_context=ctx, initializer=RT._init_worker,
                                 initargs=(market, info_set, threads, data_file)) as ex:
            futs = [ex.submit(dev_task, market, info_set, kind, c, s, device, train, data_file) for c, s in todo]
            for i, f in enumerate(as_completed(futs), 1):
                record(f.result())
                if i % 10 == 0 or i == len(futs):
                    print(f"    完成 {i}/{len(futs)}", flush=True)
    rows = []
    for c in cfgs:
        rs = [done[cfg_key(c, s)] for s in seeds]
        rows.append({"cfg": c, "pinball": float(np.mean([r["pinball"] for r in rs])),
                     "pinball_sd": float(np.std([r["pinball"] for r in rs])),
                     "cov90": float(np.mean([r["cov90"] for r in rs])),
                     "best_epoch": float(np.mean([r["best_epoch"] for r in rs]))})
    rows.sort(key=lambda r: r["pinball"])
    for r in rows[:5]:
        print(f"    pinball {r['pinball']:.4f} ±{r['pinball_sd']:.4f}  90% 覆盖 {r['cov90']:.1%}  "
              f"最优轮 {r['best_epoch']:.0f}  {json.dumps(r['cfg'])}")
    return rows


def main(argv=None, train=None, data_file=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", default="DE")
    ap.add_argument("--kind", default="TFT", choices=["TFT", "MLP", "TCN"])
    ap.add_argument("--info-set", default="snapshot")
    ap.add_argument("--device", default=None)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--splits", default=RT.SPLITS)
    ap.add_argument("--logdir", default=os.path.join(RT.C.ROOT, "data", "meta", "runs"))
    a = ap.parse_args(argv)
    out = os.path.join(a.splits, f"tft_dev_{a.market}_{a.kind}.json")
    if os.path.exists(out) and not a.force:
        raise SystemExit(f"{out} 已冻结；若确需改写，加 --force 并在修订记录中说明")
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.logdir, exist_ok=True)
    tag = RT.pipeline_tag(RT._arrays(a.market, a.info_set, data_file))
    log = os.path.join(a.logdir, f"tft_dev_{a.market}_{a.kind}_{tag}.jsonl")   # 管线一变即换新日志（R44）
    print(f"网络开发期选参  {a.market}  {a.kind}  训练 {FIT[0]}..{FIT[1]}  验证 {VAL[0]}..{VAL[1]}  "
          f"评估 {TEST[0]}..{TEST[1]}  设备 {device}  并行 {a.jobs}  管线 {tag}")
    common = (a.market, a.info_set, a.kind)
    kw = dict(jobs=a.jobs, threads=a.threads, device=device, log=log, train=train, data_file=data_file)
    if a.kind == "TFT":
        s1 = run_stage("阶段一（结构）", *common, grid(STAGE1_TFT, {"lam": 0.1, **BASE}), **kw)
        arch = {k: s1[0]["cfg"][k] for k in STAGE1_TFT}
        s2 = run_stage("阶段二（λ_risk，新种子）", *common, grid(STAGE2, {**arch, **BASE}), seeds=SEEDS2, **kw)
        chosen, stages = s2[0]["cfg"], {"stage1": s1, "stage2": s2}
    else:
        tp = os.path.join(a.splits, f"tft_dev_{a.market}_TFT.json")
        if not os.path.exists(tp):
            raise SystemExit(f"没有 {tp}：MLP / TCN 沿用 TFT 的 λ_risk 与价格变换，须先完成 TFT")
        t = json.load(open(tp, encoding="utf-8"))["chosen"]
        fixed = {"lookback": 168, "heads": 4, "lam": t["lam"], **BASE}
        s1 = run_stage("结构", *common, grid(GRID_SMALL, fixed), **kw)
        chosen, stages = s1[0]["cfg"], {"stage1": s1}
    rec = {"market": a.market, "kind": a.kind, "info_set": a.info_set, "chosen": chosen, "pipeline": tag,
           "criterion": "mean pinball over 7 quantiles, original scale, 2020H1, mean of 3 seeds",
           "fit": FIT, "val": VAL, "eval": TEST, "seeds": SEEDS,
           "seeds_stage2": SEEDS2 if a.kind == "TFT" else None, "stages": stages,
           "frozen_at": _dt.datetime.now().isoformat(timespec="seconds"),
           "note": "v9.4 R31：网络开发期选参结果；写出后不改写"}
    os.makedirs(a.splits, exist_ok=True)
    json.dump(rec, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"  → 选定 {json.dumps(chosen)}\n已冻结 → {out}")
    return rec


if __name__ == "__main__":
    main()
