"""
tests/repro_brusaferri_dnn.py — PyTorch 骨干（dnn.py）对作者 DE 结果的容差内复现
==================================================================================
    python tests/repro_brusaferri_dnn.py --days 8 --members 1          # 快速：8 个交付日 × 1 个成员
    python tests/repro_brusaferri_dnn.py --days 24 --members 4 --head JSU
    python tests/repro_brusaferri_dnn.py --head QR
    python tests/repro_brusaferri_dnn.py --days 24 --members 4 --device cuda --jobs 6   # 6 个交付日同时训练

按作者的协议在作者的 DE 数据上重新训练（逐日重训、滑动窗口约 4 年、输入 = 前 2 日价格 +
目标日负荷预测 + 前 1 日与目标日风光预测 + D−2 气价 + 星期 sin/cos，共 123 维；训练与验证
样本随机打乱后取最后 291 个作验证），在均匀抽取的若干交付日上与作者存档的 4 个成员比较。

训练有随机性，无法逐位复现，判据用作者自己成员之间的差异作尺度：
    在同一批交付日上，本实现每个成员的平均 pinball 损失（作者的 9 个分位 0.1–0.9）
    应落在作者 4 个成员的 [最小值 × (1 − tol), 最大值 × (1 + tol)] 之内（tol 默认 10%）；
    --members 4 时另比较 4 成员集成与作者集成。
同时打印 80% 区间覆盖与宽度，供人工核对。
"""

import argparse
import os
import pickle
import sys
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import dnn  # noqa: E402

REPO = os.path.join(ROOT, "third_party", "PefCodeBench")
CSV = "DE_market__2015-01-01__2020-12-31.csv"
HEAD_DIR = {"JSU": "JSU-DNN", "STU": "STU-DNN", "Normal": "N-DNN", "QR": "QR-DNN"}
QS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
N_VALI = 291
START_OOS = pd.Timestamp("2018-12-27")


def load_author(repo):
    ds = pd.read_csv(os.path.join(repo, "data", "datasets", CSV))
    ds["Date"] = pd.to_datetime(ds["Date"])
    days = pd.DatetimeIndex(ds["Date"].drop_duplicates())
    T = len(days)
    col = lambda c: ds[c].to_numpy(float).reshape(T, 24)        # noqa: E731
    return days, {"price": col("TARG__DE_price"), "load": col("FUTU__Load_DA_Forecast"),
                  "res": col("F_L-1__Renewables_DA_Forecast"), "ttf": col("CONST_L-2__TTF_Gas"),
                  "sin": col("CONST__wd_sin"), "cos": col("CONST__wd_cos")}


def author_samples(A, a, b):
    """窗口 [a, b] 天（含）内的全部样本；样本 j 用第 j、j+1 天作历史，第 j+2 天作目标。
    输入顺序与作者 build_model_input_from_series 相同：past + futu + const + const_l-2 + f_l-1。"""
    X, Y = [], []
    for j in range(a, b - 1):
        d = j + 2
        X.append(np.concatenate([A["price"][j], A["price"][j + 1], A["load"][d],
                                 [A["sin"][d, 0], A["cos"][d, 0]], [A["ttf"][j, 0]],
                                 A["res"][j + 1], A["res"][d]]))
        Y.append(A["price"][d])
    return np.array(X), np.array(Y)


def pinball_day(Q, y, qs=QS):
    e = y[:, None] - Q
    q = np.asarray(qs)[None, :]
    return float(np.maximum(q * e, (q - 1) * e).mean())


_A = {}


def _init(repo):
    _A["days"], _A["A"] = load_author(repo)


def day_task(i_t, d, members, head, device, train, hp):
    """一个交付日：按作者协议重训 members 个成员，返回各成员的分位 (24, 9) 与最后一个成员的轮数。"""
    if "A" not in _A:
        raise RuntimeError("工作进程未初始化")
    X, Y = author_samples(_A["A"], i_t, d)                   # 窗口起点随 i_t 滑动（keep_past_train_samples=False）
    Xtv, Ytv, xte = X[:-1], Y[:-1], X[-1:]
    mem, info = [], None
    t0 = time.time()
    for m in range(members):
        rng = np.random.default_rng(1000 * m + i_t)
        perm = rng.permutation(len(Xtv))                      # 作者 shuffle_mode="train_vali"：各成员各自随机抽验证集
        tr, va = perm[:-N_VALI], perm[-N_VALI:]
        Q, info = dnn.fit_predict(Xtv[tr], Ytv[tr], Xtv[va], Ytv[va], xte, head=head, qs=QS,
                                  seed=1000 * m + i_t, device=device, train=train, shuffle_rng=rng, hp=hp)
        mem.append(Q[0])
    return i_t, mem, info.epochs, info.best_epoch, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--head", default="JSU", choices=list(HEAD_DIR))
    ap.add_argument("--days", type=int, default=8)
    ap.add_argument("--members", type=int, default=1)
    ap.add_argument("--tol", type=float, default=0.10)
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-epochs", type=int, default=None, help="只用于冒烟测试；正式核对勿改")
    ap.add_argument("--input-bn", action="store_true", help="作者「本意」的输入 BatchNorm 版（作者实际网络没有）")
    ap.add_argument("--jobs", type=int, default=1, help="同时处理的交付日数（进程数）")
    a = ap.parse_args()

    days, A = load_author(a.repo)
    runs = [pickle.load(open(os.path.join(a.repo, "experiments", "tasks", "DE_price", HEAD_DIR[a.head],
                                          f"recalib_opt_grid_1_{k}", "results",
                                          "recalib_test_results-tuned-grid_search.p"), "rb"))
            for k in range(1, 5)]
    d0 = days.get_loc(START_OOS)
    n_test = len(runs[0]) // 24
    pick = np.unique(np.linspace(0, n_test - 1, a.days).round().astype(int))
    print(f"作者 DE，{a.head} 头，{len(pick)} 个交付日 × {a.members} 个成员；逐日重训、滑动窗口；"
          f"输入 BatchNorm：{'有（作者本意）' if a.input_bn else '无（作者实际网络）'}")
    train = {"max_epochs": a.max_epochs} if a.max_epochs else None
    hp = {"input_bn": a.input_bn}

    ours = np.zeros((a.members, len(pick)))
    theirs = np.zeros((4, len(pick)))
    cov_o, cov_t, w_o, w_t = [], [], [], []
    ens_o, ens_t = [], []
    args = (a.members, a.head, a.device, train, hp)
    if a.jobs <= 1:
        _init(a.repo)
        results = (day_task(i_t, d0 + i_t, *args) for i_t in pick)
    else:
        ctx = mp.get_context("spawn")      # 主进程跑过 autograd 后不能 fork；CUDA 也只能 spawn
        ex = ProcessPoolExecutor(max_workers=a.jobs, mp_context=ctx, initializer=_init, initargs=(a.repo,))
        results = ex.map(day_task, pick, [d0 + i for i in pick], *[[x] * len(pick) for x in args])
    for c, (i_t, mem, ep, best_ep, sec) in enumerate(results):   # 按交付日顺序输出
        d = d0 + i_t
        yte = A["price"][d]
        for m in range(a.members):
            ours[m, c] = pinball_day(mem[m], yte)
        th = [r.iloc[i_t * 24:(i_t + 1) * 24][QS].to_numpy(float) for r in runs]
        for k in range(4):
            theirs[k, c] = pinball_day(th[k], yte)
        E_o, E_t = dnn.ensemble(mem), np.sort(np.mean(th, 0), axis=-1)
        ens_o.append(pinball_day(E_o, yte))
        ens_t.append(pinball_day(E_t, yte))
        lo, hi = QS.index(0.1), QS.index(0.9)
        cov_o.append(np.mean((yte >= E_o[:, lo]) & (yte <= E_o[:, hi])))
        cov_t.append(np.mean((yte >= E_t[:, lo]) & (yte <= E_t[:, hi])))
        w_o.append(np.mean(E_o[:, hi] - E_o[:, lo]))
        w_t.append(np.mean(E_t[:, hi] - E_t[:, lo]))
        print(f"  {days[d].date()}  本实现 pinball {np.mean(ours[:, c]):6.3f}  作者成员 "
              f"{' '.join(f'{v:6.3f}' for v in theirs[:, c])}  （{sec:5.0f}s，"
              f"最后一个成员停在第 {ep} 轮，最优第 {best_ep} 轮）", flush=True)
    if a.jobs > 1:
        ex.shutdown()

    mo, mt = ours.mean(1), theirs.mean(1)
    lo_, hi_ = mt.min() * (1 - a.tol), mt.max() * (1 + a.tol)
    print(f"\n平均 pinball（{len(pick)} 天）：作者 4 个成员 {' '.join(f'{v:.3f}' for v in mt)}"
          f"   容差带 [{lo_:.3f}, {hi_:.3f}]")
    fails = 0
    for m, v in enumerate(mo):
        ok = lo_ <= v <= hi_
        fails += not ok
        print(f"  {'PASS' if ok else 'FAIL'}  本实现成员 {m + 1}：{v:.3f}")
    print(f"  集成：本实现 {np.mean(ens_o):.3f}  作者 {np.mean(ens_t):.3f}")
    print(f"  80% 区间（集成）覆盖 本实现 {np.mean(cov_o):.1%}  作者 {np.mean(cov_t):.1%}；"
          f"平均宽度 本实现 {np.mean(w_o):.2f}  作者 {np.mean(w_t):.2f}")
    print("  注：天数少时覆盖率噪声很大，判据只看 pinball；正式核对建议 --days 24 以上")
    print(f"\n失败 {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
