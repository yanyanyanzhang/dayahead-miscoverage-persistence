"""
tests/compare_published.py — 与 Lago 等 (2021) 公开发布的 LEAR 预测对比
========================================================================
repro_epftoolbox.py 证明了「同一台机器、同一版 sklearn 上与官方代码逐位相同」。
这里回答另一个问题：与论文当年（旧版 sklearn）实际发布的预测差多少？

epftoolbox 仓库 forecasts/Forecasts_DE_DNN_LEAR_ensembles.csv 给出了
DE 测试期 2016-01-04..2017-12-31 每个窗口的 LEAR 预测。逐窗口报告：
    我们的 MAE、论文发布预测的 MAE、两者预测之间的平均绝对差。
56 / 84 天窗口在新 sklearn 下只能用 noise_variance = var(y)（见 lear.py），
预计差异主要出现在这两个窗口；1092 / 1456 天窗口的差异来自 sklearn 版本漂移。
只报告，不断言——这是基线口径说明的依据，不是通过 / 失败的测试。

    python tests/compare_published.py --n-jobs 4               # 全部 728 天
    python tests/compare_published.py --every 7 --n-jobs 4     # 每 7 天取一天，快速版
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import lear as L                                  # noqa: E402
from repro_epftoolbox import ours_from_df         # noqa: E402

CSV = os.path.join(ROOT, "data", "epftoolbox", "DE.csv")
PUB = os.path.join(ROOT, "data", "epftoolbox", "Forecasts_DE_DNN_LEAR_ensembles.csv")


def _one(data, i):
    fc, _ = L.forecast_day(data, i, windows=L.WINDOWS, noise="auto", floor=None)
    return np.stack([fc[W] for W in L.WINDOWS])          # (4, 24)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=CSV)
    ap.add_argument("--published", default=PUB)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--n-jobs", type=int, default=1)
    a = ap.parse_args()
    for p in (a.csv, a.published):
        if not os.path.exists(p):
            raise SystemExit(f"找不到 {p}")

    df = pd.read_csv(a.csv, index_col=0)
    df.index = pd.to_datetime(df.index)
    df.columns = ["Price"] + [f"Exogenous {k}" for k in range(1, df.shape[1])]
    days, X, Y = ours_from_df(df)
    n = len(days)
    data = L.LEARData("DE", days, X, Y, np.ones((n, 24), bool),
                      [], ("Exogenous 1", "Exogenous 2"))

    pub = pd.read_csv(a.published, index_col=0)
    pub.index = pd.to_datetime(pub.index)
    pdays = pd.DatetimeIndex(pub.index[::24])[::a.every]
    idx = [int(days.get_loc(d)) for d in pdays]
    print(f"对比 {len(idx)} 个交付日  {pdays[0].date()}..{pdays[-1].date()}")

    t0 = time.time()
    if a.n_jobs == 1:
        res = [_one(data, i) for i in idx]
    else:
        from joblib import Parallel, delayed
        res = Parallel(n_jobs=a.n_jobs)(delayed(_one)(data, i) for i in idx)
    ours = np.stack(res)                                  # (n_days, 4, 24)
    print(f"用时 {time.time() - t0:.0f}s\n")

    real = np.stack([pub.loc[d:d + pd.Timedelta(hours=23), "Real price"].to_numpy()
                     for d in pdays])
    assert np.allclose(real, Y[idx]), "发布文件的实际价格与 DE.csv 不一致"
    cols = [f"LEAR {W}" for W in L.WINDOWS]
    P = np.stack([np.stack([pub.loc[d:d + pd.Timedelta(hours=23), c].to_numpy()
                            for c in cols]) for d in pdays])

    print(f"{'窗口':>10} {'我们 MAE':>10} {'论文 MAE':>10} {'两者平均差':>10}")
    for k, W in enumerate(L.WINDOWS):
        o, p = ours[:, k], P[:, k]
        print(f"{W:>10} {np.mean(np.abs(o - real)):>10.3f} {np.mean(np.abs(p - real)):>10.3f} "
              f"{np.mean(np.abs(o - p)):>10.3f}")
    oe, pe = ours.mean(axis=1), P.mean(axis=1)
    pe_file = np.stack([pub.loc[d:d + pd.Timedelta(hours=23), "LEAR Ensemble"].to_numpy()
                        for d in pdays])
    assert np.allclose(pe, pe_file, atol=1e-3), "发布文件的集成不是四窗口均值"
    print(f"{'集成':>10} {np.mean(np.abs(oe - real)):>10.3f} {np.mean(np.abs(pe - real)):>10.3f} "
          f"{np.mean(np.abs(oe - pe)):>10.3f}")


if __name__ == "__main__":
    main()
