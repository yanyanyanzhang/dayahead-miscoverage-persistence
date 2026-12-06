"""
run_lear.py — 逐日重训 LEAR，并在其样本外预测上做 QRA，结果写入缓存
======================================================================
    python run_lear.py lear --market DE --start 2019-04 --end 2020-12 --n-jobs 4
    python run_lear.py qra  --market DE --start 2019-10 --end 2020-12

按整月处理；已经写入缓存的月份自动跳过，中断后重跑同一条命令即可续上。
LEAR 每个交付日都重新校准（Lago 等 2021 的标准做法），模型版本号即交付日。
QRA 的训练集是此前 182 天、当时真实生成并已存入缓存的 LEAR 预测，不回填。
"""

from __future__ import annotations

import argparse
import hashlib
import os
import time

import numpy as np
import pandas as pd
import sklearn

import cache as C
import dataset as DS
import lear as L
import periods as PER


def _test_start():
    """测试期起点。此后的月份照常生成并写入缓存，但不打印任何误差或覆盖指标。"""
    return pd.Timestamp(PER.load_periods()["phases"]["test"][0])


def _panel_hash(market):
    p = os.path.join(DS.PROC, f"{market}_hourly.parquet")
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def _months(start, end):
    return pd.period_range(pd.Period(start, "M"), pd.Period(end, "M"), freq="M")


def _parallel(fn, args, n_jobs):
    if n_jobs == 1:
        return [fn(*a) for a in args]
    from joblib import Parallel, delayed
    return Parallel(n_jobs=n_jobs)(delayed(fn)(*a) for a in args)


def _base_rows(market, info_set, day, exists):
    d = pd.Timestamp(day).normalize()
    return pd.DataFrame({
        "market": market, "target_date": d, "hour": np.arange(24),
        "exists": exists,
        "origin_utc": DS.origin_of(d, market).tz_convert("UTC"),
        "label_cutoff": d - pd.Timedelta(days=1),
        "model_version": f"{d:%Y-%m-%d}", "info_set": info_set,
    })


# ================================================================ LEAR
def _lear_one(data, i, windows, noise):
    return L.forecast_day(data, i, windows=windows, noise=noise)


def run_lear(market, info_set, start, end, n_jobs, noise, method):
    panel = DS.load_panel(market, info_set=info_set)
    data = L.lear_inputs(panel, market)
    windows = L.WINDOWS
    config = {"model": "LEAR", "windows": list(windows), "noise": noise,
              "exog": list(data.exog_cols), "price_lags": list(L.PRICE_LAGS),
              "exog_lags": list(L.EXOG_LAGS), "train_start": str(L.TRAIN_START.date()),
              "recalibration": "daily", "panel_sha": _panel_hash(market),
              "sklearn": sklearn.__version__}
    vcols = [f"point_w{W}" for W in windows] + ["point_ens"]
    src = C.source_hash("lear.py", "dataset.py")
    blind_from = _test_start()
    for m in _months(start, end):
        if C.has_month(market, info_set, method, m.start_time):
            print(f"  {m}  已在缓存，跳过")
            continue
        t0 = time.time()
        days = pd.date_range(m.start_time, m.end_time.normalize(), freq="D")
        idx = [data.index_of(d) for d in days]
        res = _parallel(_lear_one, [(data, i, windows, noise) for i in idx], n_jobs)
        frames = []
        for d, i, (fc, diag) in zip(days, idx, res):
            f = _base_rows(market, info_set, d, data.exists[i])
            for W in windows:
                f[f"point_w{W}"] = fc[W]
                f[f"n_train_w{W}"] = diag[W]["n_train"]
                f[f"n_const_x_w{W}"] = diag[W]["n_const_x"]
            f["point_ens"] = np.mean([fc[W] for W in windows], axis=0)
            frames.append(f)
        df = pd.concat(frames, ignore_index=True)
        df["source_hash"] = src
        st = C.write_month(df, market, info_set, method, config, vcols)
        if m.start_time >= blind_from:
            print(f"  {m}  {st}  {len(days)} 天  （测试期：不显示指标）  "
                  f"用时 {time.time() - t0:5.0f}s")
            continue
        # 测试期之前的月份打印 MAE 只作健康检查，不参与任何选择
        ok = df["exists"].to_numpy()
        y = data.Y[idx].ravel()[ok]
        mae = np.nanmean(np.abs(df.loc[ok, "point_ens"].to_numpy() - y))
        print(f"  {m}  {st}  {len(days)} 天  集成 MAE {mae:6.2f}  "
              f"用时 {time.time() - t0:5.0f}s")


# ================================================================ QRA
def _qra_one(F, Y, exists, i, window, quantiles):
    return L.qra_day(F, Y, None, i, window=window, quantiles=quantiles, exists=exists)


def run_qra(market, info_set, start, end, n_jobs, lear_method, method):
    panel = DS.load_panel(market, info_set=info_set)
    data = L.lear_inputs(panel, market)
    lear_dir = C.method_dir(market, info_set, lear_method)
    import json
    with open(os.path.join(lear_dir, "_config.json"), encoding="utf-8") as f:
        lear_cfg = json.load(f)
    windows = lear_cfg["config"]["windows"]
    lc = C.read(market, info_set, lear_method)

    days = pd.date_range(lc["target_date"].min(), lc["target_date"].max(), freq="D")
    F = np.full((len(days), 24, len(windows)), np.nan)
    di = days.get_indexer(pd.to_datetime(lc["target_date"]))
    hi = lc["hour"].to_numpy()
    for k, W in enumerate(windows):
        F[di, hi, k] = lc[f"point_w{W}"].to_numpy()
    rows = data.days.get_indexer(days)
    if (rows < 0).any():
        raise ValueError("LEAR 缓存里有面板之外的日子")
    Y, EX = data.Y[rows], data.exists[rows]

    config = {"model": "QRA", "regressors": [f"point_w{W}" for W in windows],
              "window": L.QRA_WINDOW, "quantiles": list(L.QUANTILES),
              "rearrangement": "sort", "solver": "highs",
              "lear_config_hash": lear_cfg["config_hash"],
              "sklearn": sklearn.__version__}
    qcols = [C.qcol(q) for q in L.QUANTILES]
    src = C.source_hash("lear.py", "dataset.py")
    blind_from = _test_start()
    earliest = days[0] + pd.Timedelta(days=L.QRA_WINDOW)
    for m in _months(start, end):
        if C.has_month(market, info_set, method, m.start_time):
            print(f"  {m}  已在缓存，跳过")
            continue
        mdays = pd.date_range(m.start_time, m.end_time.normalize(), freq="D")
        if mdays[0] < earliest:
            raise ValueError(f"{m} 早于 QRA 可用的首日 {earliest.date()}"
                             f"（需要此前 {L.QRA_WINDOW} 天的 LEAR 缓存）")
        if mdays[-1] > days[-1]:
            raise ValueError(f"{m} 的 LEAR 缓存还没生成")
        t0 = time.time()
        idx = [int(days.get_loc(d)) for d in mdays]
        res = _parallel(_qra_one, [(F, Y, EX, i, L.QRA_WINDOW, L.QUANTILES) for i in idx],
                        n_jobs)
        frames = []
        for d, i, r in zip(mdays, idx, res):
            if r is None:
                raise ValueError(f"{d.date()} 的 QRA 窗口里缺 LEAR 预测")
            Q, n_cross = r
            f = _base_rows(market, info_set, d, EX[i])
            for k, c in enumerate(qcols):
                f[c] = Q[:, k]
            f["n_cross_fixed"] = n_cross
            frames.append(f)
        df = pd.concat(frames, ignore_index=True)
        df["source_hash"] = src
        st = C.write_month(df, market, info_set, method, config, qcols, qcols)
        if m.start_time >= blind_from:
            print(f"  {m}  {st}  （测试期：不显示指标）  用时 {time.time() - t0:4.0f}s")
            continue
        ok = df["exists"].to_numpy()
        y = Y[idx].ravel()[ok]
        lo, hi_ = df.loc[ok, C.qcol(0.05)].to_numpy(), df.loc[ok, C.qcol(0.95)].to_numpy()
        picp = np.mean((y >= lo) & (y <= hi_))
        print(f"  {m}  {st}  90% 区间覆盖 {picp:5.1%}  平均宽度 {np.mean(hi_ - lo):6.2f}  "
              f"交叉修正 {int(df.groupby('target_date')['n_cross_fixed'].first().sum())}  "
              f"用时 {time.time() - t0:4.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["lear", "qra"])
    ap.add_argument("--market", default="DE")
    ap.add_argument("--info-set", default="snapshot", choices=["snapshot", "conservative"])
    ap.add_argument("--start", required=True, help="YYYY-MM")
    ap.add_argument("--end", required=True, help="YYYY-MM")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--noise", default="auto", choices=["auto", "var_y", "sklearn"])
    ap.add_argument("--method", default=None)
    a = ap.parse_args()
    print(f"{a.stage}  {a.market}  {a.info_set}  {a.start}..{a.end}")
    if a.stage == "lear":
        run_lear(a.market, a.info_set, a.start, a.end, a.n_jobs, a.noise,
                 a.method or "lear")
    else:
        run_qra(a.market, a.info_set, a.start, a.end, a.n_jobs, "lear",
                a.method or "lear_qra")


if __name__ == "__main__":
    main()
