"""
diag_base.py — 深度骨干缓存的诊断（只看 2021-06-30 之前的指标；测试期只统计输入缺失的个数）
==========================================================================================
    python diag_base.py --market ES
    python diag_base.py --market DE --methods tft_full_norevin tcn_full_norevin lear_qra ddnn_jsu

【一】事前特征缺失：按月、按特征统计存在的交付时段中输入缺失的个数，以及按 R39 向前填补后仍缺失的个数
      （仍缺失的时段在部署月会使 run_tft.py 报错）。
【二】基础预测按月比较（2019-10 至 2021-06）：7 个分位的平均 pinball、中位数偏差 mean(y − q50)、
      以及当月平均价格——用来检验「深度骨干在价格水平上移时系统性低估」这一判断。
【三】--revin-check：按样本归一化后的输入尺度（v9.8 R40）。
"""

import argparse

import numpy as np
import pandas as pd

import cache as C
import exp1 as E1
import nets as N
import run_tft as RT

LAST = "2021-06-30"


def missing_report(market):
    raw = RT.build_arrays(market, verbose=False, impute=False)
    XF = raw["XF"]
    filled, _, _ = RT.ffill_slot(XF)
    exists = np.isfinite(raw["Y"])
    days = raw["days"]
    miss = ~np.isfinite(XF) & exists[..., None]
    left = ~np.isfinite(filled) & exists[..., None]
    print(f"【一】{market} 事前特征缺失（存在的交付时段）：共 {int(miss.sum())} 个值，填补后仍缺 {int(left.sum())} 个")
    if not miss.any():
        return
    month = days.to_period("M")
    rows = []
    for j, f in enumerate(raw["feat"]):
        if not miss[..., j].any():
            continue
        per = pd.Series(miss[..., j].sum(1), index=month).groupby(level=0).sum()
        per_left = pd.Series(left[..., j].sum(1), index=month).groupby(level=0).sum()
        for m, v in per[per > 0].items():
            rows.append({"特征": f, "月份": str(m), "缺失": int(v), "填补后仍缺": int(per_left[m])})
    df = pd.DataFrame(rows).sort_values(["月份", "特征"])
    print(df.to_string(index=False))
    bad = np.flatnonzero(left.any(axis=(1, 2)))
    if len(bad):
        print("  填补后仍缺失的交付日（前 20 个）：")
        for i in bad[:20]:
            hs = np.flatnonzero(left[i].any(-1))
            fs = sorted({raw["feat"][j] for j in np.flatnonzero(left[i].any(0))})
            print(f"    {days[i].date()}  时段 {hs.tolist()}  特征 {fs}")


def monthly_compare(market, methods):
    D = E1.load_data(market, method="lear_qra")
    days, y_all = D["days"], D["y"]
    t = np.asarray(N.TAUS)
    frames = {}
    for m in methods:
        c = C.read(market, "snapshot", m)
        c["target_date"] = pd.to_datetime(c["target_date"])
        c = c[(c["target_date"] <= LAST) & c["exists"].astype(bool)]
        frames[m] = c.set_index(["target_date", "hour"])
    common = None
    for f in frames.values():
        common = f.index if common is None else common.intersection(f.index)
    r = days.get_indexer(common.get_level_values(0))
    y = y_all[r, common.get_level_values(1)]
    mon = common.get_level_values(0).to_period("M")
    out = {"平均价格": pd.Series(y, index=mon).groupby(level=0).mean()}
    for m, f in frames.items():
        Q = f.loc[common, [C.qcol(q) for q in N.TAUS]].to_numpy(float)
        e = y[:, None] - Q
        pin = np.maximum(t * e, (t - 1) * e).mean(1)
        out[f"{m} pinball"] = pd.Series(pin, index=mon).groupby(level=0).mean()
        out[f"{m} 偏差"] = pd.Series(y - Q[:, N.TAUS.index(0.5)], index=mon).groupby(level=0).mean()
    df = pd.DataFrame(out)
    print(f"\n【二】{market} 基础预测按月比较（至 {LAST}；偏差 = mean(y − 中位数)，正值表示低估）")
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:7.2f}".format):
        print(df.to_string())
        print("\n  全区间：")
        print(df.mean().to_frame("平均").T.to_string())


def revin_check(market, lookback=168):
    """按样本归一化的输入尺度（v9.8 R40 的诊断）：每月最小 σ、σ 落在下限的样本比例、
    归一化后历史价格与水平型特征（u_high_*）的最大绝对值。只看 2021-06-30 之前。"""
    A = RT.build_arrays(market, verbose=False)
    days = A["days"]
    keep = np.flatnonzero(days <= LAST)
    h = A["XH"][keep, -lookback:, 0].astype(float)
    mu = np.nanmean(h, axis=1)
    sd_raw = np.nanstd(h, axis=1)
    sd = np.maximum(sd_raw, RT.SIGMA_FLOOR)
    xh = np.abs((h - mu[:, None]) / sd[:, None])
    lvl = [i for i, f in enumerate(A["feat"]) if f.startswith(RT.LEVEL_PREFIX)]
    xl = np.abs((A["XF"][keep][..., lvl].astype(float) - mu[:, None, None]) / sd[:, None, None])
    mon = days[keep].to_period("M")
    df = pd.DataFrame({"最小σ": pd.Series(sd_raw, index=mon).groupby(level=0).min(),
                       "σ触下限比例": pd.Series(sd_raw < RT.SIGMA_FLOOR, index=mon).groupby(level=0).mean(),
                       "历史输入最大|x|": pd.Series(np.nanmax(xh, axis=1), index=mon).groupby(level=0).max(),
                       "u_high最大|x|": pd.Series(np.nanmax(xl.reshape(len(keep), -1), axis=1), index=mon)
                       .groupby(level=0).max()})
    print(f"\n【三】{market} 按样本归一化的输入尺度（回看 {lookback} 小时，σ 下限 {RT.SIGMA_FLOOR} €/MWh）")
    with pd.option_context("display.width", 200, "display.float_format", "{:9.2f}".format):
        print(df[df.index >= pd.Period("2019-10", "M")].to_string())


def blowup_check(market, method, month, top_days=5, top_feats=10):
    """某个月预测异常时，逐日定位误差，并检查这些日子送进网络的实际输入（R40 的原因诊断）。
    对每个特征比较：异常日的最大 |z| 与训练窗口内 |z| 的 99.9% 分位、最大值。"""
    import json
    import os
    import dataset as DS
    A = RT.build_arrays(market, verbose=False)
    days = A["days"]
    cfg = json.load(open(os.path.join(C.method_dir(market, "snapshot", method), "_config.json"),
                         encoding="utf-8"))["config"]["cfg"]
    c = C.read(market, "snapshot", method)
    c["target_date"] = pd.to_datetime(c["target_date"])
    per = pd.Period(month, "M")
    c = c[c["target_date"].dt.to_period("M") == per]
    pos = days.get_indexer(c["target_date"])
    y = A["Y"][pos, c["hour"].to_numpy()]
    err = pd.Series(np.abs(c[C.qcol(0.5)].to_numpy(float) - y), index=c["target_date"]).groupby(level=0).mean()
    print(f"\n【四】{market} {method} {month}：逐日中位数平均绝对误差（前 {top_days} 天）")
    print(err.sort_values(ascending=False).head(top_days).round(2).to_string())
    w = next(iter(DS.retrain_schedule(market, month, month, train_start=RT.TRAIN_START)))
    fi, vi = RT.rows_between(days, w.fit_start, w.fit_end), RT.rows_between(days, w.valid_start, w.valid_end)
    ds = RT.Design(A, fi, vi, cfg)
    bad = days.get_indexer(err.sort_values(ascending=False).head(top_days).index)
    xh_b, xf_b, _ = ds.arrays(bad, clip=False)
    xh_t, xf_t, _ = ds.arrays(fi, clip=False)
    rows = []
    for j, f in enumerate(A["feat"]):
        tr = np.abs(xf_t[..., j]).ravel()
        rows.append({"特征": f, "异常日最大|z|": float(np.abs(xf_b[..., j]).max()),
                     "训练期99.9%": float(np.percentile(tr, 99.9)), "训练期最大": float(tr.max())})
    rows.append({"特征": "（历史价格）", "异常日最大|z|": float(np.abs(xh_b).max()),
                 "训练期99.9%": float(np.percentile(np.abs(xh_t), 99.9)), "训练期最大": float(np.abs(xh_t).max())})
    df = pd.DataFrame(rows)
    df["超出训练最大的倍数"] = df["异常日最大|z|"] / df["训练期最大"].replace(0, np.nan)
    print(f"\n  异常日送进网络的输入（按超出训练期最大值的倍数排序，前 {top_feats} 个；网络配置 {json.dumps(cfg)}）")
    with pd.option_context("display.width", 200, "display.float_format", "{:9.2f}".format):
        print(df.sort_values("超出训练最大的倍数", ascending=False).head(top_feats).to_string(index=False))
    print("  读法：若某特征在异常日远超训练期范围，爆炸来自输入外推；若所有特征都在训练范围内，则来自训练本身的不稳定。")

    # ---- 最差一天的细查：逐时段误差、填补前的缺失、训练期内恒等的特征列在当天是否仍相等
    d0 = err.idxmax()
    i0 = days.get_loc(d0)
    cd = c[c["target_date"] == d0].set_index("hour")
    yd = A["Y"][i0]
    print(f"\n  最差一天 {d0.date()} 逐时段：y、中位数预测、误差、该时段是否存在")
    for h in range(24):
        q = cd[C.qcol(0.5)].get(h, np.nan)
        print(f"    {h:02d}  y {yd[h]:8.2f}  中位数 {q:10.2f}  误差 {abs(q - yd[h]):9.2f}  存在 {bool(np.isfinite(yd[h]))}")
    raw = RT.build_arrays(market, verbose=False, impute=False)
    nan_slots = {h: [raw["feat"][j] for j in np.flatnonzero(~np.isfinite(raw["XF"][i0, h]))] for h in range(24)}
    nan_slots = {h: v for h, v in nan_slots.items() if v}
    print(f"  填补前当天有缺失的时段：{ {h: len(v) for h, v in nan_slots.items()} or '无'}")
    for h, v in list(nan_slots.items())[:3]:
        print(f"    时段 {h:02d} 缺失的特征（前 8 个）：{v[:8]}")
    XFt = A["XF"][fi].reshape(-1, A["XF"].shape[-1]).astype(float)
    ok = np.isfinite(XFt).all(1)
    pairs = []
    F = XFt.shape[1]
    for a_ in range(F):
        for b_ in range(a_ + 1, F):
            if np.allclose(XFt[ok, a_], XFt[ok, b_]):
                diff = np.nanmax(np.abs(A["XF"][i0][:, a_].astype(float) - A["XF"][i0][:, b_].astype(float)))
                pairs.append((A["feat"][a_], A["feat"][b_], float(diff)))
    print(f"  训练窗口内完全相同的特征列：{len(pairs)} 对")
    for a_, b_, dff in pairs:
        print(f"    {a_:24s} = {b_:24s}  当天最大差 {dff:.4f}{'  ← 不再相等' if dff > 1e-6 else ''}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", default="ES")
    ap.add_argument("--revin-check", action="store_true", help="只做按样本归一化的输入尺度检查")
    ap.add_argument("--blowup", nargs=2, metavar=("METHOD", "MONTH"), help="定位某缓存某月的异常，例如 mlp_full_noclip 2020-03")
    ap.add_argument("--methods", nargs="+",
                    default=["tft_full_norevin", "tcn_full_norevin", "mlp_full_norevin", "lear_qra", "ddnn_jsu"])
    a = ap.parse_args()
    if a.revin_check:
        revin_check(a.market)
        return
    if a.blowup:
        blowup_check(a.market, *a.blowup)
        return
    missing_report(a.market)
    monthly_compare(a.market, a.methods)


if __name__ == "__main__":
    main()
