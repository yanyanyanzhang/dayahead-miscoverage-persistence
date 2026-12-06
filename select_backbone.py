"""
select_backbone.py — 主骨干的判定（v9.6 R37）
=============================================
    python select_backbone.py                   # 读 DE、ES 的 tft_full / mlp_full / tcn_full 缓存并判定

规则（写定于任何缓存生成之前）：
  · 比较对象：三种骨干的完整版集成缓存（各 5 个种子、逐月重训）；
  · 区间：2020-07-01 至 2021-06-30（校准开发期 + 暖启动期），只看基础预测，不看任何校准结果；
  · 指标：7 个分位（0.025 … 0.975）的平均 pinball，在所有缓存共同存在的交付时段上计算；
  · 对每个骨干 k 计算 r_k = 两个市场上 pinball_k / pinball_TFT 的平均；
    若 min_k r_k < 0.98，主骨干 = argmin_k r_k；否则维持 TFT（方案原先的先验选择）。
  · 结果写入 data/splits/main_backbone.json，写出后不改写。
主骨干承担原先指定给 TFT 的角色：降级 B 的判定（R30 (a)）、实验 4、实验 5 的 stop-grad 版本（R32 (a)）。
另打印 LEAR-QRA 与 DDNN 在同一区间、同一 7 个分位上的 pinball 作参照（不参与判定）。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os

import numpy as np
import pandas as pd

import cache as C
import exp1 as E1
import nets as N

KINDS = ("TFT", "MLP", "TCN")
REFS = ("lear_qra", "ddnn_jsu")
PERIOD = ("2020-07-01", "2021-06-30")
MARGIN = 0.98


def decide(pins, margin=MARGIN):
    """pins: {骨干: {市场: pinball}}。返回 (主骨干, {骨干: r_k})。"""
    markets = sorted(pins["TFT"])
    r = {k: float(np.mean([pins[k][m] / pins["TFT"][m] for m in markets])) for k in pins}
    best = min(r, key=r.get)
    return (best if r[best] < margin else "TFT"), r


def pinballs(market, methods, period=PERIOD, taus=N.TAUS):
    D = E1.load_data(market, method="lear_qra")
    days = D["days"]
    lo, hi = pd.Timestamp(period[0]), pd.Timestamp(period[1])
    frames = {}
    for m in methods:
        c = C.read(market, "snapshot", m)
        c["target_date"] = pd.to_datetime(c["target_date"])
        c = c[(c["target_date"] >= lo) & (c["target_date"] <= hi) & c["exists"].astype(bool)]
        frames[m] = c.set_index(["target_date", "hour"])
    common = None
    for f in frames.values():
        common = f.index if common is None else common.intersection(f.index)
    rows = days.get_indexer(common.get_level_values(0))
    y = D["y"][rows, common.get_level_values(1)]
    t = np.asarray(taus)
    out = {}
    for m, f in frames.items():
        Q = f.loc[common, [C.qcol(q) for q in taus]].to_numpy(float)
        e = y[:, None] - Q
        out[m] = float(np.maximum(t * e, (t - 1) * e).mean())
    return out, len(common)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--markets", nargs="+", default=["DE", "ES"])
    a = ap.parse_args()
    out = os.path.join(E1.SPLITS, "main_backbone.json")
    if os.path.exists(out):
        raise SystemExit(f"{out} 已写出，不再改写：{json.load(open(out, encoding='utf-8'))['main']}")
    pins, table = {k: {} for k in KINDS}, {}
    for m in a.markets:
        methods = [f"{k.lower()}_full" for k in KINDS] + list(REFS)
        pm, n = pinballs(m, methods)
        table[m] = {"n": n, **pm}
        for k in KINDS:
            pins[k][m] = pm[f"{k.lower()}_full"]
        print(f"{m}  {PERIOD[0]}..{PERIOD[1]}  共同交付时段 {n}")
        for meth, v in pm.items():
            print(f"    {meth:10s} 平均 pinball（7 个分位）{v:7.4f}")
    main_kind, r = decide(pins)
    print("\n相对 TFT 的 pinball 之比（两个市场平均）：" + "  ".join(f"{k} {v:.4f}" for k, v in r.items()))
    print(f"规则：最小比值 < {MARGIN} 则改用该骨干，否则维持 TFT  →  主骨干 = {main_kind}")
    json.dump({"main": main_kind, "ratios": r, "pinball": table, "period": PERIOD, "margin": MARGIN,
               "decided_at": _dt.datetime.now().isoformat(timespec="seconds"),
               "note": "v9.6 R37：主骨干判定；写出后不改写"},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"已写出 → {out}")


if __name__ == "__main__":
    main()
