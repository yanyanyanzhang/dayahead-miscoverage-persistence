"""任务 13（R78 (a)–(c)）：主骨干 TFT 90% 区间的描述性补充分析，不做任何显著性检验。

(a) 滚动覆盖：窗口 30 与 90 个日历日，逐日滑动；组 = 全样本 ∪ G_D 五组 ∪ G_E 三组，逐组报告、不跨组平均；
    窗口内该组有效样本少于 MIN_N（30）时该窗口不计并报告被跳过的窗口数。指标：与 90% 的平均绝对偏差（百分点）、
    最低窗口覆盖、覆盖低于门槛（30 天 80%、90 天 85%）的窗口占比。90 天按组曲线是原方案图 5，30 天为事后新增。
(b) 24 小时 × G_D 五组交叉格：样本数、覆盖、分侧漏覆盖；只描述，不计算区间、不报告「失效格数」结论。
覆盖按集合成员关系（R75）；所有方法使用同一基础预测、同一有效日期。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import common as CM
from . import sets as ST

MIN_N = 30
WINDOWS = {30: 0.80, 90: 0.85}


def rolling(cov, gm, W, thr, nom=0.90):
    """返回 (统计量, 逐窗口覆盖)；逐窗口数组与「窗口最后一天」对齐，样本不足的窗口为 NaN。"""
    hit = np.cumsum(np.r_[0, (cov & gm).sum(1)])
    cnt = np.cumsum(np.r_[0, gm.sum(1)])
    h, n = hit[W:] - hit[:-W], cnt[W:] - cnt[:-W]
    ok = n >= MIN_N
    c = np.where(ok, h / np.maximum(n, 1), np.nan)
    st = {"n_windows": int(ok.sum()), "n_skipped": int((~ok).sum())}
    if ok.any():
        v = c[ok]
        st.update({"mean_abs_dev_pp": float(np.mean(np.abs(v - nom)) * 100), "min_cov": float(v.min()),
                   "share_below_thr": float(np.mean(v < thr))})
    return st, c


def run(markets, out, **_):
    import exp1 as E1
    roll_rows, cell_rows, curves = [], [], {}
    for mk in markets:
        lu = CM.load_lu(CM.find_original("tft_full", mk, None))
        D0, *_ = CM.test_data(mk, "tft_full")
        G = CM.groups_on(D0, lu["days"])
        y, V = lu["y"], lu["exists"] & np.isfinite(lu["y"])
        groups = [g for g in E1.GD + E1.GE if g in G]
        for i, m in enumerate(lu["methods"]):
            Ls, Us, kind = ST.as_sets(lu["L"][i], lu["U"][i])
            ok = V & (kind != ST.NAN)
            cov = ST.covered(Ls, Us, y) & ok
            for g in groups:
                gm = G[g] & ok
                for W, thr in WINDOWS.items():
                    st, c = rolling(cov, gm, W, thr)
                    roll_rows.append({"market": mk, "method": m, "group": g, "window": W, **st})
                    if W == 90 and g in E1.GD:
                        curves[(mk, m, g)] = (lu["days"][W - 1:], c)      # 供作图（原方案图 5）
            with np.errstate(invalid="ignore"):
                below, above = ok & (kind != ST.EMPTY) & (y < Ls), ok & (kind != ST.EMPTY) & (y > Us)
            for g in E1.GD[1:]:
                if g not in G:
                    continue
                for h in range(24):
                    gm = G[g][:, h] & ok[:, h]
                    n = int(gm.sum())
                    cell_rows.append({"market": mk, "method": m, "group": g, "hour": h, "n": n,
                                      "picp": cov[:, h][gm].mean() if n else np.nan,
                                      "miss_below": below[:, h][gm].mean() if n else np.nan,
                                      "miss_above": above[:, h][gm].mean() if n else np.nan})
    pd.DataFrame([{"market": k[0], "method": k[1], "group": k[2], "window_end": d.date(), "coverage": v}
                  for k, (dd, c) in curves.items() for d, v in zip(dd, c)]).to_csv(
        f"{out}/rolling_90d_curves.csv.gz", index=False, encoding="utf-8-sig", compression="gzip")
    rr = pd.DataFrame(roll_rows)
    CM.write_csv(rr, out, "rolling_by_group.csv")
    cells = pd.DataFrame(cell_rows)
    CM.write_csv(cells, out, "hour_by_state_cells.csv")
    desc = (cells[cells["n"] >= 100].assign(abs_dev_pp=lambda d: (d["picp"] - 0.9).abs() * 100)
            .groupby(["market", "method"])["abs_dev_pp"].describe(percentiles=[0.5, 0.9])[["count", "mean", "50%", "90%", "max"]]
            .reset_index())
    CM.write_csv(desc, out, "hour_by_state_cells_summary.csv")
    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format):
        print(rr[(rr["window"] == 90)].pivot_table(index=["market", "method"], columns="group",
                                                   values="mean_abs_dev_pp").round(2).to_string())
        print("\n24 小时 × G_D 交叉格（n ≥ 100）上 |PICP − 90%| 的分布（百分点，描述性）")
        print(desc.to_string(index=False))
    return {"rolling_rows": len(rr), "cells": len(cells)}
