"""任务 18（v9.20 R97）：事先固定内容的四类图（英文标注，供论文使用）。

    fig2_heatmap_<市场>   24 小时 × G_D 五组的覆盖偏差热图，主算法与非对称 ACI 并列
    fig4_scatter           联合 WGCE 与 IS 的散点，全部校准方法，主骨干 TFT，每个市场一栏
    fig5_rolling_<市场>    90 天按组滚动覆盖：主算法、ACI、Mondrian 主划分、滚动 CQR，G_D 五组
    fig6_extreme_<市场>    极端日：测试期日最高价最高的 3 天与日最低价最低的 3 天，主算法与 ACI 的区间
所有图只用主骨干 TFT 完整版的原 90% 区间，覆盖按集合成员关系判断（R75）。每张图同时输出 PNG 与 PDF，
并把作图所用数据另存为 CSV，便于核对。
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import common as CM
from . import sets as ST
from . import t13_descriptive as T13

GROUP_EN = {"全样本": "All", "高波动": "High volatility", "高残余负荷": "High residual load",
            "低残余负荷": "Low residual load", "高爬坡": "High ramp", "高净进口": "High net import"}
# v9.26 R112 (f)：标签与论文表格一致。`brusaferri` 是作者默认参数的 cpid、用在同一基础预测上，不是 DDNN 加 cpid 的完整流程。
METHOD_EN = {"main[G_D+G_L]": "MG-OQT", "main[G_D+规则]": "MG-OQT (rule groups)", "main[G_D]": "MG-OQT (G_D only)",
             "aci_asym": "ACI", "rolling_cqr_asym": "Rolling CQR", "mondrian_asym": "Mondrian (residual load)",
             "mondrian_vol_asym": "Mondrian (volatility)", "mondrian_ramp_asym": "Mondrian (ramp)",
             "mondrian_netimp_asym": "Mondrian (net import)", "shrink[G_D+G_L]": "Shrinkage", "mvp_pooled_asym": "MVP",
             "brusaferri": "cpid (default)", "cpid_tuned": "cpid (tuned)", "raw": "Raw quantiles"}
DATA_FILES = ("fig2_data.csv", "fig4_data.csv", "fig6_data.csv", "fig6_selected_days.csv", "fig5_data.csv.gz")


def compare_with_previous(out):
    """R112 (f)：改标签不应改变任何作图数据。与上一次任务 18 的输出逐项比较；没有上一次输出时只提示。"""
    import glob
    prev = sorted(d for d in glob.glob(os.path.join(CM.PH_RUNS, "t18_figures_*_posthoc"))
                  if os.path.abspath(d) != os.path.abspath(out))
    if not prev:
        print("  没有上一次任务 18 的输出，跳过作图数据比较")
        return None
    diff = []
    for f in DATA_FILES:
        a, b = os.path.join(prev[-1], f), os.path.join(out, f)
        if not (os.path.exists(a) and os.path.exists(b)):
            diff.append(f"{f}（缺失）")
            continue
        ka = {"compression": "gzip"} if f.endswith(".gz") else {}
        if not pd.read_csv(a, encoding="utf-8-sig", **ka).equals(pd.read_csv(b, encoding="utf-8-sig", **ka)):
            diff.append(f)
    print(f"  作图数据与上一次输出（{os.path.basename(prev[-1])}）比较：" + ("全部相同" if not diff else f"不同：{diff}"))
    if diff:
        raise SystemExit("改标签后作图数据发生变化，按 R112 (f) 记为失败")
    return os.path.basename(prev[-1])
MAIN = "main[G_D+G_L]"
FIG5 = (MAIN, "aci_asym", "mondrian_asym", "rolling_cqr_asym")
STYLE = {MAIN: dict(color="#c0392b", lw=1.6), "aci_asym": dict(color="#2c7fb8", lw=1.0),
         "mondrian_asym": dict(color="#41ab5d", lw=1.0), "rolling_cqr_asym": dict(color="#7f7f7f", lw=1.0)}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "figure.dpi": 150,
                         "font.family": "DejaVu Sans"})
    return plt


def _save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight")


def load_market(mk):
    import exp1 as E1
    lu = CM.load_lu(CM.find_original("tft_full", mk, None))
    D0, *_ = CM.test_data(mk, "tft_full")
    G = CM.groups_on(D0, lu["days"])
    y = lu["y"]
    V = lu["exists"] & np.isfinite(y)
    S = {m: ST.as_sets(lu["L"][i], lu["U"][i]) for i, m in enumerate(lu["methods"])}
    axes = [g for g in E1.GD[1:] if g in G and (G[g] & V).any()]
    return lu, G, y, V, S, axes


def select_extreme_days(y, V, days, k=3):
    """测试期日最高价最高的 k 天与日最低价最低的 k 天（只看存在且有价格的时段）。"""
    ym = np.where(V, y, np.nan)
    with np.errstate(all="ignore"):
        dmax, dmin = np.nanmax(ym, axis=1), np.nanmin(ym, axis=1)
    hi = list(np.argsort(-np.nan_to_num(dmax, nan=-np.inf))[:k])
    lo = list(np.argsort(np.nan_to_num(dmin, nan=np.inf))[:k])
    return [(int(i), "highest daily max", float(dmax[i])) for i in hi] + \
           [(int(i), "lowest daily min", float(dmin[i])) for i in lo]


def fig2(plt, mk, y, V, S, G, axes, out):
    data, fig, ax = [], None, None
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 3.6), sharex=True)
    for a, m in zip(ax, (MAIN, "aci_asym")):
        Ls, Us, K = S[m]
        cov = ST.covered(Ls, Us, y) & V
        M = np.full((len(axes), 24), np.nan)
        for r, g in enumerate(axes):
            for h in range(24):
                n = (G[g][:, h] & V[:, h]).sum()
                if n:
                    M[r, h] = 100 * (cov[:, h][G[g][:, h] & V[:, h]].mean() - 0.9)
                    data.append({"market": mk, "method": m, "group": g, "hour": h, "n": int(n),
                                 "coverage_dev_pp": M[r, h]})
        im = a.imshow(M, aspect="auto", cmap="RdBu", vmin=-10, vmax=10)
        a.set_yticks(range(len(axes)), [GROUP_EN[g] for g in axes])
        a.set_title(f"{mk}: {METHOD_EN[m]}  (coverage − 90%, pp)")
    ax[-1].set_xticks(range(0, 24, 2), [str(h) for h in range(0, 24, 2)])
    ax[-1].set_xlabel("Delivery hour")
    fig.colorbar(im, ax=ax, shrink=0.8)
    _save(fig, out, f"fig2_heatmap_{mk}")
    plt.close(fig)
    return data


def fig4(plt, summaries, out):
    mks = list(summaries)
    fig, ax = plt.subplots(1, len(mks), figsize=(3.4 * len(mks), 3.2))
    ax = np.atleast_1d(ax)
    data = []
    for a, mk in zip(ax, mks):
        sm = summaries[mk]
        for m, r in sm.items():
            x, yv = 100 * r["wgce_joint"], r["is_finite"]
            data.append({"market": mk, "method": m, "joint_wgce_pct": x, "is": yv})
            main = m.startswith("main[")
            a.scatter(x, yv, s=36 if main else 18, color="#c0392b" if main else "#555555",
                      marker="D" if m == MAIN else "o", zorder=3 if main else 2)
            if m in (MAIN, "main[G_D+规则]", "main[G_D]", "aci_asym", "mondrian_asym", "rolling_cqr_asym",
                     "brusaferri", "raw"):
                a.annotate(METHOD_EN.get(m, m), (x, yv), fontsize=6.5, xytext=(3, 3), textcoords="offset points")
        a.margins(x=0.18, y=0.12)
        a.set_title(mk)
        a.set_xlabel("Joint WGCE (%)")
        a.grid(alpha=0.3)
    ax[0].set_ylabel("Interval score")
    _save(fig, out, "fig4_scatter")
    plt.close(fig)
    return data


def fig5(plt, mk, lu, y, V, S, G, axes, out):
    fig, ax = plt.subplots(len(axes), 1, figsize=(7.2, 1.6 * len(axes)), sharex=True)
    ax = np.atleast_1d(ax)
    dates = lu["days"][89:]
    data = []
    for a, g in zip(ax, axes):
        for m in FIG5:
            Ls, Us, K = S[m]
            cov = ST.covered(Ls, Us, y) & V & (K != ST.NAN)
            _, c = T13.rolling(cov, G[g] & V & (K != ST.NAN), 90, 0.85)
            a.plot(dates, 100 * c, label=METHOD_EN[m], **STYLE[m])
            data += [{"market": mk, "group": g, "method": m, "window_end": d.date(), "coverage": v}
                     for d, v in zip(dates, c)]
        a.axhline(90, color="black", lw=0.6)
        a.axhline(85, color="black", lw=0.6, ls="--")
        a.set_ylabel(GROUP_EN[g], fontsize=8)
        a.set_ylim(70, 100)
    ax[0].legend(ncol=4, fontsize=7, loc="lower left")
    ax[0].set_title(f"{mk}: 90-day rolling coverage by state group (%)")
    _save(fig, out, f"fig5_rolling_{mk}")
    plt.close(fig)
    return data


def fig6(plt, mk, lu, y, V, S, out):
    sel = select_extreme_days(y, V, lu["days"])
    fig, ax = plt.subplots(2, 3, figsize=(9, 4.6))
    data = []
    hours = np.arange(24)
    for a, (d, why, val) in zip(ax.ravel(), sel):
        v = V[d]
        for m, kw in ((MAIN, dict(color="#c0392b", alpha=0.25)), ("aci_asym", None)):
            Ls, Us, K = S[m]
            lo, hi = np.where(v, Ls[d], np.nan), np.where(v, Us[d], np.nan)
            if kw:
                a.fill_between(hours, lo, hi, step="mid", label=METHOD_EN[m], **kw)
            else:
                a.step(hours, lo, where="mid", color="#2c7fb8", lw=0.9, ls="--", label=METHOD_EN[m])
                a.step(hours, hi, where="mid", color="#2c7fb8", lw=0.9, ls="--")
            data += [{"market": mk, "date": lu["days"][d].date(), "why": why, "method": m, "hour": h,
                      "lo": lo[h], "hi": hi[h], "price": y[d, h]} for h in hours if v[h]]
        a.plot(hours[v], y[d][v], "k.-", lw=0.8, ms=3, label="Price")
        a.set_title(f"{lu['days'][d].date()} ({why})", fontsize=8)
        a.set_xticks(range(0, 24, 6))
    ax[0, 0].legend(fontsize=7)
    fig.suptitle(f"{mk}: extreme days, 90% intervals (EUR/MWh)", fontsize=9)
    fig.tight_layout()
    _save(fig, out, f"fig6_extreme_{mk}")
    plt.close(fig)
    return data, sel


def run(markets, out, **_):
    import exp1 as E1
    plt = _plt()
    d2, d5, d6, summaries, picks = [], [], [], {}, []
    for mk in markets:
        lu, G, y, V, S, axes = load_market(mk)
        gd = [g for g in E1.GD if g in G]
        summaries[mk] = {m: ST.evaluate(*S[m], y, V, 0.10, G, gd)[0] for m in lu["methods"]}
        d2 += fig2(plt, mk, y, V, S, G, axes, out)
        d5 += fig5(plt, mk, lu, y, V, S, G, axes, out)
        d, sel = fig6(plt, mk, lu, y, V, S, out)
        d6 += d
        picks += [{"market": mk, "date": lu["days"][i].date(), "why": w, "value": v} for i, w, v in sel]
        print(f"  {mk}：图 2、5、6 完成；极端日 {[str(lu['days'][i].date()) for i, _, _ in sel]}")
    d4 = fig4(plt, summaries, out)
    for name, rows in (("fig2_data", d2), ("fig4_data", d4), ("fig6_data", d6), ("fig6_selected_days", picks)):
        CM.write_csv(pd.DataFrame(rows), out, f"{name}.csv")
    pd.DataFrame(d5).to_csv(os.path.join(out, "fig5_data.csv.gz"), index=False, encoding="utf-8-sig",
                            compression="gzip")
    print("  图 4 完成")
    same_as = compare_with_previous(out)
    return {"markets": list(markets), "data_identical_to": same_as}
