"""任务 25（v9.29 R115）：论文 v11 的图 3 与图 5。只作图，不新增任何指标或判定（见 docs/protocol_v9.29.md）。

    fig3_rolling_<市场>   90 天滚动覆盖（全部时段 + G_D 五组）：ACI、只含小时项（选参步长）、共享截距、主配置
    fig5_tuning           只含小时项：开发期平均 IS（LEAR-QRA，任务 21 的 selection.json）与测试期 Δ（TFT，
                          任务 23 的 frontier.csv）随小时步长的变化；DE、ES 两栏（FR 沿用 DE 的选参）

图 3 的区间与任务 23、24 的入口完全相同（T24._tft_intervals，含 main[G_D] 复现核对）；滚动覆盖用任务 13 的
rolling（R78）。自检：各方法 G_D 五组的滚动偏差均值须与任务 23 frontier.csv 的 roll90_mad_gd_mean_pp 一致，
否则中止。图 5 只读取两个已有输出，不重算。每张图输出 PNG 与 PDF，作图数据另存 CSV。
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import common as CM
from . import sets as ST
from . import t13_descriptive as T13
from . import t18_figures as T18
from . import t24_descriptive_checks as T24

TOL_PP = 1e-6

FIG3 = ("aci_asym", "oqt_hour_tuned", "oqt_shared", "main[G_D]")
LABEL = {"aci_asym": "ACI", "oqt_hour_tuned": "Hour-only", "oqt_shared": "Shared intercept",
         "main[G_D]": "State terms", "main[G_D+G_L]": "MG-OQT"}
# 颜色与 figstyle.py 一致（只影响本任务的中间图；论文 Fig. 5 由 make_data_figures.py 读取 fig3_data.csv.gz 重画）
STYLE = {"aci_asym": dict(color="#3F3F3F", lw=1.0), "oqt_hour_tuned": dict(color="#5FA3CB", lw=1.0, ls="--"),
         "oqt_shared": dict(color="#006BAD", lw=1.2), "main[G_D]": dict(color="#F6A69A", lw=1.4),
         "main[G_D+G_L]": dict(color="#8E86D6", lw=1.4)}
assert all(m in LABEL and m in STYLE for m in FIG3), "FIG3 中的每个方法都须在 LABEL 与 STYLE 中有定义"
MARKET_EN = {"DE": "Germany", "ES": "Spain", "FR": "France"}


# ------------------------------------------------------------------ 读取已有输出
def _latest(task, name):
    d = CM.latest_out(task)
    p = None if d is None else os.path.join(d, name)
    if p is None or not os.path.exists(p):
        raise SystemExit(f"找不到 {task} 的 {name}：先运行该任务")
    return p


def selected_steps(markets):
    """任务 21 的 selection.json：{市场: {gamma_hour, log}}；只取已写出的选参结果，不重算。"""
    sel = json.load(open(_latest("t21_hour_tuned", "selection.json"), encoding="utf-8"))
    out = {mk: sel[mk] for mk in markets if mk in sel}
    # 法国不参与调参，沿用德国的选定步长（正文 Section 4.3：France uses the German values）
    if "FR" in markets and "FR" not in out and "DE" in sel:
        out["FR"] = dict(sel["DE"], note="FR uses the German selection")
        print("  FR：selection.json 中无法国，沿用德国步长 gamma_hour =", sel["DE"]["gamma_hour"])
    return out


def frontier():
    return pd.read_csv(_latest("t23_temporal_effect", "frontier.csv"), encoding="utf-8-sig")


# ------------------------------------------------------------------ 图 3
def rolling_curves(LU, y, V, G, groups, W=90):
    """{方法: {组: 逐窗口覆盖}} 与 {方法: G_D 五组滚动偏差均值（pp）}，口径同任务 13、20。"""
    curves, mad = {}, {}
    for m, (L, U) in LU.items():
        Ls, Us, K = ST.as_sets(L, U)
        ok = V & (K != ST.NAN)
        cov = ST.covered(Ls, Us, y) & ok
        curves[m], vals = {}, []
        for g in groups:
            st, c = T13.rolling(cov, (V if g == "全样本" else G[g]) & ok, W, 0.85)
            curves[m][g] = c
            if g != "全样本":
                vals.append(st.get("mean_abs_dev_pp", np.nan))
        mad[m] = float(np.nanmean(vals))
    return curves, mad


def fig3(plt, mk, days, curves, groups, out, W=90):
    fig, ax = plt.subplots(len(groups), 1, figsize=(7.2, 1.45 * len(groups)), sharex=True)
    ax = np.atleast_1d(ax)
    dates = pd.DatetimeIndex(days)[W - 1:]
    rows = []
    for a, g in zip(ax, groups):
        for m in FIG3:
            c = curves[m][g]
            a.plot(dates, 100 * c, label=LABEL[m], **STYLE[m])
            rows += [{"market": mk, "group": g, "method": m, "window_end": d.date(), "coverage": v}
                     for d, v in zip(dates, c)]
        a.axhline(90, color="black", lw=0.6)
        a.axhline(85, color="black", lw=0.6, ls=":")
        a.set_ylim(70, 100)
        a.set_ylabel("All slots" if g == "全样本" else T18.GROUP_EN[g], fontsize=8)
    ax[0].legend(ncol=4, fontsize=7, loc="lower left", frameon=False)
    ax[0].set_title(f"{MARKET_EN[mk]}, TFT: 90-day rolling coverage (%)")
    T18._save(fig, out, f"fig3_rolling_{mk}")
    plt.close(fig)
    return rows


# ------------------------------------------------------------------ 图 5
def tuning_table(sel, fr):
    """每个市场、每个小时步长：开发期平均 IS、相对最小值的百分比、测试期 Δ。"""
    rows = []
    for mk, s in sel.items():
        if s.get("copied_from"):
            continue                                            # FR 沿用 DE 的选参，不单独作图
        dev = {round(r["gamma_hour"], 6): r["is"] for r in s["log"]}
        best = min(dev.values())
        f = fr[(fr["market"] == mk) & fr["method"].str.startswith("oqt_hour[")]
        test = {round(float(g), 6): float(d) for g, d in zip(f["gamma_hour"], f["delta_pp"])}
        for g in sorted(set(dev) | set(test)):
            rows.append({"market": mk, "gamma_hour": g, "dev_is": dev.get(g, np.nan),
                         "dev_is_above_min_pct": 100 * (dev[g] / best - 1) if g in dev else np.nan,
                         "test_delta_pp": test.get(g, np.nan), "selected": bool(np.isclose(g, s["gamma_hour"]))})
    return pd.DataFrame(rows)


def fig5(plt, tab, out):
    mks = list(dict.fromkeys(tab["market"]))
    fig, axs = plt.subplots(1, len(mks), figsize=(3.6 * len(mks), 2.8), squeeze=False)
    for ax, mk in zip(axs[0], mks):
        t = tab[tab["market"] == mk].sort_values("gamma_hour")
        d = t.dropna(subset=["dev_is_above_min_pct"])
        ax.plot(d["gamma_hour"], d["dev_is_above_min_pct"], "o-", color="0.3", label="Development IS above minimum (%)")
        ax.set_xscale("log")
        ax.set_xticks(t["gamma_hour"])
        ax.set_xticklabels([f"{g:g}" for g in t["gamma_hour"]])
        ax.minorticks_off()
        ax.set_xlabel("Hour step")
        ax.set_ylabel("Development IS above minimum (%)", color="0.3")
        ax2 = ax.twinx()
        e = t.dropna(subset=["test_delta_pp"])
        ax2.plot(e["gamma_hour"], e["test_delta_pp"], "s--", color="#c0392b", label="Test-period clustering Δ (pp)")
        ax2.set_ylabel("Test-period clustering Δ (pp)", color="#c0392b")
        g0 = t.loc[t["selected"], "gamma_hour"]
        if len(g0):
            ax.axvline(float(g0.iloc[0]), color="0.6", lw=0.8, ls=":")
        ax.set_title(MARKET_EN[mk])
    h1, l1 = axs[0][0].get_legend_handles_labels()
    h2, l2 = fig.axes[-1].get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="lower center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    T18._save(fig, out, "fig5_tuning")
    plt.close(fig)


# ------------------------------------------------------------------ 主流程
def run(markets, out, **_):
    import exp1 as E1
    plt = T18._plt()
    sel = selected_steps(markets)
    fr = frontier()
    rows, checks = [], []
    for mk in markets:
        if mk not in sel:
            raise SystemExit(f"{mk}：任务 21 的 selection.json 中没有该市场")
        LU, y, V, G, _ = T24._tft_intervals(mk, sel[mk]["gamma_hour"])
        LU = {m: LU[m] for m in FIG3}
        groups = ["全样本"] + [g for g in E1.CAL_AXES if g in G and (G[g] & V).any()]
        curves, mad = rolling_curves(LU, y, V, G, groups)
        ref = fr[fr["market"] == mk].set_index("method")
        for m in FIG3:
            d = abs(mad[m] - float(ref.loc[m, "roll90_mad_gd_mean_pp"]))
            checks.append({"market": mk, "method": m, "roll90_mad_gd_mean_pp": mad[m], "abs_diff_vs_t23": d})
            if d > TOL_PP:
                CM.write_csv(pd.DataFrame(checks), out, "checks.csv")
                raise SystemExit(f"{mk} {m}：滚动偏差与任务 23 不一致（差 {d:.2e} pp），按 R115 中止")
        lu = CM.load_lu(CM.find_original("tft_full", mk, None))
        rows += fig3(plt, mk, lu["days"], curves, groups, out)
        print(f"  {mk}：图 3 完成（滚动偏差与任务 23 一致）")
    tab = tuning_table(sel, fr)
    fig5(plt, tab, out)
    print("  图 5 完成")
    pd.DataFrame(rows).to_csv(os.path.join(out, "fig3_data.csv.gz"), index=False, encoding="utf-8-sig",
                              compression="gzip")
    CM.write_csv(tab, out, "fig5_data.csv")
    CM.write_csv(pd.DataFrame(checks), out, "checks.csv")
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print("\n图 5 数据")
        print(tab.to_string(index=False))
        print("\n图 3 自检：滚动偏差（G_D 五组均值）与任务 23 的差")
        print(pd.DataFrame(checks).to_string(index=False))
    return {"figures": sorted(f for f in os.listdir(out) if f.endswith(".png"))}
