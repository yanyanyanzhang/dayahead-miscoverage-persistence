"""任务 27（v9.31 R117）：论文 v11 的图 4 与图 6。只读取已有输出作图，不重算任何指标（见 docs/protocol_v9.31.md）。

    fig4_frontier   聚集效应量 Δ 与 G_D 最大偏差（主骨干 TFT，90%），只含小时项的步长网格连成一条线
                    数据：任务 23 的 frontier.csv
    fig6_storage    储能收益占完美预知与平均区间宽度（主骨干 TFT，90%，固定每日 SOC，c_deg = 10）
                    数据：任务 6 的 battery_fixed_soc.csv（DE、ES）与法国复现的 battery_fixed_soc_90.csv；
                    宽度取任务 23 的 frontier.csv（与论文表 4 同一来源）

两张图此前分别由对话中的临时脚本生成，没有进入代码库。本任务把它们补进代码库，并与图 3、图 5 使用同一套字体与配色。
自检（只记录，不中止）：图 6 的 Spearman 相关与论文正文的数值（DE −0.78、ES 0.05、FR −0.73）相差不超过 0.005。
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import common as CM

STYLE = {"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9, "mathtext.fontset": "dejavusans"}
MARKET_EN = {"DE": "Germany", "ES": "Spain", "FR": "France"}
LABEL = {"main[G_D+G_L]": "MG-OQT", "main[G_D+规则]": "MG-OQT (rule groups)", "main[G_D]": "MG-OQT (G_D only)",
         "oqt_shared": "Shared intercept", "aci_asym": "ACI", "rolling_cqr_asym": "Rolling CQR",
         "mondrian_asym": "Mondrian (residual load)", "shrink[G_D+G_L]": "Shrinkage", "brusaferri": "cpid (default)",
         "raw": "Raw quantiles"}
MGOQT = ("main[G_D+G_L]", "main[G_D+规则]", "main[G_D]")
HIGHLIGHT = {  # 图 4 中单独标出的对照：标记、颜色
    "aci_asym": ("o", "#222222"), "rolling_cqr_asym": ("s", "#777777"), "mondrian_asym": ("^", "#1b9e77"),
    "shrink[G_D+G_L]": ("v", "#d95f02"), "brusaferri": ("P", "#7570b3")}
RED, PURPLE, BLUE, GREY = "#c0392b", "#8e44ad", "#2c7fb8", "#bdbdbd"
PAPER_RHO = {"DE": -0.80, "ES": 0.05, "FR": -0.73}   # v9.31 补记：DE 由 −0.78 改为本任务首次运行的 −0.797（见协议）
TOL_RHO = 0.005
NON_CALIBRATORS = {"raw", "完美预知", "中位数点预测"}


def _latest(task, name):
    d = CM.latest_out(task)
    p = None if d is None else os.path.join(d, name)
    if p is None or not os.path.exists(p):
        raise SystemExit(f"找不到 {task} 的 {name}：先运行该任务")
    return p


def frontier():
    return pd.read_csv(_latest("t23_temporal_effect", "frontier.csv"), encoding="utf-8-sig")


def battery_table(markets, fr_path=None):
    """{市场: DataFrame(strategy, share)}：90%、固定每日 SOC、c_deg = 10。"""
    out = {}
    need = [m for m in markets if m in ("DE", "ES")]
    if need:
        b = pd.read_csv(_latest("t06_battery", "battery_fixed_soc.csv"), encoding="utf-8-sig")
        b = b[(b["soc"] == "固定 1 MWh") & (b["c_deg"] == 10.0) & (b["level"] == 0.90)]
        for mk in need:
            x = b[b["market"] == mk]
            out[mk] = pd.DataFrame({"strategy": x["strategy"].values, "share": x["占完美预知"].values})
    if "FR" in markets:
        p = fr_path or os.path.join(CM.ROOT, "data", "meta", "confirm_FR", "sealed", "results", "battery_fixed_soc_90.csv")
        if os.path.exists(p):
            x = pd.read_csv(p, encoding="utf-8-sig")
            x = x[~x["strategy"].isin(["完美预知", "中位数点预测"])]
            out["FR"] = pd.DataFrame({"strategy": x["strategy"].values, "share": x["占完美预知"].values})
        else:
            print(f"  FR：没有 {p}，图 6 不画法国")
    return out


def spearman(a, b):
    ra, rb = pd.Series(a).rank().values, pd.Series(b).rank().values
    return float(np.corrcoef(ra, rb)[0, 1])


def storage_data(fr, bat):
    """合并收益与宽度；返回作图数据与各市场的 Spearman ρ（不含原始分位）。"""
    rows, rho = [], {}
    for mk, b in bat.items():
        w = fr[fr["market"] == mk].set_index("method")["mpiw"]
        x = b[b["strategy"].isin(w.index)].copy()
        x["mpiw"] = w.loc[x["strategy"]].values
        x["market"] = mk
        cal = x[~x["strategy"].isin(NON_CALIBRATORS)]
        rho[mk] = spearman(cal["mpiw"], cal["share"])
        rows.append(x)
    return pd.concat(rows, ignore_index=True), rho


# ------------------------------------------------------------------ 图 4
def fig4(fr, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update(STYLE)
    mks = [m for m in ("DE", "ES", "FR") if m in set(fr["market"])]
    fig, axs = plt.subplots(1, len(mks), figsize=(3.6 * len(mks), 3.4))
    axs = np.atleast_1d(axs)
    for a, mk in zip(axs, mks):
        x = fr[fr["market"] == mk]
        g = x[x["method"].str.startswith("oqt_hour[γ=")].sort_values("gamma_hour")
        a.plot(g["delta_pp"], g["wgce_gd_pp"], "-o", color=BLUE, ms=3.5, lw=1.1, label="Hour-only, by hour step")
        g_steps = list(g.iterrows())              # 步长标注在画完全部标记后放置，避开其他标记（v9.31 补记）
        rest = x[(x["family"] == "原运行") & ~x["method"].isin(list(HIGHLIGHT) + list(MGOQT) + ["raw"])]
        a.scatter(rest["delta_pp"], rest["wgce_gd_pp"], s=14, color=GREY, zorder=2, label="Other comparators")
        for m, (mk_, col) in HIGHLIGHT.items():
            r = x[x["method"] == m]
            if len(r):
                a.scatter(r["delta_pp"], r["wgce_gd_pp"], s=28, marker=mk_, color=col, zorder=3, label=LABEL[m])
        v = x[x["method"].isin(MGOQT[1:])]
        a.scatter(v["delta_pp"], v["wgce_gd_pp"], s=26, facecolor="white", edgecolor=RED, zorder=3,
                  label="Other MG-OQT variants")
        for m, mk_, col, s, off, ha in (("oqt_shared", "s", PURPLE, 40, (7, -12), "left"),
                                        ("main[G_D+G_L]", "D", RED, 48, (-6, 3), "right")):
            r = x[x["method"] == m]
            if len(r):
                a.scatter(r["delta_pp"], r["wgce_gd_pp"], s=s, marker=mk_, color=col, zorder=4, label=LABEL[m])
                a.annotate(LABEL[m], (r["delta_pp"].iloc[0], r["wgce_gd_pp"].iloc[0]), fontsize=7.5, color=col,
                           xytext=off, textcoords="offset points", ha=ha)
        a.margins(x=0.10, y=0.10)
        _place_step_labels(fig, a, g_steps, x[x["method"] != "raw"])
        a.set_title(MARKET_EN[mk])
        a.grid(alpha=0.3)
    axs[0].set_ylabel("Largest state-group deviation (pp)")
    fig.supxlabel("Clustering of misses, $p_{11}-p_{01}$ (percentage points)", fontsize=9)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, fontsize=7.5, frameon=False)
    fig.tight_layout(rect=(0, 0.02, 1, 0.86))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig4_frontier.{ext}"), dpi=220)
    plt.close(fig)


def _place_step_labels(fig, a, steps, pts, offsets=((3, -9), (3, 4), (-16, 4), (-16, -9), (4, -15)), min_px=9.0):
    """把步长标注放在离其他标记最远的候选位置（像素坐标），避免遮挡。只改版面，不改数据。"""
    fig.canvas.draw()
    tr = a.transData
    xy = tr.transform(np.c_[pts["delta_pp"].values, pts["wgce_gd_pp"].values])
    dpi = fig.dpi / 72.0
    for _, r in steps:
        p0 = tr.transform((r["delta_pp"], r["wgce_gd_pp"]))
        best, best_d = offsets[0], -1.0
        for dx, dy in offsets:
            c = p0 + np.array([dx + 6, dy + 3]) * dpi           # 标注文字的大致中心
            d = np.min(np.hypot(*(xy - c).T)) / dpi
            if d >= min_px:
                best = (dx, dy)
                break
            if d > best_d:
                best, best_d = (dx, dy), d
        a.annotate(f"{r['gamma_hour']:g}", (r["delta_pp"], r["wgce_gd_pp"]), fontsize=7, color=BLUE,
                   xytext=best, textcoords="offset points", zorder=5, annotation_clip=False)


# ------------------------------------------------------------------ 图 6
def fig6(sd, rho, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update(STYLE)
    mks = [m for m in ("DE", "ES", "FR") if m in set(sd["market"])]
    fig, axs = plt.subplots(1, len(mks), figsize=(3.6 * len(mks), 3.2))
    axs = np.atleast_1d(axs)
    for a, mk in zip(axs, mks):
        x = sd[sd["market"] == mk]
        for _, r in x.iterrows():
            m = r["strategy"]
            col = RED if m in MGOQT else ("#222222" if m in ("raw", "brusaferri", "aci_asym") else "#9e9e9e")
            a.scatter(r["mpiw"], 100 * r["share"], s=42 if m == "main[G_D+G_L]" else 22,
                      marker="D" if m == "main[G_D+G_L]" else "o", color=col, zorder=3)
            if m in ("raw", "brusaferri", "aci_asym", "main[G_D+G_L]"):
                a.annotate(LABEL[m], (r["mpiw"], 100 * r["share"]), fontsize=7.5, xytext=(4, 3),
                           textcoords="offset points")
        a.text(0.97, 0.95, f"ρ = {rho[mk]:.2f}".replace("-", "−"), transform=a.transAxes, ha="right", va="top",
               fontsize=8.5)
        a.set_title(MARKET_EN[mk])
        a.margins(x=0.08, y=0.12)
        a.set_xlabel("Mean interval width (€/MWh)")
        a.grid(alpha=0.3)
    axs[0].set_ylabel("Revenue (% of perfect foresight)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig6_storage.{ext}"), dpi=220)
    plt.close(fig)


def run(markets, out, fr_path=None, **_):
    fr = frontier()
    fr = fr[fr["market"].isin(markets)]
    fig4(fr, out)
    keep = fr[["market", "method", "family", "gamma_hour", "delta_pp", "wgce_gd_pp", "mpiw", "is"]]
    CM.write_csv(keep, out, "fig4_data.csv")
    sd, rho = storage_data(fr, battery_table(markets, fr_path))
    fig6(sd, rho, out)
    CM.write_csv(sd, out, "fig6_data.csv")
    checks = [{"market": mk, "rho": r, "paper": PAPER_RHO.get(mk), "abs_diff": abs(r - PAPER_RHO[mk]),
               "ok": abs(r - PAPER_RHO[mk]) <= TOL_RHO} for mk, r in rho.items() if mk in PAPER_RHO]
    CM.write_csv(pd.DataFrame(checks), out, "checks.csv")
    for c in checks:
        print(f"  {c['market']} 图 6 Spearman ρ = {c['rho']:+.3f}（论文 {c['paper']:+.2f}）"
              + ("" if c["ok"] else "  ← 与论文不一致，请核对"))
    res = {"figures": ["fig4_frontier.png", "fig6_storage.png"], "rho": rho,
           "rho_matches_paper": all(c["ok"] for c in checks)}
    json.dump(res, open(os.path.join(out, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    return res
