"""Figures of the manuscript.

Run from the repository root:

    python make_figures.py --check            # lists the result files that would be used and their columns
    python make_figures.py                    # all figures
    python make_figures.py --figs 1 5 GA      # selected figures (1-6, B2, GA)

Inputs. In a full project the latest task outputs in data/meta/runs/posthoc/ are used; otherwise the copies in
results/<task>/ of this repository:
    t33_benchmark_frontier   configs.csv, family_summary.csv                              (Figs 1, 4, 5, B2)
                             daily_DE_tft_full.npz, or its excerpt fig1_window_DE_tft_full.npz   (Fig 1a-b)
    t34_scope_mechanism      transmission.csv, periods.csv, transmission_paths.csv        (Figs 3, 4)
    t36_forward_selection    forward_metrics.csv                                          (Fig 5, GA)
    t37_multiday_risk        multiday_risk.csv                                            (Fig 6)
Fig. 2 is a schematic and needs no data.

Output in --out (default figures/): Figure_<n>.pdf (vector) and Figure_<n>.png (600 dpi). The graphical abstract
is written as Graphical_abstract.pdf/.png at 13 cm width (1535 px at 300 dpi).
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

# ------------------------------------------------------------------ style (same palette as figstyle.py)
SW = {"deep_sea": "#006BAD", "sea_blue": "#66A8CD", "lake_blue": "#5FA3CB", "sky_blue": "#668FCA",
      "ice_blue": "#A5CDE2", "cloud_blue": "#D6DFEF", "light_rose": "#F8B9B8", "coral_pink": "#FFC6BC",
      "lavender": "#C9CEFE", "navy": "#1B2A41"}
CORAL, LAVENDER_LINE, GREY, REF = "#EB8A86", "#9CA3EA", "#9E9E9E", "#7A7A7A"
TEXT_WIDTH_IN, FONT_PT = 6.30, 8.0
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": FONT_PT, "mathtext.fontset": "dejavusans",
    "axes.titlesize": FONT_PT + 0.5, "axes.labelsize": FONT_PT, "axes.edgecolor": "#444444",
    "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.axisbelow": True, "grid.color": "#E6E6E6", "grid.linewidth": 0.5,
    "xtick.labelsize": FONT_PT - 0.5, "ytick.labelsize": FONT_PT - 0.5, "legend.fontsize": FONT_PT - 0.5,
    "legend.frameon": False, "lines.linewidth": 1.3, "lines.markersize": 4,
    "pdf.fonttype": 42, "ps.fonttype": 42})

MARKET = {"DE": dict(c=SW["deep_sea"], ls="-", label="Germany"),
          "ES": dict(c=CORAL, ls="--", label="Spain"),
          "FR": dict(c=LAVENDER_LINE, ls="-.", label="France")}
BASE_LABEL = {"lear_qra": "LEAR-QRA", "ddnn_jsu": "DDNN", "tft_full": "TFT", "tft_sg": "TFT variant",
              "tcn_full": "TCN", "mlp_full": "MLP"}
MAIN = "tft_full"
# final terminology of the manuscript
FAMILY_LABEL = {"hour": "Basic OQT", "shared": "Shared intercept", "gd": "State terms",
                "nested": "Shared + state terms", "aci": "ACI", "cpid": "CPI", "rolling_cqr": "Rolling CQR",
                "agaci": "AgACI", "lag1": "Lag term (not in the pool)"}
FAMILY_COLOR = {"hour": SW["lake_blue"], "shared": SW["deep_sea"], "gd": SW["light_rose"], "nested": CORAL,
                "aci": "#3F3F3F", "cpid": "#8C6D31", "rolling_cqr": GREY, "agaci": "#A6A6A6",
                "lag1": LAVENDER_LINE}
POOL_FAMILIES = ("hour", "shared", "gd", "nested", "aci", "cpid", "rolling_cqr", "agaci")
RULE = {("U0", "R_IS"): ("Score-based", "o", SW["deep_sea"]),
        ("U0", "R_COV"): ("Coverage-based", "s", "#3F3F3F"),
        ("U0", "R_B3"): ("Constrained", "D", CORAL),
        ("lag1", "R_IS"): ("Lag term, score-based", "*", LAVENDER_LINE)}
SEQ6 = {"aci_frozen": "ACI (default)", "U0:R_IS": "Score-based", "U0:R_B3": "Constrained", "lag1:R_IS": "Lag term"}


def title(ax, letter, text=""):
    ax.set_title(f"({letter})  {text}".rstrip(), loc="left", fontsize=FONT_PT + 0.3)


def save(fig, out, stem, dpi=600):
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, f"{stem}.pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(out, f"{stem}.png"), dpi=dpi, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("written:", os.path.join(out, stem + ".pdf / .png"))


# ------------------------------------------------------------------ inputs
class Inputs:
    TASKS = {"t33": "t33_benchmark_frontier", "t34": "t34_scope_mechanism",
             "t36": "t36_forward_selection", "t37": "t37_multiday_risk"}

    def __init__(self, root, overrides):
        self.root = root
        self.dirs = {}
        for k, task in self.TASKS.items():
            d = overrides.get(k)
            if d is None:
                ds = sorted(glob.glob(os.path.join(root, "data", "meta", "runs", "posthoc", f"{task}_*_posthoc")))
                d = ds[-1] if ds else None
            if d is None and os.path.isdir(os.path.join(root, "results", task)):
                d = os.path.join(root, "results", task)          # public repository: copies of the task outputs
            self.dirs[k] = d

    def path(self, task, name):
        d = self.dirs[task]
        if d is None:
            raise SystemExit(f"no output of {self.TASKS[task]} found; run that task first or pass --{task}")
        p = os.path.join(d, name)
        if not os.path.exists(p):
            raise SystemExit(f"missing file {p}")
        return p

    def csv(self, task, name, cols=()):
        df = pd.read_csv(self.path(task, name), encoding="utf-8-sig")
        miss = [c for c in cols if c not in df.columns]
        if miss:
            raise SystemExit(f"{name}: missing columns {miss}; found {list(df.columns)}")
        return df

    def daily(self, mk, base):
        z = np.load(self.path("t33", f"daily_{mk}_{base}.npz"), allow_pickle=False)
        return {k: z[k] for k in z.files}

    def has(self, task, name):
        return self.dirs[task] is not None and os.path.exists(os.path.join(self.dirs[task], name))


FIG1_WINDOW = ("2024-04-01", "2024-06-30")


def fig1_window(I, cfg_de_tft):
    """Miscoverage below and above the interval of the ACI setting with the lowest interval score, German TFT,
    in the window of Fig. 1. Read from the full daily array if present, else from its excerpt
    (written by tools/extract_fig1_window.py). Returns (j, lo, hi) with lo, hi of shape (days, 24)."""
    c = cfg_de_tft
    j = int(c.loc[c[c["family"] == "aci"]["is"].idxmin(), "idx"])
    full = f"daily_DE_{MAIN}.npz"
    if I.has("t33", full):
        arr = I.daily("DE", MAIN)
        days = pd.DatetimeIndex(pd.to_datetime(arr["days"]))
        w = np.where((days >= FIG1_WINDOW[0]) & (days <= FIG1_WINDOW[1]))[0]
        return j, arr["miss_lo"][j][w].astype(bool), arr["miss_hi"][j][w].astype(bool)
    z = np.load(I.path("t33", f"fig1_window_DE_{MAIN}.npz"), allow_pickle=False)
    if int(z["idx"]) != j:
        raise SystemExit(f"fig1 excerpt was cut for setting {int(z['idx'])}, but configs.csv selects {j}")
    return j, z["miss_lo"].astype(bool), z["miss_hi"].astype(bool)


def front_idx(delta, is_):
    """Lower-left frontier: increasing interval score, strictly decreasing |Δ| (as in t32.front)."""
    keep, best = [], np.inf
    for j in np.argsort(is_):
        if np.isfinite(delta[j]) and abs(delta[j]) < best:
            keep.append(int(j))
            best = abs(delta[j])
    return keep


def strip(ax, groups, labels, colors, ylabel):
    """One column of case points per group with a median bar."""
    rng = np.random.default_rng(0)
    for k, (vals, col) in enumerate(zip(groups, colors)):
        v = np.asarray(vals, float)
        v = v[np.isfinite(v)]
        ax.scatter(k + rng.uniform(-0.14, 0.14, len(v)), v, s=9, color=col, alpha=0.85, lw=0, zorder=3)
        if len(v):
            ax.plot([k - 0.28, k + 0.28], [np.median(v)] * 2, color="#222222", lw=1.4, zorder=4)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)


# ------------------------------------------------------------------ Fig. 1
def fig1(I, out):
    """Same design as the v28 figure: one square per miscoverage, coloured by side; bars with value labels."""
    cfg = I.csv("t33", "configs.csv", ["market", "base", "idx", "family", "is"])
    c = cfg[(cfg["market"] == "DE") & (cfg["base"] == MAIN)].sort_values("idx").reset_index(drop=True)
    j, lo, hi = fig1_window(I, c)
    w = np.arange(len(lo))
    perm = np.random.default_rng(0).permutation(len(w))
    fs = I.csv("t33", "family_summary.csv", ["market", "base", "set", "target", "p01_eval_pct", "p11_eval_pct"])
    fs = fs[(fs["base"] == MAIN) & (fs["set"] == "aci") & (fs["target"].astype(str) == "none")]

    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 3.1))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 0.95], wspace=0.28, left=0.07, right=0.99,
                          top=0.92, bottom=0.25)
    for k, (order, ttl) in enumerate(((np.arange(len(w)), "Actual order"), (perm, "Same days, random order"))):
        a = fig.add_subplot(gs[0, k])
        for m, col, lab in ((lo[order], SW["lake_blue"], "Below the interval"),
                            (hi[order], CORAL, "Above the interval")):
            d, h = np.nonzero(m)
            a.scatter(d, h + 1, marker="s", s=6, color=col, lw=0, label=lab)
        a.set_xlim(-1, len(w))
        a.set_xticks([0, 25, 50, 75])
        a.set_ylim(0, 25)
        a.set_yticks([1, 6, 12, 18, 24])
        if k == 1:
            a.set_yticklabels([])
        a.set_xlabel("Day of window")
        a.set_ylabel("Delivery hour" if k == 0 else "")
        a.grid(False)
        title(a, "ab"[k], ttl)
    h_, l_ = a.get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=2, bbox_to_anchor=(0.36, 0.0), markerscale=1.6)
    a = fig.add_subplot(gs[0, 2])
    mk = [m for m in ("DE", "ES", "FR") if m in set(fs["market"])]
    x = np.arange(len(mk))
    p01 = [float(fs[fs["market"] == m]["p01_eval_pct"].iloc[0]) for m in mk]
    p11 = [float(fs[fs["market"] == m]["p11_eval_pct"].iloc[0]) for m in mk]
    a.bar(x - 0.19, p01, 0.36, color=SW["cloud_blue"], label="After coverage")
    b = a.bar(x + 0.19, p11, 0.36, color=SW["deep_sea"], label="After miscoverage")
    for r, v in zip(b, p11):
        a.text(r.get_x() + r.get_width() / 2, v + 0.4, f"{v:.0f}", ha="center", va="bottom", fontsize=FONT_PT - 1)
    a.axhline(10, color=REF, ls="--", lw=0.8)
    a.set_xticks(x)
    a.set_xticklabels(mk)
    a.set_ylabel("Miscoverage probability (%)")
    a.set_ylim(0, max(p11) * 1.45)
    a.legend(loc="upper left")
    a.grid(axis="x", visible=False)
    title(a, "c", "Tuned ACI, TFT")
    save(fig, out, "Figure_1")


# ------------------------------------------------------------------ Fig. 2 (schematic)
def _sim_threshold(scores, step, lag=0.0, alpha=0.1, c0=1.0):
    c, prev, out, miss = c0, False, [], []
    for s in scores:
        thr = c + (lag if prev else 0.0)
        m = s > thr
        out.append(thr)
        miss.append(m)
        c += step * ((1.0 if m else 0.0) - alpha / 2)
        prev = m
    return np.array(out), np.array(miss)


def _scores():
    rng = np.random.default_rng(3)
    s = 0.72 + 0.08 * rng.standard_normal(20)
    s[4:6] = [1.45, 1.40]          # two-day bias on days 5-6
    s[13] = 1.35                   # isolated miscoverage on day 14
    return np.clip(s, 0.35, None)


def _box(ax, xy, w, h, text, fc, ec="#555555", fs=None):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.01,rounding_size=0.02", fc=fc, ec=ec, lw=0.7,
                                clip_on=False))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fs or FONT_PT - 1,
            color=SW["navy"])


def _arrow(ax, p, q, col="#444444", ls="-", rad=0.0):
    ax.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=col, lw=0.9, ls=ls,
                                          connectionstyle=f"arc3,rad={rad}"))


def fig2(I, out):
    """Same design as the v28 figure: the calibration pipeline with its feedback loop, then schematic thresholds."""
    s = _scores()
    d = np.arange(1, 21)
    small, m_small = _sim_threshold(s, 0.08)
    large, m_large = _sim_threshold(s, 0.9)
    lagt, m_lag = _sim_threshold(s, 0.08, lag=0.55)
    PINK = "#FCE8E6"
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 3.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], hspace=0.30, wspace=0.10, left=0.07, right=0.99,
                          top=0.94, bottom=0.10)
    for k in range(2):
        a = fig.add_subplot(gs[0, k])
        a.set_xlim(0, 1)
        a.set_ylim(0, 1)
        a.axis("off")
        xs = (0.00, 0.255, 0.51, 0.765)
        for x0, txt in zip(xs, ("Base\nquantiles", "Scaled\nscore $R_{t,h}$", "Threshold\n$c_{t,h}$",
                                "Interval\n$[L_{t,h},U_{t,h}]$")):
            _box(a, (x0, 0.66), 0.225, 0.26, txt, PINK)
        for x0 in xs[:3]:
            _arrow(a, (x0 + 0.225, 0.79), (x0 + 0.255, 0.79))
        _box(a, (0.455, 0.30), 0.33, 0.17, "$\\theta_{hour,h}$, step $\\gamma_{hour}$", SW["cloud_blue"], ec=SW["lake_blue"])
        _arrow(a, (0.62, 0.47), (0.62, 0.66))
        _arrow(a, (0.90, 0.66), (0.785, 0.40), ls="--", rad=-0.35)
        a.text(0.875, 0.33, "error $e_{t,h}$", fontsize=FONT_PT - 1, color="#555555")
        if k == 0:
            a.text(0.0, 0.10, "track the price level\n+ correct the latest miscoverage", fontsize=FONT_PT - 1,
                   style="italic", color="#555555")
            title(a, "a", "One step size, two tasks")
        else:
            _box(a, (0.00, -0.02), 0.44, 0.26, "previous-day miscoverage\n"
                 "$\\theta_{same}, \\theta_{opp}$, step $\\gamma_{lag}$", SW["lavender"], ec=LAVENDER_LINE,
                 fs=FONT_PT - 1.5)
            _arrow(a, (0.25, 0.24), (0.53, 0.66), col=LAVENDER_LINE, rad=-0.15)
            title(a, "b", "The lag term separates them")
    for k in range(2):
        a = fig.add_subplot(gs[1, k])
        base = 0.45
        if k == 0:
            a.step(d, small, where="mid", color=SW["lake_blue"], ls="--", lw=1.2, label="small step")
            a.step(d, large, where="mid", color=SW["deep_sea"], lw=1.3, label="large step")
            for th, mm, col in ((small, m_small, SW["lake_blue"]), (large, m_large, SW["deep_sea"])):
                a.scatter(d[mm], th[mm] + 0.12, marker="x", color=col, s=22, lw=1.2, zorder=3)
            cov = ~m_small
            a.annotate("small step: repeated miscoverage", (7.5, small[7] + 0.02), (9.5, base + 0.18),
                       fontsize=FONT_PT - 1.5, color="#555555", arrowprops=dict(arrowstyle="-", color=GREY, lw=0.6))
            a.annotate("large step: stays wide", (17.5, large[17]), (13.0, large.max() + 0.25),
                       fontsize=FONT_PT - 1.5, color="#555555", arrowprops=dict(arrowstyle="-", color=GREY, lw=0.6))
            a.set_ylabel("Threshold (schematic)")
        else:
            a.step(d, lagt, where="mid", color=LAVENDER_LINE, lw=1.4, label="small step + lag term")
            a.scatter(d[m_lag], lagt[m_lag] + 0.12, marker="x", color=LAVENDER_LINE, s=22, lw=1.2, zorder=3,
                      label="miscoverage")
            cov = ~m_lag
            a.annotate("one-day widening after miscoverage", (15, lagt[14]), (9.0, lagt.max() + 0.25),
                       fontsize=FONT_PT - 1.5, color="#555555", arrowprops=dict(arrowstyle="-", color=GREY, lw=0.6))
        a.scatter(d[cov], np.full(cov.sum(), base), marker="o", color=GREY, s=7, zorder=3, label="coverage")
        a.set_xlabel("Day")
        a.set_xticks([1, 5, 10, 15, 20])
        a.set_yticks([])
        a.set_ylim(base - 0.1, max(large.max(), lagt.max()) + 0.6)
        a.legend(loc="upper left", ncol=3 if k else 2, fontsize=FONT_PT - 1.5, handlelength=1.6)
    save(fig, out, "Figure_2")


# ------------------------------------------------------------------ Fig. 3
def fig3(I, out):
    """Same design as the v28 figure: points coloured by market, families separated, direct line labels."""
    tr = I.csv("t34", "transmission.csv", ["market", "base", "method", "delta_pp"])
    pe = I.csv("t34", "periods.csv", ["market", "base", "method", "period", "delta_pp"])
    fs = I.csv("t33", "family_summary.csv", ["market", "base", "set", "target", "delta_eval_crossfit_pp"])
    fs = fs[fs["target"].astype(str) == "none"]
    cols = [("raw_qr", "Raw"), ("rolling_cqr", "Rolling\nCQR"), ("aci", "ACI"), ("agaci", "AgACI"),
            ("cpid_default", "CPI\ndefault"), ("cpid_tuned", "CPI\ntuned"), ("hour_only", "Basic\nOQT")]
    data = [tr[tr["method"] == m][["market", "delta_pp"]] for m, _ in cols]
    labels = [l for _, l in cols]
    for fam, lab in (("aci", "ACI\nfam.*"), ("cpid", "CPI\nfam.*")):
        z = fs[fs["set"] == fam][["market", "delta_eval_crossfit_pp"]].rename(columns={"delta_eval_crossfit_pp": "delta_pp"})
        data.append(z)
        labels.append(lab)
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 3.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.1, 1], wspace=0.28, left=0.08, right=0.99, top=0.91, bottom=0.27)
    a1, a2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    rng = np.random.default_rng(0)
    for k, z in enumerate(data):
        for mk, st in MARKET.items():
            v = z[z["market"] == mk]["delta_pp"].to_numpy()
            a1.scatter(k + rng.uniform(-0.18, 0.18, len(v)), v, s=14, color=st["c"], edgecolor="white", lw=0.4,
                       zorder=3, label=st["label"] if k == 0 else None)
        a1.plot([k - 0.3, k + 0.3], [z["delta_pp"].median()] * 2, color="#333333", lw=1.4, zorder=4,
                label="Median of 14 cases" if k == 0 else None)
    a1.axvline(6.5, color="#CCCCCC", lw=0.8)
    a1.text(8.0, 2.0, "*tuned by the\ninterval score", ha="center", fontsize=FONT_PT - 1.5, color=GREY)
    a1.axhline(0, color=REF, lw=0.6)
    a1.set_xticks(range(len(labels)))
    a1.set_xticklabels(labels, fontsize=FONT_PT - 1)
    a1.set_ylabel("Persistence Δ (pp)")
    a1.grid(axis="x", visible=False)
    title(a1, "a", "Benchmarks in the 14 cases")
    w = pe[(pe["method"] == "aci") & pe["period"].isin(["P1", "P2"])].pivot_table(
        index=["market", "base"], columns="period", values="delta_pp").reset_index()
    for mk, st in MARKET.items():
        z = w[w["market"] == mk]
        a2.scatter(z["P1"], z["P2"], s=16, color=st["c"], edgecolor="white", lw=0.4, zorder=3)
    hi = 20.0 if np.nanmax(w[["P1", "P2"]].to_numpy()) <= 20 else float(np.nanmax(w[["P1", "P2"]].to_numpy())) * 1.05
    xx = np.array([0, hi])
    a2.plot(xx, xx, ls="--", color=REF, lw=0.8)
    a2.plot(xx, 0.5 * xx, ls=":", color="#BBBBBB", lw=0.9)
    a2.axhline(2, color="#BBBBBB", lw=0.8)
    a2.text(hi * 0.97, hi * 0.88, "equal", ha="right", fontsize=FONT_PT - 1, color=GREY)
    a2.text(hi * 0.97, hi * 0.43, "half", ha="right", fontsize=FONT_PT - 1, color=GREY)
    a2.set_xlim(0, hi)
    a2.set_ylim(0, hi)
    a2.set_xticks(np.arange(0, hi + 0.1, 5))
    a2.set_yticks(np.arange(0, hi + 0.1, 5))
    a2.set_xlabel("Δ in 2021–2022 (pp)")
    a2.set_ylabel("Δ in 2023–2025 (pp)")
    title(a2, "b", "ACI, by period")
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.45, 0.0))
    save(fig, out, "Figure_3")


# ------------------------------------------------------------------ Fig. 4
def fig4(I, out):
    """Same design as the v28 figure: TFT and MLP keep one colour each across panels (b) and (c)."""
    tr = I.csv("t34", "transmission.csv", ["market", "base", "method", "delta_pp", "delta_raw_pp"])
    pa = I.csv("t34", "transmission_paths.csv", ["market", "base", "path", "step", "delta_pp"])
    cfg = I.csv("t33", "configs.csv", ["market", "base", "family", "gamma_hour", "is"])
    fig, ax = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 2.5), gridspec_kw={"wspace": 0.52})
    a = ax[0]
    for m, lab, mk_, col in (("aci", "ACI", "s", SW["deep_sea"]), ("hour_only", "Basic OQT", "o", SW["lake_blue"])):
        z = tr[tr["method"] == m]
        a.scatter(z["delta_raw_pp"], z["delta_pp"], s=14, marker=mk_, color=col, edgecolor="white", lw=0.3,
                  label=lab, zorder=3)
    hi = max(22.0, float(np.nanmax(tr[tr["method"].isin(["aci", "hour_only"])][["delta_raw_pp", "delta_pp"]].to_numpy())) * 1.05)
    a.plot([0, hi], [0, hi], ls="--", color=REF, lw=0.8)
    a.set_xlim(0, hi)
    a.set_ylim(0, hi)
    a.set_xticks(np.arange(0, hi + 0.1, 5))
    a.set_yticks(np.arange(0, hi + 0.1, 5))
    a.set_xlabel("Δ of raw base quantiles (pp)")
    a.set_ylabel("Δ after calibration (pp)")
    a.legend(loc="upper left")
    title(a, "a", "Inheritance")
    ticks = [0.01, 0.03, 0.1, 0.3, 1]
    for base, lab, col in ((MAIN, "TFT", SW["deep_sea"]), ("mlp_full", "MLP", CORAL)):
        p = pa[(pa["market"] == "DE") & (pa["base"] == base) & (pa["path"] == "hour_fine")].sort_values("step")
        q = cfg[(cfg["market"] == "DE") & (cfg["base"] == base) & (cfg["family"] == "hour_fine")].sort_values("gamma_hour")
        rel = 100 * (q["is"].to_numpy() / q["is"].min() - 1)
        k = int(np.argmin(q["is"].to_numpy()))
        g_opt = q["gamma_hour"].to_numpy()[k]
        kk = int(np.argmin(np.abs(p["step"].to_numpy() - g_opt)))
        ax[1].plot(p["step"], p["delta_pp"], "-o", ms=3, color=col, label=lab)
        ax[1].scatter(p["step"].to_numpy()[kk], p["delta_pp"].to_numpy()[kk], s=70, facecolor="none", edgecolor=col,
                      lw=1.3, zorder=4)
        ax[2].plot(q["gamma_hour"], rel, "-o", ms=3, color=col)
        ax[2].scatter(g_opt, rel[k], s=70, facecolor="none", edgecolor=col, lw=1.3, zorder=4)
    ax[1].scatter([], [], s=70, facecolor="none", edgecolor="#555555", lw=1.3, label="lowest score")
    ax[1].axhline(0, color=REF, lw=0.6)
    ax[1].legend(loc="lower left")
    ax[2].axhspan(0, 1, color=SW["cloud_blue"], alpha=0.7, lw=0)
    ax[2].set_ylim(bottom=-0.5)
    for a, lab, letter, ttl in ((ax[1], "Persistence Δ (pp)", "b", "Basic OQT, Germany"),
                                (ax[2], "Interval score above minimum (%)", "c", "Interval score on the path")):
        a.set_xscale("log")
        a.set_xticks(ticks)
        a.set_xticklabels([f"{t:g}" for t in ticks])
        a.minorticks_off()
        a.set_xlabel("Hour step $\\gamma_{hour}$")
        a.set_ylabel(lab)
        title(a, letter, ttl)
    save(fig, out, "Figure_4")


# ------------------------------------------------------------------ Fig. 5
def _markers(I):
    fm = I.csv("t36", "forward_metrics.csv", ["info_set", "market", "base", "set", "rule", "sel_window", "delta_pp", "is"])
    return fm[(fm["info_set"] == "snapshot") & (fm["sel_window"] == "expanding")]


RULE5 = {("U0", "R_IS"): ("Score-based", "s", SW["deep_sea"], 30),
         ("U0", "R_COV"): ("Coverage-based", "^", CORAL, 30),
         ("U0", "R_B3"): ("Constrained", "D", SW["lake_blue"], 28),
         ("lag1", "R_IS"): ("Lag term, score-based", "*", LAVENDER_LINE, 110)}


def fig5(I, out):
    """Same design as the v28 figure: common axes, one shared x label, legend below."""
    cfg = I.csv("t33", "configs.csv", ["market", "base", "family", "in_u0", "is", "delta_pp"])
    fm = _markers(I)
    fig, ax = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 2.6), sharey=True,
                           gridspec_kw={"wspace": 0.12, "left": 0.08, "right": 0.99, "top": 0.91, "bottom": 0.36})
    for a, mk in zip(ax, ("DE", "ES", "FR")):
        x = cfg[(cfg["market"] == mk) & (cfg["base"] == MAIN)]
        pool = x[x["in_u0"].astype(bool)]
        ref = pool["is"].min()
        xs, ys = 100 * (pool["is"].to_numpy() / ref - 1), pool["delta_pp"].to_numpy()
        a.scatter(xs, ys, s=5, color="#C8C8C8", lw=0, label="Settings in the pool")
        fr = sorted(front_idx(ys, pool["is"].to_numpy()), key=lambda j: xs[j])
        a.plot(xs[fr], ys[fr], color="#7A7A7A", lw=1.1, label="Frontier of the pool")
        lag = x[x["family"] == "lag1"]
        a.scatter(100 * (lag["is"] / ref - 1), lag["delta_pp"], s=6, color=SW["lavender"], lw=0, label="Lag-term settings")
        z = fm[(fm["market"] == mk) & (fm["base"] == MAIN)]
        for (st, rule), (lab, m, col, sz) in RULE5.items():
            r = z[(z["set"] == st) & (z["rule"] == rule)]
            if len(r):
                a.scatter(100 * (float(r["is"].iloc[0]) / ref - 1), float(r["delta_pp"].iloc[0]), marker=m, s=sz,
                          color=col, edgecolor="white", lw=0.5, zorder=5, label=lab)
        a.axhline(4, color=REF, ls="--", lw=0.7)
        a.axhline(0, color="#BBBBBB", lw=0.6)
        a.set_xlim(-1, 20)
        a.set_ylim(-4, 14)
        a.set_yticks([-4, 0, 4, 8, 12])
        a.set_title(f"{MARKET[mk]['label']}, TFT", loc="left", fontsize=FONT_PT + 0.3)
    ax[0].set_ylabel("Persistence Δ (pp)")
    fig.text(0.53, 0.22, "Interval score above the best setting in the pool (%)", ha="center")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.53, 0.0), fontsize=FONT_PT - 1)
    save(fig, out, "Figure_5")


# ------------------------------------------------------------------ Fig. 6
def fig6(I, out):
    """Same design as the v28 figure: horizontal labels and a labelled random-order line in each panel."""
    mr = I.csv("t37", "multiday_risk.csv", ["market", "base", "sequence", "repeat_rate_excess_pp",
                                             "share_misses_in_runs_ge3", "share_runs_ge3_shuffled"])
    seqs = [s for s in ("aci_frozen", "U0:R_IS", "U0:R_B3", "lag1:R_IS") if s in set(mr["sequence"])]
    lab6 = {"aci_frozen": "ACI,\ndefault", "U0:R_IS": "Score-\nbased", "U0:R_B3": "Con-\nstrained", "lag1:R_IS": "Lag term"}
    col6 = {"aci_frozen": SW["deep_sea"], "U0:R_IS": SW["deep_sea"], "U0:R_B3": SW["sea_blue"], "lag1:R_IS": LAVENDER_LINE}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.5), gridspec_kw={"wspace": 0.32})
    rng = np.random.default_rng(0)
    rand = 100 * mr[mr["sequence"] == "U0:R_IS"]["share_runs_ge3_shuffled"].median()
    for a, col, scale, ylab, ref_y in ((a1, "repeat_rate_excess_pp", 1, "Excess over random order (pp)", 0.0),
                                       (a2, "share_misses_in_runs_ge3", 100, "Miscoverage in runs of ≥ 3 days (%)", rand)):
        for k, sname in enumerate(seqs):
            v = scale * mr[mr["sequence"] == sname][col].to_numpy()
            a.scatter(k + rng.uniform(-0.15, 0.15, len(v)), v, s=14, color=col6[sname], edgecolor="white", lw=0.4,
                      alpha=0.9, zorder=3)
            a.plot([k - 0.28, k + 0.28], [np.median(v)] * 2, color="#333333", lw=1.4, zorder=4)
        a.axhline(ref_y, color=REF, ls="--", lw=0.8)
        a.text(-0.45, ref_y, "random order", va="bottom", fontsize=FONT_PT - 1.5, color=GREY)
        a.set_xticks(range(len(seqs)))
        a.set_xticklabels([lab6[s] for s in seqs])
        a.set_xlim(-0.5, len(seqs) - 0.5)
        a.set_ylabel(ylab)
        a.grid(axis="x", visible=False)
    title(a1, "a", "Same hour, twice within a week")
    title(a2, "b", "Runs of miscoverage")
    save(fig, out, "Figure_6")


# ------------------------------------------------------------------ Fig. B2
def figB2(I, out):
    """Same layout as the v28 figure (six columns, common axes, legend in the free panels); clearer colours."""
    cfg = I.csv("t33", "configs.csv", ["market", "base", "family", "in_u0", "is", "delta_pp"])
    combos = list(dict.fromkeys(zip(cfg["market"], cfg["base"])))
    nc = 6
    nr = int(np.ceil(len(combos) / nc))
    fig, ax = plt.subplots(nr, nc, figsize=(TEXT_WIDTH_IN * 1.15, 2.0 * nr), squeeze=False,
                           gridspec_kw={"wspace": 0.38, "hspace": 0.38})
    for k, (mk, base) in enumerate(combos):
        a = ax[k // nc, k % nc]
        x = cfg[(cfg["market"] == mk) & (cfg["base"] == base)]
        ref = x[x["in_u0"].astype(bool)]["is"].min()
        for f in POOL_FAMILIES:
            z = x[x["family"] == f]
            if not len(z):
                continue
            xx, yy = 100 * (z["is"].to_numpy() / ref - 1), z["delta_pp"].to_numpy()
            if f == "agaci":
                a.scatter(xx, yy, marker="^", s=14, color=FAMILY_COLOR[f], zorder=3, label=FAMILY_LABEL[f])
                continue
            a.scatter(xx, yy, s=3, color=FAMILY_COLOR[f], alpha=0.35, lw=0)
            fr = sorted(front_idx(yy, z["is"].to_numpy()), key=lambda j: xx[j])
            a.plot(xx[fr], yy[fr], "-", color=FAMILY_COLOR[f], lw=0.9, label=FAMILY_LABEL[f])
        z = x[x["family"] == "lag1"]
        a.scatter(100 * (z["is"] / ref - 1), z["delta_pp"], s=5, color=FAMILY_COLOR["lag1"], lw=0,
                  label=FAMILY_LABEL["lag1"])
        a.axhline(4, color=REF, ls="--", lw=0.6)
        a.axhline(0, color="#BBBBBB", lw=0.5)
        a.set_xlim(-1, 25)
        a.set_title(f"{mk}, {BASE_LABEL.get(base, base)}", loc="left", fontsize=FONT_PT - 1)
        a.tick_params(labelsize=FONT_PT - 1.5)
        if k % nc == 0:
            a.set_ylabel("Δ (pp)")
        if k >= len(combos) - nc:
            a.set_xlabel("Interval score\nabove best (%)", fontsize=FONT_PT - 1.5)
    for k in range(len(combos), nr * nc):
        ax[k // nc, k % nc].axis("off")
    h, l = ax[0, 0].get_legend_handles_labels()
    free = ax[nr - 1, len(combos) % nc] if len(combos) % nc else ax[nr - 1, nc - 1]
    free.legend(h, l, loc="center left", ncol=2, fontsize=FONT_PT - 1, bbox_to_anchor=(0.0, 0.5))
    save(fig, out, "Figure_B2")


# ------------------------------------------------------------------ graphical abstract
def graphical_abstract(I, out):
    tr = I.csv("t34", "transmission.csv", ["market", "base", "method", "delta_pp"])
    fm = _markers(I)
    W, H = 13 / 2.54, 5.6 / 2.54
    fig = plt.figure(figsize=(W, H))
    s = _scores()
    small, m_small = _sim_threshold(s, 0.08)
    lagt, m_lag = _sim_threshold(s, 0.08, lag=0.55)
    d = np.arange(1, 21)
    a0 = fig.add_axes([0.06, 0.18, 0.38, 0.62])
    a0.plot(d, s, color=GREY, lw=0.6, label="Score")
    a0.step(d, small, where="mid", color=SW["deep_sea"], lw=1.2, label="One step size")
    a0.step(d, lagt, where="mid", color=LAVENDER_LINE, lw=1.4, label="With lag term")
    a0.scatter(d[m_small], s[m_small], marker="x", color="#222222", s=18, lw=1.0, zorder=3,
               label="Miscoverage, one step")
    a0.set_yticks([])
    a0.set_xlabel("Day")
    a0.set_ylim(0.3, 2.75)
    a0.legend(loc="upper center", fontsize=6.5, ncol=2, columnspacing=1.0, handlelength=1.5)
    a0.set_title("Miscoverage repeats in the same hour", fontsize=8.5, loc="left")
    a1 = fig.add_axes([0.56, 0.18, 0.42, 0.62])
    bars = [("ACI\n(default)", lambda mk: float(tr[(tr["market"] == mk) & (tr["base"] == MAIN) & (tr["method"] == "aci")]["delta_pp"].iloc[0])),
            ("Score-\nbased", lambda mk: _fm(fm, mk, "U0", "R_IS")),
            ("Con-\nstrained", lambda mk: _fm(fm, mk, "U0", "R_B3")),
            ("Lag\nterm", lambda mk: _fm(fm, mk, "lag1", "R_IS"))]
    x = np.arange(len(bars))
    bw = 0.26
    for i, mk in enumerate(("DE", "ES", "FR")):
        a1.bar(x + (i - 1) * bw, [f(mk) for _, f in bars], bw, color=MARKET[mk]["c"], label=MARKET[mk]["label"])
    a1.set_xticks(x)
    a1.set_xticklabels([b for b, _ in bars], fontsize=7)
    a1.axhline(0, color=REF, lw=0.6)
    a1.set_ylabel("Δ (pp)", fontsize=8)
    top = np.nanmax([f(mk) for mk in ("DE", "ES", "FR") for _, f in bars])
    a1.set_ylim(top=top * 1.15)
    a1.legend(fontsize=7, ncol=1, loc="upper right")
    a1.set_title("Persistence on the TFT, 2021–2025", fontsize=8.5, loc="left")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "Graphical_abstract.pdf"))
    fig.savefig(os.path.join(out, "Graphical_abstract.png"), dpi=300)
    plt.close(fig)
    print("written:", os.path.join(out, "Graphical_abstract.pdf / .png"), f"({round(W * 300)} px wide)")


def _fm(fm, mk, st, rule):
    r = fm[(fm["market"] == mk) & (fm["base"] == MAIN) & (fm["set"] == st) & (fm["rule"] == rule)]
    return float(r["delta_pp"].iloc[0]) if len(r) else np.nan


# ------------------------------------------------------------------ main
FIGS = {"1": fig1, "2": fig2, "3": fig3, "4": fig4, "5": fig5, "6": fig6, "B2": figB2, "GA": graphical_abstract}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--figs", nargs="*", default=list(FIGS))
    ap.add_argument("--check", action="store_true")
    for k in Inputs.TASKS:
        ap.add_argument(f"--{k}", help=f"output folder of {Inputs.TASKS[k]} (default: latest)")
    a = ap.parse_args()
    I = Inputs(a.root, {k: getattr(a, k) for k in Inputs.TASKS})
    if a.check:
        for k, d in I.dirs.items():
            print(f"{Inputs.TASKS[k]:24s} -> {d}")
            if d:
                for f in sorted(os.listdir(d)):
                    if f.endswith(".csv"):
                        cols = list(pd.read_csv(os.path.join(d, f), nrows=1, encoding="utf-8-sig").columns)
                        print(f"     {f}: {cols}")
        return
    for f in a.figs:
        FIGS[f](I, a.out)


if __name__ == "__main__":
    main()
