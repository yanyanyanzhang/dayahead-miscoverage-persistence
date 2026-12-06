"""Data figures of the manuscript (v19 numbering), unified style.

    Fig. 2  test period: prices and high-volatility share      <- exp1.load_data           (run from project root)
    Fig. 4  persistence by lag, and by side               <- fig_lags.csv, fig_lag1_sides.csv
    Fig. 5  90-day rolling coverage, Germany, TFT               <- t25 output fig3_data.csv.gz
    Fig. 6  hour step: tuning criterion, test IS, test Δ        <- fig_tuning.csv
    Fig. 7  persistence–interval score frontiers                <- t32 pareto_configs.csv + t29 metrics_all_bases.csv
    Fig. 8  cross-fitted cost differences                       <- cost-difference CSV (see FIG8_COLUMNS)
    Fig. B1 signed state coverage, ACI and rolling CQR, 14 cases <- t24 signed_state_by_base.csv    (--b12)
    Fig. B2 signed state coverage, all calibrators on the TFT  <- t29 signed_state_all.csv         (--b12)

Usage (run from the project root, next to exp1.py)
    python make_data_figures.py --demo        # synthetic data, checks the layout only
    python make_data_figures.py --find        # lists the result files the script would use
    python make_data_figures.py               # all six figures from the latest task outputs
    python make_data_figures.py --figs 4 7    # only some figures
Inputs are found automatically in data/meta/runs/posthoc/<task>_*_posthoc (latest run of each task):
    t29_v12_checks       lag_tail_delta.csv (Fig. 4), gain_curve.csv (Fig. 6a), metrics_all_bases.csv (Fig. 7)
    t32_pareto_frontier  pareto_configs.csv (Figs. 6b-c, 7), pareto_comparisons.csv (Fig. 8, fallback)
    t25_v11_figures      fig3_data.csv.gz (Fig. 5)
Any file can be overridden, e.g. --fig8 path/to/crossfit_bootstrap.csv

Output: figN_*.pdf (vector, for the journal) and figN_*.png (600 dpi, for the Word draft) in --out.
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import figstyle as S

S.setup()
MARKETS = ("DE", "ES", "FR")
BASE_LABEL = {"lear_qra": "LEAR-QRA", "ddnn_jsu": "DDNN", "tft_full": "TFT", "tft_sg": "TFT, ablation",
              "tcn_full": "TCN", "mlp_full": "MLP"}
BASE_ORDER = ["LEAR-QRA", "DDNN", "TFT", "TFT, ablation", "TCN", "MLP"]
GROUP_KEY = {"全样本": "All slots", "高波动": "High volatility"}


def blabel(b):
    return BASE_LABEL.get(str(b), str(b))


def need(df, cols, name):
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise SystemExit(f"{name}: missing columns {miss}; found {list(df.columns)}")


# ======================================================================== Fig. 2
def fig2(out, demo=False):
    """Top: 7-day average of daily mean prices. Bottom: monthly share of German slots in the
    high-volatility group (the only group the text refers to; all five shares are in Table 2)."""
    if demo:
        days = pd.date_range("2021-07-01", "2025-09-30")
        rng = np.random.default_rng(1)
        px = {mk: pd.Series(100 + 80 * np.sin(np.arange(len(days)) / 90) + rng.normal(0, 25, len(days)), index=days)
              for mk in MARKETS}
        hv = pd.Series(np.clip(rng.normal(25, 25, len(days)), 0, 100), index=days)
    else:
        import exp1 as E1
        px = {}
        for mk in MARKETS:
            D = E1.load_data(mk)
            days = pd.DatetimeIndex(D["days"])
            px[mk] = pd.Series(np.nanmean(np.where(D["G"]["全样本"], D["y"], np.nan), axis=1), index=days)
            if mk == "DE":
                G = D["G"]
                hv = pd.Series(100 * G["高波动"].sum(axis=1) / np.maximum(G["全样本"].sum(axis=1), 1), index=days)
    t0, t1 = "2021-07-01", "2025-09-30"
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(S.TEXT_WIDTH_IN, 3.9), sharex=True,
                                 gridspec_kw={"height_ratios": [1.6, 1]})
    a1.axvspan(pd.Timestamp("2022-06-15"), pd.Timestamp("2023-12-31"), color=S.SHADE, alpha=0.55, lw=0)
    for mk in MARKETS:
        s = px[mk].loc[t0:t1].rolling(7, min_periods=1).mean()
        st = S.MARKET[mk]
        a1.plot(s.index, s.values, color=st["c"], ls=st["ls"], lw=1.0, label=st["label"])
    a1.axhline(0, color=S.REF, lw=0.6)
    pk = max(MARKETS, key=lambda mk: px[mk].loc[t0:t1].rolling(7, min_periods=1).mean().max())
    sp = px[pk].loc[t0:t1].rolling(7, min_periods=1).mean()
    a1.annotate("gas crisis", xy=(sp.idxmax(), sp.max()), xytext=(25, -6), textcoords="offset points",
                fontsize=6.6, color="#555555", arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6))
    a1.set_ylabel("Daily mean price,\n7-day average (€/MWh)")
    from matplotlib.patches import Patch
    h, l = a1.get_legend_handles_labels()
    h.append(Patch(color=S.SHADE, alpha=0.55)); l.append("Iberian gas-price cap (ES)")
    a1.legend(h, l, ncol=4, loc="lower right", bbox_to_anchor=(1.0, 1.0), columnspacing=1.2, handlelength=1.8)
    S.panel_label(a1, "a", x=-0.09)
    mon = hv.loc[t0:t1].resample("MS").mean()
    a2.bar(mon.index, mon.values, width=25, color=S.MARKET["DE"]["c"], alpha=0.85, lw=0)
    a2.set_ylabel("High-volatility\nshare, DE (%)")
    a2.set_ylim(0, 100)
    S.panel_label(a2, "b", x=-0.09)
    S.save(fig, os.path.join(out, "fig2_test_period"))
    plt.close(fig)


# ======================================================================== Fig. 4
FIG4_METHODS = ("aci", "agaci", "hour", "shared", "shared_state")


def fig4(out, lags, sides):
    """lags : market, method, lag, delta_pp[, lo, hi]   (method in figstyle keys or project keys)
       sides: market, side ('below'|'above'), delta_pp"""
    need(lags, ["market", "method", "lag", "delta_pp"], "fig_lags.csv")
    need(sides, ["market", "side", "delta_pp"], "fig_lag1_sides.csv")
    lags = lags.assign(key=lags["method"].map(lambda k: S.CODE2KEY.get(k, k)))
    fig = plt.figure(figsize=(S.TEXT_WIDTH_IN, 2.35))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.95], wspace=0.32)
    axs = [fig.add_subplot(gs[0, i]) for i in range(4)]
    for i, mk in enumerate(MARKETS):
        a = axs[i]
        for key in FIG4_METHODS:
            d = lags[(lags["market"] == mk) & (lags["key"] == key)].sort_values("lag")
            if d.empty:
                continue
            st = S.METHOD[key]
            if key in ("aci", "shared_state") and {"lo", "hi"} <= set(d.columns) and d["lo"].notna().any():
                a.fill_between(d["lag"], d["lo"], d["hi"], color=st["c"], alpha=0.12, lw=0)
            a.plot(d["lag"], d["delta_pp"], color=st["c"], ls=st["ls"], marker=st["m"], ms=4.2, lw=1.2,
                   mfc="white" if key in ("agaci", "hour") else st["c"], mew=1.0, label=st["label"])
        a.axhline(0, color=S.REF, lw=0.8)
        S.title(a, "abc"[i], S.MARKET[mk]["label"])
        a.set_xticks(range(1, 8)); a.set_xlabel("Lag $k$ (days)")
        if i == 0:
            a.set_ylabel("Persistence $\\Delta_k$ (pp)")
        else:
            a.sharey(axs[0]); a.tick_params(labelleft=False)
    a = axs[3]
    x = np.arange(len(MARKETS))
    for j, (side, lab) in enumerate((("below", "below lower bound"), ("above", "above upper bound"))):
        v = [float(sides[(sides["market"] == mk) & (sides["side"] == side)]["delta_pp"].iloc[0]) for mk in MARKETS]
        b = a.bar(x + (j - 0.5) * 0.36, v, width=0.36, color=S.SIDE[side], edgecolor="#555555", lw=0.5, label=lab)
        a.bar_label(b, fmt="%.1f", fontsize=6.8, padding=1.5)
    a.set_xticks(x, MARKETS); S.title(a, "d", "ACI, lag 1 (pp)")
    a.set_ylim(0, a.get_ylim()[1] * 1.35)
    a.legend(loc="upper left", fontsize=6.5, handlelength=1.0)
    a.grid(axis="x", visible=False)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.42, -0.07))
    S.save(fig, os.path.join(out, "fig4_lags"))
    plt.close(fig)


# ======================================================================== Fig. 5
FIG5_PREF = ("aci", "hour", "shared", "state", "mgoqt")


def fig5(out, roll, market="DE", groups=("全样本", "高波动"), n_min=30, report_thresholds=(30, 60)):
    """roll: t25 fig3_data.csv.gz with market, group, method, window_end, coverage[, n_slots].
    Plots the methods present among ACI, hour-only, shared intercept, state terms (main[G_D]);
    falls back to MG-OQT only if state terms are absent. Prints the minimum rolling coverage of each
    method and group so that the numbers quoted in Sections 6.1 and 6.3 can be checked."""
    need(roll, ["market", "group", "method", "window_end", "coverage"], "fig3_data.csv.gz")
    r = roll[roll["market"] == market].copy()
    r["key"] = r["method"].map(lambda k: S.CODE2KEY.get(k, k))
    r["window_end"] = pd.to_datetime(r["window_end"])
    keys = [k for k in FIG5_PREF if k in set(r["key"])]
    if not keys:
        have = roll.groupby("market")["method"].unique().to_dict() if "market" in roll.columns else {}
        raise SystemExit(f"Fig. 5: no rows for market {market} with a plottable method {FIG5_PREF}.\n"
                         f"  The file contains: " + "; ".join(f"{mk}: {sorted(map(str, v))}" for mk, v in have.items()))
    if "n_slots" not in r.columns:
        try:
            import exp1 as E1
            D = E1.load_data(market)
            days = pd.DatetimeIndex(D["days"])
            parts = []
            for g in groups:
                m = np.asarray(D["G"][g], bool) & np.asarray(D["G"]["全样本"], bool)
                n = pd.Series(m.sum(axis=1), index=days).rolling(90, min_periods=1).sum()
                nd = pd.Series(m.any(axis=1).astype(int), index=days).rolling(90, min_periods=1).sum()
                parts.append(pd.DataFrame({"group": g, "window_end": n.index, "n_slots": n.values, "n_days": nd.values}))
            r = r.merge(pd.concat(parts), on=["group", "window_end"], how="left")
            print("  Fig. 5: slot counts per 90-day window computed from exp1.load_data")
        except Exception as e:
            print(f"  Fig. 5: no slot counts ({e}); low-count windows are not shaded")
    if "state" in keys and "mgoqt" in keys:
        keys.remove("mgoqt")
    fig, axs = plt.subplots(len(groups), 1, figsize=(S.TEXT_WIDTH_IN, 1.55 * len(groups) + 0.35), sharex=True)
    lo_all = []
    for i, (a, g) in enumerate(zip(np.atleast_1d(axs), groups)):
        for key in keys:
            d = r[(r["group"] == g) & (r["key"] == key)].sort_values("window_end")
            cov = 100 * d["coverage"].astype(float)
            if "n_slots" in d.columns:
                low = d["n_slots"] < n_min
                cov = cov.where(~low)
                if key == keys[0]:
                    for s0, s1 in _runs(d["window_end"].values, low.values):
                        a.axvspan(s0, s1, color=S.SHADE, alpha=0.6, lw=0)
            st = S.METHOD[key]
            thick = key in ("state", "mgoqt")
            a.plot(d["window_end"], cov, color=st["c"], ls=st["ls"], lw=2.0 if thick else 0.95,
                   zorder=2 if thick else {"hour": 3, "shared": 4, "aci": 5}.get(key, 3), label=st["label"])
            lo_all.append(np.nanmin(cov))
            print(f"  Fig. 5  {market} {GROUP_KEY.get(g, g):16s} {st['label']:18s} min = {np.nanmin(cov):.1f}%  "
                  f"at {d['window_end'].iloc[int(np.nanargmin(cov.values))].date()}")
        a.axhline(90, color="#333333", lw=1.0, zorder=1)
        a.axhline(85, color="#B5B5B5", lw=0.5, ls=":", zorder=1)
        a.text(1.005, 90, "90%", transform=a.get_yaxis_transform(), fontsize=6.5, va="center")
        a.text(1.005, 85, "85%", transform=a.get_yaxis_transform(), fontsize=6.0, va="center", color="#999999")
        a.set_ylabel("Coverage (%)")
        S.title(a, "ab"[i], GROUP_KEY.get(g, g))
    if "n_slots" in r.columns:
        _fig5_threshold_report(r, keys, groups, report_thresholds, market)
    ymin = 5 * np.floor((min(lo_all) - 2) / 5)
    for a in np.atleast_1d(axs):
        a.set_ylim(min(ymin, 80), 100)          # never clip a value the text quotes
    np.atleast_1d(axs)[0].legend(ncol=len(keys), loc="lower left")
    S.save(fig, os.path.join(out, "fig5_rolling" if market == "DE" else f"fig5_rolling_{market}"))
    plt.close(fig)


def _fig5_threshold_report(r, keys, groups, thresholds, market):
    """How the plotted minima change with the slot threshold. For each group, threshold and method:
    the lowest 90-day coverage overall and in spring 2022 (windows ending March - July 2022), with the
    number of slots and of distinct days in that window. The text should quote numbers under the same
    threshold as the figure."""
    rows = []
    for g in groups:
        for thr in thresholds:
            for key in keys:
                d = r[(r["group"] == g) & (r["key"] == key)].sort_values("window_end")
                ok = d[d["n_slots"] >= thr]
                for ep, sel in (("whole test", ok),
                                ("spring 2022", ok[(ok["window_end"] >= "2022-03-01") & (ok["window_end"] <= "2022-07-31")])):
                    if sel.empty:
                        continue
                    j = sel["coverage"].astype(float).idxmin()
                    rows.append({"group": GROUP_KEY.get(g, g), "n_min": thr, "method": S.METHOD[key]["label"],
                                 "episode": ep, "min_cov_%": round(100 * float(sel.loc[j, "coverage"]), 1),
                                 "window_end": sel.loc[j, "window_end"].date(), "n_slots": int(sel.loc[j, "n_slots"]),
                                 "n_days": int(sel.loc[j, "n_days"]) if "n_days" in sel.columns and pd.notna(sel.loc[j, "n_days"]) else None})
            dropped = int((r[(r["group"] == g) & (r["key"] == keys[0])]["n_slots"] < thr).sum())
            print(f"  Fig. 5  {market} {GROUP_KEY.get(g, g)}: {dropped} windows below {thr} slots")
    rep = pd.DataFrame(rows)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(rep.to_string(index=False))
    return rep


def _runs(x, mask):
    out, start = [], None
    for xi, mi in zip(x, mask):
        if mi and start is None:
            start = xi
        if not mi and start is not None:
            out.append((start, xi)); start = None
    if start is not None:
        out.append((start, x[-1]))
    return out


# ======================================================================== Fig. 6
def fig6(out, tun):
    """tun: market, panel ('dev'|'test'), gamma_hour, is_rel_pct, delta_pp (test rows), selected (0/1).
    Thick segments in (c): steps whose test interval score is within 1 % of its minimum."""
    need(tun, ["market", "panel", "gamma_hour", "is_rel_pct", "selected"], "fig_tuning.csv")
    fig, axs = plt.subplots(1, 3, figsize=(S.TEXT_WIDTH_IN, 2.15))
    titles = ("Tuning criterion, 2020", "Test period, TFT", "Test period, TFT")
    ylabs = ("IS above its minimum (%)", "IS above its minimum (%)", "Persistence $\\Delta$ (pp)")
    for mk in MARKETS:
        st = S.MARKET[mk]
        for j, (panel, col) in enumerate((("dev", "is_rel_pct"), ("test", "is_rel_pct"), ("test", "delta_pp"))):
            d = tun[(tun["market"] == mk) & (tun["panel"] == panel)].sort_values("gamma_hour")
            if d.empty:
                continue
            a = axs[j]
            a.plot(d["gamma_hour"], d[col], color=st["c"], ls=st["ls"], marker="o", ms=2.8, lw=1.0, label=st["label"])
            sel = d[d["selected"].astype(bool)]
            a.scatter(sel["gamma_hour"], sel[col], s=42, facecolor="none", edgecolor=st["c"], lw=1.0, zorder=4)
            if j == 2:
                near = d["is_rel_pct"] <= 1.0
                a.plot(d["gamma_hour"].where(near), d[col].where(near), color=st["c"], lw=3.2, alpha=0.45,
                       solid_capstyle="round")
    for j, a in enumerate(axs):
        a.set_xscale("log"); a.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5], ["0.02", "0.05", "0.1", "0.2", "0.5"])
        a.minorticks_off(); a.set_xlabel("Hour step $\\gamma_{hour}$")
        S.title(a, "abc"[j], titles[j]); a.set_ylabel(ylabs[j])
    axs[1].axhspan(0, 1.0, color=S.SHADE, alpha=0.5, lw=0, zorder=0)
    axs[1].axhline(1.0, color=S.REF, lw=0.6, ls=":")
    axs[1].text(1.01, 1.0, "1 %", transform=axs[1].get_yaxis_transform(), fontsize=6.5, color="#555555", va="center")
    axs[2].axhline(0, color=S.REF, lw=0.6)
    axs[0].legend(loc="upper center")
    fig.tight_layout(w_pad=1.0)
    S.save(fig, os.path.join(out, "fig6_tuning"))
    plt.close(fig)


# ======================================================================== Fig. B3 (supplement)
def figB3(out, cfg, t29=None, xcap=25.0):
    """All 14 market-forecaster frontiers, same colours, markers and selected-step circles as Fig. 7.
    Rows grouped by market (three panels per row); common vertical axis; x range per case."""
    need(cfg, ["market", "base", "family", "delta_pp", "is", "on_family_front", "frozen"], "pareto_configs.csv")
    cfg = cfg.assign(label=cfg["base"].map(blabel))
    cases = [(mk, b) for mk in MARKETS for b in BASE_ORDER if ((cfg["market"] == mk) & (cfg["label"] == b)).any()]
    rows = []
    for mk in MARKETS:
        c = [x for x in cases if x[0] == mk]
        rows += [c[i:i + 3] for i in range(0, len(c), 3)]
    nr = len(rows)
    fig, axs = plt.subplots(nr, 3, figsize=(S.TEXT_WIDTH_IN, 1.62 * nr + 0.55), sharey=True, squeeze=False)
    ylo = max(-5.0, np.floor(cfg[cfg["on_family_front"].astype(bool)]["delta_pp"].min()) - 1)
    keep = cfg["on_family_front"].astype(bool) | cfg["frozen"].astype(bool)
    yvals = list(cfg.loc[keep, "delta_pp"])
    if t29 is not None:
        yvals += list(t29.loc[t29["method"].isin(["aci_asym", "agaci"]), "delta_pp"])
    yhi = np.ceil(max(yvals)) + 1                      # never clip a front, a selected setting or ACI/AgACI
    first = True
    for r, row in enumerate(rows):
        for c in range(3):
            a = axs[r, c]
            if c >= len(row):
                a.axis("off"); continue
            mk, lab = row[c]
            outside = []
            x = cfg[(cfg["market"] == mk) & (cfg["label"] == lab)]
            ref = x["is"].min()
            fx_all = list(100 * (x.loc[x["on_family_front"].astype(bool) | x["frozen"].astype(bool), "is"] / ref - 1))
            if t29 is not None:                     # keep ACI and AgACI inside the panel
                rr0 = t29[(t29["market"] == mk) & (t29["base"].map(blabel) == lab)]
                fx_all += list(100 * (rr0.loc[rr0["method"].isin(["aci_asym", "agaci"]), "is"] / ref - 1))
            fx_all = np.array(fx_all)
            xmax = float(np.clip(1.08 * fx_all[fx_all <= xcap].max(), 3.0, xcap))
            for fam, key in FAM.items():
                z = x[x["family"] == fam]; st = S.METHOD[key]
                a.scatter(100 * (z["is"] / ref - 1), z["delta_pp"], s=2, color=st["c"], alpha=0.12, lw=0, zorder=1)
                fz = z[z["on_family_front"].astype(bool)].sort_values("is")
                a.plot(100 * (fz["is"] / ref - 1), fz["delta_pp"], color=st["c"], marker=st["m"], ms=2.4, lw=1.3,
                       label=st["label"], zorder=3)
                fr = z[z["frozen"].astype(bool)]
                fx = 100 * (fr["is"] / ref - 1); inside = fx <= xmax
                a.scatter(fx[inside], fr["delta_pp"][inside], s=30, facecolor="none", edgecolor=st["c"], lw=1.1, zorder=5)
                for xv, yv in zip(fx[~inside], fr["delta_pp"][~inside]):
                    a.annotate("", xy=(xmax, yv), xytext=(xmax * 0.93, yv),
                               arrowprops=dict(arrowstyle="-|>", color=st["c"], lw=0.9, mutation_scale=6),
                               annotation_clip=False, zorder=6)
                    outside.append((st["c"], f"{xv:.1f}% \u2192"))
            if t29 is not None:
                rr = t29[(t29["market"] == mk) & (t29["base"].map(blabel) == lab)]
                if "source" in rr.columns:
                    rr = rr[rr["source"] == "replay"]
                for meth, key in (("aci_asym", "aci"), ("agaci", "agaci")):
                    q_ = rr[rr["method"] == meth]
                    if len(q_):
                        st = S.METHOD[key]; xv = 100 * (q_["is"].iloc[0] / ref - 1)
                        a.scatter(xv, q_["delta_pp"].iloc[0], marker="X" if key == "aci" else "P", s=26,
                                  color=st["c"], zorder=6, label=st["label"])
            for d in (4, 2):
                a.axhline(d, color=S.REF, lw=0.5, ls=":")
                if first:
                    a.text(xmax * 0.98, d + 0.3, f"$d={d}$", ha="right", fontsize=5.8, color="#555555")
            first = False
            for k_, (cc, txt) in enumerate(reversed(outside)):   # title line, right-aligned: always empty
                a.text(1.0 - 0.23 * k_, 1.02, txt, transform=a.transAxes, ha="right", va="bottom", fontsize=6.0,
                       color=cc, weight="bold")
            a.axhline(0, color=S.REF, lw=0.7)
            a.set_xlim(-0.03 * xmax, xmax); a.set_ylim(ylo, yhi)
            a.set_title(f"{S.MARKET[mk]['label']}, {lab}", fontsize=7.2, loc="left", pad=3)
            a.tick_params(labelsize=6.3)
    h, l = axs[0, 0].get_legend_handles_labels()
    h.append(Line2D([], [], marker="o", ls="", mfc="none", mec="#555555")); l.append("selected step sizes")
    spare = [axs[r, c] for r in range(nr) for c in range(3) if c >= len(rows[r])]
    if spare:
        spare[0].legend(h, l, loc="center", fontsize=6.5, frameon=False)
    else:
        fig.legend(h, l, loc="lower center", ncol=4, fontsize=6.5)
    fig.supxlabel("Interval score above the best setting of the case (%)", fontsize=7.5, y=0.01)
    fig.supylabel("Persistence $\\Delta$ (pp)", fontsize=7.5, x=0.01)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.97, bottom=0.055, hspace=0.42, wspace=0.08)
    S.save(fig, os.path.join(out, "figB3_frontiers_all"))
    plt.close(fig)


# ======================================================================== Fig. 7
FAM = {"hour": "hour", "shared": "shared", "gd": "state", "nested": "shared_state"}


def fig7(out, cfg, t29=None, base="tft_full", xmax=8.0):
    """cfg: t32 pareto_configs.csv; t29: metrics_all_bases.csv (ACI, AgACI markers), optional.
    In-sample over the whole test period. Front lines: t32's on_family_front (by |Δ|)."""
    need(cfg, ["market", "base", "family", "delta_pp", "is", "on_family_front", "frozen"], "pareto_configs.csv")
    fig, axs = plt.subplots(1, 3, figsize=(S.TEXT_WIDTH_IN, 2.45), sharey=True)
    for i, (a, mk) in enumerate(zip(axs, MARKETS)):
        x = cfg[(cfg["market"] == mk) & (cfg["base"] == base)]
        if x.empty:
            a.set_visible(False); continue
        ref = x["is"].min()
        for fam, key in FAM.items():
            z = x[x["family"] == fam]
            st = S.METHOD[key]
            xs = 100 * (z["is"] / ref - 1)
            a.scatter(xs, z["delta_pp"], s=2.5, color=st["c"], alpha=0.12, lw=0, zorder=1)
            fz = z[z["on_family_front"].astype(bool)].sort_values("is")
            a.plot(100 * (fz["is"] / ref - 1), fz["delta_pp"], color=st["c"], marker=st["m"], ms=3.2, lw=1.7,
                   label=st["label"], zorder=3)
            fr = z[z["frozen"].astype(bool)]
            fx = 100 * (fr["is"] / ref - 1)
            inside = fx <= xmax
            a.scatter(fx[inside], fr["delta_pp"][inside], s=48, facecolor="none", edgecolor=st["c"], lw=1.4, zorder=5)
            for xv, yv in zip(fx[~inside], fr["delta_pp"][~inside]):
                # short horizontal arrow at the setting's height; its IS value goes into the caption
                a.annotate(f"{xv:.1f}%", xy=(xmax, yv), xytext=(xmax - 1.7, yv + 1.2), ha="left", va="center",
                           fontsize=6.3, color=st["c"], bbox=dict(fc="white", ec="none", pad=0.4),
                           arrowprops=dict(arrowstyle="-|>", color=st["c"], lw=1.0, mutation_scale=7),
                           annotation_clip=False)
                print(f"  Fig. 7 {mk}: selected {st['label']} at {xv:.1f}% IS lies beyond the x range; marked by an arrow")
        if t29 is not None:
            r = t29[(t29["market"] == mk) & (t29["base"] == base)]
            if "source" in r.columns:
                r = r[r["source"] == "replay"]
            for meth, key in (("aci_asym", "aci"), ("agaci", "agaci")):
                rr = r[r["method"] == meth]
                if len(rr):
                    st = S.METHOD[key]
                    a.scatter(100 * (rr["is"].iloc[0] / ref - 1), rr["delta_pp"].iloc[0], marker="X" if key == "aci" else "P",
                              s=40, color=st["c"], zorder=6, label=st["label"])
        for d in (4, 2):
            a.axhline(d, color=S.REF, lw=0.6, ls=":")
            if i == 0:                      # label the reference lines once; the caption defines them
                a.text(xmax * 0.98, d + 0.25, f"$d={d}$", ha="right", fontsize=6.5, color="#555555")
        a.axhline(0, color=S.REF, lw=0.8)
        a.set_xlim(-0.3, xmax); S.title(a, "abc"[i], S.MARKET[mk]["label"])
        a.set_xlabel("IS above best setting (%)")
    axs[0].set_ylabel("Persistence $\\Delta$ (pp)")
    h, l = axs[0].get_legend_handles_labels()
    h.append(Line2D([], [], marker="o", ls="", mfc="none", mec="#555555")); l.append("selected step sizes")
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, -0.06))
    S.save(fig, os.path.join(out, "fig7_frontiers"))
    plt.close(fig)


# ======================================================================== Fig. 8
FIG8_COLUMNS = dict(market="market", base="base", a="a", b="b", target="target",
                    diff="diff_crossfit_pp_is", lo="lo", hi="hi", share="share_boots_defined")
COMPARISONS = ((("shared", "hour"), "Shared intercept \u2212 hour-only", "shared"),
               (("nested", "shared"), "Shared + state terms \u2212 shared intercept", "shared_state"))


# ======================================================================== Figs. B1 and B2
GROUPS5 = ("高波动", "高残余负荷", "低残余负荷", "高爬坡", "高净进口")
GROUP_SHORT = {"高波动": "High\nvol.", "高残余负荷": "High\nres. load", "低残余负荷": "Low\nres. load",
               "高爬坡": "High\nramp", "高净进口": "High\nnet import", "全样本": "All\nslots"}
GROUP_NARROW = {"高波动": "High\nvol.", "高残余负荷": "High\nres.\nload", "低残余负荷": "Low\nres.\nload",
                "高爬坡": "High\nramp", "高净进口": "High\nnet\nimp.", "全样本": "All\nslots"}
# labels follow the manuscript (v21): CPI, not cpid; "benchmark", not "established"
B2_BENCH = (("raw", "Raw quantiles"), ("rolling_cqr_asym", "Rolling CQR"), ("aci_asym", "ACI"), ("agaci", "AgACI"),
            ("mondrian_asym", "Mondrian (residual load)"), ("shrink[G_D+G_L]", "Shrinkage"),
            ("mvp_pooled_asym", "MVP"), ("brusaferri", "CPI (default)"))
B2_OQT = (("oqt_hour_tuned", "Hour-only"), ("oqt_shared", "Shared intercept"), ("main[G_D]", "State terms"),
          ("oqt_nested", "Shared + state terms"))
B1_METHODS = (("aci_asym", "ACI"), ("rolling_cqr_asym", "Rolling CQR"))
B1_BASES = ("lear_qra", "ddnn_jsu", "tft_full", "tft_sg", "tcn_full", "mlp_full")
CAP = 5.0


def _div_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    c = S.DIVERGING                       # [deep blue, light blue, white, light red, red]
    return LinearSegmentedColormap.from_list("cov", [c[4], c[3], c[2], c[1], c[0]])   # negative = red


def _fmt(v):
    if not np.isfinite(v):
        return ""
    r = round(float(v), 1)
    return "0.0" if r == 0 else (f"+{r:.1f}" if r > 0 else f"\u2212{abs(r):.1f}")


def _heat(ax, M, cmap):
    ax.imshow(np.clip(M, -CAP, CAP), cmap=cmap, vmin=-CAP, vmax=CAP, aspect="auto")
    for (i, j), v in np.ndenumerate(M):
        ax.text(j, i, _fmt(v), ha="center", va="center", fontsize=S.FONT_PT - (1.6 if M.shape[1] > 5 else 1.0),
                color="white" if np.isfinite(v) and abs(v) >= 0.75 * CAP else S.SW["navy_text"])
    ax.set_xticks(np.arange(M.shape[1]) - 0.5, minor=True)
    ax.set_yticks(np.arange(M.shape[0]) - 0.5, minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def _signed_frame(df):
    """Tidy frame with market, base, method, group, dev_pp (first row per key, as written by t24/t29)."""
    need(df, ["market", "base", "method", "group", "dev_pp"], "signed state coverage")
    return df.drop_duplicates(["market", "base", "method", "group"], keep="first")


def _colorbar(fig, cmap, y=0.02):
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    cax = fig.add_axes([0.40, y, 0.36, 0.022])
    cb = fig.colorbar(ScalarMappable(Normalize(-CAP, CAP), cmap), cax=cax, orientation="horizontal", extend="both")
    cb.set_label("Coverage minus 90% (pp); negative = under-coverage", fontsize=S.FONT_PT - 0.5)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=S.FONT_PT - 1, length=2)


def figB1(out, df):
    """Signed state coverage of ACI and rolling CQR in all 14 market-forecaster cases (Table B1)."""
    df = _signed_frame(df)
    cases = [(mk, b) for mk in MARKETS for b in B1_BASES
             if ((df["market"] == mk) & (df["base"] == b)).any()]
    cmap = _div_cmap()
    fig, axs = plt.subplots(1, 2, figsize=(S.TEXT_WIDTH_IN, 3.75), sharey=True)
    for k, (ax, (m, lab)) in enumerate(zip(axs, B1_METHODS)):
        M = np.full((len(cases), len(GROUPS5)), np.nan)
        for i, (mk, b) in enumerate(cases):
            for j, g in enumerate(GROUPS5):
                v = df[(df["market"] == mk) & (df["base"] == b) & (df["method"] == m) & (df["group"] == g)]["dev_pp"]
                if len(v):
                    M[i, j] = float(v.iloc[0])
        if np.isnan(M).all():
            raise SystemExit(f"Fig. B1: no rows for {m}; pass t24 signed_state_by_base.csv with --b1")
        _heat(ax, M, cmap)
        ax.set_xticks(range(len(GROUPS5)), [GROUP_SHORT[g] for g in GROUPS5], fontsize=S.FONT_PT - 1)
        ax.xaxis.tick_top()
        ax.set_title(f"({'ab'[k]})  {lab}", loc="left", fontsize=S.FONT_PT + 0.3, pad=26)
        bounds = [i for i in range(1, len(cases)) if cases[i][0] != cases[i - 1][0]]
        for y in bounds:
            ax.axhline(y - 0.5, color="#333333", lw=1.0)
    axs[0].set_yticks(range(len(cases)), [blabel(b) for _, b in cases], fontsize=S.FONT_PT - 0.5)
    for mk in MARKETS:
        idx = [i for i, c in enumerate(cases) if c[0] == mk]
        if idx:
            axs[0].text(-0.42, (idx[0] + idx[-1]) / 2, S.MARKET[mk]["label"], transform=axs[0].get_yaxis_transform(),
                        rotation=90, ha="center", va="center", fontsize=S.FONT_PT, fontweight="bold", color="#444444")
    fig.subplots_adjust(left=0.20, right=0.99, top=0.86, bottom=0.14, wspace=0.05)
    _colorbar(fig, cmap)
    S.save(fig, os.path.join(out, "figB1_state_coverage_cases"))
    plt.close(fig)


def figB2(out, df, base="tft_full"):
    """Signed coverage in each state group and over all slots for all calibrators on the TFT (Table B6)."""
    df = _signed_frame(df)
    df = df[df["base"] == base]
    rows = list(B2_BENCH) + list(B2_OQT)
    cols = list(GROUPS5) + ["全样本"]
    cmap = _div_cmap()
    fig, axs = plt.subplots(1, 3, figsize=(S.TEXT_WIDTH_IN, 3.55), sharey=True)
    for k, (ax, mk) in enumerate(zip(axs, MARKETS)):
        M = np.full((len(rows), len(cols)), np.nan)
        for i, (m, _) in enumerate(rows):
            for j, g in enumerate(cols):
                v = df[(df["market"] == mk) & (df["method"] == m) & (df["group"] == g)]["dev_pp"]
                if len(v):
                    M[i, j] = float(v.iloc[0])
        miss = [lab for (m, lab), r in zip(rows, M) if np.isnan(r).all()]
        if miss:
            print(f"  Fig. B2 {mk}: no rows for {miss}")
        _heat(ax, M, cmap)
        ax.axvline(len(GROUPS5) - 0.5, color="white", lw=4)          # gap before "All slots"
        ax.axhline(len(B2_BENCH) - 0.5, color="#333333", lw=1.0)
        ax.set_xticks(range(len(cols)), [GROUP_NARROW[g] for g in cols], fontsize=S.FONT_PT - 1.5, linespacing=1.0)
        ax.xaxis.tick_top()
        ax.set_title(f"({'abc'[k]})  {S.MARKET[mk]['label']}", loc="left", fontsize=S.FONT_PT + 0.3, pad=30)
    axs[0].set_yticks(range(len(rows)), [lab for _, lab in rows], fontsize=S.FONT_PT - 0.8)
    t = axs[0].get_yaxis_transform()
    axs[0].text(-1.02, (len(B2_BENCH) - 1) / 2, "benchmark", transform=t, rotation=90, ha="center", va="center",
                fontsize=S.FONT_PT - 0.5, style="italic", color="#555555")
    axs[0].text(-1.02, len(B2_BENCH) + (len(B2_OQT) - 1) / 2, "OQT", transform=t, rotation=90, ha="center",
                va="center", fontsize=S.FONT_PT - 0.5, style="italic", color="#555555")
    fig.subplots_adjust(left=0.235, right=0.995, top=0.84, bottom=0.15, wspace=0.06)
    _colorbar(fig, cmap)
    S.save(fig, os.path.join(out, "figB2_state_coverage_tft"))
    plt.close(fig)


def pick_scheme(c, scheme=None):
    """t33 holds two resampling schemes. Main (paper, Table 5 / Fig. 8): 28-day blocks resampled within
    each half. Sensitivity (Table B30b): 7-day moving blocks. Without --scheme, the scheme whose name
    points to within-half resampling is used; every scheme's DE TFT row is printed for a check."""
    if "scheme" not in c.columns:
        return c
    names = list(dict.fromkeys(c["scheme"].astype(str)))
    for nm in names:
        r = c[(c["scheme"].astype(str) == nm) & (c["market"] == "DE") & (c["base"] == "tft_full")
              & (c["a"] == "shared") & (c["b"] == "hour")]
        if len(r):
            r = r.iloc[0]
            print(f"  scheme '{nm}': DE TFT shared - hour-only {r['diff']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]")
    if scheme is None:
        keys = ("within", "half", "28", "main")
        hit = [nm for nm in names if any(k in nm.lower() for k in keys) and "moving" not in nm.lower()]
        scheme = hit[0] if hit else names[0]
    print(f"  Fig. 8 uses scheme '{scheme}'  (published: -2.1 [-3.2, +1.6]; pass --scheme to override)")
    return c[c["scheme"].astype(str) == scheme]


def fig8(out, comp, target=4.0, cols=FIG8_COLUMNS, scheme=None):
    """comp: one row per (market, base, a, b, target) with the cross-fitted cost difference and the
    95 % interval from the bootstrap of the whole cross-fitting procedure. NOTE: in t32 the columns
    lo/hi come from boot_diffs (in-sample bootstrap); point --fig8 to the file that holds the intervals
    of the cross-fitting bootstrap (Section 5.3), or rename its columns via FIG8_COLUMNS."""
    c = comp.rename(columns={v: k for k, v in cols.items()})
    need(c, ["market", "base", "a", "b", "target", "diff", "lo", "hi"], "cost-difference CSV")
    c = c[np.isclose(c["target"].astype(float), target)]
    c = pick_scheme(c, scheme)
    chk = c[(c["market"] == "DE") & (c["base"] == "tft_full") & (c["a"] == "shared") & (c["b"] == "hour")]
    if len(chk):
        r = chk.iloc[0]
        print(f"  Fig. 8 check  DE TFT shared - hour-only: {r['diff']:+.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}]   "
              + EXPECTED_DE_TFT.split(": ", 1)[1])
    c["label"] = c["base"].map(blabel)
    rows = [(mk, b) for mk in MARKETS for b in BASE_ORDER if ((c["market"] == mk) & (c["label"] == b)).any()]
    ypos, y, prev, seps = {}, 0, None, []
    for mk, b in rows:
        if prev is not None and mk != prev:
            seps.append(y - 0.15); y += 0.7
        ypos[(mk, b)] = y; y += 1; prev = mk
    fig, axs = plt.subplots(1, 2, figsize=(S.TEXT_WIDTH_IN, 3.1), sharey=True)
    for a, ((fa, fb), title, key) in zip(axs, COMPARISONS):
        col = S.METHOD[key]["c"]
        d = c[(c["a"] == fa) & (c["b"] == fb)]
        for (mk, b), yy in ypos.items():
            r = d[(d["market"] == mk) & (d["label"] == b)]
            if r.empty or not np.isfinite(r["diff"].iloc[0]):
                a.text(0.3, yy, "n.r.", va="center", fontsize=6.8, color="#777777"); continue
            r = r.iloc[0]
            full = ("share" not in r.index) or (r["share"] >= 0.8)
            sig = (r["lo"] > 0) or (r["hi"] < 0)
            a.plot([r["lo"], r["hi"]], [yy, yy], color=col, lw=1.3 if sig else 0.9)
            a.scatter(r["diff"], yy, s=22, zorder=3, facecolor=col if full else "white", edgecolor=col, lw=1.0)
        a.axvline(0, color="#333333", lw=1.0, zorder=1)
        for yb in seps:
            a.axhline(yb, color="#CCCCCC", lw=0.6)
        S.title(a, "ab"[list(axs).index(a)], title)
        a.set_xlabel("Difference in cost (pp of interval score)\n\u2190 favours the first structure")
        a.grid(axis="y", visible=False)
    axs[0].set_yticks(list(ypos.values()), [b for (mk, b) in ypos])
    for mk in MARKETS:
        ys = [yy for (m, b), yy in ypos.items() if m == mk]
        if ys:
            axs[0].text(-0.62, (min(ys) + max(ys)) / 2, S.MARKET[mk]["label"], transform=axs[0].get_yaxis_transform(),
                        rotation=90, ha="center", va="center", fontsize=7, weight="bold", color="#444444")
    axs[0].invert_yaxis()
    fig.tight_layout(w_pad=1.2)
    S.save(fig, os.path.join(out, "fig8_cost_differences"))
    plt.close(fig)


# ======================================================================== automatic inputs
import glob
import sys


def latest(root, task):
    ds = sorted(glob.glob(os.path.join(root, "data", "meta", "runs", "posthoc", f"{task}_*_posthoc")))
    return ds[-1] if ds else None


def need_file(root, task, name):
    d = latest(root, task)
    p = None if d is None else os.path.join(d, name)
    if p is None or not os.path.exists(p):
        raise SystemExit(f"cannot find {name} of task {task} under {root}/data/meta/runs/posthoc; "
                         f"run  python -m posthoc.run --tasks {task.split('_')[0][1:]}  first, or pass the file explicitly")
    return p


def read(p):
    return pd.read_csv(p, encoding="utf-8-sig", compression="infer")


def find_fig8_candidates(root):
    """CSV files that hold cost differences (a, b, target) with interval columns named after the cross-fit."""
    out = []
    for p in glob.glob(os.path.join(root, "data", "meta", "runs", "posthoc", "*", "*.csv")):
        try:
            cols = list(pd.read_csv(p, nrows=0, encoding="utf-8-sig").columns)
        except Exception:
            continue
        low = [c.lower() for c in cols]
        if {"a", "b", "target"} <= set(low) and any("cross" in c or "cf" in c for c in low) \
                and any(("lo" in c and ("cross" in c or "cf" in c)) for c in low):
            out.append((p, cols))
    return sorted(out)


EXPECTED_DE_TFT = "published (v18 Table 5): shared - hour-only = -2.1 [-3.2, +1.6] at |Delta| <= 4"


def find_report(root):
    """Lists every post-hoc task folder and every CSV with cost comparisons, with its DE/TFT row,
    so the file whose row matches the published interval can be identified."""
    base_dir = os.path.join(root, "data", "meta", "runs", "posthoc")
    dirs = sorted(glob.glob(os.path.join(base_dir, "*_posthoc")), key=lambda p: p.split("_")[-2:])
    print("\nall post-hoc task folders (latest last):")
    for p in sorted(dirs, key=os.path.getmtime):
        print("   ", os.path.basename(p))
    print("\nCSV files with cost comparisons (columns a, b, target):")
    n = 0
    for p in sorted(glob.glob(os.path.join(base_dir, "*", "*.csv")) + glob.glob(os.path.join(base_dir, "*", "*.csv.gz")),
                    key=os.path.getmtime):
        try:
            df = pd.read_csv(p, encoding="utf-8-sig", compression="infer")
        except Exception:
            continue
        low = {c.lower(): c for c in df.columns}
        if not {"a", "b", "target"} <= set(low):
            continue
        n += 1
        print(f"\n  [{n}] {os.path.relpath(p, root)}")
        print("      columns:", list(df.columns))
        x = df
        for k, v in (("market", "DE"), ("a", "shared"), ("b", "hour")):
            if k in low:
                x = x[x[low[k]].astype(str) == v]
        if "base" in low:
            x = x[x[low["base"]].astype(str) == "tft_full"]
        x = x[pd.to_numeric(x[low["target"]], errors="coerce").round(3) == 4.0]
        if len(x):
            num = x.select_dtypes("number").iloc[0]
            print("      DE TFT row:", ", ".join(f"{k}={v:.2f}" for k, v in num.items()))
    print("\n" + EXPECTED_DE_TFT)
    print("Use the file whose DE TFT row contains these three numbers:  python make_data_figures.py --fig8 PATH/TO/THAT/FILE.csv (no angle brackets)")
    print("If its columns are named differently, edit FIG8_COLUMNS at the top of the Fig. 8 section.")
    if n == 0:
        print("No comparison CSV found. The cross-fit bootstrap (17 October) may have been written outside "
              "data/meta/runs/posthoc; search with:  grep -rl \"crossfit\" --include=*.csv .")


def lags_from_t29(df, base="tft_full"):
    need(df, ["market", "base", "method", "lag", "tail", "delta_pp"], "lag_tail_delta.csv")
    x = df[df["base"] == base]
    lags = x[(x["tail"] == "any") & x["method"].isin(["aci_asym", "agaci", "oqt_hour_tuned", "oqt_shared",
                                                       "oqt_nested"])][["market", "method", "lag", "delta_pp"]]
    sides = x[(x["method"] == "aci_asym") & (x["lag"] == 1) & x["tail"].isin(["below", "above"])]
    sides = sides.rename(columns={"tail": "side"})[["market", "side", "delta_pp"]]
    return lags, sides


def tuning_from_t29_t32(gain, cfg, base="tft_full"):
    """(a) development criterion: t29 gain_curve, LEAR-QRA, period 'calib', hour-only structure.
    (b)-(c) test period: t32 hour-only family on the TFT (7 steps). Selected step: t32 'frozen'."""
    need(gain, ["market", "base", "period", "structure", "gamma_hour", "is_rel_pct"], "gain_curve.csv")
    rows = []
    for mk in MARKETS:
        h = cfg[(cfg["market"] == mk) & (cfg["base"] == base) & (cfg["family"] == "hour")].sort_values("gamma_hour")
        if h.empty:
            continue
        sel = float(h.loc[h["frozen"].astype(bool), "gamma_hour"].iloc[0]) if h["frozen"].astype(bool).any() else np.nan
        for _, r in h.iterrows():
            rows.append(dict(market=mk, panel="test", gamma_hour=r["gamma_hour"],
                             is_rel_pct=100 * (r["is"] / h["is"].min() - 1), delta_pp=r["delta_pp"],
                             selected=bool(np.isclose(r["gamma_hour"], sel))))
        g = gain[(gain["market"] == mk) & (gain["base"] == "lear_qra") & (gain["period"] == "calib")
                 & (gain["structure"] == "hour_only")].sort_values("gamma_hour")
        g = g.drop_duplicates("gamma_hour")
        for _, r in g.iterrows():
            rows.append(dict(market=mk, panel="dev", gamma_hour=r["gamma_hour"],
                             is_rel_pct=100 * (r["is"] / g["is"].min() - 1) if "is" in g else r["is_rel_pct"],
                             delta_pp=np.nan, selected=bool(np.isclose(r["gamma_hour"], sel))))
    return pd.DataFrame(rows)


# ======================================================================== demo data
def demo_frames():
    rng = np.random.default_rng(0)
    lags = []
    for mk in MARKETS:
        for key, l1 in (("aci", 9.5), ("agaci", 5.2), ("hour", 8.0), ("shared", 4.8), ("shared_state", 3.2)):
            for k in range(1, 8):
                v = l1 * np.exp(-(k - 1) / 1.3) + (1.8 if k == 7 else 0) + rng.normal(0, 0.4)
                lags.append(dict(market=mk, method=key, lag=k, delta_pp=v, lo=v - 1.4, hi=v + 1.4))
    sides = pd.DataFrame([dict(market=mk, side=s, delta_pp=v) for mk, (b, a) in
                          zip(MARKETS, ((9.6, 15.0), (6.8, 11.0), (9.4, 11.5))) for s, v in (("below", b), ("above", a))])
    days = pd.date_range("2021-09-28", "2025-09-30")
    roll = []
    for meth in ("aci_asym", "oqt_hour_tuned", "oqt_shared", "main[G_D]"):
        for g in ("全样本", "高波动"):
            base = 0.9 + 0.03 * np.sin(np.arange(len(days)) / 40) - (0.15 if g == "高波动" else 0.05) * \
                   np.exp(-((np.arange(len(days)) - 240) / 30) ** 2) * (0.4 if meth == "main[G_D]" else 1)
            n = np.where((np.arange(len(days)) > 450) & (np.arange(len(days)) < 570) & (g == "高波动"), 10, 300)
            roll += [dict(market="DE", group=g, method=meth, window_end=d, coverage=c, n_slots=nn)
                     for d, c, nn in zip(days, base, n)]
    tun = []
    for mk, sel in (("DE", 0.1), ("ES", 0.05), ("FR", 0.1)):
        for gh in (0.02, 0.05, 0.1, 0.2, 0.5):
            tun.append(dict(market=mk, panel="dev", gamma_hour=gh, is_rel_pct=abs(np.log(gh / 0.08)) ** 2, selected=gh == sel))
        for gh in (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5):
            tun.append(dict(market=mk, panel="test", gamma_hour=gh, is_rel_pct=1.2 * abs(np.log(gh / 0.22)) ** 2,
                            delta_pp=12 - 12 * np.log(gh / 0.02) / np.log(25), selected=gh == sel))
    cfg = []
    for mk in MARKETS:
        for fam in ("hour", "shared", "gd", "nested"):
            for j in range(7 if fam == "hour" else 42):
                spd = rng.uniform(0, 1)
                cfg.append(dict(market=mk, base="tft_full", family=fam, delta_pp=11 * (1 - spd) - 1 + rng.normal(0, 1),
                                **{"is": 100 * (1 + 0.06 * (spd - 0.55) ** 2 + rng.uniform(0, 0.02))},
                                on_family_front=False, frozen=(j == 3)))
    cfg = pd.DataFrame(cfg)
    for (mk, fam), g in cfg.groupby(["market", "family"]):
        g = g.sort_values("is"); best = np.inf; idx = []
        for i, r in g.iterrows():
            if abs(r["delta_pp"]) < best:
                best = abs(r["delta_pp"]); idx.append(i)
        cfg.loc[idx, "on_family_front"] = True
    t29 = pd.DataFrame([dict(market=mk, base="tft_full", source="replay", method=m, delta_pp=dl, **{"is": 100 * f})
                        for mk in MARKETS for m, dl, f in (("aci_asym", 9.5, 1.05), ("agaci", 5.2, 1.02))])
    comp = []
    for mk, bases in (("DE", ("lear_qra", "ddnn_jsu", "tft_full", "tft_sg", "tcn_full", "mlp_full")),
                      ("ES", ("lear_qra", "ddnn_jsu", "tft_full", "tft_sg", "tcn_full", "mlp_full")), ("FR", ("lear_qra", "tft_full"))):
        for b in bases:
            for a_, b_ in (("shared", "hour"), ("nested", "shared")):
                dd = rng.normal(-1, 1.5)
                nr = (a_ == "shared" and b in ("ddnn_jsu", "mlp_full") and mk != "FR")
                comp.append(dict(market=mk, base=b, a=a_, b=b_, target=4.0, diff_crossfit_pp_is=np.nan if nr else dd,
                                 lo=dd - 2, hi=dd + 2, share_boots_defined=0.7 if b == "lear_qra" else 1.0))
    return pd.DataFrame(lags), sides, pd.DataFrame(roll), pd.DataFrame(tun), cfg, t29, pd.DataFrame(comp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figs", nargs="*", type=int, default=[2, 4, 5, 6, 7, 8])
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--b3", action="store_true", help="also draw supplementary Fig. B3 (all 14 frontiers)")
    ap.add_argument("--fig5-market", nargs="*", default=["DE"], help="Fig. 5: market(s), e.g. DE ES FR")
    ap.add_argument("--fig5-nmin", type=int, default=30, help="Fig. 5: hide 90-day windows with fewer slots (default 30)")
    ap.add_argument("--b12", action="store_true", help="also draw supplementary Figs. B1 and B2 (signed state coverage)")
    ap.add_argument("--b1", help="CSV for Fig. B1 (default: t24 signed_state_by_base.csv)")
    ap.add_argument("--b2", help="CSV for Fig. B2 (default: t29 signed_state_all.csv)")
    ap.add_argument("--find", action="store_true", help="list the input files and exit")
    ap.add_argument("--root", default=".", help="project root (folder that contains exp1.py and data/)")
    ap.add_argument("--out", default="figures_v19")
    ap.add_argument("--base", default="tft_full")
    ap.add_argument("--t25"); ap.add_argument("--t29"); ap.add_argument("--t32")
    ap.add_argument("--fig8", help="CSV with cross-fitted cost differences and cross-fit bootstrap intervals")
    ap.add_argument("--scheme", help="resampling scheme in the Fig. 8 file (default: 28-day blocks within halves)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.demo:
        lags, sides, roll, tun, cfg, t29, comp = demo_frames()
        fig2(a.out, demo=True); fig4(a.out, lags, sides); fig5(a.out, roll); fig6(a.out, tun)
        fig7(a.out, cfg, t29); fig8(a.out, comp)
        print("demo figures written to", a.out); return
    root = os.path.abspath(a.root)
    sys.path.insert(0, root)
    d = {t: getattr(a, t) or latest(root, task) for t, task in
         (("t25", "t25_v11_figures"), ("t29", "t29_v12_checks"), ("t32", "t32_pareto_frontier"))}
    cand = find_fig8_candidates(root)
    if a.find:
        for t, p in d.items():
            print(f"{t}: {p}")
        find_report(root)
        return
    f = lambda t, name: os.path.join(d[t], name) if d[t] and os.path.exists(os.path.join(d[t], name)) \
        else need_file(root, {"t25": "t25_v11_figures", "t29": "t29_v12_checks", "t32": "t32_pareto_frontier"}[t], name)
    if 2 in a.figs:
        fig2(a.out); print("Fig. 2 done")
    if 4 in a.figs:
        p = f("t29", "lag_tail_delta.csv"); fig4(a.out, *lags_from_t29(read(p), a.base)); print("Fig. 4 done  <-", p)
    if 5 in a.figs:
        p = f("t25", "fig3_data.csv.gz"); roll5 = read(p)
        for mk in a.fig5_market:
            try:
                fig5(a.out, roll5, market=mk, n_min=a.fig5_nmin, report_thresholds=sorted({30, 60, a.fig5_nmin}))
                print(f"Fig. 5 ({mk}) done  <-", p)
            except SystemExit as e:          # a missing market should not stop the others
                print(f"Fig. 5 ({mk}) skipped. {e}")
    if 6 in a.figs:
        p1, p2 = f("t29", "gain_curve.csv"), f("t32", "pareto_configs.csv")
        fig6(a.out, tuning_from_t29_t32(read(p1), read(p2), a.base)); print("Fig. 6 done  <-", p1, p2)
    if 7 in a.figs:
        p1, p2 = f("t32", "pareto_configs.csv"), f("t29", "metrics_all_bases.csv")
        fig7(a.out, read(p1), read(p2), a.base); print("Fig. 7 done  <-", p1, p2)
    if a.b3:
        p1, p2 = f("t32", "pareto_configs.csv"), f("t29", "metrics_all_bases.csv")
        figB3(a.out, read(p1), read(p2)); print("Fig. B3 done  <-", p1, p2)
    if a.b12:
        p1 = a.b1 or need_file(root, "t24_descriptive_checks", "signed_state_by_base.csv")
        p2 = a.b2 or f("t29", "signed_state_all.csv")
        figB1(a.out, read(p1)); print("Fig. B1 done  <-", p1)
        figB2(a.out, read(p2), a.base); print("Fig. B2 done  <-", p2)
    if 8 in a.figs:
        d33 = latest(root, "t33_crossfit_bootstrap")
        p33 = None if d33 is None else os.path.join(d33, "crossfit_boot_comparisons.csv")
        if a.fig8:
            p = a.fig8
        elif p33 and os.path.exists(p33):
            p = p33
        elif len(cand) == 1:
            p = cand[0][0]
        else:
            p = f("t32", "pareto_comparisons.csv")
            print("WARNING Fig. 8: intervals taken from t32 pareto_comparisons.csv, which are IN-SAMPLE bootstrap "
                  "intervals. The paper uses the bootstrap of the whole cross-fitting procedure; pass that file "
                  "with --fig8 (python make_data_figures.py --find lists candidates).")
        fig8(a.out, read(p), scheme=a.scheme); print("Fig. 8 done  <-", p)
    print("figures written to", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
