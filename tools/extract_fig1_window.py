"""Cut the excerpt of the task-33 daily array that Fig. 1 (a, b) needs, so that the repository need not hold the
full array.

    python tools/extract_fig1_window.py --src "/path/to/project" --dst .

Reads   <src>/data/meta/runs/posthoc/t33_benchmark_frontier_*_posthoc/  (latest, or --t33 <dir>)
            configs.csv, daily_DE_tft_full.npz
Writes  <dst>/results/t33_benchmark_frontier/fig1_window_DE_tft_full.npz
            idx       the ACI setting with the lowest interval score on the German TFT (as in make_figures.fig1)
            days      delivery days 2024-04-01 to 2024-06-30
            miss_lo, miss_hi   miscoverage below / above the interval, (days, 24)
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

BASE, MARKET, WINDOW = "tft_full", "DE", ("2024-04-01", "2024-06-30")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", default=".")
    ap.add_argument("--t33", default=None, help="run directory of task 33 (default: latest)")
    a = ap.parse_args()
    d = a.t33 or sorted(glob.glob(os.path.join(a.src, "data", "meta", "runs", "posthoc",
                                               "t33_benchmark_frontier_*_posthoc")))[-1]
    cfg = pd.read_csv(os.path.join(d, "configs.csv"), encoding="utf-8-sig")
    c = cfg[(cfg["market"] == MARKET) & (cfg["base"] == BASE)].sort_values("idx").reset_index(drop=True)
    j = int(c.loc[c[c["family"] == "aci"]["is"].idxmin(), "idx"])
    z = np.load(os.path.join(d, f"daily_{MARKET}_{BASE}.npz"), allow_pickle=False)
    days = pd.DatetimeIndex(pd.to_datetime(z["days"]))
    w = np.where((days >= WINDOW[0]) & (days <= WINDOW[1]))[0]
    lo, hi = z["miss_lo"][j][w].astype(bool), z["miss_hi"][j][w].astype(bool)
    out = os.path.join(a.dst, "results", "t33_benchmark_frontier", f"fig1_window_{MARKET}_{BASE}.npz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, idx=np.int64(j), days=np.array([x.strftime("%Y-%m-%d") for x in days[w]]),
                        miss_lo=lo, miss_hi=hi)
    print(f"source {os.path.basename(d)}; setting {j}; {len(w)} days; "
          f"{int(lo.sum())} misses below, {int(hi.sum())} above -> {out} ({os.path.getsize(out)} bytes)")


if __name__ == "__main__":
    main()
