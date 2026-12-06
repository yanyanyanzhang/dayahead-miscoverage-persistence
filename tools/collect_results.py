"""Copy the small result files behind the paper from a working project into this repository.

Run once on the machine that holds the full project (standard library only):

    python tools/collect_results.py --src "/path/to/project" --dst .
    python tools/collect_results.py --src ... --dst . --dry-run        # list what would be copied
    python tools/collect_results.py --src ... --dst . --pick t40_reporting=t40_reporting_20261104_085933_posthoc

What is copied
  data/splits/*                        frozen configuration files (periods, state groups, selected settings)
  results/<task>/                      tables (*.csv), summaries (*.json) and figures (*.png, *.pdf) of the latest
                                       run directory data/meta/runs/posthoc/<task>_*_posthoc, unless --pick names one
  results/t45_oot/                     data/oot/results/* (twelve months after the test period)
What is never copied
  raw and processed data, forecast caches, *.npz / *.parquet arrays, logs, sealed logs, run records.
A file larger than --max-mb is skipped with a warning (GitHub refuses files above 100 MB).
Every copied text file is scanned for local paths and user names; hits are listed at the end.
results/MANIFEST.csv records the source directory, size and SHA-256 of every copied file.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import os
import re
import shutil
import sys

# Analysis tasks whose outputs the current manuscript and supplement report (see README, Section 4).
TASKS = [
    "t15_accuracy",              # Table A.3, Table A.4 (state-group sizes)
    "t29_v12_checks",            # Tables 3 and B.1: benchmarks at default settings (metrics_all_bases.csv)
    "t33_benchmark_frontier",    # Table 3 family rows, Fig. 1c, Fig. 5 cloud, Fig. B.2
    "t34_scope_mechanism",       # Fig. 3b, Fig. 4a, Tables B.3-B.4
    "t36_forward_selection",     # Table 4, Fig. 4b-c, Fig. 5 markers, Tables B.6-B.10
    "t37_multiday_risk",         # Fig. 6, Table B.14
    "t38_dependence_benchmarks", # Table 4 panel B (SPCI, PID with scorecaster), Table B.11
    "t39_holdout_be",            # Table 5, Tables B.16-B.17
    "t40_reporting",             # intervals of the medians in Table 4; side and hour Δ
    "t41_mechanism_sim",         # Fig. B.1, Table B.5
    "t42_dtaci",                 # Table 4 panel B (DtACI), Tables B.12, B.18
    "t43_higher_order",          # Table B.13, block-length sensitivity
    "t44_decisions",             # Table B.15, Table B.18 (margin calls)
]
KEEP_EXT = {".csv", ".json", ".png", ".pdf", ".svg"}
SKIP_NAMES = {"log.txt"}
SUSPECT = re.compile(r"(/root/|/home/[A-Za-z]|[A-Za-z]:\\\\Users|autodl|seetacloud|conda activate|yan2026)", re.I)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def latest(src, task):
    ds = sorted(d for d in glob.glob(os.path.join(src, "data", "meta", "runs", "posthoc", f"{task}_*_posthoc"))
                if os.path.isdir(d))
    return ds[-1] if ds else None


def files_of(d):
    out = []
    for dp, _, fn in os.walk(d):
        if "sealed" in dp.split(os.sep):
            continue
        for f in fn:
            if f in SKIP_NAMES or os.path.splitext(f)[1].lower() not in KEEP_EXT:
                continue
            out.append(os.path.join(dp, f))
    return sorted(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="root of the full working project (contains data/meta/runs)")
    ap.add_argument("--dst", default=".", help="root of this repository")
    ap.add_argument("--pick", nargs="*", default=[], help="task=run_directory_name, to override the latest run")
    ap.add_argument("--max-mb", type=float, default=50.0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    src, dst = os.path.abspath(a.src), os.path.abspath(a.dst)
    pick = dict(p.split("=", 1) for p in a.pick)

    jobs = []                                                   # (source file, destination file, source dir label)
    sp = os.path.join(src, "data", "splits")
    if os.path.isdir(sp):
        for f in sorted(glob.glob(os.path.join(sp, "*"))):
            if os.path.isfile(f):
                jobs.append((f, os.path.join(dst, "data", "splits", os.path.basename(f)), "data/splits"))
    else:
        print("WARNING: data/splits not found in --src")
    for t in TASKS:
        d = os.path.join(src, "data", "meta", "runs", "posthoc", pick[t]) if t in pick else latest(src, t)
        if not d or not os.path.isdir(d):
            print(f"WARNING: no run directory for {t}")
            continue
        print(f"{t:28s} <- {os.path.basename(d)}")
        for f in files_of(d):
            jobs.append((f, os.path.join(dst, "results", t, os.path.relpath(f, d)), os.path.relpath(d, src)))
    oot = os.path.join(src, "data", "oot", "results")
    if os.path.isdir(oot):
        print(f"{'t45_oot':28s} <- data/oot/results")
        for f in files_of(oot):
            jobs.append((f, os.path.join(dst, "results", "t45_oot", os.path.relpath(f, oot)), "data/oot/results"))
    else:
        print("WARNING: data/oot/results not found (task 45)")

    rows, hits, skipped, total = [], [], [], 0
    for s, d, label in jobs:
        size = os.path.getsize(s)
        if size > a.max_mb * 1e6:
            skipped.append((s, size))
            continue
        total += size
        rel = os.path.relpath(d, dst)
        rows.append({"file": rel.replace(os.sep, "/"), "source": label.replace(os.sep, "/"),
                     "bytes": size, "sha256": sha256(s)})
        if os.path.splitext(s)[1].lower() in {".csv", ".json", ".svg"}:
            with open(s, encoding="utf-8", errors="ignore") as fh:
                for i, line in enumerate(fh, 1):
                    if SUSPECT.search(line):
                        hits.append(f"{rel}:{i}: {line.strip()[:120]}")
                        break
        if not a.dry_run:
            os.makedirs(os.path.dirname(d), exist_ok=True)
            shutil.copy2(s, d)

    if not a.dry_run:
        os.makedirs(os.path.join(dst, "results"), exist_ok=True)
        with open(os.path.join(dst, "results", "MANIFEST.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["file", "source", "bytes", "sha256"])
            w.writeheader()
            w.writerows(rows)
    print(f"\n{'Would copy' if a.dry_run else 'Copied'} {len(rows)} files, {total / 1e6:.1f} MB")
    for s, size in skipped:
        print(f"SKIPPED (>{a.max_mb:.0f} MB): {s} ({size / 1e6:.1f} MB)")
    if hits:
        print("\nCheck these lines before publishing (local paths or user names):")
        print("\n".join("  " + h for h in hits))
    return 0


if __name__ == "__main__":
    sys.exit(main())
