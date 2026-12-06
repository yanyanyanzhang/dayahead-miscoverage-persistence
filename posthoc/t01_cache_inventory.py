"""任务 1（R84）：缓存只读清点。

逐目录、逐月检查：交付日是否整月齐全、每日是否 24 行、主键是否重复、配置哈希是否唯一且与 _config.json 一致、
模型版本、文件 SHA-256；深度模型另核对 _backcast 是否覆盖全部模型版本。只读，不改任何缓存。
"""

from __future__ import annotations

import glob
import json
import os

import pandas as pd

from . import common as CM

CACHE = os.path.join(CM.ROOT, "data", "cache")


def inventory_dir(d):
    rows = []
    cfg_p = os.path.join(d, "_config.json")
    cfg = json.load(open(cfg_p, encoding="utf-8"))["config_hash"] if os.path.exists(cfg_p) else None
    versions = set()
    for f in sorted(glob.glob(os.path.join(d, "*.parquet"))):
        df = pd.read_parquet(f)
        td = pd.to_datetime(df["target_date"])
        month = td.dt.to_period("M").iloc[0]
        want = pd.period_range(month.start_time, month.end_time, freq="D").to_timestamp()
        have = pd.DatetimeIndex(td.drop_duplicates())
        per_day = df.groupby(td).size()
        v = set(df["model_version"].astype(str)) if "model_version" in df else set()
        versions |= v
        rows.append({"month": str(month), "file": os.path.basename(f), "rows": len(df),
                     "days": len(have), "days_expected": len(want),
                     "missing_days": ";".join(str(x.date()) for x in want.difference(have)),
                     "days_not_24_rows": int((per_day != 24).sum()),
                     "dup_keys": int(df.duplicated(["target_date", "hour"]).sum()),
                     "config_hashes": ";".join(sorted(df["config_hash"].astype(str).unique())),
                     "config_matches_dir": (cfg is not None and set(df["config_hash"].astype(str)) == {cfg}),
                     "model_versions": ";".join(sorted(v)), "sha256": CM.sha256_file(f)})
    bc = os.path.join(d, "_backcast")
    bc_versions = set()
    if os.path.isdir(bc):
        for f in glob.glob(os.path.join(bc, "*.parquet")):
            b = pd.read_parquet(f, columns=["model_version"])
            bc_versions |= set(b["model_version"].astype(str))
    return rows, cfg, versions, bc_versions


def run(markets, out, **_):
    summary, detail = [], []
    for mk in markets:
        for d in sorted(glob.glob(os.path.join(CACHE, mk, "*", "*"))):
            if not os.path.isdir(d) or os.path.basename(d).startswith("_"):
                continue
            info_set, method = d.split(os.sep)[-2:]
            rows, cfg, vers, bcv = inventory_dir(d)
            for r in rows:
                detail.append({"market": mk, "info_set": info_set, "method": method, **r})
            df = pd.DataFrame(rows)
            summary.append({
                "market": mk, "info_set": info_set, "method": method, "months": len(df),
                "first": df["month"].min() if len(df) else None, "last": df["month"].max() if len(df) else None,
                "months_with_missing_days": int((df["missing_days"] != "").sum()) if len(df) else 0,
                "days_not_24_rows": int(df["days_not_24_rows"].sum()) if len(df) else 0,
                "dup_keys": int(df["dup_keys"].sum()) if len(df) else 0,
                "config_consistent": bool(df["config_matches_dir"].all()) if len(df) else False,
                "model_versions": len(vers), "backcast_versions": len(bcv),
                "versions_without_backcast": len(vers - bcv) if bcv else (len(vers) if os.path.isdir(os.path.join(d, "_backcast")) else None)})
            print(f"  {mk} {info_set:12s} {method:14s} {summary[-1]['months']:3d} 个月  "
                  f"缺日 {summary[-1]['months_with_missing_days']}  非 24 行日 {summary[-1]['days_not_24_rows']}  "
                  f"配置一致 {summary[-1]['config_consistent']}  版本 {len(vers)}  回算 {len(bcv)}")
    CM.write_csv(pd.DataFrame(summary), out, "cache_inventory_summary.csv")
    CM.write_csv(pd.DataFrame(detail), out, "cache_inventory_months.csv")
    return {"dirs": len(summary)}
