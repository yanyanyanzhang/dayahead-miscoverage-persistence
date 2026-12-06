"""任务 8（R68 (g)）：「最好的对照」改为全部非主算法的校准方法，用已有 summary.csv 重汇总。

对照集合 = 运行中出现的全部方法，去掉原始分位（raw、raw_qr、ddnn_raw）与主算法族（main[…]、mgoqt_*）。
原 summarize_preview 的固定名单漏掉了 rolling CQR、MVP 等，这里同时列出旧名单下的结果以便对照。
只读原运行目录（runs/ 顶层、严格命名、同一标签取时间戳最新者），不重跑任何校准。
"""

from __future__ import annotations

import glob
import os
import re

import pandas as pd

from . import common as CM

RAW = {"raw", "raw_qr", "ddnn_raw"}
OLD_LIST = ["shrink[G_D+G_L]", "aci_asym", "brusaferri", "cpid_tuned", "mondrian_asym", "mondrian_vol_asym",
            "mondrian_ramp_asym", "mondrian_netimp_asym"]


def is_main(m):
    return m.startswith("main[") or m.startswith("mgoqt")


def latest(pattern, regex):
    best = {}
    for d in glob.glob(os.path.join(CM.RUNS, pattern)):
        mm = re.match(regex, os.path.basename(d))
        if mm and os.path.exists(os.path.join(d, "summary.csv")):
            key = mm.group(1)
            if key not in best or mm.group(2) > best[key][0]:
                best[key] = (mm.group(2), d)
    return {k: v[1] for k, v in best.items()}


def summarize_dir(d, main):
    s = pd.read_csv(os.path.join(d, "summary.csv"), index_col=0, encoding="utf-8-sig")
    comps = [m for m in s.index if m not in RAW and not is_main(m)]
    best = min(comps, key=lambda m: s.loc[m, "wgce_joint"])
    old = [m for m in OLD_LIST if m in s.index]
    best_old = min(old, key=lambda m: s.loc[m, "wgce_joint"]) if old else None
    r = s.loc[main]
    return {"main_wgce_joint": r["wgce_joint"], "main_joint_mean": r["joint_mean"],
            "best_comparator": best, "best_wgce_joint": s.loc[best, "wgce_joint"],
            "best_comparator_old_list": best_old, "best_old_wgce_joint": s.loc[best_old, "wgce_joint"] if best_old else None,
            "main_better": bool(r["wgce_joint"] < s.loc[best, "wgce_joint"]),
            "n_comparators": len(comps)}


def run(markets, out, **_):
    rows = []
    for mk in markets:
        sets = {}
        sets.update({f"bench_deep {k}": v for k, v in latest(
            f"bench_deep_*_{mk}_scaled_test_*", rf"^bench_deep_(.+)_{mk}_scaled_test_(\d{{8}}_\d{{6}})$").items()})
        sets.update({f"bench_base {k}": v for k, v in latest(
            f"bench_base_*_{mk}_scaled_*_test_*", rf"^bench_base_(.+_{mk}_scaled_.+)_test_(\d{{8}}_\d{{6}})$").items()})
        try:
            sets["exp1 lear_qra"] = CM.find_exp1(mk)
        except SystemExit:
            pass
        for label, d in sorted(sets.items()):
            s = pd.read_csv(os.path.join(d, "summary.csv"), index_col=0, encoding="utf-8-sig")
            main = "main[G_D+G_L]" if "main[G_D+G_L]" in s.index else ("mgoqt_dual_asym" if "mgoqt_dual_asym" in s.index else None)
            if main is None:
                continue
            rows.append({"market": mk, "setting": label, "run": os.path.basename(d), **summarize_dir(d, main)})
    df = pd.DataFrame(rows)
    CM.write_csv(df, out, "best_comparator.csv")
    for mk in markets:
        sub = df[df["market"] == mk]
        changed = sub[sub["best_comparator"] != sub["best_comparator_old_list"]]
        print(f"  {mk}：{len(sub)} 个设定，主算法更好 {int(sub['main_better'].sum())}，"
              f"更差 {int((~sub['main_better']).sum())}；最好对照因名单补全而改变的设定 {len(changed)} 个")
        for r in changed.itertuples():
            print(f"     {r.setting:40s} {r.best_comparator_old_list} {r.best_old_wgce_joint:.4%} → "
                  f"{r.best_comparator} {r.best_wgce_joint:.4%}")
    return {"rows": len(df)}
