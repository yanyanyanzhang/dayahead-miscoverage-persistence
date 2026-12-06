"""任务 3（R68 (c)）：保守信息集分支改由保守面板构造 G_D（及 G_L 交集），按冻结参数重放。

原实现：exp1.load_data 只把 info_set 传给预测缓存，分组始终读快照面板，于是 @cons 运行实际是
「保守基础预测 + 快照分组」。这里在本进程内包一层 load_data：基础预测、ε、日期等仍由原函数给出，
只把 D["G"] 换成由 dataset.load_panel(market, "conservative") 重建的分组（同一 make_table1.build_groups）。
先做两项核对：用快照面板重建的分组必须与原 load_data 逐元素相同；报告保守与快照分组在测试期的成员差异。
然后原样调用 bench_deep（TFT 完整版）与 bench_base（LEAR-QRA）的保守分支，新运行目录移入本任务输出目录。
锁定文件不改；原 @cons 运行目录不动。
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd

from . import common as CM


def groups_from_panel(panel, days, exists):
    """与 exp1.load_data 中的分组段逐行一致。"""
    import exp1 as E1
    import make_table1 as MT
    panel = panel[~panel["dst_dup"].astype(bool)].copy()
    masks, _, _ = MT.build_groups(panel, None, "rolling", 90, 90)
    ld = pd.to_datetime(panel["local_date"].astype(str))
    pos = pd.DatetimeIndex(days).get_indexer(ld)
    ph = panel["delivery_hour"].to_numpy()
    keep = pos >= 0
    G = {"全样本": exists.copy()}
    for name in E1.GD[1:] + E1.GE:
        if name not in masks:
            continue
        g = np.zeros((len(days), 24), bool)
        g[pos[keep], ph[keep]] = masks[name].to_numpy(dtype=bool)[keep]
        G[name] = g & exists
    return G


def patched_loader(orig):
    import dataset as DS

    def load_data(market, info_set="snapshot", method="lear_qra"):
        D = orig(market, info_set=info_set, method=method)
        if info_set == "conservative":
            panel = DS.load_panel(market, info_set="conservative", drop_dst_dup=False)
            D["G"] = groups_from_panel(panel, D["days"], D["exists"])
            D["meta"]["group_info_set"] = "conservative"
        return D
    return load_data


def self_check(market):
    import dataset as DS
    import exp1 as E1
    D = E1.load_data(market, method="lear_qra")
    G2 = groups_from_panel(DS.load_panel(market, info_set="snapshot"), D["days"], D["exists"])
    bad = [g for g in D["G"] if g not in G2 or not np.array_equal(D["G"][g], G2[g])]
    if bad:
        raise SystemExit(f"{market}：用快照面板重建的分组与 exp1.load_data 不一致：{bad}")
    Gc = groups_from_panel(DS.load_panel(market, info_set="conservative"), D["days"], D["exists"])
    ea, ee = D["bounds"]["test"]
    rows = []
    any_change = np.zeros_like(D["exists"][ea:ee])
    for g in E1.GD[1:]:
        if g in D["G"]:
            ch = D["G"][g][ea:ee] != Gc[g][ea:ee]
            any_change |= ch
            rows.append({"market": market, "group": g, "n_snapshot": int(D["G"][g][ea:ee].sum()),
                         "n_conservative": int(Gc[g][ea:ee].sum()), "membership_changed": int(ch.sum())})
    rows.append({"market": market, "group": "至少一轴改变", "membership_changed": int(any_change.sum()),
                 "n_snapshot": int(D["exists"][ea:ee].sum())})
    for g in E1.GE:
        if g in D["G"] and not np.array_equal(D["G"][g], Gc[g]):
            raise SystemExit(f"{market}：G_E 组 {g} 在两个信息集下不同，与设计不符")
    return rows


def compare(new_dir, pattern, out_rows, label):
    olds = sorted(glob.glob(os.path.join(CM.RUNS, pattern)))
    if not olds or not new_dir:
        return
    o = pd.read_csv(os.path.join(olds[-1], "summary.csv"), index_col=0, encoding="utf-8-sig")
    n = pd.read_csv(os.path.join(new_dir, "summary.csv"), index_col=0, encoding="utf-8-sig")
    for m in n.index:
        if m in o.index:
            out_rows.append({"run": label, "method": m, **{f"{k}_orig": o.loc[m, k] for k in
                                                           ("wgce_joint", "wgce_gd", "joint_mean", "is", "mpiw")},
                             **{f"{k}_posthoc": n.loc[m, k] for k in ("wgce_joint", "wgce_gd", "joint_mean", "is", "mpiw")}})


def run(markets, out, **_):
    import bench_base as BB
    import bench_deep as BD
    import exp1 as E1
    chk, comp = [], []
    for mk in markets:
        chk += self_check(mk)
        print(f"  {mk}：快照分组重建核对通过；测试期至少一轴改变的时段 {chk[-1]['membership_changed']}")
    CM.write_csv(pd.DataFrame(chk), out, "membership_change.csv")
    orig = E1.load_data
    E1.load_data = patched_loader(orig)
    try:
        for mk in markets:
            with CM.capture_new_runs(out) as moved:
                BD.main(["--market", mk, "--base", "tft_full", "--period", "test", "--confirm-test",
                         "--info-set", "conservative", "--save-lu"])
            deep = next((d for d in moved if "bench_deep_tft_full@cons" in d), None)
            compare(deep, f"bench_deep_tft_full@cons_{mk}_scaled_test_*", comp, f"{mk} TFT 完整版 @cons")
            with CM.capture_new_runs(out) as moved:
                BB.cmd_run(argparse.Namespace(cmd="run", market=mk, base="lear_qra", score="scaled",
                                              params="frozen", period="test", block=7, n_boot=1000, force=False,
                                              confirm_test=True, info_set="conservative"))
            lear = next((d for d in moved if "bench_base_lear_qra@cons" in d), None)
            compare(lear, f"bench_base_lear_qra@cons_{mk}_scaled_frozen_test_*", comp, f"{mk} LEAR-QRA @cons")
    finally:
        E1.load_data = orig
    CM.write_csv(pd.DataFrame(comp), out, "orig_vs_posthoc.csv")
    return {"n_compared": len(comp)}
