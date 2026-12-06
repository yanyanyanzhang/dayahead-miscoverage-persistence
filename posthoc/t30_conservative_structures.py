"""任务 30（v9.33 R120）：保守信息集上的反馈结构对照。见 docs/protocol_v9.33.md。

保守信息集（风电、光伏取前一交付日的预测，状态组由同一保守面板重建，与任务 3 相同的 patched_loader）上，
在 DE、ES 的 TFT 与 LEAR-QRA 上重放：ACI、AgACI、只含小时项（快照开发期选定步长，与全部方法相同地沿用快照参数）、
共享截距、main[G_D]、嵌套结构；报告 Δ、覆盖、宽度、IS、五组最大偏差，Δ 的成对 7、14、28 天块自助区间与 IS 的 DM 检验。
FR 没有保守信息集的缓存，不计算。

复现核对：TFT 上 ACI 与 main[G_D] 与任务 3 移入的 bench_deep_tft_full@cons 运行的 lu.npz 逐元素一致；
LEAR-QRA 上与任务 3 移入的 bench_base_lear_qra@cons 运行的 summary.csv 一致。找到参照而不一致即中止；
找不到任务 3 的输出时只记录「未核对」（结果照常输出，论文中注明）。
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd

from . import common as CM
from . import t03_conservative as T03
from . import t20_hour_only as T20
from . import t21_hour_tuned as T21
from . import t23_temporal_effect as T23
from . import t24_descriptive_checks as T24
from . import t29_v12_checks as T29

MARKETS_OK = ("DE", "ES")
BASES = ("tft_full", "lear_qra")
BLOCKS = (7, 14, 28)
N_BOOT, SEED = 1000, 0
COMPARISONS = {"shared_vs_hour_tuned": (T29.SHARED, T29.HOUR), "gd_vs_shared": (T29.GD, T29.SHARED),
               "nested_vs_shared": (T29.NESTED, T29.SHARED), "shared_vs_aci": (T29.SHARED, T29.ACI),
               "agaci_vs_aci": (T29.AGACI, T29.ACI), "agaci_vs_shared": (T29.AGACI, T29.SHARED)}


def conservative_data(mk, base):
    """与 CM.test_data 相同的切分，只是数据由保守预测缓存 + 保守面板分组给出。"""
    import exp1 as E1
    D0 = T03.patched_loader(E1.load_data)(mk, info_set="conservative", method=base)
    s = D0["bounds"]["calib"][0]
    ea, ee = D0["bounds"]["test"]
    return D0, dict(E1.cut(D0, ee)), s, ea, ee


def find_t03_run(pattern):
    d = CM.latest_out("t03_conservative")
    if d is None:
        return None
    hits = sorted(glob.glob(os.path.join(d, pattern)))
    return hits[-1] if hits else None


def check(mk, base, LU, D, ea, ee, checks):
    import exp1 as E1
    from . import t22_ddnn_pipeline as T22
    if base == "tft_full":
        run = find_t03_run(f"bench_deep_tft_full@cons_{mk}_*_posthoc")
        p = None if run is None else os.path.join(run, "lu.npz")
        if p is None or not os.path.exists(p):
            checks.append({"market": mk, "base": base, "check": "任务 3 lu.npz", "status": "未找到，未核对"})
            return
        lu = CM.load_lu(p)
        for m in (T29.ACI, T29.GD):
            i = lu["methods"].index(m)
            okL, dL = T20.same_intervals(LU[m][0][ea:ee], lu["L"][i])
            okU, dU = T20.same_intervals(LU[m][1][ea:ee], lu["U"][i])
            checks.append({"market": mk, "base": base, "method": m, "check": "任务 3 lu.npz", "max_diff": max(dL, dU),
                           "status": "一致" if okL and okU else "不一致"})
            if not (okL and okU):
                raise SystemExit(f"{mk} TFT @cons {m}：与任务 3 的区间不一致，按 R120 中止")
    else:
        run = find_t03_run(f"bench_base_lear_qra@cons_{mk}_*_posthoc")
        p = None if run is None else os.path.join(run, "summary.csv")
        if p is None or not os.path.exists(p):
            checks.append({"market": mk, "base": base, "check": "任务 3 summary.csv", "status": "未找到，未核对"})
            return
        ok, rep = T22.reproduction({T29.ACI: LU[T29.ACI], E1.MAIN: LU[T29.GD]}, D, ea, ee, p)
        checks.append({"market": mk, "base": base, "check": "任务 3 summary.csv",
                       "max_diff": float(rep["abs_diff"].max()), "status": "一致" if ok else "不一致"})
        if not ok:
            raise SystemExit(f"{mk} LEAR-QRA @cons：与任务 3 的 summary.csv 不一致，按 R120 中止")


def verdict(pairs):
    """R120：「共享 − 只含小时项」的 7 天块区间上界 < 0 的组合数；4 个组合中至少 3 个时写「在保守信息集上成立」。"""
    x = pairs[(pairs["block"] == 7) & (pairs["comparison"] == "shared_vs_hour_tuned")]
    k = int((x["hi_pp"] < 0).sum())
    return {"n": len(x), "n_shared_below_hour": k,
            "wording": "holds on the conservative information set" if len(x) and k >= max(len(x) - 1, 1)
            else "report per combination as a limitation"}


def run(markets, out, n_boot=N_BOOT, **_):
    import exp1 as E1
    mks = [m for m in markets if m in MARKETS_OK]
    sel_h = T21.select_all(mks) if mks else {}
    rows, pairs, dms, checks = [], [], [], []
    for mk in markets:
        if mk not in MARKETS_OK:
            checks.append({"market": mk, "check": "数据", "status": "无保守信息集缓存，不计算"})
            continue
        for base in BASES:
            D0, D, s, ea, ee = conservative_data(mk, base)
            LU, _ = T29.intervals(mk, D, s, ea, sel_h[mk]["gamma_hour"])
            check(mk, base, LU, D, ea, ee, checks)
            y = D["y"][ea:ee]
            V = np.asarray(D["exists"][ea:ee], bool) & np.isfinite(y)
            G = {g: np.asarray(v[ea:ee], bool) for g, v in D["G"].items()}
            trans, daily = {}, {}
            for m, (L, U) in LU.items():
                anym, _, _, ok = T29.tail_miss(L[ea:ee], U[ea:ee], y, V)
                trans[m] = T23.transitions(anym, ok)
                r, daily[m] = T20.metrics(mk, base, m, L[ea:ee], U[ea:ee], y, V, G)
                sg = T24.group_rows(L[ea:ee], U[ea:ee], y, V, G, ["全样本"] + list(E1.CAL_AXES))
                d, p01, p11 = T23.clustering(trans[m])
                rows.append({**r, "base": base, "info_set": "conservative", "delta_pp": 100 * d,
                             "p01_pct": 100 * p01, "p11_pct": 100 * p11, **T29.gd_summary(sg),
                             **{f"dev_{x['group']}": x["dev_pp"] for x in sg}})
            for blk in BLOCKS:
                boots = E1.boot_sets(ee - ea, n_boot, blk, seed=SEED)
                for key, (a, b) in COMPARISONS.items():
                    dd, lo, hi = T23.paired_ci(trans[a], trans[b], boots)
                    pairs.append({"market": mk, "base": base, "block": blk, "comparison": key, "a": a, "b": b,
                                  "delta_diff_pp": 100 * dd, "lo_pp": 100 * lo, "hi_pp": 100 * hi})
            for key, (a, b) in COMPARISONS.items():
                dms.append({**T20.dm_row(mk, base, a, b, daily[a], daily[b]), "comparison": key})
            print(f"  {mk} {base} @cons：完成")
    df, pr, dm = pd.DataFrame(rows), pd.DataFrame(pairs), pd.DataFrame(dms)
    for x, name in ((df, "conservative_metrics.csv"), (pr, "conservative_paired.csv"), (dm, "conservative_dm.csv"),
                    (pd.DataFrame(checks), "checks.csv")):
        CM.write_csv(x, out, name)
    v = verdict(pr) if len(pr) else {"n": 0}
    json.dump(v, open(os.path.join(out, "verdict.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2,
              default=float)
    if len(df):
        with pd.option_context("display.width", 220, "display.float_format", "{:.2f}".format):
            print(df[["market", "base", "method", "delta_pp", "gd5_max_pp", "wgce_joint_pp", "mpiw", "is"]]
                  .to_string(index=False))
    print(json.dumps(v, ensure_ascii=False, indent=1, default=float))
    return {"n_rows": len(df), "verdict": v}
