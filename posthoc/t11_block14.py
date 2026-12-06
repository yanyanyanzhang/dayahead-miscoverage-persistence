"""任务 11（R68 (i)）：主判定的成对比较补 14 天块 bootstrap（稳健性；方案 4.2 原已写明）。

两个判定对象与原判定相同：
    实验 1（LEAR-QRA）：主算法 mgoqt_dual_asym 对 {Mondrian 族, 收缩} 中联合 WGCE 最好者（R11）；
    主骨干（TFT 完整版）：main[G_D+G_L] 对 {Mondrian 族, shrink[G_D+G_L]} 中联合 WGCE 最好者（R30 (a)）。
同时用 7 天块重算一次，用来核对与原日志一致；B 的判定不因 14 天块结果改变，只作稳健性报告。
"""

from __future__ import annotations

import json

import pandas as pd

from . import common as CM


def paired_rows(E1, la, lb, y, G, a, e, label, comp, blocks, n_boot):
    rows = []
    for b in blocks:
        boots = E1.boot_sets(e - a, n_boot, b)
        r = E1.paired_compare(la, lb, y, G, a, e, boots)
        for k in ("joint", "joint_mean", "is", "mpiw"):
            d, lo, hi = r[k]
            rows.append({"setting": label, "comparator": comp, "block": b, "metric": k, "diff": d, "lo": lo, "hi": hi,
                         "excludes_0": not (lo <= 0 <= hi)})
        st, pv, _ = r["dm"]
        rows.append({"setting": label, "comparator": comp, "block": b, "metric": "dm", "diff": st, "lo": pv})
    return rows


def run(markets, out, n_boot=1000, **_):
    import exp1 as E1
    rows = []
    for mk in markets:
        fz = json.load(open(E1.freeze_path(mk, "scaled"), encoding="utf-8"))
        D0, D, s, ea, ee = CM.test_data(mk, "lear_qra")
        LU, summ = {}, {}
        for m in list(E1.MONDRIAN) + ["shrink_asym", E1.MAIN]:
            L, U, _ = E1.run_method(m, fz["chosen"][m], D, "scaled", s, ea)
            LU[m] = (L, U)
            summ[m] = E1.evaluate(L, U, D["y"], D["G"], ea, ee)[1]["wgce_joint"]
        comp = min(list(E1.MONDRIAN) + ["shrink_asym"], key=summ.get)
        rows += paired_rows(E1, LU[E1.MAIN], LU[comp], D["y"], D["G"], ea, ee, f"{mk} 实验 1 LEAR-QRA", comp,
                            (7, 14), n_boot)
        lu = CM.load_lu(CM.find_original("tft_full", mk, None))
        Dt0, *_ = CM.test_data(mk, "tft_full")
        G = CM.groups_on(Dt0, lu["days"])
        T = len(lu["days"])
        idx = {m: i for i, m in enumerate(lu["methods"])}
        cands = ["mondrian_asym", "mondrian_vol_asym", "mondrian_ramp_asym", "mondrian_netimp_asym", "shrink[G_D+G_L]"]
        ev = {m: E1.evaluate(lu["L"][idx[m]], lu["U"][idx[m]], lu["y"], G, 0, T)[1]["wgce_joint"] for m in cands}
        comp = min(cands, key=ev.get)
        main = "main[G_D+G_L]"
        rows += paired_rows(E1, (lu["L"][idx[main]], lu["U"][idx[main]]), (lu["L"][idx[comp]], lu["U"][idx[comp]]),
                            lu["y"], G, 0, T, f"{mk} 主骨干 TFT", comp, (7, 14), n_boot)
    df = pd.DataFrame(rows)
    CM.write_csv(df, out, "block14.csv")
    with pd.option_context("display.width", 200, "display.float_format", "{:+.4f}".format):
        print(df[df["metric"].isin(["joint", "joint_mean", "dm"])].to_string(index=False))
    return {"rows": len(df)}
