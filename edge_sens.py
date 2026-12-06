"""
edge_sens.py — 冻结网格上选参落在边界时的敏感性分析（只导入锁定模块，不改变任何冻结选参）
==========================================================================================
    python edge_sens.py --market ES
    python edge_sens.py --market DE

背景：R7 规定「选中值落在可延伸边界上就外延一轮再冻结」。但候选集冻结（R12、R19）之后，
网格本身属于锁定代码，ES 的复验必须用同一份代码、同一个网格。两条规则在 ES 上冲突时的裁定
（v9.1 R25）：ES 的正式结果一律用冻结网格；落在可延伸边界上的选参，由本脚本做一轮外延的
敏感性分析，与正式结果并列报告，但不替换正式结果。

可延伸边界的判定（与 exp1 tune 的提示规则相同，另加两条排除）：
    · 数值参数、网格中至少 3 个取值、选中值是最小或最大值；
    · 排除 window：校准开发期起点只有 274 天的 QRA 历史（缓存始于 2019-10），
      选参区间分辨不了 365 天与更长的窗口，DE 也从未外延过窗口；
    · 排除已在 R17 外延过一轮的参数（aci 的 γ、收缩的 κ、MVP 的桶数与 η 倍数），不再外延。
外延一档 = 在下边界取一半、在上边界取两倍（与 R17 的做法一致）。多个参数同时落在边界时，
对这些参数取 {原值, 外延值} 的全部组合，其他参数固定在选中值。

输出：
    【一】校准开发期 IS：外延点是否优于冻结选参（即 R7 若适用会不会改选）；
    【二】若有外延点更优：在两个预览期上比较「冻结选参」与「外延最优」的联合 WGCE、
          联合平均偏差、MPIW、IS（预览，非正式结果）。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import itertools
import json
import os

import pandas as pd

import exp1 as E1

SKIP_PARAMS = {"window"}


def already_extended(name, k, score):
    """R17 的外延写在 exp1.GRID_EXT[口径] 里：该参数出现了基础网格之外的取值，即已外延过一轮。
    （只对 scaled 口径成立；additive 口径没有外延记录。）"""
    ext = E1.GRID_EXT.get(score, {}).get(name, [])
    base = {p[k] for p in E1.GRID.get(name, []) if k in p}
    return any(k in p and p[k] not in base for p in ext)


def edge_params(name, chosen, grid, score="scaled"):
    """返回 [(参数, 外延值, 说明)]；外延值为 None 表示不外延。"""
    out = []
    for k, v in chosen.items():
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            continue
        vals = sorted({p[k] for p in grid if k in p and isinstance(p[k], (int, float))})
        if len(vals) <= 2 or v not in (vals[0], vals[-1]):
            continue
        side = "下" if v == vals[0] else "上"
        if k in SKIP_PARAMS:
            out.append((k, None, f"{k}={v} 落在{side}边界：窗口受历史长度限制，不外延"))
        elif already_extended(name, k, score):
            out.append((k, None, f"{k}={v} 落在{side}边界：R17 已外延过一轮，不再外延"))
        else:
            ext = v / 2 if side == "下" else v * 2
            ext = int(ext) if isinstance(v, int) and float(ext).is_integer() else ext
            out.append((k, ext, f"{k}={v} 落在{side}边界 → 外延 {ext}"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", default="ES")
    ap.add_argument("--score", default="scaled", choices=["scaled", "additive"])
    a = ap.parse_args()
    if os.path.exists(E1.LOCK):
        lk = json.load(open(E1.LOCK, encoding="utf-8"))
        diff = [f for f in E1.SOURCES if E1._sources().get(f) != lk["sources"].get(f)]
        if diff:
            raise SystemExit(f"候选集冻结后以下代码已改动：{diff}，拒绝运行")
    p = E1.freeze_path(a.market, a.score)
    if not os.path.exists(p):
        raise SystemExit(f"没有 {p}")
    fz = json.load(open(p, encoding="utf-8"))
    D0 = E1.load_data(a.market)
    if D0["meta"]["qra_config_hash"] != fz["data"]["qra_config_hash"]:
        raise SystemExit("QRA 缓存与冻结参数时所用的不是同一套，拒绝运行")
    s, e = D0["bounds"]["calib"]
    days = D0["days"]
    print(f"边界敏感性  {a.market}  分数 {a.score}  选参区间 {days[s].date()}..{days[e - 1].date()}  "
          f"（冻结选参不变；本结果只作敏感性报告）\n")

    Dc = E1.cut(D0, e)
    rows, winners = [], {}
    print("【一】校准开发期 IS")
    for name, chosen in fz["chosen"].items():
        grid = E1.grid_for(name, a.score)
        edges = edge_params(name, chosen, grid, a.score)
        if not edges:
            continue
        for _, _, note in edges:
            print(f"  {name:20s} {note}")
        ext = [(k, x) for k, x, _ in edges if x is not None]
        if not ext:
            continue
        combos = []
        for vals in itertools.product(*[(chosen[k], x) for k, x in ext]):
            prm = dict(chosen)
            prm.update({k: v for (k, _), v in zip(ext, vals)})
            combos.append(prm)
        res = []
        for prm in combos:
            L, U, _ = E1.run_method(name, prm, Dc, a.score, s, s)
            _, sm = E1.evaluate(L, U, Dc["y"], {"全样本": Dc["G"]["全样本"]}, s, e)
            tag = "冻结选参" if prm == chosen else "外延点"
            res.append((sm["is"], prm, tag))
            rows.append({"method": name, "params": json.dumps(prm), "tag": tag, "is_calib": sm["is"],
                         "picp_calib": sm["picp"], "mpiw_calib": sm["mpiw"]})
            print(f"    {tag:6s} {json.dumps(prm):60s} IS {sm['is']:7.2f}  PICP {sm['picp']:.1%}  "
                  f"MPIW {sm['mpiw']:6.2f}")
        best = min(res, key=lambda r: r[0])
        if best[2] == "外延点":
            gain = min(r[0] for r in res if r[2] == "冻结选参") - best[0]
            print(f"    → 若按 R7 外延，会改选 {json.dumps(best[1])}（IS 低 {gain:.2f}）")
            winners[name] = best[1]
        else:
            print("    → 外延点不优于冻结选参，R7 即使适用也不改选")

    if winners:
        print("\n【二】预览期：冻结选参 vs 外延最优（预览，非正式结果）")
        for period in ("calib", "warmup"):
            ea, ee = D0["bounds"][period]
            D = E1.cut(D0, ee)
            print(f"  {period}  {days[ea].date()}..{days[ee - 1].date()}")
            for name, prm_ext in winners.items():
                for tag, prm in (("冻结选参", fz["chosen"][name]), ("外延最优", prm_ext)):
                    L, U, _ = E1.run_method(name, prm, D, a.score, s, ea)
                    _, sm = E1.evaluate(L, U, D["y"], D["G"], ea, ee)
                    rows.append({"method": name, "params": json.dumps(prm), "tag": f"{tag}@{period}",
                                 **{k: sm[k] for k in ("wgce_joint", "joint_mean", "wgce_hour", "wgce_gd",
                                                       "mpiw", "is", "picp")}})
                    print(f"    {name:18s} {tag:6s} 联合 WGCE {sm['wgce_joint']:5.1%}  联合均 {sm['joint_mean']:5.1%}"
                          f"  逐小时 {sm['wgce_hour']:5.1%}  G_D {sm['wgce_gd']:5.1%}  MPIW {sm['mpiw']:6.2f}"
                          f"  IS {sm['is']:6.2f}")

    run = os.path.join(E1.ROOT, "data", "meta", "runs",
                       f"edge_sens_{a.market}_{a.score}_{_dt.datetime.now():%Y%m%d_%H%M%S}")
    os.makedirs(run, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(run, "edge_sens.csv"), index=False, encoding="utf-8-sig")
    print(f"\n结果 → {os.path.relpath(run, E1.ROOT)}")


if __name__ == "__main__":
    main()
