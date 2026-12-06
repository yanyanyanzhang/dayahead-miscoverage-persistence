"""任务 2（R73 (a)）：降级 A 的全网格判定补上块 bootstrap 区间。

R2：一个组判为「误校准」须同时满足 |PICP_g − 90%| ≥ 2 个百分点，且 7 天块 bootstrap 95% 区间不含 90%；
判定对全部强在线基线及其全部超参数网格逐一执行。某个配置在所有 G_D 组上都不构成误校准 → 该配置使 A 触发。
原 exp1.py 只对冻结参数计算了区间；这里对网格中的每个配置重放校准（LEAR-QRA 缓存，scaled 口径，冻结的状态起点），
用与原运行相同的块 bootstrap（7 天、1000 次、种子 0）给出区间，并先复现冻结配置的原判定作为核对。
"""

from __future__ import annotations

import json

import pandas as pd

from . import common as CM


def judge(table, nom, gd):
    flagged = []
    for g in gd:
        r = table.get(g, {})
        if not r.get("n") or "ci_lo" not in r:
            continue
        if abs(r["picp"] - nom) >= 0.02 and not (r["ci_lo"] <= nom <= r["ci_hi"]):
            flagged.append(g)
    return flagged


def run(markets, out, n_boot=1000, block=7, **_):
    import exp1 as E1
    from bench_ext import check_lock
    rows, verdicts = [], []
    for mk in markets:
        check_lock(mk)
        fz = json.load(open(E1.freeze_path(mk, "scaled"), encoding="utf-8"))
        D0, D, s, ea, ee = CM.test_data(mk, "lear_qra")
        if D0["meta"]["qra_config_hash"] != fz["data"]["qra_config_hash"]:
            raise SystemExit("QRA 缓存与冻结参数时所用的不是同一套，拒绝运行")
        boots = E1.boot_sets(ee - ea, n_boot, block)
        gd = [g for g in E1.GD if g in D["G"]]          # 与 exp1 判定相同：含「全样本」
        nom = 1 - E1.ALPHA
        print(f"\n{mk}：强基线网格 × 块 bootstrap（{block} 天 × {n_boot}）")
        for m in E1.STRONG:
            configs = [(prm, prm == fz["chosen"][m]) for prm in E1.grid_for(m, "scaled")]
            if not any(c[1] for c in configs):
                configs.append((fz["chosen"][m], True))
            for prm, frozen in configs:
                L, U, _ = E1.run_method(m, prm, D, "scaled", s, ea)
                table, sm = E1.evaluate(L, U, D["y"], D["G"], ea, ee, boots=boots)
                fl = judge(table, nom, gd)
                rows.append({"market": mk, "method": m, "params": json.dumps(prm), "frozen": frozen,
                             "picp": sm["picp"], "wgce_gd": sm["wgce_gd"], "mpiw": sm["mpiw"],
                             "n_flagged": len(fl), "flagged_groups": ";".join(fl),
                             **{f"dev|{g}": table[g]["picp"] - nom for g in gd if table[g].get("n")},
                             **{f"ci|{g}": f"{table[g]['ci_lo']:.4f},{table[g]['ci_hi']:.4f}"
                                for g in gd if table[g].get("n")}})
                tag = "（冻结）" if frozen else ""
                print(f"  {m:18s} {json.dumps(prm):34s} G_D 最大偏差 {sm['wgce_gd']:5.1%}  "
                      f"误校准组 {fl if fl else '无'}{tag}")
        df = pd.DataFrame([r for r in rows if r["market"] == mk])
        frozen_ok = df[df["frozen"]]
        trig_frozen = bool((frozen_ok["n_flagged"] == 0).any())
        no_mis = df[df["n_flagged"] == 0]
        verdicts.append({"market": mk, "configs": len(df), "configs_without_miscalibrated_group": len(no_mis),
                         "A_frozen_params": "触发" if trig_frozen else "不触发",
                         "A_full_grid_R2": "触发" if len(no_mis) else "不触发",
                         "which": "; ".join(f"{r.method} {r.params}" for r in no_mis.itertuples())})
        print(f"  → 冻结参数：A {verdicts[-1]['A_frozen_params']}；全网格（R2 完整规则）：A {verdicts[-1]['A_full_grid_R2']}"
              f"（{len(no_mis)} / {len(df)} 个配置没有误校准组）")
    CM.write_csv(pd.DataFrame(rows), out, "grid_ci.csv")
    CM.write_csv(pd.DataFrame(verdicts), out, "verdict_A.csv")
    return {"verdicts": verdicts}
