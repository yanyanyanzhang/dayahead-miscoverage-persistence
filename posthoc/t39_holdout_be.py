"""任务 39（v9.36 R136–R138a）：比利时确证。按 v9.35 冻结的全部规则，在比利时的两个组合上一次性运行。

组合：BE × {LEAR-QRA, TFT}，快照信息集。不在比利时数据上选择任何参数：
    · 小时步长与全部冻结参数沿用德国（T21.SOURCE["BE"] = "DE"；confirm_market params 步骤复制德国的冻结文件）；
    · 网格、折、选参规则、Δ、IS、用户层面的量与任务 33、36、37、38 完全相同，并直接调用这些任务的函数。

本任务把全部中间结果写入自己的输出目录，不依赖、也不覆盖 14 个组合的任务 33、36、37、38 输出。
复现核对（R143）：lag1 在 γ_lag = 0 时与 hour_only 逐元素一致；TFT 上冻结基准与 confirm_market 的 bench_deep 步骤
保存的 lu.npz 逐元素一致（任务 33 的 check_lu，严格）；LEAR-QRA 没有 lu.npz 时记为未核对。

确证假设（R138）：每个假设要求两个组合同时满足。
    C1  默认 ACI 的 Δ ≥ 2 pp，且按区间得分交叉拟合调参的 ACI 族 Δ ≥ 2 pp
    C2  前向 R_IS 的 Δ ≥ 2 pp；前向 R_COV 的 |Δ| ≤ 2 pp 且区间得分高于 R_IS
    C3  前向 R_B3 的 |Δ| ≤ 4 pp
    C4  lag1 族内 R_IS 的 |Δ| ≤ 2 pp，且相对 hour 族内 R_IS 的区间得分差点估计 ≤ 0、95% 区间下限 ≤ 0
本任务在 confirm_market.py 的封存步骤中运行；屏幕只打印进度，判定写入 verdict.json，由 confirm_market open 统一打开。
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import common as CM
from . import t21_hour_tuned as T21
from . import t33_benchmark_frontier as T33
from . import t36_forward_selection as T36
from . import t37_multiday_risk as T37
from . import t38_dependence_benchmarks as T38

MARKET = "BE"
BASES = ("lear_qra", "tft_full")
C_DELTA, C_REMOVE, C_BOUND = 2.0, 2.0, 4.0


def _target_none(s):
    t = s["target"]
    return t is None or (isinstance(t, float) and np.isnan(t)) or str(t) == "none"


def combo(base, sel_h, out, n_boot, checks, n_jobs=1):
    D0, D, s, ea, ee = CM.test_data(MARKET, base)
    chosen, prm, _ = T33.frozen_params(MARKET)
    T33.check_lag_zero(MARKET, base, D, prm, s, sel_h, checks)
    cfg, arr = T33.compute_combo(MARKET, base, D, s, ea, ee, sel_h, G=D["G"])
    rows, summ = T33.test_period_tables(MARKET, base, cfg, arr)
    T33.check_lu(MARKET, base, D0, D, chosen, prm, s, ea, ee, cfg, checks, strict=(base == "tft_full"))
    np.savez_compressed(os.path.join(out, f"daily_{MARKET}_{base}.npz"), **arr)
    c = pd.DataFrame(rows).sort_values("idx").reset_index(drop=True)
    t0, n = int(arr["test_start"]), arr["TR"].shape[2]
    T36.check_constant(arr, c, MARKET, base, t0, n, checks, "snapshot")
    ch, met, fdel, lag, theta = T36.evaluate_combo(MARKET, base, c, arr, "snapshot", n_boot)
    r37, ck37, S37, _ = T37.evaluate_combo(MARKET, base, c, arr, pd.DataFrame(ch), data=(D, s, ea, ee))
    checks += ck37
    cD, arrD = T38.compute_D(MARKET, base, D, s, ea, ee, n_jobs=n_jobs)
    np.savez_compressed(os.path.join(out, f"daily_D_{MARKET}_{base}.npz"), **arrD)
    cc, arrc = T38.combine(arr, c, arrD, cD)
    chD, metD, compD = T38.evaluate(MARKET, base, cc, arrc, n_boot)
    return {"rows": rows, "summ": summ, "choices": ch, "metrics": met, "fold_delta": fdel, "lag": lag,
            "theta": theta, "multiday": r37, "D_configs": cD, "D_choices": chD, "D_metrics": metD,
            "D_compare": compD}


def hypotheses(res):
    """res：{基础预测: combo() 的返回}。返回 R138 的逐条判定。"""
    per = {}
    for base, r in res.items():
        c = pd.DataFrame(r["rows"])
        aci = c[(c["family"] == "aci") & c["frozen"].astype(bool) & (c["frozen_kind"] == "frozen")]
        fam = [s for s in r["summ"] if s["set"] == "aci" and _target_none(s)]
        m = pd.DataFrame(r["metrics"])
        m = m[(m["set"] == "U0") & (m["sel_window"] == "expanding")].set_index("rule")
        lag = [x for x in r["lag"] if x["rule"] == "R_IS"][0]
        d_aci = float(aci["delta_pp"].iloc[0])
        d_fam = float(fam[0]["delta_eval_crossfit_pp"])
        per[base] = {
            "C1": {"aci_default_delta_pp": d_aci, "aci_tuned_delta_pp": d_fam,
                   "holds": bool(d_aci >= C_DELTA and d_fam >= C_DELTA)},
            "C2": {"R_IS_delta_pp": float(m.loc["R_IS", "delta_pp"]), "R_COV_delta_pp": float(m.loc["R_COV", "delta_pp"]),
                   "R_COV_cost_pct": float(m.loc["R_COV", "cost_vs_RIS_pct"]),
                   "holds": bool(m.loc["R_IS", "delta_pp"] >= C_DELTA and abs(m.loc["R_COV", "delta_pp"]) <= C_REMOVE
                                 and m.loc["R_COV", "cost_vs_RIS_pct"] > 0)},
            "C3": {"R_B3_delta_pp": float(m.loc["R_B3", "delta_pp"]), "R_B3_cost_pct": float(m.loc["R_B3", "cost_vs_RIS_pct"]),
                   "holds": bool(abs(m.loc["R_B3", "delta_pp"]) <= C_BOUND)},
            "C4": {"lag_delta_pp": float(lag["delta_lag1_pp"]), "is_diff_pct": float(lag["is_diff_pct"]),
                   "is_diff_lo": float(lag["is_diff_lo"]), "is_diff_hi": float(lag["is_diff_hi"]),
                   "holds": bool(abs(lag["delta_lag1_pp"]) <= C_REMOVE and lag["is_diff_pct"] <= 0
                                 and not (lag["is_diff_lo"] > 0))},
        }
    overall = {h: bool(all(per[b][h]["holds"] for b in per)) for h in ("C1", "C2", "C3", "C4")}
    return {"market": MARKET, "bases": list(per), "per_base": per, "holds": overall,
            "n_holds": int(sum(overall.values())), "complete": len(per) == len(BASES),
            "rule": "R138：每个假设要求 LEAR-QRA 与 TFT 同时满足；R138a 规定无论结果如何都报告"}


def run(markets, out, n_boot=T36.N_BOOT, n_jobs=1, **_):
    if list(markets) != [MARKET]:
        raise SystemExit("任务 39 只用于比利时：--markets BE")
    sel = T21.select_all([MARKET])[MARKET]["gamma_hour"]
    res, checks = {}, []
    for base in BASES:
        res[base] = combo(base, sel, out, n_boot, checks, n_jobs=n_jobs or 1)
        print(f"  {MARKET} {base}：完成")
    keys = ("rows", "summ", "choices", "metrics", "fold_delta", "lag", "theta", "multiday", "D_configs",
            "D_choices", "D_metrics", "D_compare")
    names = ("configs.csv", "family_summary.csv", "forward_choices.csv", "forward_metrics.csv", "fold_delta.csv",
             "lag_compare.csv", "lag_theta_by_fold.csv", "multiday_risk.csv", "d_configs.csv", "d_choices.csv",
             "d_forward_metrics.csv", "d_compare.csv")
    for k, name in zip(keys, names):
        CM.write_csv(pd.DataFrame([x for b in BASES for x in res[b][k]]), out, name)
    CM.write_csv(pd.DataFrame(checks), out, "checks.csv")
    v = hypotheses(res)
    v["hour_step_from"] = "DE"
    json.dump(v, open(os.path.join(out, "verdict.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2,
              default=float)
    print("比利时任务链完成；判定已写入 verdict.json，由 confirm_market.py open 统一打开。")
    return {"sealed": True}
