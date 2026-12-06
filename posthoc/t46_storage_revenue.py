"""任务 46（v9.37 补记 4，R159）：实验 A 次指标「日均净收益」的区间。报告补充，不改任何设定。

R152 已把日均净收益登记为实验 A 的次指标，任务 44 只输出了点估计。本任务用与任务 44 完全相同的区间、
储能模型与水值，重算四个序列（R_IS、R_B3、hour:R_IS、lag1:R_IS）在跨日与每日复位两种设定下的逐日现金，
再给出成对比较的 7 天块自助区间（14 个组合共用日期块，与任务 44 相同）。

    日均净收益   rev = (Σ_d 实际现金_d + 期末项) / T；期末项只在跨日版有：(期末电量 − 4) × v_T，与任务 44 相同
    成对差       pct = 100 × (rev_a / rev_b − 1)；eur = rev_a − rev_b（€/天）
    重抽样       同一组日期块；期末项在各次重抽样中保持不变（rev* = mean(实际现金[块]) + 期末项 / T）

强校验：每个组合、序列、设定的 rev 必须与任务 44 decisions.csv 的 carry_mean_revenue / reset_mean_revenue 一致
（相对误差 ≤ 1e-9），否则中止。判定与写法见补记 4 R159；比利时只作描述，不进入中位数。
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import common as CM
from . import t33_benchmark_frontier as T33
from . import t36_forward_selection as T36
from . import t37_multiday_risk as T37
from . import t42_dtaci as T42
from . import t44_decisions as T44

SEQS = ("U0:R_IS", "U0:R_B3", "hour:R_IS", "lag1:R_IS")
PAIRS = (("lag1:R_IS", "hour:R_IS"), ("U0:R_B3", "U0:R_IS"))
MODES = (("carry", True), ("reset", False))
RTOL = 1e-9


def revenue(real, term, T):
    return float((np.sum(real[:T]) + term) / T)


def pair_stats(ra, ta, rb, tb, T, boots):
    """(pct 点估计, pct 重抽样, eur 点估计, eur 重抽样)。ra、rb 为逐日实际现金；ta、tb 为期末项。"""
    a, b = revenue(ra, ta, T), revenue(rb, tb, T)
    pa, pb = [], []
    for i in boots:
        j = i[i < T]
        pa.append(float(np.mean(ra[j]) + ta / T))
        pb.append(float(np.mean(rb[j]) + tb / T))
    pa, pb = np.array(pa), np.array(pb)
    with np.errstate(divide="ignore", invalid="ignore"):
        pct_b = np.where(pb > 0, 100 * (pa / pb - 1), np.nan)
    return (100 * (a / b - 1) if b > 0 else np.nan), pct_b, a - b, pa - pb


def evaluate(mk, base, c, arr, choices, D, s, ea, ee, boots, checks, ref=None, days_limit=None):
    """返回 (逐序列行, 成对行, {(a, b, mode, unit): (点估计, 重抽样)})。"""
    t0, n = int(arr["test_start"]), arr["TR"].shape[2]
    nt = n - t0
    ch = T37.attach_fold_rel(choices[(choices["market"] == mk) & (choices["base"] == base)], arr)
    sel = {k: v for k, v in T37.sequences(c, ch, mk, base, nt).items() if k in SEQS}
    iv, y, ex = T44.get_intervals(mk, base, c, arr, sel, D, s, ea, ee, checks)
    v = T44.water_value(D["y"], ea, nt)
    T = nt if days_limit is None else min(days_limit, nt)
    cash, rows = {}, []
    for name, idx in sel.items():
        L = np.stack([iv[int(idx[d])][0][d] for d in range(nt)])
        U = np.stack([iv[int(idx[d])][1][d] for d in range(nt)])
        row = {"market": mk, "base": base, "sequence": name}
        for mode, carry in MODES:
            plan, real, short, trade, soc = T44.simulate(L, U, y, ex, v, carry, T)
            term = (soc[T - 1] - T44.SOC0) * v[T - 1] if carry else 0.0
            cash[(name, mode)] = (real, term)
            rv = revenue(real, term, T)
            row[f"{mode}_mean_revenue"] = rv
            row[f"{mode}_terminal_term"] = term
            if ref is not None:
                r0 = ref[(ref["market"] == mk) & (ref["base"] == base) & (ref["sequence"] == name)]
                ok = len(r0) == 1 and abs(rv - float(r0[f"{mode}_mean_revenue"].iloc[0])) <= RTOL * max(1.0, abs(rv))
                checks.append({"market": mk, "base": base, "idx": name, "check": f"{mode} 日均净收益 = 任务 44",
                               "status": "一致" if ok else "不一致"})
                if not ok:
                    raise SystemExit(f"{mk} {base} {name} {mode}：日均净收益与任务 44 不一致，中止")
        rows.append(row)
        print(f"    {mk} {base} {name}")
    per, prs = {}, []
    for a, b in PAIRS:
        for mode, _ in MODES:
            (ra, ta), (rb, tb) = cash[(a, mode)], cash[(b, mode)]
            p0, pB, e0, eB = pair_stats(ra, ta, rb, tb, T, boots)
            per[(a, b, mode, "pct")] = (p0, pB)
            per[(a, b, mode, "eur")] = (e0, eB)
            prs.append({"market": mk, "base": base, "a": a, "b": b, "mode": mode,
                        "pct": p0, "pct_lo": float(np.nanquantile(pB, 0.025)), "pct_hi": float(np.nanquantile(pB, 0.975)),
                        "eur_per_day": e0, "eur_lo": float(np.nanquantile(eB, 0.025)), "eur_hi": float(np.nanquantile(eB, 0.975))})
    return rows, prs, per


def verdict(table, pairs):
    """R159：只看 lag1:R_IS 对 hour:R_IS 的跨日版（主比较）；其余项只报告。"""
    k = ("lag1:R_IS", "hour:R_IS", "carry", "pct")
    kr = ("lag1:R_IS", "hour:R_IS", "reset", "pct")
    m = table[k]
    p = pd.DataFrame([r for r in pairs if r["market"] != "BE"])

    def counts(a, b, mode):
        q = p[(p["a"] == a) & (p["b"] == b) & (p["mode"] == mode)]
        return {"n_lo_above_0": int((q["pct_lo"] > 0).sum()), "n_hi_below_0": int((q["pct_hi"] < 0).sum()), "n": len(q)}

    main = bool(m["median"] > 0 and m["lo"] > 0)
    return {"rule": "v9.37 补记 4 R159",
            "main_text": main,
            "not_from_carrying": bool(main and m["median"] <= table[kr]["median"]),
            "lag1_carry": {**m, **counts("lag1:R_IS", "hour:R_IS", "carry")},
            "lag1_reset": {**table[kr], **counts("lag1:R_IS", "hour:R_IS", "reset")},
            "rb3_carry": {**table[("U0:R_B3", "U0:R_IS", "carry", "pct")], **counts("U0:R_B3", "U0:R_IS", "carry")},
            "rb3_reset": {**table[("U0:R_B3", "U0:R_IS", "reset", "pct")], **counts("U0:R_B3", "U0:R_IS", "reset")}}


def run(markets, out, days=None, n_boot=T36.N_BOOT, **_):
    import exp1 as E1
    d33, cfg = T33.load_t33()
    d36 = CM.latest_out("t36_forward_selection")
    d44 = CM.latest_out("t44_decisions")
    if d36 is None or d44 is None:
        raise SystemExit("须先有任务 36、44 的输出")
    choices = pd.read_csv(os.path.join(d36, "forward_choices.csv"), encoding="utf-8-sig")
    if "BE" in markets:
        choices = pd.concat([choices, pd.read_csv(os.path.join(T42.be_dir(), "forward_choices.csv"), encoding="utf-8-sig")],
                            ignore_index=True)
    ref = None if days is not None else pd.read_csv(os.path.join(d44, "decisions.csv"), encoding="utf-8-sig")
    rows, prs, checks, per = [], [], [], {}
    boots = None
    for mk, base in T42.cases(markets, cfg):
        c, arr = T42.load_case(mk, base, d33, cfg)
        _, D, s, ea, ee = CM.test_data(mk, base)
        if boots is None:
            boots = E1.boot_sets(arr["TR"].shape[2] - int(arr["test_start"]), n_boot, T36.BLOCK, seed=T36.SEED)
        r, p, b = evaluate(mk, base, c, arr, choices, D, s, ea, ee, boots, checks, ref, days)
        rows += r
        prs += p
        if mk != "BE":
            per[(mk, base)] = b
        print(f"  {mk} {base}：完成")
    CM.write_csv(pd.DataFrame(rows), out, "revenue.csv")
    CM.write_csv(pd.DataFrame(prs), out, "revenue_pairs.csv")
    CM.write_csv(pd.DataFrame(checks), out, "checks.csv")
    table = T44.median_table(per) if per else {}
    CM.write_csv(pd.DataFrame([{"a": k[0], "b": k[1], "mode": k[2], "unit": k[3], **v} for k, v in table.items()]),
                 out, "revenue_median.csv")
    json.dump(verdict(table, prs) if table else {}, open(os.path.join(out, "verdict.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2, default=float)
    print("结果已写入输出目录。按补记 4：运行完成后再打开。")
    return {"sealed": True, "trial": days is not None, "n_rows": len(rows)}
