"""任务 40（v9.36 R139）：不改变任何结论的报告改进。全部只作描述，不设判定阈值。

(a) 关键中位数的区间：表 4 各前向序列（U0 的 R_IS、R_COV、R_B4、R_B3；hour 与 lag1 族内 R_IS）的 Δ 中位数与代价中位数，
    7 天块自助 1,000 次。每次重抽样在 14 个组合上使用同一组日期块（各组合测试期日历相同），保留组合之间的相关；
    Δ 由逐日转移计数在所选日期上求和得到（转移来自真实的前一天，不在块接缝处制造转移）。
(b) 分侧持续性：前向 U0:R_IS、U0:R_B3、lag1:R_IS、hour:R_IS 与冻结 ACI 的下侧、上侧 Δ
    （下侧失误之后下侧再失误，上侧同理）。
(c) 分小时持续性：上述序列在每个交付小时的 Δ（只写入附录）。
(d) DDNN 敏感性：剔除 |y − 中位数| > 500 €/MWh 的时段后，重算 DDNN 两个组合上述序列的 Δ 与区间得分。
    被选中的配置用任务 33 的 run_config 重算（与任务 37 相同），重算结果须与逐日数组一致。

前向序列由任务 36 的函数按同一规则重新选出；复现核对（R143）：每条序列的 Δ 与 IS 与任务 36 forward_metrics.csv 一致。
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import common as CM
from . import sets as ST
from . import t23_temporal_effect as T23
from . import t33_benchmark_frontier as T33
from . import t36_forward_selection as T36

SEQS = (("U0", "R_IS"), ("U0", "R_COV"), ("U0", "R_B4"), ("U0", "R_B3"), ("hour", "R_IS"), ("lag1", "R_IS"))
SIDE_SEQS = (("U0", "R_IS"), ("U0", "R_B3"), ("lag1", "R_IS"), ("hour", "R_IS"))
DDNN_CUT = 500.0
LAG_KEY = "lag1_vs_hour:R_IS"     # 表 4 B 部分：lag1 相对只含小时项（v9.36 补记 8）
TOL_PP, TOL_REL = 1e-9, 1e-9


def forward_seqs(arr, c):
    """{(集合, 规则): (逐日配置下标, 前向序列)}，扩展窗口。"""
    days = pd.DatetimeIndex(pd.to_datetime(arr["days"]))
    t0, n = int(arr["test_start"]), arr["TR"].shape[2]
    fl = T36.folds(days, t0)
    M = T33.masks(c["family"].to_numpy())
    out = {}
    for st, rule in SEQS:
        ch = T36.choose(arr, c["family"].to_numpy(), M[st], rule, fl, "expanding")
        sel = T36.per_day_choice(ch, t0, n)
        out[(st, rule)] = (sel, T36.forward(arr, sel, t0))
    return out


def check_t36(mk, base, seqs, t36, checks):
    if t36 is None:
        if T33.REQUIRE_REFS:
            raise SystemExit("找不到任务 36 的 forward_metrics.csv：R143 要求先与其核对")
        return
    for (st, rule), (_, f) in seqs.items():
        d, _, _, is_ = T36.seq_stats(f)
        ref = t36[(t36["info_set"] == "snapshot") & (t36["market"] == mk) & (t36["base"] == base)
                  & (t36["set"] == st) & (t36["rule"] == rule) & (t36["sel_window"] == "expanding")]
        if len(ref) != 1:
            raise SystemExit(f"{mk} {base} {st}:{rule}：任务 36 中没有唯一对应行")
        dd = abs(d - float(ref["delta_pp"].iloc[0]))
        di = abs(is_ - float(ref["is"].iloc[0])) / max(1.0, abs(float(ref["is"].iloc[0])))
        ok = dd <= TOL_PP and di <= TOL_REL
        checks.append({"market": mk, "base": base, "check": f"任务 36：{st}:{rule}", "max_diff": max(dd, di),
                       "status": "一致" if ok else "不一致"})
        if not ok:
            raise SystemExit(f"{mk} {base} {st}:{rule}：与任务 36 不一致，按 R143 中止")


# ------------------------------------------------------------------ (a)
def case_boot(f, g, boots):
    """一个组合在每次重抽样下的 (Δ pp, 代价 %)。f 为序列，g 为其参照（R_IS）。"""
    tr = f["tr"]
    out = np.empty((len(boots), 2))
    for b, idx in enumerate(boots):
        d = T23.clustering(tr, idx)[0]
        cost = 100 * ((f["iss"][idx].sum() / f["isn"][idx].sum()) / (g["iss"][idx].sum() / g["isn"][idx].sum()) - 1)
        out[b] = (100 * d, cost)
    return out


def lag_vs_hour(seqs, boots):
    """lag1 的 R_IS 前向序列相对 hour 的 R_IS 前向序列：返回 (每次重抽样的 (Δ, 代价), (Δ, 代价) 点估计)。"""
    f, ref = seqs[("lag1", "R_IS")][1], seqs[("hour", "R_IS")][1]
    d, _, _, is_ = T36.seq_stats(f)
    _, _, _, is_r = T36.seq_stats(ref)
    return case_boot(f, ref, boots), (d, 100 * (is_ / is_r - 1))


def median_ci(per_case, point):
    """per_case：{组合: (B, 2)}；point：{组合: (Δ, 代价)}。返回中位数及其 95% 区间。"""
    keys = sorted(per_case)
    B = np.stack([per_case[k] for k in keys])          # (n_case, B, 2)
    med_b = np.nanmedian(B, axis=0)                    # (B, 2)
    P = np.array([point[k] for k in keys])
    return {"n_cases": len(keys), "delta_median_pp": float(np.median(P[:, 0])),
            "delta_lo": float(np.nanquantile(med_b[:, 0], 0.025)), "delta_hi": float(np.nanquantile(med_b[:, 0], 0.975)),
            "cost_median_pct": float(np.median(P[:, 1])),
            "cost_lo": float(np.nanquantile(med_b[:, 1], 0.025)), "cost_hi": float(np.nanquantile(med_b[:, 1], 0.975))}


# ------------------------------------------------------------------ (b)(c)
def side_hour_rows(mk, base, arr, sel, name):
    t0, n = int(arr["test_start"]), arr["TR"].shape[2]
    rows_t = np.arange(t0, n)
    V = arr["V"][t0:]
    out_side = {"market": mk, "base": base, "sequence": name}
    for side in ("lo", "hi", "any"):
        miss = arr[f"miss_{side}"][sel, rows_t, :]
        d = T23.clustering(T23.transitions(miss, V))[0]
        out_side[f"delta_{side}_pp"] = 100 * d
    miss = arr["miss_any"][sel, rows_t, :]
    hours = []
    for h in range(24):
        d = T23.clustering(T23.transitions(miss[:, h:h + 1], V[:, h:h + 1]))[0]
        hours.append({"market": mk, "base": base, "sequence": name, "hour": h + 1, "delta_pp": 100 * d})
    return out_side, hours


# ------------------------------------------------------------------ (d)
def ddnn_sensitivity(mk, base, arr, c, seqs, checks):
    _, D, s, ea, ee = CM.test_data(mk, base)
    chosen, prm, _ = T33.frozen_params(mk)
    y = D["y"][ea:ee]
    ex = np.asarray(D["exists"][ea:ee], bool) & np.isfinite(y)
    keep = ex & (np.abs(y - D["med"][ea:ee]) <= DDNN_CUT)
    t0 = int(arr["test_start"])
    cache, rows = {}, []
    for (st, rule), (sel, _) in seqs.items():
        for j in np.unique(sel):
            if j in cache:
                continue
            L, U, _ = T33.run_config(D, mk, chosen, prm, s, ea, c.loc[int(j)].to_dict())
            L, U = L[ea:ee], U[ea:ee]
            b = T33.day_block(L, U, y, ex)
            if not np.array_equal(b["any"], arr["miss_any"][int(j), t0:]):
                raise SystemExit(f"{mk} {base}：配置 {j} 重算的区间与任务 33 的逐日数组不一致，中止")
            cache[int(j)] = (L, U)
        n = len(sel)
        L = np.stack([cache[int(sel[d])][0][d] for d in range(n)])
        U = np.stack([cache[int(sel[d])][1][d] for d in range(n)])
        b = T33.day_block(L, U, y, keep)
        d_, _, _, is_ = T33.stats(b["tr"][None], b["iss"][None], b["isn"][None])
        rows.append({"market": mk, "base": base, "sequence": f"{st}:{rule}", "delta_pp": float(d_[0]),
                     "is": float(is_[0]), "n_slots_removed": int((ex & ~keep).sum())})
    checks.append({"market": mk, "base": base, "check": "DDNN 重算区间 = 任务 33 逐日数组", "status": "一致"})
    ref = {r["sequence"]: r["is"] for r in rows}
    for r in rows:
        r["cost_vs_RIS_pct"] = 100 * (r["is"] / ref["U0:R_IS"] - 1) if r["sequence"].startswith("U0") else np.nan
    return rows


# ------------------------------------------------------------------ 主流程
def run(markets, out, n_boot=T36.N_BOOT, **_):
    import exp1 as E1
    d33, cfg = T33.load_t33()
    d36 = CM.latest_out("t36_forward_selection")
    p36 = None if d36 is None else os.path.join(d36, "forward_metrics.csv")
    t36 = pd.read_csv(p36, encoding="utf-8-sig") if p36 and os.path.exists(p36) else None
    per, point, sides, hours, ddnn, checks = {}, {}, [], [], [], []
    boots, n_test = None, None
    for mk, base in T33.combos(cfg):
        if mk not in markets:
            continue
        c = T33.combo_cfg(cfg, mk, base)
        arr = T33.load_daily(os.path.join(d33, f"daily_{mk}_{base}.npz"))
        t0, n = int(arr["test_start"]), arr["TR"].shape[2]
        if n_test is None:
            n_test = n - t0
            boots = E1.boot_sets(n_test, n_boot, T36.BLOCK, seed=T36.SEED)
        elif n - t0 != n_test:
            raise SystemExit("各组合测试期长度不同，无法共用日期块")
        seqs = forward_seqs(arr, c)
        check_t36(mk, base, seqs, t36, checks)
        for (st, rule), (sel, f) in seqs.items():
            ref = seqs[(st, "R_IS")][1]
            key = f"{st}:{rule}"
            per.setdefault(key, {})[(mk, base)] = case_boot(f, ref, boots)
            d, _, _, is_ = T36.seq_stats(f)
            _, _, _, is_r = T36.seq_stats(ref)
            point.setdefault(key, {})[(mk, base)] = (d, 100 * (is_ / is_r - 1))
        per.setdefault(LAG_KEY, {})[(mk, base)], point.setdefault(LAG_KEY, {})[(mk, base)] = lag_vs_hour(seqs, boots)
        for st, rule in SIDE_SEQS:
            r, h = side_hour_rows(mk, base, arr, seqs[(st, rule)][0], f"{st}:{rule}")
            sides.append(r)
            hours += h
        j = T33.frozen_idx(c, "aci", "frozen")
        r, h = side_hour_rows(mk, base, arr, np.full(n - t0, j), "aci_frozen")
        sides.append(r)
        hours += h
        if base == "ddnn_jsu":
            ddnn += ddnn_sensitivity(mk, base, arr, c, seqs, checks)
        print(f"  {mk} {base}：完成")
    med = [{"sequence": k, **median_ci(per[k], point[k])} for k in per]
    for x, name in ((med, "median_ci.csv"), (sides, "side_delta.csv"), (hours, "hour_delta.csv"),
                    (ddnn, "ddnn_sensitivity.csv"), (checks, "checks.csv")):
        CM.write_csv(pd.DataFrame(x), out, name)
    json.dump({"t33_output": os.path.relpath(d33, CM.ROOT), "t36_output": None if d36 is None else os.path.relpath(d36, CM.ROOT)},
              open(os.path.join(out, "inputs.json"), "w"), indent=2)
    with pd.option_context("display.width", 200, "display.float_format", "{:.2f}".format):
        print(pd.DataFrame(med).to_string(index=False))
    return {"n_sequences": len(med)}
