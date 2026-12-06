"""任务 43（v9.37 R148–R150）：补救的高阶依赖、PID 诊断与敏感性。全部只作描述，不进入判定。

R148   默认 ACI、R_IS、R_B3、hour:R_IS、lag1:R_IS 的 Δ_k（k = 1…7），定义与表 B4 相同。
R149   失误后与命中后，次日区间宽度的平均变化（基础区间宽度的倍数）：hour、lag1、cpid_sc 的 R_IS 前向序列。
R150a  表 4 中位数区间与表 B14 区间在 14 天、28 天块下重算。
R150b  ACI 水平越界时不用历史极值：把阈值放到历史分数范围之外（极值加一个全距），德国 MLP、DDNN 的默认 ACI。
"""

from __future__ import annotations

import math
import os

import numpy as np
import pandas as pd

from . import common as CM
from . import t23_temporal_effect as T23
from . import t33_benchmark_frontier as T33
from . import t36_forward_selection as T36
from . import t37_multiday_risk as T37
from . import t38_dependence_benchmarks as T38
from . import t40_reporting as T40
from . import t42_dtaci as T42

KS = tuple(range(1, 8))
BLOCKS = (14, 28)
SEQ_NAMES = ("aci_frozen", "U0:R_IS", "U0:R_B3", "hour:R_IS", "lag1:R_IS")
ACI_CASES = (("DE", "mlp_full"), ("DE", "ddnn_jsu"))


def delta_k(miss, V, k):
    """相隔 k 天的持续性（pp）。"""
    a, b, ok = miss[:-k], miss[k:], V[:-k] & V[k:]
    a1, a0 = a & ok, ~a & ok
    return 100 * (float(b[a1].mean()) - float(b[a0].mean()))


def width_response(width, V, base_width, miss):
    """失误后减命中后：次日宽度变化的平均差（基础区间宽度的倍数）。"""
    w = width.astype(float)
    dw = (w[1:] - w[:-1]) / base_width[1:]
    ok = V[1:] & V[:-1] & np.isfinite(dw) & (base_width[1:] > 0)
    m = miss[:-1]
    return float(dw[ok & m].mean()), float(dw[ok & ~m].mean())


def _wide_q(s, a):
    """calib._level_q 的越界变体：越界时取历史范围之外的值。未越界时与原函数相同。"""
    s = s[np.isfinite(s)]
    n = len(s)
    span = float(s.max() - s.min())
    if a <= 0:
        return float(s.max()) + span, 1
    if a >= 1:
        return float(s.min()) - span, 1
    k = math.ceil((n + 1) * (1 - a))
    if k > n:
        return float(s.max()) + span, 1
    if k < 1:
        return float(s.min()) - span, 1
    return float(np.partition(s, k - 1)[k - 1]), 0


def eng_aci_q(S, exists, start, gamma, window, level, min_n, q):
    """与 calib.eng_aci 相同，分位函数由 q 给出。"""
    min_n = min_n or window // 2
    C = np.full(S.shape, np.nan)
    a = np.full(24, level)
    for t in range(start, S.shape[0]):
        win = S[max(0, t - window):t]
        for h in range(24):
            s = win[:, h]
            if not exists[t, h] or np.isfinite(s).sum() < min_n:
                continue
            C[t, h] = q(s, a[h])[0]
        for h in range(24):
            if np.isfinite(C[t, h]) and np.isfinite(S[t, h]):
                a[h] += gamma * (level - float(S[t, h] > C[t, h]))
    return C


def aci_sensitivity(mk, base, c, arr, checks):
    import calib as K
    import exp1 as E1
    _, D, s, ea, ee = CM.test_data(mk, base)
    chosen, _, _ = T33.frozen_params(mk)
    p = chosen["aci_asym"]
    sc = E1.make_score(D, "scaled", "aci_asym")
    y = D["y"][ea:ee]
    V = np.asarray(D["exists"][ea:ee], bool) & np.isfinite(y)
    out = {}
    for name, q in (("history_extreme", K._level_q), ("outside_range", _wide_q)):
        Cl = eng_aci_q(sc.S_lo, sc.exists, s, p["gamma"], p["window"], 0.05, p.get("min_n"), q)
        Ch = eng_aci_q(sc.S_hi, sc.exists, s, p["gamma"], p["window"], 0.05, p.get("min_n"), q)
        L, U = sc.interval(Cl, Ch)
        b = T33.day_block(L[ea:ee], U[ea:ee], y, V)
        out[name] = (100 * T23.clustering(T23.transitions(b["any"], V))[0], float(b["iss"].sum() / b["isn"].sum()), b)
    j = T33.frozen_idx(c, "aci", "frozen")
    t0 = int(arr["test_start"])
    ok = np.array_equal(out["history_extreme"][2]["any"], arr["miss_any"][j, t0:])
    checks.append({"market": mk, "base": base, "check": "历史极值版 = 任务 33 的冻结 ACI", "status": "一致" if ok else "不一致"})
    if not ok:
        raise SystemExit(f"{mk} {base}：ACI 重算与任务 33 不一致，中止")
    return {"market": mk, "base": base, "delta_history_pp": out["history_extreme"][0], "is_history": out["history_extreme"][1],
            "delta_outside_pp": out["outside_range"][0], "is_outside": out["outside_range"][1]}


def width_rows(mk, base, arr, c, arrD, cD, bw):
    """R149：hour、lag1、cpid_sc 的 R_IS 前向序列，失误后与命中后的次日宽度变化。"""
    t0, n = int(arr["test_start"]), arr["TR"].shape[2]
    cc, arrc = T38.combine(arr, c, arrD, cD)
    fam = cc["family"].to_numpy()
    fl = T36.folds(pd.DatetimeIndex(pd.to_datetime(arr["days"])), t0)
    out = []
    for f in ("hour", "lag1", "cpid_sc"):
        j = T36.per_day_choice(T36.choose(arrc, fam, fam == f, "R_IS", fl, "expanding"), t0, n)
        q = T36.forward(arrc, j, t0)
        am, ah = width_response(q["width"], q["V"], bw, q["miss"])
        out.append({"market": mk, "base": base, "family": f, "dw_after_miss": am, "dw_after_hit": ah, "gap": am - ah})
    return out


def run(markets, out, n_boot=T36.N_BOOT, **_):
    import exp1 as E1
    d33, cfg = T33.load_t33()
    d36 = CM.latest_out("t36_forward_selection")
    d38 = CM.latest_out("t38_dependence_benchmarks")
    if d36 is None or d38 is None:
        raise SystemExit("须先有任务 36、38 的输出")
    choices = pd.read_csv(os.path.join(d36, "forward_choices.csv"), encoding="utf-8-sig")
    dcfg = pd.read_csv(os.path.join(d38, "d_configs.csv"), encoding="utf-8-sig")
    rows_k, rows_w, rows_ci, rows_lag, rows_aci, checks = [], [], [], [], [], []
    per = {b: {} for b in BLOCKS}
    point = {}
    boots = {}
    for mk, base in T33.combos(cfg):
        if mk not in markets:
            continue
        c, arr = T42.load_case(mk, base, d33, cfg)
        t0, n = int(arr["test_start"]), arr["TR"].shape[2]
        nt = n - t0
        rows_t = np.arange(t0, n)
        V = arr["V"][t0:]
        ch = T37.attach_fold_rel(choices[(choices["market"] == mk) & (choices["base"] == base)], arr)
        sel = T37.sequences(c, ch, mk, base, nt)
        for name in SEQ_NAMES:
            miss = arr["miss_any"][sel[name], rows_t, :]
            rows_k.append({"market": mk, "base": base, "sequence": name,
                           **{f"delta_k{k}_pp": delta_k(miss, V, k) for k in KS}})
            d1 = 100 * T23.clustering(T23.transitions(miss, V))[0]
            ok = abs(d1 - rows_k[-1]["delta_k1_pp"]) < 1e-9
            checks.append({"market": mk, "base": base, "check": f"{name}: Δ_1 = Δ", "status": "一致" if ok else "不一致"})
            if not ok:
                raise SystemExit(f"{mk} {base} {name}：Δ_1 与 Δ 不一致，中止")
        # R149
        _, D, s, ea, ee = CM.test_data(mk, base)
        bw = np.where(np.asarray(D["exists"][ea:ee], bool), D["hi"][ea:ee] - D["lo"][ea:ee], np.nan)
        z = T33.load_daily(os.path.join(d38, f"daily_D_{mk}_{base}.npz"))
        cD = dcfg[(dcfg["market"] == mk) & (dcfg["base"] == base)].to_dict("records")
        rows_w += width_rows(mk, base, arr, c, z, cD, bw)
        # R150a
        seqs = T40.forward_seqs(arr, c)
        for b in BLOCKS:
            if b not in boots:
                boots[b] = E1.boot_sets(nt, n_boot, b, seed=T36.SEED)
            for (st, rule), (_, f) in seqs.items():
                ref = seqs[(st, "R_IS")][1]
                per[b].setdefault(f"{st}:{rule}", {})[(mk, base)] = T40.case_boot(f, ref, boots[b])
                d, _, _, is_ = T36.seq_stats(f)
                _, _, _, is_r = T36.seq_stats(ref)
                point.setdefault(f"{st}:{rule}", {})[(mk, base)] = (d, 100 * (is_ / is_r - 1))
            per[b].setdefault(T40.LAG_KEY, {})[(mk, base)], point.setdefault(T40.LAG_KEY, {})[(mk, base)] = T40.lag_vs_hour(seqs, boots[b])
            c0, lo, hi = T36.cost_ci(seqs[("lag1", "R_IS")][1], seqs[("hour", "R_IS")][1], boots[b])
            rows_lag.append({"market": mk, "base": base, "block_days": b, "is_diff_pct": c0, "lo": lo, "hi": hi})
        if (mk, base) in ACI_CASES:
            rows_aci.append(aci_sensitivity(mk, base, c, arr, checks))
        print(f"  {mk} {base}：完成")
    for b in BLOCKS:
        for k in per[b]:
            rows_ci.append({"block_days": b, "sequence": k, **T40.median_ci(per[b][k], point[k])})
    for x, name in ((rows_k, "delta_k.csv"), (rows_w, "width_response.csv"), (rows_ci, "median_ci_blocks.csv"),
                    (rows_lag, "lag_ci_blocks.csv"), (rows_aci, "aci_fallback.csv"), (checks, "checks.csv")):
        CM.write_csv(pd.DataFrame(x), out, name)
    print("结果已写入输出目录。按 v9.37 R157：任务 42–44 全部完成后再统一打开。")
    return {"sealed": True, "n_rows": len(rows_k)}
