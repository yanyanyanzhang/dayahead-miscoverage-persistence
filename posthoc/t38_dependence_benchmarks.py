"""任务 38（v9.36 R132–R135）：两个考虑误差相关性的校准器族，与只含小时项的 OQT、lag1 比较。

族与网格（R132）：
    spci      窗口 w ∈ {182, 365} × 滞后数 p ∈ {1, 2, 7}             6 个设置
    cpid_sc   η ∈ {0.01, 0.02, 0.05, 0.1} × K_I ∈ {0, 10}             8 个设置
两族都不进入 U0（R133）。D = {lag1, spci, cpid_sc}。

做法：
    1. 对每个组合，按任务 33 的入口（CM.test_data、校准起点 s、测试期末 ee）计算两族全部设置的逐日数组，
       与任务 33 的逐日数组同一格式（day_block），保存为 daily_D_<市场>_<基础预测>.npz。
    2. 把任务 33 的 hour 族与 lag1 族的行与新族拼成一个组合内的配置表与数组（顺序：hour、lag1、spci、cpid_sc）。
    3. 在每个族内按 R_IS 与 R_B3 做前向选参（任务 36 的折、扩展窗口、同一套函数），
       每个新族与 hour 族、lag1 族的 R_IS 前向序列成对比较（IS 差及 7 天块自助区间、DM 检验、抖动比）。
    4. 按 R135 判定论文表述的情形 (i)、(ii)、(iii)。

复现核对（R143，不通过即中止）：hour 族、lag1 族内 R_IS 的前向序列与任务 36 forward_metrics.csv 中对应行的 Δ 与 IS 一致。
封存（R142）：本任务只在屏幕上打印进度，不打印任何结果；结果文件在比利时任务完成前不打开。
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import common as CM
from . import cpid_sc as CS
from . import spci as SP
from . import t20_hour_only as T20
from . import t33_benchmark_frontier as T33
from . import t36_forward_selection as T36

NEW = ("spci", "cpid_sc")
FAMS = ("hour", "lag1") + NEW
RULES = ("R_IS", "R_B3")
K_REMOVE = 10               # R135：|Δ| ≤ 2 pp 的组合数阈值
H_MAX = 2                   # R135：区间得分显著更高的组合数上限
REMOVE_PP = 2.0
TOL_PP, TOL_REL = 1e-9, 1e-9
ARR_KEYS = ("TR", "ISS", "ISN", "miss_any", "miss_lo", "miss_hi", "width")


# ------------------------------------------------------------------ 配置
def configs_D():
    out = []
    for w in SP.WINDOWS:
        for p in SP.LAGS:
            out.append({"family": "spci", "spci_window": w, "spci_lags": p, "eta": np.nan, "KI_sc": np.nan})
    for eta in CS.ETA_GRID:
        for ki in CS.KI_GRID:
            out.append({"family": "cpid_sc", "spci_window": np.nan, "spci_lags": np.nan, "eta": eta, "KI_sc": ki})
    return out


def run_config_D(D, s, r, cache, n_jobs=1, sp_factory=None, sc_fit=None):
    import exp1 as E1
    if "score" not in cache:
        cache["score"] = E1.make_score(D, "scaled", E1.MAIN)
    score = cache["score"]
    if r["family"] == "spci":
        return SP.calibrate_spci(score, s, int(r["spci_window"]), int(r["spci_lags"]),
                                 model_factory=sp_factory, n_jobs=n_jobs)
    if r["family"] == "cpid_sc":
        if "shat" not in cache:
            cache["shat"], cache["shat_info"] = CS.scorecasts(score, s, fit=sc_fit)
        return CS.calibrate_cpid_sc(score, s, float(r["eta"]), float(r["KI_sc"]), cache["shat"])
    raise ValueError(r["family"])


def compute_D(mk, base, D, s, ea, ee, n_jobs=1, sp_factory=None, sc_fit=None, progress=True):
    """两族全部设置在 [s, ee) 上的逐日数组（与任务 33 同一格式）。返回 (配置行, 数组)。"""
    cfg = configs_D()
    y = D["y"][s:ee]
    V = np.asarray(D["exists"][s:ee], bool) & np.isfinite(y)
    t0, C, n = ea - s, len(cfg), ee - s
    arr = {"TR": np.zeros((C, 4, n), np.int32), "ISS": np.zeros((C, n)), "ISN": np.zeros((C, n), np.int32),
           "miss_any": np.zeros((C, n, 24), bool), "miss_lo": np.zeros((C, n, 24), bool),
           "miss_hi": np.zeros((C, n, 24), bool), "width": np.full((C, n, 24), np.nan, np.float32)}
    cache = {}
    for i, r in enumerate(cfg):
        L, U, info = run_config_D(D, s, r, cache, n_jobs=n_jobs, sp_factory=sp_factory, sc_fit=sc_fit)
        b = T33.day_block(L[s:ee], U[s:ee], y, V)
        arr["TR"][i], arr["ISS"][i], arr["ISN"][i] = b["tr"], b["iss"], b["isn"]
        arr["miss_any"][i], arr["miss_lo"][i], arr["miss_hi"][i], arr["width"][i] = b["any"], b["lo"], b["hi"], b["width"]
        r["idx_D"] = i
        r["n_nan_on_V_test"] = int(b["nan_v"][t0:].sum())
        r["n_inf_test"] = int(info["lo"].get("n_inf", 0) + info["hi"].get("n_inf", 0)) if r["family"] == "cpid_sc" else 0
        if progress:
            print(f"    {mk} {base} {r['family']} {i + 1}/{C}")
    TR, ISS, ISN = T33.window(arr["TR"], arr["ISS"], arr["ISN"], t0, n)
    d, p01, p11, is_ = T33.stats(TR, ISS, ISN)
    for i, r in enumerate(cfg):
        r.update({"market": mk, "base": base, "delta_pp": float(d[i]), "p01_pct": 100 * float(p01[i]),
                  "p11_pct": 100 * float(p11[i]), "is": float(is_[i])})
    arr.update({"V": V, "y": y, "test_start": np.int64(t0),
                "days": np.asarray(pd.DatetimeIndex(D["days"][s:ee]).values, dtype="datetime64[D]").astype(str)})
    return cfg, arr


# ------------------------------------------------------------------ 拼接
def combine(arr33, c33, arrD, cD):
    """hour、lag1（取自任务 33）与新族拼成一个配置表与数组。"""
    if not np.array_equal(np.asarray(arr33["days"]).astype(str), np.asarray(arrD["days"]).astype(str)):
        raise SystemExit("任务 33 与新族的逐日数组日期不一致")
    if int(arr33["test_start"]) != int(arrD["test_start"]):
        raise SystemExit("任务 33 与新族的测试期起点不一致")
    keep = c33.index[c33["family"].isin(["hour", "lag1"])].to_numpy()
    rows = []
    for j in keep:
        r = c33.loc[j]
        rows.append({"family": r["family"], "src": "t33", "src_idx": int(j), "gamma_hour": r["gamma_hour"],
                     "gamma_lag": r.get("gamma_lag", np.nan), "spci_window": np.nan, "spci_lags": np.nan,
                     "eta": np.nan, "KI_sc": np.nan, "n_nan_on_V_test": int(r["n_nan_on_V_test"])})
    for r in cD:
        rows.append({"family": r["family"], "src": "D", "src_idx": int(r["idx_D"]), "gamma_hour": np.nan,
                     "gamma_lag": np.nan, "spci_window": r["spci_window"], "spci_lags": r["spci_lags"],
                     "eta": r["eta"], "KI_sc": r["KI_sc"], "n_nan_on_V_test": int(r["n_nan_on_V_test"])})
    c = pd.DataFrame(rows)
    c["idx"] = np.arange(len(c))
    arr = {}
    for k in ARR_KEYS:
        arr[k] = np.concatenate([arr33[k][keep], arrD[k]], axis=0)
    for k in ("V", "days", "test_start"):
        arr[k] = arr33[k]
    return c, arr


# ------------------------------------------------------------------ 评价
def _desc(c, j):
    r = c.loc[j]
    return {k: r[k] for k in ("family", "gamma_hour", "gamma_lag", "spci_window", "spci_lags", "eta", "KI_sc")}


def evaluate(mk, base, c, arr, n_boot=T36.N_BOOT, info_set="snapshot"):
    import exp1 as E1
    days = pd.DatetimeIndex(pd.to_datetime(arr["days"]))
    t0, n = int(arr["test_start"]), arr["TR"].shape[2]
    fl = T36.folds(days, t0)
    fam = c["family"].to_numpy()
    boots = E1.boot_sets(n - t0, n_boot, T36.BLOCK, seed=T36.SEED) if n_boot else None
    seqs, choices, metrics = {}, [], []
    for f in FAMS:
        for rule in RULES:
            ch = T36.choose(arr, fam, fam == f, rule, fl, "expanding")
            T36.check_nan(c, [x[4] for x in ch], mk, base, info_set)
            seq = T36.forward(arr, T36.per_day_choice(ch, t0, n), t0)
            seqs[(f, rule)] = seq
            for k, start, a, b, j, fb, sd, si in ch:
                choices.append({"info_set": info_set, "market": mk, "base": base, "family": f, "rule": rule,
                                "fold": k, "fold_start": start, "idx": j, **_desc(c, j), "fallback": fb,
                                "sel_delta_pp": sd, "sel_is": si})
    for (f, rule), seq in seqs.items():
        d, p01, p11, is_ = T36.seq_stats(seq)
        metrics.append({"info_set": info_set, "market": mk, "base": base, "family": f, "rule": rule,
                        "delta_pp": d, "p01_pct": 100 * p01, "p11_pct": 100 * p11,
                        "cov_after_miss_pct": 100 * (1 - p11), "is": is_, "jitter": T36.jitter(seq["width"], seq["V"])})
    comp = []
    for f in NEW + ("lag1",):
        for ref in ("hour", "lag1"):
            if f == ref:
                continue
            a, b = seqs[(f, "R_IS")], seqs[(ref, "R_IS")]
            da, _, p11a, isa = T36.seq_stats(a)
            db, _, p11b, isb = T36.seq_stats(b)
            c0, lo, hi = T36.cost_ci(a, b, boots)
            dm = T20.dm_row(mk, f"{info_set} {base}", f, ref, T36.daily_is(a), T36.daily_is(b))
            ja, jb = T36.jitter(a["width"], a["V"]), T36.jitter(b["width"], b["V"])
            comp.append({"info_set": info_set, "market": mk, "base": base, "family": f, "ref": ref, "rule": "R_IS",
                         "delta_pp": da, "delta_ref_pp": db, "cov_after_miss_pct": 100 * (1 - p11a),
                         "cov_after_miss_ref_pct": 100 * (1 - p11b), "is": isa, "is_ref": isb,
                         "is_diff_pct": c0, "is_diff_lo": lo, "is_diff_hi": hi,
                         "dm_stat": dm["dm_stat"], "dm_p": dm["p"], "jitter_ratio": ja / jb if jb else np.nan})
    return choices, metrics, comp


def check_t36(mk, base, metrics, t36, checks):
    """R143：hour、lag1 族内 R_IS 前向序列与任务 36 一致。"""
    if t36 is None:
        if T33.REQUIRE_REFS:
            raise SystemExit("找不到任务 36 的 forward_metrics.csv：R143 要求先与其核对")
        checks.append({"market": mk, "base": base, "check": "任务 36", "status": "未找到（测试）"})
        return
    for f in ("hour", "lag1"):
        m = [x for x in metrics if x["family"] == f and x["rule"] == "R_IS"][0]
        ref = t36[(t36["info_set"] == "snapshot") & (t36["market"] == mk) & (t36["base"] == base)
                  & (t36["set"] == f) & (t36["rule"] == "R_IS") & (t36["sel_window"] == "expanding")]
        if len(ref) != 1:
            raise SystemExit(f"{mk} {base} {f}：任务 36 中没有唯一对应行")
        dd = abs(m["delta_pp"] - float(ref["delta_pp"].iloc[0]))
        di = abs(m["is"] - float(ref["is"].iloc[0])) / max(1.0, abs(float(ref["is"].iloc[0])))
        ok = dd <= TOL_PP and di <= TOL_REL
        checks.append({"market": mk, "base": base, "check": f"任务 36：{f} 族内 R_IS", "max_diff": max(dd, di),
                       "status": "一致" if ok else "不一致"})
        if not ok:
            raise SystemExit(f"{mk} {base} {f}：族内 R_IS 前向序列与任务 36 不一致（{dd:.2e}，{di:.2e}），按 R143 中止")


# ------------------------------------------------------------------ 判定（R135）
def verdict(comp, n_expected=14):
    r = pd.DataFrame(comp)
    r = r[(r["info_set"] == "snapshot") & (r["ref"] == "hour")]
    fam = {}
    for f in NEW:
        x = r[r["family"] == f]
        fam[f] = {"n": int(len(x)), "k_remove": int((x["delta_pp"].abs() <= REMOVE_PP).sum()),
                  "median_is_diff_pct": float(x["is_diff_pct"].median()),
                  "n_sig_higher": int((x["is_diff_lo"] > 0).sum()), "n_sig_lower": int((x["is_diff_hi"] < 0).sum()),
                  "median_delta_pp": float(x["delta_pp"].median())}
    case_i = [f for f, v in fam.items() if v["k_remove"] >= K_REMOVE and v["median_is_diff_pct"] <= 0
              and v["n_sig_higher"] <= H_MAX]
    case_ii = [f for f, v in fam.items() if v["k_remove"] >= K_REMOVE]
    case = "i" if case_i else ("ii" if case_ii else "iii")
    complete = all(v["n"] == n_expected for v in fam.values())
    return {"families": fam, "case": case, "families_case_i": case_i, "families_remove": case_ii,
            "complete": complete,
            "rule": "R135：(i) 某族 k ≥ 10、中位 IS 差 ≤ 0、显著更高 ≤ 2；(ii) 否则某族 k ≥ 10；(iii) 其余"}


# ------------------------------------------------------------------ 主流程
def run(markets, out, n_boot=T36.N_BOOT, n_jobs=1, **_):
    d33, cfg = T33.load_t33()
    d36 = CM.latest_out("t36_forward_selection")
    p36 = None if d36 is None else os.path.join(d36, "forward_metrics.csv")
    t36 = pd.read_csv(p36, encoding="utf-8-sig") if p36 and os.path.exists(p36) else None
    rowsD, choices, metrics, comp, checks = [], [], [], [], []
    for mk, base in T33.combos(cfg):
        if mk not in markets:
            continue
        D0, D, s, ea, ee = CM.test_data(mk, base)
        c33 = T33.combo_cfg(cfg, mk, base)
        arr33 = T33.load_daily(os.path.join(d33, f"daily_{mk}_{base}.npz"))
        cD, arrD = compute_D(mk, base, D, s, ea, ee, n_jobs=n_jobs or 1)
        np.savez_compressed(os.path.join(out, f"daily_D_{mk}_{base}.npz"), **arrD)
        rowsD += cD
        c, arr = combine(arr33, c33, arrD, cD)
        a, m, cp = evaluate(mk, base, c, arr, n_boot)
        check_t36(mk, base, m, t36, checks)
        choices += a
        metrics += m
        comp += cp
        print(f"  {mk} {base}：完成")
    for x, name in ((rowsD, "d_configs.csv"), (choices, "d_choices.csv"), (metrics, "d_forward_metrics.csv"),
                    (comp, "d_compare.csv"), (checks, "checks.csv")):
        CM.write_csv(pd.DataFrame(x), out, name)
    v = verdict(comp) if comp else {}
    json.dump(v, open(os.path.join(out, "verdict.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2,
              default=float)
    json.dump({"t33_output": os.path.relpath(d33, CM.ROOT), "t36_output": None if d36 is None else os.path.relpath(d36, CM.ROOT)},
              open(os.path.join(out, "inputs.json"), "w"), indent=2)
    print("结果已写入输出目录。按 v9.36 R142：比利时任务完成之前不要打开 verdict.json 与各结果表。")
    return {"sealed": True, "n_rows": len(comp)}
