"""任务 34（v9.35 R125）：持续性的范围与机制分解。见 docs/protocol_v9.35.md。

只读任务 33 保存的逐日数组，不重新校准。方法（冻结参数）：
    raw_qr、rolling_cqr、aci、agaci、cpid_default（作者值）、cpid_tuned（选参版）、hour_only（任务 21 的选定步长）

(a) 传递：Δ_raw（原始分位）与各方法的 Δ_cal，比值 Δ_cal / Δ_raw；沿 hour_fine 与 aci（冻结窗口）的步长路径的比值；
    14 个组合上 Δ_raw 与 Δ_cal 的 Spearman 相关（aci 与 hour_only）。
(b) 分时段：P1 = 2021-07-01 至 2022-12-31，P2 = 2023-01-01 至 2025-09-30；另按日历年描述。
    只计两天都在同一时段内的转移（窗口第一天的转移置零）。
(c) 按月分层：层内 p01、p11，以 Mantel–Haenszel 风险差权重 w_m = n0·n1/(n0 + n1) 合成 Δ_strat；R = Δ_strat / Δ。
    按季度分层作对照。7 天块自助区间（1,000 次，种子 0）。按月分层同时去掉了月际失误率差异与跨越月界的真实连续失误，
    Δ_strat 是逐日持续性的保守下界（R125 (c) 的解读限定）。
R126 为状态 B：E4 作废，本任务不输出触发信号，只输出规则 2 的局限措辞。
报告规则见登记文件 R125；verdict() 逐条实现，numbers.json 写入摘要方括号所需的措辞与数字。
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import common as CM
from . import t33_benchmark_frontier as T33

P1 = ("2021-07-01", "2022-12-31")
P2 = ("2023-01-01", "2025-09-30")
YEARS = (("2021H2", "2021-07-01", "2021-12-31"), ("2022", "2022-01-01", "2022-12-31"),
         ("2023", "2023-01-01", "2023-12-31"), ("2024", "2024-01-01", "2024-12-31"),
         ("2025Q1-3", "2025-01-01", "2025-09-30"))
METHODS = ("raw_qr", "rolling_cqr", "aci", "agaci", "cpid_default", "cpid_tuned", "hour_only")
N_BOOT, SEED, BLOCK = 1000, 0, 7


# ------------------------------------------------------------------ 取数
def method_index(c):
    """方法名 → 配置下标（raw_qr 为 None，用 raw_* 数组）。"""
    return {"raw_qr": None, "rolling_cqr": T33.frozen_idx(c, "rolling_cqr", "frozen"),
            "aci": T33.frozen_idx(c, "aci", "frozen"), "agaci": T33.frozen_idx(c, "agaci", "frozen"),
            "cpid_default": T33.frozen_idx(c, "cpid", "author"), "cpid_tuned": T33.frozen_idx(c, "cpid", "tuned"),
            "hour_only": T33.frozen_idx(c, "hour", "selected")}


def tr_of(arr, i):
    """一个配置（或原始分位）在全部日期上的转移计数 (4, n)。"""
    return (arr["raw_TR"] if i is None else arr["TR"][i]).astype(float)


def days_of(arr):
    return pd.DatetimeIndex(pd.to_datetime(arr["days"]))


def span(days, a, b):
    """日期 [a, b] 在数组中的下标区间 [i, j)。"""
    i = int(days.searchsorted(pd.Timestamp(a)))
    j = int(days.searchsorted(pd.Timestamp(b), side="right"))
    return i, j


# ------------------------------------------------------------------ 纯函数
def delta_window(tr, i, j):
    """tr (4, n) 在 [i, j) 上的 Δ（pp）、p01、p11；第 i 天的转移置零。"""
    if j <= i:
        return np.nan, np.nan, np.nan
    w = tr[:, i:j].copy()
    w[:, 0] = 0
    s = w.sum(axis=1)
    p01 = s[1] / (s[0] + s[1]) if s[0] + s[1] else np.nan
    p11 = s[3] / (s[2] + s[3]) if s[2] + s[3] else np.nan
    return 100 * (p11 - p01), p01, p11


def strata_ids(days, kind):
    """每天所属的层：'month' 为日历月，'quarter' 为日历季度。"""
    per = days.to_period("M" if kind == "month" else "Q")
    _, ids = np.unique(per.astype(str), return_inverse=True)
    return ids


def first_day_mask(ids):
    """每层第一天（其转移来自上一层，须置零）。"""
    f = np.ones(len(ids), bool)
    f[1:] = ids[1:] != ids[:-1]
    return f


def mh_delta(tr, ids, idx=None):
    """Mantel–Haenszel 风险差（pp）。tr (4, n) 已对每层第一天置零；idx 为重抽样的天下标。"""
    if idx is not None:
        tr, ids = tr[:, idx], ids[idx]
    k = int(ids.max()) + 1
    c = np.stack([np.bincount(ids, weights=tr[q], minlength=k) for q in range(4)])   # (4, 层)
    n0, n1 = c[0] + c[1], c[2] + c[3]
    ok = (n0 > 0) & (n1 > 0)
    if not ok.any():
        return np.nan
    p01 = c[1][ok] / n0[ok]
    p11 = c[3][ok] / n1[ok]
    w = n0[ok] * n1[ok] / (n0[ok] + n1[ok])
    return 100 * float(np.sum(w * (p11 - p01)) / np.sum(w))


def stratified(tr, days, kind, boots=None):
    """返回 (Δ_strat, 下界, 上界)。只计层内转移。"""
    ids = strata_ids(days, kind)
    t = tr.copy()
    t[:, first_day_mask(ids)] = 0
    d0 = mh_delta(t, ids)
    if not boots:
        return d0, np.nan, np.nan
    ds = np.array([mh_delta(t, ids, b) for b in boots])
    ds = ds[np.isfinite(ds)]
    return d0, float(np.quantile(ds, 0.025)), float(np.quantile(ds, 0.975))


def spearman(x, y):
    from scipy.stats import spearmanr
    x, y = np.asarray(x, float), np.asarray(y, float)
    f = np.isfinite(x) & np.isfinite(y)
    if f.sum() < 3:
        return np.nan
    return float(spearmanr(x[f], y[f]).statistic)


# ------------------------------------------------------------------ 一个组合
def evaluate_combo(mk, base, c, arr, n_boot=N_BOOT):
    days = days_of(arr)
    t0, n = int(arr["test_start"]), len(days)
    tdays = days[t0:]
    mi = method_index(c)
    boots = None
    if n_boot:
        import exp1 as E1
        boots = E1.boot_sets(n - t0, n_boot, BLOCK, seed=SEED)
    trans, per, strat, path = [], [], [], []
    d_raw = delta_window(tr_of(arr, None), t0, n)[0]
    for m, i in mi.items():
        tr = tr_of(arr, i)
        d, p01, p11 = delta_window(tr, t0, n)
        trans.append({"market": mk, "base": base, "method": m, "delta_pp": d, "p01_pct": 100 * p01,
                      "p11_pct": 100 * p11, "delta_raw_pp": d_raw, "ratio_to_raw": d / d_raw if d_raw else np.nan})
        for name, a, b in (("P1", *P1), ("P2", *P2)) + YEARS:
            i0, j0 = span(days, a, b)
            dd, q01, q11 = delta_window(tr, max(i0, t0), j0)
            per.append({"market": mk, "base": base, "method": m, "period": name, "delta_pp": dd,
                        "p01_pct": 100 * q01, "p11_pct": 100 * q11})
        tt = tr[:, t0:]
        for kind in ("month", "quarter"):
            ds, lo, hi = stratified(tt, tdays, kind, boots if kind == "month" else None)
            strat.append({"market": mk, "base": base, "method": m, "strata": kind, "delta_pp": d,
                          "delta_strat_pp": ds, "lo_pp": lo, "hi_pp": hi,
                          "R": ds / d if (d is not None and np.isfinite(d) and d > 0) else np.nan})
    aci_w = float(c.loc[mi["aci"], "window"])
    for fam, mask in (("hour_fine", c["family"] == "hour_fine"),
                      ("aci_frozen_window", (c["family"] == "aci") & np.isclose(c["window"], aci_w))):
        for i in c.index[mask]:
            d = delta_window(tr_of(arr, int(i)), t0, n)[0]
            g = c.loc[i, "gamma_hour"] if fam == "hour_fine" else c.loc[i, "gamma"]
            path.append({"market": mk, "base": base, "path": fam, "step": float(g), "delta_pp": d,
                         "delta_raw_pp": d_raw, "ratio_to_raw": d / d_raw if d_raw else np.nan})
    return trans, per, strat, path


# ------------------------------------------------------------------ 报告规则（R125）
def verdict(trans, per, strat):
    t, p, s = pd.DataFrame(trans), pd.DataFrame(per), pd.DataFrame(strat)
    out = {}
    rho = {}
    for m in ("aci", "hour_only"):
        x = t[t["method"] == m]
        rho[m] = spearman(x["delta_raw_pp"], x["delta_pp"])
    ok1 = all(np.isfinite(v) and v >= 0.5 for v in rho.values())
    out["rule1_transmission"] = {"spearman": rho, "holds": ok1,
                                 "wording": ("calibrated persistence inherits the persistence of base-forecast errors; "
                                             "reaction speed sets how much is inherited") if ok1
                                 else "describe the ratios only; no inheritance statement"}
    w = p[p["period"].isin(["P1", "P2"])].pivot_table(index=["market", "base", "method"], columns="period",
                                                      values="delta_pp").reset_index()
    a = w[w["method"] == "aci"]
    k2 = int(((a["P2"] >= 0.5 * a["P1"]) & (a["P2"] >= 2.0)).sum())
    calm = k2 >= 10
    out["rule2_periods"] = {"n": int(len(a)), "k": k2, "holds": calm,
                            "abstract_phrase": "in calm and volatile years alike" if calm
                            else "most strongly during the 2021–2022 crisis",
                            "limitation": None if calm else
                            ("Persistence is concentrated in the crisis period, and the base forecasts use no fuel or "
                             "carbon prices; this study cannot separate the two."),
                            "e4": "void (R126 state B); no computation is triggered"}
    h = w[w["method"] == "hour_only"]
    k3 = int((h["P1"] > h["P2"]).sum())
    out["rule3_P3"] = {"n": int(len(h)), "k": k3, "holds": k3 >= 10,
                       "wording": "the same step size leaves more persistence in volatile periods" if k3 >= 10
                       else "P3 does not hold"}
    r = s[(s["method"] == "aci") & (s["strata"] == "month")]["R"]
    hi_, lo_ = int((r >= 0.5).sum()), int((r < 0.5).sum())
    if hi_ >= 10:
        name = "day to day"
    else:
        name = "day to day and over weeks"
    out["rule4_naming"] = {"n": int(r.notna().sum()), "k_R_ge_0_5": hi_, "k_R_lt_0_5": lo_,
                           "R_median": float(r.median()) if r.notna().any() else None,
                           "R_range": [float(r.min()), float(r.max())] if r.notna().any() else None,
                           "wording": name,
                           "note": "Δ_strat is a conservative lower bound; R < 0.5 is not read as absence of "
                                   "day-to-day persistence (R125 (c))"}
    return out


def numbers(v):
    return {"abstract_years_phrase": v["rule2_periods"]["abstract_phrase"],
            "limitation_sentence": v["rule2_periods"]["limitation"],
            "P3_holds": v["rule3_P3"]["holds"], "transmission_wording": v["rule1_transmission"]["wording"],
            "naming": v["rule4_naming"]["wording"]}


# ------------------------------------------------------------------ 主流程
def run(markets, out, n_boot=N_BOOT, **_):
    d33, cfg = T33.load_t33()
    trans, per, strat, path = [], [], [], []
    for mk, base in T33.combos(cfg):
        if mk not in markets:
            continue
        c = T33.combo_cfg(cfg, mk, base)
        arr = T33.load_daily(os.path.join(d33, f"daily_{mk}_{base}.npz"))
        a, b, s, p = evaluate_combo(mk, base, c, arr, n_boot)
        trans += a
        per += b
        strat += s
        path += p
        print(f"  {mk} {base}：完成")
    for x, name in ((trans, "transmission.csv"), (per, "periods.csv"), (strat, "stratified.csv"),
                    (path, "transmission_paths.csv")):
        CM.write_csv(pd.DataFrame(x), out, name)
    v = verdict(trans, per, strat) if trans else {}
    nb = numbers(v) if v else {}
    for obj, name in ((v, "verdict.json"), (nb, "numbers.json")):
        json.dump(obj, open(os.path.join(out, name), "w", encoding="utf-8"), ensure_ascii=False, indent=2,
                  default=float)
    json.dump({"t33_output": os.path.relpath(d33, CM.ROOT)}, open(os.path.join(out, "inputs.json"), "w"), indent=2)
    print(json.dumps(v, ensure_ascii=False, indent=1, default=float))
    return {"verdict": v}
