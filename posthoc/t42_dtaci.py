"""任务 42（v9.37 R147）：DtACI 与只含小时项的 OQT、lag1 比较，14 个组合与比利时 2 个组合。

判定见 R156 (a)，只用 14 个组合，比利时只作描述。屏幕只打印进度；结果按 R157 在任务 42–44 完成后统一打开。
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd

from . import common as CM
from . import dtaci as DT
from . import t20_hour_only as T20
from . import t33_benchmark_frontier as T33
from . import t36_forward_selection as T36
from . import t40_reporting as T40

ALPHA = 0.10
BE_BASES = ("lear_qra", "tft_full")


def be_dir():
    """任务 39 的输出目录（普通运行目录或 confirm_BE 的封存目录）。"""
    hits = sorted(glob.glob(os.path.join(CM.PH_RUNS, "t39_holdout_be_*_posthoc"))
                  + glob.glob(os.path.join(CM.ROOT, "data", "meta", "confirm_BE", "**", "t39_holdout_be_*"), recursive=True))
    hits = [h for h in hits if os.path.exists(os.path.join(h, "configs.csv"))]
    if not hits:
        raise SystemExit("找不到任务 39 的输出（configs.csv）")
    return hits[-1]


def cases(markets, cfg):
    out = [x for x in T33.combos(cfg) if x[0] in markets]
    if "BE" in markets:
        out += [("BE", b) for b in BE_BASES]
    return out


def load_case(mk, base, d33, cfg):
    """(配置表, 逐日数组)。"""
    if mk == "BE":
        d = be_dir()
        c = pd.read_csv(os.path.join(d, "configs.csv"), encoding="utf-8-sig")
        return T33.combo_cfg(c, mk, base), T33.load_daily(os.path.join(d, f"daily_{mk}_{base}.npz"))
    return T33.combo_cfg(cfg, mk, base), T33.load_daily(os.path.join(d33, f"daily_{mk}_{base}.npz"))


def compute(mk, D, s, ee):
    """DtACI 在 [s, ee) 上的逐日数组（与任务 33 同一格式，配置数 C = 1）。"""
    import exp1 as E1
    chosen, _, _ = T33.frozen_params(mk)
    sc = E1.make_score(D, "scaled", "aci_asym")
    window, min_n = chosen["aci_asym"]["window"], chosen["aci_asym"].get("min_n")
    Clo, ilo = DT.eng_dtaci(sc.S_lo, sc.exists, s, ALPHA / 2, window, min_n)
    Chi, ihi = DT.eng_dtaci(sc.S_hi, sc.exists, s, ALPHA / 2, window, min_n)
    L, U = sc.interval(Clo, Chi)
    y = D["y"][s:ee]
    V = np.asarray(D["exists"][s:ee], bool) & np.isfinite(y)
    b = T33.day_block(L[s:ee], U[s:ee], y, V)
    arr = {"TR": b["tr"][None], "ISS": b["iss"][None], "ISN": b["isn"][None], "miss_any": b["any"][None],
           "miss_lo": b["lo"][None], "miss_hi": b["hi"][None], "width": b["width"][None], "V": V}
    return arr, {"clipped": ilo["clipped"] + ihi["clipped"], "n_nan_on_V": int(b["nan_v"].sum())}


def compare(mk, base, c, arr, arrD, boots, info, checks, t36):
    t0, n = int(arr["test_start"]), arr["TR"].shape[2]
    seqs = T40.forward_seqs(arr, c)
    if mk != "BE":                                     # 比利时的基准由任务 39 核对，这里不重复
        T40.check_t36(mk, base, seqs, t36, checks)
    f = T36.forward(arrD, np.zeros(n - t0, int), t0)
    d, p01, p11, is_ = T36.seq_stats(f)
    V = f["V"]
    row = {"market": mk, "base": base, "delta_pp": d, "p01_pct": 100 * p01, "p11_pct": 100 * p11,
           "coverage_pct": 100 * (1 - float(f["miss"][V].mean())), "cov_after_miss_pct": 100 * (1 - p11), "is": is_, **info}
    for ref in ("hour", "lag1"):
        g = seqs[(ref, "R_IS")][1]
        c0, lo, hi = T36.cost_ci(f, g, boots)
        dm = T20.dm_row(mk, base, "dtaci", ref, T36.daily_is(f), T36.daily_is(g))
        ja, jb = T36.jitter(f["width"], V), T36.jitter(g["width"], g["V"])
        dr, _, p11r, _ = T36.seq_stats(g)
        row.update({f"delta_{ref}_pp": dr, f"is_diff_{ref}_pct": c0, f"is_diff_{ref}_lo": lo, f"is_diff_{ref}_hi": hi,
                    f"dm_p_{ref}": dm["p"], f"jitter_ratio_{ref}": ja / jb if jb else np.nan})
    return row


def verdict(rows):
    """R156 (a)。"""
    x = pd.DataFrame([r for r in rows if r["market"] != "BE"])
    if x.empty:
        return {}
    med_d, k = float(x["delta_pp"].median()), int((x["delta_pp"].abs() <= 2).sum())
    med_is, med_cov = float(x["is_diff_hour_pct"].median()), float(x["coverage_pct"].median())
    return {"n": len(x), "median_delta_pp": med_d, "k_abs_le_2": k, "median_is_diff_pct": med_is, "median_coverage_pct": med_cov,
            "holds": bool(med_d <= 2 and k >= 10 and med_is <= 0 and abs(med_cov - 90) <= 1), "rule": "R156 (a)"}


def run(markets, out, n_boot=T36.N_BOOT, **_):
    import exp1 as E1
    d33, cfg = T33.load_t33()
    d36 = CM.latest_out("t36_forward_selection")
    p36 = None if d36 is None else os.path.join(d36, "forward_metrics.csv")
    t36 = pd.read_csv(p36, encoding="utf-8-sig") if p36 and os.path.exists(p36) else None
    rows, checks = [], []
    boots = None
    for mk, base in cases(markets, cfg):
        c, arr = load_case(mk, base, d33, cfg)
        _, D, s, ea, ee = CM.test_data(mk, base)
        arrD, info = compute(mk, D, s, ee)
        np.savez_compressed(os.path.join(out, f"daily_dtaci_{mk}_{base}.npz"), **arrD)
        if boots is None:
            boots = E1.boot_sets(arr["TR"].shape[2] - int(arr["test_start"]), n_boot, T36.BLOCK, seed=T36.SEED)
        rows.append(compare(mk, base, c, arr, arrD, boots, info, checks, None if mk == "BE" else t36))
        print(f"  {mk} {base}：完成")
    CM.write_csv(pd.DataFrame(rows), out, "dtaci_compare.csv")
    CM.write_csv(pd.DataFrame(checks), out, "checks.csv")
    json.dump(verdict(rows), open(os.path.join(out, "verdict.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2,
              default=float)
    print("结果已写入输出目录。按 v9.37 R157：任务 42–44 全部完成后再统一打开。")
    return {"sealed": True, "n_rows": len(rows)}
