"""任务 22（v9.26 R112）：DDNN 极端中位数预测对 Brusaferri 完整流程（DDNN + 作者默认 cpid）及相关结论的影响。

更正任务 19 第 (d) 部分：那里读取的是主骨干 TFT 上的 `brusaferri` 行（作者默认 cpid 用在 TFT 上），不是完整流程。
(a) 按 bench_base.py run 的冻结设定在 DDNN 上重放全部方法，并与原测试期运行的 summary.csv 逐项核对；
(b) 极端时段与任务 19 相同；(c) 四种口径：全部 / 去掉极端时段 / 去掉极端日 / 重新校准（极端时段标为不存在）；
(e) 三项比较 C1–C3；判定规则见 docs/protocol_v9.26.md R112，verdict() 逐条实现。
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

from . import common as CM
from . import t19_ddnn_diag as T19
from . import t20_hour_only as T20

BASE = "ddnn_jsu"
TOL = 1e-9
MAIN = "mgoqt_dual_asym"
VARIANTS = ("all", "excl_slots", "excl_days", "recalibrated")
CHECK_KEYS = ("picp", "mpiw", "is", "wgce_hour", "wgce_gd", "wgce_joint", "joint_mean")
RATIO_MIN = 1.2


# ------------------------------------------------------------------ 重放（与 bench_base.cmd_run 相同的方法与参数）
def frozen_params(market):
    import bench_base as BB
    chosen, cpid_tuned, _ = BB.params(argparse.Namespace(params="frozen", market=market, score="scaled", base=BASE))
    return chosen, cpid_tuned


def methods():
    import bench_base as BB
    return ["ddnn_raw"] + list(BB.REF) + ["brusaferri", "cpid_tuned"]


def run_all(D, s, ea, chosen, cpid_tuned):
    import bench_base as BB
    import exp1 as E1
    out = {}
    for name in methods():
        if name == "ddnn_raw":
            L, U = D["lo"].copy(), D["hi"].copy()
        elif name == "brusaferri":
            L, U, _ = BB.run_cpid(D, "scaled", s, BB.AUTHOR)
        elif name == "cpid_tuned":
            L, U, _ = BB.run_cpid(D, "scaled", s, cpid_tuned)
        else:
            L, U, _ = E1.run_method(name, chosen[name], D, "scaled", s, ea)
        out[name] = (L, U)
    return out


def masked(D, bad_full):
    """把极端时段标为不存在：既不参与任何校准状态的更新，也不输出区间。"""
    D2 = dict(D)
    ex = np.asarray(D["exists"], bool) & ~bad_full
    D2["exists"] = ex
    D2["G"] = {**D["G"], "全样本": np.asarray(D["G"]["全样本"], bool) & ~bad_full}
    return D2


# ------------------------------------------------------------------ 复现核对
def find_bench_base(market, runs=None):
    runs = runs or CM.RUNS
    pat = re.compile(rf"^bench_base_{BASE}_{market}_scaled_frozen_test_\d{{8}}_\d{{6}}$")
    ds = sorted(d for d in glob.glob(os.path.join(runs, f"bench_base_{BASE}_{market}_scaled_frozen_test_*"))
                if pat.match(os.path.basename(d)))
    if not ds:
        raise SystemExit(f"没有 bench_base_{BASE}_{market}_scaled_frozen_test_* 运行目录")
    return ds[-1]


def reproduction(LU, D, ea, ee, ref_csv):
    """返回 (是否一致, 明细表)。指标用 exp1.evaluate（与 bench_base 相同），逐项与 summary.csv 比较。"""
    import exp1 as E1
    ref = pd.read_csv(ref_csv, index_col=0, encoding="utf-8-sig")
    rows, ok = [], True
    for name, (L, U) in LU.items():
        _, sm = E1.evaluate(L, U, D["y"], D["G"], ea, ee)
        if name not in ref.index:
            ok = False
            rows.append({"method": name, "key": "(缺失)", "new": np.nan, "orig": np.nan, "abs_diff": np.inf})
            continue
        for k in CHECK_KEYS:
            if k in ref.columns and k in sm:
                d = abs(float(sm[k]) - float(ref.loc[name, k]))
                ok &= bool(d <= TOL or (np.isnan(sm[k]) and np.isnan(ref.loc[name, k])))
                rows.append({"method": name, "key": k, "new": float(sm[k]), "orig": float(ref.loc[name, k]), "abs_diff": d})
    return ok, pd.DataFrame(rows)


# ------------------------------------------------------------------ 判定（R112 的解读规则）
def verdict(comp):
    """comp: DataFrame，列 market、variant、C1_d_joint、C1_d_is、C2_d_gd、C2_d_is、C3_ratio。"""
    out = {}
    for c in ("C1_d_joint", "C1_d_is", "C2_d_gd", "C2_d_is"):
        sg = np.sign(comp[c].to_numpy(float))
        out[c] = {"signs": sorted(set(int(x) for x in sg)), "verdict": "稳健" if len(set(sg)) == 1 and sg[0] != 0 else "对极端预测敏感"}
    r = comp["C3_ratio"].to_numpy(float)
    out["C3_ratio"] = {"min": float(np.nanmin(r)), "verdict": "稳健" if np.all(r >= RATIO_MIN) else "对极端预测敏感"}
    return out


# ------------------------------------------------------------------ 主流程
def _market(mk, out, rows, comps, reps, ext):
    import evalstats as ES
    D0, D, s, ea, ee = CM.test_data(mk, BASE)
    chosen, cpid_tuned = frozen_params(mk)
    LU = run_all(D, s, ea, chosen, cpid_tuned)
    ok, rep = reproduction(LU, D, ea, ee, os.path.join(find_bench_base(mk), "summary.csv"))
    reps.append(rep.assign(market=mk))
    print(f"  {mk} 复现核对（与 bench_base summary.csv）：最大差 {rep['abs_diff'].max():.2e}")
    if not ok:
        CM.write_csv(pd.concat(reps), out, "reproduction.csv")
        raise SystemExit(f"{mk}：重放的 DDNN 结果与原运行不一致，按 R112 (a) 中止")
    y, med = D["y"][ea:ee], D["med"][ea:ee]
    V = np.asarray(D["exists"][ea:ee], bool) & np.isfinite(y)
    bad = T19.find_extremes(y, med, V)
    bad_day = np.repeat(bad.any(axis=1, keepdims=True), bad.shape[1], axis=1) & V
    ext.append({"market": mk, "extreme_slots": int(bad.sum()), "extreme_days": int(bad.any(axis=1).sum())})
    G = {g: m[ea:ee] for g, m in D["G"].items()}
    bad_full = np.zeros_like(np.asarray(D["exists"], bool))
    bad_full[ea:ee] = bad
    LUm = run_all(masked(D, bad_full), s, ea, chosen, cpid_tuned)
    # TFT 主骨干上的主算法（C3）
    lu = CM.load_lu(CM.find_original("tft_full", mk, None))
    if not np.array_equal(np.asarray(lu["days"].values, dtype="datetime64[D]"),
                          np.asarray(pd.DatetimeIndex(D0["days"][ea:ee]).values, dtype="datetime64[D]")):
        raise SystemExit(f"{mk}：TFT 与 DDNN 的测试期日期不一致")
    Vt = lu["exists"] & np.isfinite(lu["y"])
    i_t = lu["methods"].index(T20.MAIN_ROW)
    Gt = CM.groups_on(CM.test_data(mk, "tft_full")[0], lu["days"])
    masks = {"all": V, "excl_slots": V & ~bad, "excl_days": V & ~bad_day, "recalibrated": V & ~bad}
    for var in VARIANTS:
        src = LUm if var == "recalibrated" else LU
        m = masks[var]
        res, daily = {}, {}
        for name, (L, U) in src.items():
            r, daily[name] = T20.metrics(mk, f"DDNN/{var}", name, L[ea:ee], U[ea:ee], y, m, G)
            res[name] = r
            rows.append({**r, "variant": var})
        rt, _ = T20.metrics(mk, f"TFT/{var}", "MG-OQT (TFT)", lu["L"][i_t], lu["U"][i_t], lu["y"], Vt & m, Gt)
        rows.append({**rt, "variant": var})
        dm = ES.diebold_mariano(daily[MAIN], daily["brusaferri"], lag=7)
        a, b, c = res[MAIN], res["brusaferri"], res["aci_asym"]
        comps.append({"market": mk, "variant": var, "n_eval": int(m.sum()),
                      "C1_d_joint": a["wgce_joint_pp"] - b["wgce_joint_pp"], "C1_d_is": a["is"] - b["is"],
                      "C1_dm_stat": dm[0], "C1_dm_p": dm[1],
                      "C2_d_gd": a["wgce_gd_pp"] - c["wgce_gd_pp"], "C2_d_is": a["is"] - c["is"],
                      "C3_is_brusaferri": b["is"], "C3_is_main_tft": rt["is"], "C3_ratio": b["is"] / rt["is"]})


def run(markets, out, **_):
    mks = [m for m in markets if m in ("DE", "ES")]
    if not mks:
        raise SystemExit("任务 22 只适用于有 DDNN 的市场（DE、ES）")
    rows, comps, reps, ext = [], [], [], []
    for mk in mks:
        _market(mk, out, rows, comps, reps, ext)
        print(f"  {mk} 完成")
    df, cp = pd.DataFrame(rows), pd.DataFrame(comps)
    CM.write_csv(pd.concat(reps), out, "reproduction.csv")
    CM.write_csv(df, out, "metrics_by_variant.csv")
    CM.write_csv(cp, out, "comparisons.csv")
    CM.write_csv(pd.DataFrame(ext), out, "extremes.csv")
    v = verdict(cp)
    v["extremes"] = ext
    json.dump(v, open(os.path.join(out, "verdict.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2,
              default=float)
    keep = df["method"].isin([MAIN, "brusaferri", "aci_asym", "MG-OQT (TFT)"])
    cols = ["market", "variant", "method", "picp", "wgce_joint_pp", "wgce_gd_pp", "cc_raw", "mpiw", "is"]
    with pd.option_context("display.width", 220, "display.float_format", "{:.2f}".format):
        print("\n主算法、Brusaferri 完整流程、ACI（DDNN）与 TFT 主算法，四种口径（全部方法见 metrics_by_variant.csv）")
        print(df.loc[keep, cols].to_string(index=False))
        print("\n三项比较")
        print(cp.to_string(index=False))
    print("\n判定（R112）：")
    print(json.dumps(v, ensure_ascii=False, indent=2, default=float))
    return {k: v[k]["verdict"] for k in ("C1_d_joint", "C1_d_is", "C2_d_gd", "C2_d_is", "C3_ratio")}
