"""任务 33（v9.35 R123）：交叉拟合代价差值的自助区间（点估计与区间来自同一流程）。见 docs/protocol_v9.35.md。

问题：任务 32 的交叉拟合代价差值（正文表 5、附录表 B30）配的是样本内自助区间，两者来自不同流程。
本任务在每次重抽样中重复「选择半上选配置 → 评价半上算 IS 与 Δ → 两个方向平均」的完整交叉拟合流程，
给出交叉拟合差值本身的 95% 百分位区间。

两种重抽样（写定于运行之前）：
    主方案   分半块自助：沿用任务 32 的 28 天交替分半；在 A 半与 B 半内部分别对 28 天块有放回抽样，
             重组后的 A*、B* 仍互不重叠，选择日与评价日不会出现同一天。
    敏感性   7 天移动块自助：对全测试期按 7 天块重抽样，再按位置做 28 天交替分半（与第 5.3 节的块长一致）。
点估计：不重抽样时的交叉拟合差值，须与任务 32 的 pareto_comparisons.csv 一致（≤ 1e−9），否则中止。
只用缓存的基础预测与冻结参数；配置网格、目标、比较对与任务 32 完全相同；不选择任何参数。
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import common as CM
from . import t21_hour_tuned as T21
from . import t24_descriptive_checks as T24
from . import t32_pareto_frontier as T32

N_BOOT, SEED = 1000, 0
MIN_DEFINED = 20
TOL = 1e-9
SCHEMES = ("split_block28", "moving_block7")


# ------------------------------------------------------------------ 纯函数
def blocks_of(mask, block=T32.HALF_BLOCK):
    """mask 为真的日子按 28 天块分组，返回块的日下标列表（保持原顺序）。"""
    idx = np.where(mask)[0]
    keys = idx // block
    return [idx[keys == k] for k in np.unique(keys)]


def crossfit_idx(TR, ISS, ISN, fam, A, B, targets=T32.TARGETS):
    """与 T32.crossfit 相同的规则，但选择半与评价半由日下标数组 A、B 给出（可含重复日）。"""
    acc = {}
    for fit, ev in ((A, B), (B, A)):
        dF, iF = T32.stats(TR, ISS, ISN, fit)
        dE, iE = T32.stats(TR, ISS, ISN, ev)
        ref = T32.pick(dF, iF, np.ones(len(fam), bool))
        for f in T32.FAMILIES + ("union",):
            m = np.ones(len(fam), bool) if f == "union" else (fam == f)
            for d in (None,) + tuple(targets):
                j = T32.pick(dF, iF, m, d)
                c = np.nan if (j is None or ref is None) else 100 * (iE[j] / iE[ref] - 1)
                de = np.nan if j is None else dE[j]
                acc.setdefault((f, d), []).append((c, de))
    return {k: {"cost": float(np.mean([x[0] for x in v])), "delta_eval": float(np.mean([x[1] for x in v]))}
            for k, v in acc.items()}


def resample_split(n, rng, block=T32.HALF_BLOCK):
    """主方案：在 A、B 半内部分别有放回抽取 28 天块。"""
    A, B = T32.halves(n, block)
    out = []
    for mask in (A, B):
        bl = blocks_of(mask, block)
        pick = rng.integers(0, len(bl), len(bl))
        out.append(np.concatenate([bl[k] for k in pick]))
    return out


def boot_crossfit(TR, ISS, ISN, fam, scheme, n_boot=N_BOOT, seed=SEED, targets=T32.TARGETS):
    """返回 {(a, b, d): 差值数组}，{(f, d): 代价数组}；未定义的重抽样为 NaN。"""
    import exp1 as E1
    n = TR.shape[2]
    rng = np.random.default_rng(seed)
    diffs = {(a, b, d): [] for a, b in T32.COMPARE for d in targets}
    costs = {(f, d): [] for f in T32.FAMILIES + ("union",) for d in targets}
    boots7 = E1.boot_sets(n, n_boot, 7, seed=seed) if scheme == "moving_block7" else None
    for k in range(n_boot):
        if scheme == "split_block28":
            A, B = resample_split(n, rng)
            cf = crossfit_idx(TR, ISS, ISN, fam, A, B, targets)
        else:
            idx = boots7[k]
            cf = T32.crossfit(TR[:, :, idx], ISS[:, idx], ISN[:, idx], fam, targets)
        for a, b in T32.COMPARE:
            for d in targets:
                diffs[(a, b, d)].append(cf[(a, d)]["cost"] - cf[(b, d)]["cost"])
        for f in T32.FAMILIES + ("union",):
            for d in targets:
                costs[(f, d)].append(cf[(f, d)]["cost"])
    return {k: np.asarray(v, float) for k, v in diffs.items()}, {k: np.asarray(v, float) for k, v in costs.items()}


def interval(v):
    f = np.isfinite(v)
    if f.sum() < MIN_DEFINED:
        return np.nan, np.nan, float(f.mean())
    lo, hi = np.quantile(v[f], [0.025, 0.975])
    return float(lo), float(hi), float(f.mean())


# ------------------------------------------------------------------ 一个组合
def arrays(mk, base, D, s, ea, ee, sel_h):
    """与 T32.evaluate_combo 相同的配置与逐日数组。"""
    import exp1 as E1
    prm = T32.T20._frozen(mk)[E1.MAIN]
    y = D["y"][ea:ee]
    V = np.asarray(D["exists"][ea:ee], bool) & np.isfinite(y)
    G_ = {g: np.asarray(v[ea:ee], bool) for g, v in D["G"].items()}
    cfg = T32.configs(prm, sel_h)
    TR, ISS, ISN = [], [], []
    for fam, gh, gg in cfg:
        L, U = T32.run_config(D, prm, s, fam, gh, gg)
        tr, iss, isn, _ = T32.day_arrays(L[ea:ee], U[ea:ee], y, V, G_)
        TR.append(tr); ISS.append(iss); ISN.append(isn)
    return np.stack(TR), np.stack(ISS), np.stack(ISN), np.array([c[0] for c in cfg])


def evaluate_combo(mk, base, D, s, ea, ee, sel_h, ref32, checks, n_boot=N_BOOT):
    TR, ISS, ISN, fam = arrays(mk, base, D, s, ea, ee, sel_h)
    cf0 = T32.crossfit(TR, ISS, ISN, fam)
    # 复现核对：交叉拟合点估计须与任务 32 一致
    if ref32 is not None:
        r = ref32[(ref32["market"] == mk) & (ref32["base"] == base)]
        for _, z in r.iterrows():
            mine = cf0[(z["a"], z["target"])]["cost"] - cf0[(z["b"], z["target"])]["cost"]
            ok = (np.isnan(mine) and np.isnan(z["diff_crossfit_pp_is"])) or abs(mine - z["diff_crossfit_pp_is"]) <= TOL
            checks.append({"market": mk, "base": base, "a": z["a"], "b": z["b"], "target": z["target"],
                           "t32": z["diff_crossfit_pp_is"], "t33": mine, "status": "一致" if ok else "不一致"})
            if not ok:
                raise SystemExit(f"{mk} {base} {z['a']}-{z['b']} d={z['target']}：交叉拟合点估计与任务 32 不一致")
    rows, crow = [], []
    for scheme in SCHEMES:
        bd, bc = boot_crossfit(TR, ISS, ISN, fam, scheme, n_boot)
        for (a, b, d), v in bd.items():
            lo, hi, frac = interval(v)
            pt = cf0[(a, d)]["cost"] - cf0[(b, d)]["cost"]
            rows.append({"market": mk, "base": base, "scheme": scheme, "a": a, "b": b, "target": d,
                         "diff_crossfit_pp_is": pt, "lo": lo, "hi": hi, "share_boots_defined": frac,
                         "excludes_zero_below": bool(np.isfinite(pt) and np.isfinite(hi) and hi < 0),
                         "excludes_zero_above": bool(np.isfinite(pt) and np.isfinite(lo) and lo > 0)})
        for (f, d), v in bc.items():
            lo, hi, frac = interval(v)
            crow.append({"market": mk, "base": base, "scheme": scheme, "family": f, "target": d,
                         "cost_crossfit_pct": cf0[(f, d)]["cost"], "lo": lo, "hi": hi, "share_boots_defined": frac})
    return rows, crow


# ------------------------------------------------------------------ 报告规则（R123）
def verdict(comps):
    """R123 (b)(c)：按市场统计主方案下区间整体低于 / 高于零的组合数，规则与 R122 (c) 相同。"""
    c = pd.DataFrame(comps)
    c = c[(c["scheme"] == "split_block28") & (c["target"] == 4.0)]
    need = {"DE": 4, "ES": 4, "FR": 2}
    out = {}
    for (a, b), g in c.groupby(["a", "b"]):
        for mk, gm in g.groupby("market"):
            lower = int(gm["excludes_zero_below"].sum())
            higher = int(gm["excludes_zero_above"].sum())
            k = need.get(mk, int(np.ceil(len(gm) / 2 + 0.01)))
            word = "lower" if lower >= k else ("higher" if higher >= k else "no consistent difference")
            out[f"{a}-{b}|{mk}"] = {"n": int(len(gm)), "below": lower, "above": higher, "verdict": word}
    return out


def run(markets, out, n_boot=N_BOOT, **_):
    sel_h = T21.select_all(markets)
    d32 = CM.latest_out("t32_pareto_frontier")
    p32 = None if d32 is None else os.path.join(d32, "pareto_comparisons.csv")
    ref32 = pd.read_csv(p32, encoding="utf-8-sig") if p32 and os.path.exists(p32) else None
    if ref32 is None:
        raise SystemExit("找不到任务 32 的输出，无法做复现核对")
    comps, costs, checks = [], [], []
    for mk in markets:
        for base in T24.BASES.get(mk, ()):
            try:
                D0, D, s, ea, ee = CM.test_data(mk, base)
            except (SystemExit, FileNotFoundError, KeyError, ValueError) as e:
                print(f"  {mk} {base}：跳过（{e}）")
                continue
            r, c = evaluate_combo(mk, base, D, s, ea, ee, sel_h[mk]["gamma_hour"], ref32, checks, n_boot)
            comps += r
            costs += c
            print(f"  {mk} {base}：完成")
    CM.write_csv(pd.DataFrame(comps), out, "crossfit_boot_comparisons.csv")
    CM.write_csv(pd.DataFrame(costs), out, "crossfit_boot_costs.csv")
    CM.write_csv(pd.DataFrame(checks), out, "checks.csv")
    v = verdict(comps)
    json.dump(v, open(os.path.join(out, "verdict.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format, "display.max_rows", 500):
        print(pd.DataFrame(comps).to_string(index=False))
    print(json.dumps(v, ensure_ascii=False, indent=1))
    return {"n_rows": len(comps), "verdict": v}
