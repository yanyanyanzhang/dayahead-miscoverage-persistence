"""任务 32（v9.34 R122）：持续性—锐度的二维帕累托前沿。见 docs/protocol_v9.34.md。

问题：把持续性 Δ 降到某一水平，最少要付出多少平均 IS？这一代价是否因反馈结构而不同？
四个结构族，同一引擎、同一缩放分数、同一暖启动，测试期评价：
    hour    只含小时项          γ_hour ∈ H
    shared  小时项 + 共享截距   γ_hour ∈ H × γ_group ∈ G
    gd      小时项 + G_D 五组   γ_hour ∈ H × γ_group ∈ G
    nested  小时项 + 共享截距 + G_D 五组，γ_hour ∈ H × γ_group ∈ G（共享截距与状态组用同一 γ_group）
H、G 见下；冻结步长与任务 21 的选定步长自动并入网格，供复现核对。

量：
    代价 cost(F, d) = 族 F 中 |Δ| ≤ d 的配置里最小的 IS，相对全部配置（四族之并）IS 最小值的百分比；d ∈ TARGETS。
               用 |Δ| 而不是 Δ：步长过大时 Δ 变负（过度修正），同样是时间依赖，不算达到目标。
    IS 最优处的 Δ：每族与四族之并中 IS 最小的配置的 Δ。
两种估计：
    样本内     全测试期；7 天块自助（1,000 次）在每次重抽样里重新取包络，给出成对差值的百分位区间。
    交叉拟合   测试期按 28 天块交替分为 A、B 两半；在一半上按上面的规则选配置，在另一半上评价 IS 与 Δ，
               两个方向取平均。用来去掉「配置越多、样本内包络越乐观」的选择偏差（二维族有 42 个配置，hour 只有 7 个）。
报告规则见登记文件；verdict() 逐条实现。只用缓存的基础预测与冻结的其他参数，不选择任何参数。
复现核对（不通过即中止）：每个组合上，hour（选定步长）、shared、gd、nested（冻结步长）的测试期 Δ 与 IS
与任务 29 的 metrics_all_bases.csv 一致（Δ ≤ 1e−9 个百分点，IS 相对差 ≤ 1e−9）。
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import common as CM
from . import sets as ST
from . import t20_hour_only as T20
from . import t21_hour_tuned as T21
from . import t23_temporal_effect as T23
from . import t24_descriptive_checks as T24
from . import t28_decomposition_checks as T28
from . import t29_v12_checks as T29

ALPHA = T20.ALPHA
H = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5)
G = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1)
FAMILIES = ("hour", "shared", "gd", "nested")
TARGETS = (4.0, 2.0)                                 # |Δ| ≤ 4（约为 ACI 的一半）与 |Δ| ≤ 2（接近独立）
COMPARE = (("shared", "hour"), ("nested", "shared"), ("gd", "hour"))
HALF_BLOCK = 28
N_BOOT, SEED, BLOCK = 1000, 0, 7
TOL_PP, TOL_REL = 1e-9, 1e-9
REQUIRE_T29 = True
KEYS = ("00", "01", "10", "11")
REF_METHOD = {"hour": T29.HOUR, "shared": T29.SHARED, "gd": T29.GD, "nested": T29.NESTED}


# ------------------------------------------------------------------ 配置与区间
def grids(prm, sel_h):
    h = sorted(set(H) | {float(sel_h), float(prm["gamma_hour"])})
    g = sorted(set(G) | {float(prm["gamma_group"])})
    return h, g


def configs(prm, sel_h):
    h, g = grids(prm, sel_h)
    out = [("hour", gh, 0.0) for gh in h]
    out += [(f, gh, gg) for f in ("shared", "gd", "nested") for gh in h for gg in g]
    return out


def run_config(D, prm, s, fam, gh, gg):
    p = dict(prm, gamma_hour=gh, gamma_group=gg)
    if fam == "hour":
        return T20.hour_only(D, prm, s, gamma_hour=gh)[:2]
    if fam == "shared":
        return T28.shared(D, prm, s, gamma_hour=gh, gamma_group=gg)[:2]
    if fam == "gd":
        return T20.main_gd(D, p, s)[:2]
    if fam == "nested":
        return T29.nested(D, p, s)[:2]
    raise ValueError(fam)


def day_arrays(L, U, y, V, G_):
    """逐日的转移计数 (4, n)、IS 之和与有限时段数 (n,)，以及五组最大偏差。"""
    import exp1 as E1
    anym, _, _, ok = T29.tail_miss(L, U, y, V)
    tr = T23.transitions(anym, ok)
    Ls, Us, kind = ST.as_sets(L, U)
    fin = np.asarray(V, bool) & (kind == ST.FIN)
    with np.errstate(invalid="ignore"):
        isc = np.where(fin, ST.interval_score(Ls, Us, y, ALPHA), 0.0)
    sg = T24.group_rows(L, U, y, V, G_, list(E1.CAL_AXES))
    gd5 = max(abs(r["dev_pp"]) for r in sg) if sg else np.nan
    return np.stack([tr[k] for k in KEYS]).astype(float), isc.sum(axis=1), fin.sum(axis=1).astype(float), gd5


# ------------------------------------------------------------------ 纯函数：统计量、包络、代价
def stats(TR, ISS, ISN, sel=None):
    """TR：(C, 4, n)；ISS、ISN：(C, n)。sel 为天的下标或布尔掩码。返回 (Δ 百分点 (C,), IS (C,))。"""
    if sel is not None:
        TR, ISS, ISN = TR[:, :, sel], ISS[:, sel], ISN[:, sel]
    s = TR.sum(axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        p01 = s[:, 1] / (s[:, 0] + s[:, 1])
        p11 = s[:, 3] / (s[:, 2] + s[:, 3])
        is_ = ISS.sum(axis=1) / ISN.sum(axis=1)
    return 100 * (p11 - p01), is_


def pick(delta, is_, mask, d=None):
    """mask 内（且 |Δ| ≤ d，若给出）IS 最小的配置下标；没有则返回 None。"""
    ok = mask & np.isfinite(is_) & np.isfinite(delta)
    if d is not None:
        ok &= np.abs(delta) <= d
    if not ok.any():
        return None
    idx = np.where(ok)[0]
    return int(idx[np.argmin(is_[idx])])


def costs(delta, is_, fam, targets=TARGETS):
    """返回 {(族, d): 代价 %}，d = None 表示无约束；族含 'union'。参照为四族之并的最小 IS。"""
    allm = np.ones(len(fam), bool)
    ref = pick(delta, is_, allm)
    out = {}
    for f in FAMILIES + ("union",):
        m = allm if f == "union" else (fam == f)
        for d in (None,) + tuple(targets):
            j = pick(delta, is_, m, d)
            out[(f, d)] = np.nan if j is None or ref is None else 100 * (is_[j] / is_[ref] - 1)
    return out


def front(delta, is_):
    """帕累托前沿（IS 升序、|Δ| 严格下降）的下标。"""
    order = np.argsort(is_)
    keep, best = [], np.inf
    for j in order:
        if np.isfinite(delta[j]) and abs(delta[j]) < best:
            keep.append(int(j))
            best = abs(delta[j])
    return keep


def halves(n, block=HALF_BLOCK):
    a = (np.arange(n) // block) % 2 == 0
    return a, ~a


def crossfit(TR, ISS, ISN, fam, targets=TARGETS):
    """在一半上选、另一半上评；两个方向平均。返回 {(族, d): {'cost': %, 'delta_eval': pp}}，d=None 为无约束。"""
    A, B = halves(TR.shape[2])
    acc = {}
    for fit, ev in ((A, B), (B, A)):
        dF, iF = stats(TR, ISS, ISN, fit)
        dE, iE = stats(TR, ISS, ISN, ev)
        ref = pick(dF, iF, np.ones(len(fam), bool))
        for f in FAMILIES + ("union",):
            m = np.ones(len(fam), bool) if f == "union" else (fam == f)
            for d in (None,) + tuple(targets):
                j = pick(dF, iF, m, d)
                c = np.nan if j is None else 100 * (iE[j] / iE[ref] - 1)
                de = np.nan if j is None else dE[j]
                acc.setdefault((f, d), []).append((c, de))
    return {k: {"cost": float(np.mean([x[0] for x in v])), "delta_eval": float(np.mean([x[1] for x in v])),
                "n_directions_defined": int(sum(np.isfinite(x[0]) for x in v))} for k, v in acc.items()}


def boot_diffs(TR, ISS, ISN, fam, boots, targets=TARGETS):
    """每次重抽样重新取包络；返回 {(a, b, d): (点估计, 下界, 上界, 有定义的比例)}，差值为 cost(a) − cost(b)。"""
    d0, i0 = stats(TR, ISS, ISN)
    c0 = costs(d0, i0, fam, targets)
    rec = {(a, b, d): [] for a, b in COMPARE for d in targets}
    for idx in boots:
        db, ib = stats(TR, ISS, ISN, idx)
        cb = costs(db, ib, fam, targets)
        for a, b in COMPARE:
            for d in targets:
                rec[(a, b, d)].append(cb[(a, d)] - cb[(b, d)])
    out = {}
    for (a, b, d), v in rec.items():
        v = np.asarray(v, float)
        f = np.isfinite(v)
        lo, hi = (np.quantile(v[f], [0.025, 0.975]) if f.sum() >= 20 else (np.nan, np.nan))
        out[(a, b, d)] = (c0[(a, d)] - c0[(b, d)], float(lo), float(hi), float(f.mean()))
    return out, c0


# ------------------------------------------------------------------ 一个组合
def evaluate_combo(mk, base, D, s, ea, ee, sel_h, n_boot=N_BOOT):
    import exp1 as E1
    prm = T20._frozen(mk)[E1.MAIN]
    y = D["y"][ea:ee]
    V = np.asarray(D["exists"][ea:ee], bool) & np.isfinite(y)
    G_ = {g: np.asarray(v[ea:ee], bool) for g, v in D["G"].items()}
    cfg = configs(prm, sel_h)
    TR, ISS, ISN, GD5 = [], [], [], []
    for fam, gh, gg in cfg:
        L, U = run_config(D, prm, s, fam, gh, gg)
        tr, iss, isn, gd5 = day_arrays(L[ea:ee], U[ea:ee], y, V, G_)
        TR.append(tr)
        ISS.append(iss)
        ISN.append(isn)
        GD5.append(gd5)
    TR, ISS, ISN = np.stack(TR), np.stack(ISS), np.stack(ISN)
    fam = np.array([c[0] for c in cfg])
    delta, is_ = stats(TR, ISS, ISN)
    rows = [{"market": mk, "base": base, "family": f, "gamma_hour": gh, "gamma_group": gg,
             "day_gain": gh + 24 * gg if f in ("shared", "nested") else gh, "delta_pp": float(delta[j]),
             "is": float(is_[j]), "gd5_max_pp": float(GD5[j]),
             "frozen": bool((f == "hour" and np.isclose(gh, sel_h)) or
                            (f != "hour" and np.isclose(gh, prm["gamma_hour"]) and np.isclose(gg, prm["gamma_group"])))}
            for j, (f, gh, gg) in enumerate(cfg)]
    allm = np.ones(len(fam), bool)
    for r, j in zip(rows, range(len(rows))):
        r["on_union_front"] = j in set(front(delta, is_))
    for f in FAMILIES:
        fr = set(np.where(fam == f)[0][front(delta[fam == f], is_[fam == f])])
        for j in range(len(rows)):
            if fam[j] == f:
                rows[j]["on_family_front"] = j in fr
    boots = E1.boot_sets(ee - ea, n_boot, BLOCK, seed=SEED)
    bd, c0 = boot_diffs(TR, ISS, ISN, fam, boots)
    cf = crossfit(TR, ISS, ISN, fam)
    summ = []
    for f in FAMILIES + ("union",):
        m = allm if f == "union" else (fam == f)
        jopt = pick(delta, is_, m)
        for d in (None,) + TARGETS:
            summ.append({"market": mk, "base": base, "family": f, "target": "none" if d is None else d,
                         "n_configs": int(m.sum()), "cost_insample_pct": c0[(f, d)],
                         "cost_crossfit_pct": cf[(f, d)]["cost"], "delta_eval_crossfit_pp": cf[(f, d)]["delta_eval"],
                         "crossfit_directions_defined": cf[(f, d)]["n_directions_defined"],
                         "delta_at_is_opt_pp": float(delta[jopt]) if (d is None and jopt is not None) else np.nan})
    comps = []
    for (a, b, d), (pt, lo, hi, frac) in bd.items():
        comps.append({"market": mk, "base": base, "a": a, "b": b, "target": d, "diff_insample_pp_is": pt,
                      "lo": lo, "hi": hi, "share_boots_defined": frac,
                      "diff_crossfit_pp_is": cf[(a, d)]["cost"] - cf[(b, d)]["cost"]})
    return rows, summ, comps, (delta, is_, fam, cfg)


def check_t29(mk, base, rows, t29, checks):
    if t29 is None:
        if REQUIRE_T29:
            raise SystemExit("找不到任务 29 的 metrics_all_bases.csv：R122 要求先与其核对")
        checks.append({"market": mk, "base": base, "check": "任务 29", "status": "未找到（测试）"})
        return
    ref = t29[(t29["market"] == mk) & (t29["base"] == base) & (t29["source"] == "replay")].set_index("method")
    for f, m in REF_METHOD.items():
        got = [r for r in rows if r["family"] == f and r["frozen"]]
        if len(got) != 1 or m not in ref.index:
            raise SystemExit(f"{mk} {base} {f}：网格中没有唯一的冻结配置，或任务 29 缺少 {m}")
        dd = abs(got[0]["delta_pp"] - float(ref.loc[m, "delta_pp"]))
        di = abs(got[0]["is"] - float(ref.loc[m, "is"])) / max(1.0, abs(float(ref.loc[m, "is"])))
        ok = dd <= TOL_PP and di <= TOL_REL
        checks.append({"market": mk, "base": base, "family": f, "check": "任务 29 Δ 与 IS", "max_diff": max(dd, di),
                       "status": "一致" if ok else "不一致"})
        if not ok:
            raise SystemExit(f"{mk} {base} {f}：Δ 或 IS 与任务 29 不一致（{dd:.2e} pp，{di:.2e}），按 R122 中止")


# ------------------------------------------------------------------ 报告规则（R122）
def verdict(summ, comps):
    s = pd.DataFrame(summ)
    c = pd.DataFrame(comps)
    out = {}
    u = s[(s["family"] == "union")]
    for d in TARGETS:
        x = u[u["target"] == d]["cost_crossfit_pct"].dropna()
        out[f"a_cost_union_d{d:g}"] = {"n_defined": int(len(x)), "median_pct": float(x.median()) if len(x) else np.nan,
                                       "min_pct": float(x.min()) if len(x) else np.nan,
                                       "max_pct": float(x.max()) if len(x) else np.nan}
    z = u[u["target"] == "none"]["delta_eval_crossfit_pp"]
    k = int((z >= 2.0).sum())
    out["b_is_optimum_not_independent"] = {"n": int(len(z)), "n_delta_eval_ge_2": k,
                                           "range_pp": [float(z.min()), float(z.max())] if len(z) else None,
                                           "wording": ("the interval-score optimum leaves persistence in nearly all "
                                                       "combinations" if k >= 10 else f"in {k} of {len(z)} combinations")}
    res = {}
    for a, b in COMPARE:
        for d in TARGETS:
            x = c[(c["a"] == a) & (c["b"] == b) & (c["target"] == d)]
            by = {}
            for mk, g in x.groupby("market"):
                n = len(g)
                need = n // 2 + 1
                lower = int(((g["diff_crossfit_pp_is"] < 0) & (g["hi"] < 0)).sum())
                higher = int(((g["diff_crossfit_pp_is"] > 0) & (g["lo"] > 0)).sum())
                w = (f"{a} lowers the cost" if lower >= need else f"{a} raises the cost" if higher >= need
                     else "no consistent difference")
                by[mk] = {"n": n, "need": need, "n_lower": lower, "n_higher": higher, "wording": w}
            res[f"{a}_vs_{b}_d{d:g}"] = by
    out["c_d_structure"] = res
    return out


# ------------------------------------------------------------------ 作图
def figure(rows, t29, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.DataFrame(rows)
    combos = list(dict.fromkeys(zip(df["market"], df["base"])))
    nc = 6
    nr = int(np.ceil(len(combos) / nc))
    fig, ax = plt.subplots(nr, nc, figsize=(3.0 * nc, 2.7 * nr), squeeze=False)
    col = {"hour": "#2c7fb8", "shared": "#7b3294", "gd": "#1b7837", "nested": "#c0392b"}
    for k, (mk, base) in enumerate(combos):
        a = ax[k // nc, k % nc]
        x = df[(df["market"] == mk) & (df["base"] == base)]
        ref = x["is"].min()
        for f, cc in col.items():
            z = x[x["family"] == f]
            a.scatter(100 * (z["is"] / ref - 1), z["delta_pp"], s=5, color=cc, alpha=0.25)
            fz = z[z["on_family_front"]].sort_values("is")
            a.plot(100 * (fz["is"] / ref - 1), fz["delta_pp"], "-", color=cc, lw=1.2, label=f)
        if t29 is not None:
            r = t29[(t29["market"] == mk) & (t29["base"] == base) & (t29["source"] == "replay")].set_index("method")
            for m, mm, cc in ((T29.ACI, "o", "#555555"), (T29.AGACI, "^", "#e08214")):
                if m in r.index:
                    a.scatter(100 * (r.loc[m, "is"] / ref - 1), r.loc[m, "delta_pp"], marker=mm, color=cc, s=22, zorder=3)
        for d in TARGETS:
            for sgn in (1, -1):
                a.axhline(sgn * d, color="#bbbbbb", lw=0.6, ls=":")
        a.axhline(0, color="#999999", lw=0.6)
        a.set_title(f"{mk} {base}", fontsize=8)
        a.set_xlim(left=-0.3)
        a.tick_params(labelsize=7)
    for k in range(len(combos), nr * nc):
        ax[k // nc, k % nc].axis("off")
    ax[0, 0].legend(fontsize=6)
    fig.supxlabel("Mean interval score above the best configuration (%)", fontsize=9)
    fig.supylabel("Clustering Δ (pp)", fontsize=9)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig_pareto_fronts.{ext}"), dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ 主流程
def run(markets, out, n_boot=N_BOOT, **_):
    sel_h = T21.select_all(markets)
    d29 = CM.latest_out("t29_v12_checks")
    p29 = None if d29 is None else os.path.join(d29, "metrics_all_bases.csv")
    t29 = pd.read_csv(p29, encoding="utf-8-sig") if p29 and os.path.exists(p29) else None
    rows, summ, comps, checks = [], [], [], []
    for mk in markets:
        for base in T24.BASES.get(mk, ()):
            try:
                D0, D, s, ea, ee = CM.test_data(mk, base)
            except (SystemExit, FileNotFoundError, KeyError, ValueError) as e:
                checks.append({"market": mk, "base": base, "check": "数据", "status": f"跳过：{e}"})
                print(f"  {mk} {base}：跳过（{e}）")
                continue
            r, sm, cp, _ = evaluate_combo(mk, base, D, s, ea, ee, sel_h[mk]["gamma_hour"], n_boot)
            check_t29(mk, base, r, t29, checks)
            rows += r
            summ += sm
            comps += cp
            print(f"  {mk} {base}：{len(r)} 个配置完成")
    df, sm, cp = pd.DataFrame(rows), pd.DataFrame(summ), pd.DataFrame(comps)
    for x, name in ((df, "pareto_configs.csv"), (sm, "pareto_costs.csv"), (cp, "pareto_comparisons.csv"),
                    (pd.DataFrame(checks), "checks.csv")):
        CM.write_csv(x, out, name)
    v = verdict(summ, comps) if len(sm) else {}
    json.dump(v, open(os.path.join(out, "verdict.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2,
              default=float)
    if len(df):
        figure(rows, t29, out)
        with pd.option_context("display.width", 220, "display.float_format", "{:.2f}".format, "display.max_rows", 400):
            print(sm[sm["target"] != "none"].to_string(index=False))
            print(cp.to_string(index=False))
    print(json.dumps(v, ensure_ascii=False, indent=1, default=float))
    return {"n_configs": len(df), "verdict": v}
