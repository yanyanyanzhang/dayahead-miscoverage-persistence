"""任务 33（v9.35 R124，并为 R127a 计算 lag1）：常用校准器族进入同一前沿；保存逐日数组。见 docs/protocol_v9.35.md。

校准器族（同一缩放分数、同一起点 s 与暖启动；FR 沿用 DE 的冻结参数，冻结文件由 confirm_market 复制）：
    hour、shared、gd、nested   与任务 32 完全相同（t32.configs / t32.run_config），133 个配置       U0
    aci          exp1.run_method("aci_asym")，γ ∈ ACI_GAMMAS × 窗口 ∈ WINDOWS，32 个                      U0
    cpid         calib_ext.calibrate_cpid，lr ∈ CPID_LR × KI ∈ CPID_KI，其余为作者值，14 个                U0
    rolling_cqr  exp1.run_method("rolling_cqr_asym")，窗口 ∈ WINDOWS，4 个                               U0
    agaci        posthoc.agaci.agaci（冻结 ACI 窗口与 GAMMAS），1 个                                       U0
    lag1         posthoc.lagmiss.hour_lag1，γ_hour ∈ H × γ_lag ∈ GAMMA_LAG_GRID，42 个                   只在 U1
    hour_fine    T20.hour_only，γ_hour ∈ HOUR_FINE，15 个；只用于任务 36 (e) 的一维路径，不进入任何族之并
U0 = 184 个配置；U1 = U0 ∪ lag1 = 226 个。R124 的全部判定只用 U0；U1 只作描述。

逐日数组（任务 34、36、37 共用）：每个组合一个 daily_<市场>_<基础预测>.npz，覆盖 [2020-07-01, 测试期末)：
    TR (C, 4, n)       转移计数 00、01、10、11（第 d 天的计数为「第 d−1 天 → 第 d 天」；窗口第一天的转移须由
                       使用者置零，见 window()）
    ISS、ISN (C, n)    区间得分之和与有限时段数（与 t32.day_arrays 相同）
    miss_any、miss_lo、miss_hi (C, n, 24)   漏覆盖指示（集合语义；空集只计入 any；与 t29.tail_miss 相同）
    width (C, n, 24)   有限区间的宽度（float32），其余为 NaN
    V (n, 24)、y (n, 24)、days、test_start
    raw_*              原始分位的同样数组（不进入任何族之并）
    lag_theta (C_lag, n, 4)、lag_rows   lag1 的四个滞后系数（同侧 lo、异侧 lo、同侧 hi、异侧 hi）
区间本身不保存：任务 37 只用少数几个被选中的配置，用 run_config() 重算即可（确定性计算）。

测试期指标与交叉拟合：
    测试期窗口 [ea, ee)，第一天的转移置零，与任务 29、32 的口径逐位相同。
    交叉拟合按任务 32：测试期按 28 天块交替分 A、B 两半，一半上选、另一半上评，两个方向取平均。
    代价的参照一律为 U0 在拟合半上的 IS 最优配置（U1 与 lag1 的代价因此可为负）。

复现核对（R124；前三项不通过即中止）：
    (1) OQT 四族全部配置的测试期 Δ 与 IS 与任务 32 的 pareto_configs.csv 一致；
    (2) aci 冻结配置与 agaci 与任务 29 的 metrics_all_bases.csv 一致；
    (3) TFT 上 rolling_cqr、aci、cpid（选参版与作者默认）的冻结配置与原运行 lu.npz 逐元素一致；
    (4) lag1 在 γ_lag = 0 时与相同 γ_hour 的 hour_only 逐元素一致（每个组合一次）；不一致即中止；
    (5) 其余有 lu.npz 的深度基础预测上同 (3)，只记录；LEAR-QRA 与 DDNN 没有 lu.npz，记为未核对。
报告规则见登记文件 R124；verdict() 逐条实现，numbers.json 写入摘要与 Highlights 需要的数字。
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import agaci as AG
from . import common as CM
from . import lagmiss as LM
from . import sets as ST
from . import t20_hour_only as T20
from . import t21_hour_tuned as T21
from . import t23_temporal_effect as T23
from . import t24_descriptive_checks as T24
from . import t29_v12_checks as T29
from . import t32_pareto_frontier as T32

ALPHA = T20.ALPHA
WINDOWS = (60, 90, 182, 365)
ACI_GAMMAS = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1)
CPID_LR = (0.0025, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)
CPID_KI = (0.0, 10.0)
HOUR_FINE = (0.01, 0.015, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0)
OQT = ("hour", "shared", "gd", "nested")
U0_FAMILIES = OQT + ("aci", "cpid", "rolling_cqr", "agaci")
U1_FAMILIES = U0_FAMILIES + ("lag1",)
ALL_FAMILIES = U1_FAMILIES + ("hour_fine",)
TARGETS = T32.TARGETS
N_U0, N_U1 = 184, 226                                    # R124 登记的配置数；不符即中止
TOL_PP, TOL_REL = 1e-9, 1e-9
REQUIRE_REFS = True                                      # 单元测试中可关闭
LU_NAMES = {("rolling_cqr", "frozen"): "rolling_cqr_asym", ("aci", "frozen"): "aci_asym",
            ("cpid", "author"): "brusaferri", ("cpid", "tuned"): "cpid_tuned"}
KEYS = T32.KEYS


# ------------------------------------------------------------------ 冻结参数
def frozen_params(mk):
    """返回 (exp1 冻结参数 chosen, MG-OQT 参数, cpid 选参版参数)。FR 的文件为 DE 的副本（confirm_market）。"""
    import exp1 as E1
    from bench_ext import freeze_path as cpid_path
    chosen = T20._frozen(mk)
    cp = json.load(open(cpid_path(mk, "scaled"), encoding="utf-8"))["chosen"]
    return chosen, chosen[E1.MAIN], {"lr": float(cp["lr"]), "KI": float(cp["KI"])}


# ------------------------------------------------------------------ 配置表
def _row(family, **kw):
    r = {"family": family, "gamma_hour": np.nan, "gamma_group": np.nan, "gamma": np.nan, "window": np.nan,
         "lr": np.nan, "KI": np.nan, "gamma_lag": np.nan, "frozen": False, "frozen_kind": ""}
    r.update(kw)
    r["in_u0"] = family in U0_FAMILIES
    r["in_u1"] = family in U1_FAMILIES
    return r


def _close(a, b):
    return bool(np.isclose(float(a), float(b), rtol=0, atol=1e-12))


def configs(prm, sel_h, aci_frozen, cpid_tuned, rolling_frozen):
    """全部配置（顺序固定）。冻结配置须在网格内，否则中止（R124 的配置数是登记的）。"""
    from calib_ext import CPID_DEFAULT
    out = []
    for fam, gh, gg in T32.configs(prm, sel_h):
        fr = (_close(gh, sel_h) if fam == "hour"
              else _close(gh, prm["gamma_hour"]) and _close(gg, prm["gamma_group"]))
        out.append(_row(fam, gamma_hour=gh, gamma_group=gg if fam != "hour" else np.nan, frozen=fr,
                        frozen_kind=("selected" if fam == "hour" else "mgoqt") if fr else ""))
    for g in ACI_GAMMAS:
        for w in WINDOWS:
            fr = _close(g, aci_frozen["gamma"]) and int(w) == int(aci_frozen["window"])
            out.append(_row("aci", gamma=g, window=w, frozen=fr, frozen_kind="frozen" if fr else ""))
    for lr in CPID_LR:
        for ki in CPID_KI:
            kind = ("tuned" if _close(lr, cpid_tuned["lr"]) and _close(ki, cpid_tuned["KI"]) else
                    "author" if _close(lr, CPID_DEFAULT["lr"]) and _close(ki, CPID_DEFAULT["KI"]) else "")
            out.append(_row("cpid", lr=lr, KI=ki, frozen=bool(kind), frozen_kind=kind))
    for w in WINDOWS:
        fr = int(w) == int(rolling_frozen["window"])
        out.append(_row("rolling_cqr", window=w, frozen=fr, frozen_kind="frozen" if fr else ""))
    out.append(_row("agaci", window=aci_frozen["window"], frozen=True, frozen_kind="frozen"))
    hl, _ = T32.grids(prm, sel_h)
    for gh in hl:
        for gl in LM.GAMMA_LAG_GRID:
            out.append(_row("lag1", gamma_hour=gh, gamma_lag=gl))
    for gh in HOUR_FINE:
        out.append(_row("hour_fine", gamma_hour=gh))
    for i, r in enumerate(out):
        r["idx"] = i
    check_config_table(out, cpid_tuned)
    return out


def check_config_table(cfg, cpid_tuned):
    n0 = sum(r["in_u0"] for r in cfg)
    n1 = sum(r["in_u1"] for r in cfg)
    if (n0, n1) != (N_U0, N_U1):
        raise SystemExit(f"配置数 U0 = {n0}、U1 = {n1}，与 R124 登记的 {N_U0}、{N_U1} 不符：中止")
    need = {"aci": ("frozen",), "rolling_cqr": ("frozen",), "cpid": ("tuned", "author"), "agaci": ("frozen",)}
    if _close(cpid_tuned["lr"], 0.01) and _close(cpid_tuned["KI"], 10.0):
        need["cpid"] = ("tuned",)                         # 选参版恰为作者值时只标一次
    for fam, kinds in need.items():
        for k in kinds:
            if sum(r["family"] == fam and r["frozen_kind"] == k for r in cfg) != 1:
                raise SystemExit(f"{fam} 的冻结配置（{k}）不在 R124 的网格中或不唯一：中止")
    for fam in OQT:
        if sum(r["family"] == fam and r["frozen"] for r in cfg) != 1:
            raise SystemExit(f"{fam} 的冻结配置不唯一：中止")


# ------------------------------------------------------------------ 区间
def run_config(D, mk, chosen, prm, s, ea, r):
    """返回一个配置的 (L, U, info)，长度与 D 相同。"""
    import exp1 as E1
    import calib_ext as X
    f = r["family"]
    if f in OQT:
        L, U = T32.run_config(D, prm, s, f, r["gamma_hour"], 0.0 if f == "hour" else r["gamma_group"])
        return L, U, {}
    if f == "hour_fine":
        return T20.hour_only(D, prm, s, gamma_hour=r["gamma_hour"])
    if f == "aci":
        p = dict(chosen["aci_asym"], gamma=float(r["gamma"]), window=int(r["window"]))
        return E1.run_method("aci_asym", p, D, "scaled", s, ea)
    if f == "rolling_cqr":
        p = dict(chosen["rolling_cqr_asym"], window=int(r["window"]))
        return E1.run_method("rolling_cqr_asym", p, D, "scaled", s, ea)
    if f == "cpid":
        return X.calibrate_cpid(E1.make_score(D, "scaled", "cpid"), start=s, alpha=ALPHA,
                                lr=float(r["lr"]), KI=float(r["KI"]))
    if f == "agaci":
        return AG.agaci(D, chosen["aci_asym"], s)
    if f == "lag1":
        return LM.hour_lag1(D, prm, s, gamma_hour=r["gamma_hour"], gamma_lag=r["gamma_lag"])
    raise ValueError(f)


# ------------------------------------------------------------------ 逐日数组（纯函数）
def day_block(L, U, y, V):
    """一个配置在一段日期上的逐日数组。返回 dict：tr (4, n)、iss、isn (n,)、any、lo、hi (n, 24)、width (n, 24)。"""
    anym, below, above, ok = T29.tail_miss(L, U, y, V)
    tr = T23.transitions(anym, ok)
    Ls, Us, kind = ST.as_sets(L, U)
    fin = np.asarray(V, bool) & (kind == ST.FIN)
    with np.errstate(invalid="ignore"):
        isc = np.where(fin, ST.interval_score(Ls, Us, y, ALPHA), 0.0)
        w = np.where(fin, Us - Ls, np.nan).astype(np.float32)
    nan_v = np.asarray(V, bool) & (kind == ST.NAN)
    return {"tr": np.stack([tr[k] for k in KEYS]).astype(np.int32), "iss": isc.sum(axis=1),
            "isn": fin.sum(axis=1).astype(np.int32), "any": anym, "lo": below, "hi": above, "width": w,
            "nan_v": nan_v}


def window(TR, ISS, ISN, a, b):
    """截取第 a 至 b−1 天（相对数组起点）；第 a 天的转移来自窗口之外，置零。"""
    tr = np.array(TR[..., a:b], copy=True)
    tr[..., 0] = 0
    return tr, ISS[..., a:b], ISN[..., a:b]


def stats(TR, ISS, ISN, sel=None):
    """TR (C, 4, n)。返回 (Δ pp, p01, p11, IS)，各为 (C,)。sel 为天的掩码或下标。"""
    if sel is not None:
        TR, ISS, ISN = TR[:, :, sel], ISS[:, sel], ISN[:, sel]
    s = TR.sum(axis=2).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        p01 = s[:, 1] / (s[:, 0] + s[:, 1])
        p11 = s[:, 3] / (s[:, 2] + s[:, 3])
        is_ = ISS.sum(axis=1) / ISN.sum(axis=1)
    return 100 * (p11 - p01), p01, p11, is_


def masks(fam):
    """族之并与各族的掩码。U0、U1 按 R124；hour_fine 不在任何族之并中。"""
    fam = np.asarray(fam)
    m = {f: fam == f for f in ALL_FAMILIES}
    m["U0"] = np.isin(fam, U0_FAMILIES)
    m["U1"] = np.isin(fam, U1_FAMILIES)
    return m


def insample(TR, ISS, ISN, fam, targets=TARGETS):
    """测试期样本内：每个集合的 IS 最优处 Δ 与代价（参照为 U0 的 IS 最优配置）。"""
    d, p01, p11, is_ = stats(TR, ISS, ISN)
    M = masks(fam)
    ref = T32.pick(d, is_, M["U0"])
    out = {}
    for k, m in M.items():
        for t in (None,) + tuple(targets):
            j = T32.pick(d, is_, m, t)
            out[(k, t)] = {"cost": np.nan if j is None or ref is None else 100 * (is_[j] / is_[ref] - 1),
                           "delta": np.nan if j is None else float(d[j]), "idx": j}
    return out


def crossfit(TR, ISS, ISN, fam, targets=TARGETS, block=T32.HALF_BLOCK):
    """任务 32 的交叉拟合，推广到任意族与 U0、U1；参照为 U0 在拟合半上的 IS 最优配置。

    返回 {(集合, d): {cost, delta_eval, p01_eval, p11_eval, n_directions_defined, idx_A, idx_B}}，
    idx_A、idx_B 为在 A 半、B 半上选出的配置。
    """
    A, B = T32.halves(TR.shape[2], block)
    M = masks(fam)
    acc = {}
    for name, fit, ev in (("A", A, B), ("B", B, A)):
        dF, _, _, iF = stats(TR, ISS, ISN, fit)
        dE, p01E, p11E, iE = stats(TR, ISS, ISN, ev)
        ref = T32.pick(dF, iF, M["U0"])
        for k, m in M.items():
            for t in (None,) + tuple(targets):
                j = T32.pick(dF, iF, m, t)
                acc.setdefault((k, t), []).append(
                    (np.nan if j is None else 100 * (iE[j] / iE[ref] - 1),
                     np.nan if j is None else dE[j], np.nan if j is None else p01E[j],
                     np.nan if j is None else p11E[j], j))
    out = {}
    for key, v in acc.items():
        arr = np.array([x[:4] for x in v], float)
        out[key] = {"cost": float(np.mean(arr[:, 0])), "delta_eval": float(np.mean(arr[:, 1])),
                    "p01_eval": float(np.mean(arr[:, 2])), "p11_eval": float(np.mean(arr[:, 3])),
                    "n_directions_defined": int(np.isfinite(arr[:, 0]).sum()), "idx_A": v[0][4], "idx_B": v[1][4]}
    return out


# ------------------------------------------------------------------ 一个组合
def compute_combo(mk, base, D, s, ea, ee, sel_h, G=None, progress=True):
    """计算全部配置在 [s, ee) 上的逐日数组。返回 (cfg, arrays)。G 为分组（用于测试期五组偏差，可省略）。"""
    import exp1 as E1
    chosen, prm, cpid_t = frozen_params(mk)
    cfg = configs(prm, sel_h, chosen["aci_asym"], cpid_t, chosen["rolling_cqr_asym"])
    y = D["y"][s:ee]
    V = np.asarray(D["exists"][s:ee], bool) & np.isfinite(y)
    t0 = ea - s
    C, n = len(cfg), ee - s
    arr = {"TR": np.zeros((C, 4, n), np.int32), "ISS": np.zeros((C, n)), "ISN": np.zeros((C, n), np.int32),
           "miss_any": np.zeros((C, n, 24), bool), "miss_lo": np.zeros((C, n, 24), bool),
           "miss_hi": np.zeros((C, n, 24), bool), "width": np.full((C, n, 24), np.nan, np.float32)}
    lag_rows, lag_theta = [], []
    for r in cfg:
        L, U, info = run_config(D, mk, chosen, prm, s, ea, r)
        b = day_block(L[s:ee], U[s:ee], y, V)
        i = r["idx"]
        arr["TR"][i], arr["ISS"][i], arr["ISN"][i] = b["tr"], b["iss"], b["isn"]
        arr["miss_any"][i], arr["miss_lo"][i], arr["miss_hi"][i], arr["width"][i] = b["any"], b["lo"], b["hi"], b["width"]
        r["n_nan_on_V"] = int(b["nan_v"].sum())                 # 有效时段上端点为 NaN 的个数（应为 0）
        r["n_nan_on_V_test"] = int(b["nan_v"][t0:].sum())
        if r["family"] == "lag1":
            lag_rows.append(i)
            lag_theta.append(info["theta"][s:ee].astype(np.float32))
        if r["family"] == "aci":
            r["aci_clipped"] = int(info.get("clipped", 0))
        if r["family"] == "cpid":
            r["cpid_inf"] = int(info.get("cpid_inf", 0))
            r["cpid_crossed"] = int(info.get("crossed", 0))
        Lt, Ut, Vt = L[ea:ee], U[ea:ee], V[t0:]
        with np.errstate(invalid="ignore"):
            r["mpiw"] = float(np.nanmean(np.where(Vt, b["width"][t0:], np.nan)))
        if G is not None:
            sg = T24.group_rows(Lt, Ut, y[t0:], Vt, {g: np.asarray(v[ea:ee], bool) for g, v in G.items()},
                                list(E1.CAL_AXES))
            r["gd5_max_pp"] = max(abs(x["dev_pp"]) for x in sg) if sg else np.nan
    raw = day_block(D["lo"][s:ee], D["hi"][s:ee], y, V)
    arr.update({"raw_TR": raw["tr"], "raw_ISS": raw["iss"], "raw_ISN": raw["isn"], "raw_miss_any": raw["any"],
                "raw_miss_lo": raw["lo"], "raw_miss_hi": raw["hi"], "raw_width": raw["width"],
                "V": V, "y": y, "test_start": np.int64(t0),
                "days": np.asarray(pd.DatetimeIndex(D["days"][s:ee]).values, dtype="datetime64[D]").astype(str),
                "lag_rows": np.asarray(lag_rows, np.int32),
                "lag_theta": np.stack(lag_theta) if lag_theta else np.zeros((0, n, 4), np.float32)})
    if progress:
        print(f"  {mk} {base}：{C} 个配置完成（U0 {N_U0}，U1 {N_U1}，hour_fine {len(HOUR_FINE)}）")
    return cfg, arr


def test_period_tables(mk, base, cfg, arr):
    """测试期的配置表行、各集合的样本内与交叉拟合汇总。"""
    t0 = int(arr["test_start"])
    TR, ISS, ISN = window(arr["TR"], arr["ISS"], arr["ISN"], t0, arr["TR"].shape[2])
    fam = np.array([r["family"] for r in cfg])
    d, p01, p11, is_ = stats(TR, ISS, ISN)
    rows = []
    for r in cfg:
        i = r["idx"]
        rows.append({"market": mk, "base": base, **{k: v for k, v in r.items()},
                     "delta_pp": float(d[i]), "p01_pct": 100 * float(p01[i]), "p11_pct": 100 * float(p11[i]),
                     "is": float(is_[i])})
    ins = insample(TR, ISS, ISN, fam)
    cf = crossfit(TR, ISS, ISN, fam)
    M = masks(fam)
    summ = []
    for k in ("U0", "U1") + ALL_FAMILIES:
        for t in (None,) + tuple(TARGETS):
            c = cf[(k, t)]
            summ.append({"market": mk, "base": base, "set": k, "target": "none" if t is None else t,
                         "n_configs": int(M[k].sum()), "cost_insample_pct": ins[(k, t)]["cost"],
                         "delta_insample_pp": ins[(k, t)]["delta"], "cost_crossfit_pct": c["cost"],
                         "delta_eval_crossfit_pp": c["delta_eval"], "p01_eval_pct": 100 * c["p01_eval"],
                         "p11_eval_pct": 100 * c["p11_eval"], "cov_after_miss_eval_pct": 100 * (1 - c["p11_eval"]),
                         "crossfit_directions_defined": c["n_directions_defined"],
                         "idx_A": c["idx_A"], "idx_B": c["idx_B"]})
    return rows, summ


# ------------------------------------------------------------------ 复现核对
def check_t32(mk, base, rows, t32, checks):
    if t32 is None:
        if REQUIRE_REFS:
            raise SystemExit("找不到任务 32 的 pareto_configs.csv：R124 要求先与其核对")
        checks.append({"market": mk, "base": base, "check": "任务 32", "status": "未找到（测试）"})
        return
    ref = t32[(t32["market"] == mk) & (t32["base"] == base)]
    worst = 0.0
    n = 0
    for r in rows:
        if r["family"] not in OQT:
            continue
        gg = 0.0 if r["family"] == "hour" else r["gamma_group"]
        x = ref[(ref["family"] == r["family"]) & np.isclose(ref["gamma_hour"], r["gamma_hour"], atol=1e-12)
                & np.isclose(ref["gamma_group"], gg, atol=1e-12)]
        if len(x) != 1:
            raise SystemExit(f"{mk} {base} {r['family']} γ_h={r['gamma_hour']} γ_g={gg}：任务 32 中没有唯一对应行")
        dd = abs(r["delta_pp"] - float(x["delta_pp"].iloc[0]))
        di = abs(r["is"] - float(x["is"].iloc[0])) / max(1.0, abs(float(x["is"].iloc[0])))
        worst = max(worst, dd, di)
        n += 1
        if dd > TOL_PP or di > TOL_REL:
            raise SystemExit(f"{mk} {base} {r['family']} γ_h={r['gamma_hour']} γ_g={gg}：与任务 32 不一致"
                             f"（Δ 差 {dd:.2e} pp，IS 相对差 {di:.2e}），按 R124 中止")
    checks.append({"market": mk, "base": base, "check": "任务 32：OQT 四族全部配置", "n": n, "max_diff": worst,
                   "status": "一致"})


def check_t29(mk, base, rows, t29, checks):
    if t29 is None:
        if REQUIRE_REFS:
            raise SystemExit("找不到任务 29 的 metrics_all_bases.csv：R124 要求先与其核对")
        checks.append({"market": mk, "base": base, "check": "任务 29", "status": "未找到（测试）"})
        return
    ref = t29[(t29["market"] == mk) & (t29["base"] == base) & (t29["source"] == "replay")].set_index("method")
    for fam, m in (("aci", T29.ACI), ("agaci", T29.AGACI)):
        got = [r for r in rows if r["family"] == fam and r["frozen"]]
        if len(got) != 1 or m not in ref.index:
            raise SystemExit(f"{mk} {base} {fam}：冻结配置不唯一，或任务 29 缺少 {m}")
        dd = abs(got[0]["delta_pp"] - float(ref.loc[m, "delta_pp"]))
        di = abs(got[0]["is"] - float(ref.loc[m, "is"])) / max(1.0, abs(float(ref.loc[m, "is"])))
        ok = dd <= TOL_PP and di <= TOL_REL
        checks.append({"market": mk, "base": base, "check": f"任务 29：{fam}", "max_diff": max(dd, di),
                       "status": "一致" if ok else "不一致"})
        if not ok:
            raise SystemExit(f"{mk} {base} {fam}：与任务 29 不一致（{dd:.2e} pp，{di:.2e}），按 R124 中止")


def check_lu(mk, base, D0, D, chosen, prm, s, ea, ee, cfg, checks, strict):
    """与原运行 lu.npz 逐元素比对。strict=True（TFT）不一致即中止；否则只记录。"""
    try:
        lu = CM.load_lu(CM.find_original(base, mk, None))
    except (SystemExit, FileNotFoundError, OSError, ValueError) as e:
        if strict and REQUIRE_REFS:
            raise SystemExit(f"{mk} {base}：找不到原运行 lu.npz（{e}），R124 要求核对")
        checks.append({"market": mk, "base": base, "check": "lu.npz", "status": f"无 lu.npz，未核对（{e}）"})
        return
    days = np.asarray(pd.DatetimeIndex(D0["days"][ea:ee]).values, dtype="datetime64[D]")
    if not np.array_equal(days, np.asarray(lu["days"].values, dtype="datetime64[D]")):
        msg = f"{mk} {base}：lu.npz 的日期与测试期数据不一致"
        if strict:
            raise SystemExit(msg)
        checks.append({"market": mk, "base": base, "check": "lu.npz", "status": msg})
        return
    for (fam, kind), name in LU_NAMES.items():
        hit = [r for r in cfg if r["family"] == fam and r["frozen_kind"] == kind]
        if fam == "cpid" and kind == "author" and not hit:          # 选参版恰为作者值
            hit = [r for r in cfg if r["family"] == "cpid" and r["frozen_kind"] == "tuned"]
        if name not in lu["methods"] or len(hit) != 1:
            checks.append({"market": mk, "base": base, "check": f"lu.npz：{name}", "status": "缺少，未核对"})
            if strict and REQUIRE_REFS:
                raise SystemExit(f"{mk} {base}：lu.npz 缺少 {name} 或网格中没有对应的冻结配置")
            continue
        L, U, _ = run_config(D, mk, chosen, prm, s, ea, hit[0])
        i = lu["methods"].index(name)
        okL, dL = T20.same_intervals(L[ea:ee], lu["L"][i])
        okU, dU = T20.same_intervals(U[ea:ee], lu["U"][i])
        ok = okL and okU
        checks.append({"market": mk, "base": base, "check": f"lu.npz：{name}", "max_diff": max(dL, dU),
                       "status": "一致" if ok else ("不一致" if strict else "不一致（只记录）")})
        if strict and not ok:
            raise SystemExit(f"{mk} {base} {name}：与原运行 lu.npz 不一致（{max(dL, dU):.2e}），按 R124 中止")


def check_lag_zero(mk, base, D, prm, s, sel_h, checks):
    L1, U1, _ = LM.hour_lag1(D, prm, s, gamma_hour=sel_h, gamma_lag=0.0)
    L2, U2, _ = T20.hour_only(D, prm, s, gamma_hour=sel_h)
    okL, dL = T20.same_intervals(L1, L2, tol=0.0)
    okU, dU = T20.same_intervals(U1, U2, tol=0.0)
    checks.append({"market": mk, "base": base, "check": "lag1：γ_lag = 0 与 hour_only", "max_diff": max(dL, dU),
                   "status": "一致" if okL and okU else "不一致"})
    if not (okL and okU):
        raise SystemExit(f"{mk} {base}：lag1 在 γ_lag = 0 时与 hour_only 不一致，按 R124 中止")


# ------------------------------------------------------------------ 供任务 34、36、37 读取
def load_t33(d33=None):
    """返回 (任务 33 输出目录, configs.csv)。"""
    d33 = d33 or CM.latest_out("t33_benchmark_frontier")
    if d33 is None or not os.path.exists(os.path.join(d33, "configs.csv")):
        raise SystemExit("找不到任务 33 的输出（configs.csv）：须先运行任务 33")
    return d33, pd.read_csv(os.path.join(d33, "configs.csv"), encoding="utf-8-sig")


def load_daily(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def combo_cfg(cfg, mk, base):
    c = cfg[(cfg["market"] == mk) & (cfg["base"] == base)].sort_values("idx").reset_index(drop=True)
    if not np.array_equal(c["idx"].to_numpy(), np.arange(len(c))):
        raise SystemExit(f"{mk} {base}：configs.csv 的 idx 不连续")
    return c


def combos(cfg):
    return list(dict.fromkeys(zip(cfg["market"], cfg["base"])))


def frozen_idx(c, family, kind=None):
    """冻结配置的下标。kind 为 frozen_kind；cpid 作者版缺失时（选参版恰为作者值）退回选参版。"""
    m = (c["family"] == family) & c["frozen"].astype(bool)
    if kind is not None:
        m &= c["frozen_kind"].fillna("") == kind
    hit = c.index[m].tolist()
    if not hit and family == "cpid" and kind == "author":
        return frozen_idx(c, "cpid", "tuned")
    if len(hit) != 1:
        raise SystemExit(f"{family}（{kind}）的冻结配置不唯一：{hit}")
    return int(hit[0])


# ------------------------------------------------------------------ 报告规则（R124）
def verdict(summ, main_base="tft_full", n_combos=14):
    s = pd.DataFrame(summ)
    out = {}
    none = s[s["target"] == "none"]
    for fam in ("aci", "cpid"):
        x = none[none["set"] == fam]
        k = int((x["delta_eval_crossfit_pp"] >= 2.0).sum())
        out[f"rule1_k_{fam}"] = {"n": int(len(x)), "k_delta_eval_ge_2": k, "holds": k >= 10}
    both = out["rule1_k_aci"]["holds"] and out["rule1_k_cpid"]["holds"]
    out["rule1_wording"] = ("under every benchmark calibrator; also under reasonably tuned common calibrators"
                            if both else "under the calibrators as typically tuned (restrict RQ2 to families with k ≥ 10)")
    u = s[s["set"] == "U0"]
    for d in TARGETS:
        x = u[u["target"] == d]["cost_crossfit_pct"].dropna()
        out[f"rule2_cost_U0_d{d:g}"] = {"n_defined": int(len(x)), "median_pct": float(x.median()) if len(x) else None,
                                        "min_pct": float(x.min()) if len(x) else None,
                                        "max_pct": float(x.max()) if len(x) else None}
    a = none[none["set"] == "aci"]
    k3 = int((a["cov_after_miss_eval_pct"] <= 85.0).sum())
    tft = a[a["base"] == main_base]["cov_after_miss_eval_pct"]
    out["rule3_highlight1"] = {"n": int(len(a)), "k_cov_after_miss_le_85": k3, "holds": k3 >= 10,
                               "variant": "tuned ACI" if k3 >= 10 else "ACI as typically tuned (frozen step)",
                               "tft_range_pct": [float(tft.min()), float(tft.max())] if len(tft) else None}
    out["n_combos"] = int(len(none[none["set"] == "U0"]))
    if out["n_combos"] != n_combos:
        out["warning"] = f"组合数为 {out['n_combos']}，不是 {n_combos}：判定只在已有组合上计算"
    return out


def numbers(summ, v):
    s = pd.DataFrame(summ)
    u = s[(s["set"] == "U0") & (s["target"] == "none")]["delta_eval_crossfit_pp"]
    return {"N_families_U0": len(U0_FAMILIES),
            "x_median_delta_at_is_opt_crossfit_U0_pp": float(u.median()) if len(u) else None,
            "x_range_pp": [float(u.min()), float(u.max())] if len(u) else None,
            "cost_U0_crossfit": {f"d{d:g}": v[f"rule2_cost_U0_d{d:g}"] for d in TARGETS},
            "highlight1_variant": v["rule3_highlight1"]["variant"],
            "highlight1_tft_cov_after_miss_pct": v["rule3_highlight1"]["tft_range_pct"],
            "rule1_wording": v["rule1_wording"]}


# ------------------------------------------------------------------ 作图（替换论文图 7；lag1 单独标记）
COLORS = {"hour": "#5FA3CB", "shared": "#006BAD", "gd": "#F6A69A", "nested": "#E2574C", "aci": "#3F3F3F",
          "cpid": "#8c6d31", "rolling_cqr": "#9e9e9e", "agaci": "#A6A6A6", "lag1": "#2ca25f"}


def figure(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.DataFrame(rows)
    combos = list(dict.fromkeys(zip(df["market"], df["base"])))
    nc = 6
    nr = int(np.ceil(len(combos) / nc))
    fig, ax = plt.subplots(nr, nc, figsize=(3.0 * nc, 2.7 * nr), squeeze=False)
    for k, (mk, base) in enumerate(combos):
        a = ax[k // nc, k % nc]
        x = df[(df["market"] == mk) & (df["base"] == base)]
        ref = x[x["in_u0"]]["is"].min()
        for f in U0_FAMILIES:
            z = x[x["family"] == f]
            xx, yy = 100 * (z["is"].to_numpy() / ref - 1), z["delta_pp"].to_numpy()
            if f == "agaci":
                a.scatter(xx, yy, marker="^", color=COLORS[f], s=22, zorder=3, label=f)
                continue
            a.scatter(xx, yy, s=4, color=COLORS[f], alpha=0.25)
            fr = T32.front(yy, z["is"].to_numpy())
            fr = sorted(fr, key=lambda j: xx[j])
            a.plot(xx[fr], yy[fr], "-", color=COLORS[f], lw=1.1, label=f)
        z = x[x["family"] == "lag1"]
        a.scatter(100 * (z["is"] / ref - 1), z["delta_pp"], marker="x", s=10, color=COLORS["lag1"], label="lag1")
        for d in TARGETS:
            for sgn in (1, -1):
                a.axhline(sgn * d, color="#bbbbbb", lw=0.6, ls=":")
        a.axhline(0, color="#999999", lw=0.6)
        a.set_title(f"{mk} {base}", fontsize=8)
        a.tick_params(labelsize=7)
    for k in range(len(combos), nr * nc):
        ax[k // nc, k % nc].axis("off")
    ax[0, 0].legend(fontsize=5, ncol=2)
    fig.supxlabel("Mean interval score above the best U0 setting (%)", fontsize=9)
    fig.supylabel("Persistence Δ (pp)", fontsize=9)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig_frontiers_all_families.{ext}"), dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ 主流程
def _ref_csv(task, name):
    d = CM.latest_out(task)
    p = None if d is None else os.path.join(d, name)
    return pd.read_csv(p, encoding="utf-8-sig") if p and os.path.exists(p) else None


def run(markets, out, **_):
    sel = T21.select_all(markets)
    t32 = _ref_csv("t32_pareto_frontier", "pareto_configs.csv")
    t29 = _ref_csv("t29_v12_checks", "metrics_all_bases.csv")
    rows, summ, checks = [], [], []
    for mk in markets:
        for base in T24.BASES.get(mk, ()):
            try:
                D0, D, s, ea, ee = CM.test_data(mk, base)
            except (SystemExit, FileNotFoundError, KeyError, ValueError) as e:
                checks.append({"market": mk, "base": base, "check": "数据", "status": f"跳过：{e}"})
                print(f"  {mk} {base}：跳过（{e}）")
                continue
            sel_h = sel[mk]["gamma_hour"]
            chosen, prm, _ = frozen_params(mk)
            check_lag_zero(mk, base, D, prm, s, sel_h, checks)
            cfg, arr = compute_combo(mk, base, D, s, ea, ee, sel_h, G=D["G"])
            r, sm = test_period_tables(mk, base, cfg, arr)
            check_t32(mk, base, r, t32, checks)
            check_t29(mk, base, r, t29, checks)
            check_lu(mk, base, D0, D, chosen, prm, s, ea, ee, cfg, checks, strict=(base == "tft_full"))
            np.savez_compressed(os.path.join(out, f"daily_{mk}_{base}.npz"), **arr)
            rows += r
            summ += sm
    CM.write_csv(pd.DataFrame(rows), out, "configs.csv")
    CM.write_csv(pd.DataFrame(summ), out, "family_summary.csv")
    CM.write_csv(pd.DataFrame(checks), out, "checks.csv")
    v = verdict(summ) if summ else {}
    nb = numbers(summ, v) if summ else {}
    for obj, name in ((v, "verdict.json"), (nb, "numbers.json")):
        json.dump(obj, open(os.path.join(out, name), "w", encoding="utf-8"), ensure_ascii=False, indent=2,
                  default=float)
    if rows:
        figure(rows, out)
        sm = pd.DataFrame(summ)
        with pd.option_context("display.width", 220, "display.float_format", "{:.2f}".format, "display.max_rows", 400):
            print(sm[sm["set"].isin(["U0", "U1", "aci", "cpid", "lag1"])].to_string(index=False))
    print(json.dumps(v, ensure_ascii=False, indent=1, default=float))
    return {"n_rows": len(rows), "verdict": v}
