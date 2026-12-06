"""任务 44（v9.37 R151–R154）：路径相关的决策实验。

实验 A  跨日储能：1 MW / 8 MWh，η = 0.95，c_deg = 10。跨日版的初始电量等于前一日实际期末值；对照组每日复位到 4 MWh。
        售电按下界、购电按上界计价；跨日版期末电量按 v_t 计价，v_t 为第 t−1 天及之前共 7 天日前价格的均值。
        主指标：缺口 7 天滚动和的 CVaR95。缺口 = max(0, 计划现金 − 实际现金)，与任务 37 相同。
实验 B  滚动保证金：买方超支 O_t = Σ_h max(y − U, 0)，卖方缺口 S_t = Σ_h max(L − y, 0)，预留额为 Σ_h |U|、Σ_h |L|。
        7 天滚动和超过同期预留额的 x% 时触发（x = 1、2、5，主规格 2）。主比较用买方，卖方作描述。
        顺序基线：同一日历月内整日打乱 200 次。A_m = 实际 CVaR95 / 打乱后 CVaR95 的均值；
        实际值高于打乱分布的 97.5% 分位时记为显著大于 1。
判定 R156 (b)(c)(d)，只用 14 个组合，比利时只作描述。屏幕只打印进度。
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from . import common as CM
from . import sets as ST
from . import t33_benchmark_frontier as T33
from . import t36_forward_selection as T36
from . import t37_multiday_risk as T37
from . import t42_dtaci as T42

H = 24
P_MAX, E_MAX, ETA, C_DEG, SOC0 = 1.0, 8.0, 0.95, 10.0, 4.0
V_DAYS = 7
XS, X_MAIN = (1.0, 2.0, 5.0), 2.0
SEQS = ("aci_frozen", "U0:R_IS", "U0:R_B3", "hour:R_IS", "lag1:R_IS")
PAIRS = (("lag1:R_IS", "hour:R_IS"), ("U0:R_B3", "U0:R_IS"))
K_ORDER = 10
TOL = 1e-9


# ------------------------------------------------------------------ 实验 A
def _constraints(e_max=E_MAX, p_max=P_MAX, eta=ETA):
    """变量 [p_ch(24), p_dis(24), soc(25), u(24)]。等式只有 24 条电量递推，不含首末相等。"""
    n = 4 * H + 1
    Aeq = np.zeros((H, n))
    for h in range(H):
        Aeq[h, 2 * H + h + 1] = 1.0
        Aeq[h, 2 * H + h] = -1.0
        Aeq[h, h] = -eta
        Aeq[h, H + h] = 1.0 / eta
    Ain = np.zeros((2 * H, n))
    for h in range(H):
        Ain[h, h], Ain[h, 3 * H + 1 + h] = 1.0, -p_max
        Ain[H + h, H + h], Ain[H + h, 3 * H + 1 + h] = 1.0, p_max
    return [LinearConstraint(Aeq, np.zeros(H), np.zeros(H)),
            LinearConstraint(Ain, -np.inf, np.r_[np.zeros(H), np.full(H, p_max)])]


CONS = _constraints()
INTEG = np.r_[np.zeros(3 * H + 1), np.ones(H)]


def plan_day(L, U, kind, ex, soc0, v, carry, c_deg=C_DEG, e_max=E_MAX, p_max=P_MAX, cons=None):
    """返回 (p_ch, p_dis, 期末电量)。carry=True 时期末电量自由、按 v 计价；False 时期末固定为 soc0。"""
    ex = np.asarray(ex, bool)
    empty = ex & (kind == ST.EMPTY)
    ch_ok = ex & ~empty & np.isfinite(U)
    dis_ok = ex & ~empty & np.isfinite(L)
    n = 4 * H + 1
    c = np.zeros(n)
    c[:H] = np.where(ch_ok, U, 0.0) + c_deg
    c[H:2 * H] = -(np.where(dis_ok, L, 0.0) - c_deg)
    if carry:
        c[3 * H] = -v
    lb, ub = np.zeros(n), np.r_[np.where(ch_ok, p_max, 0.0), np.where(dis_ok, p_max, 0.0), np.full(H + 1, e_max), np.ones(H)]
    lb[2 * H] = ub[2 * H] = soc0
    if not carry:
        lb[3 * H] = ub[3 * H] = soc0
    r = milp(c, constraints=cons or CONS, integrality=INTEG, bounds=Bounds(lb, ub))
    if r.status != 0:
        raise RuntimeError(f"储能优化失败：{r.message}")
    x = r.x
    return np.clip(x[:H], 0, p_max), np.clip(x[H:2 * H], 0, p_max), float(np.clip(x[3 * H], 0, e_max))


def cash(pc, pd_, price_ch, price_dis, c_deg=C_DEG):
    return float(np.sum(np.nan_to_num(price_dis) * pd_) - np.sum(np.nan_to_num(price_ch) * pc) - c_deg * np.sum(pc + pd_))


def water_value(y_all, ea, nt, days=V_DAYS):
    """逐日 v_t：测试第 d 天用 [ea+d−days, ea+d) 的日前价格均值。"""
    return np.array([np.nanmean(y_all[ea + d - days:ea + d]) for d in range(nt)])


def simulate(L_days, U_days, y, ex, v, carry, T=None):
    """L_days、U_days：(T, 24)。返回逐日 (计划现金, 实际现金, 缺口, 是否交易) 与期末电量路径。"""
    T = T or len(y)
    plan, real, short, trade, soc = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T, bool), np.zeros(T)
    s = SOC0
    for d in range(T):
        Ls, Us, kind = ST.as_sets(L_days[d], U_days[d])
        pc, pd_, e = plan_day(Ls, Us, kind, ex[d], s, v[d], carry)
        plan[d] = cash(pc, pd_, np.where(pc > 1e-9, Us, 0.0), np.where(pd_ > 1e-9, Ls, 0.0))
        real[d] = cash(pc, pd_, y[d], y[d])
        short[d] = max(0.0, plan[d] - real[d])
        trade[d] = bool(np.sum(pc + pd_) > 1e-6)
        soc[d] = e
        s = e if carry else SOC0
    return plan, real, short, trade, soc


# ------------------------------------------------------------------ 实验 B
def exposures(L, U, y, V):
    """逐日 (买方超支, 卖方缺口, 买方预留, 卖方预留)。"""
    y0 = np.where(V, y, 0.0)
    Lf, Uf = np.where(V & np.isfinite(L), L, y0), np.where(V & np.isfinite(U), U, y0)
    return (np.maximum(y0 - Uf, 0).sum(1), np.maximum(Lf - y0, 0).sum(1),
            np.where(V, np.abs(Uf), 0.0).sum(1), np.where(V, np.abs(Lf), 0.0).sum(1))


def trigger_series(O, B, x):
    """7 天滚动超支超过同期预留额 x% 的窗口指示。"""
    return T37.rolling_sum(O) > x / 100 * T37.rolling_sum(B)


def perms_month(days, n_perm=T37.N_PERM, seed=T37.SEED):
    """同一日历月内整日打乱。"""
    rng = np.random.default_rng(seed)
    d = pd.DatetimeIndex(pd.to_datetime(days))
    groups = [np.where((d.year == y) & (d.month == m))[0] for y, m in sorted(set(zip(d.year, d.month)))]
    out = []
    for _ in range(n_perm):
        p = np.arange(len(d))
        for g in groups:
            p[g] = rng.permutation(g)
        out.append(p)
    return out


def order_stats(O, P):
    act = T37.cvar_top(T37.rolling_sum(O))
    sh = np.array([T37.cvar_top(T37.rolling_sum(O[p])) for p in P])
    den = float(np.nanmean(sh))
    return act, den, act / den if den > 0 else np.nan, bool(act > np.nanquantile(sh, 0.975))


# ------------------------------------------------------------------ 组合
def get_intervals(mk, base, c, arr, sel, D, s, ea, ee, checks):
    chosen, prm, _ = T33.frozen_params(mk)
    y = D["y"][ea:ee]
    ex = np.asarray(D["exists"][ea:ee], bool) & np.isfinite(y)
    t0 = int(arr["test_start"])
    out = {}
    for j in sorted({int(i) for v in sel.values() for i in np.unique(v)}):
        r = c.loc[j].to_dict()
        L, U, _ = T33.run_config(D, mk, chosen, prm, s, ea, r)
        L, U = L[ea:ee], U[ea:ee]
        b = T33.day_block(L, U, y, ex)
        ok = (np.array_equal(b["any"], arr["miss_any"][j, t0:]) and np.allclose(b["iss"], arr["ISS"][j, t0:], rtol=TOL, atol=0))
        checks.append({"market": mk, "base": base, "idx": j, "check": "重算区间 = 任务 33 逐日数组", "status": "一致" if ok else "不一致"})
        if not ok:
            raise SystemExit(f"{mk} {base}：配置 {j} 与任务 33 不一致，中止")
        out[j] = (L, U)
    return out, y, ex


def evaluate(mk, base, c, arr, choices, D, s, ea, ee, boots, checks, days_limit=None, n_perm=T37.N_PERM):
    t0, n = int(arr["test_start"]), arr["TR"].shape[2]
    nt = n - t0
    ch = T37.attach_fold_rel(choices[(choices["market"] == mk) & (choices["base"] == base)], arr)
    sel = {k: v for k, v in T37.sequences(c, ch, mk, base, nt).items() if k in SEQS}
    iv, y, ex = get_intervals(mk, base, c, arr, sel, D, s, ea, ee, checks)
    v = water_value(D["y"], ea, nt)
    P = perms_month(pd.to_datetime(arr["days"])[t0:], n_perm)
    T = nt if days_limit is None else min(days_limit, nt)
    rows, series = [], {}
    for name, idx in sel.items():
        rd = np.arange(nt)
        L = np.stack([iv[int(idx[d])][0][d] for d in rd])
        U = np.stack([iv[int(idx[d])][1][d] for d in rd])
        row = {"market": mk, "base": base, "sequence": name}
        for mode, carry in (("carry", True), ("reset", False)):
            plan, real, short, trade, soc = simulate(L, U, y, ex, v, carry, T)
            term = (soc[T - 1] - SOC0) * v[T - 1] if carry else 0.0
            R = T37.rolling_sum(short)
            series[(name, mode)] = R
            row.update({f"{mode}_cvar95_7d": T37.cvar_top(R), f"{mode}_mean_revenue": float((real.sum() + term) / T),
                        f"{mode}_mean_shortfall": float(short.mean()), f"{mode}_days_shortfall": int((short > 1e-9).sum()),
                        f"{mode}_trading_days": int(trade.sum())})
        O, S_, BU, BL = exposures(L, U, y, ex)
        for side, X, B in (("buyer", O, BU), ("seller", S_, BL)):
            act, den, A, sig = order_stats(X, P)
            row.update({f"{side}_cvar95_7d": act, f"{side}_cvar95_7d_month": den, f"{side}_A_m": A, f"{side}_sig": sig})
            for x in XS:
                I = trigger_series(X, B, x)
                row[f"{side}_trigger_x{x:g}_pct"] = 100 * float(I.mean())
                if side == "buyer" and x == X_MAIN:
                    series[(name, "trigger")] = I.astype(float)
                    series[(name, "A")] = T37.rolling_sum(X)
        rows.append(row)
        print(f"    {mk} {base} {name}")
    boot_rows = {}
    for a, b in PAIRS:
        for mode in ("carry", "reset"):
            ra, rb = series[(a, mode)], series[(b, mode)]
            den = T37.cvar_top(rb)
            pt = 100 * (T37.cvar_top(ra) / den - 1) if den > 0 else np.nan
            vals = []
            for i in boots:
                j = i[i < len(ra)]
                d = T37.cvar_top(rb[j])
                vals.append(100 * (T37.cvar_top(ra[j]) / d - 1) if d > 0 else np.nan)
            boot_rows[(a, b, mode)] = (pt, np.array(vals))
        ia, ib = series[(a, "trigger")], series[(b, "trigger")]
        boot_rows[(a, b, "trigger")] = (100 * float(ia.mean() - ib.mean()),
                                        np.array([100 * float(ia[i[i < len(ia)]].mean() - ib[i[i < len(ib)]].mean()) for i in boots]))
    return rows, boot_rows


def median_table(per_case):
    """per_case：{组合: {键: (点估计, 重抽样)}}。返回每个键的中位数及其 95% 区间。"""
    keys = sorted({k for v in per_case.values() for k in v})
    out = {}
    for k in keys:
        pts = np.array([v[k][0] for v in per_case.values()])
        B = np.stack([v[k][1] for v in per_case.values()])
        med = np.nanmedian(B, axis=0)
        out[k] = {"median": float(np.nanmedian(pts)), "lo": float(np.nanquantile(med, 0.025)), "hi": float(np.nanquantile(med, 0.975)),
                  "n_below_zero": int(np.sum(pts < 0)), "n": len(pts)}
    return out


def verdict(rows, table):
    x = pd.DataFrame([r for r in rows if r["market"] != "BE"])
    if x.empty:
        return {}
    a, b = PAIRS[0]
    car, res, trg = table[(a, b, "carry")], table[(a, b, "reset")], table[(a, b, "trigger")]
    h = x[x["sequence"] == "hour:R_IS"]
    n_sig = int(h["buyer_sig"].astype(bool).sum())
    return {"b_carry_storage": {"carry": car, "reset": res, "holds": bool(car["median"] < 0 and car["hi"] < 0 and car["median"] < res["median"])},
            "c_margin_order": {"n_sig": n_sig, "n": len(h), "median_A_m": float(h["buyer_A_m"].median()), "holds": n_sig >= K_ORDER},
            "d_margin_remedy": {**trg, "holds": bool(trg["median"] < 0 and trg["hi"] < 0)},
            "secondary_RB3": {str(k): v for k, v in table.items() if k[0] == "U0:R_B3"}, "rule": "R156 (b)(c)(d)"}


def run(markets, out, days=None, n_boot=T36.N_BOOT, **_):
    import exp1 as E1
    d33, cfg = T33.load_t33()
    d36 = CM.latest_out("t36_forward_selection")
    choices = pd.read_csv(os.path.join(d36, "forward_choices.csv"), encoding="utf-8-sig")
    if "BE" in markets:
        choices = pd.concat([choices, pd.read_csv(os.path.join(T42.be_dir(), "forward_choices.csv"), encoding="utf-8-sig")], ignore_index=True)
    rows, checks, per = [], [], {}
    boots = None
    for mk, base in T42.cases(markets, cfg):
        c, arr = T42.load_case(mk, base, d33, cfg)
        _, D, s, ea, ee = CM.test_data(mk, base)
        if boots is None:
            boots = E1.boot_sets(arr["TR"].shape[2] - int(arr["test_start"]), n_boot, T36.BLOCK, seed=T36.SEED)
        r, b = evaluate(mk, base, c, arr, choices, D, s, ea, ee, boots, checks, days)
        rows += r
        if mk != "BE":
            per[(mk, base)] = b
        print(f"  {mk} {base}：完成")
    CM.write_csv(pd.DataFrame(rows), out, "decisions.csv")
    CM.write_csv(pd.DataFrame(checks), out, "checks.csv")
    table = median_table(per) if per else {}
    CM.write_csv(pd.DataFrame([{"a": k[0], "b": k[1], "metric": k[2], **v} for k, v in table.items()]), out, "median_changes.csv")
    json.dump(verdict(rows, table) if table else {}, open(os.path.join(out, "verdict.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2, default=float)
    print("结果已写入输出目录。按 v9.37 R157：任务 42–44 全部完成后再统一打开。")
    return {"sealed": True, "trial": days is not None, "n_rows": len(rows)}
