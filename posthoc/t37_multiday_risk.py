"""任务 37（v9.35 R128）：失误持续对多日风险的影响。见 docs/protocol_v9.35.md。

对象（每个组合 6 条序列，快照信息集，测试期）：
    U0:R_IS、U0:R_B3        任务 36 的前向序列（U0，扩展窗口）
    aci_frozen、agaci       冻结配置（参照）
    lag1:R_IS、hour:R_IS    两族内部的前向 R_IS 序列（R127a，描述）

(a) 主量，不依赖交易模型：
    重复违约率   对每个交付小时，取 7 个日历日都有效的滑动窗口，「窗口内漏覆盖至少 2 次」的窗口占比（24 个小时合并）；
    连续失误     平均连续长度；长度 ≥ 3 天的连续段所含失误占全部失误的比例。
    对照为整日打乱测试期日序后的同一量（24 个小时保持在一起；200 次，种子 0，取平均）。
(b) 辅助量，储能鲁棒收益保证的缺口：电池与任务 6 相同（1 MW / 2 MWh，η = 0.95，每日固定 1 MWh，整数约束，c_deg = 10）。
    计划收益 P_d = Σ_h [L·p_dis − U·p_ch − c_deg·(p_dis + p_ch)]（价格全部落在区间内时实现收益的下限），
    实现收益 R_d 按真实价格结算，缺口 S_d = max(0, P_d − R_d)。7 天滚动累计缺口的 CVaR95，与同样 200 次整日置换后的
    CVaR95 均值之比为放大系数 A。另报单日缺口均值、出现缺口的天数与交易日数。
    区间由任务 33 的 run_config 对被选中的配置重算；重算的区间在测试期上的漏覆盖与逐日 IS 须与任务 33 的逐日数组一致，否则中止。
    --days N 只算 (b) 的前 N 个测试日，用于估计用时；试跑结果不得用于判定（R130）。
原草稿中配置层面的回归已删去（R128）。报告规则见登记文件 R128；verdict() 逐条实现，numbers.json 写入摘要 E6 句的数字。
"""

from __future__ import annotations

import json
import math
import os

import numpy as np
import pandas as pd

from . import common as CM
from . import sets as ST
from . import t06_battery as T06
from . import t23_temporal_effect as T23
from . import t33_benchmark_frontier as T33

C_DEG = 10.0
N_PERM, SEED = 200, 0
WIN = 7
SEQS = (("U0:R_IS", "U0", "R_IS"), ("U0:R_B3", "U0", "R_B3"), ("lag1:R_IS", "lag1", "R_IS"),
        ("hour:R_IS", "hour", "R_IS"))
TOL = 1e-9


# ------------------------------------------------------------------ (a) 纯函数
def repeated_rate(miss, V, win=WIN, k=2):
    """7 天都有效的窗口中，同一小时漏覆盖至少 k 次的窗口占比；返回 (占比, 有效窗口数)。"""
    m = (miss & V).astype(int)
    v = V.astype(int)
    cm = np.vstack([np.zeros((1, m.shape[1]), int), np.cumsum(m, axis=0)])
    cv = np.vstack([np.zeros((1, v.shape[1]), int), np.cumsum(v, axis=0)])
    wm = cm[win:] - cm[:-win]
    wv = cv[win:] - cv[:-win]
    ok = wv == win
    n = int(ok.sum())
    return (float(((wm >= k) & ok).sum()) / n if n else np.nan), n


def run_lengths(miss, V):
    """每个交付小时沿交付日的连续失误长度（无效日中断连续）。"""
    out = []
    mv = miss & V
    for h in range(mv.shape[1]):
        x = np.r_[0, mv[:, h].astype(int), 0]
        d = np.diff(x)
        st, en = np.where(d == 1)[0], np.where(d == -1)[0]
        out += list(en - st)
    return np.asarray(out, int)


def run_metrics(miss, V):
    r = run_lengths(miss, V)
    if not len(r):
        return np.nan, np.nan
    return float(r.mean()), float(r[r >= 3].sum() / r.sum())


def perms(n, n_perm=N_PERM, seed=SEED):
    rng = np.random.default_rng(seed)
    return [rng.permutation(n) for _ in range(n_perm)]


def part_a(miss, V, P):
    rr, nw = repeated_rate(miss, V)
    mr, s3 = run_metrics(miss, V)
    sh = np.array([[repeated_rate(miss[p], V[p])[0], *run_metrics(miss[p], V[p])] for p in P])
    return {"repeat_rate_pct": 100 * rr, "n_windows": nw, "mean_run_days": mr, "share_misses_in_runs_ge3": s3,
            "repeat_rate_shuffled_pct": 100 * float(np.nanmean(sh[:, 0])),
            "mean_run_shuffled_days": float(np.nanmean(sh[:, 1])),
            "share_runs_ge3_shuffled": float(np.nanmean(sh[:, 2])),
            "repeat_rate_excess_pp": 100 * (rr - float(np.nanmean(sh[:, 0])))}


# ------------------------------------------------------------------ (b) 纯函数
def rolling_sum(x, win=WIN):
    c = np.r_[0.0, np.cumsum(x)]
    return c[win:] - c[:-win]


def cvar_top(x, q=0.95):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan
    k = max(1, math.ceil((1 - q) * len(x) - 1e-9))        # 浮点误差：0.05 × 100 不应进位为 6
    return float(np.sort(x)[-k:].mean())


def amplification(S, P):
    act = cvar_top(rolling_sum(S))
    sh = np.array([cvar_top(rolling_sum(S[p])) for p in P])
    den = float(np.nanmean(sh))
    return act, den, (act / den if den > 0 else np.nan)


def day_shortfall(L, U, y, exists, c_deg=C_DEG):
    """单日：返回 (计划收益, 实现收益, 缺口, 是否交易)。"""
    import battery as B
    Ls, Us, kind = ST.as_sets(L, U)
    pc, pd_, _ = T06.optimize_day(Ls, Us, kind, exists, c_deg, fixed_soc=True)
    use_d = pd_ > 1e-9
    use_c = pc > 1e-9
    plan = float(np.sum(np.where(use_d, Ls, 0.0) * pd_) - np.sum(np.where(use_c, Us, 0.0) * pc)
                 - c_deg * np.sum(pc + pd_))
    real = float(B.realized(pc, pd_, y, c_deg).sum())
    return plan, real, max(0.0, plan - real), bool(np.sum(pc + pd_) > 1e-6)


# ------------------------------------------------------------------ 序列
def sequences(c, choices, mk, base, n_test):
    """{序列名: 逐日配置下标 (n_test,)}。"""
    out = {}
    ch = choices[(choices["info_set"] == "snapshot") & (choices["market"] == mk) & (choices["base"] == base)
                 & (choices["sel_window"] == "expanding")]
    from . import t36_forward_selection as T36
    for name, st, rule in SEQS:
        x = ch[(ch["set"] == st) & (ch["rule"] == rule)].sort_values("fold")
        if len(x) != len(T36.FOLD_STARTS):
            raise SystemExit(f"{mk} {base}：任务 36 的 {name} 选择不完整（{len(x)} 折）")
        sel = np.full(n_test, -1, int)
        for _, r in x.iterrows():
            a = int(r["fold_start_rel"])
            b = int(r["fold_end_rel"])
            sel[a:b] = int(r["idx"])
        if (sel < 0).any():
            raise SystemExit(f"{mk} {base}：{name} 有未覆盖的测试日")
        out[name] = sel
    out["aci_frozen"] = np.full(n_test, T33.frozen_idx(c, "aci", "frozen"))
    out["agaci"] = np.full(n_test, T33.frozen_idx(c, "agaci", "frozen"))
    return out


def attach_fold_rel(choices, arr):
    """把任务 36 的折起点日期换成相对测试期起点的下标。"""
    from . import t36_forward_selection as T36
    days = pd.DatetimeIndex(pd.to_datetime(arr["days"]))
    t0 = int(arr["test_start"])
    fl = T36.folds(days, t0)
    rel = {k: (a - t0, b - t0) for k, _, a, b in fl}
    ch = choices.copy()
    ch["fold_start_rel"] = ch["fold"].map(lambda k: rel[int(k)][0])
    ch["fold_end_rel"] = ch["fold"].map(lambda k: rel[int(k)][1])
    return ch


# ------------------------------------------------------------------ 一个组合
def evaluate_combo(mk, base, c, arr, choices, data=None, days_limit=None, n_perm=N_PERM, battery=True):
    """data = (D, s, ea, ee)；省略时按 CM.test_data 读取（快照信息集）。"""
    t0, n = int(arr["test_start"]), arr["TR"].shape[2]
    nt = n - t0
    ch = attach_fold_rel(choices[(choices["market"] == mk) & (choices["base"] == base)], arr)
    seqs = sequences(c, ch, mk, base, nt)
    V = arr["V"][t0:]
    rows_t = np.arange(t0, n)
    P = perms(nt, n_perm)
    rows = []
    intervals, cache, checks = {}, {}, []
    S_all = {}
    if battery:
        if data is None:
            _, D, s, ea, ee = CM.test_data(mk, base)
        else:
            D, s, ea, ee = data
        chosen, prm, _ = T33.frozen_params(mk)
        y = D["y"][ea:ee]
        ex = np.asarray(D["exists"][ea:ee], bool) & np.isfinite(y)
        need = sorted({int(j) for sel in seqs.values() for j in np.unique(sel)})
        for j in need:
            r = c.loc[j].to_dict()
            L, U, _ = T33.run_config(D, mk, chosen, prm, s, ea, r)
            L, U = L[ea:ee], U[ea:ee]
            b = T33.day_block(L, U, y, ex)
            ok = (np.array_equal(b["any"], arr["miss_any"][j, t0:])
                  and np.allclose(b["iss"], arr["ISS"][j, t0:], rtol=TOL, atol=0))
            checks.append({"market": mk, "base": base, "idx": j, "family": r["family"],
                           "check": "重算区间 = 任务 33 逐日数组", "status": "一致" if ok else "不一致"})
            if not ok:
                raise SystemExit(f"{mk} {base}：配置 {j} 重算的区间与任务 33 的逐日数组不一致，中止")
            intervals[j] = (L, U)
    T = nt if days_limit is None else min(days_limit, nt)
    for name, sel in seqs.items():
        miss = arr["miss_any"][sel, rows_t, :]
        row = {"market": mk, "base": base, "sequence": name, **part_a(miss, V, P)}
        if battery:
            S = np.zeros(T)
            plan = np.zeros(T)
            trade = np.zeros(T, bool)
            for d in range(T):
                j = int(sel[d])
                if (j, d) not in cache:
                    L, U = intervals[j]
                    cache[(j, d)] = day_shortfall(L[d], U[d], y[d], ex[d])
                plan[d], _, S[d], trade[d] = cache[(j, d)]
            Pb = [p[p < T] for p in P] if T < nt else P
            act, den, A = amplification(S, Pb)
            row.update({"cvar95_7d": act, "cvar95_7d_shuffled": den, "A": A,
                        "mean_daily_shortfall": float(S.mean()), "days_with_shortfall": int((S > 1e-9).sum()),
                        "trading_days": int(trade.sum()), "n_days_battery": int(T),
                        "trial": bool(days_limit is not None)})
            S_all[name] = S
        rows.append(row)
    return rows, checks, S_all, len(cache)


# ------------------------------------------------------------------ 报告规则（R128）
def verdict(rows, trial=False):
    r = pd.DataFrame(rows)
    out = {"trial": bool(trial)}
    a = r.pivot(index=["market", "base"], columns="sequence", values="repeat_rate_pct")
    out["repeat_rate"] = {s: {"median_pct": float(a[s].median()), "min_pct": float(a[s].min()),
                              "max_pct": float(a[s].max())} for s in a.columns}
    ex = r.pivot(index=["market", "base"], columns="sequence", values="repeat_rate_shuffled_pct")
    out["repeat_rate_shuffled"] = {s: float(ex[s].median()) for s in ex.columns}
    if "A" in r.columns:
        A = r.pivot(index=["market", "base"], columns="sequence", values="A")
        k1 = int((A["U0:R_IS"] > 1).sum())
        k2 = int((A["U0:R_B3"] < A["U0:R_IS"]).sum())
        v1 = k1 >= 10 and k2 >= 10 and not trial
        out["rule1_E6"] = {"n": int(len(A)), "k_A_RIS_gt_1": k1, "k_A_RB3_lt_RIS": k2,
                           "variant": "V1" if v1 else "V2",
                           "a_pct": float(100 * (A["U0:R_IS"].median() - 1)),
                           "b_pct": float(100 * (A["U0:R_B3"].median() - 1)),
                           "note": "trial run: not for decisions" if trial else ""}
    return out


def numbers(v):
    rr = v["repeat_rate"]
    nb = {"r1": rr["U0:R_IS"]["median_pct"], "r2": rr["U0:R_B3"]["median_pct"],
          "r1_shuffled": v["repeat_rate_shuffled"].get("U0:R_IS")}
    if "rule1_E6" in v:
        nb.update({"E6_variant": v["rule1_E6"]["variant"], "a": v["rule1_E6"]["a_pct"], "b": v["rule1_E6"]["b_pct"]})
    return nb


# ------------------------------------------------------------------ 主流程
def run(markets, out, days=None, **_):
    d33, cfg = T33.load_t33()
    d36 = CM.latest_out("t36_forward_selection")
    p36 = None if d36 is None else os.path.join(d36, "forward_choices.csv")
    if not p36 or not os.path.exists(p36):
        raise SystemExit("找不到任务 36 的 forward_choices.csv：须先运行任务 36")
    choices = pd.read_csv(p36, encoding="utf-8-sig")
    rows, checks, n_milp = [], [], 0
    for mk, base in T33.combos(cfg):
        if mk not in markets:
            continue
        c = T33.combo_cfg(cfg, mk, base)
        arr = T33.load_daily(os.path.join(d33, f"daily_{mk}_{base}.npz"))
        r, ck, S, nm = evaluate_combo(mk, base, c, arr, choices, days_limit=days)
        rows += r
        checks += ck
        n_milp += nm
        np.savez_compressed(os.path.join(out, f"shortfall_{mk}_{base}.npz"), **{k.replace(":", "_"): v for k, v in S.items()})
        print(f"  {mk} {base}：完成（{nm} 次单日优化）")
    CM.write_csv(pd.DataFrame(rows), out, "multiday_risk.csv")
    CM.write_csv(pd.DataFrame(checks), out, "checks.csv")
    v = verdict(rows, trial=days is not None) if rows else {}
    nb = numbers(v) if rows else {}
    for obj, name in ((v, "verdict.json"), (nb, "numbers.json")):
        json.dump(obj, open(os.path.join(out, name), "w", encoding="utf-8"), ensure_ascii=False, indent=2,
                  default=float)
    json.dump({"t33_output": os.path.relpath(d33, CM.ROOT), "t36_output": os.path.relpath(d36, CM.ROOT)},
              open(os.path.join(out, "inputs.json"), "w"), indent=2)
    if rows:
        with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format, "display.max_rows", 200):
            print(pd.DataFrame(rows).to_string(index=False))
    print(json.dumps(v, ensure_ascii=False, indent=1, default=float))
    return {"verdict": v, "n_day_optimizations": n_milp}
