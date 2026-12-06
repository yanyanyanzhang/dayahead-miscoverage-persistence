"""
battery.py — 实验 7：规模受控的经济价值验证（价格接受者电池；方案实验 7，v9.4 R33 (d)）
=====================================================================================
    python battery.py --find tft_full DE warmup                # 用最新一次 bench_deep --save-lu 的运行目录
    python battery.py --run data/meta/runs/bench_deep_tft_full_DE_scaled_test_... --c-deg 10 5 20
    python battery.py --frontier tft_full DE warmup            # 80% / 90% / 95% 的收益—尾部损失权衡（R52，次要分析）

电池：额定功率 1 MW，容量 2 MWh，充、放电效率各 0.95，日初与日末 SOC 相同（日初 SOC 由优化决定），
禁止同时充放电，含退化成本 c_deg（€/MWh 吞吐量；主设定 10，敏感性 5 与 20）。每个交付日单独优化：

    max Σ_h [ L(d,h)·p_dis(d,h) − U(d,h)·p_ch(d,h) − c_deg·(p_dis + p_ch) ]
    s.t. soc_{h+1} = soc_h + η·p_ch − p_dis/η,  soc_24 = soc_0,  0 ≤ p ≤ 1,  0 ≤ soc ≤ 2

区间稳健策略在放电收益中用区间下界 L、在充电成本中用区间上界 U。默认按线性规划求解，并统计同时充放电的时段数。
更正（v9.17 R63）：原注释称「L ≤ U 且有效率损失，同时充放电不可能更优」，这在 L = U（点预测、完美预知）且价格明显
为负时不成立——同时充放电可借效率损失消耗电量、多充被付费购买的电。--milp 加入每小时一个 0/1 变量，严格禁止同时充放电。
不存在的时段功率为 0。
策略：完美预知（L = U = 真实价格，上界）、中位数点预测（L = U = 中位数，下界参照）、lu.npz 中每个校准方法的区间。
实现收益一律用真实日前价格：Σ_h y·(p_dis − p_ch) − c_deg·(p_dis + p_ch)。
报告：累计收益、日均收益、最差 5% 交易日的平均收益（CVaR 类）、亏损日比例、交易量（MWh 吞吐），并按年份与 G_E 组拆分
（G_E 组按该组时段上的逐时收益贡献与交易量汇总）。
注意：逐小时的组覆盖改善不等于 24 小时路径的联合覆盖，不能把结果解释为整日交易收益的概率保证。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

P_MAX, E_MAX, ETA = 1.0, 2.0, 0.95
C_DEG_MAIN, C_DEG_SENS = 10.0, (5.0, 20.0)
YEARS = [("2021H2", "2021-07-01", "2021-12-31"), ("2022", "2022-01-01", "2022-12-31"),
         ("2023", "2023-01-01", "2023-12-31"), ("2024", "2024-01-01", "2024-12-31"),
         ("2025Q1-3", "2025-01-01", "2025-09-30")]
H = 24


def _system():
    """变量 x = [p_ch(24), p_dis(24), soc(25)]；等式：24 条 SOC 递推 + 首末相等。"""
    n = 3 * H + 1
    A = np.zeros((H + 1, n))
    for h in range(H):
        A[h, 2 * H + h + 1] = 1.0           # soc_{h+1}
        A[h, 2 * H + h] = -1.0              # − soc_h
        A[h, h] = -ETA                      # − η·p_ch
        A[h, H + h] = 1.0 / ETA             # + p_dis/η
    A[H, 2 * H] = 1.0
    A[H, 3 * H] = -1.0                      # soc_0 − soc_24 = 0
    return A, np.zeros(H + 1)


A_EQ, B_EQ = _system()


def optimize_day(lo, hi, exists, c_deg):
    """单日优化，返回 (p_ch, p_dis)。lo、hi 为 24 槽的放电 / 充电计价，exists 为该槽是否存在。"""
    lo = np.where(exists, np.nan_to_num(lo), 0.0)
    hi = np.where(exists, np.nan_to_num(hi), 0.0)
    c = np.r_[hi + c_deg, -(lo - c_deg), np.zeros(H + 1)]           # 最小化 −收益
    pb = [(0.0, P_MAX if e else 0.0) for e in exists]
    bounds = pb + pb + [(0.0, E_MAX)] * (H + 1)
    r = linprog(c, A_eq=A_EQ, b_eq=B_EQ, bounds=bounds, method="highs")
    if r.status != 0:
        raise RuntimeError(f"电池优化失败：{r.message}")
    x = r.x
    return np.clip(x[:H], 0, P_MAX), np.clip(x[H:2 * H], 0, P_MAX)


def _milp_system():
    """带整数约束的版本（v9.17 R63，事后更正 R49 (c)）：变量 x = [p_ch(24), p_dis(24), soc(25), u(24)]，
    u_h ∈ {0, 1}；p_ch ≤ P·u，p_dis ≤ P·(1 − u)，即每小时只能充电或只能放电。"""
    n = 4 * H + 1
    Aeq = np.zeros((H + 1, n))
    Aeq[:, :3 * H + 1] = A_EQ
    Ain = np.zeros((2 * H, n))
    for h in range(H):
        Ain[h, h], Ain[h, 3 * H + 1 + h] = 1.0, -P_MAX            # p_ch − P·u ≤ 0
        Ain[H + h, H + h], Ain[H + h, 3 * H + 1 + h] = 1.0, P_MAX  # p_dis + P·u ≤ P
    return [LinearConstraint(Aeq, B_EQ, B_EQ), LinearConstraint(Ain, -np.inf, np.r_[np.zeros(H), np.full(H, P_MAX)])]


MILP_CONS = _milp_system()
MILP_INT = np.r_[np.zeros(3 * H + 1), np.ones(H)]


def optimize_day_milp(lo, hi, exists, c_deg):
    """与 optimize_day 相同的目标与约束，另加「禁止同时充放电」的整数约束。"""
    lo = np.where(exists, np.nan_to_num(lo), 0.0)
    hi = np.where(exists, np.nan_to_num(hi), 0.0)
    c = np.r_[hi + c_deg, -(lo - c_deg), np.zeros(H + 1), np.zeros(H)]
    ub_p = np.where(exists, P_MAX, 0.0)
    lb = np.zeros(4 * H + 1)
    ub = np.r_[ub_p, ub_p, np.full(H + 1, E_MAX), np.ones(H)]
    r = milp(c, constraints=MILP_CONS, integrality=MILP_INT, bounds=Bounds(lb, ub))
    if r.status != 0:
        raise RuntimeError(f"电池整数优化失败：{r.message}")
    x = r.x
    return np.clip(x[:H], 0, P_MAX), np.clip(x[H:2 * H], 0, P_MAX)


def realized(p_ch, p_dis, y, c_deg):
    """逐时实现收益（真实价格）。"""
    return np.nan_to_num(y) * (p_dis - p_ch) - c_deg * (p_dis + p_ch)


def run_strategies(z, c_deg, methods=None, use_milp=False):
    """对每个策略逐日优化，返回 {策略: (逐时收益 (T,24), 逐时吞吐 (T,24), 同时充放电时段数)}。"""
    y, med, ex = z["y"], z["med"], z["exists"].astype(bool)
    names = [str(m) for m in z["methods"]]
    strat = {"完美预知": (y, y), "中位数点预测": (med, med)}
    for i, m in enumerate(names):
        if methods is None or m in methods:
            strat[m] = (z["L"][i], z["U"][i])
    out = {}
    T = len(y)
    solve = optimize_day_milp if use_milp else optimize_day
    for name, (Lm, Um) in strat.items():
        rev, vol, simul = np.zeros((T, H)), np.zeros((T, H)), 0
        for d in range(T):
            pc, pd_ = solve(Lm[d], Um[d], ex[d], c_deg)
            simul += int(np.sum((pc > 1e-6) & (pd_ > 1e-6)))
            rev[d] = realized(pc, pd_, y[d], c_deg)
            vol[d] = pc + pd_
        out[name] = (rev, vol, simul)
    return out


def metrics(rev, vol, rows=None):
    r = rev if rows is None else rev[rows]
    v = vol if rows is None else vol[rows]
    daily = r.sum(1)
    k = max(1, int(np.ceil(0.05 * len(daily))))
    return {"累计收益": float(daily.sum()), "日均收益": float(daily.mean()),
            "最差5%日均收益": float(np.sort(daily)[:k].mean()), "亏损日比例": float(np.mean(daily < 0)),
            "交易量MWh": float(v.sum()), "天数": int(len(daily))}


def summarize(z, results):
    days = pd.DatetimeIndex(z["days"])
    rows, yrows, grows = [], [], []
    for name, (rev, vol, simul) in results.items():
        rows.append({"策略": name, **metrics(rev, vol), "同时充放电时段": simul})
        for yn, lo, hi in YEARS:
            idx = np.flatnonzero((days >= pd.Timestamp(lo)) & (days <= pd.Timestamp(hi)))
            if len(idx):
                yrows.append({"策略": name, "年份": yn, **metrics(rev, vol, idx)})
        for gi, g in enumerate(z["ge_names"]):
            m = z["ge"][gi].astype(bool)
            grows.append({"策略": name, "G_E 组": str(g), "组内收益": float(rev[m].sum()),
                          "组内交易量MWh": float(vol[m].sum()), "组内时段": int(m.sum())})
    return pd.DataFrame(rows), pd.DataFrame(yrows), pd.DataFrame(grows)


def find_run(base, market, period, runs_dir, tag=None):
    """严格匹配运行目录名并按时间戳取最新、带 lu.npz 的一个；tag 为 None 时只取默认运行（不含 @ 标签）。"""
    head = f"bench_deep_{base}" + (f"@{tag}" if tag else "") + f"_{market}_scaled_{period}_"
    pat = re.compile("^" + re.escape(head) + r"(\d{8}_\d{6})$")
    hits = sorted((m.group(1), d) for d in glob.glob(os.path.join(runs_dir, head + "*"))
                  if (m := pat.match(os.path.basename(d))) and os.path.exists(os.path.join(d, "lu.npz")))
    ds = [d for _, d in hits]
    if not ds:
        extra = {"a80": " --alpha 0.2", "a95": " --alpha 0.05"}.get(tag, "")
        raise SystemExit(f"没有带 lu.npz 的运行目录：先运行 bench_deep.py --market {market} --base {base} "
                         f"--period {period}{extra} --save-lu")
    return ds[-1]


LEVELS = (("a80", 0.80), (None, 0.90), ("a95", 0.95))


def frontier(base, market, period, runs_dir, c_deg=C_DEG_MAIN, methods=None, use_milp=False):
    """收益—尾部损失的权衡曲线（v9.13 R52，次要分析）：同一策略在 80% / 90% / 95% 区间下各一个点，
    中位数点预测为不留区间的端点、完美预知为上界。返回长表。"""
    rows = []
    for tag, lvl in LEVELS:
        run = find_run(base, market, period, runs_dir, tag)
        z = np.load(os.path.join(run, "lu.npz"), allow_pickle=False)
        res = run_strategies(z, c_deg, methods, use_milp)
        pf = metrics(*res["完美预知"][:2])["累计收益"]
        for name, (rev, vol, _) in res.items():
            if lvl != 0.90 and name in ("完美预知", "中位数点预测"):
                continue                                         # 两个参照策略与区间水平无关，只记一次
            m = metrics(rev, vol)
            ref = name in ("完美预知", "中位数点预测")
            rows.append({"策略": name, "名义水平": None if ref else lvl, "占完美预知": m["累计收益"] / pf if pf else np.nan,
                         **m, "运行目录": os.path.basename(run)})
    return pd.DataFrame(rows)


def record_posthoc(argv, runs_dir, note):
    """测试期打开后的事后分析必须留痕（R57 (c)、v9.17 R63）：追加到 data/meta/POSTHOC.json。"""
    import hashlib
    import json
    import subprocess
    meta = os.path.dirname(os.path.abspath(runs_dir))
    path = os.path.join(meta, "POSTHOC.json")
    me = os.path.abspath(__file__)
    try:
        head = subprocess.run(["git", "-C", os.path.dirname(me), "rev-parse", "HEAD"], capture_output=True,
                              text=True).stdout.strip() or None
    except FileNotFoundError:
        head = None
    rec = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else []
    rec.append({"at": _dt.datetime.now().isoformat(timespec="seconds"), "script": "battery.py", "argv": list(argv),
                "sha256": hashlib.sha256(open(me, "rb").read()).hexdigest(), "git_head": head, "note": note})
    json.dump(rec, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run")
    g.add_argument("--find", nargs=3, metavar=("BASE", "MARKET", "PERIOD"))
    g.add_argument("--frontier", nargs=3, metavar=("BASE", "MARKET", "PERIOD"),
                   help="80% / 90% / 95% 三个水平的收益—尾部损失权衡（R52，次要分析；只用 c_deg = 10）")
    ap.add_argument("--c-deg", type=float, nargs="+", default=[C_DEG_MAIN, *C_DEG_SENS])
    ap.add_argument("--methods", nargs="+", default=None, help="只评估这些校准方法（默认全部）")
    ap.add_argument("--runs-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "meta", "runs"))
    ap.add_argument("--milp", action="store_true",
                    help="带整数约束（禁止同时充放电）求解（v9.17 R63，事后更正 R49 (c)）；结果目录带 _milp 后缀")
    a = ap.parse_args(argv)
    suffix = "_milp" if a.milp else ""
    if a.milp:
        p = record_posthoc(sys.argv[1:] if argv is None else argv, a.runs_dir,
                           "R63：带整数约束重算电池实验，更正 R49 (c)；测试期打开后的事后更正")
        print(f"事后分析已记录 → {p}")
    if a.frontier:
        df = frontier(*a.frontier, a.runs_dir, C_DEG_MAIN, a.methods, a.milp)
        out_dir = os.path.join(a.runs_dir, f"battery_frontier{suffix}_{'_'.join(a.frontier)}_{_dt.datetime.now():%Y%m%d_%H%M%S}")
        os.makedirs(out_dir, exist_ok=True)
        df.to_csv(os.path.join(out_dir, "frontier.csv"), index=False, encoding="utf-8-sig")
        ref = df[df["名义水平"].isna()].set_index("策略")
        piv = df[df["名义水平"].notna()].pivot_table(index="策略", columns="名义水平", sort=False,
                                                     values=["占完美预知", "最差5%日均收益", "亏损日比例"])
        print(f"收益—尾部损失权衡（R52，次要分析）  {' '.join(a.frontier)}  c_deg = {C_DEG_MAIN:g}"
              + ("  整数约束（R63 事后更正）" if a.milp else ""))
        print("参照：" + "  ".join(f"{k} 占完美预知 {r['占完美预知']:.2f} 最差5%日均 {r['最差5%日均收益']:.2f} "
                                   f"亏损日 {r['亏损日比例']:.1%}" for k, r in ref.iterrows()))
        with pd.option_context("display.width", 220, "display.float_format", "{:8.3f}".format):
            print(piv.to_string())
        print("注：逐小时的组覆盖改善不等于 24 小时路径的联合覆盖，结果不能解释为整日交易收益的概率保证。")
        print(f"结果 → {out_dir}")
        return df
    run = a.run or find_run(*a.find, a.runs_dir)
    z = np.load(os.path.join(run, "lu.npz"), allow_pickle=False)
    out_dir = os.path.join(run, f"battery{suffix}_{_dt.datetime.now():%Y%m%d_%H%M%S}")
    os.makedirs(out_dir, exist_ok=True)
    print(f"实验 7：价格接受者电池  {os.path.basename(run)}  {len(z['y'])} 个交付日  "
          f"1 MW / 2 MWh / η = {ETA}  c_deg = {a.c_deg}" + ("  整数约束（R63 事后更正）" if a.milp else ""))
    allt = []
    for c in a.c_deg:
        res = run_strategies(z, c, a.methods, a.milp)
        t, ty, tg = summarize(z, res)
        for df in (t, ty, tg):
            df.insert(0, "c_deg", c)
        allt.append((t, ty, tg))
        pf = t.set_index("策略").loc["完美预知", "累计收益"]
        t["占完美预知"] = t["累计收益"] / pf if pf else np.nan
        print(f"\nc_deg = {c:g} €/MWh")
        with pd.option_context("display.width", 200, "display.float_format", "{:10.2f}".format):
            print(t.drop(columns=["c_deg"]).to_string(index=False))
    pd.concat([x[0] for x in allt]).to_csv(os.path.join(out_dir, "battery.csv"), index=False, encoding="utf-8-sig")
    pd.concat([x[1] for x in allt]).to_csv(os.path.join(out_dir, "battery_years.csv"), index=False, encoding="utf-8-sig")
    pd.concat([x[2] for x in allt]).to_csv(os.path.join(out_dir, "battery_ge.csv"), index=False, encoding="utf-8-sig")
    print("\n注：逐小时的组覆盖改善不等于 24 小时路径的联合覆盖，以上结果不能解释为整日交易收益的概率保证。")
    print(f"结果 → {out_dir}")
    return allt


if __name__ == "__main__":
    main()
