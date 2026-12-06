"""任务 6（R68 (e)）：所有策略统一为每日从 1 MWh 开始并回到 1 MWh，整数约束（禁止同时充放电）。

读取任务 5 的最终集合（90% 为原值，80% / 95% 为以 90% 为锚的后处理）。区间接口（R68 (e)、复审 3.4）：
    空集        该时段充、放电功率均为 0（不交易）
    U = +∞      禁止充电（充电成本无界）
    L = −∞      禁止放电（放电收益无下界保证）
    NaN / 非法  报错
无穷值不进入求解器目标：先把禁止方向的功率上界设为 0，再用 0 作占位系数。另统计因集合类型而停用的时段数。
其余与 battery.py 相同：1 MW / 2 MWh / η = 0.95、c_deg、实现收益一律按真实日前价格计算。
主结果：90%，c_deg = 10、5、20；权衡分析：80% / 90% / 95%，c_deg = 10。
可选 --also-free：在同一组最终集合上再算一次「每日自由 SOC」，只用于分离 SOC 设定本身的影响。
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, milp

from . import common as CM
from . import sets as ST

SOC0 = 1.0                                      # MWh，容量的 50%
LEVELS = (0.80, 0.90, 0.95)


def _bounds(exists, allow_ch, allow_dis, fixed_soc):
    import battery as B
    H = B.H
    ub_ch = np.where(exists & allow_ch, B.P_MAX, 0.0)
    ub_dis = np.where(exists & allow_dis, B.P_MAX, 0.0)
    lb = np.zeros(4 * H + 1)
    ub = np.r_[ub_ch, ub_dis, np.full(H + 1, B.E_MAX), np.ones(H)]
    if fixed_soc:
        lb[2 * H] = ub[2 * H] = SOC0            # soc_0 = 1；首末相等的等式约束使 soc_24 = 1
    return Bounds(lb, ub)


def optimize_day(L, U, kind, exists, c_deg, fixed_soc=True):
    """返回 (p_ch, p_dis, 停用信息)。L、U、kind 为 24 槽的集合（空集已表示为 (+∞, −∞)）。"""
    import battery as B
    H = B.H
    ex = np.asarray(exists, bool)
    if (ex & (kind == ST.NAN)).any():
        raise ValueError("存在时段的区间为 NaN / 非法端点：拒绝求解")
    empty = ex & (kind == ST.EMPTY)
    allow_ch = ~empty & np.isfinite(U)
    allow_dis = ~empty & np.isfinite(L)
    cost_ch = np.where(ex & allow_ch, U, 0.0) + c_deg
    rev_dis = np.where(ex & allow_dis, L, 0.0) - c_deg
    c = np.r_[cost_ch, -rev_dis, np.zeros(H + 1), np.zeros(H)]
    r = milp(c, constraints=B.MILP_CONS, integrality=B.MILP_INT,
             bounds=_bounds(ex, allow_ch, allow_dis, fixed_soc))
    if r.status != 0:
        raise RuntimeError(f"电池整数优化失败：{r.message}")
    x = r.x
    soc = x[2 * H:3 * H + 1]
    info = {"empty_slots": int(empty.sum()), "no_charge_slots": int((ex & ~empty & ~np.isfinite(U)).sum()),
            "no_discharge_slots": int((ex & ~empty & ~np.isfinite(L)).sum()),
            "soc_start": float(soc[0]), "soc_end": float(soc[-1])}
    return np.clip(x[:H], 0, B.P_MAX), np.clip(x[H:2 * H], 0, B.P_MAX), info


def strategies(z, lev):
    y, med, ex = z["y"], z["med"], z["exists"].astype(bool)
    key = int(lev * 100)
    out = {}
    if lev == 0.90:
        Sy, Sm = ST.as_sets(y, y), ST.as_sets(med, med)
        out["完美预知"], out["中位数点预测"] = Sy, Sm
    for i, m in enumerate(z["methods"]):
        out[str(m)] = (z[f"L{key}"][i], z[f"U{key}"][i], z[f"K{key}"][i])
    return out, y, ex


def evaluate_strategy(Ls, Us, K, y, ex, c_deg, fixed_soc, days=None):
    import battery as B
    T = len(y) if days is None else min(days, len(y))
    rev, vol = np.zeros((T, B.H)), np.zeros((T, B.H))
    stop = {"empty_slots": 0, "no_charge_slots": 0, "no_discharge_slots": 0}
    soc_bad = 0
    for d in range(T):
        pc, pd_, info = optimize_day(Ls[d], Us[d], K[d], ex[d], c_deg, fixed_soc)
        rev[d] = B.realized(pc, pd_, y[d], c_deg)
        vol[d] = pc + pd_
        for k in stop:
            stop[k] += info[k]
        if fixed_soc and (abs(info["soc_start"] - SOC0) > 1e-6 or abs(info["soc_end"] - SOC0) > 1e-6):
            soc_bad += 1
    m = B.metrics(rev, vol)
    daily, act = rev.sum(1), vol.sum(1) > 1e-6
    k = max(1, int(np.ceil(0.05 * act.sum()))) if act.any() else 1
    m.update({"活跃日数": int(act.sum()), "亏损日数": int((daily < -1e-9).sum()),
              "最差5%活跃日均收益": float(np.sort(daily[act])[:k].mean()) if act.any() else np.nan,
              **stop, "SOC约束违例日": soc_bad})
    return m


def run(markets, out, also_free=False, days=None, c_degs=(10.0, 5.0, 20.0), **_):
    src = CM.latest_out("t05_rescore")
    if not src:
        raise SystemExit("先运行任务 5（t05_rescore），电池读取它导出的最终集合")
    rows = []
    for mk in markets:
        z = dict(np.load(os.path.join(src, f"final_{mk}.npz"), allow_pickle=False))
        modes = [True] + ([False] if also_free else [])
        for fixed in modes:
            soc = "固定 1 MWh" if fixed else "每日自由"
            jobs = [(0.90, c) for c in c_degs] + [(lev, 10.0) for lev in (0.80, 0.95)]
            pf = {}
            for lev, c in jobs:
                strat, y, ex = strategies(z, lev)
                for name, (Ls, Us, K) in strat.items():
                    m = evaluate_strategy(Ls, Us, K, y, ex, c, fixed, days)
                    if name == "完美预知":
                        pf[c] = m["累计收益"]
                    rows.append({"market": mk, "soc": soc, "level": None if name in ("完美预知", "中位数点预测") else lev,
                                 "c_deg": c, "strategy": name, **m})
                print(f"  {mk} {soc} 水平 {lev:.0%} c_deg {c:g}：{len(strat)} 个策略完成")
            for r in rows:
                if r["market"] == mk and r["soc"] == soc:
                    r["占完美预知"] = r["累计收益"] / pf[r["c_deg"]] if pf.get(r["c_deg"]) else np.nan
    df = pd.DataFrame(rows)
    CM.write_csv(df, out, "battery_fixed_soc.csv")
    show = df[(df["c_deg"] == 10.0) & (df["level"].isna() | (df["level"] == 0.90))]
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        print(show[["market", "soc", "strategy", "占完美预知", "累计收益", "活跃日数", "亏损日数", "最差5%日均收益",
                    "最差5%活跃日均收益", "empty_slots", "no_charge_slots", "no_discharge_slots",
                    "SOC约束违例日"]].to_string(index=False))
    return {"rows": len(df)}
