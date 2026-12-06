"""任务 17（v9.20 R96）：电池日收益的成对块 bootstrap 检验。

固定每日 1 MWh、MILP、c_deg = 10、名义 90%（读取各市场主骨干 TFT 的原 90% 区间，按 R74 集合解释）。
主算法 main[G_D+G_L] 分别对非对称 ACI、非对称滚动 CQR、Mondrian 主划分：日收益差的均值，
7 天移动块 bootstrap（1,000 次、种子 0，与主判定同法）的 95% 百分位区间；区间不含 0 才称「显著」。
三个比较全部报告；另报累计收益、亏损日数与最差 5% 活跃日收益。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import common as CM
from . import sets as ST

MAIN = "main[G_D+G_L]"
VS = ("aci_asym", "rolling_cqr_asym", "mondrian_asym")
C_DEG = 10.0


def daily_revenue(Ls, Us, K, y, ex, c_deg=C_DEG):
    import battery as B
    from .t06_battery import optimize_day
    T = len(y)
    rev = np.zeros(T)
    for d in range(T):
        pc, pd_, _ = optimize_day(Ls[d], Us[d], K[d], ex[d], c_deg, True)
        rev[d] = B.realized(pc, pd_, y[d], c_deg).sum()
    return rev


def block_ci(diff, n_boot=1000, block=7, seed=0):
    """与主判定相同的移动块 bootstrap（exp1.boot_sets，种子 0）下日均差的 95% 百分位区间。"""
    import exp1 as E1
    means = np.array([diff[b].mean() for b in E1.boot_sets(len(diff), n_boot, block, seed)])
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def run(markets, out, n_boot=1000, **_):
    rows, daily = [], []
    for mk in markets:
        lu = CM.load_lu(CM.find_original("tft_full", mk, None))
        ex = lu["exists"]
        rev = {}
        for m in (MAIN,) + VS:
            i = lu["methods"].index(m)
            Ls, Us, K = ST.as_sets(lu["L"][i], lu["U"][i])
            ST.assert_no_nan(K, ex & np.isfinite(lu["y"]), f"{mk} {m}")
            rev[m] = daily_revenue(Ls, Us, K, lu["y"], ex)
        for m in VS:
            d = rev[MAIN] - rev[m]
            lo, hi = block_ci(d, n_boot)
            rows.append({"market": mk, "vs": m, "days": len(d), "mean_daily_diff": float(d.mean()),
                         "ci_lo": lo, "ci_hi": hi, "significant": not (lo <= 0 <= hi),
                         "total_main": float(rev[MAIN].sum()), "total_vs": float(rev[m].sum()),
                         "loss_days_main": int((rev[MAIN] < -1e-9).sum()), "loss_days_vs": int((rev[m] < -1e-9).sum())})
            r = rows[-1]
            print(f"  {mk} 主算法 − {m:17s} 日均差 {r['mean_daily_diff']:+7.2f}  95% 区间 ({lo:+.2f}, {hi:+.2f})"
                  f"{'  *' if r['significant'] else ''}")
        for m, v in rev.items():
            daily += [{"market": mk, "method": m, "date": dd.date(), "revenue": x} for dd, x in zip(lu["days"], v)]
    CM.write_csv(pd.DataFrame(rows), out, "battery_paired_test.csv")
    pd.DataFrame(daily).to_csv(f"{out}/battery_daily_revenue.csv.gz", index=False, encoding="utf-8-sig",
                               compression="gzip")
    return {"rows": len(rows)}
