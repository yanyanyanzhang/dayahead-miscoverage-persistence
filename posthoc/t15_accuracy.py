"""任务 15（v9.20 R94）：测试期基础模型精度表（描述性）。

每个市场 × 基础模型：中位数点预测的 MAE、RMSE；共同分位 {0.05, 0.5, 0.95} 上的平均 pinball 损失
（各模型分位集合不同，只用三者共有的分位以便可比）；各模型自身全部分位上的平均 pinball（参考）；
原始 90% 区间的覆盖率与平均宽度。只用测试期内存在且价格有限的时段。
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import common as CM

BASES = {"DE": ["lear_qra", "ddnn_jsu", "tft_full", "tft_sg", "tcn_full", "mlp_full"],
         "ES": ["lear_qra", "ddnn_jsu", "tft_full", "tft_sg", "tcn_full", "mlp_full"],
         "FR": ["lear_qra", "tft_full"],
         "BE": ["lear_qra", "tft_full"]}     # v9.36 R145：附录 A.1 的比利时描述（补记 11）
COMMON_Q = (0.05, 0.5, 0.95)


def pinball(y, q, tau):
    d = y - q
    return np.maximum(tau * d, (tau - 1) * d)


def native_quantiles(market, base, days):
    import cache as C
    c = C.read(market, "snapshot", base)
    cols = sorted([k for k in c.columns if re.fullmatch(r"q\d+_\d+", k)],
                  key=lambda k: float(k[1:].replace("_", ".")))
    pos = pd.DatetimeIndex(days).get_indexer(pd.to_datetime(c["target_date"]))
    ok = pos >= 0
    out = {}
    for k in cols:
        A = np.full((len(days), 24), np.nan)
        A[pos[ok], c["hour"].to_numpy()[ok]] = c[k].to_numpy(float)[ok]
        out[float(k[1:].replace("_", "."))] = A
    return out


def run(markets, out, **_):
    rows, grp = [], []
    for mk in markets:
        for base in BASES.get(mk, []):
            try:
                D0, D, s, ea, ee = CM.test_data(mk, base)
            except Exception as e:                              # 缓存缺失时记录并继续
                rows.append({"market": mk, "base": base, "error": str(e)[:200]})
                print(f"  {mk} {base:9s} 跳过：{e}")
                continue
            y = D0["y"][ea:ee]
            V = D0["exists"][ea:ee] & np.isfinite(y)
            lo, med, hi = D0["lo"][ea:ee], D0["med"][ea:ee], D0["hi"][ea:ee]
            V &= np.isfinite(lo) & np.isfinite(med) & np.isfinite(hi)
            Q = native_quantiles(mk, base, D0["days"][ea:ee])
            nat = np.mean([pinball(y[V], A[V], t).mean() for t, A in Q.items()]) if Q else np.nan
            r = {"market": mk, "base": base, "n": int(V.sum()),
                 "mae": float(np.abs(med[V] - y[V]).mean()),
                 "rmse": float(np.sqrt(((med[V] - y[V]) ** 2).mean())),
                 "pinball_common3": float(np.mean([pinball(y[V], A[V], t).mean()
                                                   for t, A in zip(COMMON_Q, (lo, med, hi))])),
                 "pinball_native": float(nat), "n_native_quantiles": len(Q),
                 "raw90_picp": float(((lo[V] <= y[V]) & (y[V] <= hi[V])).mean()),
                 "raw90_width": float((hi[V] - lo[V]).mean())}
            rows.append(r)
            if mk == "BE" and not any(g["market"] == mk for g in grp):      # 状态组规模（表 A4）
                for g, m in CM.groups_on(D, D0["days"][ea:ee]).items():
                    grp.append({"market": mk, "group": g, "n": int((m & V).sum())})
            print(f"  {mk} {base:9s} MAE {r['mae']:7.2f}  RMSE {r['rmse']:7.2f}  pinball(3) {r['pinball_common3']:6.3f}"
                  f"  原始 90% 覆盖 {r['raw90_picp']:.1%}  宽度 {r['raw90_width']:6.2f}")
    CM.write_csv(pd.DataFrame(rows), out, "base_accuracy.csv")
    if grp:
        CM.write_csv(pd.DataFrame(grp), out, "state_group_sizes.csv")
    return {"rows": len(rows)}
