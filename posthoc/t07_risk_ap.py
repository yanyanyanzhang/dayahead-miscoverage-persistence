"""任务 7（R68 (f)、R83）：风险头的 AP 用 sklearn.average_precision_score 重算。

与 bench_deep 实验 5 完全相同的掩码与标签：高价 z = 1{y > u_high_90d}，负价 z = 1{y < 0}；只在风险头启用
（概率有限）的时段上评价。同时给出原实现的值、并列分数的个数、启用比例、启用期事件率；ES 负价另报
全测试期事件总数与落在启用期内的事件数。Brier 基于未校准的加权 BCE 输出，只作参考。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from . import common as CM

BASES = ("tft_full", "tft_sg", "tcn_full", "mlp_full")


def run(markets, out, info_set="snapshot", **_):
    import bench_deep as BD
    import groups_learned as GL
    import run_tft as RT
    rows = []
    for mk in markets:
        A = RT.build_arrays(mk, info_set=info_set, verbose=False)
        for base in BASES:
            D0, D, s, ea, ee = CM.test_data(mk, base, info_set)
            days = D0["days"]
            Ph, Pn, ver, bc = GL.from_cache(mk, base, days[:ee], info_set=info_set)
            pos = pd.DatetimeIndex(A["days"]).get_indexer(days[ea:ee])
            okr = pos >= 0
            u = np.full((ee - ea, 24), np.nan)
            u[okr] = A["XF"][pos[okr], :, A["u_idx"]]
            yy = D["y"][ea:ee]
            ex = D["G"]["全样本"][ea:ee]
            with np.errstate(invalid="ignore"):
                Zh, Zn = (yy > u).astype(float), (yy < 0).astype(float)
            valid = {"high": ex & np.isfinite(yy) & np.isfinite(u), "neg": ex & np.isfinite(yy)}
            for head, P, Z in (("high", Ph[ea:ee], Zh), ("neg", Pn[ea:ee], Zn)):
                v = valid[head]
                m = v & np.isfinite(P)
                p, z = P[m], Z[m]
                r = {"market": mk, "base": base, "head": head, "eval_slots": int(v.sum()),
                     "active_slots": int(m.sum()), "active_share": m.sum() / max(v.sum(), 1),
                     "events_total": int(Z[v].sum()), "events_in_active": int(z.sum())}
                if m.any() and z.sum() > 0:
                    r.update({"base_rate_active": z.mean(), "ap_original": BD.average_precision(p, z),
                              "ap_sklearn": float(average_precision_score(z, p)),
                              "tied_scores": int(len(p) - len(np.unique(p))), "brier_uncalibrated": float(np.mean((p - z) ** 2))})
                rows.append(r)
                print(f"  {mk} {base:8s} {head:4s} 启用 {r['active_share']:.1%}  事件 {r['events_in_active']}/{r['events_total']}"
                      + (f"  AP 原 {r['ap_original']:.4f} → sklearn {r['ap_sklearn']:.4f}  并列 {r['tied_scores']}"
                         if "ap_sklearn" in r else "  （无事件或未启用）"))
    CM.write_csv(pd.DataFrame(rows), out, "risk_ap.csv")
    return {"rows": len(rows)}
