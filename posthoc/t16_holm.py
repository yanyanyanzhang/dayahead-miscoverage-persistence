"""任务 16（v9.20 R95）：Christoffersen 条件覆盖检验的 Holm 校正（稳健性报告）。

对每个市场 × 设定 × 方法，取 24 个交付小时的条件覆盖检验 p 值，在该方法内做 Holm 校正（族错误率 5%），
报告校正前后的拒绝小时数；同时给出 Kupiec 的同样两种计数。
设定：主骨干 TFT 完整版（读取测试期 lu.npz）与实验 1 的 LEAR-QRA（按冻结参数重放校准）。
覆盖按集合成员关系判断（R75），与任务 5 相同。
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import common as CM
from . import sets as ST


def holm(p, alpha=0.05):
    """Holm 逐步下降法；返回每个假设是否被拒绝（NaN 视为不拒绝且不计入检验数）。"""
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    rej = np.zeros(len(p), bool)
    idx = np.where(ok)[0][np.argsort(p[ok])]
    m = len(idx)
    for k, i in enumerate(idx):
        if p[i] <= alpha / (m - k):
            rej[i] = True
        else:
            break
    return rej


def hourly_pvalues(Ls, Us, kind, y, V, alpha):
    import evalstats as ES
    valid = V & (kind != ST.NAN)
    pk, pc = np.full(24, np.nan), np.full(24, np.nan)
    for h in range(24):
        v = valid[:, h]
        if v.sum() < 30:
            continue
        miss = ~ST.covered(Ls[v, h], Us[v, h], y[v, h])
        pk[h] = ES.kupiec(miss, alpha)[1]
        pc[h] = ES.christoffersen(miss, alpha)["p_cc"]
    return pk, pc


def row(mk, setting, m, Ls, Us, kind, y, V, alpha=0.10):
    pk, pc = hourly_pvalues(Ls, Us, kind, y, V, alpha)
    return {"market": mk, "setting": setting, "method": m, "hours": int(np.isfinite(pc).sum()),
            "cc_raw": int((pc < 0.05).sum()), "cc_holm": int(holm(pc).sum()),
            "kupiec_raw": int((pk < 0.05).sum()), "kupiec_holm": int(holm(pk).sum()),
            "min_p_cc": float(np.nanmin(pc)) if np.isfinite(pc).any() else np.nan}


def run(markets, out, **_):
    import exp1 as E1
    rows = []
    for mk in markets:
        lu = CM.load_lu(CM.find_original("tft_full", mk, None))
        V = lu["exists"] & np.isfinite(lu["y"])
        for i, m in enumerate(lu["methods"]):
            rows.append(row(mk, "TFT", m, *ST.as_sets(lu["L"][i], lu["U"][i]), lu["y"], V))
        fz = json.load(open(E1.freeze_path(mk, "scaled"), encoding="utf-8"))
        D0, D, s, ea, ee = CM.test_data(mk, "lear_qra")
        y = D["y"][ea:ee]
        Vl = D["G"]["全样本"][ea:ee] & np.isfinite(y)
        methods = [("raw_qr", {}), ("split_cqr", {})] + [(m, fz["chosen"][m]) for m in E1.STRONG + E1.GROUPWISE]
        for m, prm in methods:
            L, U, _ = E1.run_method(m, prm, D, "scaled", s, ea)
            rows.append(row(mk, "LEAR-QRA", m, *ST.as_sets(L[ea:ee], U[ea:ee]), y, Vl))
        print(f"  {mk} 完成")
    df = pd.DataFrame(rows)
    CM.write_csv(df, out, "christoffersen_holm.csv")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(df[["market", "setting", "method", "cc_raw", "cc_holm", "kupiec_raw", "kupiec_holm"]].to_string(index=False))
    return {"rows": len(df)}
