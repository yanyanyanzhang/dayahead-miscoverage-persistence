"""任务 19（v9.21 R102）：DDNN 极端中位数预测的只读诊断。不重训、不改缓存。

背景：任务 15 显示 DDNN 的 RMSE 远大于 MAE（DE 184 对 24，ES 100 对 18），提示少数时段的中位数预测出现极端值。
缓存里只有 4 个成员平均后的分位数（不存 JSU 参数），所以诊断只基于缓存可见的内容：

(a) 极端时段：测试期内存在且有价格、|中位数 − 实际价格| > 500 €/MWh 的时段（门槛事先写定）。
    逐条列出日期、小时、模型版本（月份）、实际价格、全部分位、各成员早停轮数，以及同一时段 LEAR-QRA 与
    带输入 BatchNorm 的 DDNN 变体（ddnn_jsu_bn）的中位数，用来判断是价格本身极端还是模型爆值。
(b) 集中程度：按模型版本（月份）与交付小时统计极端时段数；极端时段在全部平方误差中的占比。
(c) 精度对照：MAE、RMSE、共同分位 pinball、原始 90% 覆盖与宽度，分别在全部时段、去掉极端时段、
    去掉极端时段所在整日三种口径下计算；ddnn_jsu_bn 与 LEAR-QRA 同样计算，作参照。
(d) 对 Brusaferri 对照（DDNN + cpid 在线校正）的影响：读取主骨干比较的测试期区间，报告 Brusaferri 在
    极端时段上的覆盖与平均宽度，以及去掉这些时段前后的 PICP、IS、联合 WGCE。
只有 DE、ES 有 DDNN；其他市场跳过。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import common as CM
from . import sets as ST
from .t15_accuracy import COMMON_Q, native_quantiles, pinball

THRESH = 500.0
MAIN_DDNN = "ddnn_jsu"
REFS = ("ddnn_jsu_bn", "lear_qra")


def test_arrays(market, base):
    D0, _, _, ea, ee = CM.test_data(market, base)
    days = D0["days"][ea:ee]
    y = D0["y"][ea:ee]
    V = D0["exists"][ea:ee] & np.isfinite(y)
    return {"days": pd.DatetimeIndex(days), "y": y, "V": V, "lo": D0["lo"][ea:ee], "med": D0["med"][ea:ee],
            "hi": D0["hi"][ea:ee]}


def align(A, days):
    """把另一基础模型的测试期数组按日期对齐到 days。"""
    pos = A["days"].get_indexer(days)
    if (pos < 0).any():
        raise SystemExit("基础模型之间的测试期日期不一致")
    return {k: (v[pos] if isinstance(v, np.ndarray) else v) for k, v in A.items() if k != "days"}


def metrics(A, mask):
    y, lo, med, hi = A["y"][mask], A["lo"][mask], A["med"][mask], A["hi"][mask]
    if not len(y):
        return {}
    return {"n": int(mask.sum()), "mae": float(np.abs(med - y).mean()), "rmse": float(np.sqrt(((med - y) ** 2).mean())),
            "pinball_common3": float(np.mean([pinball(y, q, t).mean() for t, q in zip(COMMON_Q, (lo, med, hi))])),
            "raw90_picp": float(((lo <= y) & (y <= hi)).mean()), "raw90_width": float((hi - lo).mean())}


def cache_extras(market, days):
    """模型版本与各成员早停轮数，对齐到 days × 24。"""
    import cache as C
    c = C.read(market, "snapshot", MAIN_DDNN)
    pos = pd.DatetimeIndex(days).get_indexer(pd.to_datetime(c["target_date"]))
    ok = pos >= 0
    hr = c["hour"].to_numpy()[ok]
    out = {}
    for col in ["model_version"] + [k for k in c.columns if k.startswith("best_epoch_m")]:
        A = np.empty((len(days), 24), dtype=object)
        A[pos[ok], hr] = c[col].to_numpy()[ok]
        out[col] = A
    return out


def find_extremes(y, med, V, thresh=THRESH):
    with np.errstate(invalid="ignore"):
        return V & np.isfinite(med) & (np.abs(med - y) > thresh)


def run(markets, out, **_):
    import exp1 as E1
    rows_x, rows_s, rows_m, rows_b = [], [], [], []
    for mk in markets:
        try:
            A = test_arrays(mk, MAIN_DDNN)
        except Exception as e:
            print(f"  {mk}：没有 {MAIN_DDNN} 缓存，跳过（{str(e)[:80]}）")
            continue
        days, y, V = A["days"], A["y"], A["V"]
        refs = {}
        for b in REFS:
            try:
                refs[b] = align(test_arrays(mk, b), days)
            except Exception as e:
                print(f"  {mk}：参照 {b} 不可用（{str(e)[:80]}）")
        bad = find_extremes(y, A["med"], V)
        bad_day = np.repeat(bad.any(axis=1)[:, None], 24, axis=1)
        ex = cache_extras(mk, days)
        Q = native_quantiles(mk, MAIN_DDNN, days)
        di, hi_ = np.where(bad)
        for d, h in zip(di, hi_):
            r = {"market": mk, "date": days[d].date(), "hour": int(h), "model_version": ex["model_version"][d, h],
                 "price": float(y[d, h]), "median": float(A["med"][d, h]), "error": float(A["med"][d, h] - y[d, h]),
                 **{f"q{t:g}": float(Qa[d, h]) for t, Qa in Q.items()},
                 **{k: ex[k][d, h] for k in ex if k.startswith("best_epoch")}}
            for b, R in refs.items():
                r[f"median_{b}"] = float(R["med"][d, h])
            rows_x.append(r)
        sq = (A["med"] - y) ** 2
        sse_share = float(sq[bad].sum() / sq[V].sum()) if bad.any() else 0.0
        absr = np.where(V & np.isfinite(A["med"]), np.abs(A["med"] - y), 0.0)
        top = np.argsort(-absr.ravel())[:20]
        for name, B in [(MAIN_DDNN, A)] + list(refs.items()):
            for lab, m in (("all", V), ("excl_extreme_slots", V & ~bad), ("excl_extreme_days", V & ~bad_day)):
                rows_s.append({"market": mk, "base": name, "subset": lab, **metrics({**B, "y": y}, m)})
        rows_s.append({"market": mk, "base": MAIN_DDNN, "subset": "summary", "n": int(bad.sum()),
                       "n_days": int(bad.any(axis=1).sum()), "sse_share_extreme": sse_share,
                       "top20_abs_error_min": float(absr.ravel()[top].min())})
        if bad.any():
            mv = pd.Series(ex["model_version"][bad]).value_counts()
            rows_m += [{"market": mk, "by": "model_version", "key": k, "n_extreme": int(v)} for k, v in mv.items()]
            hv = pd.Series(hi_).value_counts().sort_index()
            rows_m += [{"market": mk, "by": "hour", "key": int(k), "n_extreme": int(v)} for k, v in hv.items()]
        try:
            lu = CM.load_lu(CM.find_original("tft_full", mk, None))
            pos = lu["days"].get_indexer(days)
            if (pos < 0).any():
                raise SystemExit("主骨干区间与 DDNN 测试期日期不一致")
            Dt, *_ = CM.test_data(mk, "tft_full")
            G = CM.groups_on(Dt, lu["days"])
            i = lu["methods"].index("brusaferri")
            Ls, Us, K = ST.as_sets(lu["L"][i], lu["U"][i])
            badL = np.zeros_like(lu["exists"])
            badL[pos] = bad
            VL = lu["exists"] & np.isfinite(lu["y"])
            gd = [g for g in E1.GD if g in G]
            for lab, m in (("all", VL), ("excl_extreme_slots", VL & ~badL)):
                sm, _ = ST.evaluate(Ls, Us, K, lu["y"], m, 0.10, G, gd)
                rows_b.append({"market": mk, "subset": lab, "picp": sm["picp"], "is_finite": sm["is_finite"],
                               "mpiw_finite": sm["mpiw_finite"], "wgce_joint": sm["wgce_joint"]})
            if badL.any():
                cov = ST.covered(Ls, Us, lu["y"])
                rows_b.append({"market": mk, "subset": "extreme_slots_only", "n": int(badL.sum()),
                               "picp": float(cov[badL].mean()), "mpiw_finite": float((Us - Ls)[badL].mean())})
        except Exception as e:
            print(f"  {mk}：Brusaferri 影响未计算（{str(e)[:100]}）")
        print(f"  {mk}：极端时段 {int(bad.sum())} 个（{int(bad.any(axis=1).sum())} 天），占全部平方误差 {sse_share:.1%}")
    for name, rows in (("ddnn_extreme_slots", rows_x), ("ddnn_accuracy_subsets", rows_s),
                       ("ddnn_extreme_concentration", rows_m), ("brusaferri_impact", rows_b)):
        CM.write_csv(pd.DataFrame(rows), out, f"{name}.csv")
    s = pd.DataFrame(rows_s)
    if len(s):
        with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
            print(s[s["subset"] != "summary"][["market", "base", "subset", "n", "mae", "rmse", "pinball_common3",
                                               "raw90_picp", "raw90_width"]].to_string(index=False))
    if rows_b:
        with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
            print(pd.DataFrame(rows_b).to_string(index=False))
    return {"extreme_slots": len(rows_x)}
