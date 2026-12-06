"""R74、R75：把区间端点解释为集合，按集合成员关系评价；以 90% 为锚做多水平后处理。

集合类型（kind）：
    0 FIN    合法有限区间 L ≤ U，两端有限
    1 UNB    合法无界区间（含 ±∞ 的一端或两端，且非空）
    2 EMPTY  空集：L > U，或 L = +∞，或 U = −∞（没有实数满足）
    3 NAN    端点缺失或非法 —— 计算或接口错误，不得静默当作普通输出
空集统一表示为 (+∞, −∞)，于是成员关系、包络（hull）与交集都可以直接用 min / max 计算。

评价集合 V = 时段存在且真实价格有限（与方法无关）。覆盖按集合成员关系判断；
宽度与 IS 只在合法有限时段上有普通定义：有无界输出时完整 MPIW / IS 记 +∞，有空集时完整 IS 记为未定义；
另报「全部方法共同的合法有限子集」上的指标与保留率。尾部分类：命中 + 下漏 + 上漏 + 空集 = 1。
"""

from __future__ import annotations

import numpy as np

FIN, UNB, EMPTY, NAN = 0, 1, 2, 3


def as_sets(L, U):
    L = np.asarray(L, float)
    U = np.asarray(U, float)
    nan = np.isnan(L) | np.isnan(U)
    with np.errstate(invalid="ignore"):
        empty = ~nan & ((L > U) | (L == np.inf) | (U == -np.inf))
    unb = ~nan & ~empty & (np.isinf(L) | np.isinf(U))
    kind = np.select([nan, empty, unb], [NAN, EMPTY, UNB], FIN).astype(np.int8)
    Ls = np.where(empty, np.inf, L)
    Us = np.where(empty, -np.inf, U)
    return Ls, Us, kind


def covered(Ls, Us, y):
    with np.errstate(invalid="ignore"):
        return (Ls <= y) & (y <= Us)


def contains(Lo, Uo, Li, Ui):
    """外层集合是否包含内层集合；空集被任何集合包含。"""
    with np.errstate(invalid="ignore"):
        return (Li > Ui) | ((Lo <= Li) & (Uo >= Ui))


def hull(La, Ua, Lb, Ub):
    """最小闭区间包络；空集（+∞, −∞）不贡献端点，两者皆空仍为空。"""
    return as_sets(np.minimum(La, Lb), np.maximum(Ua, Ub))


def intersect(La, Ua, Lb, Ub):
    return as_sets(np.maximum(La, Lb), np.minimum(Ua, Ub))


def anchor90(S80, S90, S95, V=None):
    """R74(b)：C90′ = C90，C95′ = hull(C95 ∪ C90)，C80′ = C80 ∩ C90。输入输出均为 (Ls, Us, kind)。
    V（评价集合）内不允许 NaN；V 外（如春季不存在的时段）NaN 原样保留为 NaN。"""
    for S in (S80, S90, S95):
        assert_no_nan(S[2], V)
    L95, U95, k95 = hull(S95[0], S95[1], S90[0], S90[1])
    L80, U80, k80 = intersect(S80[0], S80[1], S90[0], S90[1])
    return (L80, U80, k80), S90, (L95, U95, k95)


def assert_no_nan(kind, V=None, label=""):
    bad = (kind == NAN) if V is None else (V & (kind == NAN))
    if bad.any():
        raise ValueError(f"{label} 有 {int(bad.sum())} 个 NaN / 非法端点：这是计算或接口错误，不能当作普通输出")


def interval_score(Ls, Us, y, alpha):
    return (Us - Ls) + (2 / alpha) * (np.maximum(Ls - y, 0) + np.maximum(y - Us, 0))


def evaluate(Ls, Us, kind, y, V, alpha, G=None, gd=(), ge=(), common=None):
    """返回 (summary, rows)。rows 为各组的 n、PICP、分侧漏覆盖、空集率；summary 为与 exp1.evaluate 同口径的
    汇总（逐小时 / G_D / 联合 WGCE、联合平均偏差、G_E WGCE），但覆盖按集合成员关系、分母固定为 V。
    common：全部方法共同的合法有限掩码（可选），给出该子集上的 MPIW、IS 与保留率。"""
    nom = 1 - alpha
    ok = V & (kind != NAN)
    cov = covered(Ls, Us, y) & ok
    nonempty = ok & (kind != EMPTY)
    with np.errstate(invalid="ignore"):
        below = nonempty & (y < Ls)
        above = nonempty & (y > Us)
    fin = ok & (kind == FIN)

    def grp(m):
        m = m & ok
        n = int(m.sum())
        if n == 0:
            return {"n": 0}
        return {"n": n, "picp": cov[m].sum() / n, "miss_below": below[m].sum() / n,
                "miss_above": above[m].sum() / n, "empty_rate": (m & (kind == EMPTY)).sum() / n,
                "unbounded_rate": (m & (kind == UNB)).sum() / n}

    rows = {"全样本": grp(V)}
    for g in list(gd) + list(ge):
        if G is not None and g in G and g != "全样本":
            rows[g] = grp(G[g])
    hour = [abs(cov[:, h][ok[:, h]].mean() - nom) for h in range(V.shape[1]) if ok[:, h].any()]
    gd_dev = [abs(rows[g]["picp"] - nom) for g in gd if rows.get(g, {}).get("n")]
    ge_dev = [abs(rows[g]["picp"] - nom) for g in ge if rows.get(g, {}).get("n")]
    w = (Us - Ls)[fin]
    isc = interval_score(Ls[fin], Us[fin], y[fin], alpha)
    n_ok = int(ok.sum())
    has_unb, has_empty = (kind[ok] == UNB).any(), (kind[ok] == EMPTY).any()
    full = "+inf" if has_unb else ("undefined" if has_empty else "finite")
    width_all = np.where(kind == EMPTY, 0.0, Us - Ls)[ok] if not has_unb else None
    s = {**{k: rows["全样本"][k] for k in ("n", "picp", "miss_below", "miss_above", "empty_rate", "unbounded_rate")},
         "n_nan": int((V & (kind == NAN)).sum()), "n_empty": int((ok & (kind == EMPTY)).sum()),
         "n_unbounded": int((ok & (kind == UNB)).sum()),
         # 完整 MPIW：无界 → +∞；空集长度记 0。完整 IS：无界 → +∞；有空集 → 未定义（NaN）
         "full_mpiw": np.inf if has_unb else float(width_all.mean()),
         "full_is": np.inf if has_unb else (np.nan if has_empty else float(isc.mean())),
         "full_state": full, "mpiw_finite": float(w.mean()) if w.size else np.nan,
         "is_finite": float(isc.mean()) if isc.size else np.nan, "finite_share": fin.sum() / max(n_ok, 1),
         "wgce_hour": max(hour) if hour else np.nan, "wgce_gd": max(gd_dev) if gd_dev else np.nan,
         "wgce_ge": max(ge_dev) if ge_dev else np.nan}
    s["wgce_joint"] = np.nanmax([s["wgce_hour"], s["wgce_gd"]])
    s["joint_mean"] = float(np.mean(hour + gd_dev)) if hour else np.nan
    if common is not None:
        c = common & fin
        s["common_retention"] = c.sum() / max(n_ok, 1)
        s["mpiw_common"] = float((Us - Ls)[c].mean()) if c.any() else np.nan
        s["is_common"] = float(interval_score(Ls[c], Us[c], y[c], alpha).mean()) if c.any() else np.nan
    return s, rows


def common_finite(kinds, V):
    """统一方法族在共同合法有限时段上的掩码（依赖整个方法族，称「共同有限子集」）。"""
    m = V.copy()
    for k in kinds:
        m &= (k == FIN)
    return m


def hourly_tests(Ls, Us, kind, y, V, alpha):
    """逐小时 Kupiec / Christoffersen（evalstats 原实现）；空集计为漏覆盖，NaN 时段排除。"""
    import evalstats as ES
    return ES.hourly_coverage_tests(Ls, Us, y, V & (kind != NAN), alpha)
