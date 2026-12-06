"""posthoc 包的单元测试（合成数据，不需要缓存或面板）。在项目根目录：python -m pytest tests/test_posthoc.py -q"""

import numpy as np
import pytest

import calib as K
from posthoc import sets as ST
from posthoc import t06_battery as BT
from posthoc import t12_mvp as MV
from posthoc import t13_descriptive as DS
from posthoc import t14_trajectory as TR


# ------------------------------------------------------------------ 集合解释（R74、R75）
def test_as_sets_classification():
    L = np.array([0.0, -np.inf, 5.0, np.nan, np.inf, -np.inf])
    U = np.array([1.0, np.inf, 4.0, 1.0, np.inf, -np.inf])
    Ls, Us, k = ST.as_sets(L, U)
    assert list(k) == [ST.FIN, ST.UNB, ST.EMPTY, ST.NAN, ST.EMPTY, ST.EMPTY]
    y = np.array([0.5, 3.0, 4.5, 0.0, 1.0, 1.0])
    assert list(ST.covered(Ls, Us, y)) == [True, True, False, False, False, False]


def test_one_sided_unbounded_membership():
    Ls, Us, k = ST.as_sets(np.array([-np.inf, 1.0]), np.array([0.0, np.inf]))
    assert list(k) == [ST.UNB, ST.UNB]
    assert list(ST.covered(Ls, Us, np.array([1.0, 0.0]))) == [False, False]


def test_anchor90_nesting_and_90_untouched():
    rng = np.random.default_rng(0)
    n = 5000
    c = rng.normal(size=n)
    L90, U90 = c - 1.6, c + 1.6
    L80, U80 = c - 1.3 + rng.normal(0, .4, n), c + 1.3 + rng.normal(0, .4, n)
    L95, U95 = c - 2.0 + rng.normal(0, .4, n), c + 2.0 + rng.normal(0, .4, n)
    L95[:5], U95[:5] = 3.0, 1.0                                # 空集
    L80[5:10], U80[5:10] = 2.0, 1.0
    s80, s90, s95 = ST.anchor90(ST.as_sets(L80, U80), ST.as_sets(L90, U90), ST.as_sets(L95, U95))
    assert np.array_equal(s90[0], L90) and np.array_equal(s90[1], U90)
    assert ST.contains(s90[0], s90[1], s80[0], s80[1]).all()
    assert ST.contains(s95[0], s95[1], s90[0], s90[1]).all()
    assert (s95[2][:5] == ST.FIN).all() and np.allclose(s95[0][:5], L90[:5])   # 空集与 C90 的包络 = C90
    assert (s80[2][5:10] == ST.EMPTY).all()


def test_anchor90_rejects_nan():
    a = ST.as_sets(np.array([0.0]), np.array([1.0]))
    b = ST.as_sets(np.array([np.nan]), np.array([1.0]))
    with pytest.raises(ValueError):
        ST.anchor90(a, a, b)


def test_evaluate_full_state_semantics():
    y = np.zeros((4, 24))
    V = np.ones_like(y, bool)
    L, U = -np.ones_like(y), np.ones_like(y)
    s, _ = ST.evaluate(*ST.as_sets(L, U), y, V, 0.1)
    assert s["full_state"] == "finite" and s["picp"] == 1.0 and s["full_is"] == pytest.approx(2.0)
    L2 = L.copy(); L2[0, 0] = 5.0                              # 一个空集
    s, _ = ST.evaluate(*ST.as_sets(L2, U), y, V, 0.1)
    assert s["full_state"] == "undefined" and np.isnan(s["full_is"]) and s["n_empty"] == 1
    assert s["picp"] == pytest.approx(1 - 1 / 96)
    assert s["full_mpiw"] == pytest.approx((95 * 2 + 0) / 96)
    L3 = L.copy(); L3[0, 0] = -np.inf
    s, _ = ST.evaluate(*ST.as_sets(L3, U), y, V, 0.1)
    assert s["full_state"] == "+inf" and np.isinf(s["full_is"]) and s["is_finite"] == pytest.approx(2.0)


def test_tail_partition_sums_to_one():
    rng = np.random.default_rng(1)
    y = rng.normal(size=(50, 24))
    L, U = rng.normal(-1, 1, (50, 24)), rng.normal(1, 1, (50, 24))
    s, _ = ST.evaluate(*ST.as_sets(L, U), y, np.ones_like(y, bool), 0.1)
    assert s["picp"] + s["miss_below"] + s["miss_above"] + s["empty_rate"] == pytest.approx(1.0)


# ------------------------------------------------------------------ 电池接口（R68 (e)）
def _day(price):
    return ST.as_sets(price.copy(), price.copy())


def test_battery_fixed_soc_and_rules():
    p = np.r_[np.full(12, 20.0), np.full(12, 120.0)]
    ex = np.ones(24, bool)
    Ls, Us, k = _day(p)
    pc, pd_, info = BT.optimize_day(Ls, Us, k, ex, 10.0, fixed_soc=True)
    assert abs(info["soc_start"] - 1) < 1e-6 and abs(info["soc_end"] - 1) < 1e-6
    assert not ((pc > 1e-6) & (pd_ > 1e-6)).any()
    L2, U2 = p.copy(), p.copy()
    L2[12:] = -np.inf                                          # 下界无界：禁止放电
    Ls, Us, k = ST.as_sets(L2, U2)
    pc, pd_, info = BT.optimize_day(Ls, Us, k, ex, 10.0)
    assert np.allclose(pd_[12:], 0) and info["no_discharge_slots"] == 12
    L3, U3 = p.copy(), p.copy()
    L3[:12], U3[:12] = 50.0, 10.0                              # 空集：不交易
    Ls, Us, k = ST.as_sets(L3, U3)
    pc, pd_, info = BT.optimize_day(Ls, Us, k, ex, 10.0)
    assert np.allclose(pc[:12], 0) and np.allclose(pd_[:12], 0) and info["empty_slots"] == 12
    Ls, Us, k = ST.as_sets(np.r_[np.nan, p[1:]], p)
    with pytest.raises(ValueError):
        BT.optimize_day(Ls, Us, k, ex, 10.0)


def test_battery_free_soc_matches_original_milp():
    import battery as B
    rng = np.random.default_rng(2)
    for _ in range(5):
        lo = rng.normal(60, 30, 24)
        hi = lo + rng.uniform(0, 30, 24)
        ex = np.ones(24, bool)
        ex[2] = False
        Ls, Us, k = ST.as_sets(lo, hi)
        pc1, pd1, _ = BT.optimize_day(Ls, Us, k, ex, 10.0, fixed_soc=False)
        pc0, pd0 = B.optimize_day_milp(lo, hi, ex, 10.0)
        f = lambda pc, pd_: (np.where(ex, lo, 0) - 10) @ pd_ - (np.where(ex, hi, 0) + 10) @ pc   # noqa: E731
        assert f(pc1, pd1) == pytest.approx(f(pc0, pd0), rel=1e-6, abs=1e-6)


# ------------------------------------------------------------------ MVP 副本（R84）
def _scores(T=260, seed=3, scale=1.0):
    rng = np.random.default_rng(seed)
    S = rng.standard_t(4, size=(T, 24)) * scale
    ex = np.ones((T, 24), bool)
    G = {"g1": rng.random((T, 24)) < 0.3}
    return S, ex, G


@pytest.mark.parametrize("mode", ["pooled", "hourly"])
def test_mvp_copy_matches_calib(mode):
    S, ex, G = _scores()
    kw = dict(n_buckets=20, eta_mult=1.0, mode=mode, window=60, seed=0)
    C0, i0 = K.eng_mvp(S, ex, 120, G, 0.05, **kw)
    C1, i1 = MV.eng_mvp(S, ex, 120, G, 0.05, fix=False, **kw)
    assert np.array_equal(C0, C1, equal_nan=True)
    assert i1["top"]["eval"] == i0["top_capped"]


def test_mvp_fix_changes_only_when_capped():
    S, ex, G = _scores(scale=1e4)                             # 极大分数迫使顶格
    kw = dict(n_buckets=10, eta_mult=1.0, mode="pooled", window=60, seed=0)
    C0, i0 = MV.eng_mvp(S, ex, 120, G, 0.05, fix=False, **kw)
    C1, i1 = MV.eng_mvp(S, ex, 120, G, 0.05, fix=True, **kw)
    assert i0["top"]["warmup"] + i0["top"]["eval"] > 0
    assert not np.array_equal(C0, C1, equal_nan=True)
    S2, ex2, G2 = _scores(scale=0.1)
    D0, j0 = MV.eng_mvp(S2, ex2, 120, G2, 0.05, fix=False, **kw)
    D1, _ = MV.eng_mvp(S2, ex2, 120, G2, 0.05, fix=True, **kw)
    if j0["top"]["warmup"] + j0["top"]["eval"] == 0:
        assert np.array_equal(D0, D1, equal_nan=True)


# ------------------------------------------------------------------ 系数轨迹与恒等式（R76）
def test_mgoqt_logged_matches_and_identity_holds():
    S, ex, G = _scores(T=400, seed=5)
    S[7, 3] = np.nan
    ex[9, 2] = False
    rows, _ = TR.check(S, ex, 150, 250, 400, G, 0.1, 0.02, 120, 0.05)
    assert max(abs(r["residual"]) for r in rows) < 1e-8


# ------------------------------------------------------------------ 滚动覆盖
def test_rolling_alignment_and_skip():
    T = 120
    cov = np.ones((T, 24), bool)
    cov[100:] = False
    gm = np.ones((T, 24), bool)
    gm[:20, :] = False
    gm[:20, 0] = True                                         # 前 20 天每天只有 1 个样本
    st, c = DS.rolling(cov, gm, 30, 0.8)
    assert len(c) == T - 30 + 1
    assert st["n_skipped"] == 0                               # 30 天窗口内样本 ≥ 30
    assert c[0] == 1.0 and c[-1] == pytest.approx(1 / 3)          # 最后一个窗口：90–99 日命中，100–119 日未命中


# ------------------------------------------------------------------ v9.20 R95–R97
def test_holm_matches_definition():
    from posthoc.t16_holm import holm
    p = np.array([0.001, 0.04, 0.03, 0.2, np.nan, 0.012])
    rej = holm(p)                       # m = 5：0.001 ≤ .01 拒；0.012 ≤ .0125 拒；0.03 > .0167 停
    assert list(rej) == [True, False, False, False, False, True]
    assert holm(np.full(24, 0.5)).sum() == 0


def test_block_ci_uses_exp1_bootstrap():
    import exp1 as E1
    from posthoc.t17_battery_test import block_ci
    d = np.random.default_rng(0).normal(1.0, 5.0, 400)
    lo, hi = block_ci(d, 200)
    means = [d[b].mean() for b in E1.boot_sets(400, 200, 7, 0)]
    assert lo == pytest.approx(np.percentile(means, 2.5)) and hi == pytest.approx(np.percentile(means, 97.5))


def test_extreme_day_selection():
    from posthoc.t18_figures import select_extreme_days
    y = np.zeros((10, 24))
    y[3, 5], y[7, 1], y[2, 2] = 500, 400, 300
    y[4, 0], y[8, 0], y[1, 0] = -200, -100, -50
    V = np.ones_like(y, bool)
    V[9] = False
    y[9] = 9999                                          # 不存在的时段不参与
    sel = select_extreme_days(y, V, None)
    assert [s[0] for s in sel] == [3, 7, 2, 4, 8, 1]


# ------------------------------------------------------------------ v9.21 R102
def test_ddnn_extreme_finder_and_metrics():
    from posthoc.t19_ddnn_diag import find_extremes, metrics
    y = np.zeros((3, 24))
    med = np.zeros((3, 24))
    med[1, 5], med[2, 7] = 800.0, -499.0
    med[0, 0] = np.nan
    V = np.ones_like(y, bool)
    V[1, 6] = False
    med[1, 6] = 5000.0                                  # 不存在的时段不计
    bad = find_extremes(y, med, V)
    assert bad.sum() == 1 and bad[1, 5]
    A = {"y": y, "lo": med - 10, "med": med, "hi": med + 10}
    m = metrics(A, V & np.isfinite(med) & ~bad)
    assert m["mae"] == pytest.approx(499 / m["n"]) and m["raw90_picp"] < 1
