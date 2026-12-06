"""昨日失误族 lag1（v9.35 R127a）的单元测试：合成数据，不需要缓存或面板。
在项目根目录：python -m pytest tests/test_lagmiss.py -q

R130 要求至少检查四点：(1) γ_lag = 0 时与 T20.hour_only 逐元素一致；(2) g 只依赖第 t−1 天及以前；
(3) 暖启动重放中 g 的生成与正式期相同；(4) 两侧的组成员各自由该侧的失误决定，系数各自更新。
另检查更新公式与机制方向。
"""

import numpy as np
import pytest

import exp1 as E1
from posthoc import lagmiss as LM
from posthoc import t20_hour_only as T20
from posthoc import t23_temporal_effect as T23

PRM = {"gamma_hour": 0.1, "gamma_group": 0.02, "window": 182}
START = 200
LVL = 0.05


def synth(n=700, seed=0, phi=0.9, bias_sd=1.2):
    """日级偏差为 AR(1)、24 个小时共享；基础分位不知道偏差，因此失误会跨日持续。"""
    rng = np.random.default_rng(seed)
    b = np.zeros(n)
    for t in range(1, n):
        b[t] = phi * b[t - 1] + np.sqrt(1 - phi ** 2) * bias_sd * rng.standard_normal()
    med = 50 + 5 * np.sin(np.arange(24) / 24 * 2 * np.pi)[None, :] + np.zeros((n, 1))
    y = med + b[:, None] + rng.standard_normal((n, 24))
    exists = np.ones((n, 24), bool)
    exists[150, 2] = exists[400, 2] = False            # 两个不存在的时段（如春季夏令时）
    G = {k: np.zeros((n, 24), bool) for k in E1.CAL_AXES}
    G["全样本"] = np.ones((n, 24), bool)
    return {"lo": med - 1.645, "hi": med + 1.645, "med": med, "y": y, "eps": 0.01,
            "exists": exists, "G": G, "horizon": n}


def _score(D):
    return E1.make_score(D, "scaled", E1.MAIN)


def _run(D, gl=0.2, gh=0.1):
    sc = _score(D)
    C_lo, C_hi, info = LM.eng_hour_lag1(sc.S_lo, sc.S_hi, sc.exists, START, gh, gl, PRM["window"], LVL)
    return sc, C_lo, C_hi, info


# ------------------------------------------------------------------ (1) γ_lag = 0 的复现
@pytest.mark.parametrize("gh", [0.02, 0.1, 0.5])
def test_gamma_lag_zero_equals_hour_only(gh):
    D = synth()
    L1, U1, _ = LM.hour_lag1(D, PRM, START, gamma_hour=gh, gamma_lag=0.0)
    L2, U2, _ = T20.hour_only(D, PRM, START, gamma_hour=gh)
    assert np.array_equal(L1, L2, equal_nan=True) and np.array_equal(U1, U2, equal_nan=True)


def test_gamma_lag_required():
    with pytest.raises(ValueError):
        LM.hour_lag1(synth(), PRM, START)


# ------------------------------------------------------------------ (2) 不前视
def test_no_lookahead():
    D = synth()
    L1, U1, _ = LM.hour_lag1(D, PRM, START, gamma_lag=0.2)
    t0 = 450
    rng = np.random.default_rng(1)
    y2 = D["y"].copy()
    y2[t0:] += 20 * rng.standard_normal(y2[t0:].shape)
    L2, U2, _ = LM.hour_lag1(dict(D, y=y2), PRM, START, gamma_lag=0.2)
    # 第 t0 天及以前的区间只用到第 t0−1 天及以前的价格，必须不变
    assert np.array_equal(L1[:t0 + 1], L2[:t0 + 1], equal_nan=True)
    assert np.array_equal(U1[:t0 + 1], U2[:t0 + 1], equal_nan=True)
    assert not np.array_equal(L1[t0 + 1:], L2[t0 + 1:], equal_nan=True)


# ------------------------------------------------------------------ (3) 成员规则在暖启动与正式期相同
def test_membership_rule_warmup_and_test_period():
    D = synth()
    sc, _, _, info = _run(D)
    a0 = info["a0"]
    assert a0 == START - PRM["window"]
    for k, S in (("lo", sc.S_lo), ("hi", sc.S_hi)):
        g, tau = info[f"g_{k}"], info[f"tau_{k}"]
        ok = D["exists"] & np.isfinite(S)
        assert not g[a0].any()                                     # 重放第一天 g = 0
        prev_miss = ok[a0:-1] & (S[a0:-1] > tau[a0:-1])
        assert np.array_equal(g[a0 + 1:], prev_miss)               # 暖启动与正式期同一规则
        assert g[a0 + 1:START].any() and g[START:].any()           # 两段都确有成员


# ------------------------------------------------------------------ (4) 两侧各自的成员与系数；更新公式
def test_published_threshold_and_theta_updates():
    D = synth()
    sc, C_lo, C_hi, info = _run(D)
    ex = sc.exists
    for C, tau in ((C_lo, info["tau_lo"]), (C_hi, info["tau_hi"])):
        assert np.array_equal(C[START:][ex[START:]], tau[START:][ex[START:]])   # 发布阈值即所用阈值
        assert np.isnan(C[:START]).all()
    th = info["theta"]
    S = {"lo": sc.S_lo, "hi": sc.S_hi}
    col = {("lo", "same"): 0, ("lo", "opp"): 1, ("hi", "same"): 2, ("hi", "opp"): 3}
    opp = {"lo": "hi", "hi": "lo"}
    for k in ("lo", "hi"):
        ok = ex & np.isfinite(S[k])
        tau, gs, go = info[f"tau_{k}"], info[f"g_{k}"], info[f"g_{opp[k]}"]
        for t in range(START, S[k].shape[0] - 1):
            # 发布阈值 = 小时项 + 同侧项 + 异侧项
            e = np.where(ok[t], (S[k][t] > tau[t]).astype(float) - LVL, 0.0)
            assert th[t + 1, col[k, "same"]] == pytest.approx(th[t, col[k, "same"]] + 0.2 * e[gs[t]].sum(), abs=1e-12)
            assert th[t + 1, col[k, "opp"]] == pytest.approx(th[t, col[k, "opp"]] + 0.2 * e[go[t]].sum(), abs=1e-12)


def test_side_membership_is_side_specific():
    D = synth()
    sc, _, _, info = _run(D)
    ok = D["exists"]
    miss_lo = ok & (sc.S_lo > info["tau_lo"])
    miss_hi = ok & (sc.S_hi > info["tau_hi"])
    t = slice(START + 1, None)
    assert np.array_equal(info["g_lo"][t], miss_lo[START:-1])
    assert np.array_equal(info["g_hi"][t], miss_hi[START:-1])
    assert not np.array_equal(info["g_lo"][t], info["g_hi"][t])


# ------------------------------------------------------------------ 机制方向（合成数据上的健全性检查，不是假设检验）
def _delta(L, U, D, s):
    miss, ok = T23.miss_matrix(L[s:], U[s:], D["y"][s:], D["exists"][s:])
    return T23.clustering(T23.transitions(miss, ok))


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_lag_terms_restore_coverage_after_a_miss(seed):
    """机制健全性：失误之后的下一天，两侧各自的漏覆盖回到 α/2 附近，p11 回到 α 附近，Δ 明显下降。

    不要求 Δ ≈ 0：小时项步长慢时，有限样本里总体漏覆盖率（从而 p01）可能高于 α，Δ 会因此为负
    （例如 seed 1 在 900 天时 p01 = 15%，3000 天时回到 11%）。这一点在论文中按 p01、p11 分开报告。
    """
    D = synth(n=900, seed=seed)
    Lh, Uh, _ = T20.hour_only(D, PRM, START, gamma_hour=0.02)
    Ll, Ul, info = LM.hour_lag1(D, PRM, START, gamma_hour=0.02, gamma_lag=0.2)
    s = START + 100
    dh, _, p11h = _delta(Lh, Uh, D, s)
    dl, _, p11l = _delta(Ll, Ul, D, s)
    assert dh > 0.10 and dl < dh - 0.08                 # 慢步长下失误明显持续；两项加入后明显下降
    assert abs(p11l - 0.10) < 0.02 < abs(p11h - 0.10)   # 失误之后一天的漏覆盖回到名义水平附近
    y = D["y"][s:]
    for g in (info["g_lo"][s:], info["g_hi"][s:]):      # 每个组内两侧各自约为 α/2（Eq. 8）
        assert abs((y < Ll[s:])[g].mean() - LVL) < 0.015
        assert abs((y > Ul[s:])[g].mean() - LVL) < 0.015
    th = info["theta"][s:]
    assert np.nanmean(th[:, 0]) > 0 and np.nanmean(th[:, 2]) > 0   # 同侧失误后该侧加宽
    assert np.nanmean(th[:, 1]) < 0 and np.nanmean(th[:, 3]) < 0   # 异侧失误后该侧收窄（偏差持续）


def test_initialisation_error_like_pooled():
    D = synth()
    sc = _score(D)
    S = sc.S_lo.copy()
    S[:START] = np.nan
    with pytest.raises(ValueError):
        LM.eng_hour_lag1(S, sc.S_hi, sc.exists, START, 0.1, 0.2, 182, LVL)
