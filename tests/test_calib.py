"""
tests/test_calib.py — 实验 1 校准基线的不变量测试（合成数据，不需要面板）

    python tests/test_calib.py
    python tests/test_calib.py --self-check
"""
import argparse
import os
import sys
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import calib as K   # noqa: E402

T, START = 400, 200


def _data(seed=0, shift_at=None):
    rng = np.random.default_rng(seed)
    y = rng.normal(50, 10, size=(T, 24))
    if shift_at is not None:
        y[shift_at:] = 50 + (y[shift_at:] - 50) * 2.0          # 波动翻倍
    lo = np.full((T, 24), 50 - 1.645 * 8.0)                    # 故意偏窄的基础区间
    hi = np.full((T, 24), 50 + 1.645 * 8.0)
    exists = np.ones((T, 24), bool)
    exists[250, 2] = False                                     # 一个不存在的槽
    y[250, 2] = np.nan
    return lo, hi, y, exists


def _cov(L, U, y, a, e):
    m = np.isfinite(L[a:e]) & np.isfinite(y[a:e])
    return ((L[a:e] <= y[a:e]) & (y[a:e] <= U[a:e]))[m].mean()


def test_rolling_cqr_no_lookahead():
    lo, hi, y, ex = _data()
    t = 300
    L0, U0, _ = K.rolling_cqr(lo, hi, y, ex, start=START, window=90)
    y2 = y.copy()
    y2[t:] += 500
    L1, U1, _ = K.rolling_cqr(lo, hi, y2, ex, start=START, window=90)
    assert np.isfinite(L0[t]).all(), "被检查的那天没有区间"
    assert np.allclose(L0[t], L1[t]) and np.allclose(U0[t], U1[t]), "第 t 天的区间用到了第 t 天的价格"
    assert not np.allclose(L0[t + 1], L1[t + 1]), "反事实没有影响之后的日子——窗口可能没在滚动"


def test_aci_no_lookahead():
    lo, hi, y, ex = _data()
    t = 300
    L0, U0, _ = K.aci(lo, hi, y, ex, start=START, gamma=0.05, window=90)
    y2 = y.copy()
    y2[t:] += 500
    L1, U1, _ = K.aci(lo, hi, y2, ex, start=START, gamma=0.05, window=90)
    assert np.isfinite(L0[t]).all(), "被检查的那天没有区间"
    assert np.allclose(L0[t], L1[t]) and np.allclose(U0[t], U1[t]), "ACI 在第 t 天用到了第 t 天的结果"


def test_aci_gamma_zero_equals_rolling_cqr():
    lo, hi, y, ex = _data()
    La, Ua, _ = K.aci(lo, hi, y, ex, start=START, gamma=0.0, window=90)
    Lr, Ur, _ = K.rolling_cqr(lo, hi, y, ex, start=START, window=90)
    m = ex & np.isfinite(Lr)
    assert m[START:].sum() > 1000, "可比较的槽太少"
    assert np.allclose(La[m], Lr[m]) and np.allclose(Ua[m], Ur[m]), "γ=0 的 ACI 应退化为滚动 CQR"


def test_conformal_repairs_marginal_coverage_iid():
    lo, hi, y, ex = _data(seed=1)
    raw = _cov(lo, hi, y, START, T)
    L, U, _ = K.rolling_cqr(lo, hi, y, ex, start=START, window=182)
    c = _cov(L, U, y, START, T)
    assert raw < 0.86, f"基础区间应偏窄，实际覆盖 {raw:.3f}"
    assert 0.88 <= c <= 0.925, f"i.i.d. 下滚动 CQR 覆盖应接近 90%，实际 {c:.3f}"


def test_aci_adapts_after_shift_better_than_rolling():
    lo, hi, y, ex = _data(seed=2, shift_at=260)
    a, e = 270, T
    Lr, Ur, _ = K.rolling_cqr(lo, hi, y, ex, start=START, window=182)
    La, Ua, _ = K.aci(lo, hi, y, ex, start=START, gamma=0.05, window=182)
    cr, ca = _cov(Lr, Ur, y, a, e), _cov(La, Ua, y, a, e)
    assert ca > cr + 0.02, f"突变后 ACI 应比滚动 CQR 恢复得快：ACI {ca:.3f} vs 滚动 {cr:.3f}"
    assert abs(ca - 0.9) < 0.04, f"ACI 突变后覆盖 {ca:.3f} 离 90% 太远"


def test_split_cqr_uses_only_pre_eval_scores_and_is_constant():
    lo, hi, y, ex = _data()
    L0, U0, i0 = K.split_cqr(lo, hi, y, ex, eval_start=START, window=150)
    y2 = y.copy()
    y2[START:] += 500
    _, _, i1 = K.split_cqr(lo, hi, y2, ex, eval_start=START, window=150)
    assert i0["n_cal"] == 150 * 24, f"校准集应含 150×24 个分数，实际 {i0['n_cal']}"
    assert i0["Q"] == i1["Q"], "split CQR 的 Q 用到了评估起点之后的数据"
    assert np.isnan(L0[:START]).all(), "评估起点之前不应输出区间"
    e = ex[START:]
    assert np.allclose((U0 - hi)[START:][e], i0["Q"]), "split CQR 的修正量应恒定"


def test_conformal_q_finite_sample_rule():
    s = np.arange(1, 10, dtype=float)          # n=9, k=ceil(10*0.9)=9
    assert K.conformal_q(s) == 9.0
    assert K.conformal_q(np.arange(1, 9, dtype=float)) == np.inf, "n=8 时 k=9>n 应为 +inf"


def _skewed(seed=3):
    """下尾厚、上尾薄：模拟低残余负荷时段的价格塌陷。"""
    rng = np.random.default_rng(seed)
    y = 50 + rng.normal(0, 6, size=(T, 24)) - rng.exponential(12, size=(T, 24)) * (rng.random((T, 24)) < 0.25)
    lo = np.full((T, 24), 50 - 1.645 * 8.0)
    hi = np.full((T, 24), 50 + 1.645 * 8.0)
    return lo, hi, y, np.ones((T, 24), bool)


def test_asym_no_lookahead():
    lo, hi, y, ex = _data()
    t = 300
    for fn, kw in ((K.rolling_cqr_asym, {}), (K.aci_asym, {"gamma": 0.05})):
        L0, U0, _ = fn(lo, hi, y, ex, start=START, window=90, **kw)
        y2 = y.copy()
        y2[t:] -= 500
        L1, U1, _ = fn(lo, hi, y2, ex, start=START, window=90, **kw)
        assert np.isfinite(L0[t]).all(), "被检查的那天没有区间"
        assert np.allclose(L0[t], L1[t]) and np.allclose(U0[t], U1[t]), f"{fn.__name__} 用到了当天结果"


def test_aci_asym_gamma_zero_equals_rolling_asym():
    lo, hi, y, ex = _data()
    La, Ua, _ = K.aci_asym(lo, hi, y, ex, start=START, gamma=0.0, window=90)
    Lr, Ur, _ = K.rolling_cqr_asym(lo, hi, y, ex, start=START, window=90)
    m = ex & np.isfinite(Lr)
    assert m[START:].sum() > 1000
    assert np.allclose(La[m], Lr[m]) and np.allclose(Ua[m], Ur[m]), "γ=0 的非对称 ACI 应退化为非对称滚动 CQR"


def test_asym_balances_the_two_tails():
    lo, hi, y, ex = _skewed()
    Ls, Us, _ = K.rolling_cqr(lo, hi, y, ex, start=START, window=182)
    La, Ua, _ = K.rolling_cqr_asym(lo, hi, y, ex, start=START, window=182)
    sl = slice(START, T)
    below_s, above_s = (y[sl] < Ls[sl]).mean(), (y[sl] > Us[sl]).mean()
    below_a, above_a = (y[sl] < La[sl]).mean(), (y[sl] > Ua[sl]).mean()
    assert below_s - above_s > 0.03, f"对称分数在偏斜数据上应两侧失衡：下 {below_s:.3f} 上 {above_s:.3f}"
    assert abs(below_a - 0.05) < 0.015 and abs(above_a - 0.05) < 0.015, \
        f"非对称 CQR 两侧漏覆盖应各约 5%：下 {below_a:.3f} 上 {above_a:.3f}"


def test_aci_asym_tracks_each_tail_after_shift():
    """下尾在第 260 天后突然变厚：非对称 ACI 应把下侧漏覆盖拉回约 5%，且不牵连上侧。"""
    rng = np.random.default_rng(4)
    y = 50 + rng.normal(0, 6, size=(T, 24))
    crash = (rng.random((T, 24)) < 0.3) & (np.arange(T)[:, None] >= 260)
    y = y - rng.exponential(15, size=(T, 24)) * crash
    lo = np.full((T, 24), 40.0)
    hi = np.full((T, 24), 60.0)
    ex = np.ones((T, 24), bool)
    a, e = 290, T
    Lr, Ur, _ = K.rolling_cqr_asym(lo, hi, y, ex, start=START, window=182)
    La, Ua, _ = K.aci_asym(lo, hi, y, ex, start=START, gamma=0.05, window=182)
    br, ba = (y[a:e] < Lr[a:e]).mean(), (y[a:e] < La[a:e]).mean()
    ua = (y[a:e] > Ua[a:e]).mean()
    assert ba < br - 0.02, f"突变后非对称 ACI 下侧应比滚动版恢复得快：ACI {ba:.3f} vs 滚动 {br:.3f}"
    assert abs(ba - 0.05) < 0.025, f"非对称 ACI 下侧漏覆盖 {ba:.3f} 离 5% 太远"
    assert abs(ua - 0.05) < 0.025, f"非对称 ACI 上侧漏覆盖 {ua:.3f} 被下侧牵连"


def _grouped(seed=5):
    """30% 的时段属于「低残余负荷」状态，该状态下下尾显著更厚；状态在闸门前已知。"""
    rng = np.random.default_rng(seed)
    g = rng.random((T, 24)) < 0.3
    y = 50 + rng.normal(0, 6, size=(T, 24)) - rng.exponential(14, size=(T, 24)) * g * (rng.random((T, 24)) < 0.5)
    lo = np.full((T, 24), 40.0)
    hi = np.full((T, 24), 60.0)
    other = rng.random((T, 24)) < 0.25                      # 一个无关的重叠组
    return lo, hi, y, np.ones((T, 24), bool), {"低残余负荷": g, "其他": other}


def _below(L, y, m):
    return (y[START:] < L[START:])[m[START:] & np.isfinite(L[START:])].mean()


def test_group_methods_no_lookahead():
    lo, hi, y, ex, G = _grouped()
    part = G["低残余负荷"].astype(int)
    t = 300
    runs = [(K.mondrian_asym, {"part": part}), (K.shrink_asym, {"groups": G}),
            (K.mgoqt_asym, {"groups": G, "gamma": 0.05})]
    for fn, kw in runs:
        L0, U0, _ = fn(lo, hi, y, ex, start=START, window=90, **kw)
        y2 = y.copy()
        y2[t:] -= 500
        L1, U1, _ = fn(lo, hi, y2, ex, start=START, window=90, **kw)
        assert np.isfinite(L0[t]).all(), f"{fn.__name__} 被检查的那天没有区间"
        assert np.allclose(L0[t], L1[t]) and np.allclose(U0[t], U1[t]), f"{fn.__name__} 用到了当天结果"


def test_group_methods_degenerate_to_rolling_asym():
    lo, hi, y, ex, G = _grouped()
    Lr, Ur, _ = K.rolling_cqr_asym(lo, hi, y, ex, start=START, window=90)
    Lm, Um, _ = K.mondrian_asym(lo, hi, y, ex, start=START, window=90,
                                part=np.zeros((T, 24), int))
    Ls, Us, _ = K.shrink_asym(lo, hi, y, ex, start=START, window=90, groups=G, kappa=1e12)
    m = np.isfinite(Lr)
    assert m[START:].sum() > 1000
    assert np.allclose(Lm[m], Lr[m]) and np.allclose(Um[m], Ur[m]), "单一类别的 Mondrian 应等于非对称滚动 CQR"
    assert np.allclose(Ls[m], Lr[m], atol=1e-6), "κ→∞ 的收缩应等于非对称滚动 CQR"


def test_group_methods_repair_the_heavy_tail_group():
    lo, hi, y, ex, G = _grouped()
    g = G["低残余负荷"]
    La, _, _ = K.aci_asym(lo, hi, y, ex, start=START, gamma=0.005, window=182)
    Lm, _, _ = K.mondrian_asym(lo, hi, y, ex, start=START, window=182, part=g.astype(int))
    Lo, _, _ = K.mgoqt_asym(lo, hi, y, ex, start=START, groups=G, gamma=0.2, window=182)
    ba, bm = _below(La, y, g), _below(Lm, y, g)
    assert ba > 0.08, f"逐小时 ACI 在重尾组的下侧漏覆盖应明显超过 5%，实际 {ba:.3f}"
    assert abs(bm - 0.05) < 0.03, f"Mondrian 在重尾组下侧漏覆盖 {bm:.3f} 离 5% 太远"
    # MG-OQT 是逐日梯度跟踪，每小时每组每天至多一次更新，收敛有过渡期；只看后 100 天
    late = np.zeros((T, 24), bool)
    late[300:] = True
    bo = _below(Lo, y, g & late)
    bo_out = _below(Lo, y, ~g & late)
    assert bo < ba - 0.02 and abs(bo - 0.05) < 0.035, \
        f"MG-OQT 在重尾组下侧漏覆盖 {bo:.3f}（ACI {ba:.3f}）没有被拉回 5% 附近"
    assert abs(bo_out - 0.05) < 0.035, f"MG-OQT 修重尾组时把组外弄坏了：{bo_out:.3f}"


def test_post_hoc_groups_rejected():
    lo, hi, y, ex, G = _grouped()
    for fn in (K.shrink_asym, K.mgoqt_asym):
        try:
            fn(lo, hi, y, ex, start=START, groups={"[G_E] 实际负价": G["其他"]})
        except ValueError:
            continue
        raise AssertionError(f"{fn.__name__} 接受了事后组 G_E")


def _grouped_hourly(seed=6):
    """在 _grouped 的基础上，各小时噪声尺度不同且在第 260 天后整体放大：
    需要同时校准「小时」和「状态」，并跟踪漂移。"""
    lo, hi, y, ex, G = _grouped(seed)
    scale = 1 + 0.8 * np.sin(np.arange(24) / 24 * 2 * np.pi) ** 2
    rng = np.random.default_rng(seed + 100)
    # 第 260 天后，只有前 12 个小时的波动翻倍：各小时系数必须各自移动
    drift = np.where((np.arange(T)[:, None] >= 260) & (np.arange(24)[None, :] < 12), 2.0, 1.0)
    y = y + rng.normal(0, 4, size=(T, 24)) * scale[None, :] * drift
    return lo, hi, y, ex, G


def test_pooled_mgoqt_no_lookahead():
    lo, hi, y, ex, G = _grouped_hourly()
    t = 300
    L0, U0, _ = K.mgoqt_pooled_asym(lo, hi, y, ex, start=START, groups=G, gamma=0.02)
    y2 = y.copy()
    y2[t:] -= 500
    L1, U1, _ = K.mgoqt_pooled_asym(lo, hi, y2, ex, start=START, groups=G, gamma=0.02)
    assert np.isfinite(L0[t]).all()
    assert np.allclose(L0[t], L1[t]) and np.allclose(U0[t], U1[t]), "同池 MG-OQT 用到了当天结果"
    assert not np.allclose(L0[t + 1], L1[t + 1]), "反事实没有影响次日——状态可能没有更新"


def test_pooled_mgoqt_calibrates_hours_and_states_jointly():
    lo, hi, y, ex, G = _grouped_hourly()
    g = G["低残余负荷"]
    L, U, _ = K.mgoqt_pooled_asym(lo, hi, y, ex, start=START, groups=G, gamma=0.1)
    La, Ua, _ = K.aci_asym(lo, hi, y, ex, start=START, gamma=0.005, window=182)
    a = 300
    cov = (L[a:] <= y[a:]) & (y[a:] <= U[a:])
    below_g = (y[a:] < L[a:])[g[a:]].mean()
    below_ga = (y[a:] < La[a:])[g[a:]].mean()
    hour_dev = np.mean([abs(cov[:, h].mean() - 0.9) for h in range(24)])
    assert below_ga > 0.08, f"对照：逐小时 ACI 在重尾组下侧漏覆盖应明显超标，实际 {below_ga:.3f}"
    assert abs(below_g - 0.05) < 0.03, f"同池 MG-OQT 重尾组下侧漏覆盖 {below_g:.3f} 离 5% 太远"
    assert hour_dev < 0.04, f"同池 MG-OQT 逐小时平均覆盖偏差 {hour_dev:.3f} 过大"
    assert abs(cov.mean() - 0.9) < 0.03, f"同池 MG-OQT 整体覆盖 {cov.mean():.3f}"


def test_pooled_dual_step_sizes():
    lo, hi, y, ex, G = _grouped_hourly()
    L1, U1, _ = K.mgoqt_pooled_asym(lo, hi, y, ex, start=START, groups=G, gamma=0.02)
    L2, U2, _ = K.mgoqt_pooled_asym(lo, hi, y, ex, start=START, groups=G, gamma=0.5,
                                    gamma_hour=0.02, gamma_group=0.02)
    m = np.isfinite(L1)
    assert np.allclose(L1[m], L2[m]) and np.allclose(U1[m], U2[m]), "两个步长相等时应与单步长版本完全相同"
    # 小时步长放大、组步长保持小：逐小时覆盖应明显改善，重尾组不应变差
    L3, U3, _ = K.mgoqt_pooled_asym(lo, hi, y, ex, start=START, groups=G,
                                    gamma_hour=0.2, gamma_group=0.02)
    a, g = 300, G["低残余负荷"]

    def hour_dev(L, U):
        cov = (L[a:] <= y[a:]) & (y[a:] <= U[a:])
        return np.mean([abs(cov[:, h].mean() - 0.9) for h in range(24)])
    d1, d3 = hour_dev(L1, U1), hour_dev(L3, U3)
    assert d3 < d1 - 0.01, f"放大小时步长后逐小时偏差应下降：{d1:.3f} → {d3:.3f}"
    b3 = (y[a:] < L3[a:])[g[a:]].mean()
    assert abs(b3 - 0.05) < 0.03, f"解耦步长后重尾组下侧漏覆盖 {b3:.3f} 离 5% 太远"


# ================================================================ 统一分数（v9 0.2）与 MVP（v9 R9）
def _scaled(lo, hi, y, ex, eps=0.1):
    return K.Score("scaled", lo, hi, y, ex, med=(lo + hi) / 2, eps=eps)


def test_scaled_score_mapping():
    rng = np.random.default_rng(7)
    lo = rng.normal(40, 3, size=(T, 24))
    hi = lo + rng.uniform(5, 30, size=(T, 24))
    med = lo + (hi - lo) * rng.uniform(0.2, 0.8, size=(T, 24))      # 左右尺度不同
    y = rng.normal(55, 20, size=(T, 24))
    ex = np.ones((T, 24), bool)
    sc = K.Score("scaled", lo, hi, y, ex, med=med, eps=1e-6)
    L, U = sc.interval(np.ones((T, 24)), np.ones((T, 24)))
    assert np.allclose(L, lo) and np.allclose(U, hi), "c = 1 应恢复基础区间"
    assert np.array_equal(sc.S_lo > 1, y < lo), "下侧分数 > 1 应等价于落在基础下界之下"
    assert np.array_equal(sc.S_hi > 1, y > hi), "上侧分数 > 1 应等价于落在基础上界之上"
    L2, U2 = sc.interval(np.full((T, 24), 2.0), np.ones((T, 24)))
    assert np.allclose(med - L2, 2 * (med - lo)) and np.allclose(U2, hi), "下侧 c 只应拉伸下半宽"
    sc2 = K.Score("scaled", lo, lo.copy(), y, ex, med=lo.copy(), eps=0.5)
    assert np.allclose(sc2.a, 0.5) and np.allclose(sc2.b, 0.5), "半宽为 0 时应取下限 ε"


def test_mvp_no_lookahead():
    lo, hi, y, ex, G = _grouped()
    t = 300
    # η 取很大，使单个观测就能翻转阈值选择：正确实现下结果仍须完全不变，泄漏则必然暴露
    for mode in ("hourly", "pooled"):
        kw = dict(start=START, groups=G, mode=mode, eta_mult=200.0)
        L0, U0, _ = K.calibrate("mvp", _scaled(lo, hi, y, ex), **kw)
        y2 = y.copy()
        y2[t:] -= 500
        L1, U1, _ = K.calibrate("mvp", _scaled(lo, hi, y2, ex), **kw)
        assert np.isfinite(L0[t]).all(), f"MVP {mode} 被检查的那天没有区间"
        assert np.allclose(L0[t], L1[t]) and np.allclose(U0[t], U1[t]), \
            f"MVP {mode} 在第 t 天用到了第 t 天的结果（含同日早些小时）"


def test_mvp_marginal_coverage_per_side():
    lo, hi, y, ex = _data(seed=1)
    for mode in ("hourly", "pooled"):
        L, U, _ = K.calibrate("mvp", _scaled(lo, hi, y, ex), start=START, groups={}, mode=mode)
        a = 250
        m = np.isfinite(L[a:])
        b_, u_ = (y[a:] < L[a:])[m].mean(), (y[a:] > U[a:])[m].mean()
        assert abs(b_ - 0.05) < 0.015 and abs(u_ - 0.05) < 0.015, \
            f"MVP {mode} 两侧漏覆盖应各约 5%：下 {b_:.3f} 上 {u_:.3f}"


def test_mvp_pooled_repairs_group_hourly_does_not():
    lo, hi, y, ex, G = _grouped()
    g = G["低残余负荷"]
    a = 300
    Lp, _, _ = K.calibrate("mvp", _scaled(lo, hi, y, ex), start=START, groups=G, mode="pooled")
    Lh, _, _ = K.calibrate("mvp", _scaled(lo, hi, y, ex), start=START, groups=G, mode="hourly")
    bp = (y[a:] < Lp[a:])[g[a:]].mean()
    bh = (y[a:] < Lh[a:])[g[a:]].mean()
    assert abs(bp - 0.05) < 0.02, f"同池 MVP 在重尾组下侧漏覆盖 {bp:.3f} 离 5% 太远"
    assert abs((y[a:] < Lp[a:])[~g[a:]].mean() - 0.05) < 0.02, "同池 MVP 修重尾组时把组外弄坏了"
    # 记录已知事实：逐小时独立状态在 200 天内学不动（v9 R9 的依据）
    assert bh > bp + 0.03, f"预期逐小时 MVP 明显更差：逐小时 {bh:.3f} vs 同池 {bp:.3f}"


def test_mvp_deterministic_given_seed():
    lo, hi, y, ex, G = _grouped()
    r1 = K.calibrate("mvp", _scaled(lo, hi, y, ex), start=START, groups=G, seed=3)
    r2 = K.calibrate("mvp", _scaled(lo, hi, y, ex), start=START, groups=G, seed=3)
    assert np.array_equal(r1[0], r2[0], equal_nan=True), "同一随机种子应得到完全相同的区间"


# ================================================================ 变异自检
def _patch(old, new):
    src = open(os.path.join(ROOT, "calib.py"), encoding="utf-8").read()
    assert src.count(old) >= 1, f"锚点不存在：{old}"
    mod = types.ModuleType("calib_mut")
    exec(compile(src.replace(old, new), "calib_mut", "exec"), mod.__dict__)
    return mod


MUTATIONS = [
    ("滚动窗口包含当天", "test_rolling_cqr_no_lookahead",
     lambda: _patch("        win = S[max(0, t - window):t]\n        for h in range(24):\n            if not exists[t, h]:\n                continue\n            s = win[:, h]",
                    "        win = S[max(0, t - window + 1):t + 1]\n        for h in range(24):\n            if not exists[t, h]:\n                continue\n            s = win[:, h]")),
    ("ACI 窗口包含当天", "test_aci_no_lookahead",
     lambda: _patch("        win = S[max(0, t - window):t]\n        for h in range(24):\n            s = win[:, h]\n            if not exists[t, h] or",
                    "        win = S[max(0, t - window + 1):t + 1]\n        for h in range(24):\n            s = win[:, h]\n            if not exists[t, h] or")),
    ("split 校准集越过评估起点", "test_split_cqr_uses_only_pre_eval_scores_and_is_constant",
     lambda: _patch("    cal = S[a:eval_start][exists[a:eval_start]]",
                    "    cal = S[a:eval_start + 5][exists[a:eval_start + 5]]")),
    ("ACI 更新方向反了", "test_aci_adapts_after_shift_better_than_rolling",
     lambda: _patch("a[h] += gamma * (level - float(S[t, h] > C[t, h]))",
                    "a[h] -= gamma * (level - float(S[t, h] > C[t, h]))")),
    ("两侧分数接反（下侧阈值用上侧分数学）", "test_aci_asym_tracks_each_tail_after_shift",
     lambda: _patch("    C_lo, info_lo = fn(score.S_lo, score.exists, level=alpha / 2, **kw_lo)\n"
                    "    C_hi, info_hi = fn(score.S_hi, score.exists, level=alpha / 2, **kw_hi)",
                    "    C_lo, info_lo = fn(score.S_hi, score.exists, level=alpha / 2, **kw_lo)\n"
                    "    C_hi, info_hi = fn(score.S_lo, score.exists, level=alpha / 2, **kw_hi)")),
    ("两侧各用 α 而非 α/2", "test_asym_balances_the_two_tails",
     lambda: _patch("    C_lo, info_lo = fn(score.S_lo, score.exists, level=alpha / 2, **kw_lo)\n"
                    "    C_hi, info_hi = fn(score.S_hi, score.exists, level=alpha / 2, **kw_hi)",
                    "    C_lo, info_lo = fn(score.S_lo, score.exists, level=alpha, **kw_lo)\n"
                    "    C_hi, info_hi = fn(score.S_hi, score.exists, level=alpha, **kw_hi)")),
    ("尺度化分数左右尺度接反", "test_scaled_score_mapping",
     lambda: _patch("            s_lo, s_hi = (med - y) / self.a, (y - med) / self.b",
                    "            s_lo, s_hi = (med - y) / self.b, (y - med) / self.a")),
    ("MG-OQT 忽略组（退化为单一全局阈值）", "test_group_methods_repair_the_heavy_tail_group",
     lambda: _patch("act = np.concatenate([np.ones((1, 24), bool), Gs[:, t, :]])",
                    "act = np.concatenate([np.ones((1, 24), bool), np.zeros_like(Gs[:, t, :])])")),
    ("Mondrian 忽略类别", "test_group_methods_repair_the_heavy_tail_group",
     lambda: _patch("            m = part[a0:t, h] == part[t, h]", "            m = part[a0:t, h] == part[a0:t, h]")),
    ("收缩的窗口包含当天", "test_group_methods_no_lookahead",
     lambda: _patch("            s = S[a0:t, h]\n            ok = np.isfinite(s)",
                    "            s = S[a0 + 1:t + 1, h]\n            ok = np.isfinite(s)")),
    ("分组方法接受 G_E", "test_post_hoc_groups_rejected",
     lambda: _patch('        if str(k).startswith("[G_E]"):', '        if False:')),
    ("同池 MG-OQT 先更新再预测", "test_pooled_mgoqt_no_lookahead",
     lambda: _patch("    for t in range(start, S.shape[0]):\n        tau = hour + gth @ Gs[:, t, :]",
                    "    for t in range(start, S.shape[0]):\n        hour, gth = update(t, hour, gth)\n        tau = hour + gth @ Gs[:, t, :]")),
    ("同池 MG-OQT 忽略状态组", "test_pooled_mgoqt_calibrates_hours_and_states_jointly",
     lambda: _patch("    Gs = Gs.astype(float)", "    Gs = np.zeros_like(Gs, dtype=float)")),
    ("同池 MG-OQT 不学小时系数", "test_pooled_mgoqt_calibrates_hours_and_states_jointly",
     lambda: _patch("return hour + gamma_hour * g, gth + gamma_group * (Gs[:, t, :] @ g)",
                    "return hour + gamma_hour * g.mean(), gth + gamma_group * (Gs[:, t, :] @ g)")),
    ("解耦步长时小时与组的步长接反", "test_pooled_dual_step_sizes",
     lambda: _patch("    gh = gamma if gamma_hour is None else gamma_hour\n    gg = gamma if gamma_group is None else gamma_group",
                    "    gh = gamma if gamma_group is None else gamma_group\n    gg = gamma if gamma_hour is None else gamma_hour")),
    ("MVP 同日内逐小时更新（日内泄漏）", "test_mvp_no_lookahead",
     lambda: _patch("            i, is_top = choose(Vg)\n",
                    "            i, is_top = choose(Vg)\n"
                    "            if np.isfinite(s01[t, h]):\n"
                    "                (V[h] if mode == \"hourly\" else V)[act, i] += float(s01[t, h] <= grid[i]) - q\n")),
    ("MVP 选阈值方向反了", "test_mvp_marginal_coverage_per_side",
     lambda: _patch("        if Cc[0] >= 0:\n            return 0, False\n        if Cc[-1] <= 0:\n            return m, True",
                    "        if Cc[0] >= 0:\n            return m, True\n        if Cc[-1] <= 0:\n            return 0, False")),
    ("同池 MVP 忽略状态组", "test_mvp_pooled_repairs_group_hourly_does_not",
     lambda: _patch("        return np.concatenate([[0, 1 + h], 25 + g])",
                    "        return np.array([0, 1 + h])")),
    ("去掉有限样本修正", "test_conformal_q_finite_sample_rule",
     lambda: _patch("    k = math.ceil((n + 1) * (1 - alpha))\n    if k > n:\n        return np.inf",
                    "    k = math.ceil(n * (1 - alpha))\n    if k > n:\n        return np.inf")),
]


def self_check():
    print("变异检测自检：每一行都应显示「已捕获」\n")
    g, ok = globals(), True
    for desc, tname, make in MUTATIONS:
        orig = g["K"]
        try:
            g["K"] = make()
        except AssertionError as e:
            print(f"  锚点失效 {desc}: {e}")
            ok = False
            continue
        try:
            g[tname]()
            print(f"  漏网   {desc}\n         {tname} 仍然通过")
            ok = False
        except AssertionError as e:
            print(f"  已捕获 {desc}\n         {tname}: {str(e)[:60]}")
        except Exception as e:                                    # noqa: BLE001
            print(f"  已捕获 {desc}（异常）\n         {type(e).__name__}: {str(e)[:56]}")
        finally:
            g["K"] = orig
    print("\n自检" + ("通过" if ok else "失败"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-check", action="store_true")
    if ap.parse_args().self_check:
        return self_check()
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    f = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except AssertionError as e:
            print(f"  FAIL  {name}\n        {e}")
            f += 1
    print(f"\n通过 {len(tests) - f}   失败 {f}   （共 {len(tests)}）")
    return 1 if f else 0


if __name__ == "__main__":
    sys.exit(main())
