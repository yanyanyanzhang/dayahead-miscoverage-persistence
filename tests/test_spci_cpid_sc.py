"""v9.36 R132 的两个新引擎（SPCI、带 scorecaster 的 PID）的单元测试：合成数据。
python -m pytest tests/test_spci_cpid_sc.py -q"""

import numpy as np
import pytest

from posthoc import cpid_sc as CS
from posthoc import lagmiss as LM
from posthoc import spci as SP


class QuantileStub:
    """代替分位回归森林的快速模型：按交付小时取训练样本的经验分位（只用于测试）。"""

    def fit(self, X, y):
        self.h = X[:, -1].astype(int)
        self.y = y
        return self

    def predict(self, X, quantiles=0.95):
        h = X[:, -1].astype(int)
        return np.array([np.quantile(self.y[self.h == k], quantiles) for k in h])


def _scores(T=400, seed=0, phi=0.0):
    rng = np.random.default_rng(seed)
    e = np.zeros((T, 24))
    e[0] = rng.standard_normal(24)
    for t in range(1, T):
        e[t] = phi * e[t - 1] + np.sqrt(1 - phi ** 2) * rng.standard_normal(24)
    return e, np.ones((T, 24), bool)


def test_lag_stack():
    S = np.arange(10 * 24, dtype=float).reshape(10, 24)
    L = SP.lag_stack(S, 2)
    assert np.isnan(L[0]).all() and np.isnan(L[1, :, 1]).all()
    assert np.array_equal(L[5, :, 0], S[4]) and np.array_equal(L[5, :, 1], S[3])


def test_spci_no_lookahead():
    S, ex = _scores()
    C1, _ = SP.eng_spci(S, ex, 200, 0.05, 182, 2, model_factory=QuantileStub)
    S2 = S.copy()
    S2[300:] += 5.0                                   # 改动第 300 天及以后
    C2, _ = SP.eng_spci(S2, ex, 200, 0.05, 182, 2, model_factory=QuantileStub)
    assert np.array_equal(C1[:301], C2[:301], equal_nan=True)   # 第 300 天的阈值只用第 299 天及以前
    assert np.isnan(C1[:200]).all() and np.isfinite(C1[200:]).all()


def test_spci_refits_weekly_and_covers():
    S, ex = _scores(T=600)
    calls = []

    class Counting(QuantileStub):
        def fit(self, X, y):
            calls.append(len(y))
            return super().fit(X, y)

    C, info = SP.eng_spci(S, ex, 200, 0.05, 182, 1, model_factory=Counting)
    assert info["n_fit"] == len(calls) == len(range(200, 600, 7))
    rate = (S[200:] > C[200:]).mean()
    assert 0.03 < rate < 0.07


def test_spci_real_forest_runs():
    pytest.importorskip("quantile_forest")
    S, ex = _scores(T=260)
    C, info = SP.eng_spci(S, ex, 220, 0.05, 182, 1)
    assert np.isfinite(C[220:]).all() and info["n_fit"] == len(range(220, 260, 7))


def test_cpid_sc_equals_hour_only_when_ki_zero_and_no_scorecaster():
    S, ex = _scores(T=500, phi=0.5)
    for eta in (0.02, 0.1):
        C_lo, C_hi, _ = LM.eng_hour_lag1(-S, S, ex, 200, eta, 0.0, 182, 0.05)
        z = np.zeros_like(S)
        A, _ = CS.eng_cpid_sc(-S, ex, 200, 0.05, eta, 0.0, z)
        B, _ = CS.eng_cpid_sc(S, ex, 200, 0.05, eta, 0.0, z)
        assert np.array_equal(A, C_lo, equal_nan=True) and np.array_equal(B, C_hi, equal_nan=True)


def test_cpid_sc_integrator_and_no_lookahead():
    S, ex = _scores(T=500, phi=0.3)
    z = np.zeros_like(S)
    C1, info = CS.eng_cpid_sc(S, ex, 200, 0.05, 0.02, 10.0, z)
    assert np.isfinite(C1[200:]).mean() > 0.99 and info["a0"] == 18
    S2 = S.copy()
    S2[350:] -= 3.0
    C2, _ = CS.eng_cpid_sc(S2, ex, 200, 0.05, 0.02, 10.0, z)
    assert np.array_equal(C1[:351], C2[:351], equal_nan=True)


def test_scorecast_uses_past_only_and_tracks_level():
    S, ex = _scores(T=500, phi=0.6)

    def fit(X, y, q):                                 # 最小二乘近似（测试用，快速）
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        return b + np.r_[np.zeros(X.shape[1] - 24), np.full(24, 1.645)]

    sh, info = CS.scorecast(S, ex, 250, 0.05, fit=fit)
    assert np.isnan(sh[:68]).all() and np.isfinite(sh[68:]).all()
    S2 = S.copy()
    S2[400:] += 4.0
    sh2, _ = CS.scorecast(S2, ex, 250, 0.05, fit=fit)
    assert np.array_equal(sh[:401], sh2[:401], equal_nan=True)
    assert np.corrcoef(sh[251:, 0], S[250:-1, 0])[0, 1] > 0.3     # 预测项随上一天的分数变化


def test_scorecast_real_quantreg_runs():
    pytest.importorskip("statsmodels")
    S, ex = _scores(T=300, phi=0.5)
    sh, info = CS.scorecast(S, ex, 250, 0.05)
    assert info["n_fit"] >= 1 and np.isfinite(sh[68:]).all()
