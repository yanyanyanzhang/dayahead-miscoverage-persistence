"""任务 37（v9.35 R128）的单元测试：合成数据。在项目根目录：python -m pytest tests/test_t37_multiday_risk.py -q"""

import numpy as np
import pandas as pd
import pytest

from posthoc import t36_forward_selection as T36
from posthoc import t37_multiday_risk as T37
try:
    from tests import _synth_v935 as SY
except ImportError:                                   # pytest 以 prepend 模式导入时
    import _synth_v935 as SY


# ------------------------------------------------------------------ (a)
def test_repeated_rate_hand_example():
    miss = np.zeros((10, 24), bool)
    miss[[0, 2], 0] = True                                    # 0 时：第 0、2 天失误
    V = np.ones((10, 24), bool)
    r, n = T37.repeated_rate(miss, V)
    assert n == 4 * 24                                         # 每个小时 4 个完整的 7 天窗口
    assert np.isclose(r, 1 / 96)                               # 只有窗口 [0, 7) 在 0 时有 ≥ 2 次失误
    V[5, 0] = False                                            # 无效日使含它的窗口不计入
    assert T37.repeated_rate(miss, V)[1] == 4 * 24 - 4


def test_run_metrics():
    miss = np.zeros((10, 24), bool)
    miss[0:3, 0] = True                                        # 长度 3
    miss[5, 1] = True                                          # 长度 1
    mr, s3 = T37.run_metrics(miss, np.ones((10, 24), bool))
    assert np.isclose(mr, 2.0) and np.isclose(s3, 0.75)


def test_shuffle_lowers_repeat_rate_for_persistent_misses():
    rng = np.random.default_rng(0)
    miss = np.zeros((400, 24), bool)
    for t in range(1, 400):
        miss[t] = rng.random(24) < np.where(miss[t - 1], 0.5, 0.06)
    a = T37.part_a(miss, np.ones((400, 24), bool), T37.perms(400, 50))
    assert a["repeat_rate_excess_pp"] > 0 and a["share_misses_in_runs_ge3"] > a["share_runs_ge3_shuffled"]


# ------------------------------------------------------------------ (b)
def test_cvar_and_amplification():
    assert np.isclose(T37.cvar_top(np.arange(100.0)), 97.0)   # 最大 5 个值的均值
    S = np.zeros(200)
    S[50:60] = 1.0                                             # 缺口集中在连续 10 天
    act, den, A = T37.amplification(S, T37.perms(200, 50))
    assert np.isclose(act, 5.8) and A > 1                     # 194 个窗口取最大 10 个：7×4、6×2、5×2、4×2


def test_day_shortfall_zero_when_prices_inside_interval():
    rng = np.random.default_rng(1)
    y = 50 + 20 * np.sin(np.arange(24) / 24 * 2 * np.pi) + rng.normal(0, 1, 24)
    plan, real, S, trade = T37.day_shortfall(y - 5, y + 5, y, np.ones(24, bool))
    assert trade and S == 0.0 and real >= plan - 1e-9          # 价格都在区间内：实现收益不低于计划收益


def test_day_shortfall_positive_when_discharge_price_below_bound():
    y = np.r_[np.full(12, 10.0), np.full(12, 100.0)]
    L, U = y - 1, y + 1
    plan, real, S, trade = T37.day_shortfall(L, U, np.r_[y[:12], np.full(12, 50.0)], np.ones(24, bool))
    assert trade and S > 0                                     # 放电时段价格跌破下界


# ------------------------------------------------------------------ 合成组合上的完整流程
@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setattr(T36, "FOLD_STARTS", SY.FOLDS)
    SY.patch_frozen(monkeypatch)


def test_end_to_end_with_battery_trial(patched):
    D, c, arr = SY.combo()
    ch, *_ = T36.evaluate_combo("DE", "syn", c, arr, "snapshot", n_boot=0)
    choices = pd.DataFrame(ch)
    rows, checks, S, n_opt = T37.evaluate_combo("DE", "syn", c, arr, choices, data=(D, SY.S, SY.EA, SY.N),
                                                days_limit=10, n_perm=20)
    r = pd.DataFrame(rows)
    assert set(r["sequence"]) == {"U0:R_IS", "U0:R_B3", "lag1:R_IS", "hour:R_IS", "aci_frozen", "agaci"}
    assert all(x["status"] == "一致" for x in checks)          # 重算区间 = 任务 33 逐日数组
    assert r["trial"].all() and (r["n_days_battery"] == 10).all()
    assert 0 < n_opt <= 6 * 10
    v = T37.verdict(rows, trial=True)
    assert v["rule1_E6"]["variant"] == "V2"                    # 试跑结果不得用于判定


def test_verdict_rules():
    rows = []
    for i in range(14):
        for seq, A, rr in (("U0:R_IS", 1.3, 12.0), ("U0:R_B3", 1.1, 9.0)):
            rows.append({"market": "DE", "base": f"b{i}", "sequence": seq, "A": A, "repeat_rate_pct": rr,
                         "repeat_rate_shuffled_pct": 8.0})
    v = T37.verdict(rows)
    assert v["rule1_E6"]["variant"] == "V1" and np.isclose(v["rule1_E6"]["a_pct"], 30.0)
    nb = T37.numbers(v)
    assert nb["r1"] == 12.0 and nb["r2"] == 9.0
    for r in rows:
        if r["sequence"] == "U0:R_B3":
            r["A"] = 1.4
    assert T37.verdict(rows)["rule1_E6"]["variant"] == "V2"
