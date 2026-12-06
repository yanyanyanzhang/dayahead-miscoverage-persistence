"""任务 34（v9.35 R125）的单元测试：合成数据。在项目根目录：python -m pytest tests/test_t34_scope_mechanism.py -q"""

import numpy as np
import pandas as pd
import pytest

from posthoc import t23_temporal_effect as T23
from posthoc import t34_scope_mechanism as T34
try:
    from tests import _synth_v935 as SY
except ImportError:                                   # pytest 以 prepend 模式导入时
    import _synth_v935 as SY


def _tr(miss, V):
    t = T23.transitions(miss, V)
    return np.stack([t[k] for k in ("00", "01", "10", "11")]).astype(float)


# ------------------------------------------------------------------ 纯函数
def test_delta_window_equals_direct_slice():
    rng = np.random.default_rng(0)
    miss = rng.random((200, 24)) < 0.1
    V = np.ones((200, 24), bool)
    d, p01, p11 = T34.delta_window(_tr(miss, V), 50, 150)
    ref = T23.clustering(T23.transitions(miss[50:150], V[50:150]))
    assert np.isclose(d, 100 * ref[0]) and np.isclose(p01, ref[1]) and np.isclose(p11, ref[2])


def test_mh_removes_between_month_drift():
    """月内独立、月间失误率不同：合并 Δ 为正，分层 Δ 接近 0。"""
    rng = np.random.default_rng(1)
    days = pd.date_range("2021-01-01", periods=720, freq="D")
    rate = np.where(days.month % 2 == 0, 0.25, 0.03)
    miss = rng.random((720, 24)) < rate[:, None]
    V = np.ones((720, 24), bool)
    tr = _tr(miss, V)
    pooled = T34.delta_window(tr, 0, 720)[0]
    ds, _, _ = T34.stratified(tr, days, "month")
    assert pooled > 5 and abs(ds) < 1.5


def test_mh_keeps_within_month_persistence():
    rng = np.random.default_rng(2)
    days = pd.date_range("2021-01-01", periods=720, freq="D")
    miss = np.zeros((720, 24), bool)
    for t in range(1, 720):
        p = np.where(miss[t - 1], 0.4, 0.07)
        miss[t] = rng.random(24) < p
    tr = _tr(miss, np.ones((720, 24), bool))
    pooled = T34.delta_window(tr, 0, 720)[0]
    ds, lo, hi = T34.stratified(tr, days, "month", boots=[rng.integers(0, 720, 720) for _ in range(50)])
    assert abs(ds - pooled) < 3 and lo < ds < hi


def test_first_day_of_each_stratum_is_zeroed():
    days = pd.date_range("2021-01-30", periods=4, freq="D")       # 1 月 30、31 日，2 月 1、2 日
    ids = T34.strata_ids(days, "month")
    assert T34.first_day_mask(ids).tolist() == [True, False, True, False]


# ------------------------------------------------------------------ 合成组合上的完整流程
@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setattr(T34, "P1", ("2021-01-01", "2021-05-31"))
    monkeypatch.setattr(T34, "P2", ("2021-06-01", "2021-09-30"))
    monkeypatch.setattr(T34, "YEARS", (("H1", "2021-01-01", "2021-06-30"), ("H2", "2021-07-01", "2021-09-30")))


def test_end_to_end(patched):
    D, c, arr = SY.combo()
    trans, per, strat, path = T34.evaluate_combo("DE", "syn", c, arr, n_boot=50)
    t = pd.DataFrame(trans)
    assert set(t["method"]) == set(T34.METHODS)
    aci = t[t["method"] == "aci"].iloc[0]
    j = int(c.index[(c["family"] == "aci") & c["frozen"]][0])
    assert np.isclose(aci["delta_pp"], c.loc[j, "delta_pp"])                     # 与任务 33 的配置行一致
    assert {"P1", "P2", "H1", "H2"} == set(pd.DataFrame(per)["period"])
    s = pd.DataFrame(strat)
    assert set(s["strata"]) == {"month", "quarter"} and s["delta_strat_pp"].notna().all()
    p = pd.DataFrame(path)
    assert (p["path"] == "hour_fine").sum() == 15 and (p["path"] == "aci_frozen_window").sum() == 8
    v = T34.verdict(trans, per, strat)
    assert v["rule2_periods"]["e4"].startswith("void")
    assert set(T34.numbers(v)) >= {"abstract_years_phrase", "naming", "P3_holds"}


# ------------------------------------------------------------------ 报告规则
def _fake(p1, p2, R, rho_ok=True):
    trans, per, strat = [], [], []
    for i in range(14):
        b = f"b{i}"
        for m in ("aci", "hour_only"):
            trans.append({"market": "DE", "base": b, "method": m, "delta_raw_pp": 10 + i,
                          "delta_pp": (5 + i) if rho_ok else (20 - i)})
            per += [{"market": "DE", "base": b, "method": m, "period": "P1", "delta_pp": p1},
                    {"market": "DE", "base": b, "method": m, "period": "P2", "delta_pp": p2}]
        strat.append({"market": "DE", "base": b, "method": "aci", "strata": "month", "R": R})
    return trans, per, strat


def test_verdict_rules():
    v = T34.verdict(*_fake(8.0, 6.0, 0.7))
    assert v["rule1_transmission"]["holds"] and v["rule2_periods"]["holds"]
    assert v["rule2_periods"]["abstract_phrase"] == "in calm and volatile years alike"
    assert v["rule3_P3"]["holds"] and v["rule4_naming"]["wording"] == "day to day"
    v = T34.verdict(*_fake(10.0, 3.0, 0.3, rho_ok=False))
    assert not v["rule1_transmission"]["holds"]
    assert v["rule2_periods"]["abstract_phrase"].startswith("most strongly") and v["rule2_periods"]["limitation"]
    assert v["rule4_naming"]["wording"] == "day to day and over weeks"
    v = T34.verdict(*_fake(4.0, 1.5, 0.5))
    assert not v["rule2_periods"]["holds"]                       # Δ_P2 < 2 pp
