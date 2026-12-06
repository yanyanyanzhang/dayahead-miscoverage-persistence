"""任务 36（v9.35 R127、R127a）的单元测试：合成数据。在项目根目录：python -m pytest tests/test_t36_forward_selection.py -q"""

import numpy as np
import pandas as pd
import pytest

from posthoc import t23_temporal_effect as T23
from posthoc import t33_benchmark_frontier as T33
from posthoc import t36_forward_selection as T36
try:
    from tests import _synth_v935 as SY
except ImportError:                                   # pytest 以 prepend 模式导入时
    import _synth_v935 as SY


# ------------------------------------------------------------------ 选参规则
def test_pick_rules_and_fallback():
    d = np.array([8.0, 3.5, 2.5, -5.0])
    is_ = np.array([100.0, 101.0, 102.0, 99.0])
    m = np.ones(4, bool)
    assert T36.pick_rule("R_IS", d, is_, None, m) == (3, False)
    assert T36.pick_rule("R_B4", d, is_, None, m) == (1, False)
    assert T36.pick_rule("R_B3", d, is_, None, m) == (2, False)
    j, fb = T36.pick_rule("R_B3", np.array([8.0, 5.0, -5.0]), np.array([100.0, 101.0, 99.0]), None, np.ones(3, bool))
    assert fb and j == 2                                        # 无人满足：取 |Δ| 最小者，平局取 IS 小者
    mad = np.array([0.01, 0.005, 0.005, 0.02])
    assert T36.pick_rule("R_COV", d, is_, mad, m) == (1, False)  # 平局取 IS 小者


def test_hourly_cov_mad():
    miss = np.zeros((2, 10, 24), bool)
    miss[0, :1, :] = True                                      # 配置 0：覆盖 90%
    V = np.ones((10, 24), bool)
    mad = T36.hourly_cov_mad(miss, V)
    assert np.isclose(mad[0], 0.0) and np.isclose(mad[1], 0.1)


def test_path_metrics():
    m = T36.path_metrics([0.1, 0.2, 0.4], [8.0, 4.0, 0.0], [100.0, 101.0, 103.0])
    assert m["delta_star_pp"] == 8.0 and np.isclose(m["is_increase_half_pct"], 1.0)
    assert np.isclose(m["c4_pct"], 1.0) and np.isclose(m["c2_pct"], 2.0)
    m = T36.path_metrics([0.1, 0.2], [1.0, 0.5], [100.0, 101.0])
    assert m["c4_pct"] == 0.0                                   # Δ* 已在上限内


# ------------------------------------------------------------------ 前向序列
def test_forward_switch_counts_cross_fold_transitions():
    """折界处的转移由前一折配置的失误与后一折配置的失误决定。"""
    C, n, t0 = 2, 6, 2
    arr = {"miss_any": np.zeros((C, n, 24), bool), "width": np.ones((C, n, 24), np.float32),
           "V": np.ones((n, 24), bool), "ISS": np.ones((C, n)), "ISN": np.ones((C, n)), "TR": np.zeros((C, 4, n))}
    arr["miss_any"][0, 3, 0] = True                            # 配置 0 在第 3 天、0 时失误
    arr["miss_any"][1, 4, 0] = True                            # 配置 1 在第 4 天、0 时失误
    sel = np.array([0, 0, 1, 1])                               # 测试日 2、3 用配置 0；4、5 用配置 1
    f = T36.forward(arr, sel, t0)
    assert f["tr"]["11"].sum() == 1                            # 第 3 天（配置 0）→ 第 4 天（配置 1）：失误 → 失误


@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setattr(T36, "FOLD_STARTS", SY.FOLDS)


def test_folds(patched):
    D, c, arr = SY.combo()
    fl = T36.folds(arr["days"], int(arr["test_start"]))
    assert [x[2] for x in fl][0] == int(arr["test_start"]) and fl[-1][3] == arr["TR"].shape[2]
    with pytest.raises(SystemExit):
        T36.folds(arr["days"], int(arr["test_start"]) + 1)


def test_constant_selection_reproduces_t33(patched):
    D, c, arr = SY.combo()
    checks = []
    T36.check_constant(arr, c, "DE", "syn", int(arr["test_start"]), arr["TR"].shape[2], checks, "snapshot")
    assert checks[-1]["status"] == "一致"


def test_end_to_end(patched):
    D, c, arr = SY.combo()
    ch, met, fd, lag, th = T36.evaluate_combo("DE", "syn", c, arr, "snapshot", n_boot=50)
    m = pd.DataFrame(met)
    main = m[(m["set"] == "U0") & (m["sel_window"] == "expanding")]
    assert set(main["rule"]) == set(T36.RULES)
    assert np.isclose(main[main["rule"] == "R_IS"]["cost_vs_RIS_pct"].iloc[0], 0.0)
    cx = pd.DataFrame(ch)
    assert (cx.groupby(["set", "rule", "sel_window"]).size() == len(SY.FOLDS)).all()
    assert not cx[cx["set"] == "U0"]["family"].isin(["lag1", "hour_fine"]).any()   # U0 不含 lag1 与 hour_fine
    assert set(cx[cx["set"] == "lag1"]["family"]) == {"lag1"}
    assert len(lag) == 2 and len(th) == len(SY.FOLDS)
    p = pd.DataFrame(T36.paths(arr, c, "DE", "syn", "snapshot"))
    assert set(p["path"]) == {"hour_fine", "aci_frozen_window"}
    v = T36.verdict(met, lag, p.to_dict("records"), cf_cost_median=0.4)
    assert v["rule1_branch"]["branch"] in ("A", "A_prime", "B") and "R127a" in v
    nb = T36.numbers(v, met)
    assert {"branch", "k", "c", "L_variant"} <= set(nb)


# ------------------------------------------------------------------ 报告规则
def _met(breach_b3, cost_b3, d_is=5.0, d_cov=5.0):
    out = []
    for i in range(14):
        for rule, d, cst, br in (("R_IS", d_is, 0.0, False), ("R_COV", d_cov, 0.5, False),
                                 ("R_B4", 3.0, 0.3, False), ("R_B3", 2.0, cost_b3, i < breach_b3)):
            out.append({"info_set": "snapshot", "market": "DE", "base": f"b{i}", "set": "U0", "rule": rule,
                        "sel_window": "expanding", "delta_pp": 5.0 if br else d, "breach": br, "cost_vs_RIS_pct": cst})
    return out


def _lag(is_hi, is_lo, dlag=0.5, breach=0):
    return [{"info_set": "snapshot", "market": "DE", "base": f"b{i}", "rule": "R_IS", "delta_lag1_pp": dlag,
             "is_diff_pct": -0.5, "is_diff_lo": is_lo, "is_diff_hi": is_hi, "breach_lag1": i < breach,
             "jitter_ratio": 1.2} for i in range(14)]


def _paths(ok):
    return [{"info_set": "snapshot", "path": "hour_fine", "P1_ok": ok, "D2_eligible": False, "D2_superlinear": False}
            for _ in range(14)]


def test_branch_rules():
    assert T36.verdict(_met(2, 0.5), _lag(-0.1, -1), _paths(True))["rule1_branch"]["branch"] == "A"
    assert T36.verdict(_met(3, 1.5), _lag(-0.1, -1), _paths(True))["rule1_branch"]["branch"] == "A_prime"
    assert T36.verdict(_met(4, 0.2), _lag(-0.1, -1), _paths(True))["rule1_branch"]["branch"] == "B"
    v = T36.verdict(_met(0, 0.2, d_cov=1.0), _lag(-0.1, -1), _paths(False))
    assert not v["rule2_past_data"]["holds"] and not v["rule4_P1"]["holds"]


def test_r127a_rules():
    assert T36.verdict(_met(0, 0.2), _lag(-0.1, -1), _paths(True))["R127a"]["L2"]["variant"] == "L+"
    assert T36.verdict(_met(0, 0.2), _lag(2, 0.5), _paths(True))["R127a"]["L2"]["variant"] == "L-"
    assert T36.verdict(_met(0, 0.2), _lag(1, -1), _paths(True))["R127a"]["L2"]["variant"] == "L0"
    v = T36.verdict(_met(5, 0.2), _lag(-0.1, -1, dlag=3.0, breach=2), _paths(True))
    assert v["R127a"]["L2"]["variant"] == "L-fail" and v["R127a"]["L3"]["holds"] and v["R127a"]["L3"]["used"]


def test_check_t30_aborts_on_mismatch():
    D, c, arr = SY.combo()
    names = T36.T30_NAMES
    rows = []
    for (fam, kind), m in names.items():
        j = T33.frozen_idx(c, fam, kind)
        rows.append({"market": "DE", "base": "syn", "method": m, "delta_pp": c.loc[j, "delta_pp"], "is": c.loc[j, "is"]})
    t30 = pd.DataFrame(rows)
    checks = []
    T36.check_t30("DE", "syn", c, t30, checks)
    assert all(x["status"] == "一致" for x in checks)
    t30.loc[0, "delta_pp"] += 0.01
    with pytest.raises(SystemExit):
        T36.check_t30("DE", "syn", c, t30, [])
