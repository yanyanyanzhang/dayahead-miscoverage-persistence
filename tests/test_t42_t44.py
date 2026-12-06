"""v9.37 任务 42、43、44 的单元测试：合成数据。
python -m pytest tests/test_t42_t44.py -q"""

import math

import numpy as np
import pandas as pd
import pytest

import calib as K
from posthoc import dtaci as DT
from posthoc import sets as ST
from posthoc import t06_battery as T06
from posthoc import t23_temporal_effect as T23
from posthoc import t33_benchmark_frontier as T33
from posthoc import t36_forward_selection as T36
from posthoc import t37_multiday_risk as T37
from posthoc import t42_dtaci as T42
from posthoc import t43_higher_order as T43
from posthoc import t44_decisions as T44
from posthoc import t38_dependence_benchmarks as T38
try:
    from tests import _synth_v935 as SY
    from tests.test_spci_cpid_sc import QuantileStub
except ImportError:
    import _synth_v935 as SY
    from test_spci_cpid_sc import QuantileStub


def _scores(T=420, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((T, 24)), np.ones((T, 24), bool)


# ------------------------------------------------------------------ DtACI
def test_eta_matches_paper():
    """原文 α = 0.1、k = 8、|I| = 500 时 η ≈ 2.8，σ = 1/1000。"""
    s, e = DT.weights_params(0.1, 8)
    assert s == pytest.approx(0.001) and e == pytest.approx(2.8, abs=0.05)


def test_single_expert_equals_aci():
    S, ex = _scores()
    C0, _ = K.eng_aci(S, ex, 200, 0.05, 182, 0.05)
    C1, _ = DT.eng_dtaci(S, ex, 200, 0.05, 182, gammas=(0.05,))
    assert np.array_equal(C0, C1, equal_nan=True)


def test_beta_agrees_with_threshold():
    """S ≤ Quantile(1−θ) 当且仅当 β ≥ θ。"""
    rng = np.random.default_rng(1)
    s = np.sort(rng.standard_normal(200))
    for x in rng.standard_normal(30):
        b = DT.beta_of(s, x)
        for th in (0.01, 0.05, 0.1, 0.3, 0.7):
            q, c = K._level_q(s, th)
            if not c:
                assert (x <= q) == (th < b + 1e-12)


def test_dtaci_coverage_near_target():
    S, ex = _scores(T=700)
    C, _ = DT.eng_dtaci(S, ex, 200, 0.05, 182)
    assert abs(float((S[200:] > C[200:]).mean()) - 0.05) < 0.01


def test_verdict_a_rules():
    good = [{"market": "DE", "delta_pp": 1.0, "is_diff_hour_pct": -0.1, "coverage_pct": 90.2} for _ in range(14)]
    assert T42.verdict(good)["holds"]
    bad = [dict(r, delta_pp=3.0) for r in good]
    assert not T42.verdict(bad)["holds"]
    be = good + [{"market": "BE", "delta_pp": 50.0, "is_diff_hour_pct": 9.0, "coverage_pct": 60.0}]
    assert T42.verdict(be)["n"] == 14


def test_compute_format_on_synth():
    D, c, arr = SY.combo()
    old = T33.frozen_params
    T33.frozen_params = lambda mk: (SY.CHOSEN, SY.CHOSEN[SY.E1.MAIN], {})
    try:
        a, info = T42.compute("DE", D, SY.S, SY.N)
    finally:
        T33.frozen_params = old
    assert a["TR"].shape[1:] == arr["TR"].shape[1:] and a["miss_any"].shape[1:] == arr["miss_any"].shape[1:]
    assert info["n_nan_on_V"] == 0


# ------------------------------------------------------------------ 任务 43
def test_delta_k1_equals_delta():
    rng = np.random.default_rng(2)
    m = rng.random((400, 24)) < 0.1
    m[1:] |= m[:-1] & (rng.random((399, 24)) < 0.2)
    V = np.ones_like(m)
    V[50, 3] = False
    assert T43.delta_k(m, V, 1) == pytest.approx(100 * T23.clustering(T23.transitions(m, V))[0], abs=1e-9)


def test_eng_aci_q_reproduces_calib():
    S, ex = _scores()
    a, _ = K.eng_aci(S, ex, 200, 0.05, 182, 0.05)
    assert np.array_equal(a, T43.eng_aci_q(S, ex, 200, 0.05, 182, 0.05, None, K._level_q), equal_nan=True)


def test_wide_q():
    s = np.arange(100.0)
    assert T43._wide_q(s, 0.3) == K._level_q(s, 0.3)
    assert T43._wide_q(s, -0.1)[0] == 99 + 99 and T43._wide_q(s, 1.2)[0] == 0 - 99


def test_width_response_sign():
    w = np.array([[1.0], [2.0], [1.0], [1.0]], np.float32)
    V = np.ones((4, 1), bool)
    miss = np.array([[True], [False], [False], [False]])
    am, ah = T43.width_response(w, V, np.ones((4, 1)), miss)
    assert am == pytest.approx(1.0) and ah == pytest.approx(-0.5)


# ------------------------------------------------------------------ 实验 A
def _sets(L, U):
    return ST.as_sets(np.asarray(L, float), np.asarray(U, float))


def test_reset_matches_existing_optimizer():
    """2 MWh、期初期末 1 MWh 时，目标值与任务 6 的优化器相同。"""
    rng = np.random.default_rng(3)
    cons = T44._constraints(e_max=2.0)
    for _ in range(5):
        m = 60 + 30 * np.sin(np.arange(24) / 24 * 2 * np.pi) + rng.normal(0, 3, 24)
        L, U = m - 5, m + 5
        Ls, Us, kind = _sets(L, U)
        ex = np.ones(24, bool)
        a, b, _ = T06.optimize_day(Ls, Us, kind, ex, 10.0, fixed_soc=True)
        c, d, e = T44.plan_day(Ls, Us, kind, ex, 1.0, 0.0, False, e_max=2.0, cons=cons)
        f = lambda p, q: T44.cash(p, q, Us, Ls)
        assert f(c, d) == pytest.approx(f(a, b), abs=1e-6) and e == pytest.approx(1.0)


def test_carry_buys_when_cheap_and_sells_when_dear():
    ex = np.ones(24, bool)
    Ls, Us, kind = _sets(np.full(24, 20.0), np.full(24, 30.0))
    pc, pd_, e = T44.plan_day(Ls, Us, kind, ex, 0.0, 100.0, True)
    assert pc.sum() > 0 and pd_.sum() == 0 and e > 0
    Ls, Us, kind = _sets(np.full(24, 200.0), np.full(24, 210.0))
    pc, pd_, e = T44.plan_day(Ls, Us, kind, ex, 8.0, 100.0, True)
    assert pd_.sum() > 0 and pc.sum() == 0 and e < 8.0


def test_simulate_carries_state_and_reset_does_not():
    T = 6
    L = np.full((T, 24), 20.0)
    U = np.full((T, 24), 30.0)
    y = np.full((T, 24), 25.0)
    ex = np.ones((T, 24), bool)
    v = np.full(T, 100.0)
    *_, soc = T44.simulate(L, U, y, ex, v, True)
    assert soc[0] > T44.SOC0 and (np.diff(soc) >= -1e-9).all() and soc[-1] == pytest.approx(T44.E_MAX)
    *_, soc2 = T44.simulate(L, U, y, ex, v, False)
    assert np.allclose(soc2, T44.SOC0)


def test_water_value_uses_only_past():
    y = np.arange(40.0)[:, None] * np.ones((40, 24))
    v = T44.water_value(y, 10, 5)
    assert v[0] == pytest.approx(y[3:10].mean()) and v[4] == pytest.approx(y[7:14].mean())


# ------------------------------------------------------------------ 实验 B
def test_exposures():
    y = np.array([[10.0, 50.0], [30.0, 30.0]])
    L = np.full((2, 2), 20.0)
    U = np.full((2, 2), 40.0)
    O, S, BU, BL = T44.exposures(L, U, y, np.ones((2, 2), bool))
    assert O.tolist() == [10.0, 0.0] and S.tolist() == [10.0, 0.0] and BU.tolist() == [80.0, 80.0] and BL.tolist() == [40.0, 40.0]


def test_perms_stay_within_month():
    d = pd.date_range("2022-01-15", periods=60)
    for p in T44.perms_month(d, 5):
        assert sorted(p) == list(range(60))
        assert ((d[p].month == d.month) & (d[p].year == d.year)).all()


def test_order_stats_detects_runs():
    x = np.zeros(120)
    x[10:14] = 5.0
    x[50:54] = 5.0
    x[80:84] = 5.0
    a = pd.date_range("2022-01-01", periods=120)
    act, den, A, sig = T44.order_stats(x, T44.perms_month(a, 200))
    assert A > 1.1 and sig


def test_median_table_and_verdict():
    base = {"a": 0}
    keys = [(a, b, m) for a, b in T44.PAIRS for m in ("carry", "reset", "trigger")]
    per = {i: {k: (-1.0 if k[2] != "reset" else 0.0, np.full(50, -1.0 if k[2] != "reset" else 0.0)) for k in keys} for i in range(14)}
    tb = T44.median_table(per)
    rows = [{"market": "DE", "sequence": "hour:R_IS", "buyer_sig": True, "buyer_A_m": 1.1} for _ in range(14)]
    v = T44.verdict(rows, tb)
    assert v["b_carry_storage"]["holds"] and v["c_margin_order"]["holds"] and v["d_margin_remedy"]["holds"]
    per2 = {i: {k: (1.0, np.full(50, 1.0)) for k in keys} for i in range(14)}
    v2 = T44.verdict([dict(r, buyer_sig=False) for r in rows], T44.median_table(per2))
    assert not (v2["b_carry_storage"]["holds"] or v2["c_margin_order"]["holds"] or v2["d_margin_remedy"]["holds"])


# ------------------------------------------------------------------ 合成组合上的完整流程
@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setattr(T36, "FOLD_STARTS", SY.FOLDS)
    SY.patch_frozen(monkeypatch)


def _fit(X, y, q):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return b + np.r_[np.zeros(X.shape[1] - 24), np.full(24, 1.645)]


def _boots(n, B=20):
    import exp1 as E1
    return E1.boot_sets(n, B, T36.BLOCK, seed=0)


def test_t42_end_to_end(patched):
    D, c, arr = SY.combo()
    a, info = T42.compute("DE", D, SY.S, SY.N)
    n = arr["TR"].shape[2] - int(arr["test_start"])
    ck = []
    r = T42.compare("BE", "syn", c, arr, a, _boots(n), info, ck, None)
    assert np.isfinite(r["delta_pp"]) and 60 < r["coverage_pct"] <= 100
    assert np.isfinite(r["is_diff_hour_pct"]) and np.isfinite(r["is_diff_lag1_pct"]) and np.isfinite(r["jitter_ratio_hour"])


def test_t43_sequences_and_width_rows(patched):
    D, c, arr = SY.combo()
    ch, *_ = T36.evaluate_combo("DE", "syn", c, arr, "snapshot", n_boot=0)
    t0, n = int(arr["test_start"]), arr["TR"].shape[2]
    sel = T37.sequences(c, T37.attach_fold_rel(pd.DataFrame(ch), arr), "DE", "syn", n - t0)
    assert set(T43.SEQ_NAMES) <= set(sel)
    rows_t = np.arange(t0, n)
    V = arr["V"][t0:]
    for name in T43.SEQ_NAMES:
        miss = arr["miss_any"][sel[name], rows_t, :]
        assert T43.delta_k(miss, V, 1) == pytest.approx(100 * T23.clustering(T23.transitions(miss, V))[0], abs=1e-9)
    cD, arrD = T38.compute_D("DE", "syn", D, SY.S, SY.EA, SY.N, sp_factory=QuantileStub, sc_fit=_fit, progress=False)
    cD2 = pd.DataFrame(cD).to_dict("records")                 # 与读 d_configs.csv 的路径相同
    bw = D["hi"][SY.EA:SY.N] - D["lo"][SY.EA:SY.N]
    w = T43.width_rows("DE", "syn", arr, c, arrD, cD2, bw)
    assert [x["family"] for x in w] == ["hour", "lag1", "cpid_sc"] and all(np.isfinite(x["gap"]) for x in w)


def test_t44_end_to_end(patched):
    D, c, arr = SY.combo()
    ch, *_ = T36.evaluate_combo("DE", "syn", c, arr, "snapshot", n_boot=0)
    n = arr["TR"].shape[2] - int(arr["test_start"])
    checks = []
    rows, b = T44.evaluate("DE", "syn", c, arr, pd.DataFrame(ch), D, SY.S, SY.EA, SY.N, _boots(n), checks, days_limit=8, n_perm=10)
    r = pd.DataFrame(rows)
    assert set(r["sequence"]) == set(T44.SEQS)
    assert all(x["status"] == "一致" for x in checks)
    assert (r["carry_trading_days"] <= 8).all() and r["buyer_A_m"].notna().all()
    assert set(k[2] for k in b) == {"carry", "reset", "trigger"}
    for pt, arr_b in b.values():
        assert len(arr_b) == 20


# ------------------------------------------------------------------ 三个任务的 run() 全流程
@pytest.fixture
def world(patched, monkeypatch, tmp_path):
    from posthoc import common as CM
    D, c, arr = SY.combo()
    ch, *_ = T36.evaluate_combo("DE", "syn", c, arr, "snapshot", n_boot=0)
    d = tmp_path / "in"
    d.mkdir()
    cfg = c.copy()
    cfg["market"], cfg["base"] = "DE", "syn"
    pd.DataFrame(ch).to_csv(d / "forward_choices.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(d / "daily_DE_syn.npz", **arr)
    cD, arrD = T38.compute_D("DE", "syn", D, SY.S, SY.EA, SY.N, sp_factory=QuantileStub, sc_fit=_fit, progress=False)
    pd.DataFrame(cD).to_csv(d / "d_configs.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(d / "daily_D_DE_syn.npz", **arrD)
    D0 = dict(D, bounds={"calib": (SY.S, SY.EA), "test": (SY.EA, SY.N)})
    monkeypatch.setattr(T33, "load_t33", lambda d33=None: (str(d), cfg))
    monkeypatch.setattr(T33, "REQUIRE_REFS", False, raising=False)
    monkeypatch.setattr(CM, "latest_out", lambda task: str(d))
    monkeypatch.setattr(CM, "test_data", lambda mk, base, info_set="snapshot": (D0, D, SY.S, SY.EA, SY.N))
    monkeypatch.setattr(T43, "ACI_CASES", (("DE", "syn"),))
    out = tmp_path / "out"
    out.mkdir()
    return str(out)


def test_run_t42(world):
    assert T42.run(["DE"], world, n_boot=10)["sealed"]
    assert pd.read_csv(world + "/dtaci_compare.csv", encoding="utf-8-sig").shape[0] == 1


def test_run_t43(world):
    assert T43.run(["DE"], world, n_boot=10)["sealed"]
    d = pd.read_csv(world + "/delta_k.csv", encoding="utf-8-sig")
    assert len(d) == len(T43.SEQ_NAMES) and "delta_k7_pp" in d
    a = pd.read_csv(world + "/aci_fallback.csv", encoding="utf-8-sig")
    assert np.isfinite(a[["delta_history_pp", "delta_outside_pp"]].to_numpy()).all()
    assert len(pd.read_csv(world + "/width_response.csv", encoding="utf-8-sig")) == 3
    assert set(pd.read_csv(world + "/median_ci_blocks.csv", encoding="utf-8-sig")["block_days"]) == set(T43.BLOCKS)


def test_run_t44(world):
    assert T44.run(["DE"], world, days=6, n_boot=10)["sealed"]
    assert len(pd.read_csv(world + "/decisions.csv", encoding="utf-8-sig")) == len(T44.SEQS)
    assert len(pd.read_csv(world + "/median_changes.csv", encoding="utf-8-sig")) == 6
