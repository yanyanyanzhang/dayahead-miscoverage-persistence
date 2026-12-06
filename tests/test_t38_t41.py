"""v9.36 任务 38、39、40、41 的单元测试：合成数据（tests/_synth_v935.py）。
python -m pytest tests/test_t38_t41.py -q"""

import numpy as np
import pandas as pd
import pytest

from posthoc import common as CM
from posthoc import t33_benchmark_frontier as T33
from posthoc import t36_forward_selection as T36
from posthoc import t38_dependence_benchmarks as T38
from posthoc import t39_holdout_be as T39
from posthoc import t40_reporting as T40
from posthoc import t41_mechanism_sim as T41
try:
    from tests import _synth_v935 as SY
    from tests.test_spci_cpid_sc import QuantileStub
except ImportError:
    import _synth_v935 as SY
    from test_spci_cpid_sc import QuantileStub


def _fit(X, y, q):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return b + np.r_[np.zeros(X.shape[1] - 24), np.full(24, 1.645)]


@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setattr(T36, "FOLD_STARTS", SY.FOLDS)
    SY.patch_frozen(monkeypatch)


@pytest.fixture(scope="module")
def dcombo():
    D, c, arr = SY.combo()
    cD, arrD = T38.compute_D("DE", "syn", D, SY.S, SY.EA, SY.N, sp_factory=QuantileStub, sc_fit=_fit, progress=False)
    return D, c, arr, cD, arrD


# ------------------------------------------------------------------ 任务 38
def test_configs_D_counts():
    cfg = T38.configs_D()
    assert sum(r["family"] == "spci" for r in cfg) == 6 and sum(r["family"] == "cpid_sc" for r in cfg) == 8


def test_compute_D_format_matches_t33(dcombo):
    D, c, arr, cD, arrD = dcombo
    for k in T38.ARR_KEYS:
        assert arrD[k].shape[1:] == arr[k].shape[1:] and arrD[k].shape[0] == 14
    assert int(arrD["test_start"]) == int(arr["test_start"])
    assert all(r["n_nan_on_V_test"] == 0 for r in cD)


def test_combine_and_reproduce_t36(patched, dcombo):
    D, c, arr, cD, arrD = dcombo
    cc, ac = T38.combine(arr, c, arrD, cD)
    assert list(dict.fromkeys(cc["family"])) == ["hour", "lag1", "spci", "cpid_sc"]
    assert ac["TR"].shape[0] == len(cc)
    _, met36, *_ = T36.evaluate_combo("DE", "syn", c, arr, "snapshot", n_boot=0)
    ch, met, comp = T38.evaluate("DE", "syn", cc, ac, n_boot=50)
    checks = []
    T38.check_t36("DE", "syn", met, pd.DataFrame(met36), checks)
    assert all(x["status"] == "一致" for x in checks) and len(checks) == 2
    cp = pd.DataFrame(comp)
    assert set(zip(cp["family"], cp["ref"])) == {("spci", "hour"), ("spci", "lag1"), ("cpid_sc", "hour"),
                                                 ("cpid_sc", "lag1"), ("lag1", "hour")}
    assert (pd.DataFrame(ch).groupby(["family", "rule"]).size() == len(SY.FOLDS)).all()


def test_check_t36_aborts_on_mismatch(patched, dcombo):
    D, c, arr, cD, arrD = dcombo
    cc, ac = T38.combine(arr, c, arrD, cD)
    _, met36, *_ = T36.evaluate_combo("DE", "syn", c, arr, "snapshot", n_boot=0)
    _, met, _ = T38.evaluate("DE", "syn", cc, ac, n_boot=0)
    bad = pd.DataFrame(met36)
    bad.loc[(bad["set"] == "hour") & (bad["rule"] == "R_IS"), "is"] *= 1.01
    with pytest.raises(SystemExit):
        T38.check_t36("DE", "syn", met, bad, [])


def _comp(k_spci, med_spci, sig_hi_spci, k_sc=0):
    out = []
    for i in range(14):
        out.append({"info_set": "snapshot", "family": "spci", "ref": "hour", "delta_pp": 1.0 if i < k_spci else 5.0,
                    "is_diff_pct": med_spci, "is_diff_lo": 0.1 if i < sig_hi_spci else -1.0, "is_diff_hi": 1.0})
        out.append({"info_set": "snapshot", "family": "cpid_sc", "ref": "hour", "delta_pp": 1.0 if i < k_sc else 6.0,
                    "is_diff_pct": 2.0, "is_diff_lo": 1.0, "is_diff_hi": 3.0})
    return out


def test_verdict_r135_cases():
    assert T38.verdict(_comp(12, -0.3, 1))["case"] == "i"
    assert T38.verdict(_comp(12, 0.5, 0))["case"] == "ii"
    assert T38.verdict(_comp(12, -0.3, 3))["case"] == "ii"
    assert T38.verdict(_comp(5, -0.3, 0))["case"] == "iii"


# ------------------------------------------------------------------ 任务 39
def _res(patched_arr, c, d_shift=0.0):
    D, _, arr = SY.combo()
    cfg = c.to_dict("records")
    rows, summ = T33.test_period_tables("BE", "syn", cfg, arr)
    _, met, _, lag, _ = T36.evaluate_combo("BE", "syn", pd.DataFrame(rows), arr, "snapshot", n_boot=50)
    return {"rows": rows, "summ": summ, "metrics": met, "lag": lag}


def test_t39_hypotheses_structure(patched):
    D, c, arr = SY.combo()
    r = _res(arr, c)
    v = T39.hypotheses({"lear_qra": r, "tft_full": r})
    assert set(v["holds"]) == {"C1", "C2", "C3", "C4"} and v["complete"]
    assert set(v["per_base"]["tft_full"]["C2"]) >= {"R_IS_delta_pp", "R_COV_delta_pp", "R_COV_cost_pct", "holds"}


def test_t39_requires_both_bases(patched):
    D, c, arr = SY.combo()
    r = _res(arr, c)
    r2 = {k: (list(v) if isinstance(v, list) else v) for k, v in r.items()}
    r2["lag"] = [dict(x, delta_lag1_pp=9.0) if x["rule"] == "R_IS" else x for x in r["lag"]]
    v = T39.hypotheses({"lear_qra": r, "tft_full": r2})
    assert v["holds"]["C4"] is False


def test_t39_market_guard():
    with pytest.raises(SystemExit):
        T39.run(["DE"], ".")


# ------------------------------------------------------------------ 任务 40
def test_t40_forward_and_boot(patched):
    D, c, arr = SY.combo()
    seqs = T40.forward_seqs(arr, c)
    _, met36, *_ = T36.evaluate_combo("DE", "syn", c, arr, "snapshot", n_boot=0)
    checks = []
    T40.check_t36("DE", "syn", seqs, pd.DataFrame(met36), checks)
    assert len(checks) == len(T40.SEQS) and all(x["status"] == "一致" for x in checks)
    sel, f = seqs[("U0", "R_B3")]
    n = len(f["iss"])
    b = T40.case_boot(f, seqs[("U0", "R_IS")][1], [np.arange(n)])
    d, *_ = T36.seq_stats(f)
    assert np.isclose(b[0, 0], d)
    ci = T40.median_ci({("a", 1): b, ("b", 2): b + 1}, {("a", 1): (1.0, 0.0), ("b", 2): (3.0, 1.0)})
    assert ci["n_cases"] == 2 and np.isclose(ci["delta_median_pp"], 2.0)


def test_t40_lag_vs_hour(patched):
    """补记 8：lag1 的代价以 hour 为参照；不重抽样时与直接比较逐位相同，且不是恒为 0。"""
    D, c, arr = SY.combo()
    seqs = T40.forward_seqs(arr, c)
    n = len(seqs[("lag1", "R_IS")][1]["iss"])
    b, pt = T40.lag_vs_hour(seqs, [np.arange(n)])
    assert b[0, 0] == pytest.approx(pt[0]) and b[0, 1] == pytest.approx(pt[1])
    f, g = seqs[("lag1", "R_IS")][1], seqs[("hour", "R_IS")][1]
    direct = 100 * ((f["iss"].sum() / f["isn"].sum()) / (g["iss"].sum() / g["isn"].sum()) - 1)
    assert pt[1] == pytest.approx(direct) and abs(pt[1]) > 0


def test_t40_side_hour_rows(patched):
    D, c, arr = SY.combo()
    sel, f = T40.forward_seqs(arr, c)[("U0", "R_IS")]
    side, hours = T40.side_hour_rows("DE", "syn", arr, sel, "U0:R_IS")
    d, *_ = T36.seq_stats(f)
    assert np.isclose(side["delta_any_pp"], d) and len(hours) == 24


def test_t40_ddnn_sensitivity(patched, monkeypatch):
    D, c, arr = SY.combo()
    monkeypatch.setattr(CM, "test_data", lambda mk, base: (D, D, SY.S, SY.EA, SY.N))
    seqs = T40.forward_seqs(arr, c)
    rows = T40.ddnn_sensitivity("DE", "syn", arr, c, seqs, [])
    r = {x["sequence"]: x for x in rows}
    d, _, _, is_ = T36.seq_stats(seqs[("U0", "R_IS")][1])
    assert r["U0:R_IS"]["n_slots_removed"] == 0                  # 合成数据没有大误差：结果与原序列相同
    assert np.isclose(r["U0:R_IS"]["delta_pp"], d) and np.isclose(r["U0:R_IS"]["is"], is_)


# ------------------------------------------------------------------ 任务 41
def test_t41_small_grid(tmp_path):
    df = T41.run_grid(sigmas=(0.0,), phis=(0.0, 0.6), seeds=(0,), steps=(0.02, 0.1, 0.5), n_eval=300)
    m, opt = T41.summarize(df)
    assert len(opt) == 4 and set(opt["gamma_lag"]) == {0.0, T41.GAMMA_LAG}
    v = T41.expectations(m, opt)
    assert set(v) >= {"E1", "E2", "E3", "consistent_with_section_2_3", "wording"}
    T41.figure(m, opt, str(tmp_path))
    assert (tmp_path / "fig_mechanism_sim.png").exists()


def test_t41_simulation_properties():
    z = T41.simulate(0.0, 0.6, 0, warm=10, n_eval=4000)
    lag1 = np.corrcoef(z[:-1, 0], z[1:, 0])[0, 1]
    assert abs(lag1 - 0.6) < 0.05 and abs(z.std() - 1) < 0.1


# ------------------------------------------------------------------ confirm_market（BE）
def test_confirm_market_be_steps():
    import confirm_market as CMK
    assert CMK.steps("BE")[-1] == "posthoc" and "evaluate" not in CMK.steps("BE")
    assert CMK.steps("FR") == CMK.STEPS and CMK.PROTOCOLS["BE"].endswith("protocol_v9.36.md")
