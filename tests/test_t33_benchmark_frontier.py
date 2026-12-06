"""任务 33（v9.35 R124）的单元测试：合成数据，不需要缓存、面板或冻结文件。
在项目根目录：python -m pytest tests/test_t33_benchmark_frontier.py -q
"""

import numpy as np
import pandas as pd
import pytest

import exp1 as E1
from posthoc import t32_pareto_frontier as T32
from posthoc import t33_benchmark_frontier as T33
from posthoc import t23_temporal_effect as T23

DE = dict(prm={"gamma_hour": 0.1, "gamma_group": 0.02, "window": 182}, sel_h=0.1,
          aci={"gamma": 0.005, "window": 365}, cpid={"lr": 0.02, "KI": 0.0}, roll={"window": 365})
ES = dict(prm={"gamma_hour": 0.02, "gamma_group": 0.05, "window": 182}, sel_h=0.05,
          aci={"gamma": 0.001, "window": 365}, cpid={"lr": 0.05, "KI": 0.0}, roll={"window": 365})


def _cfg(p):
    return T33.configs(p["prm"], p["sel_h"], p["aci"], p["cpid"], p["roll"])


# ------------------------------------------------------------------ 配置表
@pytest.mark.parametrize("p", [DE, ES])
def test_config_counts_and_frozen(p):
    cfg = _cfg(p)
    fam = pd.Series([r["family"] for r in cfg]).value_counts().to_dict()
    assert fam == {"hour": 7, "shared": 42, "gd": 42, "nested": 42, "aci": 32, "cpid": 14, "rolling_cqr": 4,
                   "agaci": 1, "lag1": 42, "hour_fine": 15}
    assert sum(r["in_u0"] for r in cfg) == 184 and sum(r["in_u1"] for r in cfg) == 226
    assert [r["idx"] for r in cfg] == list(range(len(cfg)))
    kinds = {(r["family"], r["frozen_kind"]) for r in cfg if r["frozen"]}
    assert {("cpid", "tuned"), ("cpid", "author"), ("aci", "frozen"), ("rolling_cqr", "frozen"),
            ("agaci", "frozen"), ("hour", "selected")} <= kinds
    assert not any(r["in_u0"] or r["in_u1"] for r in cfg if r["family"] == "hour_fine")
    assert not any(r["in_u0"] for r in cfg if r["family"] == "lag1")


def test_frozen_outside_grid_aborts():
    p = dict(DE, aci={"gamma": 0.003, "window": 365})
    with pytest.raises(SystemExit):
        _cfg(p)


# ------------------------------------------------------------------ 窗口与统计量
def _rand_LU(n=300, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.standard_normal((n, 24))
    b = np.cumsum(rng.standard_normal(n)) * 0.05
    L, U = b[:, None] - 1.6 + 0 * y, b[:, None] + 1.6 + 0 * y
    V = np.ones((n, 24), bool)
    V[10, 3] = False
    return L, U, y, V


def test_window_equals_direct_slice():
    L, U, y, V = _rand_LU()
    full = T33.day_block(L, U, y, V)
    a = 120
    tr, iss, isn = T33.window(full["tr"][None], full["iss"][None], full["isn"][None], a, L.shape[0])
    direct = T33.day_block(L[a:], U[a:], y[a:], V[a:])
    assert np.array_equal(tr[0], direct["tr"]) and np.allclose(iss[0], direct["iss"])
    assert np.array_equal(isn[0], direct["isn"])
    d1 = T33.stats(tr, iss, isn)
    d2 = T32.stats(direct["tr"][None].astype(float), direct["iss"][None], direct["isn"][None].astype(float))
    assert np.allclose(d1[0], d2[0]) and np.allclose(d1[3], d2[1])


def test_day_block_matches_t23():
    L, U, y, V = _rand_LU(seed=3)
    b = T33.day_block(L, U, y, V)
    miss, ok = T23.miss_matrix(L, U, y, V)
    tr = T23.transitions(miss, ok)
    assert np.array_equal(b["any"], miss)
    for i, k in enumerate(T33.KEYS):
        assert np.array_equal(b["tr"][i], tr[k])
    assert np.isnan(b["width"][10, 3]) and np.allclose(b["width"][0, 0], 3.2)


def test_crossfit_reproduces_t32_on_oqt_families():
    rng = np.random.default_rng(1)
    fam = np.array(["hour"] * 3 + ["shared"] * 4 + ["gd"] * 4 + ["nested"] * 4)
    C, n = len(fam), 400
    TR = rng.integers(0, 30, (C, 4, n)).astype(float)
    ISS = rng.uniform(80, 120, (C, n)) * 24
    ISN = np.full((C, n), 24.0)
    a = T32.crossfit(TR, ISS, ISN, fam)
    b = T33.crossfit(TR, ISS, ISN, fam)
    for f in T32.FAMILIES + ("union",):
        for d in (None,) + T32.TARGETS:
            k33 = ("U0" if f == "union" else f, d)
            assert np.isclose(a[(f, d)]["cost"], b[k33]["cost"], equal_nan=True)
            assert np.isclose(a[(f, d)]["delta_eval"], b[k33]["delta_eval"], equal_nan=True)


def test_reference_is_u0_even_for_lag1():
    fam = np.array(["hour", "aci", "lag1"])
    TR = np.zeros((3, 4, 56))
    TR[:, 0, :] = 20
    TR[:, 1, :] = 2
    TR[:, 2, :] = 2
    TR[:, 3, :] = 1
    ISS = np.stack([np.full(56, 110.0), np.full(56, 105.0), np.full(56, 100.0)])
    ISN = np.ones((3, 56))
    ins = T33.insample(TR, ISS, ISN, fam)
    assert ins[("U0", None)]["idx"] == 1 and ins[("U1", None)]["idx"] == 2
    assert ins[("lag1", None)]["cost"] < 0                    # lag1 比 U0 最优还好时代价为负


# ------------------------------------------------------------------ 一个合成组合的完整流程
def synth(n=420, seed=0):
    rng = np.random.default_rng(seed)
    bias = np.zeros(n)
    for t in range(1, n):
        bias[t] = 0.9 * bias[t - 1] + 0.5 * rng.standard_normal()
    state = rng.random((n, 24)) < 0.25
    med = 50 + 5 * np.sin(np.arange(24) / 24 * 2 * np.pi)[None, :] + np.zeros((n, 1))
    y = med + bias[:, None] + np.where(state, 2.0, 1.0) * rng.standard_normal((n, 24))
    G = {k: np.zeros((n, 24), bool) for k in E1.CAL_AXES}
    G["高波动"] = state
    G["全样本"] = np.ones((n, 24), bool)
    return {"lo": med - 1.645, "hi": med + 1.645, "med": med, "y": y, "eps": 0.01,
            "exists": np.ones((n, 24), bool), "G": G, "horizon": n,
            "days": pd.date_range("2020-01-01", periods=n, freq="D")}


@pytest.fixture
def patched(monkeypatch):
    chosen = {"aci_asym": dict(DE["aci"]), "rolling_cqr_asym": dict(DE["roll"]), E1.MAIN: dict(DE["prm"])}
    monkeypatch.setattr(T33, "frozen_params", lambda mk: (chosen, chosen[E1.MAIN], dict(DE["cpid"])))
    return chosen


def test_compute_combo_end_to_end(patched):
    D = synth()
    s, ea, ee = 200, 300, 420
    cfg, arr = T33.compute_combo("DE", "syn", D, s, ea, ee, 0.1, G=D["G"], progress=False)
    C, n = len(cfg), ee - s
    assert arr["TR"].shape == (C, 4, n) and arr["miss_any"].shape == (C, n, 24) and arr["width"].dtype == np.float32
    assert int(arr["test_start"]) == ea - s and arr["days"][0] == "2020-07-19"
    assert len(arr["lag_rows"]) == 42 and arr["lag_theta"].shape == (42, n, 4)
    assert arr["raw_TR"].shape == (4, n)
    rows, summ = T33.test_period_tables("DE", "syn", cfg, arr)
    sm = pd.DataFrame(summ)
    assert set(sm["set"]) >= {"U0", "U1", "aci", "cpid", "lag1", "hour_fine"}
    u0 = sm[(sm["set"] == "U0") & (sm["target"] == "none")].iloc[0]
    assert u0["n_configs"] == 184 and np.isfinite(u0["delta_eval_crossfit_pp"])
    # 配置行的测试期 Δ 与直接在测试期上重算一致
    r = [x for x in rows if x["family"] == "aci" and x["frozen"]][0]
    L, U, _ = T33.run_config(D, "DE", patched, patched[E1.MAIN], s, ea, r)
    miss, ok = T23.miss_matrix(L[ea:ee], U[ea:ee], D["y"][ea:ee], D["exists"][ea:ee])
    assert np.isclose(r["delta_pp"], 100 * T23.clustering(T23.transitions(miss, ok))[0])


def test_lag_zero_check_passes(patched):
    D = synth()
    checks = []
    T33.check_lag_zero("DE", "syn", D, patched[E1.MAIN], 200, 0.1, checks)
    assert checks[-1]["status"] == "一致"


# ------------------------------------------------------------------ 报告规则
def _summ(delta_aci, delta_cpid, cov_aci, cost=0.5):
    out = []
    for i in range(14):
        base = "tft_full" if i < 3 else f"b{i}"
        mk = ("DE", "ES", "FR")[i % 3] if i < 3 else "DE"
        for st, de, cv in (("aci", delta_aci, cov_aci), ("cpid", delta_cpid, 80.0), ("U0", 5.0, 85.0)):
            out.append({"market": mk, "base": base, "set": st, "target": "none", "delta_eval_crossfit_pp": de,
                        "cov_after_miss_eval_pct": cv, "cost_crossfit_pct": 0.0})
        for d in T33.TARGETS:
            out.append({"market": mk, "base": base, "set": "U0", "target": d, "delta_eval_crossfit_pp": d,
                        "cov_after_miss_eval_pct": np.nan, "cost_crossfit_pct": cost})
    return out


def test_verdict_rules():
    v = T33.verdict(_summ(5.0, 4.0, 82.0))
    assert v["rule1_k_aci"]["holds"] and v["rule1_k_cpid"]["holds"]
    assert v["rule1_wording"].startswith("under every benchmark")
    assert v["rule3_highlight1"]["variant"] == "tuned ACI" and v["n_combos"] == 14
    v = T33.verdict(_summ(1.0, 4.0, 88.0))
    assert not v["rule1_k_aci"]["holds"] and v["rule1_wording"].startswith("under the calibrators as typically")
    assert v["rule3_highlight1"]["variant"].startswith("ACI as typically")
    nb = T33.numbers(_summ(5.0, 4.0, 82.0), T33.verdict(_summ(5.0, 4.0, 82.0)))
    assert nb["N_families_U0"] == 8 and nb["x_median_delta_at_is_opt_crossfit_U0_pp"] == 5.0
