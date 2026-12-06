"""任务 29（v9.33 R119）与 posthoc/agaci.py 的单元测试：合成数据，不需要缓存或面板。
在项目根目录：python -m pytest tests/test_t29_v12_checks.py -q"""

import json
import os

import numpy as np
import pandas as pd
import pytest

import calib as K
import exp1 as E1
from posthoc import agaci as AG
from posthoc import common as CM
from posthoc import t20_hour_only as T20
from posthoc import t23_temporal_effect as T23
from posthoc import t28_decomposition_checks as T28
from posthoc import t29_v12_checks as T29
from test_t20_hour_only import PRM, synth
from test_t24_descriptive_checks import _fake_project

ACI_PRM = {"gamma": 0.005, "window": 182}


# ------------------------------------------------------------------ AgACI
def test_agaci_single_expert_equals_aci():
    D = synth()
    L1, U1, _ = AG.agaci(D, ACI_PRM, 200, gammas=(0.005,))
    L2, U2, _ = E1.run_method("aci_asym", ACI_PRM, D, "scaled", 200, 250)
    assert T20.same_intervals(L1, L2)[0] and T20.same_intervals(U1, U2)[0]


def test_mlpoly_moves_weight_to_better_expert():
    rng = np.random.default_rng(0)
    T = 400
    S = rng.standard_normal((T, 24))
    q = np.quantile(rng.standard_normal(200000), 0.95)
    C = np.stack([np.full((T, 24), q), np.full((T, 24), -1.0)])      # 专家 0 在真分位上，专家 1 明显偏低
    Cb, W = AG.mlpoly(C, S, 10, 0.05)
    assert np.isnan(Cb[:10]).all()
    assert W[10, 0, 0] == pytest.approx(0.5)                          # 起点等权
    assert W[-50:, :, 0].mean() > 0.9                                 # 权重移到好专家
    miss = (S[200:] > Cb[200:]).mean()
    assert abs(miss - 0.05) < 0.02


def test_mlpoly_is_causal():
    rng = np.random.default_rng(1)
    S = rng.standard_normal((300, 24))
    C = np.stack([np.full((300, 24), 1.0), np.full((300, 24), 2.0)])
    Cb1, _ = AG.mlpoly(C, S, 5, 0.05)
    S2 = S.copy()
    S2[200:] += 10                                                    # 改动未来的分数
    Cb2, _ = AG.mlpoly(C, S2, 5, 0.05)
    assert np.allclose(Cb1[:201], Cb2[:201], equal_nan=True)          # 第 200 天及以前的阈值不变


# ------------------------------------------------------------------ 嵌套结构
def test_nested_without_state_activity_equals_shared():
    D = synth()
    D2 = dict(D, G={k: (np.zeros_like(v) if k in E1.CAL_AXES else v) for k, v in D["G"].items()})
    L1, U1, _ = T29.nested(D2, PRM, 200)
    L2, U2, _ = T28.shared(D2, PRM, 200)
    assert T20.same_intervals(L1, L2)[0] and T20.same_intervals(U1, U2)[0]


def test_nested_zero_group_step_equals_hour_only():
    D = synth()
    L1, U1, _ = T29.nested(D, dict(PRM, gamma_group=0.0), 200)
    L2, U2, _ = T20.hour_only(D, PRM, 200)
    assert T20.same_intervals(L1, L2)[0] and T20.same_intervals(U1, U2)[0]


def test_nested_differs_from_shared_and_gd():
    D = synth()
    Ln, _, _ = T29.nested(D, PRM, 200)
    assert not T20.same_intervals(Ln, T28.shared(D, PRM, 200)[0])[0]
    assert not T20.same_intervals(Ln, T20.main_gd(D, PRM, 200)[0])[0]


# ------------------------------------------------------------------ 纯函数
def test_lag1_equals_task23_clustering():
    rng = np.random.default_rng(2)
    miss = rng.random((300, 24)) < 0.1
    miss[1:] |= miss[:-1] & (rng.random((299, 24)) < 0.3)             # 加入正的一阶依赖
    ok = rng.random((300, 24)) > 0.02
    miss &= ok
    d1, p01, p11 = T29.lag_delta(miss, ok, 1)
    d, q01, q11 = T23.clustering(T23.transitions(miss, ok))
    assert d1 == pytest.approx(d) and p01 == pytest.approx(q01) and p11 == pytest.approx(q11)
    assert T29.lag_delta(miss, ok, 1)[0] > T29.lag_delta(miss, ok, 5)[0]


def test_tail_miss_partition():
    y = np.array([[0.0, 5.0, 10.0, 3.0]])
    L = np.array([[1.0, 1.0, 1.0, 4.0]])
    U = np.array([[9.0, 9.0, 9.0, 2.0]])                              # 最后一个为空集
    V = np.ones_like(y, bool)
    anym, below, above, ok = T29.tail_miss(L, U, y, V)
    assert anym.tolist() == [[True, False, True, True]]
    assert below.tolist() == [[True, False, False, False]] and above.tolist() == [[False, False, True, False]]


def test_gd_summary():
    rows = [{"group": "全样本", "dev_pp": 0.6}] + [{"group": g, "dev_pp": v} for g, v in
                                                 zip(E1.CAL_AXES, (-0.1, 0.1, 0.2, 0.0, -0.1))]
    s = T29.gd_summary(rows)
    assert s["gd5_max_pp"] == pytest.approx(0.2) and s["gd_all_max_pp"] == pytest.approx(0.6) and s["overall_is_max"]


# ------------------------------------------------------------------ 端到端
def _chain(monkeypatch, tmp_path, tamper=False):
    data = _fake_project(monkeypatch, tmp_path)
    for mk in data:
        data[mk][1]["bounds"] = {"calib": (200, 230), "warmup": (230, 250), "test": (250, 420)}
        data[mk][0]["methods"] = list(data[mk][0]["methods"])
    t23 = tmp_path / "t23"
    t23.mkdir()
    T23.run(["DE", "ES", "FR"], str(t23))
    monkeypatch.setattr(CM, "latest_out", lambda task: str(t23) if task == "t23_temporal_effect" else None)
    monkeypatch.setattr(T28, "dev_scorer", lambda mk: (lambda h, g: (h - 0.1) ** 2 + (g - 0.02) ** 2))
    monkeypatch.setattr(T28, "N_BOOT", 20)
    t28 = tmp_path / "t28"
    t28.mkdir()
    T28.run(["DE", "ES", "FR"], str(t28))
    if tamper:
        f = pd.read_csv(t28 / "decomposition_all_bases.csv", encoding="utf-8-sig")
        f.loc[(f["market"] == "ES") & (f["method"] == T28.SHARED) & (f["period"] == "test"), "delta_pp"] += 0.01
        f.to_csv(t28 / "decomposition_all_bases.csv", index=False, encoding="utf-8-sig")
    dirs = {"t23_temporal_effect": str(t23), "t28_decomposition_checks": str(t28)}
    monkeypatch.setattr(CM, "latest_out", lambda task: dirs.get(task))
    return data


def test_run_end_to_end(tmp_path, monkeypatch):
    _chain(monkeypatch, tmp_path)
    out = tmp_path / "t29"
    out.mkdir()
    res = T29.run(["DE", "ES", "FR"], str(out), n_boot=20)
    for f in ("metrics_all_bases.csv", "signed_state_all.csv", "lag_tail_delta.csv", "paired_delta.csv",
              "paired_state_is.csv", "dm_tests.csv", "gain_curve.csv", "checks.csv", "agaci_info.csv",
              "verdict.json", "selection_hour_only.json", "fig_gain_curve.png"):
        assert os.path.exists(out / f), f
    ck = pd.read_csv(out / "checks.csv", encoding="utf-8-sig")
    assert (ck.loc[ck["check"] == "任务 28 Δ", "status"] == "一致").all()
    assert (ck.loc[ck["check"] == "lu.npz", "status"] == "一致").all()
    df = pd.read_csv(out / "metrics_all_bases.csv", encoding="utf-8-sig")
    rep = df[df["source"] == "replay"]
    assert set(rep["method"]) == set(T29.CORE)
    assert (df["gd_all_max_pp"] >= df["gd5_max_pp"] - 1e-12).all()
    assert (df["source"] == "lu.npz").any()                            # TFT 原运行的其余方法进入带符号覆盖表
    sg = pd.read_csv(out / "signed_state_all.csv", encoding="utf-8-sig")
    assert {"全样本", "高波动"} <= set(sg["group"])
    sp = pd.read_csv(out / "paired_state_is.csv", encoding="utf-8-sig")
    pb = sp[(sp["base"] == "tft_full") & (sp["b"] == T29.SHARED) & (sp["metric"] == "gd5_max_pp")]
    assert {"main[G_D+G_L]", "main[G_D+规则]", T29.GD, T29.HOUR, T29.ACI} <= set(pb["a"])   # 表 6 Panel B
    assert not ((sp["base"] == "lear_qra") & (sp["a"] == "main[G_D+G_L]")).any()              # 无 lu.npz 时跳过
    pr = pd.read_csv(out / "paired_delta.csv", encoding="utf-8-sig")
    assert set(pr["block"]) == set(T29.BLOCKS) and (pr["lo_pp"] <= pr["hi_pp"]).all()
    p7 = pr[pr["block"] == 7].set_index(["market", "base", "comparison"])
    p28 = pr[pr["block"] == 28].set_index(["market", "base", "comparison"])
    assert np.allclose(p7["delta_diff_pp"], p28.loc[p7.index, "delta_diff_pp"])     # 点估计与块长无关
    lg = pd.read_csv(out / "lag_tail_delta.csv", encoding="utf-8-sig")
    assert set(lg["lag"]) == set(T29.LAGS) and set(lg["tail"]) == {"any", "below", "above"}
    # 滞后 1、任一侧的 Δ 与主表一致
    a = lg[(lg["lag"] == 1) & (lg["tail"] == "any")].set_index(["market", "base", "method"])["delta_pp"]
    b = rep.set_index(["market", "base", "method"])["delta_pp"]
    assert np.allclose(a.loc[b.index], b)
    gc = pd.read_csv(out / "gain_curve.csv", encoding="utf-8-sig")
    assert set(gc["period"]) == {"calib", "pretest", "test"} and set(gc["structure"]) == {"hour_only", "shared"}
    assert gc["frozen"].any()
    # 共享截距在冻结步长处的测试期 Δ 与主表一致（同一引擎、同一步长）
    fz = gc[(gc["frozen"]) & (gc["period"] == "test") & (gc["base"] == "tft_full")].set_index("market")["delta_pp"]
    sh = rep[(rep["method"] == T29.SHARED) & (rep["base"] == "tft_full")].set_index("market")["delta_pp"]
    assert np.allclose(fz.loc[sh.index], sh)
    v = json.load(open(out / "verdict.json", encoding="utf-8"))
    assert {"a_nested", "b_agaci", "c_bridge", "d_tuning"} <= set(v)
    assert v["a_nested"]["n"] == 5                                     # DE 3 个、ES 1 个、FR 1 个组合
    assert res["n_rows"] == len(df)


def test_run_aborts_if_t28_differs(tmp_path, monkeypatch):
    _chain(monkeypatch, tmp_path, tamper=True)
    out = tmp_path / "t29"
    out.mkdir()
    with pytest.raises(SystemExit):
        T29.run(["DE", "ES", "FR"], str(out), n_boot=20)


def test_verdict_rules():
    pairs = pd.DataFrame([{"block": 7, "comparison": c, "lo_pp": lo, "hi_pp": hi, "market": "DE", "base": str(i)}
                          for i in range(5) for c, lo, hi in (("nested_vs_shared", -2, -0.5), ("agaci_vs_aci", -3, -1),
                                                              ("agaci_vs_shared", 0.5, 2))])
    rows = [{"method": T29.NESTED, "gd5_max_pp": 0.4}] * 5
    sp = pd.DataFrame([{"metric": "hv_cov_pp", "a": T29.SHARED, "b": T29.ACI, "market": "DE", "base": str(i),
                        "lo": lo, "hi": 3, "d": 1, "aci_hv_dev_pp": hv}
                       for i, (lo, hv) in enumerate(((0.5, -2.5), (0.2, -2.0), (-0.5, -1.8), (0.5, -0.5), (0.5, 1.0)))])
    gc = pd.DataFrame([{"market": "DE", "structure": "hour_only", "base": b, "period": p, "gamma_hour": g, "is": v}
                       for b, p, vals in (("lear_qra", "calib", (32.7, 32.3, 32.15, 32.18, 33.4)),
                                          ("tft_full", "test", (109.6, 108.6, 107.6, 106.4, 107.2)))
                       for g, v in zip((0.02, 0.05, 0.1, 0.2, 0.5), vals)])
    v = T29.verdict(pairs, sp, rows, gc)
    assert v["a_nested"]["wording"].startswith("adding state terms to shared feedback further lowers")
    assert v["a_nested"]["complementary_claim_allowed"] is True
    assert v["b_agaci"]["wording"].startswith("adaptive-step aggregation leaves persistence above")
    assert v["c_bridge"]["eligible"] == ["DE/0", "DE/1", "DE/2"] and v["c_bridge"]["general_claim_allowed"] is True
    assert v["d_tuning"]["by_market"][0]["test_faster"] is True
    assert v["d_tuning"]["flat_claim_allowed"] is True


def test_make_v12_tables(tmp_path, monkeypatch):
    import make_v12_tables as MV
    _chain(monkeypatch, tmp_path)
    out = tmp_path / "t29"
    out.mkdir()
    T29.run(["DE", "ES", "FR"], str(out), n_boot=20)
    MV.main(["--dir", str(out)])
    tb = out / "tables_v12"
    for f in ("table5_signed_aci.csv", "tableB6_signed_tft.csv", "tft_gd_columns.csv", "table_nested_agaci.csv",
              "hv_bridge.csv"):
        assert os.path.exists(tb / f), f
    t5 = pd.read_csv(tb / "table5_signed_aci.csv", encoding="utf-8-sig")
    assert "All slots" in t5.columns and (t5["MG-OQT largest, incl. all slots"] >= t5["MG-OQT largest, five groups"] - 0.01).all()
    assert (t5.loc[t5["base"] == "TFT", "MG-OQT config"] == "MG-OQT").all()      # TFT 上用原运行的主配置
    nt = pd.read_csv(tb / "table_nested_agaci.csv", encoding="utf-8-sig")
    assert len(nt) == 5 and {"nested_vs_shared", "agaci_vs_aci", "agaci_vs_shared"} <= set(nt.columns)
