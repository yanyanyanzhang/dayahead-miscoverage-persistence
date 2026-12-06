"""任务 24（v9.28 R114）的单元测试：合成数据，不需要缓存或面板。
在项目根目录：python -m pytest tests/test_t24_descriptive_checks.py -q"""

import os

import numpy as np
import pandas as pd
import pytest

import exp1 as E1
from posthoc import common as CM
from posthoc import t20_hour_only as T20
from posthoc import t23_temporal_effect as T23
from posthoc import t24_descriptive_checks as T24
from test_t20_hour_only import PRM, synth
from test_t23_temporal_effect import markov


# ------------------------------------------------------------------ 带符号覆盖
def test_group_rows_signs_and_tails():
    n = 1000
    y = np.zeros((n, 24))
    L, U = np.full((n, 24), -1.0), np.full((n, 24), 1.0)
    G = {"全样本": np.ones((n, 24), bool), "甲": np.zeros((n, 24), bool)}
    G["甲"][:, :12] = True
    y[:200, :12] = 5.0                                           # 甲组：前 200 天上漏 → 覆盖 80%
    y[:50, 12:] = -5.0                                           # 其他小时：前 50 天下漏 → 95%
    r = {x["group"]: x for x in T24.group_rows(L, U, y, np.ones((n, 24), bool), G, ["全样本", "甲"])}
    assert r["甲"]["dev_pp"] == pytest.approx(-10.0) and r["甲"]["above_pct"] == pytest.approx(20.0)
    assert r["甲"]["below_pct"] == 0.0
    assert r["全样本"]["dev_pp"] == pytest.approx(100 * (1 - (200 * 12 + 50 * 12) / (n * 24)) - 90)


def test_group_rows_empty_sets_counted_once():
    y = np.zeros((2, 24))
    L, U = np.full((2, 24), -1.0), np.full((2, 24), 1.0)
    L[0, 0], U[0, 0] = 1.0, -1.0                                 # 空集
    G = {"全样本": np.ones((2, 24), bool)}
    r = T24.group_rows(L, U, y, np.ones((2, 24), bool), G, ["全样本"])[0]
    assert r["empty_pct"] == pytest.approx(100 / 48) and r["below_pct"] == 0 and r["above_pct"] == 0
    assert r["picp"] == pytest.approx(47 / 48)


# ------------------------------------------------------------------ 逐小时 Δ 与合并偏差
def test_hour_transitions_add_up_to_pooled():
    m = markov(800, 0.05, 0.4, 4)
    ok = np.ones_like(m)
    ok[100, 3] = False
    H = T24.hour_transitions(m & ok, ok)
    n = T23.transitions(m & ok, ok)
    assert H.sum(axis=0).tolist() == [int(n[k].sum()) for k in ("00", "01", "10", "11")]
    assert T24._delta(*H.sum(axis=0)) == pytest.approx(T23.clustering(n)[0])


def test_heterogeneity_bias_matches_formula_for_independent_hours():
    """各小时内独立、漏覆盖率不同：合并 Δ ≈ Var_h(p_h) / [p̄(1 − p̄)]，逐小时 Δ_h 的平均 ≈ 0。"""
    rng = np.random.default_rng(0)
    p = np.linspace(0.04, 0.16, 24)
    m = rng.random((20000, 24)) < p[None, :]
    tab, s = T24.per_hour(m, np.ones_like(m))
    theory = 100 * p.var() / (p.mean() * (1 - p.mean()))
    assert s["heterogeneity_bias_pp"] == pytest.approx(theory, rel=0.05)
    assert s["delta_pooled_pp"] == pytest.approx(theory, abs=0.3)
    assert abs(s["delta_h_mean_pp"]) < 0.3 and len(tab) == 24


def test_heterogeneity_bias_zero_for_equal_rates():
    m = markov(3000, 0.1, 0.1, 5)
    _, s = T24.per_hour(m, np.ones_like(m))
    assert abs(s["heterogeneity_bias_pp"]) < 0.05


# ------------------------------------------------------------------ 逐日表与成对比较
def test_day_stats_matches_metrics():
    D = synth()
    L, U, _ = T20.main_gd(D, PRM, 200)
    sl = slice(250, None)
    y, V = D["y"][sl], D["exists"][sl]
    G = {g: v[sl] for g, v in D["G"].items()}
    groups = [g for g in E1.GD if g in G]
    t = T24.day_table(L[sl], U[sl], y, V, G, groups)
    r, daily = T20.metrics("DE", "TFT", "x", L[sl], U[sl], y, V, G)
    s = T24.day_stats(t)
    assert s["gd_max_pp"] == pytest.approx(r["wgce_gd_pp"], abs=1e-9)
    assert s["is"] == pytest.approx(r["is"], rel=1e-9) and s["mpiw"] == pytest.approx(r["mpiw"], rel=1e-9)


def test_paired_day_identity_and_sign():
    D = synth()
    sl = slice(250, None)
    y, V = D["y"][sl], D["exists"][sl]
    G = {g: v[sl] for g, v in D["G"].items()}
    groups = [g for g in E1.GD if g in G]
    Lm, Um, _ = T20.main_gd(D, PRM, 200)
    tm = T24.day_table(Lm[sl], Um[sl], y, V, G, groups)
    tw = T24.day_table(Lm[sl] - 5, Um[sl] + 5, y, V, G, groups)  # 每侧加宽 5
    boots = E1.boot_sets(len(y), 100, 7, seed=0)
    same = T24.paired_day(tm, tm, boots)
    assert all(v == (0.0, 0.0, 0.0) for v in same.values())
    d = T24.paired_day(tw, tm, boots)
    assert d["mpiw"][0] == pytest.approx(10.0) and d["mpiw"][1] == pytest.approx(10.0)


# ------------------------------------------------------------------ 端到端：先跑任务 23，再跑任务 24 并与之核对
def _fake_project(monkeypatch, tmp_path):
    from posthoc import t21_hour_tuned as T21
    n, s, ea = 420, 200, 250
    chosen = {E1.MAIN: dict(PRM), "mgoqt_dual_asym": dict(PRM), "aci_asym": {"gamma": 0.005, "window": 182},
              "rolling_cqr_asym": {"window": 182}}
    data = {}
    for mk, seed in (("DE", 0), ("ES", 1), ("FR", 2)):
        D = synth(n, seed)
        D["days"] = pd.date_range("2021-01-01", periods=n, freq="D")
        Lm, Um, _ = T20.main_gd(D, PRM, s)
        La, Ua, _ = E1.run_method("aci_asym", chosen["aci_asym"], D, "scaled", s, ea)
        Lr, Ur, _ = E1.run_method("rolling_cqr_asym", chosen["rolling_cqr_asym"], D, "scaled", s, ea)
        lu = {"methods": ["raw", "aci_asym", "rolling_cqr_asym", "main[G_D]", "main[G_D+规则]", "main[G_D+G_L]"],
              "L": np.stack([D["lo"][ea:], La[ea:], Lr[ea:], Lm[ea:], Lm[ea:] - 0.1, Lm[ea:]]),
              "U": np.stack([D["hi"][ea:], Ua[ea:], Ur[ea:], Um[ea:], Um[ea:] + 0.1, Um[ea:]]),
              "y": D["y"][ea:], "exists": D["exists"][ea:], "days": pd.DatetimeIndex(D["days"][ea:]), "path": mk}
        data[mk] = (lu, dict(D, bounds={"calib": (s, ea), "test": (ea, n)}))

    def find_original(base, mk, tag):
        if base != "tft_full":
            raise SystemExit("没有带 lu.npz 的运行目录")
        return mk

    monkeypatch.setattr(CM, "find_original", find_original)
    monkeypatch.setattr(CM, "load_lu", lambda mk: data[mk][0])
    monkeypatch.setattr(CM, "test_data", lambda mk, method="lear_qra", info_set="snapshot":
                        (data[mk][1], dict(data[mk][1]), s, ea, n))
    monkeypatch.setattr(T20, "_frozen", lambda mk: chosen)
    monkeypatch.setattr(T21, "select_all", lambda mks: {mk: {"gamma_hour": 0.2} for mk in mks})
    monkeypatch.setattr(T23, "N_BOOT", 40)
    monkeypatch.setattr(T24, "BASES", {"DE": ("lear_qra", "tft_full", "tcn_full"), "ES": ("tft_full",),
                                       "FR": ("tft_full",)})
    monkeypatch.setattr(T24, "LOGGED", {})
    return data


def test_run_end_to_end(tmp_path, monkeypatch):
    _fake_project(monkeypatch, tmp_path)
    t23_dir = tmp_path / "t23"
    t23_dir.mkdir()
    T23.run(["DE", "ES", "FR"], str(t23_dir))
    monkeypatch.setattr(CM, "latest_out", lambda task: str(t23_dir) if task == "t23_temporal_effect" else None)
    out = tmp_path / "t24"
    out.mkdir()
    res = T24.run(["DE", "ES", "FR"], str(out), n_boot=40)
    for f in ("signed_state_by_base.csv", "signed_state_tft_methods.csv", "per_hour_delta.csv",
              "per_hour_summary.csv", "paired_delta_blocks.csv", "cost_vs_shared.csv", "checks.csv",
              "aci_clipping.csv", "summary.json"):
        assert os.path.exists(out / f), f
    ck = pd.read_csv(out / "checks.csv")
    assert (ck.loc[ck["check"] == "任务 23 paired.csv（块长 7）", "status"] == "一致").all()
    assert (ck.loc[ck["check"] == "lu.npz", "status"] == "一致").all()
    assert ck["status"].str.contains("无原运行 lu.npz").any()                   # tcn_full 无 lu：记录、不中止
    pr = pd.read_csv(out / "paired_delta_blocks.csv")
    assert set(pr["block"]) == set(T24.BLOCKS) and (pr["lo_pp"] <= pr["hi_pp"]).all()
    assert {"shared_vs_hour_tuned", "gd_vs_shared", "rule_vs_shared"} <= set(pr["comparison"])
    p7 = pr[pr["block"] == 7].set_index(["market", "comparison"])
    p14 = pr[pr["block"] == 14].set_index(["market", "comparison"])
    assert np.allclose(p7["delta_diff_pp"], p14.loc[p7.index, "delta_diff_pp"])  # 点估计与块长无关
    cs = pd.read_csv(out / "cost_vs_shared.csv")
    assert set(cs["a"]) == set(T24.COST_VS_SHARED) and (cs["d_is_lo"] <= cs["d_is_hi"]).all()
    sb = pd.read_csv(out / "signed_state_by_base.csv")
    assert {("DE", "lear_qra"), ("DE", "tft_full")} <= set(map(tuple, sb[["market", "base"]].drop_duplicates().values))
    assert res["n_logged_mismatches"] == 0


def test_run_aborts_if_t23_differs(tmp_path, monkeypatch):
    _fake_project(monkeypatch, tmp_path)
    t23_dir = tmp_path / "t23"
    t23_dir.mkdir()
    T23.run(["DE", "ES", "FR"], str(t23_dir))
    p = pd.read_csv(t23_dir / "paired.csv", encoding="utf-8-sig")
    p.loc[0, "hi_pp"] += 0.5
    p.to_csv(t23_dir / "paired.csv", index=False, encoding="utf-8-sig")
    monkeypatch.setattr(CM, "latest_out", lambda task: str(t23_dir))
    out = tmp_path / "t24"
    out.mkdir()
    with pytest.raises(SystemExit):
        T24.run(["DE", "ES", "FR"], str(out), n_boot=40)
