"""任务 32（v9.34 R122）的单元测试：合成数据。在项目根目录：python -m pytest tests/test_t32_pareto_frontier.py -q"""

import json
import os

import numpy as np
import pandas as pd
import pytest

from posthoc import common as CM
from posthoc import t23_temporal_effect as T23
from posthoc import t29_v12_checks as T29
from posthoc import t32_pareto_frontier as T32
from test_t29_v12_checks import _chain


# ------------------------------------------------------------------ 纯函数
def test_stats_matches_task23():
    rng = np.random.default_rng(0)
    miss = rng.random((200, 24)) < 0.1
    miss[1:] |= miss[:-1] & (rng.random((199, 24)) < 0.3)
    ok = np.ones_like(miss)
    tr = T23.transitions(miss, ok)
    TR = np.stack([tr[k] for k in T32.KEYS])[None].astype(float)
    ISS, ISN = np.full((1, 200), 10.0), np.full((1, 200), 24.0)
    d, i = T32.stats(TR, ISS, ISN)
    assert d[0] == pytest.approx(100 * T23.clustering(tr)[0]) and i[0] == pytest.approx(10 / 24)


def test_pick_costs_and_front():
    delta = np.array([9.0, 5.0, 1.0, 6.0, 3.0])
    is_ = np.array([100.0, 101.0, 104.0, 100.5, 102.0])
    fam = np.array(["hour", "hour", "hour", "shared", "shared"])
    assert T32.pick(delta, is_, fam == "hour", 4.0) == 2
    assert T32.pick(delta, is_, fam == "shared", 2.0) is None
    c = T32.costs(delta, is_, fam, (4.0, 2.0))
    assert c[("union", None)] == pytest.approx(0.0)
    assert c[("hour", 4.0)] == pytest.approx(4.0) and c[("shared", 4.0)] == pytest.approx(2.0)
    assert np.isnan(c[("shared", 2.0)]) and np.isnan(c[("gd", 4.0)])
    assert T32.front(delta, is_) == [0, 3, 1, 4, 2]


def test_negative_delta_counts_as_dependence():
    delta = np.array([6.0, -3.0, 1.5])
    is_ = np.array([100.0, 101.0, 103.0])
    fam = np.array(["hour", "hour", "hour"])
    assert T32.pick(delta, is_, fam == "hour", 2.0) == 2          # Δ = −3 的过度修正不算达到 |Δ| ≤ 2
    assert T32.pick(delta, is_, fam == "hour", 4.0) == 1
    assert T32.front(delta, is_) == [0, 1, 2]


def test_halves_alternate():
    a, b = T32.halves(100, 28)
    assert a[:28].all() and not a[28:56].any() and a[56:84].all() and (a ^ b).all()


def test_crossfit_removes_selection_optimism():
    """一个族只有一个配置，另一个族有很多纯噪声配置：样本内包络偏向后者，交叉拟合不应如此。"""
    rng = np.random.default_rng(3)
    n, C = 560, 41
    TR = np.zeros((C, 4, n))
    TR[:, 0], TR[:, 1], TR[:, 2], TR[:, 3] = 20, 2, 2, 0.3         # 所有配置的 Δ 相同（约 4.2 pp）
    ISS = 100 + rng.normal(0, 8, (C, n))                             # 期望 IS 相同，只有噪声
    ISN = np.ones((C, n))
    fam = np.array(["hour"] + ["shared"] * (C - 1))
    d0, i0 = T32.stats(TR, ISS, ISN)
    c_in = T32.costs(d0, i0, fam, (10.0,))
    cf = T32.crossfit(TR, ISS, ISN, fam, (10.0,))
    assert c_in[("shared", 10.0)] <= c_in[("hour", 10.0)]          # 样本内：配置多的族占便宜
    assert cf[("shared", 10.0)]["cost"] >= c_in[("shared", 10.0)]   # 交叉拟合：乐观被去掉


# ------------------------------------------------------------------ 端到端
def _t29(monkeypatch, tmp_path):
    _chain(monkeypatch, tmp_path)
    out29 = tmp_path / "t29"
    out29.mkdir()
    T29.run(["DE", "ES", "FR"], str(out29), n_boot=10)
    dirs = {"t29_v12_checks": str(out29)}
    old = CM.latest_out
    monkeypatch.setattr(CM, "latest_out", lambda task: dirs.get(task) or old(task))
    return out29


def test_run_end_to_end(tmp_path, monkeypatch):
    _t29(monkeypatch, tmp_path)
    monkeypatch.setattr(T32, "H", (0.05, 0.2))
    monkeypatch.setattr(T32, "G", (0.01, 0.05))
    out = tmp_path / "t32"
    out.mkdir()
    res = T32.run(["DE", "ES", "FR"], str(out), n_boot=30)
    for f in ("pareto_configs.csv", "pareto_costs.csv", "pareto_comparisons.csv", "checks.csv", "verdict.json",
              "fig_pareto_fronts.png"):
        assert os.path.exists(out / f), f
    ck = pd.read_csv(out / "checks.csv", encoding="utf-8-sig")
    assert (ck.loc[ck["check"] == "任务 29 Δ 与 IS", "status"] == "一致").all() and len(ck) == 5 * 4
    cf = pd.read_csv(out / "pareto_configs.csv", encoding="utf-8-sig")
    assert set(cf["family"]) == set(T32.FAMILIES)
    g = cf[(cf["market"] == "DE") & (cf["base"] == "tft_full")]
    assert (g["family"] == "hour").sum() == 3                       # H ∪ {选定 0.2, 冻结 0.1}
    assert (g["family"] == "shared").sum() == 3 * 3                 # × (G ∪ {冻结 0.02})
    assert g["frozen"].sum() == 4
    cs = pd.read_csv(out / "pareto_costs.csv", encoding="utf-8-sig")
    u = cs[(cs["family"] == "union") & (cs["target"] == "none")]
    assert np.allclose(u["cost_insample_pct"], 0.0)
    cp = pd.read_csv(out / "pareto_comparisons.csv", encoding="utf-8-sig")
    assert len(cp) == 5 * len(T32.COMPARE) * len(T32.TARGETS)
    v = json.load(open(out / "verdict.json", encoding="utf-8"))
    assert {"a_cost_union_d4", "a_cost_union_d2", "b_is_optimum_not_independent", "c_d_structure"} <= set(v)
    assert set(v["c_d_structure"]["shared_vs_hour_d4"]) == {"DE", "ES", "FR"}
    assert res["n_configs"] == len(cf)


def test_aborts_if_t29_differs(tmp_path, monkeypatch):
    out29 = _t29(monkeypatch, tmp_path)
    f = pd.read_csv(out29 / "metrics_all_bases.csv", encoding="utf-8-sig")
    f.loc[(f["market"] == "DE") & (f["method"] == T29.NESTED), "is"] += 0.01
    f.to_csv(out29 / "metrics_all_bases.csv", index=False, encoding="utf-8-sig")
    monkeypatch.setattr(T32, "H", (0.05,))
    monkeypatch.setattr(T32, "G", (0.01,))
    out = tmp_path / "t32"
    out.mkdir()
    with pytest.raises(SystemExit):
        T32.run(["DE", "ES", "FR"], str(out), n_boot=10)


def test_verdict_rules():
    summ = [{"family": "union", "target": t, "market": "DE", "base": str(i), "cost_crossfit_pct": c,
             "delta_eval_crossfit_pp": de}
            for i in range(14) for t, c, de in (("none", 0.0, 4.0 if i < 11 else 1.0), (4.0, 0.5, 3.0), (2.0, 2.0, 1.5))]
    comps = [{"market": mk, "base": str(i), "a": a, "b": b, "target": d, "diff_crossfit_pp_is": -0.5, "lo": -1.0,
              "hi": -0.1 if (mk == "DE" or i == 0) else 0.3}
             for mk, n in (("DE", 6), ("ES", 6), ("FR", 2)) for i in range(n) for a, b in T32.COMPARE for d in T32.TARGETS]
    v = T32.verdict(summ, comps)
    assert v["a_cost_union_d2"]["median_pct"] == pytest.approx(2.0)
    assert v["b_is_optimum_not_independent"]["n_delta_eval_ge_2"] == 11
    assert v["c_d_structure"]["shared_vs_hour_d4"]["DE"]["wording"] == "shared lowers the cost"
    assert v["c_d_structure"]["shared_vs_hour_d4"]["ES"]["wording"] == "no consistent difference"
    assert v["c_d_structure"]["shared_vs_hour_d4"]["FR"]["need"] == 2
