"""任务 23（v9.27 R113）的单元测试：合成数据，不需要缓存或面板。
在项目根目录：python -m pytest tests/test_t23_temporal_effect.py -q"""

import json
import os

import numpy as np
import pandas as pd
import pytest

import calib as K
import exp1 as E1
from posthoc import common as CM
from posthoc import t20_hour_only as T20
from posthoc import t23_temporal_effect as T23
from test_t20_hour_only import PRM, synth


def markov(n, p01, p11, seed):
    """每个小时一条两状态马尔可夫链：已知 p01、p11。"""
    rng = np.random.default_rng(seed)
    m = np.zeros((n, 24), bool)
    m[0] = rng.random(24) < 0.1
    for d in range(1, n):
        p = np.where(m[d - 1], p11, p01)
        m[d] = rng.random(24) < p
    return m


# ------------------------------------------------------------------ 效应量
def test_independent_misses_give_zero_clustering():
    m = markov(3000, 0.1, 0.1, 0)
    d, p01, p11 = T23.clustering(T23.transitions(m, np.ones_like(m)))
    assert abs(d) < 0.015 and abs(p01 - 0.1) < 0.01


def test_markov_clustering_recovers_known_value():
    m = markov(3000, 0.05, 0.40, 1)
    d, p01, p11 = T23.clustering(T23.transitions(m, np.ones_like(m)))
    assert abs(p01 - 0.05) < 0.01 and abs(p11 - 0.40) < 0.03 and abs(d - 0.35) < 0.03


def test_transitions_need_two_valid_days():
    m = np.zeros((4, 24), bool)
    ok = np.ones((4, 24), bool)
    m[1, 0] = m[2, 0] = True
    n = T23.transitions(m, ok)
    assert n["01"][1] == 1 and n["11"][2] == 1 and n["10"][3] == 1
    ok[2, 0] = False                                           # 第 2 天无效：1→2、2→3 两个转移都不计
    n = T23.transitions(m & ok, ok)
    assert n["11"].sum() == 0 and n["10"][3] == 0 and n["01"][1] == 1
    assert sum(v.sum() for v in n.values()) == 3 * 24 - 2


def test_mean_run_and_invalid_days_break_runs():
    m = np.zeros((6, 24), bool)
    ok = np.ones((6, 24), bool)
    m[1:4, 0] = True                                           # 一段长 3
    m[0, 1] = m[2, 1] = True                                   # 两段长 1
    assert T23.mean_run(m, ok) == pytest.approx(5 / 3)
    ok[2, 0] = False
    m2 = m & ok                                                # 无效日把长 3 的一段切成 1 + 1
    assert T23.mean_run(m2, ok) == pytest.approx(4 / 4)


def test_miss_matrix_set_semantics():
    y = np.full((2, 24), 50.0)
    L = np.full((2, 24), 40.0)
    U = np.full((2, 24), 60.0)
    L[0, 0], U[0, 0] = 55.0, 45.0                              # 空区间：算漏覆盖
    L[1, 1] = np.nan                                           # 端点缺失：不计入有效
    miss, ok = T23.miss_matrix(L, U, y, np.ones((2, 24), bool))
    assert miss[0, 0] and ok[0, 0] and not ok[1, 1] and miss.sum() == 1


# ------------------------------------------------------------------ 成对区间
def test_paired_ci():
    a = T23.transitions(markov(1500, 0.05, 0.40, 2), np.ones((1500, 24), bool))
    b = T23.transitions(markov(1500, 0.10, 0.10, 3), np.ones((1500, 24), bool))
    boots = E1.boot_sets(1500, 300, 7, seed=0)
    assert T23.paired_ci(a, a, boots) == (0.0, 0.0, 0.0)
    d, lo, hi = T23.paired_ci(a, b, boots)
    assert lo > 0 and lo <= d <= hi


# ------------------------------------------------------------------ 共享截距对照
def test_shared_intercept_definition():
    D = synth()
    Ls, Us, _ = T23.shared_intercept(D, PRM, 200)
    sc = E1.make_score(D, "scaled", E1.MAIN)
    L2, U2, _ = K.calibrate("mgoqt_pooled", sc, start=200, groups={"任意名": D["G"]["全样本"]},
                            gamma_hour=0.1, gamma_group=0.02, window=182)
    assert T20.same_intervals(Ls, L2)[0] and T20.same_intervals(Us, U2)[0]
    D2 = dict(D, G={k: (~v if k != "全样本" else v) for k, v in D["G"].items()})
    assert T20.same_intervals(T23.shared_intercept(D2, PRM, 200)[0], Ls)[0]   # 不使用任何状态组
    Lh, _, _ = T20.hour_only(D, PRM, 200)
    assert not T20.same_intervals(Lh, Ls)[0]                                   # 与只含小时项不同


# ------------------------------------------------------------------ 判定规则
def test_verdict_rules():
    c = lambda q1, q2: {"Q1": q1, "Q2": q2}  # noqa: E731
    v = T23.verdict({"DE": c((-0.05, -0.08, -0.02), (0.04, 0.01, 0.07)),
                     "ES": c((-0.03, -0.06, -0.01), (0.03, 0.005, 0.06)),
                     "FR": c((-0.01, -0.04, 0.02), (0.00, -0.02, 0.02))})
    assert v["Q1"]["verdict"] == "时间优势是实际效应" and v["Q2"]["verdict"] == "状态项在共享反馈之外有贡献"
    v = T23.verdict({"DE": c((-0.01, -0.04, 0.02), (0.00, -0.02, 0.02)),
                     "ES": c((0.01, -0.02, 0.03), (-0.01, -0.03, 0.01)),
                     "FR": c((-0.05, -0.08, -0.02), (0.04, 0.01, 0.07))})
    assert v["Q1"]["verdict"] == "时间优势未得到效应量支持" and v["Q2"]["verdict"] == "时间优势来自跨小时的共享反馈"
    v = T23.verdict({"DE": c((-0.05, -0.08, -0.02), (0.04, 0.01, 0.07)),
                     "ES": c((-0.05, -0.08, -0.02), (0.00, -0.02, 0.02))})
    assert v["majority"] == 2 and v["Q2"]["verdict"] == "混合"


# ------------------------------------------------------------------ 端到端
def test_run_end_to_end(tmp_path, monkeypatch):
    from posthoc import t21_hour_tuned as T21
    n, s, ea = 420, 200, 250
    chosen = {E1.MAIN: dict(PRM), "aci_asym": {"gamma": 0.005, "window": 182}}
    data = {}
    for mk, seed in (("DE", 0), ("ES", 1), ("FR", 2)):
        D = synth(n, seed)
        D["days"] = pd.date_range("2021-01-01", periods=n, freq="D")
        Lm, Um, _ = T20.main_gd(D, PRM, s)
        La, Ua, _ = E1.run_method("aci_asym", chosen["aci_asym"], D, "scaled", s, ea)
        lu = {"methods": ["raw", "aci_asym", "main[G_D]", "main[G_D+G_L]"],
              "L": np.stack([D["lo"][ea:], La[ea:], Lm[ea:], Lm[ea:]]),
              "U": np.stack([D["hi"][ea:], Ua[ea:], Um[ea:], Um[ea:]]),
              "y": D["y"][ea:], "exists": D["exists"][ea:], "days": pd.DatetimeIndex(D["days"][ea:]), "path": mk}
        data[mk] = (lu, dict(D, bounds={"calib": (s, ea), "test": (ea, n)}))
    monkeypatch.setattr(CM, "find_original", lambda base, mk, tag: mk)
    monkeypatch.setattr(CM, "load_lu", lambda mk: data[mk][0])
    monkeypatch.setattr(CM, "test_data", lambda mk, method="lear_qra", info_set="snapshot":
                        (data[mk][1], dict(data[mk][1]), s, ea, n))
    monkeypatch.setattr(T20, "_frozen", lambda mk: chosen)
    monkeypatch.setattr(T21, "select_all", lambda mks: {mk: {"gamma_hour": 0.2} for mk in mks})
    monkeypatch.setattr(T23, "N_BOOT", 50)
    res = T23.run(["DE", "ES", "FR"], str(tmp_path))
    df = pd.read_csv(tmp_path / "frontier.csv")
    assert {"oqt_shared", "oqt_hour", "oqt_hour_tuned", "main[G_D+G_L]", "aci_asym"} <= set(df["method"])
    assert (df["method"].str.startswith("oqt_hour[γ=").groupby(df["market"]).sum() == len(T20.GRID)).all()
    cp = pd.read_csv(tmp_path / "paired.csv")
    assert set(cp["comparison"]) == {"Q1", "Q2", "hour_frozen", "hour_tuned"} and (cp["lo_pp"] <= cp["hi_pp"]).all()
    v = json.load(open(tmp_path / "verdict.json", encoding="utf-8"))
    assert set(res) == {"Q1", "Q2"} and v["selected_gamma_hour"]["DE"] == 0.2
    assert os.path.exists(tmp_path / "fig_frontier.png") and os.path.exists(tmp_path / "fig_frontier.pdf")
    # 合成数据中 main[G_D] 与 main[G_D+G_L] 相同：Δ 也须相同
    t = df.set_index(["market", "method"])
    assert np.isclose(t.loc[("DE", "main[G_D]"), "delta_pp"], t.loc[("DE", "main[G_D+G_L]"), "delta_pp"])
