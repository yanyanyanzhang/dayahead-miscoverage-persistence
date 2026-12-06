"""任务 22（v9.26 R112）与任务 18 改标签的单元测试：合成数据，不需要缓存或面板。
在项目根目录：python -m pytest tests/test_t22_ddnn_pipeline.py -q"""

import json
import os

import numpy as np
import pandas as pd
import pytest

import exp1 as E1
from posthoc import common as CM
from posthoc import t18_figures as T18
from posthoc import t20_hour_only as T20
from posthoc import t22_ddnn_pipeline as T22
from test_t20_hour_only import PRM, synth

N, S, EA = 420, 200, 250
CHOSEN = {"rolling_cqr_asym": {"window": 182}, "aci_asym": {"gamma": 0.005, "window": 182},
          "mondrian_asym": {"window": 182}, "shrink_asym": {"window": 182, "kappa": 30, "agg": "max"},
          "mvp_pooled_asym": {"n_buckets": 20, "eta_mult": 1.0, "window": 182}, E1.MAIN: dict(PRM)}
TUNED = {"lr": 0.02, "KI": 0.0}


def ddnn_like(seed=0, n_extreme=6):
    D = synth(N, seed)
    D["days"] = pd.date_range("2021-01-01", periods=N, freq="D")
    rng = np.random.default_rng(seed + 10)
    cells = rng.choice((N - EA) * 24, n_extreme, replace=False)
    D["med"] = D["med"].copy()
    for c in cells:                                          # 测试期内少数时段的中位数「爆值」
        D["med"][EA + c // 24, c % 24] += 900.0
    return dict(D, bounds={"calib": (S, EA), "test": (EA, N)})


# ------------------------------------------------------------------ 重新校准：极端时段不参与状态更新
def test_masked_recalibration_ignores_extreme_slots():
    D = ddnn_like()
    bad = np.zeros((N, 24), bool)
    bad[EA + 5, 3] = bad[EA + 40, 17] = True
    LU1 = T22.run_all(T22.masked(D, bad), S, EA, CHOSEN, TUNED)
    D2 = dict(D, y=D["y"].copy())
    D2["y"][bad] += 5000.0                                   # 只改极端时段的价格
    LU2 = T22.run_all(T22.masked(D2, bad), S, EA, CHOSEN, TUNED)
    for name in T22.methods():
        (L1, U1), (L2, U2) = LU1[name], LU2[name]
        if name != "ddnn_raw":
            assert np.isnan(L1[bad]).all() or name == "ddnn_raw"
        ok = ~bad
        assert np.array_equal(L1[ok], L2[ok], equal_nan=True) and np.array_equal(U1[ok], U2[ok], equal_nan=True), name


def test_masked_does_not_modify_input():
    D = ddnn_like()
    bad = np.zeros((N, 24), bool)
    bad[EA + 1, 1] = True
    ex0, g0 = D["exists"].copy(), D["G"]["全样本"].copy()
    D2 = T22.masked(D, bad)
    assert np.array_equal(D["exists"], ex0) and np.array_equal(D["G"]["全样本"], g0)
    assert not D2["exists"][EA + 1, 1] and not D2["G"]["全样本"][EA + 1, 1]


# ------------------------------------------------------------------ 复现核对
def _summary_csv(LU, D, path):
    rows = {name: E1.evaluate(L, U, D["y"], D["G"], EA, N)[1] for name, (L, U) in LU.items()}
    pd.DataFrame(rows).T.to_csv(path, encoding="utf-8-sig")


def test_reproduction_check(tmp_path):
    D = ddnn_like()
    LU = T22.run_all(D, S, EA, CHOSEN, TUNED)
    _summary_csv(LU, D, tmp_path / "summary.csv")
    ok, rep = T22.reproduction(LU, D, EA, N, tmp_path / "summary.csv")
    assert ok and rep["abs_diff"].max() <= T22.TOL
    L, U = LU["brusaferri"]
    LU2 = dict(LU, brusaferri=(L - 1e-3, U))
    ok2, _ = T22.reproduction(LU2, D, EA, N, tmp_path / "summary.csv")
    assert not ok2


def test_find_bench_base_strict(tmp_path):
    for name in ("bench_base_ddnn_jsu_DE_scaled_frozen_test_20261005_121900",
                 "bench_base_ddnn_jsu_DE_scaled_frozen_test_20261005_121900_posthoc",
                 "bench_base_ddnn_jsu_DE_scaled_retuned_test_20261005_130000"):
        os.makedirs(tmp_path / name)
    assert T22.find_bench_base("DE", str(tmp_path)).endswith("frozen_test_20261005_121900")


# ------------------------------------------------------------------ 判定规则
def test_verdict_rules():
    base = {"C1_d_joint": -1.0, "C1_d_is": 5.0, "C2_d_gd": -1.5, "C2_d_is": 1.0, "C3_ratio": 1.8}
    comp = pd.DataFrame([{**base, "market": mk, "variant": v} for mk in ("DE", "ES") for v in T22.VARIANTS])
    v = T22.verdict(comp)
    assert all(v[k]["verdict"] == "稳健" for k in ("C1_d_joint", "C1_d_is", "C2_d_gd", "C2_d_is", "C3_ratio"))
    comp.loc[(comp.market == "ES") & (comp.variant == "excl_slots"), "C1_d_is"] = -0.5
    comp.loc[comp.variant == "recalibrated", "C3_ratio"] = 1.1
    v = T22.verdict(comp)
    assert v["C1_d_is"]["verdict"] == "对极端预测敏感" and v["C3_ratio"]["verdict"] == "对极端预测敏感"
    assert v["C1_d_joint"]["verdict"] == "稳健"
    comp["C2_d_is"] = 0.0
    assert T22.verdict(comp)["C2_d_is"]["verdict"] == "对极端预测敏感"


# ------------------------------------------------------------------ 端到端
def _patch(monkeypatch, tmp_path, break_repro=False):
    data = {}
    for mk, seed in (("DE", 0), ("ES", 1)):
        D = ddnn_like(seed)
        LU = T22.run_all(D, S, EA, CHOSEN, TUNED)
        d = tmp_path / "runs" / f"bench_base_ddnn_jsu_{mk}_scaled_frozen_test_20261005_120000"
        os.makedirs(d)
        if break_repro:
            L, U = LU["aci_asym"]
            LU = dict(LU, aci_asym=(L + 0.01, U))
        _summary_csv(LU, D, d / "summary.csv")
        Lm, Um, _ = T20.main_gd(D, PRM, S)
        lu = {"methods": [T20.MAIN_ROW], "L": Lm[EA:][None], "U": Um[EA:][None], "y": D["y"][EA:],
              "exists": D["exists"][EA:], "days": pd.DatetimeIndex(D["days"][EA:]), "path": f"{mk}/lu.npz"}
        data[mk] = (D, lu)
    monkeypatch.setattr(CM, "RUNS", str(tmp_path / "runs"))
    monkeypatch.setattr(CM, "test_data", lambda mk, method="lear_qra", info_set="snapshot":
                        (data[mk][0], dict(data[mk][0]), S, EA, N))
    monkeypatch.setattr(CM, "find_original", lambda base, mk, tag: mk)
    monkeypatch.setattr(CM, "load_lu", lambda mk: data[mk][1])
    monkeypatch.setattr(T22, "frozen_params", lambda mk: (CHOSEN, TUNED))


def test_run_end_to_end(tmp_path, monkeypatch):
    _patch(monkeypatch, tmp_path)
    out = tmp_path / "out"
    os.makedirs(out)
    res = T22.run(["DE", "ES", "FR"], str(out))                 # FR 没有 DDNN，自动跳过
    cp = pd.read_csv(out / "comparisons.csv")
    assert set(cp["market"]) == {"DE", "ES"} and set(cp["variant"]) == set(T22.VARIANTS)
    ext = pd.read_csv(out / "extremes.csv").set_index("market")
    assert (ext["extreme_slots"] == 6).all()
    assert (cp.set_index(["market", "variant"]).xs("excl_slots", level=1)["n_eval"]
            == cp.set_index(["market", "variant"]).xs("all", level=1)["n_eval"] - 6).all()
    v = json.load(open(out / "verdict.json", encoding="utf-8"))
    assert set(res) == {"C1_d_joint", "C1_d_is", "C2_d_gd", "C2_d_is", "C3_ratio"} and "extremes" in v
    m = pd.read_csv(out / "metrics_by_variant.csv")
    assert {"brusaferri", "MG-OQT (TFT)", E1.MAIN} <= set(m["method"])


def test_run_aborts_on_reproduction_mismatch(tmp_path, monkeypatch):
    _patch(monkeypatch, tmp_path, break_repro=True)
    out = tmp_path / "out"
    os.makedirs(out)
    with pytest.raises(SystemExit, match="中止"):
        T22.run(["DE"], str(out))
    assert not (out / "comparisons.csv").exists() and (out / "reproduction.csv").exists()


# ------------------------------------------------------------------ 任务 18 改标签
def test_t18_labels_match_manuscript():
    assert T18.METHOD_EN["brusaferri"] == "cpid (default)" and T18.METHOD_EN["cpid_tuned"] == "cpid (tuned)"
    assert T18.METHOD_EN["mondrian_asym"] == "Mondrian (residual load)"
    assert "Brusaferri" not in " ".join(T18.METHOD_EN.values())


def test_t18_compare_with_previous(tmp_path, monkeypatch):
    monkeypatch.setattr(CM, "PH_RUNS", str(tmp_path))
    old, new = tmp_path / "t18_figures_20261011_114000_posthoc", tmp_path / "t18_figures_20261012_090000_posthoc"
    for d in (old, new):
        os.makedirs(d)
        for f in T18.DATA_FILES:
            df = pd.DataFrame({"market": ["DE"], "method": ["brusaferri"], "v": [1.0]})
            df.to_csv(d / f, index=False, encoding="utf-8-sig", **({"compression": "gzip"} if f.endswith(".gz") else {}))
    assert T18.compare_with_previous(str(new)) == old.name
    pd.DataFrame({"market": ["DE"], "method": ["brusaferri"], "v": [2.0]}).to_csv(new / "fig4_data.csv", index=False,
                                                                                  encoding="utf-8-sig")
    with pytest.raises(SystemExit, match="失败"):
        T18.compare_with_previous(str(new))
