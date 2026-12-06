"""任务 30（v9.33 R120）的单元测试：合成数据。在项目根目录：python -m pytest tests/test_t30_conservative_structures.py -q"""

import json
import os

import numpy as np
import pandas as pd
import pytest

import exp1 as E1
from posthoc import common as CM
from posthoc import t20_hour_only as T20
from posthoc import t21_hour_tuned as T21
from posthoc import t29_v12_checks as T29
from posthoc import t30_conservative_structures as T30
from test_t20_hour_only import PRM, synth

CHOSEN = {E1.MAIN: dict(PRM), "aci_asym": {"gamma": 0.005, "window": 182}}
S, EA, N = 200, 250, 420


def _setup(monkeypatch, tmp_path, tamper=False, with_t03=True):
    data = {}
    for (mk, base), seed in zip([(m, b) for m in ("DE", "ES") for b in T30.BASES], range(4)):
        D = synth(N, seed)
        D["days"] = pd.date_range("2021-01-01", periods=N, freq="D")
        D["bounds"] = {"calib": (S, 230), "warmup": (230, EA), "test": (EA, N)}
        data[(mk, base)] = D
    monkeypatch.setattr(T30, "conservative_data", lambda mk, base: (data[(mk, base)], dict(data[(mk, base)]), S, EA, N))
    monkeypatch.setattr(T20, "_frozen", lambda mk: CHOSEN)
    monkeypatch.setattr(T21, "select_all", lambda mks: {mk: {"gamma_hour": 0.2} for mk in mks})
    t03 = tmp_path / "t03"
    t03.mkdir()
    if with_t03:
        for mk in ("DE", "ES"):
            D = data[(mk, "tft_full")]
            L1, U1, _ = E1.run_method("aci_asym", CHOSEN["aci_asym"], D, "scaled", S, EA)
            L2, U2, _ = T20.main_gd(D, PRM, S)
            if tamper and mk == "ES":
                L2 = L2 - 0.01
            d = t03 / f"bench_deep_tft_full@cons_{mk}_scaled_test_20261010_000000_posthoc"
            d.mkdir()
            np.savez_compressed(d / "lu.npz", methods=np.array(["aci_asym", "main[G_D]"]),
                                L=np.stack([L1[EA:], L2[EA:]]), U=np.stack([U1[EA:], U2[EA:]]),
                                y=D["y"][EA:], med=D["med"][EA:], exists=D["exists"][EA:],
                                days=np.array([str(x.date()) for x in D["days"][EA:]], dtype="U10"))
            D = data[(mk, "lear_qra")]
            rows = {}
            for name, (L, U) in (("aci_asym", E1.run_method("aci_asym", CHOSEN["aci_asym"], D, "scaled", S, EA)[:2]),
                                 (E1.MAIN, T20.main_gd(D, PRM, S)[:2])):
                _, sm = E1.evaluate(L, U, D["y"], D["G"], EA, N)
                rows[name] = sm
            d = t03 / f"bench_base_lear_qra@cons_{mk}_scaled_frozen_test_20261010_000000_posthoc"
            d.mkdir()
            pd.DataFrame(rows).T.to_csv(d / "summary.csv", encoding="utf-8-sig")
    monkeypatch.setattr(CM, "latest_out", lambda task: str(t03) if task == "t03_conservative" else None)
    return data


def test_run_end_to_end(tmp_path, monkeypatch):
    _setup(monkeypatch, tmp_path)
    out = tmp_path / "t30"
    out.mkdir()
    res = T30.run(["DE", "ES", "FR"], str(out), n_boot=20)
    for f in ("conservative_metrics.csv", "conservative_paired.csv", "conservative_dm.csv", "checks.csv", "verdict.json"):
        assert os.path.exists(out / f), f
    ck = pd.read_csv(out / "checks.csv", encoding="utf-8-sig")
    assert (ck.loc[ck["check"].isin(["任务 3 lu.npz", "任务 3 summary.csv"]), "status"] == "一致").all()
    assert ck["status"].str.contains("无保守信息集缓存").any()          # FR 跳过并记录
    df = pd.read_csv(out / "conservative_metrics.csv", encoding="utf-8-sig")
    assert set(df["method"]) == set(T29.CORE) and len(df) == 4 * len(T29.CORE)
    pr = pd.read_csv(out / "conservative_paired.csv", encoding="utf-8-sig")
    assert set(pr["block"]) == set(T30.BLOCKS) and (pr["lo_pp"] <= pr["hi_pp"]).all()
    v = json.load(open(out / "verdict.json", encoding="utf-8"))
    assert v["n"] == 4 and res["verdict"]["n"] == 4


def test_aborts_on_mismatch(tmp_path, monkeypatch):
    _setup(monkeypatch, tmp_path, tamper=True)
    out = tmp_path / "t30"
    out.mkdir()
    with pytest.raises(SystemExit):
        T30.run(["DE", "ES"], str(out), n_boot=20)


def test_missing_t03_is_recorded(tmp_path, monkeypatch):
    _setup(monkeypatch, tmp_path, with_t03=False)
    out = tmp_path / "t30"
    out.mkdir()
    T30.run(["DE"], str(out), n_boot=20)
    ck = pd.read_csv(out / "checks.csv", encoding="utf-8-sig")
    assert ck["status"].str.contains("未找到").all()
