"""任务 21（v9.25 R111）的单元测试：合成数据，不需要缓存或面板。
在项目根目录：python -m pytest tests/test_t21_hour_tuned.py -q"""

import json

import numpy as np
import pandas as pd
import pytest

import exp1 as E1
from posthoc import common as CM
from posthoc import t20_hour_only as T20
from posthoc import t21_hour_tuned as T21
from test_t20_hour_only import PRM, synth


# ------------------------------------------------------------------ 选参规则（与 exp1.cmd_tune 相同）
def _fn(table, calls=None):
    def f(g):
        if calls is not None:
            calls.append(g)
        return table[g]
    return f


def test_choose_interior_no_extension():
    calls = []
    g, log = T21.choose(T21.GRID_H, T21.EXTEND, _fn({0.02: 5, 0.05: 4, 0.1: 3, 0.2: 3.5, 0.5: 6}, calls))
    assert g == 0.1 and calls == list(T21.GRID_H) and not any(r["extension"] for r in log)


def test_choose_upper_edge_extends_once_and_freezes():
    calls = []
    table = {0.02: 9, 0.05: 8, 0.1: 7, 0.2: 6, 0.5: 5, 1.0: 4}
    g, log = T21.choose(T21.GRID_H, T21.EXTEND, _fn(table, calls))
    assert g == 1.0 and calls == list(T21.GRID_H) + [1.0]           # 外延点再次落在边界也不继续
    assert log[-1] == {"gamma_hour": 1.0, "is": 4.0, "extension": True}


def test_choose_edge_extension_can_lose():
    g, _ = T21.choose(T21.GRID_H, T21.EXTEND, _fn({0.02: 1, 0.05: 2, 0.1: 3, 0.2: 4, 0.5: 5, 0.01: 1.5}))
    assert g == 0.02


def test_choose_tie_takes_first_like_exp1():
    g, _ = T21.choose(T21.GRID_H, T21.EXTEND, _fn({0.02: 3, 0.05: 2, 0.1: 2, 0.2: 2, 0.5: 4}))
    assert g == 0.05


# ------------------------------------------------------------------ 选参只用开发期；FR 沿用 DE
def _d0(seed=0, n=420, s=200, e=300):
    D = synth(n, seed)
    D["days"] = pd.date_range("2020-01-01", periods=n, freq="D")
    return dict(D, bounds={"calib": (s, e), "test": (e, n)})


def test_dev_scorer_uses_only_dev_period(monkeypatch):
    base = _d0()
    monkeypatch.setattr(T21.T20, "_frozen", lambda mk: {E1.MAIN: dict(PRM)})
    monkeypatch.setattr(E1, "load_data", lambda mk, **k: base)
    f1, period = T21.dev_scorer("DE")
    later = dict(base, y=base["y"].copy())
    later["y"][300:] += 1000.0                                       # 只改开发期之后的价格
    monkeypatch.setattr(E1, "load_data", lambda mk, **k: later)
    f2, _ = T21.dev_scorer("DE")
    assert np.isfinite(f1(0.1)) and f1(0.1) == f2(0.1) and f1(0.5) == f2(0.5)
    assert period == ["2020-07-19", "2020-10-26"]


def test_select_all_fr_copies_de(monkeypatch):
    seen = []

    def fake(mk):
        seen.append(mk)
        tab = {"DE": {0.02: 5, 0.05: 4, 0.1: 3, 0.2: 3.2, 0.5: 6}, "ES": {0.02: 1, 0.05: 2, 0.1: 3, 0.2: 4, 0.5: 5, 0.01: 2}}[mk]
        return _fn(tab), ["2020-07-01", "2020-12-31"]

    monkeypatch.setattr(T21, "dev_scorer", fake)
    sel = T21.select_all(["DE", "ES", "FR"])
    assert seen == ["DE", "ES"]                                      # 不在 FR 上选参，DE 只选一次
    assert sel["DE"]["gamma_hour"] == 0.1 and sel["FR"]["gamma_hour"] == 0.1 and sel["FR"]["copied_from"] == "DE"
    assert sel["ES"]["gamma_hour"] == 0.02 and sel["ES"]["copied_from"] is None


# ------------------------------------------------------------------ 端到端
def _patch_test(monkeypatch, n=420, s=200, ea=250, break_repro=False):
    chosen = {E1.MAIN: dict(PRM), "aci_asym": {"gamma": 0.005, "window": 182}, "rolling_cqr_asym": {"window": 182}}
    data = {}
    for mk, seed in (("DE", 0), ("ES", 1), ("FR", 2)):
        D = synth(n, seed)
        D["days"] = pd.date_range("2021-01-01", periods=n, freq="D")
        Lm, Um, _ = T20.main_gd(D, PRM, s)
        La, Ua, _ = E1.run_method("aci_asym", chosen["aci_asym"], D, "scaled", s, ea)
        Lm_saved = Lm[ea:] + (1e-6 if break_repro else 0.0)
        lu = {"methods": ["raw", "aci_asym", "main[G_D]", "main[G_D+G_L]"],
              "L": np.stack([D["lo"][ea:], La[ea:], Lm_saved, Lm[ea:]]),
              "U": np.stack([D["hi"][ea:], Ua[ea:], Um[ea:], Um[ea:]]),
              "y": D["y"][ea:], "exists": D["exists"][ea:], "days": pd.DatetimeIndex(D["days"][ea:]),
              "path": f"{mk}/lu.npz"}
        data[mk] = (lu, dict(D, bounds={"calib": (s, ea), "test": (ea, n)}))
    monkeypatch.setattr(CM, "find_original", lambda base, mk, tag: mk)
    monkeypatch.setattr(CM, "load_lu", lambda mk: data[mk][0])
    monkeypatch.setattr(CM, "test_data", lambda mk, method="lear_qra", info_set="snapshot":
                        (data[mk][1], dict(data[mk][1]), s, ea, n))
    monkeypatch.setattr(T20, "_frozen", lambda mk: chosen)
    monkeypatch.setattr(T21, "dev_scorer",
                        lambda mk: (_fn({0.02: 5, 0.05: 4, 0.1: 3.5, 0.2: 3, 0.5: 3.1}), ["2020-07-01", "2020-12-31"]))


def test_run_end_to_end_synthetic(tmp_path, monkeypatch):
    _patch_test(monkeypatch)
    res = T21.run(["DE", "ES", "FR"], str(tmp_path))
    sel = json.load(open(tmp_path / "selection.json", encoding="utf-8"))
    assert {mk: sel[mk]["gamma_hour"] for mk in sel} == {"DE": 0.2, "ES": 0.2, "FR": 0.2} == res["selection"]
    df = pd.read_csv(tmp_path / "ablation_tuned_metrics.csv")
    tft = df[df["setting"] == "TFT"].set_index(["market", "method"])
    assert tft.loc[("DE", "oqt_hour_tuned"), "gamma_hour"] == 0.2 and tft.loc[("DE", "oqt_hour"), "gamma_hour"] == 0.1
    assert {"oqt_hour", "oqt_hour_tuned", "main[G_D]"} <= set(df[df["setting"] == "LEAR-QRA"]["method"])
    v = json.load(open(tmp_path / "verdict.json", encoding="utf-8"))
    assert v["selection"]["DE"]["same_as_frozen"] is False and "secondary_LEAR" in v
    assert res["verdict_Q1"] == v["Q1_temporal"]["verdict"]
    assert len(pd.read_csv(tmp_path / "dm_tests.csv")) == 3 * 4


def test_selection_saved_before_test_and_abort_on_repro(tmp_path, monkeypatch):
    _patch_test(monkeypatch, break_repro=True)
    with pytest.raises(SystemExit, match="中止"):
        T21.run(["DE"], str(tmp_path))
    assert (tmp_path / "selection.json").exists()                   # 选参先于任何测试期计算落盘
    assert not (tmp_path / "ablation_tuned_metrics.csv").exists()
