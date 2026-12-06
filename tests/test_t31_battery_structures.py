"""任务 31（v9.33 R121）的单元测试：合成数据，只算前几天。
在项目根目录：python -m pytest tests/test_t31_battery_structures.py -q"""

import os

import numpy as np
import pandas as pd
import pytest

from posthoc import common as CM
from posthoc import sets as ST
from posthoc import t31_battery_structures as T31
from test_t24_descriptive_checks import _fake_project


def _setup(monkeypatch, tmp_path):
    data = _fake_project(monkeypatch, tmp_path)
    for mk in data:
        lu, D = data[mk]
        lu["med"] = D["med"][250:]
        lu["methods"] = list(lu["methods"])
        D["bounds"] = {"calib": (200, 230), "warmup": (230, 250), "test": (250, 420)}
    monkeypatch.setattr(CM, "latest_out", lambda task: None)
    return data


def test_perfect_foresight_beats_everyone(tmp_path, monkeypatch):
    _setup(monkeypatch, tmp_path)
    out = tmp_path / "t31"
    out.mkdir()
    T31.run(["DE"], str(out), n_boot=20, days=6)
    df = pd.read_csv(out / "battery_structures.csv", encoding="utf-8-sig")
    for c, g in df.groupby("c_deg"):
        pf = g.loc[g["strategy"] == "完美预知", "total"].iloc[0]
        assert (g["total"] <= pf + 1e-9).all()
        if pf > 0:                                     # 合成价格日内价差小，高 c_deg 下完美预知也可能不交易
            assert g.loc[g["strategy"] == "完美预知", "share_pf"].iloc[0] == pytest.approx(1.0)
    assert set(T31.NEW) <= set(df["strategy"])
    assert set(df["c_deg"]) == {10.0, 5.0, 20.0}
    assert (df.groupby("c_deg")["total"].max() >= 0).all()
    pr = pd.read_csv(out / "battery_paired_vs_aci.csv", encoding="utf-8-sig")
    assert set(pr["a"]) == set(T31.NEW) | {T31.MAIN_CFG}
    rh = pd.read_csv(out / "battery_rank_corr.csv", encoding="utf-8-sig")
    assert set(rh["with_new_methods"]) == {True, False}
    ck = pd.read_csv(out / "checks.csv", encoding="utf-8-sig")
    assert (ck.loc[ck["check"] == "lu.npz", "status"] == "一致").all()


def test_interval_robust_never_buys_above_upper_bound():
    """区间稳健策略：按上界买、按下界卖，所以当价格落在区间内时当天收益不为负。"""
    y = np.full((1, 24), 50.0)
    y[0, :6], y[0, 18:] = 20.0, 90.0
    L, U = y - 1.0, y + 1.0
    Ls, Us, K = ST.as_sets(L, U)
    rev, vol = T31.daily_revenue(Ls, Us, K, y, np.ones_like(y, bool), 10.0)
    assert rev[0] > 0 and vol[0] > 0
