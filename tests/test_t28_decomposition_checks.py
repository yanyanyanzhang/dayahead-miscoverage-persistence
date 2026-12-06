"""任务 28（v9.32 R118）的单元测试：合成数据，不需要缓存或面板。
在项目根目录：python -m pytest tests/test_t28_decomposition_checks.py -q"""

import json
import os

import numpy as np
import pandas as pd
import pytest

from posthoc import common as CM
from posthoc import t20_hour_only as T20
from posthoc import t21_hour_tuned as T21
from posthoc import t23_temporal_effect as T23
from posthoc import t28_decomposition_checks as T28
from test_t20_hour_only import PRM, synth
from test_t24_descriptive_checks import _fake_project


def test_choose2_min_tie_and_one_extension():
    calls = []

    def score(h, g):
        calls.append((h, g))
        return abs(h - 0.5) + abs(g - 0.05)          # 最优在两维的上边界 → 各外延一档
    (h, g), log = T28.choose2((0.1, 0.5), (0.01, 0.05), {0.5: 1.0}, {0.05: 0.1}, score)
    assert (h, g) == (0.5, 0.05)                      # 外延点 (1.0, 0.1) 更差，仍选原点
    assert {(r["gamma_hour"], r["gamma_group"]) for r in log if r["extension"]} == {(0.1, 0.1), (0.5, 0.1), (1.0, 0.01),
                                                                                   (1.0, 0.05), (1.0, 0.1)}
    assert len(calls) == len(set(calls))              # 不重复评估
    (h, g), _ = T28.choose2((0.1, 0.2), (0.01, 0.02), {}, {}, lambda h, g: 1.0)
    assert (h, g) == (0.1, 0.01)                      # 平局取网格靠前者


def test_choose2_extension_can_win():
    (h, g), log = T28.choose2((0.1, 0.5), (0.02,), {0.5: 1.0}, {}, lambda h, g: -h)
    assert (h, g) == (1.0, 0.02) and any(r["extension"] for r in log)


def test_user_metrics_runs_and_days():
    miss = np.zeros((10, 24), bool)
    ok = np.ones((10, 24), bool)
    miss[0:3, 0] = True                                # 长度 3
    miss[5, 0] = True                                  # 长度 1
    miss[2:4, 1] = True                                # 长度 2
    ok[7, 2] = False
    miss[6, 2] = miss[8, 2] = True                     # 无效日把它们断开 → 两段长度 1
    miss[9, 3:10] = True                               # 第 9 天 7 个小时漏覆盖，各为长度 1
    lens = sorted(T28.run_lengths(miss, ok).tolist())
    assert lens == [1] * 10 + [2, 3]
    u = T28.user_metrics(miss, ok)
    assert u["longest_run"] == 3 and u["mean_run"] == pytest.approx(np.mean(lens))
    assert u["share_runs_ge3_pct"] == pytest.approx(100 / 12)
    assert u["days_many_missed_pct"] == pytest.approx(10.0)


def test_shared_with_zero_group_step_equals_hour_only():
    D = synth()
    L1, U1, _ = T28.shared(D, PRM, 200, gamma_group=0.0)
    L2, U2, _ = T20.hour_only(D, PRM, 200, gamma_hour=PRM["gamma_hour"])
    assert T20.same_intervals(L1, L2)[0] and T20.same_intervals(U1, U2)[0]


def test_shared_default_equals_task23():
    D = synth()
    L1, U1, _ = T28.shared(D, PRM, 200)
    L2, U2, _ = T23.shared_intercept(D, PRM, 200)
    assert T20.same_intervals(L1, L2)[0] and T20.same_intervals(U1, U2)[0]


def test_verdict_rules():
    pairs = pd.DataFrame([{"period": "test", "block": 7, "comparison": "shared_vs_hour_tuned", "base": b, "market": m,
                           "lo_pp": -3, "hi_pp": hi} for (m, b, hi) in
                          [("DE", "x", -1), ("ES", "x", -1), ("FR", "x", 0.5), ("DE", "y", -1)]] +
                         [{"period": "test", "block": 7, "comparison": "gd_vs_shared", "base": "x", "market": m,
                           "lo_pp": -3, "hi_pp": -0.1} for m in ("DE", "ES", "FR")])
    mt = pd.DataFrame([{"base": "tft_full", "ref": T28.SHARED, "nearest_delta": True, "dm_p": p, "d_is": d, "market": m}
                       for m, p, d in (("DE", 0.01, -1), ("ES", 0.01, 1), ("FR", 0.2, -1))])
    dev = pd.DataFrame([{"base": b, "period": "dev_all", "market": m, "method": meth, "delta_pp": v}
                        for b in ("tft_full", "lear_qra") for m in ("DE", "ES", "FR")
                        for meth, v in ((T28.SHARED, 1.0), (T28.HOUR, 2.0))])
    v = T28.verdict(pairs, mt, dev, ["DE", "ES", "FR"])
    assert v["a_shared_below_hour"]["n_upper_below_0"] == 3 and v["a_shared_below_hour"]["wording"] == "all or nearly all"
    assert v["a_state_beyond_shared"]["bases_where_state_adds_reduction"] == ["x"]
    assert v["c_pooling_sharper_at_matched_persistence"]["claim_allowed"] is False
    assert v["d_pretest"]["wording"] == "consistent"


def test_run_end_to_end(tmp_path, monkeypatch):
    data = _fake_project(monkeypatch, tmp_path)
    for mk in data:
        data[mk][1]["bounds"] = {"calib": (200, 230), "warmup": (230, 250), "test": (250, 420)}
    t23_dir = tmp_path / "t23"
    t23_dir.mkdir()
    T23.run(["DE", "ES", "FR"], str(t23_dir))
    monkeypatch.setattr(CM, "latest_out", lambda task: str(t23_dir) if task == "t23_temporal_effect" else None)
    monkeypatch.setattr(T28, "dev_scorer", lambda mk: (lambda h, g: (h - 0.1) ** 2 + (g - 0.02) ** 2))
    monkeypatch.setattr(T28, "N_BOOT", 30)
    out = tmp_path / "t28"
    out.mkdir()
    res = T28.run(["DE", "ES", "FR"], str(out))
    for f in ("selection.json", "decomposition_all_bases.csv", "paired_all_bases.csv", "dm_all_bases.csv",
              "matched_grid.csv", "pretest_metrics.csv", "pretest_paired.csv", "checks.csv", "verdict.json"):
        assert os.path.exists(out / f), f
    ck = pd.read_csv(out / "checks.csv", encoding="utf-8-sig")
    assert (ck.loc[ck["check"] == "任务 23 frontier.csv Δ", "status"] == "一致").all()
    assert (ck.loc[ck["check"] == "lu.npz", "status"] == "一致").all()
    df = pd.read_csv(out / "decomposition_all_bases.csv", encoding="utf-8-sig")
    assert set(df["method"]) >= set(T28.CORE) and {"lear_qra", "tft_full"} <= set(df["base"])
    pr = pd.read_csv(out / "paired_all_bases.csv", encoding="utf-8-sig")
    assert set(pr["block"]) == set(T28.BLOCKS) and (pr["lo_pp"] <= pr["hi_pp"]).all()
    dv = pd.read_csv(out / "pretest_metrics.csv", encoding="utf-8-sig")
    assert set(dv["period"]) == {"dev_all", "calib", "warmup"}
    sel = json.load(open(out / "selection.json", encoding="utf-8"))
    assert sel["shared"]["DE"]["gamma_hour"] == 0.1 and sel["shared"]["FR"]["copied_from"] == "DE"
    # 与冻结值相同 → 自行选参版与冻结版相同
    t = df[(df["market"] == "DE") & (df["base"] == "tft_full")].set_index("method")
    assert t.loc[T28.SHARED, "delta_pp"] == pytest.approx(t.loc[T28.SHARED_T, "delta_pp"])
    assert res["verdict"]["selection"]["DE"]["shared_same_as_frozen"] is True


def test_run_aborts_if_t23_differs(tmp_path, monkeypatch):
    data = _fake_project(monkeypatch, tmp_path)
    for mk in data:
        data[mk][1]["bounds"] = {"calib": (200, 230), "warmup": (230, 250), "test": (250, 420)}
    t23_dir = tmp_path / "t23"
    t23_dir.mkdir()
    T23.run(["DE", "ES", "FR"], str(t23_dir))
    f = pd.read_csv(t23_dir / "frontier.csv", encoding="utf-8-sig")
    f.loc[(f["market"] == "DE") & (f["method"] == "oqt_shared"), "delta_pp"] += 0.01
    f.to_csv(t23_dir / "frontier.csv", index=False, encoding="utf-8-sig")
    monkeypatch.setattr(CM, "latest_out", lambda task: str(t23_dir) if task == "t23_temporal_effect" else None)
    monkeypatch.setattr(T28, "dev_scorer", lambda mk: (lambda h, g: (h - 0.1) ** 2 + (g - 0.02) ** 2))
    monkeypatch.setattr(T28, "N_BOOT", 20)
    out = tmp_path / "t28"
    out.mkdir()
    with pytest.raises(SystemExit):
        T28.run(["DE", "ES", "FR"], str(out))
