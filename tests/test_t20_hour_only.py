"""任务 20（v9.24 R110）的单元测试：合成数据，不需要缓存或面板。
在项目根目录：python -m pytest tests/test_t20_hour_only.py -q"""

import numpy as np
import pytest

import calib as K
import exp1 as E1
from posthoc import t20_hour_only as T20

PRM = {"gamma_hour": 0.1, "gamma_group": 0.02, "window": 182}


def synth(n=420, seed=0):
    """一个状态（高波动）里噪声更大；基础分位不知道状态，因此会在该状态欠覆盖。"""
    rng = np.random.default_rng(seed)
    state = rng.random((n, 24)) < 0.25
    sig = np.where(state, 3.0, 1.0)
    med = 50 + 5 * np.sin(np.arange(24) / 24 * 2 * np.pi)[None, :] + np.zeros((n, 1))
    y = med + sig * rng.standard_t(5, (n, 24))
    G = {k: np.zeros((n, 24), bool) for k in E1.CAL_AXES}
    G["高波动"] = state
    G["全样本"] = np.ones((n, 24), bool)
    return {"lo": med - 1.645, "hi": med + 1.645, "med": med, "y": y, "eps": 0.01,
            "exists": np.ones((n, 24), bool), "G": G, "horizon": n}


def test_hour_only_ignores_groups():
    D = synth()
    L1, U1, _ = T20.hour_only(D, PRM, 200)
    D2 = dict(D, G={k: ~v if k != "全样本" else v for k, v in D["G"].items()})
    L2, U2, _ = T20.hour_only(D2, PRM, 200)
    assert np.array_equal(L1, L2, equal_nan=True) and np.array_equal(U1, U2, equal_nan=True)


def test_hour_only_equals_main_with_never_active_group():
    D = synth()
    L1, U1, _ = T20.hour_only(D, PRM, 200)
    sc = E1.make_score(D, "scaled", E1.MAIN)
    L2, U2, _ = K.calibrate("mgoqt_pooled", sc, start=200, groups={"空组": np.zeros_like(D["exists"])},
                            gamma_hour=0.1, gamma_group=0.02, window=182)
    assert T20.same_intervals(L1, L2)[0] and T20.same_intervals(U1, U2)[0]


def test_hour_only_differs_from_main_when_state_active():
    D = synth()
    Lh, Uh, _ = T20.hour_only(D, PRM, 200)
    Lm, Um, _ = T20.main_gd(D, PRM, 200)
    assert not T20.same_intervals(Lh, Lm)[0]
    st = D["G"]["高波动"][300:]
    cov = lambda L, U: ((L[300:] <= D["y"][300:]) & (D["y"][300:] <= U[300:]))[st].mean()  # noqa: E731
    assert abs(cov(Lm, Um) - 0.9) < abs(cov(Lh, Uh) - 0.9)      # 状态系数改善该状态的覆盖


def test_bench_deep_cal_would_not_give_hour_only():
    """记录 R110 (a) 的理由：bench_deep.cal 以 groups or gd 取组族，空字典会被换成 G_D。"""
    bd = pytest.importorskip("bench_deep")
    D = synth()
    Lb, Ub, _ = bd.cal(E1.MAIN, PRM, D, "scaled", 200, 0.10, groups={})
    Lm, Um, _ = T20.main_gd(D, PRM, 200)
    Lh, Uh, _ = T20.hour_only(D, PRM, 200)
    assert T20.same_intervals(Lb, Lm)[0] and not T20.same_intervals(Lb, Lh)[0]


def test_hour_only_grid_step_overrides_frozen():
    D = synth()
    La, _, _ = T20.hour_only(D, PRM, 200)
    Lb, _, _ = T20.hour_only(D, PRM, 200, gamma_hour=0.1)
    Lc, _, _ = T20.hour_only(D, PRM, 200, gamma_hour=0.5)
    assert T20.same_intervals(La, Lb)[0] and not T20.same_intervals(La, Lc)[0]


def test_same_intervals():
    a = np.array([[1.0, np.nan, np.inf], [2.0, -np.inf, 3.0]])
    assert T20.same_intervals(a, a + np.where(np.isfinite(a), 1e-12, 0))[0]
    assert not T20.same_intervals(a, a + np.where(np.isfinite(a), 1e-6, 0))[0]
    b = a.copy(); b[0, 2] = 5.0
    assert not T20.same_intervals(a, b)[0]


def _r(cc, gd, roll):
    return {"cc_raw": cc, "wgce_gd_pp": gd, "roll90_mad_gd_mean_pp": roll}


def test_verdict_rules():
    states = T20.verdict({"DE": {"main": _r(9, .1, 1.2), "hour": _r(20, 2.0, 2.5)},
                          "ES": {"main": _r(3, .6, 1.2), "hour": _r(8, 1.3, 1.4)},
                          "FR": {"main": _r(5, .5, 1.4), "hour": _r(6, .6, 1.5)}})
    assert states["Q1_temporal"]["verdict"] == "状态系数有实质贡献"          # ΔCC 11、5、1
    # DE 需要（d1 1.9）；ES 介于两档之间（d1 0.7、d2 0.2）；FR 不需要（d1 0.1、d2 0.1）→ 两边都不过半
    assert states["Q2_state"]["verdict"] == "混合"
    hours = T20.verdict({"DE": {"main": _r(9, .1, 1.2), "hour": _r(10, .2, 1.3)},
                         "ES": {"main": _r(3, .6, 1.2), "hour": _r(5, .7, 1.3)},
                         "FR": {"main": _r(5, .5, 1.4), "hour": _r(12, 2.0, 2.0)}})
    assert hours["Q1_temporal"]["verdict"] == "主要来自逐小时分位跟踪"     # ΔCC 1、2、7
    assert hours["Q2_state"]["verdict"] == "状态覆盖不依赖状态系数"        # DE、ES 都小于下限
    mixed = T20.verdict({"DE": {"main": _r(9, .1, 1.2), "hour": _r(12, 1.5, 1.2)},
                         "ES": {"main": _r(3, .6, 1.2), "hour": _r(9, .7, 1.8)},
                         "FR": {"main": _r(5, .5, 1.4), "hour": _r(6, .6, 1.5)}})
    assert mixed["Q1_temporal"]["verdict"] == "混合"                       # ΔCC 3、6、1
    assert mixed["Q2_state"]["verdict"] == "状态覆盖需要状态系数"           # DE d1 1.4、ES d2 0.6
    assert mixed["majority"] == 2


def test_run_end_to_end_synthetic(tmp_path, monkeypatch):
    """用合成数据替换读缓存与读原运行目录两步，完整跑一遍 run()：复现核对、指标、DM、网格、判定与文件写出。"""
    import json
    import pandas as pd
    from posthoc import common as CM
    n, s, ea = 420, 200, 250
    days = pd.date_range("2021-01-01", periods=n, freq="D")
    chosen = {E1.MAIN: dict(PRM), "aci_asym": {"gamma": 0.005, "window": 182},
              "rolling_cqr_asym": {"window": 182}}
    data = {}
    for mk, seed in (("DE", 0), ("ES", 1), ("FR", 2)):
        D = synth(n, seed)
        D["days"] = days
        Lm, Um, _ = T20.main_gd(D, PRM, s)
        La, Ua, _ = E1.run_method("aci_asym", chosen["aci_asym"], D, "scaled", s, ea)
        meth = ["raw", "aci_asym", "main[G_D]", "main[G_D+G_L]"]
        L = np.stack([D["lo"][ea:], La[ea:], Lm[ea:], Lm[ea:]])
        U = np.stack([D["hi"][ea:], Ua[ea:], Um[ea:], Um[ea:]])
        lu = {"methods": meth, "L": L, "U": U, "y": D["y"][ea:], "exists": D["exists"][ea:],
              "days": pd.DatetimeIndex(days[ea:]), "path": f"{mk}/lu.npz"}
        D0 = dict(D, bounds={"calib": (s, ea), "test": (ea, n)})
        data[mk] = (lu, D0)
    monkeypatch.setattr(CM, "find_original", lambda base, mk, tag: mk)
    monkeypatch.setattr(CM, "load_lu", lambda mk: data[mk][0])
    monkeypatch.setattr(CM, "test_data", lambda mk, method="lear_qra", info_set="snapshot":
                        (data[mk][1], dict(data[mk][1]), s, ea, n))
    monkeypatch.setattr(T20, "_frozen", lambda mk: chosen)
    res = T20.run(["DE", "ES", "FR"], str(tmp_path))
    df = pd.read_csv(tmp_path / "ablation_metrics.csv")
    assert set(df["setting"]) == {"TFT", "LEAR-QRA"}
    assert {"oqt_hour", "main[G_D+G_L]", "aci_asym"} <= set(df[df["setting"] == "TFT"]["method"])
    assert {"oqt_hour", "main[G_D]", "aci_asym", "rolling_cqr_asym"} <= set(df[df["setting"] == "LEAR-QRA"]["method"])
    assert len(pd.read_csv(tmp_path / "hour_step_grid.csv")) == 3 * len(T20.GRID)
    assert len(pd.read_csv(tmp_path / "dm_tests.csv")) == 3 * 3
    v = json.load(open(tmp_path / "verdict.json", encoding="utf-8"))
    assert v["Q1_temporal"]["verdict"] in ("状态系数有实质贡献", "主要来自逐小时分位跟踪", "混合")
    assert res["verdict_Q1"] == v["Q1_temporal"]["verdict"] and "secondary_LEAR" in v
    # 合成数据里状态造成欠覆盖，只含小时项的版本在该状态上应更差
    t = df[df["setting"] == "TFT"].set_index(["market", "method"])
    assert (t.xs("oqt_hour", level=1)["wgce_gd_pp"] > t.xs("main[G_D+G_L]", level=1)["wgce_gd_pp"]).all()


def test_run_aborts_when_reproduction_fails(tmp_path, monkeypatch):
    """R110 (c)：重算的 main[G_D] 与原运行不一致时必须中止，不写任何比较结果。"""
    import pandas as pd
    from posthoc import common as CM
    n, s, ea = 420, 200, 250
    D = synth(n, 0)
    D["days"] = pd.date_range("2021-01-01", periods=n, freq="D")
    Lm, Um, _ = T20.main_gd(D, PRM, s)
    lu = {"methods": ["main[G_D]"], "L": (Lm[ea:] + 1e-6)[None], "U": Um[ea:][None], "y": D["y"][ea:],
          "exists": D["exists"][ea:], "days": pd.DatetimeIndex(D["days"][ea:]), "path": "x"}
    D0 = dict(D, bounds={"calib": (s, ea), "test": (ea, n)})
    monkeypatch.setattr(CM, "find_original", lambda *a: "DE")
    monkeypatch.setattr(CM, "load_lu", lambda p: lu)
    monkeypatch.setattr(CM, "test_data", lambda *a, **k: (D0, dict(D0), s, ea, n))
    monkeypatch.setattr(T20, "_frozen", lambda mk: {E1.MAIN: dict(PRM)})
    with pytest.raises(SystemExit, match="中止"):
        T20.run(["DE"], str(tmp_path))
    assert not (tmp_path / "ablation_metrics.csv").exists()
