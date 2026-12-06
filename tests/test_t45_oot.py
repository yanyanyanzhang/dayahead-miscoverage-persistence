"""v9.37 补记 6 任务 45 第一段（连续小时面板、一致性核对、数据闸门）的单元测试：合成原始数据。
python -m pytest tests/test_t45_oot.py -q"""

import os

import numpy as np
import pandas as pd
import pytest

import build_panel as BP
from posthoc import t45_oot as T


def _raw(root, seed=0):
    """ES 的合成原始层：价格与净头寸在切换前为小时、之后为 15 分钟；负荷与风光预测全程 15 分钟。"""
    rng = np.random.default_rng(seed)
    sw = BP.mtu_switch_utc("ES")
    a, b = pd.Timestamp("2024-03-01", tz="UTC"), pd.Timestamp("2026-10-12", tz="UTC")
    h = pd.date_range(a, sw, freq="h", inclusive="left")
    q = pd.date_range(sw, b, freq="15min", inclusive="left")
    qa = pd.date_range(a, b, freq="15min", inclusive="left")
    idx = h.append(q)

    def w(skey, df):
        d = os.path.join(root, "ES", skey)
        os.makedirs(d, exist_ok=True)
        for y, g in df.groupby(df.index.year):
            g.to_csv(os.path.join(d, f"{skey}__ES__{y}.csv"))

    w("price_dayahead", pd.DataFrame({"price": 60 + 20 * np.sin(np.arange(len(idx)) / 24 * 2 * np.pi)
                                      + rng.normal(0, 8, len(idx))}, index=idx))
    w("load_forecast_da", pd.DataFrame({"Forecasted Load": 30000 + rng.normal(0, 2000, len(qa))}, index=qa))
    w("wind_solar_fc_da", pd.DataFrame({"Solar": np.clip(rng.normal(5000, 3000, len(qa)), 0, None),
                                        "Wind Onshore": np.clip(rng.normal(6000, 2000, len(qa)), 0, None)}, index=qa))
    w("net_position_da", pd.DataFrame({"netpos": rng.normal(0, 1000, len(idx))}, index=idx))
    return root


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    base = tmp_path_factory.mktemp("t45")
    raw = _raw(str(base / "raw"))
    a = str(base / "orig")
    os.makedirs(a)
    saved = (BP.PROC, BP.META, BP.RAW)
    try:
        BP.PROC, BP.META, BP.RAW = a, a, raw
        BP.main(["--markets", "ES"])
    finally:
        BP.PROC, BP.META, BP.RAW = saved
    p = T.build_panel_oot("ES", raw=raw, root=str(base / "oot"))
    return raw, pd.read_parquet(os.path.join(a, "ES_hourly.parquet")), pd.read_parquet(p)


def test_pre_switch_rows_identical(built):
    _, old, new = built
    assert T.identity(old, new, BP.mtu_switch_utc("ES")) == []
    assert len(new) - len(old) == 365 * 24                      # 扩展窗口 2025-10-01 至 2026-09-30


def test_post_switch_price_is_mean_of_quarter_hours(built):
    raw, _, new = built
    import glob
    df = pd.concat(pd.read_csv(f, index_col=0) for f in sorted(glob.glob(os.path.join(raw, "ES", "price_dayahead", "*.csv"))))
    df.index = pd.to_datetime(df.index, utc=True)
    t = pd.Timestamp("2026-03-10 11:00", tz="UTC")
    expect = df.loc[t:t + pd.Timedelta("45min"), "price"].mean()
    assert new.loc[t, "price"] == pytest.approx(expect)


def test_module_state_restored(built):
    assert BP.PROC.endswith(os.path.join("data", "processed"))
    assert BP.mtu_switch_utc("ES") == pd.Timestamp("2025-10-01", tz="Europe/Madrid").tz_convert("UTC")


def test_identity_detects_changed_value(built):
    _, old, new = built
    bad = new.copy()
    bad.iloc[100, bad.columns.get_loc("price")] += 1.0
    assert any("price" in s for s in T.identity(old, bad, BP.mtu_switch_utc("ES")))
    assert T.identity(old.iloc[1:], new, BP.mtu_switch_utc("ES"))   # 行数不同


def test_gate_counts_and_threshold(built):
    _, _, new = built
    g = T.gate(new)
    assert g["days_expected"] == 365 and g["price_incomplete_days"] == 0 and g["pass"]
    days = pd.to_datetime(new["local_date"].astype(str))
    for n, ok in ((1, True), (2, False)):                         # 1/365 = 0.27% 通过；2/365 = 0.55% 不通过
        p = new.copy()
        p.loc[days.isin(pd.date_range("2026-01-05", periods=n, freq="D")).to_numpy(), "price"] = np.nan
        g = T.gate(p)
        assert g["price_incomplete_days"] == n and g["pass"] is ok


# ------------------------------------------------------------------ 第二段的辅助函数
def _frame(days, vals, col="v"):
    d = pd.date_range(days[0], days[1], freq="D")
    return pd.DataFrame({"target_date": np.repeat(d, 24), "hour": np.tile(np.arange(24), len(d)),
                         col: np.asarray(vals, float)[: len(d) * 24] if np.ndim(vals) else float(vals)})


def test_max_rel_diff():
    a = _frame(("2025-09-01", "2025-09-02"), 10.0)
    b = a.copy()
    assert T.max_rel_diff(a, b, ["v"]) == 0.0
    b.loc[5, "v"] = 10.0 + 1e-6
    assert T.max_rel_diff(a, b, ["v"]) == pytest.approx(1e-7)
    b.loc[6, "v"] = np.nan
    assert T.max_rel_diff(a, b, ["v"]) == float("inf")             # 缺失位置不同
    assert T.max_rel_diff(a.iloc[:-1], a, ["v"]) == float("inf")   # 行集合不同


def test_concat_cache_rules():
    old = _frame(("2025-09-01", "2025-09-30"), 1.0)
    new = _frame(("2025-10-01", "2025-10-31"), 2.0)
    df = T.concat_cache(old, new)
    assert len(df) == 61 * 24 and df["target_date"].is_monotonic_increasing
    with pytest.raises(SystemExit):
        T.concat_cache(old, _frame(("2025-09-30", "2025-10-31"), 2.0))   # 重叠
    with pytest.raises(SystemExit):
        T.concat_cache(old, _frame(("2025-10-02", "2025-10-31"), 2.0))   # 不连续


def test_sample_identity():
    rng = np.random.default_rng(0)
    d1 = pd.date_range("2025-09-25", "2025-10-05").values
    z1 = {"days": d1, "XH": rng.random((len(d1), 3, 2)), "XF": rng.random((len(d1), 24, 2)),
          "Y": rng.random((len(d1), 24)), "feat": np.array(["a", "b"]), "hist": np.array(["p"])}
    z1["Y"][1, 3] = np.nan
    n = 6
    z0 = {k: (v[:n] if k in ("days", "XH", "XF", "Y") else v) for k, v in z1.items()}
    assert T.sample_identity(z0, z1) == []
    z0b = dict(z0, XF=z0["XF"].copy())
    z0b["XF"][0, 0, 0] += 1
    assert T.sample_identity(z0b, z1) == ["XF 不一致"]
    assert T.sample_identity(dict(z0, days=d1[1:n + 1]), z1) == ["交付日序列不是前缀"]


def test_oot_paths_restores_state(tmp_path):
    import dataset as DS
    import run_tft as RT
    saved = (DS.PROC, RT.LAST_DAY, RT.SAMPLES)
    with T.oot_paths(root=str(tmp_path)):
        assert DS.PROC == os.path.join(str(tmp_path), "processed")
        assert RT.LAST_DAY == "2026-09-30" and RT.SAMPLES == os.path.join(str(tmp_path), "cache", "_samples")
    assert (DS.PROC, RT.LAST_DAY, RT.SAMPLES) == saved


def test_tft_dev_rule():
    assert T.TFT_DEV == {"DE": "DE", "ES": "ES", "FR": "DE", "BE": "DE"}


# ------------------------------------------------------------------ 第三段
def _syn():
    try:
        from tests import _synth_v935 as SY
    except ImportError:
        import _synth_v935 as SY
    return SY


def test_prefix_identical_when_extending(monkeypatch):
    """核心假设：校准器只用过去，把数据延长后，原区间上的逐日数组逐元素不变。"""
    import exp1 as E1
    from posthoc import t33_benchmark_frontier as T33
    SY = _syn()
    SY.patch_frozen(monkeypatch)
    D = SY.synth()
    ee = SY.N - 40
    _, old = T33.compute_combo("DE", "syn", E1.cut(D, ee), SY.S, SY.EA, ee, SY.DE["sel_h"], G=None, progress=False)
    cfg, new = T33.compute_combo("DE", "syn", D, SY.S, SY.EA, SY.N, SY.DE["sel_h"], G=None, progress=False)
    assert T.prefix_issues(old, new, ee - SY.S) == []
    bad = dict(old, ISS=old["ISS"].copy())
    bad["ISS"][3, 5] += 1.0
    assert T.prefix_issues(bad, new, ee - SY.S) == ["ISS 的测试期部分不一致"]
    c = pd.DataFrame(cfg)
    assert T.cfg_issues(c, c) == []
    c2 = c.copy()
    c2.loc[0, "gamma_hour"] = 99.0
    assert T.cfg_issues(c2, c) == ["配置列 gamma_hour 不同"]


def test_judge_case_reproduces_reference(monkeypatch):
    from posthoc import t36_forward_selection as T36
    SY = _syn()
    monkeypatch.setattr(T36, "FOLD_STARTS", SY.FOLDS)
    SY.patch_frozen(monkeypatch)
    D, c, arr = SY.combo()
    ch, *_ = T36.evaluate_combo("DE", "syn", c, arr, "snapshot", n_boot=0)
    ref = pd.DataFrame(ch)
    days = pd.DatetimeIndex(pd.to_datetime(arr["days"]))
    a2 = dict(arr, ext_start=np.int64(days.get_indexer([pd.Timestamp(SY.FOLDS[3])])[0]))
    n_ext = len(days) - int(a2["ext_start"])
    import exp1 as E1
    boots = E1.boot_sets(n_ext, 30, 7, seed=0)
    row, per, chs, bad = T.judge_case("DE", "syn", c, a2, ref, len(SY.FOLDS), SY.FOLDS, boots)
    assert bad == [] and row["n_days"] == n_ext
    assert {"U0:R_IS|delta_pp", "lag1:R_IS|delta_pp", "hour:R_IS|coverage_pct", "U0:R_B3|is"} <= set(row)
    p0, pB = per["lag1_vs_hour_is_pct"]
    assert len(pB) == 30 and p0 == pytest.approx(row["lag1_vs_hour_is_pct"])
    ref2 = ref.copy()
    m = (ref2["set"] == "U0") & (ref2["rule"] == "R_IS") & (ref2["fold"] == 0)
    ref2.loc[m, "idx"] = int(ref2.loc[m, "idx"].iloc[0]) + 1
    _, _, _, bad = T.judge_case("DE", "syn", c, a2, ref2, len(SY.FOLDS), SY.FOLDS, boots)
    assert bad == ["U0:R_IS 第 0 折的选择与参考不同"]


def test_verdict45_rules():
    rows = [{"U0:R_IS|delta_pp": d1, "lag1:R_IS|delta_pp": d2} for d1, d2 in [(5, 0.5), (6, -0.5), (4, 1.0)]]
    tab = {"lag1_vs_hour_is_pct": {"median": -0.5, "lo": -1.0, "hi": 0.2}, "rb3_vs_ris_is_pct": {"median": 0.2}}
    v = T.verdict45(rows, tab)
    assert v["holds"] and v["ris_delta_median"] == 5 and v["lag1_delta_median"] == 0.5
    v = T.verdict45(rows, dict(tab, lag1_vs_hour_is_pct={"median": 0.5, "lo": 0.1, "hi": 0.9}))
    assert not v["holds"] and not v["c_lag_is"]
    v = T.verdict45([{"U0:R_IS|delta_pp": 1.5, "lag1:R_IS|delta_pp": 0.0}] * 3, tab)
    assert not v["holds"] and not v["c_ris"]
