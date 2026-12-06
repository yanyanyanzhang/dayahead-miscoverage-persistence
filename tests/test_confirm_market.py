"""confirm_market 与 build_panel 新增规则的单元测试（合成数据）。python -m pytest tests/test_confirm_market.py -q"""

import numpy as np
import pandas as pd

import build_panel as BP
import confirm_market as CMK


def _panel(price_gap_days=0, rl_gap_share=0.0, netpos_gap_share=0.0, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2015-01-01", "2025-10-01", freq="h", tz="UTC", inclusive="left")
    loc = idx.tz_convert("Europe/Paris")
    p = pd.DataFrame(index=idx)
    p["local_date"] = loc.date
    p["dst_dup"] = False
    p["price"] = rng.normal(50, 10, len(p))
    p["residual_load_fc"] = rng.normal(40000, 5000, len(p))
    p["netpos"] = rng.normal(0, 1000, len(p))
    if price_gap_days:
        days = pd.date_range("2018-01-01", periods=price_gap_days, freq="7D").date
        p.loc[p["local_date"].isin(days), "price"] = np.nan
    if rl_gap_share:
        m = (loc.year == 2019) & (rng.random(len(p)) < rl_gap_share)
        p.loc[m, "residual_load_fc"] = np.nan
    if netpos_gap_share:
        m = (loc >= pd.Timestamp("2021-07-01", tz="Europe/Paris")) & (rng.random(len(p)) < netpos_gap_share)
        p.loc[m, "netpos"] = np.nan
    return p


def test_gate_pass():
    g = CMK.gate_numbers(_panel())
    assert g["decision"] == "pass" and g["price_incomplete_days"] == 0
    assert g["data_start_suggested"] == "2015-01-01"


def test_gate_price_failure_switches_to_be():
    g = CMK.gate_numbers(_panel(price_gap_days=30))           # 30 / 3835 ≈ 0.78% > 0.5%
    assert g["price_incomplete_days"] == 30 and g["decision"] == "fail_switch_to_BE"


def test_gate_residual_load_failure():
    g = CMK.gate_numbers(_panel(rl_gap_share=0.05))
    assert g["rl_missing_share_max"] > 0.02 and g["decision"] == "fail_switch_to_BE"


def test_gate_netpos_only_drops_axis():
    g = CMK.gate_numbers(_panel(netpos_gap_share=0.10))
    assert g["decision"] == "pass_without_net_import_axis"


def test_gate_counts_entirely_missing_days():
    p = _panel()
    p = p[p["local_date"] != pd.Timestamp("2020-02-02").date()]
    assert CMK.gate_numbers(p)["price_incomplete_days"] == 1


def test_late_start_only_for_registered_market():
    idx = pd.date_range("2021-01-01", periods=100, freq="h", tz="UTC")
    p = pd.DataFrame({"res_fc_wind_offshore": np.r_[np.full(40, np.nan), np.ones(55), np.full(5, np.nan)]}, index=idx)
    q = p.copy()
    first = BP.apply_late_start(p, "FR")
    assert first["res_fc_wind_offshore"] == idx[40]
    assert (p["res_fc_wind_offshore"].iloc[:40] == 0).all()
    assert p["res_fc_wind_offshore"].iloc[95:].isna().all()                # 开始报送之后的缺失不补 0
    assert BP.apply_late_start(q, "DE") == {} and q["res_fc_wind_offshore"].iloc[:40].isna().all()


def test_registries_do_not_change_de_es():
    import dataset as DS
    assert DS.TZ["DE"] == "Europe/Berlin" and DS.TZ["ES"] == "Europe/Madrid"
    assert BP.EXPECTED_RES_TECH["DE"] == ["res_fc_wind_onshore", "res_fc_wind_offshore", "res_fc_solar"]
    assert BP.EXPECTED_RES_TECH["ES"] == ["res_fc_wind_onshore", "res_fc_solar"]
    assert "DE" not in BP.LATE_START_TECH and "ES" not in BP.LATE_START_TECH
