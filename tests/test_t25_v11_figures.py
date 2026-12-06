"""任务 25（v9.29 R115）的单元测试：合成数据，不需要缓存或面板。
在项目根目录：python -m pytest tests/test_t25_v11_figures.py -q"""

import json
import os

import numpy as np
import pandas as pd
import pytest

from posthoc import common as CM
from posthoc import t23_temporal_effect as T23
from posthoc import t25_v11_figures as T25
from test_t24_descriptive_checks import _fake_project


def test_tuning_table_marks_selection_and_skips_copied_market():
    sel = {"DE": {"gamma_hour": 0.1, "log": [{"gamma_hour": g, "is": v} for g, v in
                                             ((0.02, 32.68), (0.05, 32.32), (0.1, 32.15), (0.2, 32.18), (0.5, 33.41))]},
           "FR": {"gamma_hour": 0.1, "copied_from": "DE", "log": []}}
    fr = pd.DataFrame({"market": ["DE"] * 2, "method": ["oqt_hour[γ=0.1]", "oqt_hour[γ=0.2]"],
                       "gamma_hour": [0.1, 0.2], "delta_pp": [8.0, 5.3]})
    t = T25.tuning_table(sel, fr)
    assert set(t["market"]) == {"DE"} and t["selected"].sum() == 1
    r = t.set_index("gamma_hour")
    assert r.loc[0.1, "dev_is_above_min_pct"] == pytest.approx(0.0)
    assert r.loc[0.2, "dev_is_above_min_pct"] == pytest.approx(100 * (32.18 / 32.15 - 1))
    assert r.loc[0.2, "test_delta_pp"] == 5.3 and np.isnan(r.loc[0.02, "test_delta_pp"])


def _setup(monkeypatch, tmp_path):
    _fake_project(monkeypatch, tmp_path)
    t23_dir = tmp_path / "t23"
    t23_dir.mkdir()
    T23.run(["DE", "ES", "FR"], str(t23_dir))
    sel = {"DE": {"gamma_hour": 0.2, "log": [{"gamma_hour": g, "is": 10 + g} for g in (0.05, 0.1, 0.2)]},
           "ES": {"gamma_hour": 0.2, "log": [{"gamma_hour": g, "is": 10 - g} for g in (0.05, 0.1, 0.2)]},
           "FR": {"gamma_hour": 0.2, "copied_from": "DE", "log": []}}
    t21_dir = tmp_path / "t21"
    t21_dir.mkdir()
    json.dump(sel, open(t21_dir / "selection.json", "w", encoding="utf-8"))
    dirs = {"t23_temporal_effect": str(t23_dir), "t21_hour_tuned": str(t21_dir)}
    monkeypatch.setattr(CM, "latest_out", lambda task: dirs.get(task))
    return t23_dir


def test_run_end_to_end(tmp_path, monkeypatch):
    _setup(monkeypatch, tmp_path)
    out = tmp_path / "t25"
    out.mkdir()
    res = T25.run(["DE", "ES", "FR"], str(out))
    for f in ("fig3_rolling_DE.png", "fig3_rolling_ES.png", "fig3_rolling_FR.png", "fig5_tuning.png",
              "fig5_tuning.pdf", "fig3_data.csv.gz", "fig5_data.csv", "checks.csv"):
        assert os.path.exists(out / f), f
    ck = pd.read_csv(out / "checks.csv")
    assert (ck["abs_diff_vs_t23"] <= T25.TOL_PP).all() and len(ck) == 3 * len(T25.FIG3)
    assert set(pd.read_csv(out / "fig5_data.csv")["market"]) == {"DE", "ES"}
    assert "fig5_tuning.png" in res["figures"]


def test_run_aborts_if_rolling_differs_from_t23(tmp_path, monkeypatch):
    t23_dir = _setup(monkeypatch, tmp_path)
    f = pd.read_csv(t23_dir / "frontier.csv", encoding="utf-8-sig")
    f.loc[f["method"] == "oqt_shared", "roll90_mad_gd_mean_pp"] += 0.1
    f.to_csv(t23_dir / "frontier.csv", index=False, encoding="utf-8-sig")
    out = tmp_path / "t25"
    out.mkdir()
    with pytest.raises(SystemExit):
        T25.run(["DE", "ES", "FR"], str(out))
