"""任务 27（v9.31 R117）的单元测试：合成数据，不需要缓存。在项目根目录：python -m pytest tests/test_t27_v11_figs46.py -q"""

import os

import numpy as np
import pandas as pd

from posthoc import common as CM
from posthoc import t27_v11_figs46 as T27

METHODS = ["raw", "rolling_cqr_asym", "aci_asym", "mondrian_asym", "mondrian_vol_asym", "shrink[G_D+G_L]",
           "mvp_pooled_asym", "brusaferri", "cpid_tuned", "main[G_D+G_L]", "main[G_D]", "main[G_D+规则]"]


def _frontier():
    rows = []
    for mk in ("DE", "ES", "FR"):
        for i, m in enumerate(METHODS):
            rows.append({"market": mk, "method": m, "family": "原运行", "gamma_hour": np.nan,
                         "delta_pp": 12 - i * 0.6, "wgce_gd_pp": 3 - i * 0.2, "mpiw": 70 + i, "is": 110 - i})
        for g in (0.02, 0.05, 0.1, 0.2, 0.5):
            rows.append({"market": mk, "method": f"oqt_hour[γ={g}]", "family": "只含小时项", "gamma_hour": g,
                         "delta_pp": 10 - 20 * g, "wgce_gd_pp": 2.5 - 3 * g, "mpiw": 80, "is": 107})
        rows.append({"market": mk, "method": "oqt_shared", "family": "共享截距对照", "gamma_hour": np.nan,
                     "delta_pp": 5.0, "wgce_gd_pp": 0.7, "mpiw": 80.3, "is": 104.6})
    return pd.DataFrame(rows)


def _battery(tmp_path):
    rows = []
    for mk in ("DE", "ES"):
        rows += [{"market": mk, "soc": "固定 1 MWh", "level": np.nan, "c_deg": 10.0, "strategy": s, "占完美预知": v}
                 for s, v in (("完美预知", 1.0), ("中位数点预测", 0.9))]
        for i, m in enumerate(METHODS):
            share = 0.6 - 0.01 * i if mk == "DE" else 0.3 + 0.001 * ((i * 7) % 5)
            rows.append({"market": mk, "soc": "固定 1 MWh", "level": 0.90, "c_deg": 10.0, "strategy": m,
                         "占完美预知": share})
            rows.append({"market": mk, "soc": "固定 1 MWh", "level": 0.80, "c_deg": 10.0, "strategy": m,
                         "占完美预知": 0.9})
    d = tmp_path / "t06"
    d.mkdir()
    pd.DataFrame(rows).to_csv(d / "battery_fixed_soc.csv", index=False, encoding="utf-8-sig")
    fr = pd.DataFrame([{"strategy": s, "占完美预知": v} for s, v in (("完美预知", 1.0), ("中位数点预测", 0.7))]
                      + [{"strategy": m, "占完美预知": 0.2 - 0.005 * i} for i, m in enumerate(METHODS)])
    p = tmp_path / "fr.csv"
    fr.to_csv(p, index=False, encoding="utf-8-sig")
    return str(d), str(p)


def test_spearman_matches_pandas():
    a, b = [3, 1, 2, 5, 4], [10, 30, 20, 0, 5]
    assert abs(T27.spearman(a, b) - pd.Series(a).corr(pd.Series(b), method="spearman")) < 1e-12


def test_run_end_to_end(tmp_path, monkeypatch):
    t23 = tmp_path / "t23"
    t23.mkdir()
    _frontier().to_csv(t23 / "frontier.csv", index=False, encoding="utf-8-sig")
    t06, frp = _battery(tmp_path)
    dirs = {"t23_temporal_effect": str(t23), "t06_battery": t06}
    monkeypatch.setattr(CM, "latest_out", lambda task: dirs.get(task))
    out = tmp_path / "out"
    out.mkdir()
    res = T27.run(["DE", "ES", "FR"], str(out), fr_path=frp)
    for f in ("fig4_frontier.png", "fig4_frontier.pdf", "fig6_storage.png", "fig6_storage.pdf",
              "fig4_data.csv", "fig6_data.csv", "checks.csv", "summary.json"):
        assert os.path.exists(out / f), f
    sd = pd.read_csv(out / "fig6_data.csv", encoding="utf-8-sig")
    assert set(sd["market"]) == {"DE", "ES", "FR"}
    assert not sd["strategy"].isin(["完美预知", "中位数点预测"]).any()          # 只画校准器与原始分位
    assert len(sd[sd["market"] == "DE"]) == len(METHODS)                        # 只取 90% 水平
    # DE：宽度递增、收益递减 → ρ = −1（不含原始分位）
    assert abs(res["rho"]["DE"] + 1) < 1e-12
    assert res["rho_matches_paper"] is False                                     # 合成数据不应与论文一致
