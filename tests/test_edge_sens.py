"""
tests/test_edge_sens.py — 边界敏感性脚本的判定规则与端到端冒烟（合成数据）

    python tests/test_edge_sens.py
"""
import contextlib
import io
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import exp1 as E1          # noqa: E402
import edge_sens as ESn    # noqa: E402

T, S = 913, 548


def test_edge_rules():
    g = E1.grid_for("mgoqt_dual_asym", "scaled")
    e = {k: x for k, x, _ in ESn.edge_params("mgoqt_dual_asym",
                                             {"gamma_hour": 0.02, "gamma_group": 0.05, "window": 182}, g)}
    assert e == {"gamma_hour": 0.01, "gamma_group": 0.1}, e
    e = ESn.edge_params("mgoqt_dual_asym", {"gamma_hour": 0.05, "gamma_group": 0.02, "window": 182}, g)
    assert e == [], "内部选参不应被判为边界"
    e = ESn.edge_params("aci", {"gamma": 0.0005, "window": 182}, E1.grid_for("aci", "scaled"))
    assert e and e[0][1] is None, "R17 已外延的参数不再外延"
    e = ESn.edge_params("mvp_pooled_asym", {"n_buckets": 20, "eta_mult": 0.5, "window": 182},
                        E1.grid_for("mvp_pooled_asym", "additive"), "additive")
    assert {k: x for k, x, _ in e} == {"n_buckets": 10, "eta_mult": 0.25}, "additive 口径没有外延记录，应可外延"
    e = ESn.edge_params("mvp_pooled_asym", {"n_buckets": 80, "eta_mult": 4.0, "window": 182},
                        E1.grid_for("mvp_pooled_asym", "scaled"), "scaled")
    assert e and e[0][1] is None, "scaled 口径的 η 倍数已由 R17 外延"
    e = ESn.edge_params("mondrian_asym", {"window": 365}, E1.grid_for("mondrian_asym", "scaled"))
    assert e and e[0][1] is None, "窗口不外延"


def test_end_to_end_smoke():
    rng = np.random.default_rng(0)
    y = 3 * rng.standard_t(5, size=(T, 24))
    ex = np.ones((T, 24), bool)
    G = {"全样本": ex}
    for g in E1.GD[1:]:
        G[g] = (rng.random((T, 24)) < 0.2) & ex
    G["高残余负荷"] &= ~G["低残余负荷"]
    for g in E1.GE:
        G[g] = (rng.random((T, 24)) < 0.1) & ex
    D = {"days": pd.date_range("2019-01-01", periods=T), "lo": np.full((T, 24), -2.0),
         "med": np.zeros((T, 24)), "hi": np.full((T, 24), 2.0), "exists": ex, "y": y, "G": G,
         "eps": 0.01, "horizon": T - S, "bounds": {"calib": (S, 730), "warmup": (730, 913)},
         "meta": {"qra_config_hash": "synthetic"}}
    fz = {"chosen": {"mgoqt_dual_asym": {"gamma_hour": 0.02, "gamma_group": 0.05, "window": 182},
                     "mondrian_asym": {"window": 365}}, "data": {"qra_config_hash": "synthetic"}}
    with tempfile.TemporaryDirectory() as tmp:
        old = (E1.load_data, E1.SPLITS, E1.ROOT, E1.LOCK, sys.argv)
        E1.load_data, E1.SPLITS, E1.ROOT, E1.LOCK = (lambda m: D), tmp, tmp, os.path.join(tmp, "x.json")
        sys.argv = ["edge_sens.py", "--market", "XX"]
        try:
            json.dump(fz, open(E1.freeze_path("XX", "scaled"), "w"))
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                ESn.main()
            out = buf.getvalue()
            assert out.count("外延点") >= 3, "mgoqt_dual 两个边界参数应产生 3 个外延组合"
            assert "窗口受历史长度限制" in out
        finally:
            E1.load_data, E1.SPLITS, E1.ROOT, E1.LOCK, sys.argv = old


def main():
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    f = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except AssertionError as e:
            print(f"  FAIL  {name}\n        {e}")
            f += 1
    print(f"\n通过 {len(tests) - f}   失败 {f}   （共 {len(tests)}）")
    return 1 if f else 0


if __name__ == "__main__":
    sys.exit(main())
