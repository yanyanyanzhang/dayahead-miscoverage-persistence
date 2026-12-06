"""
tests/test_bench_base.py — bench_base 的端到端冒烟与规则检查（合成数据）

    python tests/test_bench_base.py
"""
import argparse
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
import cache as C        # noqa: E402
import exp1 as E1        # noqa: E402
import lear as L         # noqa: E402
import bench_base as BB  # noqa: E402

T, S = 913, 548


def synth():
    rng = np.random.default_rng(0)
    days = pd.date_range("2019-01-01", periods=T)
    y = 40 + 6 * rng.standard_t(5, size=(T, 24))
    ex = np.ones((T, 24), bool)
    G = {"全样本": ex}
    for g in E1.GD[1:]:
        G[g] = (rng.random((T, 24)) < 0.2) & ex
    G["高残余负荷"] &= ~G["低残余负荷"]
    for g in E1.GE:
        G[g] = (rng.random((T, 24)) < 0.1) & ex

    def D_for(width):
        return {"days": days, "lo": np.full((T, 24), 40 - width), "med": np.full((T, 24), 40.0),
                "hi": np.full((T, 24), 40 + width), "exists": ex, "y": y, "G": G, "eps": 0.1,
                "horizon": T - S, "bounds": {"calib": (S, 730), "warmup": (730, 913), "test": (913, 913)},
                "meta": {"qra_config_hash": f"w{width}"}}

    def cache_for(width):
        rows = []
        for i, d in enumerate(days):
            f = pd.DataFrame({"target_date": d, "hour": np.arange(24), "exists": True})
            for q in L.QUANTILES:
                f[C.qcol(q)] = 40 + width * (q - 0.5) / 0.45
            rows.append(f)
        return pd.concat(rows, ignore_index=True)

    return {"lear_qra": D_for(10.0), "ddnn_jsu": D_for(8.0)}, {"lear_qra": cache_for(10.0), "ddnn_jsu": cache_for(8.0)}


def test_frozen_and_retuned_end_to_end():
    Ds, caches = synth()
    fz = {"chosen": {"rolling_cqr_asym": {"window": 182}, "aci_asym": {"gamma": 0.005, "window": 182},
                     "mondrian_asym": {"window": 182}, "shrink_asym": {"window": 182, "kappa": 30, "agg": "max"},
                     "mvp_pooled_asym": {"n_buckets": 40, "eta_mult": 1.0, "window": 182},
                     "mgoqt_dual_asym": {"gamma_hour": 0.05, "gamma_group": 0.02, "window": 182}}}
    fb = {"chosen": {"lr": 0.02, "KI": 0.0}}
    with tempfile.TemporaryDirectory() as tmp:
        old = (E1.load_data, E1.SPLITS, E1.ROOT, E1.LOCK, C.read, E1.GRID)
        E1.load_data = lambda m, info_set="snapshot", method="lear_qra": Ds[method]
        E1.SPLITS, E1.ROOT, E1.LOCK = tmp, tmp, os.path.join(tmp, "none.json")
        C.read = lambda market, info_set, method, **k: caches[method]
        E1.GRID = {k: v[:2] for k, v in E1.GRID.items()}          # 缩小网格，只为冒烟
        try:
            json.dump(fz, open(E1.freeze_path("XX", "scaled"), "w"))
            json.dump(fb, open(os.path.join(tmp, "bench_ext_XX_scaled.json"), "w"))
            ns = argparse.Namespace(market="XX", base="ddnn_jsu", score="scaled", params="frozen",
                                    period="warmup", block=7, n_boot=50, force=False, confirm_test=False)
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                BB.cmd_run(ns)
                BB.cmd_tune(ns)
                ns.params = "retuned"
                BB.cmd_run(ns)
            out = buf.getvalue()
            rec = json.load(open(BB.retuned_path("ddnn_jsu", "XX", "scaled")))
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    BB.cmd_tune(ns)
                raise AssertionError("已冻结的重新选参不带 --force 不应改写")
            except SystemExit:
                pass
            ns.period = "test"
            try:
                BB.cmd_run(ns)
                raise AssertionError("测试期不带 --confirm-test 应拒绝")
            except SystemExit:
                pass
        finally:
            E1.load_data, E1.SPLITS, E1.ROOT, E1.LOCK, C.read, E1.GRID = old
    assert out.count("vs brusaferri") == 2 and out.count("vs ddnn_raw") == 2
    assert '{"lr": 0.01, "KI": 10.0}' in out, "brusaferri 必须用作者默认参数"
    assert "基础预测质量" in out and "ddnn_jsu" in out and "lear_qra" in out
    assert set(rec["chosen"]) == set(BB.REF) and "cpid_chosen" in rec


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
