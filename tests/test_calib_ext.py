"""
tests/test_calib_ext.py — cpid 引擎与 bench_ext 的不变量（合成数据）

    python tests/test_calib_ext.py
（与作者结果的逐位核对另见 tests/repro_brusaferri.py，需要作者仓库）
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
import calib as K        # noqa: E402
import calib_ext as X    # noqa: E402
import exp1 as E1        # noqa: E402
import bench_ext as B    # noqa: E402

T, S = 913, 548


def synth(seed=0, T=T):
    rng = np.random.default_rng(seed)
    y = 3 * rng.standard_t(5, size=(T, 24))
    ex = np.ones((T, 24), bool)
    ex[400, 2] = ex[760, 2] = False                           # 春季 DST 式缺槽
    lo, med, hi = np.full((T, 24), -2.0), np.zeros((T, 24)), np.full((T, 24), 2.0)
    return y, ex, lo, med, hi


def test_registered_and_no_lookahead():
    assert "cpid" in K.TWO_SIDED, "导入 calib_ext 后 cpid 应已注册"
    y, ex, lo, med, hi = synth()
    sc = K.Score("additive", lo, hi, np.where(ex, y, np.nan), ex)
    L1, U1, _ = X.calibrate_cpid(sc, start=S)
    y2 = y.copy()
    y2[700:] += 40
    sc2 = K.Score("additive", lo, hi, np.where(ex, y2, np.nan), ex)
    L2, U2, _ = X.calibrate_cpid(sc2, start=S)
    assert np.allclose(L1[:700], L2[:700], equal_nan=True) and np.allclose(U1[:700], U2[:700], equal_nan=True), \
        "第 700 天及以后的价格不应影响此前的区间"
    assert not np.allclose(U1[701:], U2[701:]), "变动应影响此后的区间（测试本身有效）"
    assert np.isnan(L1[:S]).all(), "评估起点之前不输出"
    assert np.isnan(L1[400, 2]) and np.isnan(L1[760, 2]), "不存在的时段不输出"


def test_tracks_one_sided_target():
    """作者默认参数在平稳数据上每侧约 6%（比例步长与近期漏覆盖相关、积分项饱和尺度随 t 变弱），
    这是方法本身的性质（与作者代码逐位一致，见 repro_brusaferri.py），这里只检查量级与对称。"""
    y, ex, lo, med, hi = synth(1, T=1500)
    sc = K.Score("scaled", lo, hi, np.where(ex, y, np.nan), ex, med=med, eps=0.01)
    L, U, _ = X.calibrate_cpid(sc, start=200)
    v = np.isfinite(L[200:])
    below, above = (y[200:] < L[200:])[v].mean(), (y[200:] > U[200:])[v].mean()
    assert 0.04 < below < 0.075 and 0.04 < above < 0.075, f"两侧漏覆盖应在 4%–7.5%：{below:.3f} / {above:.3f}"
    assert abs(below - above) < 0.01, "对称数据上两侧应大致对称"


def test_series_matches_author_loop():
    """与作者 quantile_integrator 的逐句写法（含 covereds 全数组切片）对照。"""
    rng = np.random.default_rng(3)
    s = rng.normal(size=300)
    a, lr, KI, Tb = 0.05, 0.01, 10.0, 7
    Cs = X.csat()
    qs, qts, cov = np.zeros(300), np.zeros(300), np.zeros(300)
    for t in range(300):
        lo_ = max(t - Tb, 0)
        lr_t = lr * (s[lo_:t].max() - s[lo_:t].min()) if t > 0 else lr
        cov[t] = qs[t] >= s[t]
        grad = a if cov[t] else -(1 - a)
        integ = KI * X._tan_sat(((1 - cov)[:t].sum() - t * a) * np.log(t + 1) / (Cs * (t + 1)))
        if t < 299:
            qts[t + 1] = qts[t] - lr_t * grad
            qs[t + 1] = qts[t + 1] + integ
    assert np.allclose(X.cpid_series(s, a, lr, KI, Tb), qs, atol=0, rtol=0), "应与作者循环逐位一致"


def test_bench_ext_end_to_end():
    y, ex, lo, med, hi = synth(2)
    rng = np.random.default_rng(5)
    G = {"全样本": ex}
    for g in E1.GD[1:]:
        G[g] = (rng.random((T, 24)) < 0.2) & ex
    G["高残余负荷"] &= ~G["低残余负荷"]
    for g in E1.GE:
        G[g] = (rng.random((T, 24)) < 0.1) & ex
    D = {"days": pd.date_range("2019-01-01", periods=T), "lo": lo, "med": med, "hi": hi, "exists": ex,
         "y": np.where(ex, y, np.nan), "G": G, "eps": 0.01, "horizon": T - S,
         "bounds": {"calib": (S, 730), "warmup": (730, 913), "test": (913, 913)},
         "meta": {"qra_config_hash": "synthetic"}}
    fz = {"chosen": {"rolling_cqr_asym": {"window": 182}, "aci_asym": {"gamma": 0.005, "window": 182},
                     "mondrian_asym": {"window": 182},
                     "shrink_asym": {"window": 182, "kappa": 30, "agg": "max"},
                     "mgoqt_dual_asym": {"gamma_hour": 0.05, "gamma_group": 0.02, "window": 182}},
          "data": {"qra_config_hash": "synthetic"}}
    with tempfile.TemporaryDirectory() as tmp:
        old = (E1.load_data, E1.SPLITS, E1.ROOT, E1.LOCK)
        E1.load_data, E1.SPLITS, E1.ROOT = (lambda m: D), tmp, tmp
        E1.LOCK = os.path.join(tmp, "none.json")
        try:
            json.dump(fz, open(E1.freeze_path("XX", "scaled"), "w"))
            ns = argparse.Namespace(market="XX", score="scaled", period="warmup", block=7, n_boot=50,
                                    force=False, confirm_test=False)
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                B.cmd_tune(ns)
                B.cmd_run(ns)
            out = buf.getvalue()

            with open(B.freeze_path("XX", "scaled"), "r", encoding="utf-8") as f:
                rec = json.load(f)
            assert rec["chosen"]["lr"] in (0.0025, 0.005, 0.01, 0.02, 0.05, 0.1), rec["chosen"]
            assert "cpid_tuned" in out and "vs cpid_default" in out, "run 应输出两版 cpid 与成对比较"
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    B.cmd_tune(ns)
                raise AssertionError("已冻结的选参不带 --force 不应改写")
            except SystemExit:
                pass
            ns.period = "test"
            try:
                B.cmd_run(ns)
                raise AssertionError("测试期不带 --confirm-test 应拒绝")
            except SystemExit:
                pass
        finally:
            E1.load_data, E1.SPLITS, E1.ROOT, E1.LOCK = old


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
