"""
tests/test_bench_deep.py — bench_deep 的端到端冒烟与指标检查（合成数据）

    python tests/test_bench_deep.py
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
import exp1 as E1            # noqa: E402
import groups_learned as GL  # noqa: E402
import run_tft as RT         # noqa: E402
import bench_deep as BD      # noqa: E402

T, S = 913, 548


def synth():
    rng = np.random.default_rng(0)
    days = pd.date_range("2019-01-01", periods=T)
    risk = rng.uniform(size=(T, 24))
    y = 40 + 6 * rng.standard_t(5, size=(T, 24)) * (1 + 2 * (risk > 0.8))   # 高风险时段波动更大
    ex = np.ones((T, 24), bool)
    G = {"全样本": ex}
    for g in E1.GD[1:]:
        G[g] = (rng.random((T, 24)) < 0.2) & ex
    G["高残余负荷"] &= ~G["低残余负荷"]
    for g in E1.GE:
        G[g] = (rng.random((T, 24)) < 0.1) & ex
    D = {"days": days, "lo": np.full((T, 24), 30.0), "med": np.full((T, 24), 40.0), "hi": np.full((T, 24), 50.0),
         "exists": ex, "y": y, "G": G, "eps": 0.1, "horizon": T - S,
         "bounds": {"calib": (S, 730), "warmup": (730, 913), "test": (913, 913)}, "meta": {"qra_config_hash": "x"}}
    ver = np.array([f"{d:%Y%m}" for d in days], dtype=object)
    Ph = np.clip(risk + 0.05 * rng.normal(size=(T, 24)), 0, 1)
    Pn = np.full((T, 24), np.nan)
    A = {"days": days, "XF": np.full((T, 24, 1), 55.0, dtype=np.float32), "u_idx": 0}
    return D, (Ph, Pn, ver, {"high": {}, "neg": {}}), A


def test_end_to_end():
    D, fc, A = synth()
    fz = {"chosen": {"rolling_cqr_asym": {"window": 182}, "aci_asym": {"gamma": 0.005, "window": 182},
                     "mondrian_asym": {"window": 182}, "mondrian_vol_asym": {"window": 182},
                     "mondrian_ramp_asym": {"window": 182}, "mondrian_netimp_asym": {"window": 182},
                     "shrink_asym": {"window": 182, "kappa": 30, "agg": "max"},
                     "mvp_pooled_asym": {"n_buckets": 40, "eta_mult": 1.0, "window": 182},
                     "mgoqt_dual_asym": {"gamma_hour": 0.05, "gamma_group": 0.02, "window": 182}}}
    with tempfile.TemporaryDirectory() as tmp:
        old = (E1.load_data, E1.SPLITS, E1.ROOT, E1.LOCK, GL.from_cache, RT.build_arrays)
        E1.load_data = lambda m, info_set="snapshot", method="lear_qra": D
        E1.SPLITS, E1.ROOT, E1.LOCK = tmp, tmp, os.path.join(tmp, "none.json")
        GL.from_cache = lambda market, method, days, **k: tuple(x[:len(days)] if isinstance(x, np.ndarray) else x
                                                                for x in fc)
        RT.build_arrays = lambda market, verbose=True, **k: A
        try:
            json.dump(fz, open(E1.freeze_path("XX", "scaled"), "w"))
            json.dump({"chosen": {"lr": 0.02, "KI": 0.0}}, open(os.path.join(tmp, "bench_ext_XX_scaled.json"), "w"))
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                summ, risk = BD.main(["--market", "XX", "--base", "tcn_full", "--period", "warmup", "--n-boot", "50"])
            out = buf.getvalue()
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    BD.main(["--market", "XX", "--base", "tcn_full", "--period", "test"])
                raise AssertionError("测试期不带 --confirm-test 应拒绝")
            except SystemExit:
                pass
        finally:
            E1.load_data, E1.SPLITS, E1.ROOT, E1.LOCK, GL.from_cache, RT.build_arrays = old
    for k in ("main[G_D+G_L]", "main[G_D]", "main[G_D+规则]", "shrink[G_D+G_L]", "brusaferri", "raw"):
        assert k in summ, k
    assert "[G_L] 高价风险" in out and "降级 B（非主骨干" in out
    assert risk["neg"]["active_share"] == 0 and "未启用" in out
    r = risk["high"]
    assert r["pr_auc"] > r["base_rate"], "风险概率有信息时 PR-AUC 应高于基准事件率"
    assert 0.1 < r["group_share"] < 0.3


FZ = {"chosen": {"rolling_cqr_asym": {"window": 182}, "aci_asym": {"gamma": 0.005, "window": 182},
                 "mondrian_asym": {"window": 182}, "mondrian_vol_asym": {"window": 182},
                 "mondrian_ramp_asym": {"window": 182}, "mondrian_netimp_asym": {"window": 182},
                 "shrink_asym": {"window": 182, "kappa": 30, "agg": "max"},
                 "mvp_pooled_asym": {"n_buckets": 40, "eta_mult": 1.0, "window": 182},
                 "mgoqt_dual_asym": {"gamma_hour": 0.05, "gamma_group": 0.02, "window": 182}}}


def test_cal_matches_run_method_at_default_alpha():
    D, _, _ = synth()
    s = D["bounds"]["calib"][0]
    for m, prm in FZ["chosen"].items():
        L1, U1, _ = E1.run_method(m, prm, D, "scaled", s, s)
        L2, U2, _ = BD.cal(m, prm, D, "scaled", s, BD.K.ALPHA)
        assert np.array_equal(L1, L2, equal_nan=True) and np.array_equal(U1, U2, equal_nan=True), m


def _env(tmp, D, fc, A, extra_cols=None):
    old = (E1.load_data, E1.SPLITS, E1.ROOT, E1.LOCK, GL.from_cache, RT.build_arrays, BD.cache_arrays)
    E1.load_data = lambda m, info_set="snapshot", method="lear_qra": D
    E1.SPLITS, E1.ROOT, E1.LOCK = tmp, tmp, os.path.join(tmp, "none.json")
    GL.from_cache = lambda market, method, days, **k: tuple(x[:len(days)] if isinstance(x, np.ndarray) else x
                                                            for x in fc)
    RT.build_arrays = lambda market, verbose=True, **k: A
    BD.cache_arrays = lambda market, base, days, cols, **k: {c: (extra_cols or {})[c][:len(days)] for c in cols}
    json.dump(FZ, open(E1.freeze_path("XX", "scaled"), "w"))
    json.dump({"chosen": {"lr": 0.02, "KI": 0.0}}, open(os.path.join(tmp, "bench_ext_XX_scaled.json"), "w"))
    return old


def _restore(old):
    E1.load_data, E1.SPLITS, E1.ROOT, E1.LOCK, GL.from_cache, RT.build_arrays, BD.cache_arrays = old


def test_variants_alpha_seed_retuned():
    D, fc, A = synth()
    rng = np.random.default_rng(1)
    extra = {"q0_100": np.full((T, 24), 33.0), "q0_900": np.full((T, 24), 47.0),
             "q0_050_s1": np.full((T, 24), 29.0), "q0_500_s1": np.full((T, 24), 40.5), "q0_950_s1": np.full((T, 24), 51.0),
             "p_high_s1": rng.uniform(size=(T, 24)), "p_neg_s1": np.full((T, 24), np.nan)}
    a0, is0 = E1.ALPHA, BD.K.interval_score
    with tempfile.TemporaryDirectory() as tmp:
        old = _env(tmp, D, fc, A, extra)
        try:
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                summ80, _ = BD.main(["--market", "XX", "--base", "tcn_full", "--period", "warmup", "--n-boot", "30",
                                     "--alpha", "0.2"])
            out = buf.getvalue()
            assert "名义 80%" in out and "不作判定" in out
            assert E1.ALPHA == a0 and BD.K.interval_score is is0, "运行结束后必须恢复锁定模块的名义水平"
            assert 0.70 < summ80["main[G_D+G_L]"]["picp"] < 0.90, "80% 水平下主算法的覆盖应接近 80%"
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                BD.main(["--market", "XX", "--base", "tcn_full", "--period", "warmup", "--n-boot", "30", "--seed", "1"])
            assert "种子 1" in buf.getvalue()
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    BD.main(["--market", "XX", "--base", "tcn_full", "--period", "warmup", "--seed", "1",
                             "--alpha", "0.2"])
                raise AssertionError("种子敏感性只能在 90% 水平上做")
            except SystemExit:
                pass
            json.dump({"chosen": {"mgoqt_dual_asym": {"gamma_hour": 0.1, "gamma_group": 0.01, "window": 182}},
                       "cpid_chosen": {"lr": 0.05, "KI": 0.0}, "frozen_at": "x"},
                      open(os.path.join(tmp, "bench_base_tcn_full_XX_scaled.json"), "w"))
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                BD.main(["--market", "XX", "--base", "tcn_full", "--period", "warmup", "--n-boot", "30",
                         "--params", "retuned"])
            out = buf.getvalue()
            assert "重新选参" in out and "沿用冻结值" in out
            runs = sorted(os.listdir(os.path.join(tmp, "data", "meta", "runs")))
            assert any("@a80" in r for r in runs) and any("@s1" in r for r in runs) and any("@retuned" in r for r in runs)
        finally:
            _restore(old)


def test_corr_top_and_save_lu():
    D, fc, A = synth()
    with tempfile.TemporaryDirectory() as tmp:
        old = _env(tmp, D, fc, A)
        try:
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                s20, r20 = BD.main(["--market", "XX", "--base", "tcn_full", "--period", "warmup", "--n-boot", "30",
                                    "--save-lu"])
                s30, r30 = BD.main(["--market", "XX", "--base", "tcn_full", "--period", "warmup", "--n-boot", "30",
                                    "--top", "0.3", "--kappa-mult", "2.0", "--n-min", "60"])
            out = buf.getvalue()
            assert "|c−1|" in out and s20["main[G_D+G_L]"]["corr"] > 0 and s20["raw"]["corr"] == 0
            assert r30["high"]["group_share"] > r20["high"]["group_share"] + 0.05, "秩阈值 30% 时组应更大"
            runs = sorted(os.listdir(os.path.join(tmp, "data", "meta", "runs")))
            assert any("@top30_kappa2_nmin60" in r for r in runs)
            d = [r for r in runs if "@" not in r][0]
            z = np.load(os.path.join(tmp, "data", "meta", "runs", d, "lu.npz"))
            assert z["L"].shape[0] == len(z["methods"]) and z["L"].shape[1:] == z["y"].shape
        finally:
            _restore(old)


def test_conservative_info_set_is_passed_through():
    D, fc, A = synth()
    seen = {}
    with tempfile.TemporaryDirectory() as tmp:
        old = _env(tmp, D, fc, A)
        E1.load_data = lambda m, info_set="snapshot", method="lear_qra": seen.setdefault("load", info_set) and D
        GL.from_cache = lambda market, method, days, info_set="snapshot", **k: (
            seen.setdefault("gl", info_set), tuple(x[:len(days)] if isinstance(x, np.ndarray) else x for x in fc))[1]
        RT.build_arrays = lambda market, info_set="snapshot", verbose=True, **k: seen.setdefault("arr", info_set) and A
        try:
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                BD.main(["--market", "XX", "--base", "tcn_full", "--period", "warmup", "--n-boot", "20",
                         "--info-set", "conservative"])
            assert seen == {"load": "conservative", "gl": "conservative", "arr": "conservative"}, seen
            assert "信息集 conservative" in buf.getvalue() and "不作判定" in buf.getvalue()
            assert any("@cons" in r for r in os.listdir(os.path.join(tmp, "data", "meta", "runs")))
        finally:
            _restore(old)


def test_subperiod_windows():
    days = pd.date_range("2021-01-01", "2025-09-30")
    ea = days.get_loc(pd.Timestamp("2021-07-01"))
    w = BD.subperiod_windows(days, ea, len(days))
    assert [x[0] for x in w] == ["2021H2", "2022", "2023", "2024", "2025Q1-3"]
    assert w[0][1] == ea and w[-1][2] == len(days)
    assert BD.subperiod_windows(days, 0, ea) == []


def test_average_precision():
    z = np.array([1, 0, 1, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
    assert abs(BD.average_precision(p, z) - (1 + 2 / 3) / 2) < 1e-12
    assert np.isnan(BD.average_precision(p, np.zeros(5)))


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
