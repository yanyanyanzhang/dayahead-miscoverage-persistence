"""
tests/test_run_tft.py — run_tft.py 与 tft_dev.py 的不变量（合成数据，不需要真实面板）

    python tests/test_run_tft.py
"""
import contextlib
import io
import json
import os
import pickle
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import cache as C      # noqa: E402
import groups_learned as GL  # noqa: E402
import nets as N       # noqa: E402
import run_tft as RT   # noqa: E402
import tft_dev as TD   # noqa: E402

TINY = {"max_epochs": 3, "patience": 2}
CFG = {"lookback": 72, "d": 8, "heads": 2, "dropout": 0.0, "lr": 3e-3, "lam": 0.1, "price_transform": True}


def synth(neg=True, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2015-04-01", "2021-08-31", freq="D")
    n = len(days)
    load = rng.normal(size=(n, 24))
    y = 40 + 15 * load + 5 * rng.standard_t(5, size=(n, 24))
    if not neg:
        y = np.abs(y) + 1
    y[100, 2] = np.nan                                           # 春季缺槽
    u = np.full((n, 24), 60.0)
    XF = np.stack([load, rng.normal(size=(n, 24)), u, np.sin(np.arange(24))[None].repeat(n, 0)], -1)
    XF[100, 2] = np.nan
    flat = np.nan_to_num(y).ravel()
    XH = np.stack([flat[max(0, 24 * i - 336):24 * i] if i >= 14 else np.full(336, 40.0) for i in range(n)])
    XH = XH[..., None].astype(np.float32)
    return {"XH": XH, "XF": XF.astype(np.float32), "Y": y, "days": days, "feat": ["load", "x", "u_high_90d", "s"],
            "hist": ["price"], "u_idx": 2, "key": "synthetic"}


def test_fit_one_shapes_scale_and_inactive_head():
    A = synth(neg=False)
    d = A["days"]
    fi, vi, ti = (RT.rows_between(d, *r) for r in (("2015-04-01", "2019-09-30"), ("2019-10-01", "2019-12-31"),
                                                   ("2020-01-01", "2020-01-31")))
    for kind in ("TFT", "MLP", "TCN"):
        Q, P, info = RT.fit_one(A, fi, vi, ti, kind, CFG, 0, "cpu", train=TINY)
        assert Q.shape == (31, 24, 7) and (np.diff(Q, axis=-1) >= 0).all(), kind
        assert 20 < np.nanmedian(Q[..., 3]) < 70, f"{kind} 分位应回到原始价格尺度"
        assert info["active"] == [True, False], "没有负价时负价头不应启用"
        assert np.isnan(P[..., 1]).all() and np.isfinite(P[..., 0]).all()


def _dev(tmp, data_file):
    old = (TD.STAGE1_TFT, TD.STAGE2, TD.SEEDS, TD.SEEDS2)
    TD.STAGE1_TFT = {"lookback": (72,), "d": (8,), "heads": (2,), "dropout": (0.0,), "lr": (3e-3, 1e-3)}
    TD.STAGE2 = {"lam": (0.05, 0.1)}
    TD.SEEDS, TD.SEEDS2 = (0,), (1,)
    try:
        argv = ["--market", "DE", "--kind", "TFT", "--splits", tmp, "--logdir", tmp]
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            rec = TD.main(argv, train=TINY, data_file=data_file)
        return rec, buf.getvalue(), argv
    finally:
        TD.STAGE1_TFT, TD.STAGE2, TD.SEEDS, TD.SEEDS2 = old


def level_shift(seed=0):
    """价格水平在 2020 年突然上升到训练期从未见过的 3 倍（仿 2021 年能源危机），负荷驱动的日内形态不变。"""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2015-04-01", "2020-03-31", freq="D")
    n = len(days)
    level = np.where(days < "2020-01-01", 40.0, 120.0)[:, None]
    load = rng.normal(size=(n, 24))
    y = level * (1 + 0.25 * load) + 2 * rng.normal(size=(n, 24))
    flat = y.ravel()
    XH = np.stack([flat[24 * i - 336:24 * i] if i >= 14 else np.full(336, 40.0) for i in range(n)])[..., None]
    u = np.repeat(np.array([np.percentile(flat[max(0, 24 * i - 2160):24 * i], 95) if i >= 14 else 60.0
                            for i in range(n)])[:, None], 24, axis=1)
    vol = np.repeat(np.array([np.std(flat[max(0, 24 * i - 168):24 * i]) if i >= 14 else 10.0
                              for i in range(n)])[:, None], 24, axis=1)
    XF = np.stack([load, u, vol], -1).astype(np.float32)
    return {"XH": XH.astype(np.float32), "XF": XF, "Y": y, "days": days,
            "feat": ["load_fc", "u_high_90d", "price_vol_7d"], "hist": ["price"], "u_idx": 1, "key": "shift"}


def test_revin_extrapolates_to_unseen_price_level():
    A = level_shift()
    d = A["days"]
    fi, vi, ti = (RT.rows_between(d, *r) for r in (("2015-04-01", "2019-09-30"), ("2019-10-01", "2019-12-31"),
                                                   ("2020-02-01", "2020-03-31")))
    y = A["Y"][ti]
    err = {}
    for kind in ("TFT", "TCN"):
        for revin in (False, True):
            cfg = {**CFG, "lookback": 168, "d": 16, "lr": 3e-3, "price_transform": False, "revin": revin}
            Q, _, _ = RT.fit_one(A, fi, vi, ti, kind, cfg, 0, "cpu", train={"max_epochs": 15, "patience": 5})
            err[kind, revin] = float(np.mean(np.abs(Q[..., 3] - y)))
        assert err[kind, True] < 0.2 * err[kind, False], f"{kind} 按样本归一化应能外推到新价格水平：{err}"
        assert err[kind, True] < 10, f"{kind} 新水平下中位数误差应接近噪声水平：{err}"


def test_revin_uses_only_past_prices():
    A = level_shift(1)
    d = A["days"]
    fi, vi, ti = (RT.rows_between(d, *r) for r in (("2015-04-01", "2019-09-30"), ("2019-10-01", "2019-12-31"),
                                                   ("2020-01-10", "2020-01-10")))
    cfg = {**CFG, "lookback": 72, "d": 8, "price_transform": False, "revin": True}
    Q1, _, _ = RT.fit_one(A, fi, vi, ti, "MLP", cfg, 0, "cpu", train=TINY)
    A2 = dict(A)
    A2["Y"] = A["Y"].copy()
    A2["Y"][ti] += 1000.0                                   # 目标日价格改变不应影响它自己的预测
    Q2, _, _ = RT.fit_one(A2, fi, vi, ti, "MLP", cfg, 0, "cpu", train=TINY)
    assert np.allclose(Q1, Q2), "μ、σ 只能来自零点之前的历史价格"


def test_ffill_slot_is_causal_and_bounded():
    X = np.arange(20 * 24 * 2, dtype=float).reshape(20, 24, 2)
    X[5, 3, 0] = np.nan                                     # 单点缺失：取前一天同时段
    X[10:19, 7, 1] = np.nan                                 # 连续 9 天缺失：只填前 7 天
    X[0, 0, 0] = np.nan                                     # 第一天缺失：没有过去可取
    Y, filled, miss = RT.ffill_slot(X)
    assert Y[5, 3, 0] == X[4, 3, 0]
    assert np.isfinite(Y[10:17, 7, 1]).all() and np.isnan(Y[17:19, 7, 1]).all() and (Y[10:17, 7, 1] == X[9, 7, 1]).all()
    assert np.isnan(Y[0, 0, 0]) and miss == 11 and filled == 8


def test_input_clip_bounds_network_inputs():
    """近乎恒定的历史窗口会让 σ 落到下限，归一化后的输入极大；input_clip 应把网络输入限制在 ±clip。"""
    A = level_shift(2)
    A = dict(A)
    A["XH"] = A["XH"].copy()
    d = A["days"]
    ti = RT.rows_between(d, "2019-12-20", "2019-12-31")
    A["XH"][ti] = 40.0                                         # 回看窗口内价格恒定 → σ = 下限
    A["XF"] = A["XF"].copy()
    A["XF"][ti, :, 1] = 300.0                                  # u_high 远离 μ → (u − μ)/σ 极大
    fi, vi = (RT.rows_between(d, *r) for r in (("2015-04-01", "2019-09-30"), ("2019-10-01", "2019-12-19")))
    seen = {}
    orig = RT.N.build

    def spy(*a, **k):
        net = orig(*a, **k)
        f = net.forward

        def fwd(xh, xf):
            seen["max"] = max(seen.get("max", 0.0), float(xh.abs().max()), float(xf.abs().max()))
            return f(xh, xf)
        net.forward = fwd
        return net

    RT.N.build = spy
    try:
        for clip, expect in ((None, lambda m: m > 50), (10.0, lambda m: m <= 10.0 + 1e-6)):
            seen.clear()
            cfg = {**CFG, "lookback": 72, "d": 8, "price_transform": False, "revin": True, "input_clip": clip}
            Q, _, _ = RT.fit_one(A, fi, vi, ti, "MLP", cfg, 0, "cpu", train=TINY)
            assert expect(seen["max"]), f"input_clip={clip} 时网络输入最大绝对值 {seen['max']:.1f}"
            assert np.isfinite(Q).all()
    finally:
        RT.N.build = orig


def test_lock_blocks_concurrent_writer():
    import subprocess
    with tempfile.TemporaryDirectory() as tmp:
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            open(os.path.join(tmp, ".lock"), "w").write(str(p.pid))
            try:
                RT._acquire_lock(tmp)
                raise AssertionError("另一个存活进程持有锁时应拒绝")
            except SystemExit:
                pass
        finally:
            p.kill()
            p.wait()
        lock = RT._acquire_lock(tmp)                         # 持锁进程已结束：可以接管
        assert open(lock).read() == str(os.getpid())
        RT._release_lock(lock)
        assert not os.path.exists(lock)


def test_nonexistent_slot_uses_same_day_neighbour():
    X = np.arange(4 * 24 * 3, dtype=float).reshape(4, 24, 3)
    X[2, 2, :] = np.nan                                    # 春季夏令时：02:00 整行缺失
    X[2, 0, :] = np.nan                                    # 当天第一个时段整行缺失：只能取后一个
    X[3, 5, 1] = np.nan                                    # 存在时段的零星缺失：不归这里处理
    Y, n = RT.fill_nonexistent_slots(X)
    assert n == 2
    assert np.array_equal(Y[2, 2], X[2, 1]), "应取同一天前一个时段，而不是前一天同一时段"
    assert np.array_equal(Y[2, 0], X[2, 1]), "第一个时段缺失时取同一天后一个时段"
    assert np.isnan(Y[3, 5, 1]), "零星缺失留给 R39 的向前填补"
    Z, _, _ = RT.ffill_slot(Y)
    assert Z[3, 5, 1] == X[2, 5, 1]


def test_pipeline_change_invalidates_dev_log_and_file():
    with tempfile.TemporaryDirectory() as tmp:
        df = os.path.join(tmp, "a.pkl")
        pickle.dump(synth(), open(df, "wb"))
        rec, _, argv = _dev(tmp, df)
        os.remove(os.path.join(tmp, "tft_dev_DE_TFT.json"))
        old = RT.IMPUTE_RULE
        RT.IMPUTE_RULE = old + " (changed)"                   # 模拟数据管线改变
        try:
            rec2, out2, _ = _dev(tmp, df)
            assert "待运行 0" not in out2 and rec2["pipeline"] != rec["pipeline"], "管线改变后不得复用旧成绩"
            devf = os.path.join(tmp, "stale.json")
            json.dump({**rec, "pipeline": rec["pipeline"]}, open(devf, "w"))
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    RT.run("DE", "TFT", False, start="2020-01", end="2020-01", device="cpu", cache_root=tmp,
                           train=TINY, data_file=df, dev_file=devf, n_seeds=1)
                raise AssertionError("选参所用管线与当前不同时应拒绝生成缓存")
            except SystemExit:
                pass
        finally:
            RT.IMPUTE_RULE = old


def test_dev_selects_freezes_and_resumes():
    with tempfile.TemporaryDirectory() as tmp:
        df = os.path.join(tmp, "a.pkl")
        pickle.dump(synth(), open(df, "wb"))
        rec, out, argv = _dev(tmp, df)
        assert set(rec["chosen"]) == {"lookback", "d", "heads", "dropout", "lr", "lam", "price_transform", "revin"}
        assert rec["chosen"]["revin"] is True and rec["chosen"]["price_transform"] is False
        assert os.path.exists(os.path.join(tmp, "tft_dev_DE_TFT.json"))
        tag = RT.pipeline_tag(pickle.load(open(df, "rb")))
        assert rec["pipeline"] == tag
        lines = open(os.path.join(tmp, f"tft_dev_DE_TFT_{tag}.jsonl")).read().splitlines()
        assert len(lines) == 4, "阶段一 2 组 + 阶段二 2 组全部用新种子重新评估，共 4 次训练（不复用阶段一成绩）"
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                TD.main(argv, train=TINY, data_file=df)
            raise AssertionError("已冻结的选参结果不带 --force 不应改写")
        except SystemExit:
            pass
        os.remove(os.path.join(tmp, "tft_dev_DE_TFT.json"))          # 模拟中断后重跑：日志里的组合应全部跳过
        rec2, out2, _ = _dev(tmp, df)
        assert "待运行 0" in out2 and rec2["chosen"] == rec["chosen"]


def test_run_writes_cache_blind_and_seed_columns():
    with tempfile.TemporaryDirectory() as tmp:
        df = os.path.join(tmp, "a.pkl")
        pickle.dump(synth(), open(df, "wb"))
        devf = os.path.join(tmp, "dev.json")
        json.dump({"chosen": CFG, "frozen_at": "x"}, open(devf, "w"))
        old = RT.PER.load_periods
        RT.PER.load_periods = lambda: {"phases": {"test": ["2020-02-01"]}}
        try:
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                RT.run("DE", "TFT", False, start="2020-01", end="2020-02", device="cpu", cache_root=tmp,
                       train=TINY, data_file=df, dev_file=devf, n_seeds=2)
                RT.run("DE", "TFT", False, start="2020-01", end="2020-02", device="cpu", cache_root=tmp,
                       train=TINY, data_file=df, dev_file=devf, n_seeds=2)
            out = buf.getvalue()
            c = C.read("DE", "snapshot", "tft_full", root=tmp)
            bdir = os.path.join(C.method_dir("DE", "snapshot", "tft_full", tmp), "_backcast")
            assert sorted(os.listdir(bdir)) == ["202001.parquet", "202002.parquet"], "每月应另存验证集回算"
            A = pickle.load(open(df, "rb"))
            Ph, Pn, ver, bc = GL.from_cache("DE", "tft_full", A["days"], root=tmp)
            jan = np.flatnonzero(A["days"].month.isin([1]) & (A["days"].year == 2020))
            assert (ver[jan] == "202001").all() and np.isfinite(Ph[jan]).any()
            b = bc["high"]["202001"]
            val = np.flatnonzero((A["days"] >= "2019-10-01") & (A["days"] <= "2019-12-31"))
            assert np.isfinite(b[val]).mean() > 0.95 and np.isnan(np.delete(b, val, axis=0)).all(), \
                "回算只覆盖该版本的早停验证集"
        finally:
            RT.PER.load_periods = old
    assert out.count("已在缓存，跳过") == 2
    assert out.count("pinball") == 1 and "测试期：不显示指标" in out, "测试期月份不应打印指标"
    for col in [C.qcol(t) for t in N.TAUS] + ["p_high", "p_neg", "q0_050_s1", "p_high_s0"]:
        assert col in c.columns, col
    jan = c[pd.to_datetime(c["target_date"]).dt.month == 1]
    assert (pd.to_datetime(jan["label_cutoff"]) == pd.Timestamp("2019-12-31")).all()
    ex = c["exists"].astype(bool)
    assert c.loc[ex, "p_neg"].notna().all(), "有负价的市场负价头应启用"


def test_parallel_matches_sequential():
    with tempfile.TemporaryDirectory() as tmp:
        df = os.path.join(tmp, "a.pkl")
        pickle.dump(synth(), open(df, "wb"))
        devf = os.path.join(tmp, "dev.json")
        json.dump({"chosen": CFG, "frozen_at": "x"}, open(devf, "w"))
        old = RT.PER.load_periods
        RT.PER.load_periods = lambda: {"phases": {"test": ["2021-07-01"]}}
        res = {}
        try:
            for jobs in (1, 2):
                root = os.path.join(tmp, f"j{jobs}")
                with contextlib.redirect_stdout(io.StringIO()):
                    RT.run("DE", "MLP", False, start="2020-01", end="2020-02", device="cpu", jobs=jobs,
                           cache_root=root, train=TINY, data_file=df, dev_file=devf, n_seeds=1)
                res[jobs] = C.read("DE", "snapshot", "mlp_full", root=root).sort_values(["target_date", "hour"])
        finally:
            RT.PER.load_periods = old
    q = C.qcol(0.95)
    assert np.allclose(res[1][q].to_numpy(), res[2][q].to_numpy(), equal_nan=True), "并行与串行应一致"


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
