"""
tests/test_run_dnn.py — dnn.py 与 run_dnn.py 的不变量（合成数据，不需要真实面板）

    python tests/test_run_dnn.py
"""
import contextlib
import io
import os
import pickle
import sys
import tempfile

import numpy as np
import pandas as pd
from scipy.stats import johnsonsu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch      # noqa: E402
import cache as C  # noqa: E402
import dnn         # noqa: E402
import lear as L   # noqa: E402
import run_dnn as R  # noqa: E402


def test_jsu_matches_scipy():
    rng = np.random.default_rng(0)
    loc, sc, tw, sk, y = rng.normal(size=6), rng.uniform(.5, 2, 6), rng.uniform(1, 3, 6), rng.normal(size=6), rng.normal(size=6)
    par = {k: torch.tensor(v)[None] for k, v in dict(loc=loc, scale=sc, tailweight=tw, skewness=sk).items()}
    lp = -dnn.nll("JSU", par, torch.tensor(y)[None]).numpy()[0]
    assert np.allclose(lp, johnsonsu.logpdf(y, sk, tw, loc, sc)), "JSU 对数密度应与 scipy 一致（tfp 同一参数化）"
    Q = dnn.quantiles("JSU", {k: v.numpy() for k, v in par.items()}, [0.05, 0.95])[0]
    assert np.allclose(Q[:, 1], johnsonsu.ppf(0.95, sk, tw, loc, sc))


def test_default_has_no_input_batchnorm():
    """作者的 Model(inputs=BatchNorm 输出) 在 Keras 2 中丢弃了 BatchNorm；默认须与作者实际网络一致。"""
    assert all(hp["input_bn"] is False for hp in dnn.AUTHOR_HP.values())
    net = dnn.Net(10, "JSU", 8, 2)
    assert not any(isinstance(m, torch.nn.BatchNorm1d) for m in net.modules())
    net = dnn.Net(10, "JSU", 8, 2, input_bn=True)
    assert any(isinstance(m, torch.nn.BatchNorm1d) for m in net.modules())


def test_fit_predict_learns_and_masks_nan():
    rng = np.random.default_rng(1)
    n, d = 300, 6
    X = rng.normal(size=(n + 20, d))
    Y = X[:, :1] * 3 + rng.normal(size=(n + 20, 24))
    Y[::7, 2] = np.nan                                            # 春季缺槽式的目标缺失
    Q, info = dnn.fit_predict(X[:240], Y[:240], X[240:n], Y[240:n], X[n:], head="JSU",
                              qs=(0.05, 0.5, 0.95), seed=0, device="cpu", train={"max_epochs": 60, "patience": 20})
    assert Q.shape == (20, 24, 3) and np.isfinite(Q).all() and (np.diff(Q, axis=-1) >= 0).all()
    yt = Y[n:]
    cov = np.nanmean((yt >= Q[..., 0]) & (yt <= Q[..., 2]))
    assert 0.75 < cov <= 1.0, f"90% 区间覆盖应大致合理，得到 {cov:.2f}"
    assert np.corrcoef(Q[:, 0, 1], X[n:, 0])[0, 1] > 0.8, "中位数应学到 X 的主效应"


def test_run_writes_monthly_cache_without_leak():
    rng = np.random.default_rng(2)
    days = pd.date_range("2015-01-01", "2016-03-31", freq="D")
    n = len(days)
    ex = np.ones((n, 24), bool)
    Y = rng.normal(40, 5, size=(n, 24))
    X = np.column_stack([np.r_[np.full(7, np.nan), Y[:-7, 0]], rng.normal(size=n)])
    data = L.LEARData("DE", days, X, Y, ex, ["a", "b"], ("load_fc",))
    seen = {}
    orig_fit = dnn.fit_predict_members

    def spy(Xtr, Ytr, Xva, Yva, Xte, **k):
        seen.setdefault("n_te", []).append(len(Xte))
        return orig_fit(Xtr, Ytr, Xva, Yva, Xte, **k)

    fit_kw = {"train": {"max_epochs": 5, "patience": 3}}
    with tempfile.TemporaryDirectory() as tmp:
        old = (R.L.lear_inputs, R.DS.load_panel, R._panel_hash, R.PER.load_periods, dnn.fit_predict_members)
        R._W.clear()
        R.DS.load_panel = lambda m, info_set=None: None
        R.L.lear_inputs = lambda panel, market: data
        R._panel_hash = lambda m: "synthetic"
        R.PER.load_periods = lambda: {"phases": {"test": ["2016-03-01"]}}
        dnn.fit_predict_members = spy
        try:
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                R.run("DE", "snapshot", "2016-02", "2016-03", "JSU", 1, "cpu", cache_root=tmp, fit_kw=fit_kw)
                R.run("DE", "snapshot", "2016-02", "2016-03", "JSU", 1, "cpu", cache_root=tmp, fit_kw=fit_kw)
                old_hp = dict(dnn.AUTHOR_HP["JSU"])
                dnn.AUTHOR_HP["JSU"]["input_bn"] = True                           # 换一套配置
                try:
                    R.run("DE", "snapshot", "2016-02", "2016-03", "JSU", 1, "cpu", cache_root=tmp, fit_kw=fit_kw)
                except SystemExit:
                    print("配置冲突已拦截")
                finally:
                    dnn.AUTHOR_HP["JSU"].update(old_hp)
            out = buf.getvalue()
            df = C.read("DE", "snapshot", "ddnn_jsu_m1", root=tmp)
        finally:
            (R.L.lear_inputs, R.DS.load_panel, R._panel_hash, R.PER.load_periods, dnn.fit_predict_members) = old
            R._W.clear()
    assert out.count("已在缓存，跳过") == 2, "第二次运行应跳过已写入的两个月"
    assert "配置冲突已拦截" in out, "目录里是另一套配置时应拒绝续跑，而不是把旧月份当成已完成"
    assert "测试期：不显示指标" in out and out.count("90% 覆盖") == 1, "测试期月份不应打印指标"
    assert seen["n_te"] == [29, 31], "每月只预测该月的交付日"
    feb = df[pd.to_datetime(df["target_date"]).dt.month == 2]
    assert (pd.to_datetime(feb["label_cutoff"]) == pd.Timestamp("2016-01-31")).all(), "标签截止应为上月末"
    assert (feb["model_version"] == "201602").all()


def test_members_batched_are_independent():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(260, 5))
    Y = X[:, :1] * 2 + rng.normal(size=(260, 24))
    kw = dict(hp={"hidden": 16}, train={"max_epochs": 30, "patience": 8}, device="cpu")
    Q4, i4 = dnn.fit_predict_members(X[:200], Y[:200], X[200:240], Y[200:240], X[240:], seeds=(5, 6, 7, 8), **kw)
    Q1, i1 = dnn.fit_predict_members(X[:200], Y[:200], X[200:240], Y[200:240], X[240:], seeds=(7,), **kw)
    assert np.array_equal(Q1[0], Q4[2]) and i1[0].best_epoch == i4[2].best_epoch, "成员之间必须互不影响"
    assert not np.array_equal(Q4[0], Q4[1]), "不同种子应得到不同成员"


def test_parallel_months_match_sequential():
    """并行走 spawn 子进程：数据、缓存目录与训练设置都以参数显式传入。"""
    rng = np.random.default_rng(3)
    days = pd.date_range("2015-01-01", "2016-04-30", freq="D")
    n = len(days)
    Y = rng.normal(40, 5, size=(n, 24))
    X = np.column_stack([np.r_[np.full(7, np.nan), Y[:-7, 0]], rng.normal(size=n)])
    data = L.LEARData("DE", days, X, Y, np.ones((n, 24), bool), ["a", "b"], ("load_fc",))
    fit_kw = {"hp": {"hidden": 8}, "train": {"max_epochs": 4, "patience": 2}}
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        data_file = os.path.join(tmp, "data.pkl")
        with open(data_file, "wb") as f:
            pickle.dump(data, f)
        old = (R._panel_hash, R.PER.load_periods)
        R._W.clear()
        R._panel_hash = lambda m: "synthetic"
        R.PER.load_periods = lambda: {"phases": {"test": ["2017-01-01"]}}
        try:
            for jobs, sub in ((1, "seq"), (2, "par")):
                root = os.path.join(tmp, sub)
                with contextlib.redirect_stdout(io.StringIO()):
                    R.run("DE", "snapshot", "2016-02", "2016-04", "JSU", 2, "cpu", jobs=jobs, threads=1,
                          cache_root=root, fit_kw=fit_kw, data_file=data_file)
                out[sub] = C.read("DE", "snapshot", "ddnn_jsu_m2", root=root)
        finally:
            R._panel_hash, R.PER.load_periods = old
            R._W.clear()
    q = C.qcol(0.95)
    a_, b_ = (out[k].sort_values(["target_date", "hour"])[q].to_numpy() for k in ("seq", "par"))
    assert len(a_) == len(b_) == (29 + 31 + 30) * 24
    assert np.allclose(a_, b_), "并行与串行应得到相同的缓存"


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
