"""任务 26（v9.30 R116）与 dnn.StackedNet 初始化修正的单元测试：合成数据，不需要缓存或面板。
在项目根目录：python -m pytest tests/test_t26_ddnn_init.py -q"""

import json
import math
import os
import pickle

import numpy as np
import pandas as pd
import pytest
import torch

import dnn
import lear as L
import run_dnn as R
from posthoc import t26_ddnn_init as T26


def _old_stacked_weights(M, dims, seeds):
    """修正前 StackedNet 的写法（逐字照抄），用来确认 legacy 与正式缓存所用实现逐位相同。"""
    out = []
    for a, c in zip(dims[:-1], dims[1:]):
        w = torch.empty(M, a, c)
        for m in range(M):
            g = torch.Generator().manual_seed(int(seeds[m]))
            bound = math.sqrt(6.0 / (a + c))
            w[m].uniform_(-bound, bound, generator=g)
        out.append(w)
    return out


def test_legacy_is_bitwise_the_old_implementation():
    seeds = [202110 * 10 + j for j in range(3)]
    net = dnn.StackedNet(3, 12, "JSU", 16, 2, seeds=seeds, init="legacy")
    old = _old_stacked_weights(3, [12, 16, 16, 24 * 4], seeds)
    for w, o in zip(net.W, old):
        assert torch.equal(w.detach(), o)


def test_default_init_is_legacy():
    a = dnn.StackedNet(2, 12, "JSU", 16, 2, seeds=[5, 6])
    b = dnn.StackedNet(2, 12, "JSU", 16, 2, seeds=[5, 6], init="legacy")
    assert all(torch.equal(x, y) for x, y in zip(a.W, b.W))


def test_independent_keeps_first_layer_and_decorrelates_the_rest():
    seeds = [11, 12]
    leg = dnn.StackedNet(2, 12, "JSU", 16, 2, seeds=seeds, init="legacy")
    ind = dnn.StackedNet(2, 12, "JSU", 16, 2, seeds=seeds, init="independent")
    assert torch.equal(leg.W[0], ind.W[0])                       # 第 1 层不变
    assert not torch.equal(leg.W[1], ind.W[1])
    rl = {r["layer"]: r["corr_with_layer1_stream"] for r in T26.layer_correlation(leg)}
    ri = {r["layer"]: r["corr_with_layer1_stream"] for r in T26.layer_correlation(ind)}
    assert all(v > 0.999 for v in rl.values()), "legacy：后续层是第 1 层随机序列的缩放拷贝"
    assert all(abs(v) < 0.3 for v in ri.values()), "independent：各层互不相关"
    # Glorot 均匀界不变
    for w, (a, c) in zip(ind.W, [(12, 16), (16, 16), (16, 96)]):
        assert w.abs().max() <= math.sqrt(6.0 / (a + c)) + 1e-7


def test_bad_init_rejected():
    with pytest.raises(ValueError):
        dnn.StackedNet(1, 4, "JSU", 4, 1, seeds=[0], init="keras")


def test_fit_predict_members_accepts_init():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(140, 5))
    Y = X[:, :1] * 2 + rng.normal(size=(140, 24))
    kw = dict(head="JSU", qs=(0.05, 0.5, 0.95), seeds=(1, 2), device="cpu",
              hp={"hidden": 8}, train={"max_epochs": 4, "patience": 2})
    a, _ = dnn.fit_predict_members(X[:100], Y[:100], X[100:130], Y[100:130], X[130:], init="legacy", **kw)
    b, _ = dnn.fit_predict_members(X[:100], Y[:100], X[100:130], Y[100:130], X[130:], init="independent", **kw)
    assert all(np.isfinite(q).all() for q in a + b)
    assert not np.allclose(a[0], b[0])


def test_verdict_rules():
    def rows(mk, leg, ind):
        r = []
        for k, (l, i) in enumerate(zip(leg, ind)):
            r += [{"market": mk, "init": "legacy", "seed_set": k, "month": "2021-11", "n_extreme": l},
                  {"market": mk, "init": "independent", "seed_set": k, "month": "2021-11", "n_extreme": i}]
        return r
    per, ov = T26.verdict(rows("DE", [40, 30, 20], [0, 5, 10]) + rows("ES", [10, 0, 0], [0, 0, 0]))
    p = per.set_index("market")
    assert ov == "rebuild" and p.loc["DE", "init_is_main_cause"] and not p.loc["ES", "init_is_main_cause"]
    assert not p.loc["ES", "reproduced"] and p.loc["DE", "legacy_sets_with_extremes"] == 3
    per, ov = T26.verdict(rows("DE", [40, 30, 20], [20, 10, 5]))          # 35 > 90 / 3
    assert ov == "disclose"
    per, ov = T26.verdict(rows("DE", [5, 4, 3], [0, 0, 0]))               # L = 12 < 15：无从归因
    assert ov == "disclose" and not per.iloc[0]["reproduced"]
    per, ov = T26.verdict(rows("DE", [10, 10, 10], [10, 0, 0]))           # 恰好等于 L / 3：成立
    assert ov == "rebuild"


def test_accuracy_excludes_bad_slots():
    y = np.zeros((2, 24))
    Q = np.zeros((2, 24, 9))
    Q[0, 0, :] = 900.0
    V = np.ones((2, 24), bool)
    bad = np.zeros((2, 24), bool)
    bad[0, 0] = True
    qs = list(L.QUANTILES)
    a = T26.accuracy(y, Q, V, qs)
    b = T26.accuracy(y, Q, V, qs, bad)
    assert a["n"] == 48 and b["n"] == 47 and b["mae"] == 0.0 and a["rmse"] > 100


def _fake_data(path):
    rng = np.random.default_rng(3)
    days = pd.date_range("2015-01-01", "2022-01-31", freq="D")
    n = len(days)
    Y = rng.normal(50, 10, size=(n, 24))
    X = np.column_stack([np.r_[np.full(1, np.nan), Y[:-1, 0]], rng.normal(size=n)])
    data = L.LEARData("DE", days, X, Y, np.ones((n, 24), bool), ["lag", "z"], ("load_fc",))
    with open(path, "wb") as f:
        pickle.dump(data, f)


def test_run_end_to_end_small(tmp_path, monkeypatch):
    df = tmp_path / "data.pkl"
    _fake_data(df)
    R._W.clear()
    out = tmp_path / "out"
    out.mkdir()
    res = T26.run(["DE", "FR"], str(out), device="cpu", months=("2021-11", "2021-12"), seed_sets=(0, 1),
                  fit_kw={"hp": {"hidden": 8}, "train": {"max_epochs": 3, "patience": 2}}, data_file=str(df))
    runs = pd.read_csv(out / "runs.csv")
    assert len(runs) == 2 * 2 * 2 and set(runs["init"]) == set(T26.INITS)
    assert (runs["n_extreme"] == 0).all()                         # 合成价格不会出现 500 €/MWh 的误差
    assert res["overall"] == "disclose" and res["by_market"][0]["reproduced"] is False
    corr = pd.read_csv(out / "layer_correlation.csv")
    assert (corr.loc[corr["init"] == "legacy", "corr_with_layer1_stream"] > 0.999).all()
    assert json.load(open(out / "verdict.json", encoding="utf-8"))["rule"]["min_legacy"] == T26.MIN_LEGACY
    assert len(list(out.glob("q_DE_*_k*_*.npz"))) == 8
    # 两种子组的种子互不重叠
    assert set(T26.seeds_for(pd.Timestamp("2021-11-01"), 0)).isdisjoint(T26.seeds_for(pd.Timestamp("2021-11-01"), 1))


def test_run_dnn_config_unchanged_for_legacy_and_separate_for_independent(tmp_path, monkeypatch):
    df = tmp_path / "data.pkl"
    _fake_data(df)
    R._W.clear()
    monkeypatch.setattr(R, "_panel_hash", lambda m: "x")
    monkeypatch.setattr(R.PER, "load_periods", lambda: {"phases": {"test": ["2021-07-01"]}})
    kw = dict(cache_root=str(tmp_path / "cache"), data_file=str(df),
              fit_kw={"hp": {"hidden": 8}, "train": {"max_epochs": 2, "patience": 1}})
    R.run("DE", "snapshot", "2021-12", "2021-12", "JSU", 4, "cpu", **kw)
    R.run("DE", "snapshot", "2021-12", "2021-12", "JSU", 4, "cpu", init="independent", **kw)
    base = tmp_path / "cache" / "DE" / "snapshot"
    c0 = json.load(open(base / "ddnn_jsu" / "_config.json", encoding="utf-8"))["config"]
    c1 = json.load(open(base / "ddnn_jsu_ind" / "_config.json", encoding="utf-8"))["config"]
    assert "init" not in c0 and c1["init"] == "independent"
