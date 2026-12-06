"""
tests/test_groups_learned.py — 学习组 G_L 的不变量（v9.4 R32、R33；v9.5 R35）

    python tests/test_groups_learned.py
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import groups_learned as GL  # noqa: E402


def _versions(T, month_len=30):
    return np.array([f"v{t // month_len:03d}" for t in range(T)])


def _backcast(P, versions, noise=0.0, shift=0.0, rng=None):
    """每个版本在其部署前 90 天上的回算：真实发布值 + 噪声 + 平移（模拟新版本的尺度变化）。"""
    rng = rng or np.random.default_rng(9)
    out = {}
    for s in [t for t in range(len(versions)) if t == 0 or versions[t] != versions[t - 1]]:
        B = np.full_like(P, np.nan)
        lo = max(0, s - GL.REF_DAYS)
        B[lo:s] = P[lo:s] + noise * rng.normal(size=P[lo:s].shape) + shift
        out[versions[s]] = B
    return out


def test_rank_share_warmup_and_no_false_alarm():
    rng = np.random.default_rng(0)
    for P in (rng.uniform(size=(400, 24)), rng.beta(0.5, 5, size=(400, 24))):
        v = _versions(400)
        m, f, thr = GL.rank_groups(P, v, _backcast(P, v, noise=0.02))
        assert not m[:GL.MIN_REF].any(), "参照不足 60 天时组应为空"
        share = m[GL.REF_DAYS:].mean()
        assert 0.17 < share < 0.23, f"平稳时组占比应约 20%，得到 {share:.3f}"
        assert f.mean() < 0.01, f"平稳时（回算与发布值同分布）不应触发漂移，得到 {f.mean():.3f}"


def test_no_lookahead():
    rng = np.random.default_rng(1)
    P = rng.uniform(size=(300, 24))
    v = _versions(300)
    m1, _, _ = GL.rank_groups(P, v, _backcast(P, v))
    P2 = P.copy()
    P2[200:] = rng.uniform(size=(100, 24)) * 5
    m2, _, _ = GL.rank_groups(P2, v, _backcast(P2, v))
    assert np.array_equal(m1[:200], m2[:200]), "第 200 行及以后的概率不应影响之前的分组"


def test_inactive_head_empty_until_reference_accumulates():
    rng = np.random.default_rng(2)
    P = rng.uniform(size=(300, 24))
    P[:150] = np.nan                                              # 如 ES 负价头在前期未启用
    m, _, _ = GL.rank_groups(P, _versions(300))
    assert not m[:150 + GL.MIN_REF].any(), "未启用期间及其后参照不足 60 天时组应为空"
    assert m[150 + GL.REF_DAYS:].mean() > 0.15


def test_drift_guard_uses_paired_backcast():
    rng = np.random.default_rng(3)
    T = 240
    v = _versions(T, 120)                                         # 第 120 行换版本
    P = rng.uniform(0, 0.2, size=(T, 24))
    bc = _backcast(P, v, noise=0.01)
    bc[v[120]] = _backcast(P, v, noise=0.01, shift=0.5)[v[120]]   # 新版本回算整体上移
    P[120:] += 0.5                                                # 部署后发布值也随之上移
    m, f, thr = GL.rank_groups(P, v, bc)
    assert f[120:].all() and not f[:120].any(), "应在部署当天即标记整个新版本期"
    assert np.allclose(thr[150:, 0], thr[120, 0]), "标记后整个版本期沿用部署当天的阈值"
    _, f0, _ = GL.rank_groups(P, v, None)
    assert not f0.any(), "没有回算时不做检查"


def test_learned_and_rule_groups():
    rng = np.random.default_rng(4)
    T = 200
    Ph, Pn = rng.uniform(size=(T, 24)), rng.uniform(size=(T, 24))
    Pn[:, :] = np.nan                                             # 负价头未启用
    GD = {"高波动": rng.uniform(size=(T, 24)) < 0.3, "低残余负荷": rng.uniform(size=(T, 24)) < 0.3}
    ex = np.ones((T, 24), bool)
    ex[50, 2] = False
    G, flags = GL.learned_groups(Ph, Pn, _versions(T), GD, ex)
    assert set(G) == set(GL.GL_NAMES)
    assert not G["负价风险"].any() and not G["低残余负荷∩负价风险"].any()
    assert (G["高波动∩高价风险"] <= G["高价风险"]).all() and (G["高波动∩高价风险"] <= GD["高波动"]).all()
    assert not G["高价风险"][50, 2], "不存在的时段不应入组"
    lo = rng.normal(10, 5, size=(T, 24))
    hi = lo + rng.uniform(5, 15, size=(T, 24))
    R, _ = GL.rule_groups(lo, hi, _versions(T), ex)
    assert (R["负价规则"] == (lo < 0) & ex).all()
    sizes = GL.group_sizes(G, pd.date_range("2020-01-01", periods=T))
    assert list(sizes.columns) == list(G) and len(sizes) == 7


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
