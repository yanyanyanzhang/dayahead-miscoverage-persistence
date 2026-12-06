"""v9.37 补记 4 任务 46 的单元测试：合成数据。
python -m pytest tests/test_t46.py -q"""

import numpy as np
import pandas as pd
import pytest

from posthoc import t36_forward_selection as T36
from posthoc import t44_decisions as T44
from posthoc import t46_storage_revenue as T46
try:
    from tests import _synth_v935 as SY
    from tests.test_t42_t44 import patched, world, _boots      # noqa: F401（fixture 复用）
except ImportError:
    import _synth_v935 as SY
    from test_t42_t44 import patched, world, _boots            # noqa: F401


def test_pair_stats_point_and_identity_resample():
    rng = np.random.default_rng(0)
    ra, rb = 10 + rng.standard_normal(50), 9 + rng.standard_normal(50)
    ident = [np.arange(50)] * 3
    p0, pB, e0, eB = T46.pair_stats(ra, 20.0, rb, 0.0, 50, ident)
    a, b = (ra.sum() + 20.0) / 50, rb.mean()
    assert p0 == pytest.approx(100 * (a / b - 1)) and e0 == pytest.approx(a - b)
    assert np.allclose(pB, p0) and np.allclose(eB, e0)          # 恒等重抽样 = 点估计（期末项保持不变）


def test_pair_stats_ignores_indices_beyond_T():
    ra, rb = np.full(10, 2.0), np.full(10, 1.0)
    _, pB, _, eB = T46.pair_stats(ra, 0.0, rb, 0.0, 10, [np.r_[np.arange(10), 15, 20]])
    assert pB[0] == pytest.approx(100.0) and eB[0] == pytest.approx(1.0)


def _evaluate_both(days=8):
    D, c, arr = SY.combo()
    ch, *_ = T36.evaluate_combo("DE", "syn", c, arr, "snapshot", n_boot=0)
    n = arr["TR"].shape[2] - int(arr["test_start"])
    ck44 = []
    rows44, _ = T44.evaluate("DE", "syn", c, arr, pd.DataFrame(ch), D, SY.S, SY.EA, SY.N, _boots(n), ck44,
                             days_limit=days, n_perm=5)
    return D, c, arr, pd.DataFrame(ch), n, pd.DataFrame(rows44)


def test_revenue_reproduces_t44(patched):
    D, c, arr, ch, n, ref = _evaluate_both()
    checks = []
    rows, prs, per = T46.evaluate("DE", "syn", c, arr, ch, D, SY.S, SY.EA, SY.N, _boots(n), checks, ref, days_limit=8)
    assert {r["sequence"] for r in rows} == set(T46.SEQS)
    assert all(x["status"] == "一致" for x in checks)
    assert sum(x["check"].endswith("任务 44") for x in checks) == 2 * len(T46.SEQS)
    assert len(prs) == 4 and set(k[3] for k in per) == {"pct", "eur"}
    for pt, b in per.values():
        assert len(b) == 20


def test_mismatch_with_t44_aborts(patched):
    D, c, arr, ch, n, ref = _evaluate_both()
    bad = ref.copy()
    bad.loc[bad["sequence"] == "lag1:R_IS", "carry_mean_revenue"] += 1.0
    with pytest.raises(SystemExit):
        T46.evaluate("DE", "syn", c, arr, ch, D, SY.S, SY.EA, SY.N, _boots(n), [], bad, days_limit=8)


def _table(lag_carry, lag_reset, lo):
    t = {}
    for a, b in T46.PAIRS:
        for m in ("carry", "reset"):
            t[(a, b, m, "pct")] = {"median": 1.0, "lo": -0.5, "hi": 2.0, "n_below_zero": 3, "n": 14}
    t[("lag1:R_IS", "hour:R_IS", "carry", "pct")] = {"median": lag_carry, "lo": lo, "hi": 3.0, "n_below_zero": 2, "n": 14}
    t[("lag1:R_IS", "hour:R_IS", "reset", "pct")] = {"median": lag_reset, "lo": 0.1, "hi": 4.0, "n_below_zero": 2, "n": 14}
    return t


def test_verdict_rules():
    prs = [{"market": "DE", "base": "x", "a": a, "b": b, "mode": m, "pct_lo": 0.1, "pct_hi": 1.0}
           for a, b in T46.PAIRS for m in ("carry", "reset")]
    v = T46.verdict(_table(1.5, 3.0, 0.2), prs)
    assert v["main_text"] and v["not_from_carrying"] and v["lag1_carry"]["n_lo_above_0"] == 1
    v = T46.verdict(_table(3.5, 3.0, 0.2), prs)
    assert v["main_text"] and not v["not_from_carrying"]          # 跨日版收益差大于复位版：不写「与跨日无关」
    v = T46.verdict(_table(1.5, 3.0, -0.1), prs)
    assert not v["main_text"] and not v["not_from_carrying"]     # 区间含 0：只进附录


def test_run_t46(world):
    assert T46.run(["DE"], world, days=6, n_boot=10)["sealed"]
    r = pd.read_csv(world + "/revenue.csv", encoding="utf-8-sig")
    assert len(r) == len(T46.SEQS) and {"carry_mean_revenue", "reset_mean_revenue"} <= set(r)
    assert len(pd.read_csv(world + "/revenue_pairs.csv", encoding="utf-8-sig")) == 4
    assert len(pd.read_csv(world + "/revenue_median.csv", encoding="utf-8-sig")) == 8
