"""
tests/test_audit_ga.py — G_A 审计脚本的不变量（合成数据，不需要真实缓存）

    python tests/test_audit_ga.py
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import audit_ga as A    # noqa: E402
import exp1 as E1       # noqa: E402
from sim_exp2 import markov  # noqa: E402

T, S, E = 913, 548, 913


def synth(seed=1, superadd=True):
    """高波动 ∩ 高残余负荷上 σ 超可加（4 远大于单轴的 1.5），其余轴与 σ 无关。"""
    rng = np.random.default_rng(seed)
    ax = lambda p: markov(T * 24, p, rng).reshape(T, 24)          # noqa: E731
    vol, hrl, ramp, nimp = ax(0.25), ax(0.2), ax(0.2), ax(0.2)
    lrl = ax(0.2) & ~hrl
    k = vol.astype(int) + hrl.astype(int)
    sig = np.choose(k, [1.0, 1.5, 4.0 if superadd else 2.0])
    y = sig * rng.standard_t(5, size=(T, 24))
    ex = np.ones((T, 24), bool)
    G = {"全样本": ex, "高波动": vol, "高残余负荷": hrl, "低残余负荷": lrl, "高爬坡": ramp, "高净进口": nimp}
    return {"days": pd.date_range("2019-01-01", periods=T), "lo": np.full((T, 24), -2.0),
            "med": np.zeros((T, 24)), "hi": np.full((T, 24), 2.0), "exists": ex, "y": y,
            "G": G, "eps": 0.01, "horizon": T - S}


FZ = {"chosen": {"rolling_cqr_asym": {"window": 182}, "aci_asym": {"gamma": 0.005, "window": 182},
                 "mondrian_asym": {"window": 182},
                 "shrink_asym": {"window": 182, "kappa": 30, "agg": "max"},
                 "mvp_pooled_asym": {"n_buckets": 40, "eta_mult": 1.0, "window": 182},
                 "mgoqt_dual_asym": {"gamma_hour": 0.05, "gamma_group": 0.02, "window": 182}}}


def test_ga_masks_partition():
    D = synth()
    ga, cells = A.ga_masks(D["G"])
    assert len(ga) == 3, f"应有 3 个 G_A 交集，实际 {list(ga)}"
    for name, cs in cells.items():
        tot = sum(m.astype(int) for m in cs.values())
        assert (tot == D["G"]["全样本"].astype(int)).all(), f"{name} 的 2×2 格应恰好划分全样本"
        assert np.array_equal(cs["交集"], ga[name]), f"{name} 的交集格应等于 G_A 掩码"


def test_arm_repairs_superadditive_intersection():
    D = synth()
    boots = E1.boot_sets(E - S, 50, 7)
    ga, _, table, _, pair = A.audit(D, FZ, S, S, E, boots)
    g = "高波动∩高残余负荷"
    main, arm = table[A.MAIN][g]["picp"], table[A.ARM][g]["picp"]
    assert main < 0.80, f"主算法在超可加交集上应欠覆盖，实际 {main:.1%}"
    assert arm > main + 0.03, f"探索臂应把交集覆盖拉高，主 {main:.1%} 臂 {arm:.1%}"
    assert pair is not None and len(pair) == len(ga) + 2


def test_arm_no_lookahead():
    D = synth(seed=3)
    ga, _ = A.ga_masks(D["G"])
    t0 = 700
    L1, U1, _ = A.run_arm(D, FZ["chosen"][A.MAIN], S, ga)
    D2 = dict(D)
    D2["y"] = D["y"].copy()
    D2["y"][t0:] += 50.0
    L2, U2, _ = A.run_arm(D2, FZ["chosen"][A.MAIN], S, ga)
    assert np.allclose(L1[:t0], L2[:t0], equal_nan=True) and np.allclose(U1[:t0], U2[:t0], equal_nan=True), \
        "第 t0 天及以后的价格不应影响 t0 之前的区间"
    assert not np.allclose(U1[t0 + 1:], U2[t0 + 1:]), "变动应当影响此后的区间（检查测试本身有效）"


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
