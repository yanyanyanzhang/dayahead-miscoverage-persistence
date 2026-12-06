"""
tests/test_sim.py — 实验 2 仿真的数据生成与基础预测不变量

    python tests/test_sim.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import sim_exp2 as S   # noqa: E402


def test_markov_share_and_dwell():
    rng = np.random.default_rng(0)
    z = S.markov(400_000, 0.2, rng, dwell=48)
    share = z.mean()
    starts = np.flatnonzero(np.diff(z.astype(int)) == 1)
    ends = np.flatnonzero(np.diff(z.astype(int)) == -1)
    ends = ends[ends > starts[0]][:len(starts) - 1]
    dwell = (ends - starts[:len(ends)]).mean()
    assert abs(share - 0.2) < 0.02, f"平稳占比应约 20%，实际 {share:.3f}"
    assert 40 < dwell < 56, f"高风险平均持续应约 48 小时，实际 {dwell:.1f}"


def test_sigma_structure():
    rng = np.random.default_rng(1)
    sim = S.simulate(S.case_spec("S4"), rng)
    z1, z2 = sim["Z_true"][0], sim["Z_true"][1]
    assert np.allclose(sim["sigma"][z1 & z2], 4.0), "交集上 σ 应为 4"
    assert np.allclose(sim["sigma"][~z1 & ~z2], 1.0), "都不在时 σ 应为 1"
    assert np.allclose(sim["sigma"][z1 ^ z2], 1.5), "只在其一时 σ 应为 1.5"
    sim2 = S.simulate(S.case_spec("S2"), np.random.default_rng(2))
    d_shift = S.N_TRAIN + S.N_HIST + S.N_EVAL // 2
    assert set(np.unique(sim2["sigma"][d_shift:])) <= {1.0, 5.0}, "S2 漂移后高风险 σ 应为 5"
    assert set(np.unique(sim2["sigma"][:d_shift])) <= {1.0, 3.0}, "S2 漂移前高风险 σ 应为 3"


def test_label_noise_rate():
    sim = S.simulate(S.case_spec("S5-30"), np.random.default_rng(3))
    flip = (sim["Z_obs"][0] != sim["Z_true"][0]).mean()
    assert abs(flip - 0.30) < 0.01, f"S5-30 的误判率应约 30%，实际 {flip:.3f}"
    sim0 = S.simulate(S.case_spec("S5-0"), np.random.default_rng(3))
    assert (sim0["Z_obs"][0] == sim0["Z_true"][0]).all(), "S5-0 不应有误判"


def test_base_forecast_no_lookahead():
    sim = S.simulate(S.case_spec("S1"), np.random.default_rng(4))
    y = sim["y"]
    lo0, med0, hi0 = S.base_forecast(y)
    D = S.N_TRAIN + 100
    y2 = y.copy()
    y2[D:] += 500
    lo1, med1, hi1 = S.base_forecast(y2)
    assert np.isfinite(lo0[D]).all()
    assert np.allclose(lo0[:D + 1], lo1[:D + 1], equal_nan=True), "第 D 天的基础预测用到了第 D 天的价格"
    assert not np.allclose(lo0[D + 1], lo1[D + 1]), "第 D+1 天的预测应随第 D 天的价格变化"
    assert np.isnan(lo0[:S.N_TRAIN]).all(), "训练段不应输出预测"


def test_reproducible():
    a = S.simulate(S.case_spec("S4"), np.random.default_rng(5))
    b = S.simulate(S.case_spec("S4"), np.random.default_rng(5))
    assert np.array_equal(a["y"], b["y"]), "同一随机种子应得到相同数据"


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
