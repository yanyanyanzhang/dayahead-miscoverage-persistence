"""
tests/test_evalstats.py — 方案 9.2 统计量与检验的正确性（合成数据）

    python tests/test_evalstats.py
    python tests/test_evalstats.py --self-check
"""
import argparse
import os
import sys
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import evalstats as ES   # noqa: E402


def test_wilson_known_values():
    lo, hi = ES.wilson(50, 100)
    assert abs(lo - 0.4038) < 1e-3 and abs(hi - 0.5962) < 1e-3, f"Wilson(50/100) 应为 (0.404, 0.596)，实际 ({lo:.4f}, {hi:.4f})"
    lo, hi = ES.wilson(0, 20)
    assert lo == 0 or abs(lo) < 1e-12, "0 次成功时下界应为 0"
    assert 0.13 < hi < 0.18, f"Wilson(0/20) 上界应约 0.161，实际 {hi:.4f}"


def test_kupiec():
    lr, p = ES.kupiec(np.r_[np.ones(10), np.zeros(90)], 0.10)
    assert lr < 1e-9 and p > 0.999, "漏覆盖率恰好等于 α 时 LR 应为 0"
    lr, p = ES.kupiec(np.r_[np.ones(25), np.zeros(75)], 0.10)
    assert p < 1e-3, f"100 次中 25 次漏覆盖（名义 10%）应被拒绝，p = {p:.4f}"


def test_christoffersen_detects_clustering():
    rng = np.random.default_rng(0)
    iid = (rng.random(2000) < 0.1).astype(int)
    assert ES.christoffersen(iid, 0.1)["p_ind"] > 0.01, "独立序列不应被独立性检验拒绝"
    clustered = np.zeros(2000, int)
    for s in range(0, 2000, 100):
        clustered[s:s + 10] = 1                       # 漏覆盖成串出现，总比例仍为 10%
    c = ES.christoffersen(clustered, 0.1)
    assert c["p_ind"] < 1e-6, f"成串的漏覆盖应被独立性检验拒绝，p = {c['p_ind']:.2e}"
    assert ES.kupiec(clustered, 0.1)[1] > 0.5, "成串序列的总比例正确，无条件检验不应拒绝"


def test_diebold_mariano():
    rng = np.random.default_rng(1)
    base = rng.gamma(2, 10, size=500)
    better = base - 1.0 + rng.normal(0, 0.5, size=500)
    st, p, md = ES.diebold_mariano(better, base)
    assert st < -10 and p < 1e-6 and md < 0, f"明显更好的一方应得到显著的负 DM 统计量：{st:.2f}"
    st2, _, _ = ES.diebold_mariano(base, better)
    assert abs(st + st2) < 1e-9, "交换两方应只改变 DM 统计量的符号"
    noise = base + rng.normal(0, 2, size=500)
    assert ES.diebold_mariano(noise, base)[1] > 0.01, "无差异的两方不应显著"


def test_block_indices():
    rng = np.random.default_rng(2)
    idx = ES.block_indices(100, 7, rng)
    assert len(idx) == 100 and idx.min() >= 0 and idx.max() < 100
    blocks = idx[:98].reshape(14, 7)
    assert (np.diff(blocks, axis=1) % 100 == 1).all(), "每个 7 天块内的日索引应连续（跨越末尾时循环接续）"
    one = ES.block_indices(50, 1, rng)
    assert len(one) == 50, "块长 1 即按日独立重抽样"


def test_hourly_coverage_tests():
    rng = np.random.default_rng(3)
    T = 400
    y = rng.normal(0, 1, size=(T, 24))
    q = 1.6449
    good = ES.hourly_coverage_tests(np.full((T, 24), -q), np.full((T, 24), q), y,
                                    np.ones((T, 24), bool), 0.10)
    bad = ES.hourly_coverage_tests(np.full((T, 24), -1.0), np.full((T, 24), 1.0), y,
                                   np.ones((T, 24), bool), 0.10)
    assert good["hours"] == 24 and good["kupiec"] <= 4, f"校准良好时 Kupiec 拒绝小时数应很少：{good}"
    assert bad["kupiec"] == 24, f"严重欠覆盖时 24 个小时都应被拒绝：{bad}"


def _patch(old, new):
    src = open(os.path.join(ROOT, "evalstats.py"), encoding="utf-8").read()
    assert src.count(old) >= 1, f"锚点不存在：{old}"
    mod = types.ModuleType("evalstats_mut")
    exec(compile(src.replace(old, new), "evalstats_mut", "exec"), mod.__dict__)
    return mod


MUTATIONS = [
    ("Wilson 退化为 Wald 区间", "test_wilson_known_values",
     lambda: _patch("    c = (p + z * z / (2 * n)) / d\n    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d",
                    "    c = p\n    h = z * math.sqrt(p * (1 - p) / n)")),
    ("独立性检验转移计数接错", "test_christoffersen_detects_clustering",
     lambda: _patch("    n11 = int(((a == 1) & (b == 1)).sum())", "    n11 = int(((a == 1) & (b == 0)).sum())")),
    ("DM 标准误漏了 √n", "test_diebold_mariano",
     lambda: _patch("    stat = d.mean() / math.sqrt(v / n)", "    stat = d.mean() / math.sqrt(v)")),
    ("块 bootstrap 退化为按日独立抽样", "test_block_indices",
     lambda: _patch("    idx = (starts[:, None] + np.arange(block)[None, :]) % n",
                    "    idx = rng.integers(0, n, size=(k, block))")),
]


def self_check():
    print("变异检测自检：每一行都应显示「已捕获」\n")
    g, ok = globals(), True
    for desc, tname, make in MUTATIONS:
        orig = g["ES"]
        try:
            g["ES"] = make()
            g[tname]()
            print(f"  漏网   {desc}")
            ok = False
        except AssertionError as e:
            print(f"  已捕获 {desc}\n         {tname}: {str(e)[:60]}")
        except Exception as e:                                    # noqa: BLE001
            print(f"  已捕获 {desc}（异常）\n         {type(e).__name__}: {str(e)[:56]}")
        finally:
            g["ES"] = orig
    print("\n自检" + ("通过" if ok else "失败"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-check", action="store_true")
    if ap.parse_args().self_check:
        return self_check()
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
