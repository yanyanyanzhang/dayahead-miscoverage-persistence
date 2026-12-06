"""
tests/test_select_backbone.py — 主骨干判定规则（v9.6 R37）

    python tests/test_select_backbone.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import select_backbone as SB  # noqa: E402


def test_keeps_tft_within_margin():
    pins = {"TFT": {"DE": 1.00, "ES": 0.70}, "MLP": {"DE": 1.05, "ES": 0.69}, "TCN": {"DE": 0.99, "ES": 0.69}}
    main, r = SB.decide(pins)
    assert main == "TFT" and r["TFT"] == 1.0, "优势不足 2% 时维持 TFT"


def test_switches_when_clearly_better():
    pins = {"TFT": {"DE": 0.968, "ES": 0.690}, "MLP": {"DE": 1.053, "ES": 0.623}, "TCN": {"DE": 0.932, "ES": 0.618}}
    main, r = SB.decide(pins)
    assert main == "TCN" and r["TCN"] < 0.98


def test_ratio_is_market_average_not_pooled():
    pins = {"TFT": {"DE": 2.0, "ES": 0.5}, "MLP": {"DE": 2.0, "ES": 0.45}, "TCN": {"DE": 1.9, "ES": 0.5}}
    _, r = SB.decide(pins)
    assert abs(r["MLP"] - 0.95) < 1e-12 and abs(r["TCN"] - 0.975) < 1e-12, "各市场先算比值再平均，量纲不同的市场等权"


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
