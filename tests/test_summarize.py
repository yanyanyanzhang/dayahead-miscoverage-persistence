"""
tests/test_summarize.py — 运行目录的选取（v9.13：不得把命名不规则的目录当成最新的默认运行）

    python tests/test_summarize.py
"""
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import battery as B             # noqa: E402
import summarize_preview as SP  # noqa: E402

NAMES = ["bench_deep_tft_full_ES_scaled_calib_20261003_172941",
         "bench_deep_tft_full_ES_scaled_calib_retuned_20261003_202010",   # 2026-10-03 的不规则命名
         "bench_deep_tft_full_ES_scaled_calib_20261004_123102",
         "bench_deep_tft_full@retuned_ES_scaled_calib_20261004_105828",
         "bench_deep_tft_full@top30_ES_scaled_calib_20261004_125503"]


def test_latest_default_ignores_irregular_and_tagged():
    with tempfile.TemporaryDirectory() as tmp:
        for n in NAMES:
            os.makedirs(os.path.join(tmp, n))
        d = SP.run_dirs("tft_full", "ES", "calib", runs=tmp)
        assert [os.path.basename(x) for x in d] == [NAMES[0], NAMES[2]]
        assert [os.path.basename(x) for x in SP.run_dirs("tft_full", "ES", "calib", tag="retuned", runs=tmp)] == [NAMES[3]]
        open(os.path.join(tmp, NAMES[2], "lu.npz"), "w").close()
        open(os.path.join(tmp, NAMES[1], "lu.npz"), "w").close()
        assert os.path.basename(B.find_run("tft_full", "ES", "calib", tmp)) == NAMES[2]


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
