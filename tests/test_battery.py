"""
tests/test_battery.py — 实验 7 电池优化的不变量

    python tests/test_battery.py
"""
import contextlib
import io
import os
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import battery as B  # noqa: E402

EX = np.ones(24, bool)


def test_two_price_day_matches_hand_calculation():
    p = np.full(24, 50.0)
    p[0:4], p[18:22] = 10.0, 100.0
    pc, pd_ = B.optimize_day(p, p, EX, 0.0)
    rev = B.realized(pc, pd_, p, 0.0).sum()
    # 低价时段充入 2/η MWh，使 SOC 从 0 到 2；高价时段放出 2 MWh 的 SOC，上网 2η MWh
    expect = 100 * 2 * B.ETA - 10 * 2 / B.ETA
    assert abs(rev - expect) < 1e-6, (rev, expect)
    assert not np.any((pc > 1e-9) & (pd_ > 1e-9))


def test_flat_prices_no_trade_and_soc_feasible():
    p = np.full(24, 40.0)
    pc, pd_ = B.optimize_day(p, p, EX, 5.0)
    assert pc.sum() < 1e-9 and pd_.sum() < 1e-9
    rng = np.random.default_rng(0)
    for _ in range(20):
        y = rng.normal(50, 30, 24)
        pc, pd_ = B.optimize_day(y - 5, y + 5, EX, 10.0)
        soc = np.cumsum(B.ETA * pc - pd_ / B.ETA)
        assert soc.max() - min(0, soc.min()) <= B.E_MAX + 1e-6 and abs(soc[-1]) < 1e-6, "SOC 越界或首末不等"


def test_perfect_foresight_dominates_daily():
    rng = np.random.default_rng(1)
    for _ in range(30):
        y = rng.normal(50, 40, 24)
        f = y + rng.normal(0, 20, 24)
        pf = B.realized(*B.optimize_day(y, y, EX, 10.0), y, 10.0).sum()
        st = B.realized(*B.optimize_day(f - 15, f + 15, EX, 10.0), y, 10.0).sum()
        assert pf >= st - 1e-6


def test_nonexistent_slot_has_no_power_and_end_to_end():
    ex = EX.copy()
    ex[2] = False
    p = np.full(24, 50.0)
    p[2], p[3], p[20] = -100.0, 0.0, 200.0
    pc, pd_ = B.optimize_day(p, p, ex, 0.0)
    assert pc[2] == 0 and pd_[2] == 0
    T = 40
    rng = np.random.default_rng(2)
    days = pd.date_range("2022-12-15", periods=T)
    y = rng.normal(60, 30, (T, 24))
    med = y + rng.normal(0, 10, (T, 24))
    L = np.stack([med - 20, med - 5])
    U = np.stack([med + 20, med + 5])
    with tempfile.TemporaryDirectory() as tmp:
        np.savez_compressed(os.path.join(tmp, "lu.npz"), methods=np.array(["wide", "narrow"]), L=L, U=U, med=med, y=y,
                            exists=np.ones((T, 24), bool), days=np.array(days.values.astype("datetime64[D]")),
                            ge_names=np.array(["[G_E] 实际尖峰"]), ge=(rng.random((1, T, 24)) < 0.1))
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            allt = B.main(["--run", tmp, "--c-deg", "10"])
        t, ty, tg = allt[0]
        tt = t.set_index("策略")
        assert set(tt.index) == {"完美预知", "中位数点预测", "wide", "narrow"}
        assert tt.loc["完美预知", "累计收益"] >= tt["累计收益"].max() - 1e-6
        assert tt.loc["wide", "交易量MWh"] <= tt.loc["narrow", "交易量MWh"] + 1e-6, "区间越宽交易应越保守"
        assert set(ty["年份"]) == {"2022", "2023"} and "概率保证" in buf.getvalue()


def test_frontier_reads_three_levels():
    T = 30
    rng = np.random.default_rng(3)
    days = pd.date_range("2021-01-01", periods=T)
    y = rng.normal(60, 30, (T, 24))
    med = y + rng.normal(0, 10, (T, 24))
    with tempfile.TemporaryDirectory() as tmp:
        for tag, half in (("@a80", 6.0), ("", 10.0), ("@a95", 15.0)):
            d = os.path.join(tmp, f"bench_deep_tft_full{tag}_DE_scaled_warmup_20261004_120000")
            os.makedirs(d)
            np.savez_compressed(os.path.join(d, "lu.npz"), methods=np.array(["m"]), L=(med - half)[None],
                                U=(med + half)[None], med=med, y=y, exists=np.ones((T, 24), bool),
                                days=np.array(days.values.astype("datetime64[D]")), ge_names=np.array([]),
                                ge=np.zeros((0,)))
        with contextlib.redirect_stdout(io.StringIO()):
            df = B.main(["--frontier", "tft_full", "DE", "warmup", "--runs-dir", tmp])
            dm = B.main(["--frontier", "tft_full", "DE", "warmup", "--runs-dir", tmp, "--milp"])
        import json
        rec = json.load(open(os.path.join(os.path.dirname(tmp), "POSTHOC.json"), encoding="utf-8"))
        assert rec[-1]["script"] == "battery.py" and "--milp" in rec[-1]["argv"] and len(rec[-1]["sha256"]) == 64
        os.remove(os.path.join(os.path.dirname(tmp), "POSTHOC.json"))
        assert len(dm) == len(df) and any("battery_frontier_milp" in d for d in os.listdir(tmp))
        m = df[df["策略"] == "m"].set_index("名义水平")
        assert list(m.index) == [0.80, 0.90, 0.95]
        assert m.loc[0.80, "交易量MWh"] >= m.loc[0.90, "交易量MWh"] >= m.loc[0.95, "交易量MWh"], "区间越宽交易越少"
        assert (df["策略"] == "完美预知").sum() == 1 and (df["策略"] == "中位数点预测").sum() == 1


def test_milp_forbids_simultaneous_and_matches_lp_otherwise():
    y = np.full(24, 50.0)
    y[0:6], y[18:22] = -200.0, 120.0
    pc, pd_ = B.optimize_day(y, y, EX, 0.0)
    assert np.sum((pc > 1e-6) & (pd_ > 1e-6)) > 0, "负价时线性规划应会出现同时充放电（复现 R49 (c) 的漏洞）"
    lp = B.realized(pc, pd_, y, 0.0).sum()
    qc, qd = B.optimize_day_milp(y, y, EX, 0.0)
    assert not np.any((qc > 1e-6) & (qd > 1e-6)), "整数约束下不得同时充放电"
    mi = B.realized(qc, qd, y, 0.0).sum()
    assert mi <= lp + 1e-6, "整数约束只会缩小可行域"
    soc = np.cumsum(B.ETA * qc - qd / B.ETA)
    assert soc.max() - min(0, soc.min()) <= B.E_MAX + 1e-6 and abs(soc[-1]) < 1e-6
    rng = np.random.default_rng(4)
    for _ in range(20):                                     # 线性规划本无同时充放电时，两者收益相同
        f = rng.normal(60, 25, 24)
        pc, pd_ = B.optimize_day(f - 10, f + 10, EX, 10.0)
        if np.any((pc > 1e-6) & (pd_ > 1e-6)):
            continue
        a_ = B.realized(pc, pd_, f, 10.0).sum()
        b_ = B.realized(*B.optimize_day_milp(f - 10, f + 10, EX, 10.0), f, 10.0).sum()
        obj = lambda c_, d_: np.sum((f - 10) * d_ - (f + 10) * c_ - 10.0 * (c_ + d_))  # noqa: E731
        assert abs(obj(pc, pd_) - obj(*B.optimize_day_milp(f - 10, f + 10, EX, 10.0))) < 1e-5, (a_, b_)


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
