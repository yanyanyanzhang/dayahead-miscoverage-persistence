"""
tests/test_lear.py — LEAR / QRA / 预测缓存的不变量测试
======================================================
沿用 test_dataset.py 的三条规矩：只调生产入口；断言不变性之前先断言被检查的
位置确实有值；PASS / SKIP / FAIL 三态分开，--strict 下 SKIP 即失败。

    python tests/test_lear.py
    python tests/test_lear.py --self-check

与 epftoolbox 官方代码的逐预测对比较慢，单独放在 tests/repro_epftoolbox.py。
"""

import argparse
import os
import shutil
import sys
import tempfile
import types

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cache as C       # noqa: E402
import dataset as DS    # noqa: E402
import lear as L        # noqa: E402

MARKET = "DE"
DAY = pd.Timestamp("2020-06-15")          # 普通日
SPRING = pd.Timestamp("2019-03-31")       # 春季前拨日
AUTUMN = pd.Timestamp("2019-10-27")       # 秋季回拨日


class Skip(Exception):
    """输入不存在。不是通过。"""


_PANEL = {}


def _panel():
    p = os.path.join(DS.PROC, f"{MARKET}_hourly.parquet")
    if not os.path.exists(p):
        raise Skip(f"缺少 {os.path.relpath(p, ROOT)}")
    if "p" not in _PANEL:
        _PANEL["p"] = DS.load_panel(MARKET)
    return _PANEL["p"]


def _data():
    if "d" not in _PANEL:
        _PANEL["d"] = L.lear_inputs(_panel(), MARKET)
    return _PANEL["d"]


# ================================================================ 特征与数据视图
def test_features_use_only_past_prices_and_known_exog():
    """反事实：改动第 i 天及以后的价格、第 i+1 天及以后的外生量，X[:i+1] 不得变。"""
    rng = np.random.default_rng(0)
    n, i = 40, 20
    price, e1, e2 = (rng.normal(size=(n, 24)) for _ in range(3))
    dow = np.arange(n) % 7
    X0, names = L.build_features(price, [e1, e2], dow)
    assert X0.shape[1] == 247 == len(names), f"特征数应为 247，实际 {X0.shape[1]}"
    assert np.isfinite(X0[i]).all(), "被检查的那一行本身含 NaN，反事实会空过"
    p2, f1, f2 = price.copy(), e1.copy(), e2.copy()
    p2[i:] += 1000
    f1[i + 1:] += 1000
    f2[i + 1:] += 1000
    X1, _ = L.build_features(p2, [f1, f2], dow)
    # 前 7 行因滞后不足含 NaN，比较时 NaN 视为相等
    assert np.array_equal(X0[:i + 1], X1[:i + 1], equal_nan=True), "特征用到了当天价格或次日外生量"
    X2, _ = L.build_features(price, [e1 + 1000, e2], dow)
    assert not np.array_equal(X0[i], X2[i]), "当天外生量改变而特征不变——目标日预测没有进入特征"


def test_daily_wide_matches_dataset_day_layout():
    """LEAR 的宽表必须与 dataset.py 的 24 槽布局逐槽一致（含两个夏令时日）。"""
    panel, data = _panel(), _data()
    for day in (DAY, SPRING, AUTUMN):
        sub, order = DS._day_block(panel, MARKET, day)
        assert sub is not None, f"{day.date()} 不在面板中"
        want = np.full(24, np.nan)
        pr = sub["price"].to_numpy(dtype=float)
        for h in range(24):
            if order[h] >= 0:
                want[h] = pr[order[h]]
        got = data.Y[data.index_of(day)]
        assert np.isfinite(want).sum() >= 23, f"{day.date()} 参照布局几乎全空"
        assert np.array_equal(np.isnan(want), np.isnan(got)), f"{day.date()} 缺失槽位置不一致"
        m = np.isfinite(want)
        assert np.allclose(want[m], got[m]), f"{day.date()} 价格与 dataset 布局不一致"


def test_spring_gap_filled_in_inputs_not_in_target():
    """春季 02:00：目标保持缺失、不预测；作为滞后输入时有占位值。"""
    data = _data()
    i = data.index_of(SPRING)
    assert data.exists[i].sum() == 23, "春季前拨日应恰有 23 个存在的槽"
    assert np.isnan(data.Y[i, L.SPRING_HOUR]), "春季不存在的小时被当成了目标"
    assert np.isfinite(data.X[i + 1]).all(), "次日的滞后输入含 NaN，前拨日后一天无法预测"
    fc, _ = L.forecast_day(data, i, windows=(56,))
    assert np.isnan(fc[56][L.SPRING_HOUR]), "对不存在的时段给出了预测"
    assert np.isfinite(np.delete(fc[56], L.SPRING_HOUR)).all(), "存在的时段没有预测"


def test_invariant_scaler_matches_statsmodels():
    try:
        from statsmodels.robust import mad
    except ImportError:
        raise Skip("没有 statsmodels")
    a = np.random.default_rng(1).standard_t(3, size=(500, 6)) * 20 + 40
    s = L.Invariant().fit(a)
    assert np.allclose(s.mad, mad(a, axis=0)), "MAD 归一方式与 epftoolbox（statsmodels）不同"
    assert np.allclose(s.inverse(s.transform(a)), a), "变换不可逆"


# ================================================================ 时点
def test_train_slice_ends_before_target_and_respects_floor():
    data = _data()
    i = data.index_of(DAY)
    for W in L.WINDOWS:
        sl = L.train_slice(data, i, W)
        assert sl.stop == i, f"W={W} 的训练窗口没有止于 D−1"
        assert sl.stop - sl.start == W - 7, f"W={W} 的训练行数应为 {W - 7}"
    try:
        L.train_slice(data, data.index_of("2018-06-01"), 1456)
    except ValueError:
        pass
    else:
        raise AssertionError("窗口越过训练起点 2015-04-01 却没有报错")


def test_forecast_no_lookahead_counterfactual():
    """把交付日 D 及以后的价格全改成 9999，D 的预测不得有任何变化。"""
    panel = _panel()
    d0 = _data()
    i = d0.index_of(DAY)
    mod = panel.copy()
    ld = pd.to_datetime(mod["local_date"].astype(str))
    mod.loc[(ld >= DAY).to_numpy(), "price"] = 9999.0
    d1 = L.lear_inputs(mod, MARKET)
    assert d1.Y[i, 12] == 9999.0 and d0.Y[i, 12] != 9999.0, "反事实改动没有落到交付日上"
    a, _ = L.forecast_day(d0, i, windows=(56, 1092))
    b, _ = L.forecast_day(d1, i, windows=(56, 1092))
    for W in (56, 1092):
        assert np.isfinite(a[W]).sum() >= 23, "被比较的预测几乎全空"
        assert np.allclose(a[W], b[W], equal_nan=True), f"W={W} 的预测受到了交付日及以后价格的影响"


def test_qra_uses_only_past_forecasts_and_is_monotone():
    rng = np.random.default_rng(2)
    n, i, K = 260, 240, 4
    base = rng.normal(50, 10, size=(n, 24))
    F = base[:, :, None] + rng.normal(0, 3, size=(n, 24, K))
    Y = base + rng.standard_t(4, size=(n, 24)) * 4
    r0 = L.qra_day(F, Y, None, i)
    assert r0 is not None, "QRA 在窗口完整时返回了 None"
    Q0, _ = r0
    assert np.isfinite(Q0).all(), "QRA 输出含 NaN"
    assert (np.diff(Q0, axis=1) >= 0).all(), "分位数没有单调"
    F2, Y2 = F.copy(), Y.copy()
    F2[i + 1:] += 500
    Y2[i:] += 500
    Q1, _ = L.qra_day(F2, Y2, None, i)
    assert np.allclose(Q0, Q1), "QRA 用到了交付日及以后的实际价格或预测"
    F3 = F.copy()
    F3[i - 1] = np.nan
    assert L.qra_day(F3, Y, None, i) is None, "窗口里缺一天 LEAR 预测时 QRA 没有拒绝"


# ================================================================ 缓存
def _cache_frame(month="2020-06"):
    days = pd.date_range(pd.Period(month, "M").start_time,
                         pd.Period(month, "M").end_time.normalize(), freq="D")
    rows = []
    for d in days:
        rows.append(pd.DataFrame({
            "market": MARKET, "target_date": d, "hour": np.arange(24), "exists": True,
            "origin_utc": DS.origin_of(d, MARKET).tz_convert("UTC"),
            "label_cutoff": d - pd.Timedelta(days=1),
            "model_version": f"{d:%Y-%m-%d}", "info_set": "snapshot",
            "point": np.linspace(10, 80, 24)}))
    return pd.concat(rows, ignore_index=True)


def test_cache_is_append_only_and_checks_timing():
    tmp = tempfile.mkdtemp()
    try:
        kw = dict(market=MARKET, info_set="snapshot", method="t", root=tmp,
                  value_cols=["point"])
        df = _cache_frame()
        assert C.write_month(df, config={"a": 1}, **kw) == "written"
        assert C.write_month(df, config={"a": 1}, **kw) == "unchanged"
        bad = df.copy()
        bad.loc[0, "point"] += 1
        for desc, frame, cfg in [("内容不同的同一月份被覆盖", bad, {"a": 1}),
                                 ("另一套配置混进同一目录", _cache_frame("2020-07"), {"a": 2})]:
            try:
                C.write_month(frame, config=cfg, **kw)
            except ValueError:
                pass
            else:
                raise AssertionError(desc)
        late = _cache_frame("2020-08")
        late["label_cutoff"] = late["target_date"]
        try:
            C.write_month(late, config={"a": 1}, **kw)
        except ValueError:
            pass
        else:
            raise AssertionError("标签截止日 = 交付日却写进了缓存")
        wrong = _cache_frame("2020-09")
        wrong["origin_utc"] = wrong["origin_utc"] + pd.Timedelta(hours=12)
        try:
            C.write_month(wrong, config={"a": 1}, **kw)
        except ValueError:
            pass
        else:
            raise AssertionError("生成时刻晚于闸门却写进了缓存")
        back = C.read(MARKET, "snapshot", "t", root=tmp)
        assert len(back) == len(df), "读回的行数不对"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ================================================================ 变异自检
def _patch(fname, old, new, modname):
    src = open(os.path.join(ROOT, fname), encoding="utf-8").read()
    assert src.count(old) == 1, f"变异锚点不唯一/不存在：{old[:60]}"
    mod = types.ModuleType(modname)
    mod.__file__ = os.path.join(ROOT, fname)
    sys.modules[modname] = mod
    exec(compile(src.replace(old, new), modname, "exec"), mod.__dict__)
    return mod


MUTATIONS = [
    ("训练窗口包含交付日自身的标签", "L", "test_forecast_no_lookahead_counterfactual",
     lambda: _patch("lear.py", "    return slice(lo, i)\n", "    return slice(lo, i + 1)\n", "lear_mut")),
    ("春季不存在的小时被插值成目标", "L", "test_spring_gap_filled_in_inputs_not_in_target",
     lambda: _patch("lear.py",
                    "    Y = np.array(price_w.to_numpy(dtype=float), copy=True)"
                    "   # pandas 3 返回只读视图\n    Y[~exists] = np.nan\n",
                    "    Y = np.array(price_in, copy=True)\n", "lear_mut")),
    ("QRA 窗口包含交付日", "L", "test_qra_uses_only_past_forecasts_and_is_monotone",
     lambda: _patch("lear.py", "    Ftr, Ytr, f = F[lo:i], Y[lo:i], F[i]",
                    "    Ftr, Ytr, f = F[lo + 1:i + 1], Y[lo + 1:i + 1], F[i]", "lear_mut")),
    ("价格滞后改成含当天", "L", "test_features_use_only_past_prices_and_known_exog",
     lambda: _patch("lear.py", "    P = {k: lag(price, k) for k in PRICE_LAGS}",
                    "    P = {k: (price if k == 1 else lag(price, k)) for k in PRICE_LAGS}",
                    "lear_mut")),
    ("10 月重复时段不再剔除", "L", "test_daily_wide_matches_dataset_day_layout",
     lambda: _patch("lear.py", '    p = panel[~panel["dst_dup"].astype(bool)]',
                    "    p = panel", "lear_mut")),
    ("缓存不检查标签截止", "C", "test_cache_is_append_only_and_checks_timing",
     lambda: _patch("cache.py", '        raise ValueError("标签截止日必须早于交付日")',
                    "        pass", "cache_mut")),
]


def self_check():
    print("变异检测自检：每一行都应显示「已捕获」\n")
    g, ok = globals(), True
    for desc, which, tname, make in MUTATIONS:
        original = g[which]
        _PANEL.pop("d", None)                  # 数据视图依赖被变异的模块，必须重建
        try:
            g[which] = make()
        except AssertionError as e:
            print(f"  锚点失效 {desc}\n         {e}")
            ok = False
            continue
        try:
            g[tname]()
            print(f"  漏网   {desc}\n         {tname} 仍然通过")
            ok = False
        except Skip as e:
            print(f"  无法判定 {desc}\n         {tname} 被跳过（{e}）")
            ok = False
        except AssertionError as e:
            print(f"  已捕获 {desc}\n         {tname}: {str(e)[:66]}")
        except Exception as e:                            # noqa: BLE001
            print(f"  已捕获 {desc}（异常）\n         {type(e).__name__}: {str(e)[:58]}")
        finally:
            g[which] = original
            _PANEL.pop("d", None)
    print("\n自检" + ("通过" if ok else "失败：存在漏网或无法判定的变异"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--self-check", action="store_true")
    a = ap.parse_args()
    if a.self_check:
        return self_check()
    tests = [(k, v) for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    p, s, f = [], [], []
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
            p.append(name)
        except Skip as e:
            print(f"  SKIP  {name}  （{e}）")
            s.append(name)
        except AssertionError as e:
            print(f"  FAIL  {name}\n        {e}")
            f.append(name)
        except Exception as e:                            # noqa: BLE001
            print(f"  ERROR {name}\n        {type(e).__name__}: {e}")
            f.append(name)
    print(f"\n通过 {len(p)}   跳过 {len(s)}   失败 {len(f)}   （共 {len(tests)}）")
    if s:
        print("跳过不等于通过：" + ", ".join(s))
    if f:
        print("失败：" + ", ".join(f))
    return 1 if f or (s and a.strict) else 0


if __name__ == "__main__":
    sys.exit(main())
