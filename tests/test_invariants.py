"""
tests/test_invariants.py — 数据管线不变量回归测试 (v2)
========================================================
v1 的教训（外部核查用故障注入证实）：五个注入只抓到一个。原因不是漏写检查，
而是检查方式错了：

  * 在测试里重写一遍生产逻辑，然后测试自己（rl_ramp）；
  * 断言算术恒等式而不是生产行为（min_periods）；
  * 反事实检查选在目标列全为 NaN 的日期，NaN==NaN 空过（u_high_365d）；
  * 用单列夹具测「多分量取最差」（覆盖率）；
  * 输入缺失时提前 return，运行器记成 PASS。

v2 的三条硬规矩：
  1. 只调用生产入口（add_features / align / rolling_threshold / compare_snapshots），
     测试里不得重算任何生产表达式。
  2. 任何「不变性」断言之前，先断言被检查的输出在该位置确实有值——
     否则 NaN 对 NaN 永远相等，检查是空的。
  3. PASS / SKIP / FAIL 三态分开。SKIP 不计入通过；--strict 下 SKIP 直接算失败。

自检：--self-check 会在内存里对生产源码做已知变异，确认本套件抓得住。
它是本文件唯一允许知道实现细节的地方。

    python tests/test_invariants.py                 # 合成 + 产物
    python tests/test_invariants.py --synth         # 只跑不需要产物的
    python tests/test_invariants.py --strict        # 缺产物即失败（正式验收用）
    python tests/test_invariants.py --self-check    # 变异检测自检
"""

import argparse
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import build_panel as B          # noqa: E402
import make_table1 as M          # noqa: E402

PROC = os.path.join(ROOT, "data", "processed")
META = os.path.join(ROOT, "data", "meta")


class Skip(Exception):
    """输入不存在。不是通过，也不一定是失败——由 --strict 决定。"""


def notna_at(series, mask, label):
    """不变性检查的前置条件：目标位置必须真的有值。"""
    n, total = int(series[mask].notna().sum()), int(mask.sum())
    assert n == total, (f"{label} 在检查位置只有 {n}/{total} 个有效值，"
                        f"不变性断言会被 NaN 空过——请换检查位置或延长夹具")


# ------------------------------------------------------------------ 夹具
def load_download_module():
    path = os.path.join(ROOT, "download_entsoe.py")
    try:
        spec = importlib.util.spec_from_file_location("download_entsoe", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    except SystemExit:
        src = open(path, encoding="utf-8").read()
        ns = {"pd": pd, "np": np}
        for fn in ["def compare_snapshots", "def year_is_complete"]:
            i = src.find(fn)
            if i < 0:
                continue
            j = src.find("\ndef ", i + 5)
            exec(src[i:j], ns)
        return type("Stub", (), ns)


def run_add_features(panel, market="DE", freq="1h", quiet=True):
    """调用生产 add_features。合成夹具没有风光列时临时放开必需技术检查。"""
    saved = (B.EXPECTED_RES_TECH, B.FAIL_ON_MISSING_RES_TECH)
    B.EXPECTED_RES_TECH, B.FAIL_ON_MISSING_RES_TECH = {}, False
    stream = sys.stdout
    if quiet:
        sys.stdout = open(os.devnull, "w")
    try:
        return B.add_features(panel.copy(), market, freq)
    finally:
        if quiet:
            sys.stdout.close()
            sys.stdout = stream
        B.EXPECTED_RES_TECH, B.FAIL_ON_MISSING_RES_TECH = saved


def price_panel(market="DE", start="2015-01-05", days=900, seed=0):
    rng = np.random.default_rng(seed)
    lo = pd.Timestamp(start, tz=B.TZ[market]).tz_convert("UTC")
    idx = pd.date_range(lo, periods=days * 24, freq="1h", tz="UTC")
    price = rng.normal(40, 15, len(idx)) + 10 * np.sin(np.arange(len(idx)) / 12)
    return pd.DataFrame({"price": price}, index=idx)


def fundamentals_panel(market="DE", start="2015-01-05", days=60, seed=1):
    """带风光分量、负荷与净头寸的面板，用于爬坡/填补/滞后的生产路径检查。"""
    rng = np.random.default_rng(seed)
    lo = pd.Timestamp(start, tz=B.TZ[market]).tz_convert("UTC")
    idx = pd.date_range(lo, periods=days * 24, freq="1h", tz="UTC")
    n = len(idx)
    return pd.DataFrame({
        "price": rng.normal(40, 15, n),
        "load_fc": 50000 + rng.normal(0, 3000, n),
        "res_fc_wind_onshore": np.abs(rng.normal(8000, 3000, n)),
        "res_fc_solar": np.abs(rng.normal(5000, 4000, n)),
        "netpos": rng.normal(1000, 2000, n),
    }, index=idx)


# ================================================================== A. 建表层
def test_align_mixed_resolution_no_loss():
    """混合分辨率聚合到小时不得整段变 NaN。

    防回归：用全样本分辨率众数判断「每小时应有几个观测」，会把 ES 2015–2021
    的小时段（64,800 行）整段判为缺失。
    """
    a = pd.date_range("2021-12-25", "2021-12-31 23:00", freq="h", tz="UTC")
    b = pd.date_range("2022-01-01", "2022-01-05 23:45", freq="15min", tz="UTC")
    idx = a.append(b)
    df = pd.DataFrame({"load_fc": np.arange(len(idx), dtype=float)}, index=idx)
    out, cov = B.align(df, "1h", name="load_fc")
    assert out["load_fc"].isna().sum() == 0, "混合分辨率聚合后出现缺失"
    assert len(out) == 24 * 12, f"行数应为 288，实际 {len(out)}"
    assert cov is not None and "load_fc_n_expected" in cov.columns


def test_align_coverage_uses_worst_component():
    """多分量时覆盖率必须按最差分量判定，不能被完整的那一列掩盖。

    防回归：cov 用 cnt.max(axis=1) 时「风电 4/4、光伏 1/4」会被报成完整。
    夹具必须多列——单列夹具里 min 与 max 恒等，测不出任何差别。
    """
    idx = pd.date_range("2022-02-01", periods=8, freq="15min", tz="UTC")
    df = pd.DataFrame({
        "res_fc_wind": [100.0, 101, 102, 103, 200, 201, 202, 203],
        "res_fc_solar": [50.0, np.nan, np.nan, np.nan, 60, 61, 62, 63],
    }, index=idx)
    _, cov = B.align(df, "1h", name="res_fc")
    worst = cov["res_fc_n_observed"]
    assert worst.iloc[0] == 1, f"首小时最差分量应为 1，实际 {worst.iloc[0]}（取了最大值？）"
    assert worst.iloc[1] == 4
    if "res_fc_n_observed_best" in cov.columns:
        assert cov["res_fc_n_observed_best"].iloc[0] == 4, "best 列语义不对"


def test_align_coverage_policy():
    """价格要求子时段全覆盖；协变量允许过半。"""
    idx = pd.date_range("2022-02-01", periods=8, freq="15min", tz="UTC")
    d = pd.DataFrame({"price": [10, 11, np.nan, np.nan, 20, 21, 22, 23],
                      "load_fc": [1, 2, np.nan, np.nan, 5, 6, 7, 8]}, index=idx)
    out, _ = B.align(d, "1h", name="x")
    assert np.isnan(out["price"].iloc[0]), "价格 2/4 覆盖不应产出数值"
    assert not np.isnan(out["load_fc"].iloc[0]), "协变量 2/4 覆盖应保留"
    assert out["price"].iloc[1] == 21.5


def test_align_upsample_respects_gaps():
    """粗 -> 细展开不得跨过缺失的粗时段，且要补齐最后一个粗时段。"""
    idx = pd.DatetimeIndex(["2022-03-01 00:00", "2022-03-01 01:00",
                            "2022-03-01 03:00"], tz="UTC")
    df = pd.DataFrame({"load_fc": [1.0, 2.0, 3.0]}, index=idx)
    out, _ = B.align(df, "15min", name="load_fc")
    assert np.isnan(out.loc["2022-03-01 02:00", "load_fc"]), "缺失小时被填充了"
    assert "2022-03-01 03:45" in out.index.strftime("%Y-%m-%d %H:%M"), "尾部未补齐"


def test_expected_rows_per_day():
    """每日应有行数按完整自然日算：夏令时 23/25，最后一日不得为 NaN。"""
    loc = pd.date_range("2023-10-27", "2023-10-31 23:00", freq="h",
                        tz="UTC").tz_convert("Europe/Berlin")
    p = pd.DataFrame({"local_date": [d.date() for d in loc], "local_time": loc},
                     index=loc.tz_convert("UTC"))
    e = B.expected_rows_per_day(p, "DE", "1h")
    assert e.notna().all(), "存在 NaN 期望值（最后一日？）"
    assert e.loc["2023-10-29"] == 25, "10 月回拨日应为 25 小时"
    loc2 = pd.date_range("2023-03-24", "2023-03-28 23:00", freq="h",
                         tz="UTC").tz_convert("Europe/Berlin")
    p2 = pd.DataFrame({"local_date": [d.date() for d in loc2], "local_time": loc2},
                      index=loc2.tz_convert("UTC"))
    assert B.expected_rows_per_day(p2, "DE", "1h").loc["2023-03-26"] == 23


def test_role_of_suffix_before_prefix():
    """质检列必须登记为 meta，不能被 res_fc_* 前缀吃掉。"""
    for c in ["res_fc_n_observed", "res_fc_n_expected", "res_fc_n_observed_best",
              "price_n_expected", "load_fc_n_observed"]:
        assert B.role_of(c)[0] == "meta", f"{c} 角色错误：{B.role_of(c)[0]}"
    assert B.role_of("res_fc_solar")[0] == "ex_ante"
    assert B.role_of("netpos_import")[0] == "ex_post"
    assert B.role_of("netpos_import_lag1d")[0] == "ex_ante"


def test_mtu_switch_point():
    """15 分钟 MTU 切点 = 本地 2025-10-01 00:00 = 2025-09-30 22:00 UTC。"""
    for mkt in ["DE", "ES"]:
        assert str(B.mtu_switch_utc(mkt)) == "2025-09-30 22:00:00+00:00", mkt


def test_no_lookahead_all_history_columns():
    """反事实：改掉交付日及之后的全部价格，当天的历史状态列不得变化。

    关键前置条件：检查日必须让每一个被检查列都有 24/24 有效值，
    否则 NaN 对 NaN 永远相等，等于没查。u_high_365d 的 min_periods 是 182，
    所以夹具要足够长、检查日要足够靠后。
    """
    panel = price_panel(days=900)
    base = run_add_features(panel)
    tz = B.TZ["DE"]
    cut = pd.Timestamp("2016-09-01", tz=tz)
    tampered = panel.copy()
    tampered.loc[tampered.index >= cut.tz_convert("UTC"), "price"] = 9999.0
    after = run_add_features(tampered)

    day = (base["local_time"] >= cut) & (base["local_time"] < cut + pd.Timedelta("1D"))
    assert int(day.sum()) == 24, "检查日不是完整的 24 小时"
    for col in ["price_vol_7d", "neg_freq_30d", "price_vol_h14",
                "u_high_90d", "u_high_365d"]:
        assert col in base.columns, f"生产代码不再产出 {col}"
        notna_at(base[col], day, col)
        a, b = base.loc[day, col].to_numpy(), after.loc[day, col].to_numpy()
        assert np.allclose(a, b), f"{col} 受到交付日当天及之后价格的影响（前视泄漏）"


def test_history_columns_first_valid_matches_min_periods():
    """生产输出的首个有效位置必须与 min_periods 一致。

    防回归：把 u_high 的 min_periods 从 60 改成 30，配置断言查不出来，
    但首个有效位置会从该槽第 60 个观测提前到第 30 个。
    按「同交付时段内第几个观测」断言，而不是日历日——夏令时会让两者错开一天。
    """
    out = run_add_features(price_panel(days=900))
    loc = pd.DatetimeIndex(out["local_time"])
    for w, mp in [(90, 60), (365, 182)]:
        col = f"u_high_{w}d"
        assert col in out.columns, f"缺列 {col}"
        for h in range(24):
            s = out.loc[loc.hour == h, col].reset_index(drop=True)
            assert s.notna().any(), f"{col} 在 {h} 时全为空，夹具太短"
            pos = int(s.notna().idxmax())
            assert pos == mp, (f"{col} 在 {h} 时的首个有效位置是该槽第 {pos} 个观测，"
                               f"应为第 {mp} 个（min_periods 被改动了？）")


def test_rl_ramp_gap_guard_in_production():
    """生产 add_features 产出的爬坡，在时间不连续处必须是 NaN。

    防回归：v1 在测试里重写了一遍表达式，删掉生产里的保护也照样通过。
    这里挖掉几行制造缺口，再检查生产输出。
    """
    panel = fundamentals_panel(days=40)
    drop = panel.index[200:204]
    out = run_add_features(panel.drop(index=drop))
    assert "rl_ramp_abs" in out.columns, "生产代码不再产出 rl_ramp_abs"
    after_gap = drop[-1] + pd.Timedelta("1h")
    assert after_gap in out.index, "夹具构造有误"
    assert np.isnan(out.loc[after_gap, "rl_ramp_abs"]), \
        "缺口后第一行的爬坡不是 NaN —— 跨缺口做了差分"
    assert not np.isnan(out["rl_ramp_abs"].iloc[10]), "连续处的爬坡不应为 NaN"


def test_fill_never_uses_actuals_and_reports_oldest_donor():
    """填补只能来自更早的同交付时段预测，供体年龄取最老的那个。"""
    panel = fundamentals_panel(days=30)
    panel["load_act"] = panel["load_fc"] * 1.5
    truth = panel["load_fc"].copy()
    hole = panel.index[24 * 10 + 5]
    donor = panel.index[24 * 7 + 5]
    for d in [7 + 1, 7 + 2, 7 + 3]:
        panel.loc[panel.index[24 * d + 5], "load_fc"] = np.nan
    out = run_add_features(panel)
    assert np.isclose(out.loc[hole, "load_fc"], truth[donor]), \
        "填补值不是最近一次可得的同槽预测"
    assert not np.isclose(out.loc[hole, "load_fc"], panel.loc[hole, "load_act"]), \
        "用实际值填补了"
    assert bool(out.loc[hole, "load_fc_filled"]), "填补标记没有置位"
    assert out.loc[hole, "load_fc_donor_age_days"] == 3, \
        f"供体年龄应为 3 天，实际 {out.loc[hole, 'load_fc_donor_age_days']}"


def test_netpos_lag_is_previous_occurrence():
    """netpos_import_lag1d 必须等于同交付时段上一次出现的净进口。"""
    out = run_add_features(fundamentals_panel(days=20))
    tz = B.TZ["DE"]
    loc = pd.DatetimeIndex(out["local_time"])
    def pick(day):
        m = (loc.hour == 14) & (loc.normalize() == pd.Timestamp(day, tz=tz))
        assert m.sum() == 1, f"{day} 14 时定位失败"
        return int(np.where(m)[0][0])
    i, j = pick("2015-01-15"), pick("2015-01-14")
    assert np.isclose(out["netpos_import_lag1d"].iloc[i],
                      out["netpos_import"].iloc[j]), "滞后净进口取错了位置"


def test_day_level_state_is_constant_within_day():
    """price_vol_7d / neg_freq_30d 在一个交付日内应当全天同值。"""
    p = run_add_features(price_panel(days=120))
    g = p.groupby(p["local_time"].dt.normalize())["price_vol_7d"].nunique(dropna=False)
    assert g.max() <= 1, "日级状态量在同一天内不唯一"


# ================================================================== B. Table 1
def test_rolling_min_counts_full_grid():
    """稀疏组的最差窗口必须按完整网格算。"""
    t = pd.date_range("2021-07-01", "2025-09-30 23:00", freq="h", tz="UTC")
    df = pd.DataFrame({"delivery_hour": t.hour}, index=t)
    late = pd.Series(t >= "2024-01-01", index=t)
    got = int(M.rolling_min_counts(df, {"g": late}, "delivery_hour")["g"].min())
    assert got == 0, f"稀疏组最差窗口应为 0，实际 {got}"


def test_rolling_threshold_no_lookahead():
    """阈值只能用历史：改掉当期值，当期阈值不得变化（且当期阈值必须非空）。"""
    t = pd.date_range("2020-01-01", periods=24 * 400, freq="h", tz="UTC")
    rng = np.random.default_rng(1)
    p = pd.DataFrame({"x": rng.normal(size=len(t)), "delivery_hour": t.hour}, index=t)
    thr0 = M.rolling_threshold(p, "x", 0.8, window=90)
    mark = t[-100]
    assert not np.isnan(thr0.loc[mark]), "检查点阈值为空，断言会被空过"
    p2 = p.copy()
    p2.loc[mark, "x"] = 1e6
    thr1 = M.rolling_threshold(p2, "x", 0.8, window=90)
    assert np.isclose(thr0.loc[mark], thr1.loc[mark]), "当期值影响了当期阈值（前视）"


def test_gd_netimport_equals_ge_shifted_one_day():
    """G_D 高净进口 与 G_E 实际高净进口 严格相差一个交付日。"""
    t = pd.date_range("2020-01-01", periods=24 * 500, freq="h", tz="UTC")
    rng = np.random.default_rng(2)
    p = pd.DataFrame({"netpos_import": rng.normal(size=len(t)),
                      "delivery_hour": t.hour}, index=t)
    p["netpos_import_lag1d"] = (p["netpos_import"].groupby(p["delivery_hour"])
                                .transform(lambda s: s.shift(1)))
    gd = p["netpos_import_lag1d"] > M.rolling_threshold(p, "netpos_import_lag1d",
                                                        0.80, window=90)
    ge = p["netpos_import"] > M.rolling_threshold(p, "netpos_import", 0.80, window=90)
    ge_shift = ge.groupby(p["delivery_hour"]).transform(lambda s: s.shift(1))
    both = gd.notna() & ge_shift.notna()
    assert both.sum() > 1000, "可比行太少，断言可能空过"
    a = gd[both].astype("boolean").fillna(False).astype(bool)
    b = ge_shift[both].astype("boolean").fillna(False).astype(bool)
    assert (a == b).all(), "G_D(d,h) 与 G_E(d-1,h) 不一致，窗口或分位不再对齐"


def test_axes_and_overlaps_declared():
    """五个主轴与三个 G_A 审计交集的定义不得被悄悄改动。"""
    names = [n for n, *_ in M.AXES]
    assert names == ["高波动", "高残余负荷", "低残余负荷", "高爬坡", "高净进口"], names
    windows = {n: w for n, _, _, _, w in M.AXES}
    assert windows["高波动"] == 90 and windows["高净进口"] == 90, "快变量应为 90 天"
    assert windows["高残余负荷"] == 365 and windows["高爬坡"] == 365, "慢变量应为 365 天"
    assert len(M.OVERLAPS) == 3


# ================================================================== C. 下载器
def test_compare_snapshots():
    """快照比较：NaN 不得被当成变化；缩表与「有值变缺失」必须判为变差。"""
    D = load_download_module()
    old = pd.DataFrame({"v": [1.0, np.nan]}, index=[0, 1])
    assert D.compare_snapshots(old, old.copy())["changed_values"] == 0, "NaN 被当成变化"
    assert not D.compare_snapshots(old, old.copy())["regressed"]
    assert D.compare_snapshots(old, pd.DataFrame({"v": [1.0]}, index=[0]))["regressed"], \
        "缩表未被判为变差"
    assert D.compare_snapshots(
        old, pd.DataFrame({"v": [np.nan, np.nan]}, index=[0, 1]))["regressed"], \
        "有值变缺失未被判为变差"
    grown = pd.DataFrame({"v": [1.0, np.nan, 3.0]}, index=[0, 1, 2])
    assert not D.compare_snapshots(old, grown)["regressed"], "正常追加被误判"


def test_completed_history_year_is_not_refreshed():
    """已收齐的历史年文件默认不得重新请求。

    防回归：用 last_utc 是否以次年 01-01 开头判断「已收齐」，永远为假
    （[start, end) 裁剪后最后一条必然是本年 12-31 23:00），于是每次运行
    都会重下并覆盖全部历史年。
    """
    D = load_download_module()
    assert hasattr(D, "year_is_complete"), \
        "download_entsoe 缺少 year_is_complete —— 完成判定仍写死在 main 里？"
    end = pd.Timestamp("2016-01-01", tz="UTC")
    assert D.year_is_complete(pd.Timestamp("2015-12-31 23:00", tz="UTC"),
                              end, pd.Timedelta("1h")), \
        "完整的 2015 小时文件被判为未收齐（next-Jan-01 字符串判据？）"
    assert D.year_is_complete(pd.Timestamp("2015-12-31 23:45", tz="UTC"),
                              end, pd.Timedelta("15min")), "15 分钟完整文件被误判"
    assert not D.year_is_complete(pd.Timestamp("2015-11-30 23:00", tz="UTC"),
                                  end, pd.Timedelta("1h")), "残缺文件被判为已收齐"


# ================================================================== D. 真实产物
def _need(path):
    if not os.path.exists(path):
        raise Skip(f"缺少 {os.path.relpath(path, ROOT)}")
    return path


def test_real_qc_dense():
    """真实产物：两个市场的小时表都必须存在，关键列零缺失，无整日缺失。"""
    q = pd.read_csv(_need(os.path.join(META, "qc_report.csv")))
    h = q[q["table"] == "hourly"]
    assert set(h["market"]) == {"DE", "ES"}, f"小时表市场不全：{set(h['market'])}"
    for _, r in h.iterrows():
        for c in ["na_price", "na_load_fc", "na_wind_fc_total",
                  "na_solar_fc_total", "na_residual_load_fc",
                  "missing_days", "incomplete_days"]:
            assert c in r.index and not pd.isna(r[c]), f"{r['market']} 缺少 {c}"
            assert r[c] == 0, f"{r['market']} 小时表 {c}={r[c]}"


def test_real_row_counts_frozen_snapshot():
    """冻结快照回归：行数绑定「数据区间 + 分辨率」，区间不变则行数不变。

    这不是普遍常数，只是当前冻结区间（至 2025-09-30）的指纹。
    延长数据区间时要同步更新，并在提交信息里写明原因。
    """
    q = pd.read_csv(_need(os.path.join(META, "qc_report.csv")))
    want = {"DE": (94127, "2015-01-05", "2025-09-30T21:00"),
            "ES": (94222, "2015-01-01", "2025-09-30T21:00")}
    for mkt, (n, first_local, last_utc) in want.items():
        row = q[(q["market"] == mkt) & (q["table"] == "hourly")]
        assert len(row) == 1, f"{mkt} 小时表记录不唯一"
        r = row.iloc[0]
        assert str(r["first_local"]).startswith(first_local), \
            f"{mkt} 起点变了：{r['first_local']}"
        assert str(r["last_utc"]).startswith(last_utc), f"{mkt} 终点变了：{r['last_utc']}"
        assert int(r["rows"]) == n, f"{mkt} 区间未变但行数 {r['rows']} != {n}"


def test_real_column_roles():
    """真实产物：列用途表不得有 UNKNOWN，质检列必须是 meta。"""
    r = pd.read_csv(_need(os.path.join(META, "column_roles.csv"))
                    ).set_index("column")["role"]
    assert (r != "UNKNOWN").all(), f"未登记的列：{r[r == 'UNKNOWN'].index.tolist()}"
    for c in r.index:
        if c.endswith(("_n_observed", "_n_expected", "_n_observed_best")):
            assert r[c] == "meta", f"{c} 登记为 {r[c]}，应为 meta"
    for must in ["price", "netpos_import", "load_act", "netpos_import_lag1d"]:
        assert must in r.index, f"列用途表里没有 {must}"
    assert r["price"] == "target"
    assert r["netpos_import"] == "ex_post" and r["load_act"] == "ex_post"


def test_real_feature_allowlist_excludes_ex_post():
    """真实产物：按角色白名单选出的特征里，不得出现事后量或质检列。"""
    r = pd.read_csv(_need(os.path.join(META, "column_roles.csv"))
                    ).set_index("column")["role"]
    allowed = {"ex_ante", "history_state", "calendar"}
    feats = [c for c in r.index if r[c] in allowed]
    assert len(feats) >= 10, f"白名单只选出 {len(feats)} 列，角色表可能不完整"
    for bad in [c for c in r.index if r[c] in {"ex_post", "meta", "target"}]:
        assert bad not in feats, f"{bad} 混进了特征白名单"
    assert "zone_regime" not in feats, \
        "zone_regime 意外进入白名单（它是 meta，需在训练脚本显式纳入）"


# ================================================================== 变异自检
def _patch_source(old, new):
    """在内存里重建一个被改动过的 build_panel，不碰磁盘上的生产文件。"""
    src = open(os.path.join(ROOT, "build_panel.py"), encoding="utf-8").read()
    assert src.count(old) == 1, f"变异锚点不唯一/不存在：{old[:60]}"
    # 必须造成真正的 module 对象：用 type(...) 包成类的话，
    # 外部给类属性赋值不会改到函数里读的模块级全局，夹具的开关就失效了。
    import types
    mod = types.ModuleType("build_panel_mut")
    mod.__file__ = os.path.join(ROOT, "build_panel.py")
    exec(compile(src.replace(old, new), "build_panel_mut", "exec"), mod.__dict__)
    return mod


MUTATIONS = [
    ("u_high 的 min_periods 由 60/182 降为 30",
     "test_history_columns_first_valid_matches_min_periods",
     lambda: _patch_source("mp = max(60, w // 2)", "mp = 30")),
    ("覆盖率最差分量改回取最大",
     "test_align_coverage_uses_worst_component",
     lambda: _patch_source('f"{name}_n_observed": cnt.min(axis=1),',
                           'f"{name}_n_observed": cnt.max(axis=1),')),
    ("删除爬坡的时间缺口保护",
     "test_rl_ramp_gap_guard_in_production",
     lambda: _patch_source(
         'panel["rl_ramp_abs"] = panel["residual_load_fc"].diff().abs().where(step_ok)',
         'panel["rl_ramp_abs"] = panel["residual_load_fc"].diff().abs()')),
    ("7 日波动率窗口包含当期价格",
     "test_no_lookahead_all_history_columns",
     lambda: _patch_source('vol = p.rolling("7D", closed="left", min_periods=slots_per_day).std()',
                           'vol = p.rolling("7D", closed="right", min_periods=slots_per_day).std()')),
    ("填补供体年龄取最新而非最老",
     "test_fill_never_uses_actuals_and_reports_oldest_donor",
     lambda: _patch_source(
         'age = pd.concat([age, a.where(now_filled)], axis=1).max(axis=1)',
         'age = pd.concat([age, a.where(now_filled)], axis=1).min(axis=1) * 0 + 1')),
]


def self_check():
    """对生产源码做已知变异，确认对应测试确实会失败。"""
    print("变异检测自检：每一行都应显示「已捕获」\n")
    g = globals()
    original, ok = g["B"], True
    for desc, tname, make in MUTATIONS:
        try:
            g["B"] = make()
        except AssertionError as e:
            print(f"  锚点失效 {desc}\n        {e}")
            ok = False
            g["B"] = original
            continue
        try:
            g[tname]()
            print(f"  漏网   {desc}\n         {tname} 仍然通过")
            ok = False
        except AssertionError as e:
            print(f"  已捕获 {desc}\n         {tname}: {str(e)[:66]}")
        except Exception as e:                           # noqa: BLE001
            print(f"  已捕获 {desc}（异常）\n         {type(e).__name__}: {str(e)[:60]}")
        finally:
            g["B"] = original
    print("\n自检" + ("通过：本套件能抓住上述变异" if ok else "失败：存在漏网变异"))
    return 0 if ok else 1


# ================================================================== 运行
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", action="store_true", help="只跑不需要真实产物的检查")
    ap.add_argument("--strict", action="store_true", help="缺少真实产物即判失败")
    ap.add_argument("--self-check", action="store_true", help="变异检测自检")
    args = ap.parse_args()

    if args.self_check:
        return self_check()

    tests = [(k, v) for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    if args.synth:
        tests = [(k, v) for k, v in tests if not k.startswith("test_real_")]

    passed, skipped, failed = [], [], []
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
            passed.append(name)
        except Skip as e:
            print(f"  SKIP  {name}  （{e}）")
            skipped.append(name)
        except AssertionError as e:
            print(f"  FAIL  {name}\n        {e}")
            failed.append(name)
        except Exception as e:                           # noqa: BLE001
            print(f"  ERROR {name}\n        {type(e).__name__}: {e}")
            failed.append(name)

    print(f"\n通过 {len(passed)}   跳过 {len(skipped)}   失败 {len(failed)}"
          f"   （共 {len(tests)}）")
    if skipped:
        print("跳过不等于通过：" + ", ".join(skipped))
        if args.strict:
            print("--strict 下跳过计为失败")
    if failed:
        print("失败：" + ", ".join(failed))
    return 1 if failed or (skipped and args.strict) else 0


if __name__ == "__main__":
    sys.exit(main())
