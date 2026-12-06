"""
tests/test_dataset.py — 样本构造器不变量测试
==============================================
沿用 test_invariants.py 的三条规矩：
  1. 只调用生产入口（load_panel / SampleSpec.from_panel / build_sample / ...），
     测试里不重算任何生产表达式；
  2. 断言不变性之前，先断言被检查的输出在该位置确实有值；
  3. PASS / SKIP / FAIL 三态分开，--strict 下 SKIP 即失败。

    python tests/test_dataset.py
    python tests/test_dataset.py --self-check
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import dataset as DS          # noqa: E402

PROC = os.path.join(ROOT, "data", "processed")
META = os.path.join(ROOT, "data", "meta")
MARKET = "DE"
DAY = "2020-06-15"            # 普通日，五个历史状态列都已成熟


class Skip(Exception):
    """输入不存在。不是通过。"""


def _need_panel():
    p = os.path.join(PROC, f"{MARKET}_hourly.parquet")
    r = os.path.join(META, "column_roles.csv")
    for f in (p, r):
        if not os.path.exists(f):
            raise Skip(f"缺少 {os.path.relpath(f, ROOT)}")
    return DS.load_panel(MARKET)


def _spec(panel):
    return DS.SampleSpec.from_panel(panel)


# ================================================================== 选列
def test_ex_post_never_enters_inputs():
    """事后量绝不能出现在任何输入里。"""
    panel = _need_panel()
    spec = _spec(panel)
    roles = spec.roles
    banned = [c for c, r in roles.items() if r in DS.BANNED_ROLES]
    assert banned, "角色表里一个 ex_post 都没有，选列断言会空过"
    for c in banned:
        assert c not in spec.future_names, f"{c} 进了目标日特征"
        assert c not in spec.history_names, f"{c} 进了历史输入"
    assert "price" not in spec.future_names, "目标日价格是被预测对象，不能作特征"


def test_meta_needs_explicit_optin():
    """meta 列只能通过 extra_features 显式纳入；未声明时必须拒绝。"""
    panel = _need_panel()
    spec = _spec(panel)
    meta_in = [c for c in spec.future_names
               if spec.roles.get(c) == "meta"]
    for c in meta_in:
        src = spec.encoded_from.get(c, c)
        assert src in spec.extra_features, f"{c} 未经声明就混入特征"
    bad = DS.SampleSpec(market=MARKET, future_names=["dst_dup"],
                        history_names=["price"], roles=spec.roles,
                        encoded_from=spec.encoded_from)
    try:
        bad.assert_no_leak(panel)
    except ValueError:
        pass
    else:
        raise AssertionError("把 dst_dup 塞进特征居然通过了断言")


def test_calendar_keys_and_slot_index_excluded():
    """连接键与槽索引不得作为数值特征。"""
    spec = _spec(_need_panel())
    for c in ["local_time", "local_date", "delivery_slot", "delivery_hour"]:
        assert c not in spec.future_names, f"{c} 不应作为数值输入"


def test_categoricals_are_encoded_numeric():
    """类别列必须已编码成数值，且训练/评价列集合固定。"""
    panel = _need_panel()
    spec = _spec(panel)
    for c in DS.ENCODED_AWAY:
        assert c not in spec.future_names, f"{c} 的原始列不应直接入模"
    zone_cols = [c for c in spec.future_names if c.startswith("zone_regime__")]
    assert len(zone_cols) == len(DS.ZONE_LEVELS[MARKET]), \
        f"价区编码列数 {len(zone_cols)} 与固定取值表不符（现场推断会漏列）"
    for c in spec.future_names:
        assert pd.api.types.is_numeric_dtype(panel[c]), f"{c} 不是数值型"


# ================================================================== 信息时点
def test_origin_is_gate_of_previous_day():
    """预测时点 = 交付日前一日 12:00 本地时间。"""
    o = DS.origin_of(DAY, MARKET)
    assert str(o.date()) == "2020-06-14" and o.hour == DS.GATE_HOUR, o
    assert str(o.tz) == DS.TZ[MARKET]


def test_history_ends_at_local_midnight():
    """连续历史必须严格截到交付日本地零点之前。"""
    panel = _need_panel()
    s = DS.build_sample(panel, _spec(panel), DAY)
    assert s is not None, "样本构造失败"
    assert s.history_end_utc == DS.day_start_utc(DAY, MARKET, 0)
    hist_local = s.history_end_utc.tz_convert(DS.TZ[MARKET])
    assert hist_local.hour == 0 and str(hist_local.date()) == DAY


def test_no_lookahead_counterfactual():
    """反事实：改掉交付日零点及之后的全部价格，样本的输入不得变化。

    先断言输入确实非空，否则 NaN 对 NaN 永远相等，检查是空的。
    """
    panel = _need_panel()
    spec = _spec(panel)
    base = DS.build_sample(panel, spec, DAY)
    assert base is not None
    assert np.isfinite(base.x_history).all(), "历史里有 NaN，断言会空过"
    assert np.isfinite(base.x_future[base.valid]).all(), "目标日特征有 NaN，断言会空过"
    assert base.valid.sum() >= 23, "有效槽太少"

    cut = DS.day_start_utc(DAY, MARKET, 0)
    tampered = panel.copy()
    tampered.loc[tampered.index >= cut, "price"] = 9999.0
    tampered.attrs.update(panel.attrs)
    after = DS.build_sample(tampered, spec, DAY)
    assert after is not None
    assert np.allclose(base.x_history, after.x_history), "历史输入受未来价格影响"
    ok = base.valid & after.valid
    assert np.allclose(base.x_future[ok], after.x_future[ok]), \
        "目标日特征受交付日当天及之后价格的影响（前视泄漏）"
    assert not np.allclose(base.y[ok], after.y[ok]), \
        "篡改没有改到标签，夹具无效"


def test_target_day_covariates_do_change_with_own_day():
    """正对照：事前协变量本来就该用到交付日当天的值。

    若把目标日的 load_fc 改掉而特征不变，说明取错了日子。
    """
    panel = _need_panel()
    spec = _spec(panel)
    base = DS.build_sample(panel, spec, DAY)
    lo = DS.day_start_utc(DAY, MARKET, 0)
    hi = DS.day_start_utc(DAY, MARKET, 1)
    t = panel.copy()
    t.loc[(t.index >= lo) & (t.index < hi), "load_fc"] *= 2.0
    t.attrs.update(panel.attrs)
    after = DS.build_sample(t, spec, DAY)
    j = spec.future_names.index("load_fc")
    ok = base.valid & after.valid
    assert not np.allclose(base.x_future[ok, j], after.x_future[ok, j]), \
        "改了交付日的负荷预测却没影响特征——取成别的日子了"


# ================================================================== 夏令时
def test_dst_spring_day_has_23_valid_slots():
    """春季前拨日：不存在的本地小时必须是无效槽，不能填 0 进损失。"""
    panel = _need_panel()
    s = DS.build_sample(panel, _spec(panel), "2020-03-29")
    assert s is not None, "春季 DST 日样本构造失败"
    assert int(s.valid.sum()) == 23, f"应为 23 个有效槽，实际 {int(s.valid.sum())}"
    assert not s.valid[2] and np.isnan(s.y[2]), "本地 02:00 应为无效槽"


def test_dst_autumn_day_has_24_valid_slots():
    """秋季回拨日：重复时段按冻结规则只取第一次，仍是 24 槽。"""
    panel = _need_panel()
    s = DS.build_sample(panel, _spec(panel), "2020-10-25")
    assert s is not None, "秋季 DST 日样本构造失败"
    assert int(s.valid.sum()) == 24, f"应为 24 个有效槽，实际 {int(s.valid.sum())}"


def test_history_keeps_true_utc_timeline():
    """连续历史走 UTC 真实时间轴：168 行覆盖恰好 168 小时，不因剔重而漏。"""
    panel = _need_panel()
    spec = _spec(panel)
    s = DS.build_sample(panel, spec, "2020-10-26")     # 紧接回拨日
    assert s is not None
    assert s.x_history.shape[0] == spec.history_hours
    hist = panel.loc[panel.index < s.history_end_utc].iloc[-spec.history_hours:]
    span = hist.index[-1] - hist.index[0]
    assert span == pd.Timedelta(hours=spec.history_hours - 1), \
        f"168 行只覆盖了 {span}，说明历史被剔重打断了"


# ================================================================== 在线协议
def test_retrain_schedule_respects_deployment_deadline():
    """标签截止必须早于模型就绪时点；早停验证集长度固定。"""
    ws = DS.retrain_schedule(MARKET, "2020-01-01", "2020-12-01",
                             train_start="2015-04-01", early_stop_months=3)
    assert len(ws) == 12
    for w in ws:
        assert w.train_label_cutoff < w.deploy_start, "标签用到了部署月自身"
        # 就绪时点 = 部署月首日的 origin；此刻 cutoff 当日的价格已公布
        assert w.ready_before == DS.origin_of(w.deploy_start, MARKET)
        assert w.train_label_cutoff.tz_localize(DS.TZ[MARKET]) <= w.ready_before
        assert w.fit_end < w.valid_start <= w.valid_end == w.train_label_cutoff
        months = (w.valid_end.to_period("M") - w.valid_start.to_period("M")).n
        assert months == 2, f"早停验证集跨了 {months + 1} 个月，应为 3"
        assert w.fit_start == pd.Timestamp("2015-04-01"), "不是扩展窗口"


def test_retrain_windows_do_not_overlap_deployment():
    """部署月首尾相接、互不重叠。"""
    ws = DS.retrain_schedule(MARKET, "2020-01-01", "2020-12-01",
                             train_start="2015-04-01")
    for a, b in zip(ws, ws[1:]):
        assert a.deploy_end + pd.Timedelta(days=1) == b.deploy_start, \
            f"{a.model_version} 与 {b.model_version} 的部署区间没有首尾相接"


# ================================================================== 价格变换
def test_price_transform_roundtrip_and_fit_scope():
    """asinh 变换可逆；参数只由传入的训练数据决定。"""
    rng = np.random.default_rng(0)
    train = rng.normal(40, 20, 5000)
    tr = DS.PriceTransform.fit(train)
    y = np.array([-500.0, -1.0, 0.0, 40.0, 936.0])
    assert np.allclose(tr.inverse(tr.forward(y)), y), "变换不可逆"
    tr2 = DS.PriceTransform.fit(np.concatenate([train, rng.normal(900, 50, 5000)]))
    assert not np.isclose(tr.mad, tr2.mad), "加入新样本却没改变缩放参数，拟合范围可疑"


# ================================================================== 保守信息集
def test_conservative_info_set_recomputes_derived():
    """保守分支必须重算残余负荷与爬坡，不能只换风光两列。"""
    panel = _need_panel()
    cons = DS.load_panel(MARKET, info_set="conservative")
    lo = DS.day_start_utc(DAY, MARKET, 0)
    hi = DS.day_start_utc(DAY, MARKET, 1)
    m = (panel.index >= lo) & (panel.index < hi)
    for c in ["res_fc_solar", "residual_load_fc", "rl_ramp_abs", "res_share_fc"]:
        a, b = panel.loc[m, c].to_numpy(), cons.loc[m, c].to_numpy()
        ok = np.isfinite(a) & np.isfinite(b)
        assert ok.sum() > 12, f"{c} 可比行太少"
        assert not np.allclose(a[ok], b[ok]), \
            f"{c} 在保守分支下没有变化——只替换了输入列而没有重算派生量"
    assert np.allclose(panel.loc[m, "load_fc"].to_numpy(),
                       cons.loc[m, "load_fc"].to_numpy(), equal_nan=True), \
        "保守分支不应改动负荷预测"

# ================================================================== 训练期可用性
def test_initial_training_period_fully_valid():
    """初始训练期（方案 7.2：2015-04 起）每个槽都必须有效。

    防的是暖机慢的特征混进输入：u_high_365d 曾让 2015-04..07 的 2305 个
    时段全部无效，而构造器不报错、只是静默丢样本。
    """
    panel = _need_panel()
    spec = _spec(panel)
    assert "u_high_365d" not in spec.future_names, "365 天阈值不应作为模型输入"
    samples = DS.build_samples(panel, spec, "2015-04-01", "2015-04-30",
                               verbose=False)
    assert len(samples) == 30, f"2015-04 应有 30 个样本，实际 {len(samples)}"
    n = sum(int(s.valid.sum()) for s in samples)
    if n != 30 * 24:
        bad = [(str(s.target_date), [spec.future_names[j] for j in
                np.where(~np.isfinite(s.x_future).all(axis=0))[0]])
               for s in samples if not s.valid.all()][:2]
        raise AssertionError(f"2015-04 有效槽 {n}/720，含 NaN 的特征：{bad}")
# ================================================================== LEAR 视图
def test_design_matrix_alignment():
    """设计矩阵的行数与该小时的有效交付日数一致，列名与宽度对得上。"""
    panel = _need_panel()
    spec = _spec(panel)
    samples = DS.build_samples(panel, spec, "2020-06-01", "2020-06-30",
                               verbose=False)
    X, y, dates, names = DS.to_design_matrix(samples, spec, hour=12)
    n_valid = sum(1 for s in samples if s.valid[12])
    assert X.shape[0] == n_valid == len(y) == len(dates), "行数与有效日数不符"
    assert X.shape[1] == len(names), "列数与列名数不符"
    assert X.shape[1] == len(spec.future_names) + spec.history_hours * len(
        spec.history_names)
    assert np.isfinite(X).all(), "设计矩阵里有 NaN"


# ================================================================== 变异自检
def _patch_source(old, new):
    import types
    src = open(os.path.join(ROOT, "dataset.py"), encoding="utf-8").read()
    assert src.count(old) == 1, f"变异锚点不唯一/不存在：{old[:60]}"
    mod = types.ModuleType("dataset_mut")
    mod.__file__ = os.path.join(ROOT, "dataset.py")
    # @dataclass 会去 sys.modules 里找自己的模块解析类型注解，
    # 不先注册就会在装饰 SampleSpec 时抛 AttributeError。
    sys.modules["dataset_mut"] = mod
    exec(compile(src.replace(old, new), "dataset_mut", "exec"), mod.__dict__)
    return mod


MUTATIONS = [
    ("历史截止放宽到交付日结束（泄漏当天价格）",
     "test_no_lookahead_counterfactual",
     lambda: _patch_source("    hist_end = day_start_utc(target_date, market, 0)",
                           "    hist_end = day_start_utc(target_date, market, 1)")),
    ("春季不存在的小时被当成有效槽",
     "test_dst_spring_day_has_23_valid_slots",
     lambda: _patch_source("    valid = np.isfinite(y) & np.isfinite(xf).all(axis=1)",
                           "    valid = np.ones(SLOTS_PER_DAY, dtype=bool)")),
    ("秋季重复时段不再剔除",
     "test_dst_autumn_day_has_24_valid_slots",
     lambda: _patch_source("    keep = ~sub[\"dst_dup\"].astype(bool).to_numpy()"
                           "      # 10 月重复时段取第一次",
                           "    keep = np.ones(len(sub), dtype=bool)")),
    ("事后量被允许进入特征",
     "test_ex_post_never_enters_inputs",
     lambda: _patch_source('BANNED_ROLES = {"ex_post"}', "BANNED_ROLES = set()")),
    ("保守分支只换风光列、不重算派生量",
     "test_conservative_info_set_recomputes_derived",
     lambda: _patch_source(
         '    wind = [c for c in res_cols if c.startswith("res_fc_wind")]',
         '    return out\n    wind = [c for c in res_cols if c.startswith("res_fc_wind")]')),
    ("标签截止延到部署月内",
     "test_retrain_schedule_respects_deployment_deadline",
     lambda: _patch_source("        cutoff = m - pd.Timedelta(days=1)"
                           "                   # 上月最后一天",
                           "        cutoff = m + pd.Timedelta(days=15)")),
    ("365 天阈值重新混入模型输入",
     "test_initial_training_period_fully_valid",
     lambda: _patch_source("            if c in NOT_MODEL_INPUTS:\n"
                           "                continue\n", "")),
]


def self_check():
    print("变异检测自检：每一行都应显示「已捕获」\n")
    g, ok = globals(), True
    original = g["DS"]
    for desc, tname, make in MUTATIONS:
        try:
            g["DS"] = make()
        except AssertionError as e:
            print(f"  锚点失效 {desc}\n         {e}")
            ok, g["DS"] = False, original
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
            g["DS"] = original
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
