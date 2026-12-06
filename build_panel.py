"""
build_panel.py — 原始层 -> 建模宽表  (v4)
============================================
v3 -> v4 的修改（全部来自首轮实测与独立复核）
  1. align() 按「UTC 日」判断原生分辨率，不再用全样本众数。
     ES 的负荷/风光预测 2015–2021 为小时、2022 起为 15 分钟，用全样本众数会把
     早期整段（64,800 行）误判为缺失。
  2. 细 -> 粗聚合记录 n_expected / n_observed，容缺策略写成显式列而不是隐含行为。
     价格比协变量严格：价格要求子时段全覆盖，协变量允许覆盖过半。
  3. u_high 的 min_periods 提到 max(60, w//2)，并打印实际超越率（名义 5%）。
  4. rl_ramp_abs 在时间间隔不等于一个时段处置 NaN，不再跨数据缺口做差分。
  5. at_day_start 在交付日缺本地零点行时报警（否则整天日级状态静默变 NaN）。
  6. QC 的 incomplete_days 按每个交付日的实际本地时长计算应有行数，
     不再把 23/24/25 对所有日期一律放行；首尾截断日单列。
  7. 整列为空的风光分量会报警，不再静默移除（否则 skipna=False 的保护失效）。
  8. 填补记录 donor 日期与 donor 年龄，不再只有一个整行 bool。
  9. KEEP_ZONE_FOR 加入 netpos（DE 2018-10 前后净头寸口径不同）。

注意两处口径（论文方法描述必须照此写）
  * same_slot_prev_days 的 shift(1) 取的是「上一次出现的同交付时段」，
    不是「上一自然日」。春季前拨日本地 02:00 不存在，因此 4 月 1 日 02:00 的
    lag1d 来自 3 月 30 日。填补的 limit 同理是同槽行数，不是自然日。
  * 夏令时重复时段（dst_dup）在按交付时段分组的统计中排除（slot_key 置空），
    在连续时间统计（7D/30D/ramp）中保留——它是真实发生的交易时段。

产出
    data/processed/{market}_hourly.parquet          MTU 切换之前，1 小时
    data/processed/{market}_quarterhourly.parquet   MTU 切换之后，15 分钟
    data/meta/qc_report.csv
    data/meta/column_roles.csv
"""

import os
import glob

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "data", "raw")
PROC = os.path.join(ROOT, "data", "processed")
META = os.path.join(ROOT, "data", "meta")

TZ = {"DE": "Europe/Berlin", "ES": "Europe/Madrid",
      "FR": "Europe/Paris", "BE": "Europe/Brussels"}          # FR / BE：v9.20 R87

# SDAC 15 分钟 MTU：交易日 2025-09-30，首个交付日 2025-10-01（本地时间）。
# 交付日从本地 00:00 开始，此时仍是夏令时（UTC+2），即 2025-09-30 22:00 UTC。
MTU_SWITCH_LOCAL_DATE = "2025-10-01"


def mtu_switch_utc(market):
    return pd.Timestamp(MTU_SWITCH_LOCAL_DATE, tz=TZ[market]).tz_convert("UTC")


SERIES_PREFIX = {
    "price_dayahead": "price",
    "load_forecast_da": "load_fc",
    "load_actual": "load_act",
    "wind_solar_fc_da": "res_fc",
    "net_position_da": "netpos",
    # generation_actual 是事后实际值，当前不进建模表，见 README
}

# 价格与净头寸都按价区分段下载，两者都要保留价区标记
KEEP_ZONE_FOR = {"price", "netpos"}

# ENTSO-E 口径：净头寸正值 = 净出口（透明平台 FAQ 12.1.E）。
# 已用逐年均值核实：DE 2015–2022 为正、2023 起转负；ES 2015–2021 为负、2022 起转正。
NETPOS_EXPORT_SIGN = +1

TRIM_LEADING_NA_PRICE = True       # 截掉价格序列开头的整段缺失
SPIKE_WINDOWS_DAYS = (90, 365)     # 尖峰阈值 u(d,h)：90 天为主定义，365 天作稳健性检验
VOL_LOOKBACK_DAYS = 14             # price_vol_h14 的回看天数
RES_FC_FILL_MAX_DAYS = 7           # 预测缺失时向前找几个同槽观测（0 = 不填补）

# 细 -> 粗聚合的容缺策略：子时段覆盖率低于此比例则该粗时段判为缺失。
# 价格是被预测对象，要求全覆盖；协变量允许过半。
COVERAGE_MIN = {"price": 1.0, "_default": 0.5}

# 每个市场「应当报送」的风光技术。整列为空时报警而不是静默移除。
# 必需技术缺失时是否直接中止建表。设为 False 只报警（仅用于临时排查）。
FAIL_ON_MISSING_RES_TECH = True

EXPECTED_RES_TECH = {
    "DE": ["res_fc_wind_onshore", "res_fc_wind_offshore", "res_fc_solar"],
    "ES": ["res_fc_wind_onshore", "res_fc_solar"],
    "FR": ["res_fc_wind_onshore", "res_fc_solar"],                          # v9.20 R88(c)
    "BE": ["res_fc_wind_onshore", "res_fc_wind_offshore", "res_fc_solar"],
}

# 中途才开始报送的技术（v9.20 R88(c)）：首个报送时刻之前按 0 计入合计，之后的缺失按常规填补。
# 只对登记在此的市场生效；DE、ES 不受影响。
LATE_START_TECH = {
    "FR": ["res_fc_wind_offshore"],      # 法国第一座海上风电场 2022 年投运
}


def apply_late_start(panel, market):
    """把登记为「中途开始报送」的技术在首个报送时刻之前置 0；返回 {列名: 首个报送时刻}。"""
    first_seen = {}
    for c in LATE_START_TECH.get(market, []):
        if c in panel.columns and panel[c].notna().any():
            first = panel[c].first_valid_index()
            panel.loc[panel.index < first, c] = 0.0
            first_seen[c] = first
            print(f"     {c} 首个报送时刻 {first}；此前按 0 计入（v9.20 R88(c)）")
    return first_seen

# 制度虚拟变量（本地交付日，左闭右开）。事前已知，可作模型输入。
REGIME_DUMMIES = {
    "ES": {"iberian_cap": ("2022-06-15", "2024-01-01")},
}


# --------------------------------------------------------------- 读原始层
def read_series(market, skey):
    files = sorted(glob.glob(os.path.join(RAW, market, skey, "*.csv")))
    parts = []
    for f in files:
        zone = os.path.basename(f).split("__")[1]
        df = pd.read_csv(f, index_col=0)
        if df.empty:
            continue
        df.index = pd.to_datetime(df.index, utc=True)
        df["_zone"] = zone
        parts.append(df)
    if not parts:
        return None
    out = pd.concat(parts).sort_index()
    return out[~out.index.duplicated(keep="last")]


def tidy(df, prefix):
    zone = df.pop("_zone") if "_zone" in df.columns else None
    if df.shape[1] == 1:
        df.columns = [prefix]
    else:
        df.columns = [f"{prefix}_{c.strip().lower().replace(' ', '_')}"
                      for c in df.columns]
    if zone is not None and prefix in KEEP_ZONE_FOR:
        df[f"{prefix}_zone"] = zone
    return df


def native_step(idx):
    d = idx.to_series().diff().dropna()
    return d.mode().iloc[0] if len(d) else pd.Timedelta("1h")


# --------------------------------------------------------------- 分辨率对齐
def daily_native_step(idx, fallback):
    """逐 UTC 日的原生步长。原始层可能混合分辨率，必须按天判断。"""
    d = idx.to_series().diff()
    per_day = d.groupby(idx.normalize()).agg(
        lambda s: s.mode().iloc[0] if len(s.mode()) else pd.NaT)
    return per_day.fillna(fallback)


def align(df, freq, name=""):
    """把一张表重采样到 freq。粗 -> 细用 ffill，细 -> 粗用均值。

    所有变量（€/MWh 价格、MW 功率）都是强度量，聚合一律用算术平均。
    若将来加入电量类（MWh）变量，必须单独处理。

    细 -> 粗时同时返回覆盖率信息：每个粗时段的 n_expected / n_observed。
    """
    if df.empty:
        return df, None
    target = pd.Timedelta(freq)
    step = native_step(df.index)
    num = df.select_dtypes(include=[np.number])
    obj = df.select_dtypes(exclude=[np.number])

    if step > target:
        # 上采样：一个粗时段展开成 n 个细时段，只需向后填 n−1 个；
        # 同时把索引延伸到最后一个粗时段的末尾，避免尾部缺 n−1 行。
        n = int(step / target)
        full = pd.date_range(df.index[0], df.index[-1] + step - target,
                             freq=freq, tz="UTC")
        parts = [x.reindex(full).ffill(limit=n - 1) for x in (num, obj) if not x.empty]
        return (pd.concat(parts, axis=1) if parts else df), None

    parts, cov = [], None
    if not num.empty:
        agg = num.resample(freq).mean()
        cnt = num.resample(freq).count()

        # 「一个粗时段应有几个观测」按当天的原生步长算，不能用全样本众数：
        # ES 的基本面变量 2022 年由小时切为 15 分钟，全样本众数会误伤早期整段。
        day_step = daily_native_step(df.index, step)
        step_of_row = day_step.reindex(agg.index.normalize()).ffill().bfill()
        expected = (target / pd.to_timedelta(step_of_row.values)).round().astype(int)
        expected = pd.Series(np.clip(expected, 1, None), index=agg.index)

        ratio = cnt.div(expected, axis=0)
        keep = pd.DataFrame(True, index=agg.index, columns=agg.columns)
        for c in agg.columns:
            base = c.split("_")[0]
            thr = COVERAGE_MIN.get(base, COVERAGE_MIN["_default"])
            keep[c] = ratio[c] >= thr
        parts.append(agg.where(keep))

        # 组级质量取最差分量：只要有一个必需分量没满覆盖，该粗时段就算不完整。
        # 取 max 会把「风电 4/4、光伏 1/4」报成完整，QC 就看不见这类残缺。
        cov = pd.DataFrame({
            f"{name}_n_expected": expected,
            f"{name}_n_observed": cnt.min(axis=1),
            f"{name}_n_observed_best": cnt.max(axis=1),
        })
    if not obj.empty:
        parts.append(obj.resample(freq).first())
    return (pd.concat(parts, axis=1) if parts else df), cov


# --------------------------------------------------------------- 工具
def at_day_start(series, day_start_utc, label=""):
    """取每行所属交付日本地零点时刻的值，广播到当天所有时段。

    交付日缺本地零点那一行时，整天都会变 NaN——必须报警，否则静默丢一整天。
    不能退而取当天第一个可得行：closed="left" 的窗口会把当天早些时候的价格
    算进去，构成前视。
    """
    missing = pd.Index(day_start_utc).difference(series.index).unique()
    if len(missing):
        print(f"     !! {len(missing)} 个交付日缺本地零点行，{label} 当天为 NaN"
              f"（首个：{missing[0]}）")
    return pd.Series(series.reindex(day_start_utc).values, index=series.index)


def same_slot_prev_days(s, slot_key, func):
    """按本地交付时段分组（每组每天一行），shift(1) 后再做滚动。

    shift(1) 是「上一次出现的同交付时段」，不是「上一自然日」：春季前拨日
    本地 02:00 不存在，该槽的上一次出现要往前跨两天。rolling(k) 同理按行数。
    slot_key 为 NaN 的行（夏令时重复时段）不参与，结果也为 NaN。
    """
    return s.groupby(slot_key).transform(lambda x: func(x.shift(1)))


# --------------------------------------------------------------- 派生特征
def add_features(panel, market, freq):
    loc = panel.index.tz_convert(TZ[market])
    panel["local_time"] = loc
    panel["delivery_hour"] = loc.hour
    panel["delivery_slot"] = loc.hour * 60 + loc.minute     # 本地时段（自零点起分钟）
    panel["dow"] = loc.dayofweek
    panel["month"] = loc.month
    panel["local_date"] = loc.date
    panel["dst_dup"] = pd.Series(loc.tz_localize(None),
                                 index=panel.index).duplicated().values

    slots_per_day = int(pd.Timedelta("1D") / pd.Timedelta(freq))
    slot_key = panel["delivery_slot"].where(~panel["dst_dup"])
    day_start = loc.normalize().tz_convert("UTC")   # 交付日本地零点（UTC 表示）

    # ---- 基本面（日前预测） ----
    apply_late_start(panel, market)
    res_cols = [c for c in panel.columns if c.startswith("res_fc_")]
    missing_req = [c for c in EXPECTED_RES_TECH.get(market, [])
                   if c not in res_cols or not panel[c].notna().any()]
    if missing_req:
        msg = (f"{market} 的必需风光技术列缺失或整列为空：{missing_req}。"
               f"继续建表会产出一个看似完整、实际少算了发电量的残余负荷。")
        if FAIL_ON_MISSING_RES_TECH:
            raise SystemExit("!! " + msg + " 请先补下原始层；"
                             "若该市场确实不报送此技术，改 EXPECTED_RES_TECH。")
        print("     !! " + msg)
    for c in res_cols:
        if not panel[c].notna().any() and c not in EXPECTED_RES_TECH.get(market, []):
            print(f"     （{c} 整列为空，该市场无此技术，不参与合计）")

    wind_cols = [c for c in res_cols
                 if c.startswith("res_fc_wind") and panel[c].notna().any()]
    solar_cols = [c for c in res_cols
                  if c.startswith("res_fc_solar") and panel[c].notna().any()]

    def fill_forecast(cols, flag):
        """用更早日期同一交付时段的预测填补，只取历史，绝不用实际值。

        limit 限制的是同槽连续缺失的行数，可能跨过多于该数的自然日。
        记录 donor 年龄（天），供数据小节报告。
        """
        filled = pd.Series(False, index=panel.index)
        age = pd.Series(np.nan, index=panel.index)
        if RES_FC_FILL_MAX_DAYS > 0:
            ts = panel.index.to_series()
            for c in cols:
                miss = panel[c].isna()
                if not miss.any():
                    continue
                donor_ts = ts.where(panel[c].notna()).groupby(slot_key).ffill()
                panel[c] = panel[c].fillna(
                    panel[c].groupby(slot_key).ffill(limit=RES_FC_FILL_MAX_DAYS))
                now_filled = miss & panel[c].notna()
                filled |= now_filled
                a = (ts - donor_ts).dt.total_seconds() / 86400.0
                # 同一行的多个分量可能来自不同日期，整行摘要取最老的那个，
                # 否则「风电来自 1 天前、光伏来自 3 天前」会被记成 1 天。
                age = pd.concat([age, a.where(now_filled)], axis=1).max(axis=1)
        panel[flag] = filled
        panel[flag.replace("_filled", "_donor_age_days")] = age

    if "load_fc" in panel.columns:
        fill_forecast(["load_fc"], "load_fc_filled")
    if wind_cols or solar_cols:
        fill_forecast(wind_cols + solar_cols, "res_fc_filled")

    if "load_fc" in panel.columns and wind_cols and solar_cols:
        # skipna=False：任一分量缺失则合计为 NaN，不再被当成 0
        panel["wind_fc_total"] = panel[wind_cols].sum(axis=1, skipna=False)
        panel["solar_fc_total"] = panel[solar_cols].sum(axis=1, skipna=False)
        panel["residual_load_fc"] = (panel["load_fc"] - panel["wind_fc_total"]
                                     - panel["solar_fc_total"])
        panel["res_share_fc"] = ((panel["wind_fc_total"] + panel["solar_fc_total"])
                                 / panel["load_fc"].replace(0, np.nan))
        # 残余负荷爬坡：相邻时段之差，两端都是日前预测。
        # 时间间隔不等于一个时段的位置（数据缺口、夏令时前拨）置 NaN。
        step_ok = (panel.index.to_series().diff() == pd.Timedelta(freq)).values
        panel["rl_ramp_abs"] = panel["residual_load_fc"].diff().abs().where(step_ok)

    for name, (a, b) in REGIME_DUMMIES.get(market, {}).items():
        d = pd.to_datetime(pd.Series(panel["local_date"].values, index=panel.index))
        panel[name] = ((d >= a) & (d < b)).astype(int)

    # ---- 净头寸：日前出清结果，与价格同时产生 -> 当期值只能事后用 ----
    if "netpos" in panel.columns:
        panel["netpos_import"] = -NETPOS_EXPORT_SIGN * panel["netpos"]
        # 前一交付日同一时段的净进口：D−1 的结果在 D−2 已公布，事前可得。
        # 注意：G_D 的「高净进口」轴与 G_E 的「实际高净进口」组因此严格相差一个交付日。
        panel["netpos_import_lag1d"] = same_slot_prev_days(
            panel["netpos_import"], slot_key, lambda x: x)

    # ---- 价格历史状态：只用交付日零点之前的价格 ----
    if "price" in panel.columns:
        p = panel["price"]
        vol = p.rolling("7D", closed="left", min_periods=slots_per_day).std()
        panel["price_vol_7d"] = at_day_start(vol, day_start, "price_vol_7d")

        neg = (p < 0).astype(float).where(p.notna())       # 缺失保持缺失
        nf = neg.rolling("30D", closed="left", min_periods=slots_per_day).mean()
        panel["neg_freq_30d"] = at_day_start(nf, day_start, "neg_freq_30d")

        # 同一交付时段过去 k 天的标准差（shift(1) = 上一次出现的同时段）
        k = VOL_LOOKBACK_DAYS
        panel[f"price_vol_h{k}"] = same_slot_prev_days(
            p, slot_key, lambda x: x.rolling(k, min_periods=k // 2).std())

        # 尖峰阈值 u(d,h)：同一交付时段过去 W 天价格的 95% 分位。
        # 95% 分位需要足够样本：90 天窗口至少 60 天，365 天窗口至少 182 天。
        for w in SPIKE_WINDOWS_DAYS:
            mp = max(60, w // 2)
            panel[f"u_high_{w}d"] = same_slot_prev_days(
                p, slot_key,
                lambda x, w=w, mp=mp: x.rolling(w, min_periods=mp).quantile(0.95))

        # 实际超越率诊断：名义 5%，实测远高于此，论文数据小节必须报告。
        for w in SPIKE_WINDOWS_DAYS:
            u = panel[f"u_high_{w}d"]
            ok = u.notna() & p.notna()
            if ok.any():
                print(f"     u_high_{w}d 实际超越率 {(p[ok] > u[ok]).mean():.1%}"
                      f"（名义 5%，有效样本 {int(ok.sum())}）")
    return panel


# --------------------------------------------------------------- 列用途登记
# 对应「四类变量」：target / ex_ante / ex_post / history_state，另加 calendar、meta。
# 键以 "*" 结尾表示前缀匹配。
COLUMN_ROLES = {
    "price": ("target", "日前出清价 €/MWh，D−1 约 12:45 CET 公布"),
    "load_fc": ("ex_ante", "TSO 日前负荷预测；543/2013 第 6.1(b) 条要求闸门前 2 小时发布"),
    "res_fc_*": ("ex_ante", "日前风光预测；14.1(d) 的发布时限是 D−1 18:00，晚于闸门，见方案 7.3"),
    "wind_fc_total": ("ex_ante", "风电预测合计（任一分量缺失则为 NaN）"),
    "solar_fc_total": ("ex_ante", "光伏预测合计"),
    "residual_load_fc": ("ex_ante", "负荷预测 − 风光预测"),
    "res_share_fc": ("ex_ante", "(风+光)/负荷；与残余负荷近乎恒等，不作独立分组轴"),
    "rl_ramp_abs": ("ex_ante", "残余负荷预测相邻时段差的绝对值；时间不连续处为 NaN"),
    "netpos_import_lag1d": ("ex_ante", "上一次出现的同交付时段的日前净进口"),
    "load_act": ("ex_post", "实际负荷；只用于质检与事后分析，禁止作输入"),
    "netpos": ("ex_post", "当期日前净头寸（正=净出口，已核实），出清结果"),
    "netpos_import": ("ex_post", "当期日前净进口，只能用于 G_E 事后组"),
    "price_vol_7d": ("history_state", "交付日零点前 7 天价格标准差（全天同值）"),
    "neg_freq_30d": ("history_state", "交付日零点前 30 天负价比例"),
    "price_vol_h*": ("history_state", "同交付时段过去 N 天价格标准差"),
    "u_high_*": ("history_state", "同交付时段过去 W 天价格 95% 分位"),
    "local_time": ("calendar", ""),
    "delivery_hour": ("calendar", "本地交付小时"),
    "delivery_slot": ("calendar", "本地交付时段（自零点起分钟）"),
    "dow": ("calendar", ""), "month": ("calendar", ""), "local_date": ("calendar", ""),
    "iberian_cap": ("ex_ante", "伊比利亚气价上限实施期（ES）"),
    "load_fc_filled": ("meta", "该行负荷预测由更早的同时段预测填补"),
    "res_fc_filled": ("meta", "该行风光预测由更早的同时段预测填补"),
    "load_fc_donor_age_days": ("meta", "填补来源与本行相隔多少天"),
    "res_fc_donor_age_days": ("meta", "填补来源与本行相隔多少天"),
    "dst_dup": ("meta", "10 月回拨产生的重复本地时段；评估与同槽统计中剔除"),
    "zone_regime": ("meta", "价格价区（DE_AT_LU / DE_LU）"),
    "netpos_zone": ("meta", "净头寸价区，与价格同样切分"),
    "*_n_expected": ("meta", "该粗时段应有的子时段数"),
    "*_n_observed": ("meta", "该粗时段实际观测到的子时段数（取最差分量）"),
    "*_n_observed_best": ("meta", "该粗时段观测到的子时段数（取最好分量，仅供比对）"),
}


def role_of(col):
    """精确键 > 后缀规则 > 前缀规则。

    顺序很重要：res_fc_n_observed 既匹配前缀 res_fc_* 也匹配后缀 *_n_observed，
    若按字典顺序先命中前缀，质检列会被登记成 ex_ante，进而被特征白名单收进模型。
    """
    if col in COLUMN_ROLES:
        return COLUMN_ROLES[col]
    for key, val in COLUMN_ROLES.items():          # 后缀规则优先
        if key.startswith("*") and col.endswith(key[1:]):
            return val
    for key, val in COLUMN_ROLES.items():
        if key.endswith("*") and col.startswith(key[:-1]):
            return val
    return ("UNKNOWN", "未登记——请补充到 COLUMN_ROLES")


# --------------------------------------------------------------- QC
def expected_rows_per_day(panel, market, freq):
    """每个交付日应有的行数 = 该日零点到次日零点的实际时长 / 分辨率。

    必须按完整自然日日历构造，不能用「表中出现的下一个日期」——否则
    (a) 最后一日永远没有期望值，尾部截断查不出来；
    (b) 整日缺失时，前一日的期望会翻倍而缺失日本身根本不出现。
    夏令时日自然得到 23/25（或 92/100）。
    """
    obs = pd.to_datetime(pd.Series(sorted(set(panel["local_date"]))))
    days = pd.date_range(obs.iloc[0], obs.iloc[-1], freq="D")      # 完整自然日
    tz = TZ[market]
    starts = [pd.Timestamp(d).tz_localize(tz, nonexistent="shift_forward")
              for d in days]
    nxt = [pd.Timestamp(d + pd.Timedelta(days=1)).tz_localize(
        tz, nonexistent="shift_forward") for d in days]
    span = pd.Series([b - a for a, b in zip(starts, nxt)], index=days)
    return (span / pd.Timedelta(freq)).round()


def qc(panel, market, label, freq):
    idx = panel.index
    full = pd.date_range(idx[0], idx[-1], freq=freq, tz="UTC")
    rep = {
        "market": market, "table": label,
        "rows": len(panel), "expected_rows": len(full),
        "first_utc": idx[0].isoformat(), "last_utc": idx[-1].isoformat(),
        "first_local": panel["local_time"].iloc[0].isoformat(),
        "resolution": freq,
        "missing_timestamps": len(full.difference(idx)),
        "dst_dup_rows": int(panel["dst_dup"].sum()),
    }
    for f in ["load_fc_filled", "res_fc_filled"]:
        if f in panel.columns:
            rep[f"{f}_rows"] = int(panel[f].sum())
            age = panel[f.replace("_filled", "_donor_age_days")]
            rep[f"{f}_max_donor_age_days"] = (float(age.max())
                                              if age.notna().any() else 0.0)
    for c in ["price", "load_fc", "wind_fc_total", "solar_fc_total",
              "residual_load_fc", "netpos"]:
        if c in panel.columns:
            rep[f"na_{c}"] = int(panel[c].isna().sum())
    # 细 -> 粗聚合的容缺情况：有多少粗时段不是由全部子时段得到的
    for c in [c for c in panel.columns if c.endswith("_n_observed")]:
        base = c[: -len("_n_observed")]
        exp = panel[f"{base}_n_expected"]
        obs = panel[c]
        # 分开报：整段没有任何观测 vs 观测不全。前者和 na_* 是同一件事。
        rep[f"empty_agg_{base}"] = int((obs == 0).sum())
        rep[f"partial_agg_{base}"] = int(((obs > 0) & (obs < exp)).sum())
    if "price" in panel.columns:
        rep["neg_price_rows"] = int((panel["price"] < 0).sum())
        rep["zero_price_rows"] = int((panel["price"] == 0).sum())
        rep["neg_price_share"] = round(float((panel["price"] < 0).mean()), 5)
        rep["price_min"] = float(panel["price"].min())
        rep["price_max"] = float(panel["price"].max())

    # 交付日是否完整：按每日实际本地时长判断，首尾截断日单列
    exp_day = expected_rows_per_day(panel, market, freq)
    per_day = (panel.groupby("local_date").size()
               .rename_axis("d").rename("n"))
    per_day.index = pd.to_datetime(per_day.index)
    per_day = per_day.reindex(exp_day.index, fill_value=0)   # 整日缺失 -> 0 行
    bad = per_day.ne(exp_day)
    rep["missing_days"] = int((per_day == 0).sum())
    rep["truncated_first_day"] = int(bool(bad.iloc[0])) if len(bad) else 0
    rep["truncated_last_day"] = int(bool(bad.iloc[-1])) if len(bad) else 0
    inner = bad.iloc[1:-1] if len(bad) > 2 else bad.iloc[:0]
    rep["incomplete_days"] = int(inner.sum())
    rep["incomplete_days_list"] = ";".join(
        f"{d:%Y-%m-%d}({per_day[d]}/{int(exp_day[d])})"
        for d in inner.index[inner][:10])
    return rep


def missing_dates(panel, col):
    if col not in panel.columns:
        return pd.Series(dtype=int)
    na = panel[panel[col].isna()]
    if na.empty:
        return pd.Series(dtype=int)
    return na.groupby(na["local_date"]).size().sort_values(ascending=False)


def safe_to_csv(df, path, **kw):
    try:
        df.to_csv(path, **kw)
    except PermissionError:
        alt = path.replace(".csv", "_new.csv")
        df.to_csv(alt, **kw)
        print(f"  （{os.path.basename(path)} 被占用，已写到 {os.path.basename(alt)}）")


# --------------------------------------------------------------- 主流程
def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--markets", nargs="+", default=["DE", "ES"],
                    help="默认 DE ES；第三市场复现时只建该市场（v9.20），不重建 DE、ES")
    a = ap.parse_args(argv)
    default = sorted(a.markets) == ["DE", "ES"]
    suffix = "" if default else "_" + "_".join(a.markets)     # 不覆盖 DE、ES 的 QC 报告
    os.makedirs(PROC, exist_ok=True)
    os.makedirs(META, exist_ok=True)
    reports, roles = [], {}

    for market in a.markets:
        print(f"\n=== {market} ===")
        switch = mtu_switch_utc(market)
        frames = {}
        for skey, prefix in SERIES_PREFIX.items():
            raw = read_series(market, skey)
            if raw is None:
                print(f"  缺少 {skey}，跳过")
                continue
            t = tidy(raw, prefix)
            steps = daily_native_step(t.index, pd.Timedelta("1h")).value_counts()
            mix = ("  混合分辨率: " + ", ".join(f"{k}×{v}天" for k, v in steps.items())
                   if len(steps) > 1 else "")
            print(f"  {skey:18s} {len(t):>7} 行  原生步长 {native_step(t.index)}{mix}")
            frames[prefix] = t
        if not frames:
            raise SystemExit(f"{market} 没有任何原始数据")

        if "netpos" in frames:
            s = frames["netpos"]["netpos"]
            yr = s.groupby(s.index.year).mean().round(0).astype(int)
            print("  净头寸逐年均值 (MW，正=净出口)：" +
                  "  ".join(f"{y}:{v}" for y, v in yr.items()))

        for label, freq, lo, hi in [
            ("hourly", "1h", None, switch),
            ("quarterhourly", "15min", switch, None),
        ]:
            parts = []
            for prefix, df in frames.items():
                sub = df
                if lo is not None:
                    sub = sub[sub.index >= lo]
                if hi is not None:
                    sub = sub[sub.index < hi]
                if sub.empty:
                    continue
                aligned, cov = align(sub, freq, name=prefix)
                parts.append(aligned)
                if cov is not None and prefix in ("price", "load_fc", "res_fc"):
                    parts.append(cov)
            if not parts:
                continue

            panel = pd.concat(parts, axis=1, sort=True)
            if hi is not None:
                panel = panel[panel.index < hi]      # 上采样补尾时不越界
            panel.index.name = "timestamp_utc"
            for pre in KEEP_ZONE_FOR:
                if f"{pre}_zone" in panel.columns and pre == "price":
                    panel["zone_regime"] = panel.pop("price_zone")
            if TRIM_LEADING_NA_PRICE and "price" in panel.columns:
                first = panel["price"].first_valid_index()
                if first is not None and first > panel.index[0]:
                    print(f"     截掉开头价格缺失段：{panel.index[0]} .. {first}（不含）")
                    panel = panel[panel.index >= first]
            panel = add_features(panel, market, freq)

            path = os.path.join(PROC, f"{market}_{label}.parquet")
            panel.to_parquet(path)
            rep = qc(panel, market, label, freq)
            reports.append(rep)
            print(f"  -> {label:14s} {len(panel):>7} 行  "
                  f"本地起点 {rep['first_local'][:16]}  UTC 终点 {rep['last_utc'][:16]}")
            print(f"     价格缺失 {rep.get('na_price', 0)}  "
                  f"风/光合计缺失 {rep.get('na_wind_fc_total', '-')}/"
                  f"{rep.get('na_solar_fc_total', '-')}  "
                  f"负荷/风光填补 {rep.get('load_fc_filled_rows', '-')}/"
                  f"{rep.get('res_fc_filled_rows', '-')}  "
                  f"不完整交付日 {rep['incomplete_days']}"
                  f"（首/尾日截断 {rep['truncated_first_day']}/{rep['truncated_last_day']}）")
            if rep.get("neg_price_rows") is not None:
                print(f"     负价 {rep['neg_price_rows']} 行 = {rep['neg_price_share']:.3%}"
                      f"（全表口径）  零价 {rep['zero_price_rows']} 行")
            partial = {k: v for k, v in rep.items()
                       if k.startswith("partial_agg_") and v}
            if partial:
                print(f"     子时段不完整的聚合: {partial}")
            if rep["incomplete_days_list"]:
                print(f"     不完整交付日示例: {rep['incomplete_days_list']}")

            for col in ["price", "residual_load_fc"]:
                gaps = missing_dates(panel, col)
                if len(gaps):
                    print(f"     {col} 缺失最多的日期：")
                    for d, n in gaps.head(5).items():
                        print(f"       {d}  {n} 个时间步")

            for c in panel.columns:
                roles.setdefault(c, role_of(c))

    safe_to_csv(pd.DataFrame(reports), os.path.join(META, f"qc_report{suffix}.csv"),
                index=False, encoding="utf-8-sig")
    role_df = pd.DataFrame([(c, r, n) for c, (r, n) in roles.items()],
                           columns=["column", "role", "note"])
    safe_to_csv(role_df, os.path.join(META, f"column_roles{suffix}.csv"),
                index=False, encoding="utf-8-sig")
    unknown = role_df.loc[role_df["role"] == "UNKNOWN", "column"].tolist()
    if unknown:
        print(f"\n!! 以下列未登记用途：{unknown}")
    print(f"\nQC 报告:  {os.path.join(META, f'qc_report{suffix}.csv')}")
    print(f"列用途表: {os.path.join(META, f'column_roles{suffix}.csv')}")


if __name__ == "__main__":
    main()
