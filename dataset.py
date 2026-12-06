"""
dataset.py — 实验1 样本构造器
================================
把 data/processed/{market}_hourly.parquet 变成「围绕预测时点组织」的样本。
后面的 LEAR-QRA、TFT、校准器、扩展章节全部从这里取数，不再各写一套选列逻辑。

核心约束（不是「所有输入的交付时间 < 预测时刻」，而是版本可得性）：

    输入所用版本的可得时点 ≤ 本次模拟的预测时点

预测时点 origin = 交付日 D 的前一日 12:00 本地时间（SDAC 日前闸门；
DE 与 ES 的本地时间都等于 CET/CEST，两地同一时刻）。据此：

  * price 与 history_state：可得到「本地 D 日零点之前」。
    D−1 的价格在 D−2 约 12:45 公布，因此 D−1 全天价格在 origin 时已知；
    D 日价格未知。history_state（7 日波动、u_high 等）按建表口径只用零点前价格。
  * ex_ante：可得到「本地 D+1 日零点之前」，即包含整个交付日 D。
  * ex_post（load_act / netpos / netpos_import）：永不可用。
  * meta：默认不进模型。zone_regime 与 iberian_cap 例外，必须显式列入
    EXTRA_FEATURES 才会进入——不靠角色自动带入。

两条信息集分支（方案 7.3）：
  snapshot      —— 主分析。使用交付日 D 的日前风光预测。
                   注意 14.1(d) 的发布时限是 D−1 18:00，晚于 12:00 闸门，
                   所以这是一个已披露的假设，不是已验证的事实。
  conservative  —— 保守对照。把风光预测整体滞后一个交付日，并重算
                   风光合计、残余负荷、渗透率、爬坡以及依赖它们的分组变量。
                   不能只替换两列而继续用目标日风光算出的「事前分组」。

夏令时：连续历史用 UTC 真实时间轴（保留 10 月重复时段，它是真实交易过的）；
交付日目标与同槽特征用本地日历的 24 槽布局，春季不存在的小时置无效掩码，
10 月重复时段按冻结规则只取第一次出现。两者规则不同是有意的。

用法
    from dataset import load_panel, SampleSpec, build_samples, retrain_schedule
    panel = load_panel("DE", info_set="snapshot")
    spec = SampleSpec.from_panel(panel)
    samples = build_samples(panel, spec, "2020-01-01", "2020-12-31")
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
PROC = os.path.join(ROOT, "data", "processed")
META = os.path.join(ROOT, "data", "meta")
SPLITS = os.path.join(ROOT, "data", "splits")

TZ = {"DE": "Europe/Berlin", "ES": "Europe/Madrid",
      "FR": "Europe/Paris", "BE": "Europe/Brussels"}          # FR / BE：v9.20 R87
GATE_HOUR = 12            # 日前闸门：D−1 日 12:00 本地时间
SLOTS_PER_DAY = 24
DEFAULT_HISTORY_HOURS = 168

# 按角色决定「可得到哪一天的零点」。
#   0 = 交付日 D 零点之前（只含 D 之前的信息）
#   1 = 交付日 D+1 零点之前（含整个交付日 D）
AVAILABLE_THROUGH_DAY_OFFSET = {
    "target": 0,           # 价格作为历史输入时只能用到 D 零点前
    "history_state": 1,    # 按建表口径它本身只用零点前价格，整天取值已知
    "ex_ante": 1,
    "calendar": 1,
}
BANNED_ROLES = {"ex_post"}
# 留在面板里供分组 / 敏感性分析使用，但不作为模型输入（方案 3.1 只列 90 天阈值）。
# u_high_365d 的 min_periods=182，若作输入会让初始训练期前约 96 天全部无效。
NOT_MODEL_INPUTS = {"u_high_365d"}

# meta 列默认不进模型。这两个是事前已知的制度变量，方案要求纳入，必须显式写出。
EXTRA_FEATURES = ("zone_regime", "iberian_cap")

# 日历列里哪些是连接键 / 槽索引，不作为数值输入喂给模型。
# delivery_hour 是 24 槽布局的下标本身（LEAR 按小时分别建模，TFT 用位置编码），
# 直接当成一个数值特征会让模型以为小时之间有线性大小关系。
CALENDAR_NOT_FEATURES = {"local_time", "local_date", "delivery_slot", "delivery_hour"}

# 类别 / 周期型列必须显式编码，不能以裸整数或字符串进入模型。
# 各市场的价区取值固定写死，保证训练与评价的列集合一致——
# 不能用 get_dummies 现场推断，否则某个窗口里只出现一个价区时列会少一根。
ZONE_LEVELS = {"DE": ["DE_AT_LU", "DE_LU"], "ES": ["ES"], "FR": ["FR"], "BE": ["BE"]}


def encode_categoricals(panel, market):
    """把 zone_regime / dow / month 转成模型可用的数值列，并登记来源。"""
    out = panel.copy()
    src = dict(out.attrs.get("encoded_from", {}))
    if "zone_regime" in out.columns:
        for lv in ZONE_LEVELS.get(market, []):
            name = f"zone_regime__{lv}"
            out[name] = (out["zone_regime"].astype(str) == lv).astype(float)
            src[name] = "zone_regime"
    if "dow" in out.columns:
        for d in range(7):
            name = f"dow__{d}"
            out[name] = (out["dow"].astype(int) == d).astype(float)
            src[name] = "dow"
    if "month" in out.columns:
        ang = 2 * np.pi * (out["month"].astype(float) - 1) / 12.0
        out["month_sin"], out["month_cos"] = np.sin(ang), np.cos(ang)
        src["month_sin"] = src["month_cos"] = "month"
    out.attrs["encoded_from"] = src
    return out


# 原始列被编码之后就不再直接入模
ENCODED_AWAY = {"zone_regime", "dow", "month"}

# 保守信息集要重算的派生列（只换风光两列是不够的）
RES_DERIVED = ["wind_fc_total", "solar_fc_total", "residual_load_fc",
               "res_share_fc", "rl_ramp_abs"]


# --------------------------------------------------------------- 工具
def _local_date_index(panel):
    return pd.DatetimeIndex(pd.to_datetime(panel["local_date"]))


def origin_of(target_date, market):
    """交付日 D 对应的模拟预测时点：D−1 日 12:00 本地时间。"""
    d = pd.Timestamp(target_date).normalize() - pd.Timedelta(days=1)
    return (d + pd.Timedelta(hours=GATE_HOUR)).tz_localize(
        TZ[market], nonexistent="shift_forward", ambiguous=True)


def day_start_utc(target_date, market, offset_days=0):
    d = pd.Timestamp(target_date).normalize() + pd.Timedelta(days=offset_days)
    return d.tz_localize(TZ[market], nonexistent="shift_forward",
                         ambiguous=True).tz_convert("UTC")


def _hash_obj(obj):
    return hashlib.sha256(
        json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str).encode()
    ).hexdigest()[:16]


# --------------------------------------------------------------- 列角色
def load_roles(path=None):
    path = path or os.path.join(META, "column_roles.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"找不到 {path}；请先跑 build_panel.py 生成列用途表。"
            f"样本构造器不允许在没有角色登记的情况下选列。")
    r = pd.read_csv(path).set_index("column")["role"]
    unknown = r[r == "UNKNOWN"].index.tolist()
    if unknown:
        raise ValueError(f"列用途表里有未登记的列 {unknown}，请先补 COLUMN_ROLES")
    return r.to_dict()


@dataclass
class SampleSpec:
    """冻结的选列方案。训练与评价必须共用同一个实例，不许各写一套。"""
    market: str
    future_names: list          # 交付日 D 的每槽特征
    history_names: list         # 连续历史输入（UTC 时间轴）
    roles: dict
    history_hours: int = DEFAULT_HISTORY_HOURS
    extra_features: tuple = EXTRA_FEATURES
    info_set: str = "snapshot"
    encoded_from: dict = field(default_factory=dict)   # 编码列 -> 来源列

    @classmethod
    def from_panel(cls, panel, roles=None, history_hours=DEFAULT_HISTORY_HOURS,
                   extra_features=EXTRA_FEATURES, info_set="snapshot",
                   history_names=("price",)):
        roles = roles or load_roles()
        market = str(panel.attrs.get("market", ""))
        enc_src = panel.attrs.get("encoded_from", {})

        def role_of_col(c):
            return roles.get(c) or roles.get(enc_src.get(c, ""), "UNKNOWN")

        cols = [c for c in panel.columns if c in roles or c in enc_src]
        future = []
        for c in cols:
            if c in ENCODED_AWAY:
                continue                       # 已被编码成别的列
            if c in NOT_MODEL_INPUTS:
                continue
            role = role_of_col(c)
            if role in BANNED_ROLES or role == "target":
                continue
            if role == "meta":
                continue                       # meta 只能靠 extra_features 显式纳入
            if role == "calendar" and c in CALENDAR_NOT_FEATURES:
                continue
            if role in AVAILABLE_THROUGH_DAY_OFFSET:
                future.append(c)
        # extra_features 里若是已被编码的原始列（如 zone_regime），
        # 纳入的是它的编码派生列，而不是字符串原列。
        for c in extra_features:
            if c in ENCODED_AWAY:
                derived = [k for k, v in enc_src.items() if v == c]
                if not derived:
                    raise ValueError(f"{c} 被列为 extra_features，但面板里没有它的编码列；"
                                     f"请确认 load_panel 已调用 encode_categoricals")
                future.extend(d for d in derived if d not in future)
            elif c in panel.columns and c not in future:
                future.append(c)

        roles = dict(roles)
        for k, v in enc_src.items():
            roles.setdefault(k, roles.get(v, "UNKNOWN"))
        spec = cls(market=market, future_names=sorted(future),
                   history_names=list(history_names), roles=roles,
                   history_hours=history_hours, extra_features=tuple(extra_features),
                   info_set=info_set, encoded_from=dict(enc_src))
        spec.assert_no_leak(panel)
        return spec

    # -------- 断言写在构造器内部，训练与测试共用，不在测试里另写一套 --------
    def assert_no_leak(self, panel):
        for c in self.future_names + self.history_names:
            if c not in panel.columns:
                raise ValueError(f"{c} 不在面板中")
            role = self.roles.get(c, "UNKNOWN")
            if role in BANNED_ROLES:
                raise ValueError(f"事后量 {c}（{role}）不得作为输入")
            if role == "UNKNOWN":
                raise ValueError(f"{c} 未登记用途，不得作为输入")
            src = self.encoded_from.get(c, c)
            if role == "meta" and src not in self.extra_features:
                raise ValueError(f"质检/元数据列 {c} 不得作为输入"
                                 f"（如确需纳入，把来源列 {src} 加进 extra_features "
                                 f"并写明理由）")
        for c in self.future_names:
            if c in CALENDAR_NOT_FEATURES:
                raise ValueError(f"{c} 是连接键，不得作为数值输入")

    @property
    def feature_schema_hash(self):
        return _hash_obj({"future": self.future_names,
                          "history": self.history_names,
                          "history_hours": self.history_hours,
                          "info_set": self.info_set})


# --------------------------------------------------------------- 面板
def apply_conservative_res_fc(panel, market):
    """保守信息集：风光预测整体滞后一个交付日，并重算全部派生量。

    只替换 res_fc_* 两列而继续用目标日风光算出的残余负荷、爬坡与分组，
    等于没有做这个对照。这里按同交付时段取上一次出现的预测，然后重算。
    """
    out = panel.copy()
    loc = out.index.tz_convert(TZ[market])
    slot_key = pd.Series(loc.hour * 60 + loc.minute, index=out.index)
    slot_key = slot_key.where(~out["dst_dup"].astype(bool))

    res_cols = [c for c in out.columns if c.startswith("res_fc_")
                and not c.endswith(("_filled", "_donor_age_days",
                                    "_n_expected", "_n_observed",
                                    "_n_observed_best"))]
    for c in res_cols:
        out[c] = out[c].groupby(slot_key).transform(lambda s: s.shift(1))

    wind = [c for c in res_cols if c.startswith("res_fc_wind")]
    solar = [c for c in res_cols if c.startswith("res_fc_solar")]
    if wind and solar and "load_fc" in out.columns:
        out["wind_fc_total"] = out[wind].sum(axis=1, skipna=False)
        out["solar_fc_total"] = out[solar].sum(axis=1, skipna=False)
        out["residual_load_fc"] = (out["load_fc"] - out["wind_fc_total"]
                                   - out["solar_fc_total"])
        out["res_share_fc"] = ((out["wind_fc_total"] + out["solar_fc_total"])
                               / out["load_fc"].replace(0, np.nan))
        # 不要用 pd.infer_freq 的结果直接构造 Timedelta：它返回的是 "h" 这种
        # 不带数字的别名，pd.Timedelta("h") 会抛 "unit abbreviation w/o a number"。
        d = out.index.to_series().diff()
        step = d.mode().iloc[0] if len(d.mode()) else pd.Timedelta("1h")
        step_ok = (d == step).values
        out["rl_ramp_abs"] = out["residual_load_fc"].diff().abs().where(step_ok)
    out.attrs["info_set"] = "conservative"
    return out


def load_panel(market, info_set="snapshot", path=None, drop_dst_dup=False):
    """读小时表。

    默认 **不** 剔除 dst_dup：连续历史需要真实的 UTC 时间轴。
    交付日的 24 槽布局会单独处理重复时段（只取第一次出现）。
    """
    if info_set not in {"snapshot", "conservative"}:
        raise ValueError("info_set 只能是 snapshot 或 conservative")
    path = path or os.path.join(PROC, f"{market}_hourly.parquet")
    panel = pd.read_parquet(path)
    panel = panel.sort_index()
    panel.attrs["market"] = market
    panel.attrs["info_set"] = info_set
    panel.attrs["source"] = os.path.relpath(path, ROOT)
    if info_set == "conservative":
        panel = apply_conservative_res_fc(panel, market)
        panel.attrs["market"] = market
    panel = encode_categoricals(panel, market)
    panel.attrs["market"], panel.attrs["info_set"] = market, info_set
    if drop_dst_dup:
        panel = panel[~panel["dst_dup"].astype(bool)]
    return panel


# --------------------------------------------------------------- 样本
@dataclass
class Sample:
    market: str
    target_date: date
    origin: pd.Timestamp                  # 模拟预测时点（本地时间）
    y: np.ndarray                         # (24,) €/MWh，无效槽为 nan
    valid: np.ndarray                     # (24,) bool
    x_future: np.ndarray                  # (24, F)
    x_history: np.ndarray                 # (H, Hn)
    history_end_utc: pd.Timestamp         # 历史最后一个时刻（不含）
    phase: str = "unknown"
    meta: dict = field(default_factory=dict)


def _day_block(panel, market, target_date):
    """交付日 D 的 24 槽视图：按本地小时对齐，重复时段只取第一次。

    用面板自带的 local_date 做匹配。不要拿 tz-aware 的 normalize() 去和
    naive 的 Timestamp 比较——pandas 会静默返回全 False，样本会一个都不剩
    而且不报错。
    """
    want = pd.Timestamp(target_date).normalize()
    same_day = (_local_date_index(panel) == want)
    sub = panel[same_day]
    if len(sub) == 0:
        return None, None
    sub_loc = pd.DatetimeIndex(sub.index.tz_convert(TZ[market]))
    keep = ~sub["dst_dup"].astype(bool).to_numpy()      # 10 月重复时段取第一次
    sub, hours = sub[keep], sub_loc.hour.to_numpy()[keep]
    # 剔重之后每个本地小时至多一行。写成断言而不是靠下面「先到先得」兜底——
    # 否则剔重这一步就不承重，删掉它也不会有任何可观测的后果。
    if len(set(hours.tolist())) != len(hours):
        dup = sorted({h for h in hours.tolist() if list(hours).count(h) > 1})
        raise ValueError(f"{pd.Timestamp(target_date).date()} 剔除 dst_dup 后仍有"
                         f"重复的本地小时 {dup}：交付日的 24 槽布局无法确定取哪一行")
    order = np.full(SLOTS_PER_DAY, -1, dtype=int)
    order[hours] = np.arange(len(hours))
    return sub, order


def build_sample(panel, spec, target_date, phase="unknown"):
    """构造一个交付日的样本。信息不足时返回 None。"""
    market = spec.market
    target_date = pd.Timestamp(target_date).normalize()
    origin = origin_of(target_date, market)

    sub, order = _day_block(panel, market, target_date)
    if sub is None:
        return None

    y = np.full(SLOTS_PER_DAY, np.nan)
    xf = np.full((SLOTS_PER_DAY, len(spec.future_names)), np.nan)
    bad = [c for c in spec.future_names
           if not pd.api.types.is_numeric_dtype(sub[c])]
    if bad:
        raise TypeError(f"特征列 {bad} 不是数值型——类别列必须先经 encode_categoricals "
                        f"编码，不能以字符串或裸整数进入模型")
    fut = sub[spec.future_names].to_numpy(dtype=float)
    price = sub["price"].to_numpy(dtype=float)
    for h in range(SLOTS_PER_DAY):
        i = order[h]
        if i < 0:                      # 春季前拨：该本地小时不存在
            continue
        y[h] = price[i]
        xf[h] = fut[i]

    valid = np.isfinite(y) & np.isfinite(xf).all(axis=1)

    # 连续历史：UTC 真实时间轴，严格截到交付日本地零点之前
    hist_end = day_start_utc(target_date, market, 0)
    hist = panel.loc[panel.index < hist_end, spec.history_names]
    hist = hist.iloc[-spec.history_hours:]
    if len(hist) < spec.history_hours:
        return None
    xh = hist.to_numpy(dtype=float)
    if not np.isfinite(xh).all():
        return None

    zone = sub["zone_regime"].iloc[0] if "zone_regime" in sub.columns else None
    return Sample(
        market=market, target_date=target_date.date(), origin=origin,
        y=y, valid=valid, x_future=xf, x_history=xh,
        history_end_utc=hist_end, phase=phase,
        meta={"zone_regime": zone, "info_set": spec.info_set,
              "n_valid": int(valid.sum()),
              "feature_schema_hash": spec.feature_schema_hash},
    )


def build_samples(panel, spec, start, end, phases=None, verbose=True):
    """按本地交付日逐日构造。start / end 均为本地交付日，左闭右闭。"""
    days = pd.date_range(pd.Timestamp(start).normalize(),
                         pd.Timestamp(end).normalize(), freq="D")
    out, skipped = [], []
    for d in days:
        ph = phases.get(d.date(), "unknown") if phases else "unknown"
        s = build_sample(panel, spec, d, phase=ph)
        (out.append(s) if s is not None else skipped.append(d.date()))
    if verbose:
        print(f"  样本 {len(out)} 个（{start} .. {end}），跳过 {len(skipped)} 天"
              + (f"，首个：{skipped[0]}" if skipped else ""))
        n_slot = sum(int(s.valid.sum()) for s in out)
        print(f"  有效交付时段 {n_slot}（理论上限 {len(out) * SLOTS_PER_DAY}）")
    return out


def phase_map(market, panel):
    """本地交付日 -> 阶段名。读 periods.yaml，不在脚本里重复硬编码时段。"""
    try:
        from periods import load_periods, assign_phase
    except Exception as e:                                  # noqa: BLE001
        print(f"  （未能读取 periods.py：{e}；阶段标签一律为 unknown）")
        return {}
    P = load_periods()
    days = pd.DatetimeIndex(sorted(set(_local_date_index(panel))))
    labels = assign_phase(days, P)
    return {d.date(): str(l) for d, l in zip(days, labels)}


# --------------------------------------------------------------- 在线协议
@dataclass
class RetrainWindow:
    deploy_month: pd.Timestamp        # 该模型负责预测的月份（本地交付日）
    fit_start: pd.Timestamp
    fit_end: pd.Timestamp             # 含，早停验证集之前
    valid_start: pd.Timestamp
    valid_end: pd.Timestamp           # 含 = train_label_cutoff
    deploy_start: pd.Timestamp
    deploy_end: pd.Timestamp          # 含
    train_label_cutoff: pd.Timestamp
    ready_before: pd.Timestamp        # 必须在此刻之前训练完（首个交付日的 origin）

    @property
    def model_version(self):
        return f"{self.deploy_month:%Y%m}"


def retrain_schedule(market, first_deploy_month, last_deploy_month,
                     train_start, early_stop_months=3):
    """月度重训窗口：扩展窗口，训练窗口最后 3 个月作早停验证集。

    标签截止 = 上月最后一天。用于预测某月首个交付日的模型，必须在该交付日的
    origin（即上月最后一天 12:00 本地）之前准备好——不能等目标日到了再补算。
    """
    months = pd.date_range(pd.Timestamp(first_deploy_month).normalize().replace(day=1),
                           pd.Timestamp(last_deploy_month).normalize().replace(day=1),
                           freq="MS")
    train_start = pd.Timestamp(train_start).normalize()
    out = []
    for m in months:
        cutoff = m - pd.Timedelta(days=1)                   # 上月最后一天
        valid_start = (m - pd.DateOffset(months=early_stop_months)).normalize()
        if valid_start <= train_start:
            raise ValueError(f"{m:%Y-%m} 的训练窗口不足以切出 {early_stop_months} "
                             f"个月的早停验证集（train_start={train_start.date()}）")
        deploy_end = (m + pd.DateOffset(months=1) - pd.Timedelta(days=1)).normalize()
        out.append(RetrainWindow(
            deploy_month=m,
            fit_start=train_start, fit_end=valid_start - pd.Timedelta(days=1),
            valid_start=valid_start, valid_end=cutoff,
            deploy_start=m, deploy_end=deploy_end,
            train_label_cutoff=cutoff,
            ready_before=origin_of(m, market),
        ))
    return out


# --------------------------------------------------------------- 价格变换
@dataclass
class PriceTransform:
    """方差稳定变换 asinh((y − median) / MAD)。

    参数只在训练窗口内拟合，每次重训各存一份；评价前必须逆变换回 €/MWh。
    不得先用整个窗口或整个测试期算缩放参数再切训练与验证。
    """
    median: float
    mad: float

    @classmethod
    def fit(cls, y):
        y = np.asarray(y, dtype=float)
        y = y[np.isfinite(y)]
        if y.size == 0:
            raise ValueError("拟合价格变换时没有有效样本")
        med = float(np.median(y))
        mad = float(np.median(np.abs(y - med)))
        # MAD 为 0 时（长期定价完全相同）退回标准差，再退回 1
        if mad <= 0:
            mad = float(np.std(y)) or 1.0
        return cls(median=med, mad=mad)

    def forward(self, y):
        return np.arcsinh((np.asarray(y, dtype=float) - self.median) / self.mad)

    def inverse(self, z):
        return np.sinh(np.asarray(z, dtype=float)) * self.mad + self.median

    def to_dict(self):
        return {"median": self.median, "mad": self.mad}


# --------------------------------------------------------------- LEAR 视图
def to_design_matrix(samples, spec, hour):
    """把样本摊平成某个交付小时的设计矩阵，供 LEAR 这类逐小时线性模型使用。

    行 = 交付日，列 = 该小时的目标日特征 + 全部历史小时。
    只保留该小时有效的交付日；同时返回日期索引，便于与缓存对齐。
    """
    rows, ys, dates = [], [], []
    names = ([f"f::{n}" for n in spec.future_names]
             + [f"h::{n}::t-{spec.history_hours - i}"
                for i in range(spec.history_hours) for n in spec.history_names])
    for s in samples:
        if not s.valid[hour]:
            continue
        rows.append(np.concatenate([s.x_future[hour], s.x_history.ravel()]))
        ys.append(s.y[hour])
        dates.append(s.target_date)
    if not rows:
        return (np.empty((0, len(names))), np.empty(0),
                pd.DatetimeIndex([]), names)
    return (np.vstack(rows), np.asarray(ys), pd.DatetimeIndex(dates), names)


# --------------------------------------------------------------- 自检
def describe(spec):
    print(f"市场 {spec.market}   信息集 {spec.info_set}   "
          f"schema {spec.feature_schema_hash}")
    print(f"  目标日特征 {len(spec.future_names)} 列：{spec.future_names}")
    print(f"  连续历史 {spec.history_names} × {spec.history_hours} 小时")
    banned = [c for c, r in spec.roles.items() if r in BANNED_ROLES]
    print(f"  已排除的事后量：{banned}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", default="DE")
    ap.add_argument("--info-set", default="snapshot",
                    choices=["snapshot", "conservative"])
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--end", default="2020-12-31")
    a = ap.parse_args()

    panel = load_panel(a.market, info_set=a.info_set)
    spec = SampleSpec.from_panel(panel, info_set=a.info_set)
    describe(spec)
    ph = phase_map(a.market, panel)
    samples = build_samples(panel, spec, a.start, a.end, phases=ph)
    if samples:
        s = samples[0]
        print(f"\n首个样本 {s.target_date}  origin={s.origin}  "
              f"阶段={s.phase}  有效槽={int(s.valid.sum())}")
        print(f"  x_future {s.x_future.shape}  x_history {s.x_history.shape}  "
              f"历史截止 {s.history_end_utc}")
    print("\n重训窗口（前 3 个）：")
    for w in retrain_schedule(a.market, "2020-01-01", "2020-03-01",
                              train_start="2015-04-01")[:3]:
        print(f"  {w.model_version}: 拟合 {w.fit_start.date()}..{w.fit_end.date()}  "
              f"早停 {w.valid_start.date()}..{w.valid_end.date()}  "
              f"部署 {w.deploy_start.date()}..{w.deploy_end.date()}  "
              f"须就绪于 {w.ready_before}")
