"""
lear.py — LEAR（Lago 等 2021）与 QRA（Nowotarski & Weron 2015）
==================================================================
LEAR 的特征布局、asinh-中位数变换、LassoLarsIC 选 λ 再用 Lasso 重估，全部照搬
epftoolbox（commit 47d6e06）的 LEAR 类，逐列顺序一致，以便在它的标准数据集上
逐预测对比（见 tests/repro_epftoolbox.py）。与 epftoolbox 的差别只有三处，都是
它在我们的数据上会出错或无法运行的地方：

  1. 夏令时。epftoolbox 的数据集是无夏令时的 24 点/日；我们按本地交付日取 24 槽，
     春季前拨日本地 02:00 不存在。该槽作为**目标**保持缺失（不训练、不预测、不评价）；
     作为**滞后输入**时用同日 01:00 与 03:00 的均值占位——只填输入，不填目标，
     占位值只用该日自己的数据，不引入任何更晚的信息。
     10 月重复的 02:00 与 dataset.py 相同，只取第一次出现。
  2. 噪声方差。sklearn ≥ 1.1 的 LassoLarsIC 在样本数 ≤ 特征数 + 1 时直接报错
     （56 / 84 天窗口只有 49 / 77 行，特征 247 列），epftoolbox 在新版 sklearn 上
     根本跑不了这两个窗口。默认 noise="auto"：能跑的窗口（1092 / 1456）与官方
     代码逐位相同；跑不了的窗口显式传 noise_variance = var(y)，这是 sklearn ≤ 1.0
     的 AIC 分母（旧版 normalize=True 的行为无法复原，所以不与论文数字逐位比）。
     "sklearn" = 纯官方行为（短窗口会报错），"var_y" = 所有窗口都用 var(y)。
  3. 严格性。训练窗口里出现任何非预期的 NaN 直接报错，不静默丢行；
     窗口越过训练起点（方案 7.2：2015-04-01）也报错，不静默截短。

版本可得性：交付日 D 的预测只用
    X 的第 D 行（D−1/D−2/D−3/D−7 的价格，D/D−1/D−7 的负荷与风光预测，星期哑变量）
    Y 的 D−1 及之前各行
D−1 的价格在 D−2 约 12:45 公布，早于 D 的闸门（D−1 12:00），所以 D−1 可作标签。
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LassoLarsIC, QuantileRegressor

import dataset as DS

PRICE_LAGS = (1, 2, 3, 7)
EXOG_LAGS = (1, 7)
N_DUMMIES = 7
WINDOWS = (56, 84, 1092, 1456)                 # Lago 等 (2021) 的四窗口集成
EXOG_COLS = ("load_fc", "res_fc_total")        # 与 epftoolbox DE 数据集同口径
QUANTILES = (0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975)
QRA_WINDOW = 182
TRAIN_START = pd.Timestamp("2015-04-01")       # 方案 7.2：初始训练起点
SPRING_HOUR = 2                                # DE、ES 均在本地 02:00 前拨
_MAD_C = norm.ppf(0.75)                        # 与 statsmodels.robust.mad 相同


# ================================================================ 数据视图
def _local_dates(panel):
    return pd.to_datetime(panel["local_date"].astype(str)).to_numpy()


def daily_wide(panel, market, col):
    """(交付日 × 24 本地小时) 宽表。10 月重复时段取第一次；春季缺失小时为 NaN。

    pivot 遇到重复键会抛错——这正是我们要的：剔除 dst_dup 后同一本地小时仍有
    两行，说明布局无法确定，必须停下来。
    """
    p = panel[~panel["dst_dup"].astype(bool)]
    loc = pd.DatetimeIndex(p.index.tz_convert(DS.TZ[market]))
    df = pd.DataFrame({"d": _local_dates(p), "h": loc.hour,
                       "v": p[col].to_numpy(dtype=float)})
    w = df.pivot(index="d", columns="h", values="v")
    days = pd.date_range(w.index.min(), w.index.max(), freq="D")
    return w.reindex(index=days, columns=range(24))


def calendar_slots(days, market):
    """按日历判断每个 (交付日, 小时) 槽是否存在。不读任何数据列。"""
    days = pd.DatetimeIndex(days)
    tz = DS.TZ[market]
    d0 = days.tz_localize(tz)
    d1 = (days + pd.Timedelta(days=1)).tz_localize(tz)
    n_hours = np.asarray((d1 - d0) / pd.Timedelta(hours=1)).round().astype(int)
    spring = n_hours == 23
    exists = np.ones((len(days), 24), dtype=bool)
    exists[spring, SPRING_HOUR] = False
    return exists, spring


def fill_spring_inputs(a, spring):
    """只用于输入：春季不存在的 02:00 用同日 01:00 与 03:00 的均值占位。"""
    a = np.array(a, dtype=float, copy=True)
    r = np.where(spring & np.isnan(a[:, SPRING_HOUR]))[0]
    a[r, SPRING_HOUR] = 0.5 * (a[r, SPRING_HOUR - 1] + a[r, SPRING_HOUR + 1])
    return a


def build_features(price, exogs, dow):
    """epftoolbox LEAR 的特征矩阵，列顺序与 LEAR._build_and_split_XYs 完全一致。

    price、exogs[k] 为 (n_days, 24)，按**连续日历日**排列；dow 为 0=周一。
    第 i 行只含：第 i−1,i−2,i−3,i−7 行的价格；第 i−1,i−7,i 行的外生量；星期哑变量。
    """
    price = np.asarray(price, dtype=float)
    exogs = [np.asarray(e, dtype=float) for e in exogs]

    def lag(a, k):
        out = np.full_like(a, np.nan)
        out[k:] = a[:-k]
        return out

    P = {k: lag(price, k) for k in PRICE_LAGS}
    E = [{k: lag(e, k) for k in EXOG_LAGS} for e in exogs]
    cols, names = [], []
    for h in range(24):
        for k in PRICE_LAGS:
            cols.append(P[k][:, h]); names.append(f"price_d-{k}_h{h}")
    for h in range(24):
        for k in EXOG_LAGS:
            for j, e in enumerate(E):
                cols.append(e[k][:, h]); names.append(f"exog{j+1}_d-{k}_h{h}")
        for j, e in enumerate(exogs):
            cols.append(e[:, h]); names.append(f"exog{j+1}_d_h{h}")
    for d in range(N_DUMMIES):
        cols.append((np.asarray(dow) == d).astype(float)); names.append(f"dow{d}")
    return np.column_stack(cols), names


@dataclass
class LEARData:
    market: str
    days: pd.DatetimeIndex     # 连续的本地交付日
    X: np.ndarray              # (n, 96 + 72K + 7)
    Y: np.ndarray              # (n, 24) €/MWh，春季不存在的槽为 NaN（不插值）
    exists: np.ndarray         # (n, 24) 日历上该槽是否存在
    feature_names: list
    exog_cols: tuple

    def index_of(self, day):
        day = pd.Timestamp(day).normalize()
        i = self.days.get_indexer([day])[0]
        if i < 0:
            raise KeyError(f"{day.date()} 不在数据范围 {self.days[0].date()}..{self.days[-1].date()}")
        return int(i)


def lear_inputs(panel, market, exog_cols=EXOG_COLS):
    price_w = daily_wide(panel, market, "price")
    days = price_w.index
    exogs = []
    for c in exog_cols:
        if c == "res_fc_total":
            w = (daily_wide(panel, market, "wind_fc_total")
                 + daily_wide(panel, market, "solar_fc_total"))
        else:
            w = daily_wide(panel, market, c)
        exogs.append(w.reindex(days).to_numpy(dtype=float))
    exists, spring = calendar_slots(days, market)
    price_in = fill_spring_inputs(price_w.to_numpy(dtype=float), spring)
    exogs_in = [fill_spring_inputs(e, spring) for e in exogs]
    X, names = build_features(price_in, exogs_in, days.dayofweek.to_numpy())
    Y = np.array(price_w.to_numpy(dtype=float), copy=True)   # pandas 3 返回只读视图
    Y[~exists] = np.nan
    return LEARData(market, days, X, Y, exists, names, tuple(exog_cols))


# ================================================================ 模型
class Invariant:
    """epftoolbox 的 'Invariant' 缩放：asinh((x − median) / MAD)，MAD 按正态归一。

    与 statsmodels.robust.mad 相同（除以 Φ⁻¹(0.75)），但容忍 NaN（春季目标槽）。
    MAD 为 0 的常数列 epftoolbox 会除零得到 inf；这里退回 1 并记录。
    """

    def fit(self, a):
        a = np.asarray(a, dtype=float)
        self.med = np.nanmedian(a, axis=0)
        self.mad = np.nanmedian(np.abs(a - self.med), axis=0) / _MAD_C
        self.const = ~(self.mad > 0)
        self.mad = np.where(self.const, 1.0, self.mad)
        return self

    def transform(self, a):
        return np.arcsinh((np.asarray(a, dtype=float) - self.med) / self.mad)

    def inverse(self, z):
        return np.sinh(np.asarray(z, dtype=float)) * self.mad + self.med


class LEARModel:
    def __init__(self, noise="auto"):
        if noise not in {"auto", "var_y", "sklearn"}:
            raise ValueError("noise 只能是 auto、var_y 或 sklearn")
        self.noise = noise

    def fit(self, X, Y):
        X = np.array(X, dtype=float, copy=True)
        self.sy = Invariant().fit(Y)
        Ys = self.sy.transform(Y)
        self.sx = Invariant().fit(X[:, :-N_DUMMIES])
        X[:, :-N_DUMMIES] = self.sx.transform(X[:, :-N_DUMMIES])
        self.models, self.alphas = [], []
        for h in range(Y.shape[1]):
            ok = np.isfinite(Ys[:, h])
            y = Ys[ok, h]
            short = len(y) <= X.shape[1] + 1          # sklearn 在此情形拒绝估计噪声方差
            use_var = self.noise == "var_y" or (self.noise == "auto" and short)
            kw = {"noise_variance": float(np.var(y))} if use_var else {}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                alpha = LassoLarsIC(criterion="aic", max_iter=2500, **kw).fit(X[ok], y).alpha_
                m = Lasso(max_iter=2500, alpha=alpha).fit(X[ok], y)
            self.models.append(m)
            self.alphas.append(float(alpha))
        return self

    def predict(self, X):
        X = np.array(X, dtype=float, copy=True)
        X[:, :-N_DUMMIES] = self.sx.transform(X[:, :-N_DUMMIES])
        Z = np.column_stack([m.predict(X) for m in self.models])
        return self.sy.inverse(Z)


def train_slice(data, i, W, floor=TRAIN_START):
    """交付日 i 的训练行：与 epftoolbox 相同，取 D 之前 W 天、去掉第一周，即 [i−W+7, i)。"""
    lo = i - W + 7
    if lo < 0:
        raise ValueError(f"{data.days[i].date()} 的 {W} 天窗口越过了数据起点")
    if floor is not None and data.days[lo] < pd.Timestamp(floor):
        raise ValueError(f"{data.days[i].date()} 的 {W} 天窗口首个标签日 "
                         f"{data.days[lo].date()} 早于训练起点 {pd.Timestamp(floor).date()}")
    return slice(lo, i)


def _check_window(data, sl, i):
    X, Y, ex = data.X[sl], data.Y[sl], data.exists[sl]
    if not np.isfinite(X).all():
        bad = data.days[sl][~np.isfinite(X).all(axis=1)]
        raise ValueError(f"{data.days[i].date()} 的训练窗口里有输入缺失的日子："
                         f"{[str(d.date()) for d in bad[:5]]}")
    if not np.isfinite(Y[ex]).all():
        raise ValueError(f"{data.days[i].date()} 的训练窗口里有存在的交付时段却没有价格")


def forecast_day(data, i, windows=WINDOWS, noise="auto", floor=TRAIN_START):
    """交付日 i 的四个窗口点预测。只触碰 X[i] 与 Y[:i]。返回 {W: (24,)} 与诊断。"""
    x = data.X[i:i + 1]
    if not np.isfinite(x).all():
        raise ValueError(f"{data.days[i].date()} 的输入不完整，无法预测")
    out, diag = {}, {}
    for W in windows:
        sl = train_slice(data, i, W, floor)
        _check_window(data, sl, i)
        m = LEARModel(noise).fit(data.X[sl], data.Y[sl])
        yp = m.predict(x)[0]
        yp[~data.exists[i]] = np.nan
        out[W] = yp
        diag[W] = {"n_train": sl.stop - sl.start,
                   "n_const_x": int(m.sx.const.sum())}
    return out, diag


# ================================================================ QRA
def qra_day(F, Y, days, i, window=QRA_WINDOW, quantiles=QUANTILES, exists=None):
    """交付日 i 的 QRA 分位数。

    F: (n, 24, K) 各窗口 LEAR 的**样本外**点预测（来自缓存，逐日当时生成）
    Y: (n, 24) 实际价格。只用第 [i−window, i) 行——即 D−1 及之前，标签在闸门前已公布。
    缺任何一天的 LEAR 预测就返回 None，不拿更短的窗口凑。
    """
    lo = i - window
    if lo < 0:
        return None
    Ftr, Ytr, f = F[lo:i], Y[lo:i], F[i]
    ex = np.ones(Y.shape, bool) if exists is None else exists
    Q = np.full((24, len(quantiles)), np.nan)
    n_cross = 0
    for h in range(24):
        if not ex[i, h]:
            continue
        ok = ex[lo:i, h]
        if not (np.isfinite(Ftr[ok, h]).all() and np.isfinite(Ytr[ok, h]).all()
                and np.isfinite(f[h]).all()):
            return None
        q = []
        for tau in quantiles:
            m = QuantileRegressor(quantile=tau, alpha=0.0, solver="highs")
            m.fit(Ftr[ok, h], Ytr[ok, h])
            q.append(float(m.predict(f[h][None])[0]))
        q = np.asarray(q)
        n_cross += int((np.diff(q) < 0).sum())
        Q[h] = np.sort(q)                          # 单调重排（Chernozhukov 等 2010）
    return Q, n_cross
