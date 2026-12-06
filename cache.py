"""
cache.py — 基础预测缓存（只追加、不覆盖）
==========================================
所有校准方法共用同一套基础预测（方案 8.0），而共形分数必须来自「当时真实生成
并保存的样本外预测」（方案 7.1）。这个文件就是那套预测的唯一存放处。

布局   data/cache/{market}/{info_set}/{method}/{YYYYMM}.parquet
       data/cache/{market}/{info_set}/{method}/_config.json   该目录唯一的配置

每行 = (交付日, 本地小时)。写入时强制检查：
  * 主键 (target_date, hour) 不重复，且一个文件只含一个月；
  * 标签截止日 < 交付日，模拟生成时刻 = 该交付日的闸门（D−1 12:00 本地）；
  * 存在的槽预测有限，不存在的槽（春季 02:00）预测为空；
  * 分位数列单调不减；
  * 同一目录下所有月份的配置哈希一致——换了窗口、特征或代码就必须换目录，
    不能把两套设置的预测拼进同一条序列。
已存在的月份：内容完全相同则跳过，不同则报错。缓存只追加。
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os

import numpy as np
import pandas as pd

import dataset as DS

ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(ROOT, "data", "cache")
KEY = ["target_date", "hour"]
REQUIRED = ["market", "target_date", "hour", "exists", "origin_utc",
            "label_cutoff", "model_version", "info_set"]


def qcol(q):
    return f"q{q:.3f}".replace(".", "_")


def method_dir(market, info_set, method, root=CACHE):
    return os.path.join(root, market, info_set, method)


def config_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str)
                          .encode()).hexdigest()[:16]


def source_hash(*files):
    h = hashlib.sha256()
    for f in files:
        with open(os.path.join(ROOT, f), "rb") as fh:
            h.update(fh.read().replace(b"\r\n", b"\n"))   # Windows / Linux 换行一致
    return h.hexdigest()[:16]


def frame_hash(df):
    d = df.sort_values(KEY).reset_index(drop=True)
    return hashlib.sha256(pd.util.hash_pandas_object(d, index=False)
                          .values.tobytes()).hexdigest()[:16]


def validate(df, market, value_cols, quantile_cols=()):
    missing = [c for c in REQUIRED + list(value_cols) if c not in df.columns]
    if missing:
        raise ValueError(f"缓存缺列 {missing}")
    if df.duplicated(KEY).any():
        raise ValueError("缓存主键 (target_date, hour) 重复")
    td = pd.to_datetime(df["target_date"])
    if td.dt.to_period("M").nunique() != 1:
        raise ValueError("一个缓存文件只能含一个月的交付日")
    if not (pd.to_datetime(df["label_cutoff"]) < td).all():
        raise ValueError("标签截止日必须早于交付日")
    days = pd.DatetimeIndex(td.drop_duplicates())
    want = {d: DS.origin_of(d, market).tz_convert("UTC") for d in days}
    got = pd.to_datetime(df["origin_utc"], utc=True)
    if not (got.values == td.map(want).values).all():
        raise ValueError("生成时刻必须等于交付日的闸门 origin_of(D)")
    ex = df["exists"].astype(bool).to_numpy()
    V = df[list(value_cols)].to_numpy(dtype=float)
    if not np.isfinite(V[ex]).all():
        raise ValueError("存在的交付时段有缺失预测")
    if np.isfinite(V[~ex]).any():
        raise ValueError("不存在的交付时段（春季 02:00）不应有预测")
    if quantile_cols:
        Q = df[list(quantile_cols)].to_numpy(dtype=float)[ex]
        if (np.diff(Q, axis=1) < -1e-9).any():
            raise ValueError("分位数列没有单调不减")


def _ensure_config(d, config):
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "_config.json")
    ch = config_hash(config)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            old = json.load(f)
        if old["config_hash"] != ch:
            raise ValueError(
                f"{d} 已有另一套配置的预测（{old['config_hash']} ≠ {ch}）。"
                f"换了设置就换 method 名，不要混进同一条序列。\n"
                f"  旧：{json.dumps(old['config'], ensure_ascii=False, sort_keys=True)}\n"
                f"  新：{json.dumps(config, ensure_ascii=False, sort_keys=True)}")
    else:
        with open(p, "w", encoding="utf-8") as f:
            json.dump({"config_hash": ch, "config": config,
                       "created_at": _dt.datetime.now().isoformat(timespec="seconds")},
                      f, ensure_ascii=False, indent=2, default=str)
    return ch


def month_path(market, info_set, method, month, root=CACHE):
    return os.path.join(method_dir(market, info_set, method, root),
                        f"{pd.Timestamp(month):%Y%m}.parquet")


def has_month(market, info_set, method, month, root=CACHE):
    return os.path.exists(month_path(market, info_set, method, month, root))


def write_month(df, market, info_set, method, config, value_cols,
                quantile_cols=(), root=CACHE):
    validate(df, market, value_cols, quantile_cols)
    d = method_dir(market, info_set, method, root)
    ch = _ensure_config(d, config)
    df = df.copy()
    df["config_hash"] = ch
    month = pd.to_datetime(df["target_date"]).iloc[0]
    p = month_path(market, info_set, method, month, root)
    if os.path.exists(p):
        old = pd.read_parquet(p)
        if frame_hash(old) == frame_hash(df):
            return "unchanged"
        raise ValueError(f"{p} 已存在且内容不同。缓存只追加不覆盖；"
                         f"若确需重算，请换 method 名或手工移走旧文件并记录原因。")
    tmp = p + ".tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, p)                              # 原子落盘，中断不留半个文件
    return "written"


def read(market, info_set, method, start=None, end=None, root=CACHE):
    d = method_dir(market, info_set, method, root)
    if not os.path.isdir(d):
        raise FileNotFoundError(f"没有缓存 {d}")
    files = sorted(f for f in os.listdir(d) if f.endswith(".parquet"))
    if not files:
        raise FileNotFoundError(f"{d} 里没有任何月份")
    df = pd.concat([pd.read_parquet(os.path.join(d, f)) for f in files],
                   ignore_index=True)
    if df["config_hash"].nunique() != 1:
        raise ValueError(f"{d} 混有多套配置 {df['config_hash'].unique().tolist()}")
    td = pd.to_datetime(df["target_date"])
    m = pd.Series(True, index=df.index)
    if start is not None:
        m &= td >= pd.Timestamp(start)
    if end is not None:
        m &= td <= pd.Timestamp(end)
    return df[m].sort_values(KEY).reset_index(drop=True)
