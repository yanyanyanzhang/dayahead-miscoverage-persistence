"""
periods.py — 读取 data/splits/periods.yaml，给每一行打上实验阶段标签。

用法
    from periods import load_periods, assign_phase
    P = load_periods()
    panel["phase"] = assign_phase(panel["local_date"], P)
"""
import os

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
PERIODS_YAML = os.path.join(ROOT, "data", "splits", "periods.yaml")


def load_periods(path=PERIODS_YAML):
    try:
        import yaml
    except ImportError:
        raise SystemExit("需要 pyyaml：pip install pyyaml")
    with open(path, encoding="utf-8") as f:
        P = yaml.safe_load(f)
    check(P)
    return P


def check(P):
    """各阶段必须首尾相接、互不重叠。"""
    names = list(P["phases"])
    for a, b in zip(names, names[1:]):
        if P["phases"][a][1] != P["phases"][b][0]:
            raise ValueError(f"阶段 {a} 与 {b} 没有首尾相接")
    for k, (s, e) in P["phases"].items():
        if pd.Timestamp(s) >= pd.Timestamp(e):
            raise ValueError(f"阶段 {k} 的起止顺序错误")


def _dates(local_date):
    return pd.to_datetime(pd.Series(local_date).astype(str)).values


def assign_phase(local_date, P, key="phases"):
    """返回与 local_date 等长的阶段名数组，不在任何阶段内的为 'outside'。"""
    d = _dates(local_date)
    out = pd.Series("outside", index=range(len(d)), dtype=object)
    for name, (s, e) in P[key].items():
        m = (d >= pd.Timestamp(s)) & (d < pd.Timestamp(e))
        out[m] = name
    return out.values


def in_range(local_date, rng):
    d = _dates(local_date)
    return (d >= pd.Timestamp(rng[0])) & (d < pd.Timestamp(rng[1]))


def check_extension(P):
    """扩展段（15 分钟）必须写明起止，且起点等于 MTU 切换的首个交付日。"""
    ext = P.get("extension", {})
    a, b = ext.get("quarterhourly_from"), ext.get("quarterhourly_to")
    if not a or not b:
        raise ValueError("periods.yaml 的 extension 缺 quarterhourly_from / _to")
    if pd.Timestamp(a) >= pd.Timestamp(b):
        raise ValueError("extension 的起止顺序错误")
    if pd.Timestamp(a) != pd.Timestamp(P["phases"]["test"][1]):
        raise ValueError("扩展段起点应等于测试期终点（MTU 切换的首个交付日）")
    return ext


def extension_range(P):
    """返回 [起, 止)，供扩展章节的建模脚本截取 15 分钟表。"""
    ext = check_extension(P)
    return [ext["quarterhourly_from"], ext["quarterhourly_to"]]
