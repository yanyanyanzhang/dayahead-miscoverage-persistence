"""任务 34、36、37 单元测试共用的合成数据：一个「组合」的完整逐日数组（不需要缓存、面板或冻结文件）。

日历：2020-01-01 起 640 天；校准起点 s = 2020-07-01（第 182 天），测试期 2021-01-01（第 366 天）至末尾。
测试中把各任务的日期常量（折起点、时段）替换为这一日历上的日期。
"""

import functools

import numpy as np
import pandas as pd

import exp1 as E1
from posthoc import t33_benchmark_frontier as T33

N, S, EA = 640, 182, 366
DE = dict(prm={"gamma_hour": 0.1, "gamma_group": 0.02, "window": 182}, sel_h=0.1,
          aci={"gamma": 0.005, "window": 365}, cpid={"lr": 0.02, "KI": 0.0}, roll={"window": 365})
CHOSEN = {"aci_asym": dict(DE["aci"]), "rolling_cqr_asym": dict(DE["roll"]), E1.MAIN: dict(DE["prm"])}
FOLDS = ("2021-01-01", "2021-03-01", "2021-05-01", "2021-07-01", "2021-09-01")


def synth(n=N, seed=0):
    rng = np.random.default_rng(seed)
    bias = np.zeros(n)
    for t in range(1, n):
        bias[t] = 0.9 * bias[t - 1] + 0.6 * rng.standard_normal()
    state = rng.random((n, 24)) < 0.25
    med = 50 + 5 * np.sin(np.arange(24) / 24 * 2 * np.pi)[None, :] + np.zeros((n, 1))
    y = med + bias[:, None] + np.where(state, 2.0, 1.0) * rng.standard_normal((n, 24))
    G = {k: np.zeros((n, 24), bool) for k in E1.CAL_AXES}
    G["高波动"] = state
    G["全样本"] = np.ones((n, 24), bool)
    ex = np.ones((n, 24), bool)
    ex[300, 2] = False
    return {"lo": med - 1.645, "hi": med + 1.645, "med": med, "y": y, "eps": 0.01, "exists": ex, "G": G,
            "horizon": n, "days": pd.date_range("2020-01-01", periods=n, freq="D")}


def patch_frozen(mp):
    mp.setattr(T33, "frozen_params", lambda mk: (CHOSEN, CHOSEN[E1.MAIN], dict(DE["cpid"])))


@functools.lru_cache(maxsize=1)
def combo():
    """(D, c, arr)：c 为与 configs.csv 同列的配置表（含测试期 Δ、IS）。"""
    old = T33.frozen_params
    T33.frozen_params = lambda mk: (CHOSEN, CHOSEN[E1.MAIN], dict(DE["cpid"]))
    try:
        D = synth()
        cfg, arr = T33.compute_combo("DE", "syn", D, S, EA, N, DE["sel_h"], G=D["G"], progress=False)
        rows, _ = T33.test_period_tables("DE", "syn", cfg, arr)
    finally:
        T33.frozen_params = old
    c = pd.DataFrame(rows).sort_values("idx").reset_index(drop=True)
    return D, c, arr
