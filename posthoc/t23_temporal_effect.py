"""任务 23（v9.27 R113）：漏覆盖的聚集效应量与共享截距对照。最后一项机制分析（见登记条目的停止规则）。

聚集效应量 Δ = p11 − p01：每个交付小时的逐日漏覆盖序列，只在相邻两天都有效时计入转移，24 个小时的计数合并。
成对区间：先得到每天的转移计数，再以 7 天循环移动块重抽「天」，对同一组重抽样计算两种方法 Δ 之差。
oqt_shared：主算法引擎 + 一个在全部有效时段都激活的组（各小时共享的截距），不含状态信息。
判定规则见 docs/protocol_v9.27.md R113；verdict() 逐条实现。
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import common as CM
from . import sets as ST
from . import t20_hour_only as T20

MAIN = T20.MAIN_ROW
BLOCK, N_BOOT, SEED = 7, 1000, 0
KEYS = ("00", "01", "10", "11")


# ------------------------------------------------------------------ 聚集效应量（纯函数）
def miss_matrix(L, U, y, V):
    """返回 (漏覆盖矩阵, 有效矩阵)。集合语义：空区间算漏覆盖；端点为 NaN 的时段不计入有效。"""
    Ls, Us, kind = ST.as_sets(L, U)
    ok = np.asarray(V, bool) & (kind != ST.NAN)
    miss = ~ST.covered(Ls, Us, y) & ok
    return miss, ok


def transitions(miss, ok):
    """每天结束的转移计数（合并 24 个小时）：n[k][d] 为以第 d 天结束、前一天也有效的 k 型转移数。"""
    m0, m1, both = miss[:-1], miss[1:], ok[:-1] & ok[1:]
    n = {}
    for k in KEYS:
        a, b = k[0] == "1", k[1] == "1"
        c = np.zeros(miss.shape[0], dtype=np.int64)
        c[1:] = (both & (m0 == a) & (m1 == b)).sum(axis=1)
        n[k] = c
    return n


def clustering(n, idx=None):
    """返回 (Δ = p11 − p01, p01, p11)。idx 为重抽样的天序号。"""
    s = {k: float((v[idx] if idx is not None else v).sum()) for k, v in n.items()}
    p01 = s["01"] / (s["00"] + s["01"]) if s["00"] + s["01"] else np.nan
    p11 = s["11"] / (s["10"] + s["11"]) if s["10"] + s["11"] else np.nan
    return p11 - p01, p01, p11


def mean_run(miss, ok):
    """平均连续漏覆盖长度（逐小时沿交付日；无效日中断连续）。"""
    prev = np.zeros_like(miss)
    prev[1:] = miss[:-1] & ok[:-1]
    starts = miss & ~prev
    r = int(starts.sum())
    return float(miss.sum()) / r if r else np.nan


def paired_ci(na, nb, boots):
    """Δ(a) − Δ(b) 的点估计与 95% 百分位区间（同一组重抽样）。"""
    d0 = clustering(na)[0] - clustering(nb)[0]
    ds = np.array([clustering(na, i)[0] - clustering(nb, i)[0] for i in boots])
    ds = ds[np.isfinite(ds)]
    return d0, float(np.quantile(ds, 0.025)), float(np.quantile(ds, 0.975))


# ------------------------------------------------------------------ 共享截距对照
def shared_intercept(D, prm, s, alpha=T20.ALPHA):
    """主算法引擎 + 一个在全部有效时段都激活的组；冻结的 γ_hour、γ_group 与暖启动不变。"""
    import calib as K
    import exp1 as E1
    p = dict(prm)
    gh, gg = p.pop("gamma_hour"), p.pop("gamma_group")
    allg = {"共享截距": np.asarray(D["G"]["全样本"], bool)}
    return K.calibrate("mgoqt_pooled", E1.make_score(D, "scaled", E1.MAIN), start=s, groups=allg,
                       gamma_hour=gh, gamma_group=gg, alpha=alpha, **p)


# ------------------------------------------------------------------ 判定（R113）
def verdict(cmp):
    """cmp: {市场: {"Q1": (d, lo, hi), "Q2": (d, lo, hi)}}。"""
    k = len(cmp)
    need = k // 2 + 1
    q1 = sum(v["Q1"][2] < 0 for v in cmp.values())
    q2_pos = sum(v["Q2"][1] > 0 for v in cmp.values())
    q2_not = sum(not (v["Q2"][1] > 0) for v in cmp.values())
    v1 = "时间优势是实际效应" if q1 >= need else "时间优势未得到效应量支持"
    if q2_pos >= need:
        v2 = "状态项在共享反馈之外有贡献"
    elif q2_not >= need:
        v2 = "时间优势来自跨小时的共享反馈"
    else:
        v2 = "混合"
    return {"markets": list(cmp), "majority": need,
            "Q1": {"n_upper_below_0": q1, "verdict": v1},
            "Q2": {"n_lower_above_0": q2_pos, "verdict": v2}}


# ------------------------------------------------------------------ 主流程
def _market(mk, g_tuned, rows, cmps, out):
    import exp1 as E1
    lu = CM.load_lu(CM.find_original("tft_full", mk, None))
    D0, D, s, ea, ee = CM.test_data(mk, "tft_full")
    days = np.asarray(pd.DatetimeIndex(D0["days"][ea:ee]).values, dtype="datetime64[D]")
    if not np.array_equal(days, np.asarray(lu["days"].values, dtype="datetime64[D]")):
        raise SystemExit(f"{mk}：lu.npz 的日期与测试期数据不一致")
    G = CM.groups_on(D0, lu["days"])
    y, V = lu["y"], lu["exists"] & np.isfinite(lu["y"])
    prm = T20._frozen(mk)["mgoqt_dual_asym"]
    L, U, _ = T20.main_gd(D, prm, s)
    i = lu["methods"].index("main[G_D]")
    okL, dL = T20.same_intervals(L[ea:ee], lu["L"][i])
    okU, dU = T20.same_intervals(U[ea:ee], lu["U"][i])
    print(f"  {mk} TFT 复现核对 main[G_D]：下界最大差 {dL:.2e}，上界 {dU:.2e}")
    if not (okL and okU):
        raise SystemExit(f"{mk}：重算的 main[G_D] 与原运行不一致，按 R113 (a) 中止")
    LU = {m: (lu["L"][j], lu["U"][j]) for j, m in enumerate(lu["methods"])}
    kind = {m: "原运行" for m in LU}
    for name, g in [("oqt_hour", None), ("oqt_hour_tuned", g_tuned)] + [(f"oqt_hour[γ={g}]", g) for g in T20.GRID]:
        Lh, Uh, _ = T20.hour_only(D, prm, s, gamma_hour=g)
        LU[name] = (Lh[ea:ee], Uh[ea:ee])
        kind[name] = "只含小时项"
    Ls_, Us_, _ = shared_intercept(D, prm, s)
    LU["oqt_shared"] = (Ls_[ea:ee], Us_[ea:ee])
    kind["oqt_shared"] = "共享截距对照"
    boots = E1.boot_sets(ee - ea, N_BOOT, BLOCK, seed=SEED)
    trans = {}
    for name, (Lm, Um) in LU.items():
        miss, ok = miss_matrix(Lm, Um, y, V)
        trans[name] = transitions(miss, ok)
        dlt, p01, p11 = clustering(trans[name])
        r, _ = T20.metrics(mk, "TFT", name, Lm, Um, y, V, G)
        gh = g_tuned if name == "oqt_hour_tuned" else (prm["gamma_hour"] if name == "oqt_hour" else None)
        if name.startswith("oqt_hour[γ="):
            gh = float(name.split("=")[1].rstrip("]"))
        rows.append({**r, "family": kind[name], "gamma_hour": gh, "miss_rate": float(miss.sum() / ok.sum()),
                     "p01": p01, "p11": p11, "delta_pp": 100 * dlt, "mean_run": mean_run(miss, ok)})
    pairs = {"Q1": (MAIN, "aci_asym"), "Q2": ("oqt_shared", MAIN),
             "hour_frozen": ("oqt_hour", MAIN), "hour_tuned": ("oqt_hour_tuned", MAIN)}
    res = {}
    for key, (a, b) in pairs.items():
        d, lo, hi = paired_ci(trans[a], trans[b], boots)
        res[key] = (d, lo, hi)
        cmps.append({"market": mk, "comparison": key, "a": a, "b": b, "delta_diff_pp": 100 * d,
                     "lo_pp": 100 * lo, "hi_pp": 100 * hi})
    return res


def figure(df, out):
    """中心图：聚集效应量 Δ × G_D 最大偏差；只含小时项的步长网格连成一条线。标注与论文表 6 相同的方法。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .t18_figures import METHOD_EN
    lab = {**METHOD_EN, "oqt_shared": "Shared intercept", "oqt_hour_tuned": "Hour-only (re-tuned)"}
    show = ("main[G_D+G_L]", "aci_asym", "rolling_cqr_asym", "mondrian_asym", "shrink[G_D+G_L]", "brusaferri", "oqt_shared")
    mks = list(dict.fromkeys(df["market"]))
    fig, ax = plt.subplots(1, len(mks), figsize=(3.6 * len(mks), 3.3))
    ax = np.atleast_1d(ax)
    for a, mk in zip(ax, mks):
        x = df[df["market"] == mk]
        g = x[x["method"].str.startswith("oqt_hour[γ=")].sort_values("gamma_hour")
        a.plot(g["delta_pp"], g["wgce_gd_pp"], "-o", color="#2c7fb8", ms=3, lw=1, label="Hour-only, step grid")
        for _, r in g.iterrows():
            a.annotate(f"{r['gamma_hour']:g}", (r["delta_pp"], r["wgce_gd_pp"]), fontsize=6, xytext=(2, 2),
                       textcoords="offset points", color="#2c7fb8")
        o = x[x["family"] == "原运行"]
        a.scatter(o["delta_pp"], o["wgce_gd_pp"], s=12, color="#888888", zorder=2)
        for m in show:
            r = x[x["method"] == m]
            if len(r):
                r = r.iloc[0]
                main = m == "main[G_D+G_L]"
                a.scatter(r["delta_pp"], r["wgce_gd_pp"], s=40 if main else 18, zorder=3,
                          color="#c0392b" if main else ("#7b3294" if m == "oqt_shared" else "#555555"),
                          marker="D" if main else ("s" if m == "oqt_shared" else "o"))
                a.annotate(lab.get(m, m), (r["delta_pp"], r["wgce_gd_pp"]), fontsize=6.5, xytext=(3, 3),
                           textcoords="offset points")
        a.set_title(mk)
        a.set_xlabel("Clustering of misses, p11 − p01 (pp)")
        a.grid(alpha=0.3)
    ax[0].set_ylabel("Largest state-group deviation (pp)")
    ax[0].legend(fontsize=6.5, loc="upper right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig_frontier.{ext}"), dpi=200)
    plt.close(fig)


def run(markets, out, **_):
    from . import t21_hour_tuned as T21
    sel = T21.select_all(markets)                                   # R111 的开发期选参，只用开发期数据
    rows, cmps, res = [], [], {}
    for mk in markets:
        res[mk] = _market(mk, sel[mk]["gamma_hour"], rows, cmps, out)
        print(f"  {mk} 完成")
    df, cp = pd.DataFrame(rows), pd.DataFrame(cmps)
    CM.write_csv(df, out, "frontier.csv")
    CM.write_csv(cp, out, "paired.csv")
    v = verdict({mk: {"Q1": r["Q1"], "Q2": r["Q2"]} for mk, r in res.items()})
    v["selected_gamma_hour"] = {mk: sel[mk]["gamma_hour"] for mk in markets}
    json.dump(v, open(os.path.join(out, "verdict.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2,
              default=float)
    figure(df, out)
    keep = df["method"].isin([MAIN, "main[G_D]", "aci_asym", "oqt_hour", "oqt_hour_tuned", "oqt_shared"])
    cols = ["market", "method", "gamma_hour", "miss_rate", "p01", "p11", "delta_pp", "mean_run", "cc_raw",
            "wgce_gd_pp", "mpiw", "is"]
    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format):
        print("\n聚集效应量与状态覆盖（全部方法见 frontier.csv）")
        print(df.loc[keep, cols].to_string(index=False))
        print("\n成对比较：Δ(a) − Δ(b)，百分点，7 天块 bootstrap 95% 区间")
        print(cp.to_string(index=False))
    print("\n判定（R113）：")
    print(json.dumps(v, ensure_ascii=False, indent=2, default=float))
    return {"Q1": v["Q1"]["verdict"], "Q2": v["Q2"]["verdict"]}
