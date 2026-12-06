"""任务 21（v9.25 R111）：只含小时项的 OQT 按与全部方法相同的规则选参后，再与主算法比较。

选参：LEAR-QRA、快照信息集、校准开发期，准则为平均 IS（与 exp1.py tune 相同，平局取网格靠前者）；
网格 γ_hour ∈ {0.02, 0.05, 0.1, 0.2, 0.5}，边界外延一轮（0.02 → 0.01，0.5 → 1.0）；DE、ES 各自选，FR 沿用 DE。
选参结果在任何测试期计算之前打印并写入 selection.json。
测试期比较复用任务 20 的函数（复现核对、指标、DM、判定规则），不改动任务 20 的代码。
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import common as CM
from . import t20_hour_only as T20

GRID_H = (0.02, 0.05, 0.1, 0.2, 0.5)
EXTEND = {0.02: 0.01, 0.5: 1.0}
SOURCE = {"DE": "DE", "ES": "ES", "FR": "DE", "BE": "DE"}   # FR、BE 不在本市场选参（v9.20 R90 (b)；v9.36 R137）


# ------------------------------------------------------------------ 选参（纯函数，便于测试）
def choose(grid, extend, score_fn):
    """与 exp1.cmd_tune 相同：取 IS 最小者（平局取靠前）；落在可外延边界时追加一档，只做一轮。
    score_fn(γ) → 开发期平均 IS。返回 (选中值, 日志)。"""
    log = [{"gamma_hour": g, "is": float(score_fn(g)), "extension": False} for g in grid]
    best = min(log, key=lambda r: r["is"])
    ext = extend.get(best["gamma_hour"])
    if ext is not None:
        log.append({"gamma_hour": ext, "is": float(score_fn(ext)), "extension": True})
        best = min(log, key=lambda r: r["is"])
    return best["gamma_hour"], log


def dev_scorer(market):
    """返回 score_fn：在 market 的 LEAR-QRA 校准开发期上，按 γ_hour 运行 oqt_hour 并给出平均 IS。"""
    import exp1 as E1
    prm = T20._frozen(market)[E1.MAIN]
    D0 = E1.load_data(market)                                   # 与 exp1.py tune 相同：LEAR-QRA、快照
    s, e = D0["bounds"]["calib"]
    D = dict(E1.cut(D0, e))

    def score(g):
        L, U, _ = T20.hour_only(D, prm, s, gamma_hour=g)
        _, sm = E1.evaluate(L, U, D["y"], {"全样本": D["G"]["全样本"]}, s, e)
        return sm["is"]

    days = D0["days"]
    return score, [str(pd.Timestamp(days[s]).date()), str(pd.Timestamp(days[e - 1]).date())]


def select_all(markets):
    sel, done = {}, {}
    for mk in markets:
        src = SOURCE.get(mk, mk)
        if src not in done:
            fn, period = dev_scorer(src)
            g, log = choose(GRID_H, EXTEND, fn)
            done[src] = {"gamma_hour": g, "log": log, "tuned_on": period, "tuned_market": src}
        sel[mk] = {**done[src], "market": mk, "copied_from": src if src != mk else None}
    return sel


# ------------------------------------------------------------------ 测试期比较
def _tft(mk, g_sel, rows, dms):
    lu = CM.load_lu(CM.find_original("tft_full", mk, None))
    D0, D, s, ea, ee = CM.test_data(mk, "tft_full")
    days = np.asarray(pd.DatetimeIndex(D0["days"][ea:ee]).values, dtype="datetime64[D]")
    if not np.array_equal(days, np.asarray(lu["days"].values, dtype="datetime64[D]")):
        raise SystemExit(f"{mk}：lu.npz 的日期与测试期数据不一致")
    G = CM.groups_on(D0, lu["days"])
    y, V = lu["y"], lu["exists"] & np.isfinite(lu["y"])
    prm = T20._frozen(mk)["mgoqt_dual_asym"]
    L, U, _ = T20.main_gd(D, prm, s)                           # R110 (c) 的复现核对
    i = lu["methods"].index("main[G_D]")
    okL, dL = T20.same_intervals(L[ea:ee], lu["L"][i])
    okU, dU = T20.same_intervals(U[ea:ee], lu["U"][i])
    print(f"  {mk} TFT 复现核对 main[G_D]：下界最大差 {dL:.2e}，上界 {dU:.2e}")
    if not (okL and okU):
        raise SystemExit(f"{mk}：重算的 main[G_D] 与原运行不一致，按 R110 (c) 中止")
    daily = {}
    for j, m in enumerate(lu["methods"]):
        r, daily[m] = T20.metrics(mk, "TFT", m, lu["L"][j], lu["U"][j], y, V, G)
        rows.append(r)
    for name, g in (("oqt_hour", None), ("oqt_hour_tuned", g_sel)):
        L, U, _ = T20.hour_only(D, prm, s, gamma_hour=g)
        r, daily[name] = T20.metrics(mk, "TFT", name, L[ea:ee], U[ea:ee], y, V, G)
        rows.append({**r, "gamma_hour": g if g is not None else prm["gamma_hour"]})
    for m in ("oqt_hour_tuned", "oqt_hour", "aci_asym"):
        dms.append(T20.dm_row(mk, "TFT", T20.MAIN_ROW, m, daily[T20.MAIN_ROW], daily[m]))


def _lear(mk, g_sel, rows, dms):
    import exp1 as E1
    chosen = T20._frozen(mk)
    D0, D, s, ea, ee = CM.test_data(mk, "lear_qra")
    y = D["y"][ea:ee]
    V = D["G"]["全样本"][ea:ee] & np.isfinite(y)
    G = {g: m[ea:ee] for g, m in D["G"].items()}
    daily = {}
    for m in (E1.MAIN,) + T20.LEAR_METHODS:
        L, U, _ = E1.run_method(m, chosen[m], D, "scaled", s, ea)
        name = "main[G_D]" if m == E1.MAIN else m
        r, daily[name] = T20.metrics(mk, "LEAR-QRA", name, L[ea:ee], U[ea:ee], y, V, G)
        rows.append(r)
    for name, g in (("oqt_hour", None), ("oqt_hour_tuned", g_sel)):
        L, U, _ = T20.hour_only(D, chosen[E1.MAIN], s, gamma_hour=g)
        r, daily[name] = T20.metrics(mk, "LEAR-QRA", name, L[ea:ee], U[ea:ee], y, V, G)
        rows.append({**r, "gamma_hour": g if g is not None else chosen[E1.MAIN]["gamma_hour"]})
    dms.append(T20.dm_row(mk, "LEAR-QRA", "main[G_D]", "oqt_hour_tuned", daily["main[G_D]"], daily["oqt_hour_tuned"]))


def run(markets, out, **_):
    # ---- (b) 选参：只用开发期，先于任何测试期计算完成并落盘
    sel = select_all(markets)
    json.dump(sel, open(os.path.join(out, "selection.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("开发期选参（LEAR-QRA、校准开发期、平均 IS）：")
    for mk, r in sel.items():
        grid = "  ".join(f"{x['gamma_hour']}{'*' if x['extension'] else ''}:{x['is']:.2f}" for x in r["log"])
        src = f"（沿用 {r['copied_from']}）" if r["copied_from"] else ""
        print(f"  {mk}{src} 选中 γ_hour = {r['gamma_hour']}    {grid}")
    # ---- (c) 测试期比较
    rows, dms = [], []
    for mk in markets:
        _tft(mk, sel[mk]["gamma_hour"], rows, dms)
        _lear(mk, sel[mk]["gamma_hour"], rows, dms)
        print(f"  {mk} 完成")
    df, dm = pd.DataFrame(rows), pd.DataFrame(dms)
    CM.write_csv(df, out, "ablation_tuned_metrics.csv")
    CM.write_csv(dm, out, "dm_tests.csv")
    t = df[df["setting"] == "TFT"].set_index(["market", "method"])
    l = df[df["setting"] == "LEAR-QRA"].set_index(["market", "method"])
    v = T20.verdict({mk: {"main": t.loc[(mk, T20.MAIN_ROW)].to_dict(), "hour": t.loc[(mk, "oqt_hour_tuned")].to_dict()}
                     for mk in markets})
    v["selection"] = {mk: {"gamma_hour": r["gamma_hour"], "copied_from": r["copied_from"],
                           "same_as_frozen": bool(np.isclose(r["gamma_hour"],
                                                             T20._frozen(mk)["mgoqt_dual_asym"]["gamma_hour"]))}
                      for mk, r in sel.items()}
    v["secondary_LEAR"] = T20.verdict({mk: {"main": l.loc[(mk, "main[G_D]")].to_dict(),
                                            "hour": l.loc[(mk, "oqt_hour_tuned")].to_dict()} for mk in markets})
    json.dump(v, open(os.path.join(out, "verdict.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2,
              default=float)
    cols = ["market", "setting", "method", "gamma_hour", "cc_raw", "cc_holm", "wgce_joint_pp", "wgce_gd_pp",
            "wgce_ge_pp", "roll90_mad_gd_mean_pp", "mpiw", "is"]
    keep = df["method"].isin([T20.MAIN_ROW, "main[G_D]", "oqt_hour", "oqt_hour_tuned", "aci_asym"])
    with pd.option_context("display.width", 220, "display.float_format", "{:.2f}".format):
        print("\n主算法、两种只含小时项的版本与 ACI（全部方法见 ablation_tuned_metrics.csv）")
        print(df.loc[keep, [c for c in cols if c in df]].to_string(index=False))
        print("\n日均 IS 的 Diebold–Mariano 检验（负的平均差表示 a 更好）")
        print(dm.to_string(index=False))
    print("\n判定（R111）：")
    print(json.dumps(v, ensure_ascii=False, indent=2, default=float))
    return {"selection": {mk: r["gamma_hour"] for mk, r in sel.items()},
            "verdict_Q1": v["Q1_temporal"]["verdict"], "verdict_Q2": v["Q2_state"]["verdict"]}
