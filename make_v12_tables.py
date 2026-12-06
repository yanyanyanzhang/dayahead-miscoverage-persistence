"""论文 v12 表格的数据：只读取任务 29 的输出，按论文的行列整理，不做任何新计算。

    python make_v12_tables.py                 # 读取最新的 t29_v12_checks_*_posthoc
    python make_v12_tables.py --dir <目录>

输出写到 <任务 29 目录>/tables_v12/：
    table5_signed_aci.csv       表 5：各基础预测上 ACI 的带符号状态覆盖（五组 + 全样本），末列为 MG-OQT 的五组最大偏差
    tableB6_signed_tft.csv      表 B6：TFT 上全部方法的带符号状态覆盖（五组 + 全样本）
    tft_gd_columns.csv          表 4、B3–B5 的 G_D 列：五组口径与旧口径（全样本 + 五组）并列
    table_nested_agaci.csv      新表：14 个组合上六个方法的 Δ 与三项成对差（7 天块区间；* 表示 14 或 28 天块下结论改变）
    hv_bridge.csv               「共享反馈缩小高波动组欠覆盖」的逐组合证据
"""

from __future__ import annotations

import argparse
import glob
import os

import pandas as pd

GROUPS = ["高波动", "高残余负荷", "低残余负荷", "高爬坡", "高净进口"]
GROUP_EN = {"高波动": "High volatility", "高残余负荷": "High residual load", "低残余负荷": "Low residual load",
            "高爬坡": "High ramp", "高净进口": "High net import", "全样本": "All slots"}
BASE_EN = {"lear_qra": "LEAR-QRA", "ddnn_jsu": "DDNN", "tft_full": "TFT", "tft_sg": "TFT, gradient-path ablation",
           "tcn_full": "TCN", "mlp_full": "MLP"}
METHOD_EN = {"main[G_D+G_L]": "MG-OQT", "main[G_D+规则]": "MG-OQT (rule groups)", "main[G_D]": "MG-OQT (GD only)",
             "aci_asym": "ACI", "rolling_cqr_asym": "Rolling CQR", "mondrian_asym": "Mondrian (residual load)",
             "mondrian_vol_asym": "Mondrian (volatility)", "mondrian_ramp_asym": "Mondrian (ramp)",
             "mondrian_netimp_asym": "Mondrian (net import)", "shrink[G_D+G_L]": "Shrinkage", "mvp_pooled_asym": "MVP",
             "brusaferri": "cpid (default)", "cpid_tuned": "cpid (tuned)", "raw": "Raw quantiles",
             "oqt_hour_tuned": "Hour-only", "oqt_shared": "Shared intercept", "oqt_nested": "Nested (hour + shared + GD)",
             "agaci": "AgACI"}
CORE = ["aci_asym", "agaci", "oqt_hour_tuned", "oqt_shared", "main[G_D]", "oqt_nested"]
PAIRS = ["nested_vs_shared", "agaci_vs_aci", "agaci_vs_shared"]


def latest():
    ds = sorted(glob.glob(os.path.join("data", "meta", "runs", "posthoc", "t29_v12_checks_*_posthoc")))
    if not ds:
        raise SystemExit("找不到任务 29 的输出目录")
    return ds[-1]


def signed_wide(sg):
    w = sg.pivot_table(index=["market", "base", "method"], columns="group", values="dev_pp", aggfunc="first")
    w = w[[g for g in GROUPS + ["全样本"] if g in w.columns]].rename(columns=GROUP_EN)
    return w.reset_index()


def fmt_ci(d, lo, hi):
    return f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]"


def build(d):
    mt = pd.read_csv(os.path.join(d, "metrics_all_bases.csv"), encoding="utf-8-sig")
    sg = pd.read_csv(os.path.join(d, "signed_state_all.csv"), encoding="utf-8-sig")
    pr = pd.read_csv(os.path.join(d, "paired_delta.csv"), encoding="utf-8-sig")
    sp = pd.read_csv(os.path.join(d, "paired_state_is.csv"), encoding="utf-8-sig")
    out = {}
    w = signed_wide(sg)
    # 表 5
    aci = w[w["method"] == "aci_asym"].drop(columns="method")
    mg = mt.set_index(["market", "base", "method"])
    last = []
    for _, r in aci.iterrows():
        key = "main[G_D+G_L]" if (r["market"], r["base"], "main[G_D+G_L]") in mg.index else "main[G_D]"
        x = mg.loc[(r["market"], r["base"], key)]
        last.append({"market": r["market"], "base": r["base"], "MG-OQT config": METHOD_EN[key],
                     "MG-OQT largest, five groups": x["gd5_max_pp"], "MG-OQT largest, incl. all slots": x["gd_all_max_pp"]})
    t5 = aci.merge(pd.DataFrame(last), on=["market", "base"])
    t5["base"] = t5["base"].map(BASE_EN).fillna(t5["base"])
    out["table5_signed_aci.csv"] = t5
    # 表 B6
    b6 = w[w["base"] == "tft_full"].drop(columns="base").copy()
    b6["method"] = b6["method"].map(METHOD_EN).fillna(b6["method"])
    out["tableB6_signed_tft.csv"] = b6
    # G_D 列
    g = mt[mt["base"] == "tft_full"][["market", "method", "gd5_max_pp", "gd_all_max_pp", "all_slots_dev_pp",
                                       "overall_is_max"]].copy()
    g["method"] = g["method"].map(METHOD_EN).fillna(g["method"])
    out["tft_gd_columns.csv"] = g
    # 新表：嵌套与 AgACI
    rows = []
    for (mk, base), x in mt[mt["method"].isin(CORE) & (mt["source"] == "replay")].groupby(["market", "base"], sort=False):
        r = {"market": mk, "base": BASE_EN.get(base, base)}
        for m in CORE:
            v = x[x["method"] == m]
            r[f"Δ {METHOD_EN[m]}"] = float(v["delta_pp"].iloc[0]) if len(v) else float("nan")
        for m in ("main[G_D]", "oqt_nested"):
            v = x[x["method"] == m]
            r[f"GD5 {METHOD_EN[m]}"] = float(v["gd5_max_pp"].iloc[0]) if len(v) else float("nan")
        for c in PAIRS:
            p = pr[(pr["market"] == mk) & (pr["base"] == base) & (pr["comparison"] == c)].set_index("block")
            if 7 in p.index:
                excl = {b: (p.loc[b, "hi_pp"] < 0) or (p.loc[b, "lo_pp"] > 0) for b in p.index}
                star = "*" if len(set(excl.values())) > 1 else ""
                r[c] = fmt_ci(p.loc[7, "delta_diff_pp"], p.loc[7, "lo_pp"], p.loc[7, "hi_pp"]) + star
        rows.append(r)
    out["table_nested_agaci.csv"] = pd.DataFrame(rows)
    # 高波动组
    h = sp[sp["metric"] == "hv_cov_pp"].copy()
    h["comparison"] = h["a"].map(METHOD_EN) + " − " + h["b"].map(METHOD_EN)
    h["diff [95% CI]"] = [fmt_ci(a, b, c) for a, b, c in zip(h["d"], h["lo"], h["hi"])]
    h["base"] = h["base"].map(BASE_EN).fillna(h["base"])
    out["hv_bridge.csv"] = h[["market", "base", "aci_hv_dev_pp", "comparison", "diff [95% CI]"]]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=None)
    a = ap.parse_args(argv)
    d = a.dir or latest()
    res = build(d)
    od = os.path.join(d, "tables_v12")
    os.makedirs(od, exist_ok=True)
    for name, df in res.items():
        df.to_csv(os.path.join(od, name), index=False, encoding="utf-8-sig", float_format="%.2f")
        print(f"  {name}：{len(df)} 行")
    print(f"输出 → {od}")


if __name__ == "__main__":
    main()
