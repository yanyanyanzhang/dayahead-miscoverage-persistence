"""
summarize_preview.py — 实验 3–5 预览结果的汇总（只读已有运行目录与缓存，不计算任何测试期指标）
==========================================================================================
    python summarize_preview.py

汇总内容（每个市场）：
  【一】基础预测质量：2020-07 至 2021-06 上 7 个分位的平均 pinball——三种骨干、TFT 的 stop-grad 版、DDNN、LEAR-QRA。
        完整版对 stop-grad 版即实验 5「风险监督是否改善分位预测」的预览。
  【二】实验 3 / 4：每个基础缓存 × 每个预览期，主算法三个版本与主要对照的联合 WGCE、联合平均偏差、G_E，以及降级 B 的预览判定。
  【三】实验 5：各基础缓存上风险头的 PR-AUC（及基准事件率）、Brier、组内 / 组外事件率、漂移标记比例。
  【四】敏感性（v9.11 R47）：TFT 完整版带 @ 标签的运行——重新选参、80% / 95% 水平、各单种子。
每个 (基础缓存, 市场, 期间) 取最新一次 bench_deep 运行。结果另存为 data/meta/runs/preview_summary_<时间>.md。
"""

from __future__ import annotations

import datetime as _dt
import glob
import json
import os
import re

import pandas as pd

import exp1 as E1
import select_backbone as SB

MARKETS = ("DE", "ES")
BASES = ("tft_full", "tft_sg", "tcn_full", "mlp_full")
PERIODS = ("calib", "warmup")
SHOW = ["main[G_D+G_L]", "main[G_D]", "main[G_D+规则]", "shrink[G_D+G_L]", "MONDRIAN_BEST", "aci_asym",
        "brusaferri", "raw"]
MONDRIAN = ["mondrian_asym", "mondrian_vol_asym", "mondrian_ramp_asym", "mondrian_netimp_asym"]
RUNS = os.path.join(E1.ROOT, "data", "meta", "runs")


def run_dirs(base, market, period, tag=None, runs=None):
    """严格匹配 bench_deep_<缓存>[@标签]_<市场>_scaled_<期间>_<YYYYMMDD>_<HHMMSS>，按时间戳排序。
    （v9.13：原先按目录名字母序取最后一个，会把命名不规则的目录误当成最新的默认运行。）"""
    runs = runs or RUNS
    head = f"bench_deep_{base}" + (f"@{tag}" if tag else "") + f"_{market}_scaled_{period}_"
    pat = re.compile("^" + re.escape(head) + r"(\d{8}_\d{6})$")
    hits = []
    for d in glob.glob(os.path.join(runs, head + "*")):
        m = pat.match(os.path.basename(d))
        if m:
            hits.append((m.group(1), d))
    return [d for _, d in sorted(hits)]


def latest(base, market, period, tag=None):
    ds = run_dirs(base, market, period, tag)
    return ds[-1] if ds else None


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--periods", nargs="+", default=list(PERIODS), choices=["calib", "warmup", "test"])
    periods = ap.parse_args(argv).periods
    out = []

    def emit(s=""):
        print(s)
        out.append(s)

    for m in MARKETS:
        emit(f"\n## {m}\n")
        emit("### 【一】基础预测质量（2020-07 至 2021-06，7 个分位的平均 pinball）\n")
        methods = [b for b in BASES] + ["ddnn_jsu", "lear_qra"]
        try:
            pm, n = SB.pinballs(m, methods)
            emit("| 缓存 | pinball |\n|---|---|")
            for k, v in pm.items():
                emit(f"| {k} | {v:.4f} |")
            if "tft_full" in pm and "tft_sg" in pm:
                emit(f"\n完整版 / stop-grad 版 = {pm['tft_full'] / pm['tft_sg']:.4f}（< 1 表示风险监督改善了分位预测）；"
                     f"共同交付时段 {n}")
        except Exception as e:                                    # 某个缓存缺失时照常汇总其余部分
            emit(f"（无法计算：{e}）")

        emit("\n### 【二】实验 3 / 4：联合 WGCE ★ / 联合平均偏差 / G_E（%）\n")
        emit("| 基础缓存 | 期间 | " + " | ".join(SHOW) + " | 降级 B |")
        emit("|---|---|" + "---|" * (len(SHOW) + 1))
        risk_rows = []
        for b in BASES:
            for p in periods:
                d = latest(b, m, p)
                if d is None:
                    emit(f"| {b} | {p} | " + " | ".join(["—"] * len(SHOW)) + " | 缺 |")
                    continue
                s = pd.read_csv(os.path.join(d, "summary.csv"), index_col=0, encoding="utf-8-sig")
                best_m = min(MONDRIAN, key=lambda x: s.loc[x, "wgce_joint"]) if all(x in s.index for x in MONDRIAN) else None
                cells = []
                for k in SHOW:
                    kk = best_m if k == "MONDRIAN_BEST" else k
                    if kk is None or kk not in s.index:
                        cells.append("—")
                        continue
                    r = s.loc[kk]
                    cells.append(f"{100 * r['wgce_joint']:.1f} / {100 * r['joint_mean']:.1f} / {100 * r['wgce_ge']:.1f}")
                man = json.load(open(os.path.join(d, "manifest.json"), encoding="utf-8"))
                br = man.get("b_rule", {})
                btxt = (("触发" if br.get("triggered") else "不触发") + ("（主骨干）" if br.get("is_main_backbone") else "")
                        if br else "—")
                emit(f"| {b} | {p} | " + " | ".join(cells) + f" | {btxt} |")
                rp = os.path.join(d, "risk.csv")
                if os.path.exists(rp):
                    rk = pd.read_csv(rp, index_col=0, encoding="utf-8-sig")
                    for head in rk.index:
                        r = rk.loc[head]
                        risk_rows.append((b, p, head, r))
        emit("\nMONDRIAN_BEST = Mondrian 族中该段联合 WGCE 最低的划分。")

        emit("\n### 【三】实验 5：风险头质量\n")
        emit("| 基础缓存 | 期间 | 风险头 | PR-AUC | 基准事件率 | Brier | 组内事件率 | 组外事件率 | 组占比 |")
        emit("|---|---|---|---|---|---|---|---|---|")
        for b, p, head, r in risk_rows:
            if not r.get("active_share"):
                emit(f"| {b} | {p} | {head} | 未启用 | | | | | |")
                continue
            emit(f"| {b} | {p} | {head} | {r['pr_auc']:.3f} | {r['base_rate']:.3f} | {r['brier']:.4f} | "
                 f"{r['event_in_group']:.3f} | {r['event_out_group']:.3f} | {100 * r['group_share']:.1f}% |")

        emit("\n### 【四】敏感性（R47：重新选参、80% / 95% 水平、单种子；仅主骨干完整版）\n")
        emit("| 期间 | 运行 | 名义 | 主算法 PICP | 主算法联合 WGCE / 联合平均偏差 | 最好非主算法对照（联合 WGCE） |")
        emit("|---|---|---|---|---|---|")
        for p in periods:
            tags = {}
            pat = re.compile(rf"^bench_deep_tft_full@(.+)_{m}_scaled_{p}_(\d{{8}}_\d{{6}})$")
            for d in glob.glob(os.path.join(RUNS, f"bench_deep_tft_full@*_{m}_scaled_{p}_*")):
                mm = pat.match(os.path.basename(d))
                if mm and (mm.group(1) not in tags or mm.group(2) > tags[mm.group(1)][0]):
                    tags[mm.group(1)] = (mm.group(2), d)                       # 同一标签取时间戳最新的
            tags = {k: v[1] for k, v in tags.items()}
            for tg, d in sorted(tags.items()):
                s_ = pd.read_csv(os.path.join(d, "summary.csv"), index_col=0, encoding="utf-8-sig")
                man = json.load(open(os.path.join(d, "manifest.json"), encoding="utf-8"))
                others = [x for x in ["shrink[G_D+G_L]", "aci_asym", "brusaferri", "cpid_tuned"] + MONDRIAN
                          if x in s_.index]
                bo = min(others, key=lambda x: s_.loc[x, "wgce_joint"])
                r = s_.loc["main[G_D+G_L]"]
                emit(f"| {p} | @{tg} | {1 - man.get('alpha', 0.1):.0%} | {100 * r['picp']:.1f}% | "
                     f"{100 * r['wgce_joint']:.1f} / {100 * r['joint_mean']:.1f} | {bo} {100 * s_.loc[bo, 'wgce_joint']:.1f} |")

    kind = "test" if periods == ["test"] else "preview"
    path = os.path.join(RUNS, f"{kind}_summary_{_dt.datetime.now():%Y%m%d_%H%M%S}.md")
    os.makedirs(RUNS, exist_ok=True)
    title = "测试期结果汇总" if kind == "test" else "实验 3–5 预览结果汇总（只含校准开发期与暖启动期）"
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# {title}\n" + "\n".join(out) + "\n")
    print(f"\n已保存 → {os.path.relpath(path, E1.ROOT)}")


if __name__ == "__main__":
    main()
