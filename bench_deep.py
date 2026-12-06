"""
bench_deep.py — 实验 3、4、5：在深度基础预测缓存上评估校准层（v9.4 R30、R32、R33；v9.5 R35）
==========================================================================================
    python bench_deep.py --market DE --base tcn_full --period calib
    python bench_deep.py --market DE --base tcn_full --period warmup
    python bench_deep.py --market ES --base tft_full --period warmup
    python bench_deep.py --market DE --base tcn_sg   --period warmup      # 实验 5：stop-grad 版

同一份基础缓存上比较（校准参数沿用 LEAR-QRA 冻结值，R30 (c)；cpid 选参版沿用 bench_ext 冻结值）：
  raw                 基础预测的原始 5% / 95% 分位
  rolling_cqr_asym、aci_asym
  mondrian_*          冻结的 4 种划分（Mondrian 族）
  shrink[G_D+G_L]     收缩对照，组族与主算法相同（R30 (a)）
  mvp_pooled_asym     G_D（实验 4 的 MVP 行）
  main[G_D+G_L]       完整方案A：主算法 + 学习组
  main[G_D]           实验 4：只用事前物理组
  main[G_D+规则]      实验 5：用简单规则代替风险头（R32 (b)）
  brusaferri          cpid，作者默认参数；cpid_tuned 为 LEAR-QRA 上的选参版
学习组 G_L 由基础缓存自己的风险头给出（groups_learned.py，含 R35 的漂移检查）。

主指标（R30 (b)）：{24 小时} ∪ G_D 上的联合 WGCE 与联合平均偏差；G_L 各组覆盖为次要指标；G_E 为外部检验。
实验 5 的风险头指标：各风险输出的 PR-AUC（平均精度）、Brier、学习组内外的事件率、各组月均占比与漂移标记比例。
降级 B（R11、R30 (a)）：基础缓存为主骨干的完整版时才作判定；非测试期只作预览。
敏感性选项（v9.11 R47；带任一选项时运行目录名带 @ 标签，不作降级 B 判定）：
  --params retuned   校准参数改用 bench_base.py tune --base <缓存> 在该缓存上重新选出的值（R30 (c) 的敏感性）；
                     重新选参文件中没有的方法沿用冻结值并注明
  --alpha 0.2 / 0.05 80% / 95% 名义水平：基础区间取 q(α/2)、q(1−α/2)，各方法沿用 α = 0.1 的冻结参数（R47 (4)）
  --seed k           种子敏感性（R31 (e)）：基础分位与风险概率改用第 k 个种子的单独输出；只在 90% 水平上可用；
                     单种子没有回算，学习组不做漂移检查
  --top 0.1 / 0.3    学习组与规则组的秩阈值比例（默认 20%；实验 6 的敏感性）
  --kappa-mult m     收缩对照的 κ 乘以 m（实验 6）
  --n-min k          Mondrian 族的单元样本量门槛 n_min（默认 30；实验 6；主算法不使用该门槛）
其他输出：
  --save-lu          把各方法的区间与真实价格存为 lu.npz，供 battery.py（实验 7）使用
  --info-set conservative  保守信息集（R33 (e)；运行目录带 @cons 标签），基础缓存须先用同一信息集生成
  按年份拆分（实验 6）：评估区间与 2021H2、2022、2023、2024、2025 前三季度有交集时，逐段另算主要指标（subperiods.csv）
  共形修正量 |c−1|（实验 5，H3）：c 为校准后区间每一侧相对基础区间该侧宽度的倍数，取两侧与全部有效时段的平均
其他名义水平的实现：锁定模块中校准函数的 alpha 是定义时固定的默认值，这里显式传入；评估函数在运行时读取
exp1.ALPHA 与 calib.interval_score，运行期间临时覆盖、结束后恢复。锁定文件本身不改。
只导入锁定模块，不修改它们；测试期需要 --confirm-test。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import functools
import json
import os

import numpy as np
import pandas as pd

import calib as K
import calib_ext as X
import evalstats as ES
import exp1 as E1
import groups_learned as GL
import run_tft as RT
import cache as C
from bench_base import retuned_path
from bench_ext import check_lock, freeze_path as cpid_path

MAIN = E1.MAIN
MONDRIAN = ["mondrian_asym", "mondrian_vol_asym", "mondrian_ramp_asym", "mondrian_netimp_asym"]
AUTHOR = {"lr": X.CPID_DEFAULT["lr"], "KI": X.CPID_DEFAULT["KI"]}


def _cal_groups(D, extra=None):
    g = {k: D["G"][k] for k in E1.CAL_AXES if k in D["G"]}
    g.update(extra or {})
    return g


def average_precision(p, z):
    o = np.argsort(-p, kind="mergesort")
    z = z[o]
    if z.sum() == 0:
        return float("nan")
    tp = np.cumsum(z)
    prec = tp / np.arange(1, len(z) + 1)
    return float((prec * z).sum() / z.sum())


def risk_metrics(P, Z, member, valid):
    """P、Z、member、valid 为 (n,24)。返回 PR-AUC、Brier、事件率（全体 / 组内 / 组外）、组占比。"""
    m = valid & np.isfinite(P)
    if m.sum() == 0:
        return {"active_share": 0.0}
    p, z = P[m], Z[m]
    g = member[m]
    return {"active_share": float(m.mean()), "pr_auc": average_precision(p, z), "base_rate": float(z.mean()),
            "brier": float(np.mean((p - z) ** 2)), "event_in_group": float(z[g].mean()) if g.any() else np.nan,
            "event_out_group": float(z[~g].mean()) if (~g).any() else np.nan, "group_share": float(g.mean())}


def cal(name, prm, D, score, s, alpha, groups=None, n_min=None):
    """与 exp1.run_method 相同的分派，但显式传入名义水平 alpha（锁定模块的默认值固定为 0.1）。"""
    p = dict(prm)
    sc = E1.make_score(D, score, name)
    gd = _cal_groups(D)
    if name in ("rolling_cqr_asym", "aci_asym"):
        return K.calibrate(name.replace("_cqr", "").replace("_asym", ""), sc, start=s, alpha=alpha, **p)
    if name in E1._PART:
        if n_min is not None:
            p["n_min"] = n_min
        return K.calibrate("mondrian", sc, start=s, part=E1._PART[name](D["G"]), alpha=alpha, **p)
    if name == "mvp_pooled_asym":
        return K.calibrate("mvp", sc, start=s, groups=gd, mode="pooled", horizon=D["horizon"], seed=0,
                           alpha=alpha, **p)
    if name == "shrink_asym":
        return K.calibrate("shrink", E1.make_score(D, score, "shrink_asym"), start=s, groups=groups or gd,
                           alpha=alpha, **p)
    if name == MAIN:
        return K.calibrate("mgoqt_pooled", E1.make_score(D, score, MAIN), start=s, groups=groups or gd,
                           gamma_hour=p.pop("gamma_hour"), gamma_group=p.pop("gamma_group"), alpha=alpha, **p)
    raise ValueError(name)


YEARS = [("2021H2", "2021-07-01", "2021-12-31"), ("2022", "2022-01-01", "2022-12-31"),
         ("2023", "2023-01-01", "2023-12-31"), ("2024", "2024-01-01", "2024-12-31"),
         ("2025Q1-3", "2025-01-01", "2025-09-30")]


def correction_size(L, U, D, a, e):
    """共形修正量：每一侧 c = 校准后到中位数的距离 / 基础区间该侧到中位数的距离，返回两侧 |c − 1| 的平均。"""
    med, lo, hi = D["med"][a:e], D["lo"][a:e], D["hi"][a:e]
    eps = D.get("eps", 1e-6)
    ok = D["G"]["全样本"][a:e] & np.isfinite(L[a:e]) & np.isfinite(U[a:e])
    c_lo = (med - L[a:e]) / np.maximum(med - lo, eps)
    c_hi = (U[a:e] - med) / np.maximum(hi - med, eps)
    return float(np.mean(np.r_[np.abs(c_lo[ok] - 1), np.abs(c_hi[ok] - 1)]))


def subperiod_windows(days, ea, ee):
    out = []
    for name, lo, hi in YEARS:
        idx = np.flatnonzero((days[ea:ee] >= pd.Timestamp(lo)) & (days[ea:ee] <= pd.Timestamp(hi)))
        if len(idx):
            out.append((name, ea + idx[0], ea + idx[-1] + 1))
    return out


def variant_tag(a):
    parts = []
    if abs(a.alpha - K.ALPHA) > 1e-12:
        parts.append(f"a{round(100 * (1 - a.alpha))}")
    if a.params == "retuned":
        parts.append("retuned")
    if a.seed is not None:
        parts.append(f"s{a.seed}")
    if abs(a.top - GL.TOP) > 1e-12:
        parts.append(f"top{round(100 * a.top)}")
    if abs(a.kappa_mult - 1.0) > 1e-12:
        parts.append(f"kappa{a.kappa_mult:g}")
    if a.n_min is not None:
        parts.append(f"nmin{a.n_min}")
    if a.info_set != "snapshot":
        parts.append("cons")
    return "@" + "_".join(parts) if parts else ""


def load_params(a, fz, fb):
    """返回 (方法参数, cpid 选参版参数, 说明)。"""
    if a.params == "frozen":
        return dict(fz["chosen"]), dict(fb["chosen"]), "LEAR-QRA 冻结值（R30 (c)）"
    p = retuned_path(a.base, a.market, a.score)
    if not os.path.exists(p):
        raise SystemExit(f"没有 {p}：先运行 python bench_base.py tune --market {a.market} --base {a.base}")
    rt = json.load(open(p, encoding="utf-8"))
    chosen = dict(fz["chosen"])
    missing = [m for m in chosen if m not in rt["chosen"]]
    chosen.update(rt["chosen"])
    note = f"在 {a.base} 上重新选参（{rt.get('frozen_at', '?')}）"
    if missing:
        note += f"；{', '.join(missing)} 沿用冻结值"
    return chosen, dict(rt["cpid_chosen"]), note


def cache_arrays(market, base, days, cols, info_set="snapshot"):
    """把缓存中的若干列对齐到 days × 24。"""
    c = C.read(market, info_set, base)
    idx = pd.DatetimeIndex(days)
    pos = idx.get_indexer(pd.to_datetime(c["target_date"]))
    ok = pos >= 0
    out = {}
    for col in cols:
        if col not in c.columns:
            raise SystemExit(f"{base} 缓存中没有列 {col}")
        A = np.full((len(idx), 24), np.nan)
        A[pos[ok], c["hour"].to_numpy()[ok]] = c[col].to_numpy(float)[ok]
        out[col] = A
    return out


def run(a):
    if a.seed is not None and abs(a.alpha - K.ALPHA) > 1e-12:
        raise SystemExit("单种子输出只存了 5% / 50% / 95% 分位，种子敏感性只能在 90% 水平上做")
    old = (E1.ALPHA, K.interval_score)
    if abs(a.alpha - K.ALPHA) > 1e-12:
        E1.ALPHA = a.alpha
        K.interval_score = functools.partial(old[1], alpha=a.alpha)
    try:
        return _run(a)
    finally:
        E1.ALPHA, K.interval_score = old


def _run(a):
    if a.period == "test" and not a.confirm_test:
        raise SystemExit("测试期结果只在全部设置冻结后查看一次。确认后加 --confirm-test。")
    check_lock(a.market)
    pf, pb = E1.freeze_path(a.market, a.score), cpid_path(a.market, a.score)
    for p in (pf, pb):
        if not os.path.exists(p):
            raise SystemExit(f"没有 {p}")
    fz, fb = json.load(open(pf, encoding="utf-8")), json.load(open(pb, encoding="utf-8"))
    chosen, cpid_chosen, pnote = load_params(a, fz, fb)
    alpha = a.alpha
    tag = variant_tag(a)
    D0 = E1.load_data(a.market, info_set=a.info_set, method=a.base)
    s = D0["bounds"]["calib"][0]
    ea, ee = D0["bounds"][a.period]
    D = dict(E1.cut(D0, ee))
    y, G, days = D["y"], D["G"], D0["days"]
    exists = G["全样本"]
    if abs(alpha - K.ALPHA) > 1e-12:                                  # 其他名义水平：换基础区间的两端
        lo_c, hi_c = C.qcol(round(alpha / 2, 4)), C.qcol(round(1 - alpha / 2, 4))
        arr = cache_arrays(a.market, a.base, days[:ee], [lo_c, hi_c], info_set=a.info_set)
        D["lo"], D["hi"] = arr[lo_c], arr[hi_c]
    if a.seed is not None:                                            # 单种子：换基础分位
        cols = [f"{C.qcol(t)}_s{a.seed}" for t in (0.05, 0.5, 0.95)]
        arr = cache_arrays(a.market, a.base, days[:ee], cols, info_set=a.info_set)
        D["lo"], D["med"], D["hi"] = (arr[c] for c in cols)
    print(f"实验 3–5  基础缓存 {a.base}  {a.market}  信息集 {a.info_set}  分数 {a.score}  {a.period}  "
          f"{days[ea].date()}..{days[ee - 1].date()}  名义 {1 - alpha:.0%}  参数：{pnote}"
          + (f"  种子 {a.seed}" if a.seed is not None else ""))

    # ---------------- 学习组与规则组（只用发布时可得的信息）
    Ph, Pn, ver, bc = GL.from_cache(a.market, a.base, days[:ee], info_set=a.info_set)
    if a.seed is not None:
        arr = cache_arrays(a.market, a.base, days[:ee], [f"p_high_s{a.seed}", f"p_neg_s{a.seed}"], info_set=a.info_set)
        Ph, Pn, bc = arr[f"p_high_s{a.seed}"], arr[f"p_neg_s{a.seed}"], None
    GLg, flags = GL.learned_groups(Ph, Pn, ver, {k: G[k] for k in ("高波动", "低残余负荷")}, exists, bc, top=a.top)
    RG, _ = GL.rule_groups(D["lo"], D["hi"], ver, exists, top=a.top)
    GLn = {f"[G_L] {k}": v for k, v in GLg.items()}
    RGn = {f"[规则] {k}": v for k, v in RG.items()}
    Gall = {**G, **GLn, **RGn}
    boots = E1.boot_sets(ee - ea, a.n_boot, a.block)

    runs = {"raw": lambda: (D["lo"].copy(), D["hi"].copy(), {})}
    for m in ["rolling_cqr_asym", "aci_asym"] + MONDRIAN + ["mvp_pooled_asym"]:
        runs[m] = (lambda m=m: cal(m, chosen[m], D, a.score, s, alpha, n_min=a.n_min))
    shrink_prm = {**chosen["shrink_asym"], "kappa": chosen["shrink_asym"]["kappa"] * a.kappa_mult}
    runs["shrink[G_D+G_L]"] = lambda: cal("shrink_asym", shrink_prm, D, a.score, s, alpha, _cal_groups(D, GLg))
    runs["main[G_D+G_L]"] = lambda: cal(MAIN, chosen[MAIN], D, a.score, s, alpha, _cal_groups(D, GLg))
    runs["main[G_D]"] = lambda: cal(MAIN, chosen[MAIN], D, a.score, s, alpha, _cal_groups(D))
    runs["main[G_D+规则]"] = lambda: cal(MAIN, chosen[MAIN], D, a.score, s, alpha, _cal_groups(D, RG))
    runs["brusaferri"] = lambda: X.calibrate_cpid(E1.make_score(D, a.score, "cpid"), start=s, alpha=alpha, **AUTHOR)
    runs["cpid_tuned"] = lambda: X.calibrate_cpid(E1.make_score(D, a.score, "cpid"), start=s, alpha=alpha,
                                                  **cpid_chosen)

    LU, table, summ, tests = {}, {}, {}, {}
    for name, fn in runs.items():
        L, U, _ = fn()
        LU[name] = (L, U)
        table[name], summ[name] = E1.evaluate(L, U, y, Gall, ea, ee, boots=boots)
        summ[name]["corr"] = correction_size(L, U, D, ea, ee) if name != "raw" else 0.0
        valid = exists[ea:ee] & np.isfinite(L[ea:ee])
        tests[name] = ES.hourly_coverage_tests(L[ea:ee], U[ea:ee], y[ea:ee], valid, alpha)
    ms = list(LU)

    show = [g for g in E1.GD if g in G] + list(GLn) + list(RGn) + [g for g in E1.GE if g in G]
    pick = ["raw", "aci_asym", "mondrian_asym", "shrink[G_D+G_L]", "main[G_D]", "main[G_D+规则]", "main[G_D+G_L]",
            "brusaferri"]
    print(f"\n各组 PICP（名义 {1 - E1.ALPHA:.0%}），括号内为 {a.block} 天块 bootstrap 95% 区间")
    print(f"{'组':22s}{'n':>7s}" + "".join(f"{m:>19s}" for m in pick))
    for g in show:
        n = table[pick[0]][g].get("n", 0)
        cells = [f"{table[m][g]['picp']:6.1%}({table[m][g]['ci_lo']:.0%},{table[m][g]['ci_hi']:.0%})"
                 if table[m][g].get("n") else "—" for m in pick]
        print(f"{g:22s}{n:>7d}" + "".join(f"{c:>19s}" for c in cells))

    print("\n【总览】★ 主指标 = {24 小时} ∪ G_D（R30 (b)）；G_L 列为学习组上的最大偏差（次要指标）")
    print(f"{'方法':20s}{'PICP':>7s}{'MPIW':>8s}{'IS':>8s}{'逐小时':>7s}{'G_D':>7s}{'联合★':>7s}{'联合均':>7s}"
          f"{'G_L':>7s}{'G_E':>7s}{'K':>6s}")
    for m in ms:
        sm = summ[m]
        gl = max((abs(table[m][g]["picp"] - (1 - E1.ALPHA)) for g in GLn if table[m][g].get("n")), default=np.nan)
        print(f"{m:20s}{sm['picp']:7.1%}{sm['mpiw']:8.2f}{sm['is']:8.2f}{sm['wgce_hour']:7.1%}{sm['wgce_gd']:7.1%}"
              f"{sm['wgce_joint']:7.1%}{sm['joint_mean']:7.1%}{gl:7.1%}{sm['wgce_ge']:7.1%}"
              f"{tests[m]['kupiec']:>4d}/24")

    # ---------------- 实验 5：风险头质量与学习组
    A = RT.build_arrays(a.market, info_set=a.info_set, verbose=False)
    pos = pd.DatetimeIndex(A["days"]).get_indexer(days[ea:ee])
    ok_rows = pos >= 0
    u = np.full((ee - ea, 24), np.nan)
    u[ok_rows] = A["XF"][pos[ok_rows], :, A["u_idx"]]
    yy = y[ea:ee]
    with np.errstate(invalid="ignore"):
        Zh, Zn = (yy > u).astype(float), (yy < 0).astype(float)
    vh = exists[ea:ee] & np.isfinite(yy) & np.isfinite(u)
    vn = exists[ea:ee] & np.isfinite(yy)
    risk = {"high": risk_metrics(Ph[ea:ee], Zh, GLg["高价风险"][ea:ee], vh),
            "neg": risk_metrics(Pn[ea:ee], Zn, GLg["负价风险"][ea:ee], vn)}
    print("\n【实验 5】风险头与学习组（评估期内）")
    for k, r in risk.items():
        if r.get("active_share", 0) == 0:
            print(f"  {k:5s} 风险头在评估期内未启用")
            continue
        print(f"  {k:5s} 启用占比 {r['active_share']:5.1%}  PR-AUC {r['pr_auc']:.3f}（基准事件率 {r['base_rate']:.3f}）"
              f"  Brier {r['brier']:.4f}  组内事件率 {r['event_in_group']:.3f}  组外 {r['event_out_group']:.3f}"
              f"  组占比 {r['group_share']:5.1%}")
    for k, f in flags.items():
        print(f"  漂移标记（{k}）：评估期内 {f[ea:ee].mean():.1%} 的交付时段沿用稳定阈值")
    print("  共形修正量 |c−1|（H3）：" + "  ".join(f"{m} {summ[m]['corr']:.3f}"
                                              for m in ("main[G_D+G_L]", "main[G_D]", "aci_asym", "brusaferri")))
    sizes = GL.group_sizes({**GLg, **RG}, days[:ee])
    sizes = sizes[sizes.index >= days[ea].to_period("M").to_timestamp()]
    print("  各组月均占比：" + "  ".join(f"{c} {sizes[c].mean():.1%}" for c in sizes.columns))

    # ---------------- 成对比较与降级 B
    print(f"\n成对比较：main[G_D+G_L] − 对照（{a.block} 天块 bootstrap；* = 区间不含 0）")
    best_m = min(MONDRIAN, key=lambda m: summ[m]["wgce_joint"])
    rows = []
    for other in ("shrink[G_D+G_L]", best_m, "main[G_D]", "main[G_D+规则]", "brusaferri", "cpid_tuned", "raw"):
        r = E1.paired_compare(LU["main[G_D+G_L]"], LU[other], y, G, ea, ee, boots)
        print(f"  vs {other}")
        for k, lab in (("joint", "联合 WGCE"), ("joint_mean", "联合平均偏差"), ("is", "IS"), ("mpiw", "MPIW")):
            d, lo_, hi_ = r[k]
            fmt = (lambda v: f"{v:+.2f}") if k in ("is", "mpiw") else (lambda v: f"{v:+.1%}")
            print(f"    Δ{lab:12s} {fmt(d):>8s}  ({fmt(lo_)}, {fmt(hi_)}){'*' if not (lo_ <= 0 <= hi_) else ' '}")
            rows.append({"vs": other, "metric": k, "diff": d, "lo": lo_, "hi": hi_})
        st, pv, _ = r["dm"]
        print(f"    DM（日均 IS）   统计量 {st:+.2f}  p = {pv:.3f}")
    mb = os.path.join(E1.SPLITS, "main_backbone.json")
    main_base = f"{json.load(open(mb, encoding='utf-8'))['main'].lower()}_full" if os.path.exists(mb) else None
    b_rule = None
    if tag:
        print(f"\n降级 B：本次为敏感性运行（{tag}），不作判定")
    else:
        comp = min([best_m, "shrink[G_D+G_L]"], key=lambda m: summ[m]["wgce_joint"])
        rb = E1.paired_compare(LU["main[G_D+G_L]"], LU[comp], y, G, ea, ee, boots)
        gap = summ[comp]["wgce_joint"] - summ["main[G_D+G_L]"]["wgce_joint"]
        jm, jlo, jhi = rb["joint_mean"]
        trig = gap < 0.02 or (jlo <= 0 <= jhi)
        ptag = "" if a.period == "test" else "  ——预览，非正式判定"
        who = "（主骨干，按 R30 (a) 判定）" if a.base == main_base else "（非主骨干，仅供参考）"
        print(f"\n降级 B{who}：main[G_D+G_L] vs 较强对照 {comp}")
        print(f"  联合 WGCE 差距 {gap:+.1%}   联合平均偏差差值 {jm:+.1%}（{jlo:+.1%}, {jhi:+.1%}）  "
              f"结论：{'触发 B' if trig else '不触发 B'}{ptag}")
        b_rule = {"comp": comp, "gap": gap, "joint_mean": [jm, jlo, jhi], "triggered": bool(trig),
                  "is_main_backbone": a.base == main_base}

    run_dir = os.path.join(E1.ROOT, "data", "meta", "runs",
                           f"bench_deep_{a.base}{tag}_{a.market}_{a.score}_{a.period}_{_dt.datetime.now():%Y%m%d_%H%M%S}")
    os.makedirs(run_dir, exist_ok=True)
    pd.DataFrame(summ).T.to_csv(os.path.join(run_dir, "summary.csv"), encoding="utf-8-sig")
    wins = subperiod_windows(days, ea, ee)
    if len(wins) > 1:
        rows_y = []
        print("\n按年份拆分（实验 6）：联合 WGCE ★ / 联合平均偏差 / PICP")
        keys = ["main[G_D+G_L]", "main[G_D]", best_m, "shrink[G_D+G_L]", "aci_asym", "brusaferri", "raw"]
        print(f"  {'区间':10s}" + "".join(f"{k:>24s}" for k in keys))
        for wn, wa, we in wins:
            cells = []
            for k in keys:
                _, sm = E1.evaluate(*LU[k], y, G, wa, we)
                rows_y.append({"window": wn, "method": k, **{q: sm[q] for q in ("picp", "wgce_joint", "joint_mean",
                                                                               "wgce_gd", "wgce_hour", "mpiw", "is")}})
                cells.append(f"{sm['wgce_joint']:.1%} / {sm['joint_mean']:.1%} / {sm['picp']:.1%}")
            print(f"  {wn:10s}" + "".join(f"{c:>24s}" for c in cells))
        pd.DataFrame(rows_y).to_csv(os.path.join(run_dir, "subperiods.csv"), index=False, encoding="utf-8-sig")
    if a.save_lu:
        GE = {k: G[k][ea:ee] for k in E1.GE if k in G}
        np.savez_compressed(os.path.join(run_dir, "lu.npz"), methods=np.array(list(LU)),
                            L=np.stack([LU[k][0][ea:ee] for k in LU]), U=np.stack([LU[k][1][ea:ee] for k in LU]),
                            med=D["med"][ea:ee], y=y[ea:ee], exists=exists[ea:ee],
                            days=np.array(days[ea:ee].values.astype("datetime64[D]")),
                            ge_names=np.array(list(GE)), ge=np.stack(list(GE.values())) if GE else np.zeros((0,)))
    pd.DataFrame([{"method": m, "group": g, **{k: v for k, v in r.items() if np.isscalar(v)}}
                  for m, t in table.items() for g, r in t.items()]).to_csv(
        os.path.join(run_dir, "groups.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(rows).to_csv(os.path.join(run_dir, "paired.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(risk).T.to_csv(os.path.join(run_dir, "risk.csv"), encoding="utf-8-sig")
    sizes.to_csv(os.path.join(run_dir, "group_sizes.csv"), encoding="utf-8-sig")
    json.dump({"base": a.base, "market": a.market, "info_set": a.info_set, "score": a.score, "period": a.period,
               "alpha": alpha,
               "params": a.params, "params_note": pnote, "seed": a.seed, "tag": tag, "b_rule": b_rule,
               "run_at": _dt.datetime.now().isoformat(timespec="seconds")},
              open(os.path.join(run_dir, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n结果 → {os.path.relpath(run_dir, E1.ROOT)}")
    return summ, risk


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", default="DE")
    ap.add_argument("--base", default="tft_full")
    ap.add_argument("--score", default="scaled", choices=["scaled", "additive"])
    ap.add_argument("--period", default="calib", choices=["calib", "warmup", "test"])
    ap.add_argument("--block", type=int, default=7)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--confirm-test", action="store_true")
    ap.add_argument("--params", default="frozen", choices=["frozen", "retuned"])
    ap.add_argument("--alpha", type=float, default=K.ALPHA, choices=[0.10, 0.20, 0.05])
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--top", type=float, default=GL.TOP, choices=[0.10, 0.20, 0.30])
    ap.add_argument("--kappa-mult", type=float, default=1.0, choices=[0.5, 1.0, 2.0])
    ap.add_argument("--n-min", type=int, default=None, choices=[15, 30, 60])
    ap.add_argument("--save-lu", action="store_true")
    ap.add_argument("--info-set", default="snapshot", choices=["snapshot", "conservative"],
                    help="保守信息集（R33 (e)）：基础缓存、组定义与学习组都取自该信息集，校准参数仍为冻结值")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
