"""
audit_ga.py — G_A 审计交集上的覆盖检查（只导入已冻结的 exp1 / calib，不改动任何锁定文件）
========================================================================================
    python audit_ga.py --market DE --period calib
    python audit_ga.py --market DE --period warmup
    python audit_ga.py --market ES --period calib          # ES 完成 tune 之后

动机（仿真实验 2，S4 / S4-K5）：主算法的阈值 = 小时项 + Σ 组项，是可加的。它对交给它的
每个组都校准得很好，但表示不了「两个轴同时出现时的额外风险」——σ 在交集上超可加时，
交集欠覆盖、只落在一个轴上的格子过覆盖。方案 5.3 把三个纯物理交集定为 G_A 审计交集，
只评估、不参与校准。本脚本在两个预览期上回答：真实数据里 G_A 交集有没有 S4 式的缺口？

输出
    【一】三个 G_A 交集的 PICP（7 天块 bootstrap 95% 区间）与宽度，各方法并列；
    【二】每对轴的 2×2 格（都不在 / 只在 A / 只在 B / A∩B），对应仿真的机制图；
    【三】探索臂与主算法的成对比较：G_A 各组 PICP 差、扩展联合平均偏差差（块 bootstrap）。

探索臂 mgoqt_dual_ga：主算法的组族（5 个 G_D 轴）再加 3 个 G_A 交集，沿用主算法的冻结参数，
不另选参。它不是候选方法（候选集已按 v9 R12 冻结），只用于判断「把交集放进组族」在真实数据
上是否有必要；是否把它登记为次要分析，须在打开测试期之前写进修订记录。
测试期需要 --confirm-test，与 exp1 相同。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os

import numpy as np
import pandas as pd

import calib as K
import exp1 as E1
import make_table1 as MT

ALPHA = E1.ALPHA
MAIN = E1.MAIN
ARM = "mgoqt_dual_ga"
METHODS = ["rolling_cqr_asym", "aci_asym", "mondrian_asym", "shrink_asym", "mvp_pooled_asym", MAIN]


def ga_masks(G):
    """三个 G_A 交集（make_table1.OVERLAPS），以及每对轴的 2×2 格。"""
    ex = G["全样本"]
    ga, cells = {}, {}
    for a, b in MT.OVERLAPS:
        if a not in G or b not in G:
            print(f"  （缺少 {a} 或 {b}，跳过该交集）")
            continue
        A, B = G[a] & ex, G[b] & ex
        name = f"{a}∩{b}"
        ga[name] = A & B
        cells[name] = {"都不在": ex & ~A & ~B, f"只在{a}": A & ~B, f"只在{b}": ~A & B, "交集": A & B}
    return ga, cells


def run_arm(D, prm, s, ga):
    sc = E1.make_score(D, "scaled", MAIN)
    groups = {k: D["G"][k] for k in E1.CAL_AXES if k in D["G"]}
    groups.update(ga)
    p = dict(prm)
    return K.calibrate("mgoqt_pooled", sc, start=s, groups=groups,
                       gamma_hour=p.pop("gamma_hour"), gamma_group=p.pop("gamma_group"), **p)


def day_counts(L, U, y, masks, a, e):
    """每天、每个掩码的覆盖数与样本数（块 bootstrap 用）。"""
    cov = (L[a:e] <= y[a:e]) & (y[a:e] <= U[a:e])
    v = np.isfinite(L[a:e])
    Cc = np.stack([(cov & m[a:e] & v).sum(1) for m in masks], 1).astype(float)
    N = np.stack([(m[a:e] & v).sum(1) for m in masks], 1).astype(float)
    return Cc, N


def audit(D, fz, s, ea, ee, boots, with_arm=True):
    y, G = D["y"], D["G"]
    ga, cells = ga_masks(G)
    LU = {}
    for m in METHODS:
        L, U, _ = E1.run_method(m, fz["chosen"][m], D, "scaled", s, ea)
        LU[m] = (L, U)
    if with_arm:
        L, U, _ = run_arm(D, fz["chosen"][MAIN], s, ga)
        LU[ARM] = (L, U)

    Gall = dict(G)
    Gall.update(ga)
    for pair, cs in cells.items():
        for c, m in cs.items():
            Gall[f"{pair}|{c}"] = m
    table, summ = {}, {}
    for m, (L, U) in LU.items():
        table[m], summ[m] = E1.evaluate(L, U, y, Gall, ea, ee, boots=boots)

    # 扩展联合集合：{24 小时} ∪ G_D ∪ G_A
    gd = [g for g in E1.GD if g in G]
    hours = [np.eye(24, dtype=bool)[h][None, :].repeat(len(y), 0) & G["全样本"] for h in range(24)]
    ext_masks = hours + [G[g] for g in gd] + list(ga.values())
    ext = {}
    for m, (L, U) in LU.items():
        Cc, N = day_counts(L, U, y, ext_masks, ea, ee)
        ext[m] = (Cc, N)
        p = Cc.sum(0) / np.maximum(N.sum(0), 1)
        dev = np.abs(p - (1 - ALPHA))
        summ[m]["ext_joint"] = float(dev.max())
        summ[m]["ext_mean"] = float(dev.mean())

    pair = None
    if with_arm:
        k0 = 24 + len(gd)
        ca, na = ext[ARM]
        cb, nb = ext[MAIN]

        def stat(idx):
            pa = ca[idx].sum(0) / np.maximum(na[idx].sum(0), 1)
            pb = cb[idx].sum(0) / np.maximum(nb[idx].sum(0), 1)
            da, db = np.abs(pa - (1 - ALPHA)), np.abs(pb - (1 - ALPHA))
            return np.r_[pa[k0:] - pb[k0:], da.mean() - db.mean(), da[:k0].mean() - db[:k0].mean()]

        base = stat(np.arange(ee - ea))
        bs = np.array([stat(b) for b in boots])
        lo, hi = np.quantile(bs, [0.025, 0.975], axis=0)
        labels = [f"PICP {g}" for g in ga] + ["扩展联合平均偏差（小时∪G_D∪G_A）", "原联合平均偏差（小时∪G_D）"]
        pair = pd.DataFrame({"量": labels, "差值": base, "lo": lo, "hi": hi})
    return ga, cells, table, summ, pair


def report(ga, cells, table, summ, pair, block):
    ms = list(table)
    pct = lambda r: (f"{r['picp']:6.1%}({r['ci_lo']:.0%},{r['ci_hi']:.0%})"   # noqa: E731
                     if r.get("n") and "ci_lo" in r else f"{'—':>16s}")
    print(f"\n【一】G_A 交集：PICP（{block} 天块 bootstrap 95% 区间），名义 {1 - ALPHA:.0%}")
    print(f"{'组':22s}{'n':>7s}" + "".join(f"{m:>20s}" for m in ms))
    for g in ga:
        n = table[ms[0]][g].get("n", 0)
        print(f"{g:22s}{n:>7d}" + "".join(f"{pct(table[m][g]):>20s}" for m in ms))
    print(f"{'  宽度 MPIW':29s}")
    for g in ga:
        print(f"{g:22s}{'':>7s}" + "".join(
            f"{table[m][g].get('mpiw', np.nan):>20.2f}" for m in ms))
    print(f"\n{'':29s}" + "".join(f"{m:>20s}" for m in ms))
    for k, lab in (("wgce_joint", "联合 WGCE（小时∪G_D）"), ("joint_mean", "联合平均偏差"),
                   ("ext_joint", "扩展联合 WGCE（+G_A）"), ("ext_mean", "扩展联合平均偏差"),
                   ("mpiw", "MPIW 全样本")):
        f = (lambda v: f"{v:>20.2f}") if k == "mpiw" else (lambda v: f"{v:>20.1%}")
        print(f"{lab:29s}" + "".join(f(summ[m][k]) for m in ms))

    show = [m for m in ("rolling_cqr_asym", "mondrian_asym", "shrink_asym", MAIN, ARM) if m in table]
    print("\n【二】每对轴的 2×2 格（仿真 S4 的机制图在真实数据上的对应）：PICP / 宽度")
    for p_, cs in cells.items():
        print(f"  {p_}")
        print(f"    {'格':14s}{'n':>7s}" + "".join(f"{m:>22s}" for m in show))
        for c in cs:
            key = f"{p_}|{c}"
            n = table[show[0]][key].get("n", 0)
            row = "".join(f"{table[m][key]['picp']:>13.1%} / {table[m][key]['mpiw']:5.1f}"
                          if table[m][key].get("n") else f"{'—':>22s}" for m in show)
            print(f"    {c:14s}{n:>7d}{row}")
    if pair is not None:
        print(f"\n【三】探索臂 {ARM} 减主算法 {MAIN}（{block} 天块 bootstrap 95% 区间；* = 区间不含 0）")
        for r in pair.itertuples():
            sig = "*" if (r.lo > 0 or r.hi < 0) else " "
            print(f"  {r.量:36s}{r.差值:+7.1%}  ({r.lo:+.1%}, {r.hi:+.1%}) {sig}")
        print("  读法：S4 式缺口存在时，主算法在交集上欠覆盖、探索臂把它拉回，而原联合平均偏差基本不变。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", default="DE")
    ap.add_argument("--period", default="calib", choices=["calib", "warmup", "test"])
    ap.add_argument("--block", type=int, default=7)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--no-arm", action="store_true")
    ap.add_argument("--confirm-test", action="store_true")
    a = ap.parse_args()
    if a.period == "test" and not a.confirm_test:
        raise SystemExit("测试期结果只在全部设置冻结后查看一次。确认后加 --confirm-test。")

    # 与 exp1 run 同样的冻结检查：锁定的四个文件不得改动，参数文件须与冻结时一致
    if os.path.exists(E1.LOCK):
        lk = json.load(open(E1.LOCK, encoding="utf-8"))
        diff = [f for f in E1.SOURCES if E1._sources().get(f) != lk["sources"].get(f)]
        if diff:
            raise SystemExit(f"候选集冻结后以下代码已改动：{diff}，拒绝运行")
        if a.market == lk["market"] and E1._file_sha(E1.freeze_path(a.market, "scaled")) != lk["params_sha"]:
            raise SystemExit("冻结参数文件与候选集冻结时不同，拒绝运行")
    else:
        print("  （没有 candidate_lock.json：未做冻结检查）")
    p = E1.freeze_path(a.market, "scaled")
    if not os.path.exists(p):
        raise SystemExit(f"没有 {p}：先对 {a.market} 执行 python exp1.py tune --market {a.market}")
    fz = json.load(open(p, encoding="utf-8"))
    D0 = E1.load_data(a.market)
    if D0["meta"]["qra_config_hash"] != fz["data"]["qra_config_hash"]:
        raise SystemExit("QRA 缓存与冻结参数时所用的不是同一套，拒绝运行")
    s = D0["bounds"]["calib"][0]
    ea, ee = D0["bounds"][a.period]
    D = E1.cut(D0, ee)
    days = D0["days"]
    print(f"G_A 审计  {a.market}  {a.period}  {days[ea].date()}..{days[ee - 1].date()}  "
          f"状态起点 {days[s].date()}  块 {a.block} 天 × {a.n_boot}")
    boots = E1.boot_sets(ee - ea, a.n_boot, a.block)
    ga, cells, table, summ, pair = audit(D, fz, s, ea, ee, boots, with_arm=not a.no_arm)
    report(ga, cells, table, summ, pair, a.block)

    run = os.path.join(E1.ROOT, "data", "meta", "runs",
                       f"audit_ga_{a.market}_{a.period}_{_dt.datetime.now():%Y%m%d_%H%M%S}")
    os.makedirs(run, exist_ok=True)
    rows = [{"method": m, "group": g, **{k: v for k, v in r.items() if np.isscalar(v)}}
            for m, t in table.items() for g, r in t.items()]
    pd.DataFrame(rows).to_csv(os.path.join(run, "groups.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(summ).T.to_csv(os.path.join(run, "summary.csv"), encoding="utf-8-sig")
    if pair is not None:
        pair.to_csv(os.path.join(run, "arm_vs_main.csv"), index=False, encoding="utf-8-sig")
    json.dump({"market": a.market, "period": a.period, "block": a.block, "n_boot": a.n_boot,
               "params_file": os.path.relpath(p, E1.ROOT), "main_params": fz["chosen"][MAIN],
               "arm": None if a.no_arm else f"{MAIN} + G_A {list(ga)}，参数沿用主算法",
               "run_at": _dt.datetime.now().isoformat(timespec="seconds")},
              open(os.path.join(run, "manifest.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"\n结果 → {os.path.relpath(run, E1.ROOT)}")


if __name__ == "__main__":
    main()
