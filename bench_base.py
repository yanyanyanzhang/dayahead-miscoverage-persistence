"""
bench_base.py — 换一套基础预测（DDNN 集成缓存）后的领域基准比较
================================================================
    python bench_base.py run  --market DE --period calib                  # 主设定：参数沿用 LEAR-QRA 上的冻结值
    python bench_base.py run  --market DE --period warmup
    python bench_base.py tune --market DE                                 # 敏感性：在 DDNN 缓存上重新选参
    python bench_base.py run  --market DE --period warmup --params retuned
    python bench_base.py run  --market DE --period warmup --score additive

比较对象（都在同一份 DDNN 缓存上，分组与评估与 exp1 完全相同）：
    ddnn_raw        DDNN 集成的原始 5%/95% 分位（Marcjasz 等 2023 的领域基线）
    brusaferri      DDNN 集成 + cpid，作者默认参数 lr = 0.01、KI = 10（Brusaferri 等 2025 原文方法）
    cpid_tuned      DDNN 集成 + cpid，选参版
    rolling_cqr_asym / aci_asym / mondrian_asym / shrink_asym / mvp_pooled_asym   同一校准层对照
    mgoqt_dual_asym 主算法
另报基础预测质量：LEAR-QRA 与 DDNN 两份缓存在相同交付日上的平均 pinball（9 个分位）、原始 90% 覆盖与宽度。

参数规则（v9.2 R24，写定于缓存生成之前）：
  · 主设定 frozen：全部校准方法沿用 LEAR-QRA 上的冻结参数（exp1_calib_<市场>_<口径>.json 与
    bench_ext_<市场>_<口径>.json），在新缓存上不做任何选参——研究者自由度为零；
  · 敏感性 retuned：在 DDNN 缓存的校准开发期上，用 exp1 的同一网格、同一准则（平均 IS）重新选参，
    写入 bench_base_<缓存>_<市场>_<口径>.json，写出后不带 --force 不改写；
  · brusaferri 始终用作者默认参数（这是作者发表的方法本身），不参与任何选参。
不修改任何锁定文件；与 exp1 run 做同样的冻结检查；测试期需要 --confirm-test。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os

import numpy as np
import pandas as pd

import cache as C
import calib as K  # noqa: F401
import calib_ext as X
import evalstats as ES
import exp1 as E1
import lear as L
from bench_ext import GRID as CPID_GRID, GRID_EXT as CPID_EXT, check_lock, freeze_path as cpid_path

REF = ["rolling_cqr_asym", "aci_asym", "mondrian_asym", "shrink_asym", "mvp_pooled_asym", E1.MAIN]
AUTHOR = {"lr": X.CPID_DEFAULT["lr"], "KI": X.CPID_DEFAULT["KI"]}


def retuned_path(base, market, score):
    return os.path.join(E1.SPLITS, f"bench_base_{base}_{market}_{score}.json")


def run_cpid(D, score, s, prm):
    return X.calibrate_cpid(E1.make_score(D, score, "cpid"), start=s, **prm)


def params(a):
    """返回 ({方法: 参数}, cpid 选参版参数, 说明)。"""
    if a.params == "frozen":
        pf, pb = E1.freeze_path(a.market, a.score), cpid_path(a.market, a.score)
        for p in (pf, pb):
            if not os.path.exists(p):
                raise SystemExit(f"没有 {p}：先在 LEAR-QRA 上完成 exp1 tune / bench_ext tune")
        fz, fb = json.load(open(pf, encoding="utf-8")), json.load(open(pb, encoding="utf-8"))
        return {m: fz["chosen"][m] for m in REF}, fb["chosen"], "沿用 LEAR-QRA 上的冻结参数"
    p = retuned_path(a.base, a.market, a.score)
    if not os.path.exists(p):
        raise SystemExit(f"没有 {p}：先执行 python bench_base.py tune --market {a.market} --score {a.score}")
    r = json.load(open(p, encoding="utf-8"))
    return r["chosen"], r["cpid_chosen"], f"在 {a.base} 上重新选参（{r['frozen_at']}）"


def cmd_tune(a):
    check_lock(a.market)
    p = retuned_path(a.base, a.market, a.score)
    if os.path.exists(p) and not a.force:
        raise SystemExit(f"{p} 已冻结；若确需改写，加 --force 并在修订记录中说明")
    D0 = E1.load_data(a.market, method=a.base)
    s, e = D0["bounds"]["calib"]
    D = E1.cut(D0, e)
    days = D0["days"]
    print(f"在 {a.base} 上重新选参（敏感性）  {a.market}  分数 {a.score}  {days[s].date()}..{days[e - 1].date()}")

    def is_of(L_, U_):
        _, sm = E1.evaluate(L_, U_, D["y"], {"全样本": D["G"]["全样本"]}, s, e)
        return sm

    chosen, log = {}, {}
    for m in REF:
        res = []
        for prm in E1.grid_for(m, a.score):
            L_, U_, _ = E1.run_method(m, prm, D, a.score, s, s)
            sm = is_of(L_, U_)
            res.append((sm["is"], prm, sm))
        best = min(res, key=lambda r: r[0])
        chosen[m] = best[1]
        log[m] = [{"params": p_, "is": v, "picp": sm["picp"], "mpiw": sm["mpiw"]} for v, p_, sm in res]
        print(f"  {m:18s} → {json.dumps(best[1])}  IS {best[0]:.2f}")
    res = []
    for prm in CPID_GRID:
        sm = is_of(*run_cpid(D, a.score, s, prm)[:2])
        res.append((sm["is"], prm, sm))
    best = min(res, key=lambda r: r[0])
    if best[1]["lr"] in CPID_EXT["lr"]:
        for ki in (0.0, 10.0):
            prm = {"lr": CPID_EXT["lr"][best[1]["lr"]], "KI": ki}
            sm = is_of(*run_cpid(D, a.score, s, prm)[:2])
            res.append((sm["is"], prm, sm))
        best = min(res, key=lambda r: r[0])
    print(f"  {'cpid':18s} → {json.dumps(best[1])}  IS {best[0]:.2f}")
    rec = {"base": a.base, "market": a.market, "score": a.score, "chosen": chosen, "cpid_chosen": best[1],
           "grid": log, "cpid_grid": [{"params": p_, "is": v} for v, p_, _ in res],
           "criterion": "mean interval score on dev_calib", "data": D0["meta"],
           "frozen_at": _dt.datetime.now().isoformat(timespec="seconds"),
           "note": "v9.2 R24：敏感性设定；主设定沿用 LEAR-QRA 上的冻结参数"}
    json.dump(rec, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=str)
    print(f"已冻结 → {p}")


def cmd_run(a):
    if a.period == "test" and not a.confirm_test:
        raise SystemExit("测试期结果只在全部设置冻结后查看一次。确认后加 --confirm-test。")
    check_lock(a.market)
    chosen, cpid_tuned, note = params(a)
    a.info_set = getattr(a, "info_set", "snapshot")
    D0 = E1.load_data(a.market, info_set=a.info_set, method=a.base)
    s = D0["bounds"]["calib"][0]
    ea, ee = D0["bounds"][a.period]
    D = E1.cut(D0, ee)
    y, G, days = D["y"], D["G"], D0["days"]
    print(f"领域基准  基础缓存 {a.base}  {a.market}  信息集 {a.info_set}  分数 {a.score}  {a.period}  "
          f"{days[ea].date()}..{days[ee - 1].date()}  参数：{note}")
    boots = E1.boot_sets(ee - ea, a.n_boot, a.block)

    LU, table, summ, tests = {}, {}, {}, {}
    runs = [("ddnn_raw", None)] + [(m, chosen[m]) for m in REF]
    runs += [("brusaferri", AUTHOR), ("cpid_tuned", cpid_tuned)]
    for name, prm in runs:
        if name == "ddnn_raw":
            L_, U_ = D["lo"].copy(), D["hi"].copy()
        elif name in ("brusaferri", "cpid_tuned"):
            L_, U_, _ = run_cpid(D, a.score, s, prm)
        else:
            L_, U_, _ = E1.run_method(name, prm, D, a.score, s, ea)
        LU[name] = (L_, U_)
        table[name], summ[name] = E1.evaluate(L_, U_, y, G, ea, ee, boots=boots)
        valid = G["全样本"][ea:ee] & np.isfinite(L_[ea:ee])
        tests[name] = ES.hourly_coverage_tests(L_[ea:ee], U_[ea:ee], y[ea:ee], valid, E1.ALPHA)
        print(f"  {name:18s} {json.dumps(prm) if prm else '（原始分位）'}")

    # 基础预测质量：LEAR-QRA vs DDNN，相同交付日
    ev_days = days[ea:ee]
    q = {}
    for m in dict.fromkeys(("lear_qra", a.base)):
        c = C.read(a.market, a.info_set, m)
        c = c[pd.to_datetime(c["target_date"]).isin(ev_days) & c["exists"].astype(bool)]
        q[m] = c.set_index([pd.to_datetime(c["target_date"]), c["hour"]])
    common = q["lear_qra"].index.intersection(q[a.base].index)
    yy = pd.Series(y[days.get_indexer(common.get_level_values(0)), common.get_level_values(1)], index=common)
    print(f"\n基础预测质量（{len(common)} 个共同交付时段）")
    for m in dict.fromkeys(("lear_qra", a.base)):
        Q = q[m].loc[common, [C.qcol(v) for v in L.QUANTILES]].to_numpy(float)
        e = yy.to_numpy()[:, None] - Q
        qq = np.asarray(L.QUANTILES)[None, :]
        pin = float(np.maximum(qq * e, (qq - 1) * e).mean())
        lo, hi = q[m].loc[common, C.qcol(0.05)].to_numpy(float), q[m].loc[common, C.qcol(0.95)].to_numpy(float)
        med = q[m].loc[common, C.qcol(0.5)].to_numpy(float)
        print(f"  {m:12s} 平均 pinball {pin:6.3f}  中位数 MAE {np.mean(np.abs(yy - med)):6.2f}  "
              f"原始 90% 覆盖 {np.mean((yy >= lo) & (yy <= hi)):5.1%}  宽度 {np.mean(hi - lo):6.2f}")

    ms = list(LU)
    groups = [g for g in E1.GD + E1.GE if g in G]
    print(f"\n各组 PICP（名义 {1 - E1.ALPHA:.0%}），括号内为 {a.block} 天块 bootstrap 95% 区间")
    print(f"{'组':16s}{'n':>7s}" + "".join(f"{m:>20s}" for m in ms))
    for g in groups:
        n = table[ms[0]][g].get("n", 0)
        cells = [f"{table[m][g]['picp']:6.1%}({table[m][g]['ci_lo']:.0%},{table[m][g]['ci_hi']:.0%})"
                 if table[m][g].get("n") else "—" for m in ms]
        print(f"{g:16s}{n:>7d}" + "".join(f"{c:>20s}" for c in cells))
    print()
    for k, lab in (("mpiw", "MPIW"), ("is", "IS"), ("wgce_hour", "逐小时 WGCE"), ("wgce_gd", "WGCE (G_D)"),
                   ("wgce_joint", "联合 WGCE ★"), ("joint_mean", "联合平均偏差"), ("wgce_ge", "WGCE (G_E)")):
        f = (lambda v: f"{v:>20.2f}") if k in ("mpiw", "is") else (lambda v: f"{v:>20.1%}")
        print(f"{lab:23s}" + "".join(f(summ[m][k]) for m in ms))
    print(f"{'Kupiec 拒绝小时数':20s}" + "".join(f"{tests[m]['kupiec']:>17d}/{tests[m]['hours']}" for m in ms))

    print(f"\n成对比较：主算法 {E1.MAIN} − 对照（{a.block} 天块 bootstrap；* = 区间不含 0）")
    rows = []
    for other in ("brusaferri", "cpid_tuned", "ddnn_raw"):
        r = E1.paired_compare(LU[E1.MAIN], LU[other], y, G, ea, ee, boots)
        print(f"  vs {other}")
        for k, lab in (("joint", "联合 WGCE"), ("joint_mean", "联合平均偏差"), ("is", "IS"),
                       ("mpiw", "MPIW"), ("low_rl", "低残余负荷 PICP")):
            d, lo_, hi_ = r[k]
            fmt = (lambda v: f"{v:+.2f}") if k in ("is", "mpiw") else (lambda v: f"{v:+.1%}")
            print(f"    Δ{lab:14s} {fmt(d):>8s}  ({fmt(lo_)}, {fmt(hi_)}){'*' if not (lo_ <= 0 <= hi_) else ' '}")
            rows.append({"vs": other, "metric": k, "diff": d, "lo": lo_, "hi": hi_})
        st, pv, _ = r["dm"]
        print(f"    DM（日均 IS）     统计量 {st:+.2f}  p = {pv:.3f}")
        rows.append({"vs": other, "metric": "dm", "diff": st, "lo": pv, "hi": np.nan})

    run = os.path.join(E1.ROOT, "data", "meta", "runs",
                       f"bench_base_{a.base}{'@cons' if a.info_set != 'snapshot' else ''}_{a.market}_{a.score}_{a.params}_{a.period}_"
                       f"{_dt.datetime.now():%Y%m%d_%H%M%S}")
    os.makedirs(run, exist_ok=True)
    pd.DataFrame(summ).T.to_csv(os.path.join(run, "summary.csv"), encoding="utf-8-sig")
    pd.DataFrame([{"method": m, "group": g, **{k: v for k, v in r.items() if np.isscalar(v)}}
                  for m, t in table.items() for g, r in t.items()]).to_csv(
        os.path.join(run, "groups.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(rows).to_csv(os.path.join(run, "paired.csv"), index=False, encoding="utf-8-sig")
    json.dump({"base": a.base, "market": a.market, "score": a.score, "period": a.period, "params": a.params,
               "chosen": chosen, "cpid_tuned": cpid_tuned, "brusaferri": AUTHOR,
               "base_config_hash": D0["meta"]["qra_config_hash"], "block": a.block, "n_boot": a.n_boot,
               "run_at": _dt.datetime.now().isoformat(timespec="seconds")},
              open(os.path.join(run, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2,
              default=str)
    print(f"\n结果 → {os.path.relpath(run, E1.ROOT)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tune", "run"])
    ap.add_argument("--market", default="DE")
    ap.add_argument("--base", default="ddnn_jsu")
    ap.add_argument("--score", default="scaled", choices=["scaled", "additive"])
    ap.add_argument("--params", default="frozen", choices=["frozen", "retuned"])
    ap.add_argument("--period", default="calib", choices=["calib", "warmup", "test"])
    ap.add_argument("--block", type=int, default=7)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--confirm-test", action="store_true")
    ap.add_argument("--info-set", default="snapshot", choices=["snapshot", "conservative"],
                    help="run：保守信息集（v9.4 R33 (e)），基础缓存与 lear_qra 均取自该信息集；校准参数仍为冻结值")
    a = ap.parse_args()
    {"tune": cmd_tune, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
