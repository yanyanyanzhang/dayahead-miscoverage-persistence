"""
bench_ext.py — 冻结后新增的领域对照：Brusaferri 等（2025）的在线共形层（cpid）
==========================================================================
    python bench_ext.py tune --market DE                      # 选参并冻结（scaled，主口径）
    python bench_ext.py tune --market DE --score additive     # 作者原口径（加性 CQR 分数）
    python bench_ext.py run  --market DE --period calib
    python bench_ext.py run  --market DE --period warmup
    python bench_ext.py run  --market DE --period warmup --score additive

它回答的问题：在同一份 LEAR-QRA 基础分位缓存上，主算法（多组在线校准）相对 Brusaferri 等的
逐小时 conformal PID 层表现如何。基础预测相同，差异只能来自校准层。作者的神经网络集成本身
（DDNN 骨干 + 4 成员平均）是另一件事，另写缓存脚本。

规则（写入 v9.1 补充修订 R23，候选集冻结之后新增，不属于候选方法，也不参与降级 B 判定）：
  · 分数：scaled 为主表口径（与全部方法一致，v9 0.2），additive 与作者原文一致，放附录；
  · 选参：与 exp1 同一准则（校准开发期平均 IS）、同一边界规则（落在可延伸边界上外延一轮）；
    网格含作者默认值 lr = 0.01、KI = 10，并含 KI = 0（纯比例步长分位跟踪）；
    T_burnin = 7、Tin = 1e9、δ = 0.05、暖启动 182 天固定为作者值；
  · 冻结文件 data/splits/bench_ext_<市场>_<口径>.json 一经写出，不带 --force 不再改写；
  · 同时报告作者默认参数（cpid_default）与选参结果（cpid_tuned）。
只导入锁定模块，不修改它们；与 exp1 run 做同样的冻结检查。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os

import numpy as np
import pandas as pd

import calib as K  # noqa: F401
import calib_ext as X
import evalstats as ES
import exp1 as E1

GRID = [{"lr": lr, "KI": ki} for lr in (0.005, 0.01, 0.02, 0.05) for ki in (0.0, 10.0)]
GRID_EXT = {"lr": {0.005: 0.0025, 0.05: 0.1}}          # 边界外延一轮
REF = ["rolling_cqr_asym", "aci_asym", "mondrian_asym", "shrink_asym", E1.MAIN]


def freeze_path(market, score):
    return os.path.join(E1.SPLITS, f"bench_ext_{market}_{score}.json")


def check_lock(market):
    if not os.path.exists(E1.LOCK):
        print("  （没有 candidate_lock.json：未做冻结检查）")
        return
    lk = json.load(open(E1.LOCK, encoding="utf-8"))
    diff = [f for f in E1.SOURCES if E1._sources().get(f) != lk["sources"].get(f)]
    if diff:
        raise SystemExit(f"候选集冻结后以下代码已改动：{diff}，拒绝运行")
    if market == lk["market"] and E1._file_sha(E1.freeze_path(market, "scaled")) != lk["params_sha"]:
        raise SystemExit("冻结参数文件与候选集冻结时不同，拒绝运行")


def run_cpid(D, score, s, prm):
    sc = E1.make_score(D, score, "cpid")
    return X.calibrate_cpid(sc, start=s, **prm)


def cmd_tune(a):
    check_lock(a.market)
    p = freeze_path(a.market, a.score)
    if os.path.exists(p) and not a.force:
        raise SystemExit(f"{p} 已冻结；若确需改写，加 --force 并在修订记录中说明")
    D0 = E1.load_data(a.market)
    s, e = D0["bounds"]["calib"]
    D = E1.cut(D0, e)
    days = D0["days"]
    print(f"cpid 选参  {a.market}  分数 {a.score}  {days[s].date()}..{days[e - 1].date()}  准则：平均 IS")

    def score_grid(grid):
        out = []
        for prm in grid:
            L, U, info = run_cpid(D, a.score, s, prm)
            _, sm = E1.evaluate(L, U, D["y"], {"全样本": D["G"]["全样本"]}, s, e)
            out.append((sm["is"], prm, sm))
            print(f"  {json.dumps(prm):28s} IS {sm['is']:7.2f}  PICP {sm['picp']:.1%}  "
                  f"MPIW {sm['mpiw']:6.2f}  ±∞ {info['cpid_inf']}  交叉 {info['crossed']}")
        return out

    res = score_grid(GRID)
    best = min(res, key=lambda r: r[0])
    ext = []
    if best[1]["lr"] in GRID_EXT["lr"]:
        lr2 = GRID_EXT["lr"][best[1]["lr"]]
        print(f"  lr={best[1]['lr']} 落在网格边界，外延一轮 → lr={lr2}")
        ext = score_grid([{"lr": lr2, "KI": ki} for ki in (0.0, 10.0)])
        best = min(res + ext, key=lambda r: r[0])
    print(f"  → 取 {json.dumps(best[1])}")
    rec = {"market": a.market, "score": a.score, "method": "cpid (Brusaferri et al. 2025 OCQ)",
           "chosen": best[1], "fixed": {k: v for k, v in X.CPID_DEFAULT.items() if k not in ("lr", "KI")},
           "author_default": {"lr": X.CPID_DEFAULT["lr"], "KI": X.CPID_DEFAULT["KI"]},
           "criterion": "mean interval score on dev_calib",
           "tuned_on": [str(days[s].date()), str(days[e - 1].date())],
           "grid": [{"params": p_, "is": v, "picp": sm["picp"], "mpiw": sm["mpiw"]} for v, p_, sm in res + ext],
           "data": D0["meta"], "frozen_at": _dt.datetime.now().isoformat(timespec="seconds"),
           "note": "v9.1 R23：候选集冻结后新增的领域对照，不属于候选方法，不参与降级 B"}
    os.makedirs(E1.SPLITS, exist_ok=True)
    json.dump(rec, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=str)
    print(f"已冻结 → {p}")


def cmd_run(a):
    if a.period == "test" and not a.confirm_test:
        raise SystemExit("测试期结果只在全部设置冻结后查看一次。确认后加 --confirm-test。")
    check_lock(a.market)
    pb, pf = freeze_path(a.market, a.score), E1.freeze_path(a.market, a.score)
    for p in (pb, pf):
        if not os.path.exists(p):
            raise SystemExit(f"没有 {p}：先执行对应的 tune")
    fb, fz = json.load(open(pb, encoding="utf-8")), json.load(open(pf, encoding="utf-8"))
    D0 = E1.load_data(a.market)
    for f in (fb, fz):
        if D0["meta"]["qra_config_hash"] != f["data"]["qra_config_hash"]:
            raise SystemExit("QRA 缓存与冻结参数时所用的不是同一套，拒绝运行")
    s = D0["bounds"]["calib"][0]
    ea, ee = D0["bounds"][a.period]
    D = E1.cut(D0, ee)
    y, G, days = D["y"], D["G"], D0["days"]
    print(f"领域对照 cpid  {a.market}  分数 {a.score}  {a.period}  {days[ea].date()}..{days[ee - 1].date()}"
          f"  块 {a.block} 天 × {a.n_boot}")
    boots = E1.boot_sets(ee - ea, a.n_boot, a.block)

    LU, table, summ, tests = {}, {}, {}, {}
    runs = [(m, fz["chosen"][m]) for m in REF]
    runs += [("cpid_default", fb["author_default"]), ("cpid_tuned", fb["chosen"])]
    for name, prm in runs:
        if name.startswith("cpid"):
            L, U, info = run_cpid(D, a.score, s, prm)
            extra = f"   ±∞ {info['cpid_inf']}  交叉 {info['crossed']}"
        else:
            L, U, _ = E1.run_method(name, prm, D, a.score, s, ea)
            extra = ""
        LU[name] = (L, U)
        table[name], summ[name] = E1.evaluate(L, U, y, G, ea, ee, boots=boots)
        valid = G["全样本"][ea:ee] & np.isfinite(L[ea:ee])
        tests[name] = ES.hourly_coverage_tests(L[ea:ee], U[ea:ee], y[ea:ee], valid, E1.ALPHA)
        print(f"  {name:18s} {json.dumps(prm)}{extra}")

    ms = list(LU)
    groups = [g for g in E1.GD + E1.GE if g in G]
    print(f"\n各组 PICP（名义 {1 - E1.ALPHA:.0%}），括号内为 {a.block} 天块 bootstrap 95% 区间")
    print(f"{'组':16s}{'n':>7s}" + "".join(f"{m:>20s}" for m in ms))
    for g in groups:
        n = table[ms[0]][g].get("n", 0)
        cells = []
        for m in ms:
            r = table[m][g]
            cells.append(f"{r['picp']:6.1%}({r['ci_lo']:.0%},{r['ci_hi']:.0%})" if r.get("n") else "—")
        print(f"{g:16s}{n:>7d}" + "".join(f"{c:>20s}" for c in cells))
    print()
    for k, lab in (("mpiw", "MPIW"), ("is", "IS"), ("wgce_hour", "逐小时 WGCE"), ("wgce_gd", "WGCE (G_D)"),
                   ("wgce_joint", "联合 WGCE ★"), ("joint_mean", "联合平均偏差"), ("wgce_ge", "WGCE (G_E)")):
        f = (lambda v: f"{v:>20.2f}") if k in ("mpiw", "is") else (lambda v: f"{v:>20.1%}")
        print(f"{lab:23s}" + "".join(f(summ[m][k]) for m in ms))
    print(f"{'Kupiec 拒绝小时数':20s}" + "".join(f"{tests[m]['kupiec']:>17d}/{tests[m]['hours']}" for m in ms))

    print(f"\n成对比较：主算法 {E1.MAIN} − cpid（{a.block} 天块 bootstrap；* = 区间不含 0）")
    rows = []
    for other in ("cpid_tuned", "cpid_default"):
        r = E1.paired_compare(LU[E1.MAIN], LU[other], y, G, ea, ee, boots)
        print(f"  vs {other}")
        for k, lab in (("joint", "联合 WGCE"), ("joint_mean", "联合平均偏差"), ("is", "IS"),
                       ("mpiw", "MPIW"), ("low_rl", "低残余负荷 PICP")):
            d, lo_, hi_ = r[k]
            fmt = (lambda v: f"{v:+.2f}") if k in ("is", "mpiw") else (lambda v: f"{v:+.1%}")
            sig = "*" if not (lo_ <= 0 <= hi_) else " "
            print(f"    Δ{lab:14s} {fmt(d):>8s}  ({fmt(lo_)}, {fmt(hi_)}){sig}")
            rows.append({"vs": other, "metric": k, "diff": d, "lo": lo_, "hi": hi_})
        st, pv, _ = r["dm"]
        print(f"    DM（日均 IS）     统计量 {st:+.2f}  p = {pv:.3f}")
        rows.append({"vs": other, "metric": "dm_p", "diff": st, "lo": pv, "hi": np.nan})

    run = os.path.join(E1.ROOT, "data", "meta", "runs",
                       f"bench_ext_{a.market}_{a.score}_{a.period}_{_dt.datetime.now():%Y%m%d_%H%M%S}")
    os.makedirs(run, exist_ok=True)
    pd.DataFrame(summ).T.to_csv(os.path.join(run, "summary.csv"), encoding="utf-8-sig")
    pd.DataFrame([{"method": m, "group": g, **{k: v for k, v in r.items() if np.isscalar(v)}}
                  for m, t in table.items() for g, r in t.items()]).to_csv(
        os.path.join(run, "groups.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(rows).to_csv(os.path.join(run, "paired.csv"), index=False, encoding="utf-8-sig")
    json.dump({"market": a.market, "score": a.score, "period": a.period, "cpid": fb, "block": a.block,
               "n_boot": a.n_boot, "run_at": _dt.datetime.now().isoformat(timespec="seconds")},
              open(os.path.join(run, "manifest.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2, default=str)
    print(f"\n结果 → {os.path.relpath(run, E1.ROOT)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tune", "run"])
    ap.add_argument("--market", default="DE")
    ap.add_argument("--score", default="scaled", choices=["scaled", "additive"])
    ap.add_argument("--period", default="calib", choices=["calib", "warmup", "test"])
    ap.add_argument("--block", type=int, default=7)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--confirm-test", action="store_true")
    a = ap.parse_args()
    {"tune": cmd_tune, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
