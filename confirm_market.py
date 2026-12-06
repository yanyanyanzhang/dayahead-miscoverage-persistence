"""
confirm_market.py —— 第三市场确认性复现（v9.20 R86–R93）
==========================================================
默认市场为法国（FR）；只有法国未通过数据闸门时，才按 v9.20 R87 切换到比利时（--market BE）。

流程（必须按顺序，每一步都会检查前一步已完成）：
    python download_entsoe.py --markets FR            # 下载原始数据（只打印行数与时间范围）
    python confirm_market.py gate                       # 建面板 + 数据质量闸门（只显示闸门数字）
    python confirm_market.py run --n-jobs 8 --jobs 8    # 一次跑完全部模型与评价，输出全部封存
    python confirm_market.py open                       # 统一打开结果，按 R92 判定
    python confirm_market.py status                     # 随时查看进度（不显示任何结果）

封存规则（R86）：
  · 每一步都在子进程中执行，标准输出与错误全部写入 data/meta/confirm_<市场>/sealed/<步骤>.log，
    屏幕只显示步骤名、耗时与成败；open 之前不要打开这些日志或任何该市场的运行目录。
  · 每一步向 data/meta/<市场>_CONFIRM.json 追加记录：时间、命令、返回码、日志路径、
    全部 .py 源码的 SHA-256、git 提交号、协议文件哈希、对应 R 编号。
  · 运行前检查：协议文件 docs/protocol_v9.20.md 已提交；项目内 .py 文件没有未提交的改动。

不修改任何锁定文件（calib、exp1、evalstats、make_table1）；不在第三市场上选任何参数。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
PROTOCOL = os.path.join("docs", "protocol_v9.20.md")
PROTOCOLS = {"FR": PROTOCOL, "BE": os.path.join("docs", "protocol_v9.36.md")}   # BE：v9.36 R136–R138a
SPLITS = os.path.join(ROOT, "data", "splits")
TEST = ("2021-07-01", "2025-10-01")
GATE_WINDOW = ("2015-04-01", "2025-10-01")
GATE_PRICE_MAX = 0.005            # R88(f)：价格不全的交付日比例上限
GATE_RL_MAX = 0.02                # R88(f)：残余负荷预测任一自然年缺失比例上限
GATE_NETPOS_MAX = 0.05            # R88(f)：测试期净头寸缺失比例上限
STEPS = ["lear", "qra", "tft", "params", "exp1", "grid_a", "bench_deep", "evaluate", "battery"]
STEPS_BY = {"FR": STEPS, "BE": ["lear", "qra", "tft", "params", "exp1", "bench_deep", "posthoc"]}
REFS = {"gate": "R88(f)", "lear": "R89(a)", "qra": "R89(a)", "tft": "R89(b)", "params": "R90(b)",
        "exp1": "R90(c) R92", "grid_a": "R92", "bench_deep": "R90(c) R92", "evaluate": "R91 R92",
        "battery": "R92", "open": "R92", "posthoc": "v9.36 R137–R138a"}


def steps(market):
    return STEPS_BY.get(market, STEPS)


# ------------------------------------------------------------------ 路径与留痕
def mdir(market):
    d = os.path.join(ROOT, "data", "meta", f"confirm_{market}")
    os.makedirs(os.path.join(d, "sealed"), exist_ok=True)
    return d


def state_path(market):
    return os.path.join(mdir(market), "state.json")


def load_state(market):
    p = state_path(market)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {"market": market, "done": {}}


def save_state(market, st):
    p = state_path(market)
    json.dump(st, open(p + ".tmp", "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=str)
    os.replace(p + ".tmp", p)


def _git(*args):
    try:
        r = subprocess.run(["git", "-C", ROOT, *args], capture_output=True, text=True)
        return r.returncode, r.stdout.strip()
    except FileNotFoundError:
        return None, ""


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def fingerprint():
    files = sorted(glob.glob(os.path.join(ROOT, "*.py")) + glob.glob(os.path.join(ROOT, "posthoc", "*.py")))
    _, head = _git("rev-parse", "HEAD")
    return {"git_head": head or None, "sha256": {os.path.relpath(f, ROOT): sha256(f) for f in files}}


def guard(allow_dirty=False, market="FR"):
    """协议文件已提交；项目内 .py 没有未提交改动（R86、R93；BE 按 v9.36）。"""
    proto = PROTOCOLS.get(market, PROTOCOL)
    p = os.path.join(ROOT, proto)
    if not os.path.exists(p):                       # public release: protocol notes are not distributed
        print(f"[note] {proto} not distributed; running without the protocol check")
        return {"file": proto, "sha256": None, "last_commit": None, "note": "protocol file not distributed"}
    code, _ = _git("ls-files", "--error-unmatch", proto)
    if code not in (0, None):
        raise SystemExit(f"{proto} 没有被 git 跟踪：先提交")
    _, st = _git("status", "--porcelain", "--", proto)
    if st and not allow_dirty:
        raise SystemExit(f"{proto} 有未提交的改动：先提交")
    _, st = _git("status", "--porcelain")
    dirty = [ln for ln in st.splitlines() if ln.strip().endswith(".py")]
    if dirty and not allow_dirty:
        raise SystemExit("以下代码有未提交的改动，先提交再运行：\n  " + "\n  ".join(dirty))
    _, last = _git("log", "-1", "--format=%H %cI", "--", proto)
    return {"file": proto, "sha256": sha256(p), "last_commit": last}


def record(market, step, extra):
    p = os.path.join(ROOT, "data", "meta", f"{market}_CONFIRM.json")
    log = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else []
    log.append({"at": _dt.datetime.now().isoformat(timespec="seconds"), "market": market, "step": step,
                "refs": REFS.get(step), **fingerprint(), **extra})
    json.dump(log, open(p + ".tmp", "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=str)
    os.replace(p + ".tmp", p)


def sealed_call(market, step, cmd, proto):
    """在子进程中执行一步，输出全部写入封存日志；屏幕只显示成败与耗时。"""
    log = os.path.join(mdir(market), "sealed", f"{step}.log")
    t0 = time.time()
    print(f"  [{step}] 运行中 …（输出封存于 {os.path.relpath(log, ROOT)}）", flush=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n===== {_dt.datetime.now().isoformat(timespec='seconds')}  {' '.join(cmd)}\n")
        f.flush()
        r = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                           env={**os.environ, "PYTHONUNBUFFERED": "1"})
    dt = time.time() - t0
    record(market, step, {"cmd": cmd, "returncode": r.returncode, "seconds": round(dt), "log": os.path.relpath(log, ROOT),
                          "protocol": proto})
    if r.returncode != 0:
        print(f"  [{step}] 失败（返回码 {r.returncode}，用时 {dt:.0f}s）。只查看日志末尾的报错行，不要浏览结果数字。",
              flush=True)
        raise SystemExit(1)
    print(f"  [{step}] 完成，用时 {dt:.0f}s", flush=True)


def py(*args):
    return [sys.executable, *args]


# ------------------------------------------------------------------ 闸门（R88(f)）
def gate_numbers(panel):
    """只计算数据质量数字，不计算任何价格水平或分布统计。"""
    p = panel[~panel["dst_dup"].astype(bool)].copy() if "dst_dup" in panel else panel.copy()
    ld = pd.to_datetime(p["local_date"].astype(str))
    a, b = (pd.Timestamp(x) for x in GATE_WINDOW)
    w = (ld >= a) & (ld < b)
    present = pd.DatetimeIndex(ld[w].unique())
    expected = pd.date_range(a, b - pd.Timedelta(days=1), freq="D")
    bad_price = p.loc[w, "price"].isna().groupby(ld[w]).any()
    n_bad = int(bad_price.sum()) + len(expected.difference(present))
    out = {"window": list(GATE_WINDOW), "days_expected": len(expected),
           "price_incomplete_days": n_bad, "price_incomplete_share": n_bad / len(expected)}
    full = p["price"].notna().groupby(ld).all()
    full = full[full.index >= pd.Timestamp("2015-01-01")]
    out["data_start_suggested"] = str(full[full].index.min().date()) if full.any() else None
    if "residual_load_fc" in p:
        yr = ld.dt.year
        m = (ld >= pd.Timestamp("2015-01-01")) & (ld < b)
        share = p.loc[m, "residual_load_fc"].isna().groupby(yr[m]).mean()
        out["rl_missing_share_by_year"] = {int(k): float(v) for k, v in share.items()}
        out["rl_missing_share_max"] = float(share.max())
    else:
        out["rl_missing_share_max"] = 1.0
    t = (ld >= pd.Timestamp(TEST[0])) & (ld < pd.Timestamp(TEST[1]))
    out["netpos_missing_share_test"] = float(p.loc[t, "netpos"].isna().mean()) if "netpos" in p else 1.0
    ok_core = out["price_incomplete_share"] <= GATE_PRICE_MAX and out["rl_missing_share_max"] <= GATE_RL_MAX
    if not ok_core:
        out["decision"] = "fail_switch_to_BE"
    elif out["netpos_missing_share_test"] > GATE_NETPOS_MAX:
        out["decision"] = "pass_without_net_import_axis"
    else:
        out["decision"] = "pass"
    return out


def cmd_gate(a, proto):
    st = load_state(a.market)
    sealed_call(a.market, "build_panel", py("build_panel.py", "--markets", a.market), proto)
    panel = pd.read_parquet(os.path.join(ROOT, "data", "processed", f"{a.market}_hourly.parquet"))
    g = gate_numbers(panel)
    json.dump(g, open(os.path.join(mdir(a.market), "gate.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    st["gate"] = g
    save_state(a.market, st)
    record(a.market, "gate", {"gate": g, "protocol": proto})
    print(f"\n数据质量闸门（{a.market}，v9.20 R88(f)）")
    print(f"  价格不全的交付日：{g['price_incomplete_days']} / {g['days_expected']} = "
          f"{g['price_incomplete_share']:.3%}（上限 {GATE_PRICE_MAX:.1%}）")
    print(f"  残余负荷预测缺失（各自然年最大）：{g['rl_missing_share_max']:.3%}（上限 {GATE_RL_MAX:.0%}）")
    print(f"  测试期净头寸缺失：{g['netpos_missing_share_test']:.3%}（上限 {GATE_NETPOS_MAX:.0%}）")
    print(f"  建议 data_start：{g['data_start_suggested']}")
    print(f"  → 判定：{g['decision']}")
    if g["decision"] == "fail_switch_to_BE":
        if a.market == "BE":
            print("  按 v9.36 R136：不以其他市场替换；在论文第 5.2 节写明比利时确证未能进行及原因。")
        else:
            print("  按 R87：先写一条新的 R 条目记录原因并提交，再对 BE 重复整个流程（--market BE）。")


# ------------------------------------------------------------------ 参数副本（R90(b)）
def cmd_params(market):
    """把 DE 的冻结参数复制给第三市场：chosen 逐项相同，data 块换成本市场缓存的元数据。"""
    import exp1 as E1
    from bench_ext import freeze_path as cpid_path
    D0 = E1.load_data(market)
    out = {}
    for src, dst in ((E1.freeze_path("DE", "scaled"), E1.freeze_path(market, "scaled")),
                     (cpid_path("DE", "scaled"), cpid_path(market, "scaled"))):
        de = json.load(open(src, encoding="utf-8"))
        rec = dict(de)
        rec.update({"market": market, "data": D0["meta"],
                    "provenance": {"copied_from": os.path.relpath(src, ROOT), "source_sha256": sha256(src),
                                   "rule": "v9.20 R90(b)：chosen 与 DE 逐项相同；data 为本市场缓存元数据；不在本市场选参",
                                   "at": _dt.datetime.now().isoformat(timespec="seconds")}})
        if os.path.exists(dst):
            old = json.load(open(dst, encoding="utf-8"))
            if old.get("chosen") != de["chosen"]:
                raise SystemExit(f"{dst} 已存在且 chosen 与 DE 不同，拒绝覆盖")
            print(f"  {os.path.basename(dst)} 已存在，chosen 与 DE 相同")
        else:
            json.dump(rec, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=str)
            print(f"  写出 {os.path.basename(dst)}（复制自 {os.path.basename(src)}）")
        chk = json.load(open(dst, encoding="utf-8"))
        assert chk["chosen"] == de["chosen"], "chosen 与 DE 不一致"
        out[os.path.basename(dst)] = {"sha256": sha256(dst), "source": os.path.basename(src),
                                      "source_sha256": sha256(src), "chosen_identical": True}
    print(json.dumps(out, ensure_ascii=False, indent=2))


# ------------------------------------------------------------------ 评价与假设（R91、R92）
def evaluate_and_judge(market, out):
    import exp1 as E1
    from posthoc import common as CM, sets as ST, t13_descriptive as T13
    lu = CM.load_lu(CM.find_original("tft_full", market, None))
    D0, *_ = CM.test_data(market, "tft_full")
    G = CM.groups_on(D0, lu["days"])
    y, V = lu["y"], lu["exists"] & np.isfinite(lu["y"])
    gd = [g for g in E1.GD if g in G]
    ge = [g for g in E1.GE if g in G]
    axes = [g for g in E1.GD[1:] if g in G and (G[g] & V).any()]
    rows, roll = [], []
    for i, m in enumerate(lu["methods"]):
        Ls, Us, kind = ST.as_sets(lu["L"][i], lu["U"][i])
        ST.assert_no_nan(kind, V, f"{market} {m}")
        sm, _ = ST.evaluate(Ls, Us, kind, y, V, 0.10, G, gd, ge)
        t = ST.hourly_tests(Ls, Us, kind, y, V, 0.10)
        rows.append({"method": m, **sm, "kupiec": t["kupiec"], "cc": t["cc"]})
        cov = ST.covered(Ls, Us, y) & V & (kind != ST.NAN)
        for g in ["全样本"] + axes:
            for W, thr in T13.WINDOWS.items():
                s_, _ = T13.rolling(cov, G[g] & V & (kind != ST.NAN), W, thr)
                roll.append({"method": m, "group": g, "window": W, **s_})
    ev, rl = pd.DataFrame(rows).set_index("method"), pd.DataFrame(roll)
    ev.to_csv(os.path.join(out, "eval.csv"), encoding="utf-8-sig")
    rl.to_csv(os.path.join(out, "rolling.csv"), index=False, encoding="utf-8-sig")
    main = "main[G_D+G_L]"
    comps = [m for m in ev.index if m != "raw" and not m.startswith("main[")]
    mad = rl[rl["window"] == 90].pivot(index="group", columns="method", values="mean_abs_dev_pp")
    wins = int(sum(mad.loc[g, main] < mad.loc[g, "aci_asym"] for g in axes))
    need = len(axes) - 1                 # 5 轴时 4 / 5；去掉高净进口轴时 3 / 4（v9.20 R88(f)）
    H = {"H1": {"value_pp": float(ev.loc[main, "wgce_gd"] * 100), "threshold_pp": 1.0,
                "holds": bool(ev.loc[main, "wgce_gd"] <= 0.01)},
         "H2": {"main_cc": int(ev.loc[main, "cc"]), "min_comparator_cc": int(ev.loc[comps, "cc"].min()),
                "argmin": ev.loc[comps, "cc"].idxmin(), "holds": bool(ev.loc[main, "cc"] < ev.loc[comps, "cc"].min())},
         "H3": {"groups": axes, "wins_vs_aci": wins, "required": need, "holds": wins >= need}}
    n = sum(h["holds"] for h in H.values())
    verdict = "确认" if n == 3 else ("部分确认" if n > 0 else "未确认")
    res = {"market": market, "hypotheses": H, "verdict": verdict, "comparators": comps,
           "run": os.path.relpath(lu["path"], ROOT)}
    json.dump(res, open(os.path.join(out, "verdict.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


def battery_fixed(market, out):
    from posthoc import common as CM, sets as ST, t06_battery as BT
    lu = CM.load_lu(CM.find_original("tft_full", market, None))
    S = [ST.as_sets(lu["L"][i], lu["U"][i]) for i in range(len(lu["methods"]))]
    z = {"y": lu["y"], "med": lu["med"], "exists": lu["exists"], "methods": np.array(lu["methods"]),
         "L90": np.stack([s[0] for s in S]), "U90": np.stack([s[1] for s in S]), "K90": np.stack([s[2] for s in S])}
    strat, y, ex = BT.strategies(z, 0.90)
    rows = []
    for name, (Ls, Us, K) in strat.items():
        m = BT.evaluate_strategy(Ls, Us, K, y, ex, 10.0, True)
        rows.append({"strategy": name, **m})
    df = pd.DataFrame(rows)
    pf = df.loc[df["strategy"] == "完美预知", "累计收益"].iloc[0]
    df["占完美预知"] = df["累计收益"] / pf
    df.to_csv(os.path.join(out, "battery_fixed_soc_90.csv"), index=False, encoding="utf-8-sig")
    print(df[["strategy", "占完美预知", "活跃日数", "亏损日数"]].to_string(index=False))


def cmd_exec(a):
    """子进程入口：在封存日志里执行一个 Python 步骤。"""
    out = os.path.join(mdir(a.market), "sealed", "results")
    os.makedirs(out, exist_ok=True)
    if a.step == "tft":
        import run_tft as RT
        RT.run(a.market, "TFT", False, "snapshot", "2019-10", "2025-09", None, a.jobs, a.threads,
               dev_file=os.path.join(SPLITS, "tft_dev_DE_TFT.json"))
    elif a.step == "params":
        cmd_params(a.market)
    elif a.step == "grid_a":
        from posthoc import t02_grid_ci
        d = os.path.join(out, "grid_a")
        os.makedirs(d, exist_ok=True)
        t02_grid_ci.run([a.market], d)
    elif a.step == "evaluate":
        evaluate_and_judge(a.market, out)
    elif a.step == "battery":
        battery_fixed(a.market, out)
    else:
        raise SystemExit(f"未知步骤 {a.step}")


# ------------------------------------------------------------------ run / open / status
def cmd_run(a, proto):
    st = load_state(a.market)
    g = st.get("gate")
    if not g or not g["decision"].startswith("pass"):
        raise SystemExit("数据闸门尚未运行或未通过：先运行 gate")
    me = os.path.join(ROOT, "confirm_market.py")
    cmds = {
        "lear": py("run_lear.py", "lear", "--market", a.market, "--start", "2019-04", "--end", "2025-09",
                   "--n-jobs", str(a.n_jobs)),
        "qra": py("run_lear.py", "qra", "--market", a.market, "--start", "2019-10", "--end", "2025-09",
                  "--n-jobs", str(a.n_jobs)),
        "tft": py(me, "_exec", "tft", "--market", a.market, "--jobs", str(a.jobs), "--threads", str(a.threads)),
        "params": py(me, "_exec", "params", "--market", a.market),
        "exp1": py("exp1.py", "run", "--market", a.market, "--period", "test", "--confirm-test"),
        "grid_a": py(me, "_exec", "grid_a", "--market", a.market),
        "bench_deep": py("bench_deep.py", "--market", a.market, "--base", "tft_full", "--period", "test",
                         "--confirm-test", "--save-lu"),
        "evaluate": py(me, "_exec", "evaluate", "--market", a.market),
        "battery": py(me, "_exec", "battery", "--market", a.market),
        "posthoc": py("-m", "posthoc.run", "--protocol", PROTOCOLS.get(a.market, PROTOCOL), "--tasks", "39",
                      "--markets", a.market, "--n-jobs", str(a.n_jobs)),
    }
    S = steps(a.market)
    todo = S if not a.only else [s for s in S if s in a.only.split(",")]
    for s in todo:
        if st["done"].get(s) and s not in (a.redo or "").split(","):
            print(f"  [{s}] 已完成，跳过")
            continue
        sealed_call(a.market, s, cmds[s], proto)
        st["done"][s] = _dt.datetime.now().isoformat(timespec="seconds")
        save_state(a.market, st)
    if all(st["done"].get(s) for s in S):
        print("\n全部步骤完成。确认无误后运行：python confirm_market.py open")


def cmd_open(a, proto):
    st = load_state(a.market)
    missing = [s for s in steps(a.market) if not st["done"].get(s)]
    if missing:
        raise SystemExit(f"还有步骤未完成：{missing}")
    if a.market == "BE":
        return open_be(a, proto, st)
    res = json.load(open(os.path.join(mdir(a.market), "sealed", "results", "verdict.json"), encoding="utf-8"))
    st["opened_at"] = _dt.datetime.now().isoformat(timespec="seconds")
    save_state(a.market, st)
    record(a.market, "open", {"verdict": res, "protocol": proto})
    H = res["hypotheses"]
    print(f"\n{a.market} 确认性复现（v9.20 R92，TFT 完整版，名义 90%）")
    print(f"  H1 状态组最大偏差 {H['H1']['value_pp']:.2f} 个百分点（≤ 1.0）  → {'成立' if H['H1']['holds'] else '不成立'}")
    print(f"  H2 Christoffersen 拒绝 主算法 {H['H2']['main_cc']} 对 对照最少 {H['H2']['min_comparator_cc']}"
          f"（{H['H2']['argmin']}）  → {'成立' if H['H2']['holds'] else '不成立'}")
    print(f"  H3 90 天按组滚动偏差低于 ACI 的组 {H['H3']['wins_vs_aci']} / {len(H['H3']['groups'])}"
          f"（需 ≥ {H['H3']['required']}）  → {'成立' if H['H3']['holds'] else '不成立'}")
    print(f"  判定：{res['verdict']}")
    print(f"\n全部输出与日志：{os.path.relpath(mdir(a.market), ROOT)}/sealed/（现在可以打开）")


def open_be(a, proto, st):
    """比利时（v9.36 R138、R138a）：打开任务 39 的判定。"""
    ds = sorted(glob.glob(os.path.join(ROOT, "data", "meta", "runs", "posthoc", "t39_holdout_be_*_posthoc")))
    p = os.path.join(ds[-1], "verdict.json") if ds else None
    if not p or not os.path.exists(p):
        raise SystemExit("找不到任务 39 的 verdict.json")
    res = json.load(open(p, encoding="utf-8"))
    st["opened_at"] = _dt.datetime.now().isoformat(timespec="seconds")
    save_state(a.market, st)
    record(a.market, "open", {"verdict": res, "protocol": proto, "t39_output": os.path.relpath(ds[-1], ROOT)})
    names = {"C1": "持续性普遍存在", "C2": "两种准则落在两端", "C3": "上限选参 |Δ| ≤ 4 pp", "C4": "昨日失误项"}
    print(f"\n比利时确证（v9.36 R138，LEAR-QRA 与 TFT 须同时满足）")
    for h in ("C1", "C2", "C3", "C4"):
        print(f"  {h} {names[h]}：{'成立' if res['holds'][h] else '不成立'}")
        for b, v in res["per_base"].items():
            print(f"      {b}: " + "，".join(f"{k} = {x:.2f}" if isinstance(x, float) else f"{k} = {x}"
                                          for k, x in v[h].items()))
    print(f"  成立 {res['n_holds']} / 4。按 R138a，无论结果如何都写入论文第 4.5 节与摘要。")
    print("  任务 38 的结果现在也可以打开（R142）。")


def cmd_status(a):
    st = load_state(a.market)
    g = st.get("gate")
    print(f"{a.market}：闸门 {g['decision'] if g else '未运行'}")
    for s in steps(a.market):
        print(f"  {s:11s} {st['done'].get(s, '—')}")
    print(f"  已打开结果：{st.get('opened_at', '否')}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gate", "run", "open", "status", "_exec"])
    ap.add_argument("step", nargs="?", default=None)
    ap.add_argument("--market", default="FR", choices=["FR", "BE"])  # BE 按 v9.36 执行
    ap.add_argument("--n-jobs", type=int, default=4, help="LEAR / QRA 的并行进程数")
    ap.add_argument("--jobs", type=int, default=1, help="TFT 的并行种子数（DE 原运行为 8）")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--only", default="", help="run 只执行这些步骤（逗号分隔）")
    ap.add_argument("--redo", default="", help="run 重做这些已完成的步骤（逗号分隔）")
    ap.add_argument("--allow-dirty", action="store_true", help="仅用于试跑；记录中会体现")
    a = ap.parse_args(argv)
    if a.cmd == "_exec":
        return cmd_exec(a)
    if a.cmd == "status":
        return cmd_status(a)
    proto = guard(a.allow_dirty, a.market)
    {"gate": cmd_gate, "run": cmd_run, "open": cmd_open}[a.cmd](a, proto)


if __name__ == "__main__":
    main()
