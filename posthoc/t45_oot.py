"""任务 45（v9.37 R155、R156 (e)，补记 6、7）：时间外确证。

    python -m posthoc.t45_oot panel --markets DE ES FR BE      # 第一段：连续小时面板、一致性核对、数据闸门
    python -m posthoc.t45_oot lear --market DE --n-jobs 8      # 第二段：LEAR，2025-10 至 2026-09
    python -m posthoc.t45_oot qra  --market DE --n-jobs 8      # 第二段：QRA（须在 lear 之后）
    python -m posthoc.t45_oot tft  --market DE                 # 第二段：TFT（tft_full），每月从头重训
    python -m posthoc.t45_oot calib --market DE                # 第三段：校准（两个基础预测），测试期强校验
    python -m posthoc.t45_oot judge                            # 第三段：选参、评价与判定（全部 calib 之后）

做法（补记 6 R160–R161）：
  · 不改任何锁定文件。用 build_panel.py 自身的代码重建面板，只把 MTU 切换点从 2025-10-01 移到扩展段终点
    2026-10-01，于是切换后的 15 分钟数据按 build_panel.align 的既有规则聚合成小时（价格要求 4 个刻钟齐全，
    协变量要求过半），回看特征在切换点前后连续计算。
  · 全部输出写入 data/oot/；现有 data/processed、data/cache 只读，运行前后核对 SHA-256。
  · build_panel 的屏幕输出（含 QC 描述数字）写入封存日志 data/oot/meta/sealed/，屏幕只显示成败。
  · 强校验：新面板中 2025-10-01 之前的行与现有 {市场}_hourly.parquet 逐列一致，否则中止。
  · 数据闸门：扩展窗口内价格不全的交付日 ≤ 0.5%，残余负荷预测缺失 ≤ 2%（与 v9.20 R88(f) 相同的阈值）；
    净头寸缺失 > 5% 时只记录（与 R88(f) 相同，不影响纳入）。不通过的市场不纳入任务 45。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OOT = os.path.join(ROOT, "data", "oot")
PROTOCOL = os.path.join("docs", "protocol_v9.37.md")
WIN = ("2025-10-01", "2026-10-01")                  # 补记 2；与 periods.yaml 的 extension 相同
MARKETS = ("DE", "ES", "FR", "BE")
GATE_PRICE_MAX, GATE_RL_MAX, GATE_NETPOS_MAX = 0.005, 0.02, 0.05
FLOAT_RTOL = 1e-10


# ------------------------------------------------------------------ 路径、留痕
def paths(root=OOT):
    d = {"root": root, "proc": os.path.join(root, "processed"), "meta": os.path.join(root, "meta"),
         "sealed": os.path.join(root, "meta", "sealed")}
    for p in d.values():
        os.makedirs(p, exist_ok=True)
    return d


def _git(*args):
    try:
        r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
        return r.returncode, r.stdout.strip()
    except FileNotFoundError:
        return None, ""


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def guard(allow_dirty=False):
    p = os.path.join(ROOT, PROTOCOL)
    have = os.path.exists(p)                        # public release: protocol notes are not distributed
    if not have:
        print(f"[note] {PROTOCOL} not distributed; running without the protocol check")
    code, _ = _git("ls-files", "--error-unmatch", PROTOCOL) if have else (0, "")
    if code not in (0, None):
        raise SystemExit(f"{PROTOCOL} 没有被 git 跟踪：先提交")
    _, st = _git("status", "--porcelain")
    dirty = [ln for ln in st.splitlines() if ln.strip().endswith(".py") or PROTOCOL in ln]
    if dirty and not allow_dirty:
        raise SystemExit("以下文件有未提交的改动，先提交再运行：\n  " + "\n  ".join(dirty))
    _, head = _git("rev-parse", "HEAD")
    return {"protocol": PROTOCOL, "protocol_sha256": sha256(p) if have else None, "git_head": head, "dirty": bool(dirty)}


def record(step, extra, root=OOT):
    """追加一条记录。几个市场的进程可能同时写，用文件锁串行化。"""
    import fcntl
    p = os.path.join(paths(root)["meta"], "OOT.json")
    with open(p + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        log = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else []
        log.append({"at": _dt.datetime.now().isoformat(timespec="seconds"), "step": step, "pid": os.getpid(), **extra})
        tmp = f"{p}.{os.getpid()}.tmp"
        json.dump(log, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=str)
        os.replace(tmp, p)


def frozen_files():
    """运行前后必须不变的现有文件：四个市场的小时面板。"""
    return [os.path.join(ROOT, "data", "processed", f"{m}_hourly.parquet") for m in MARKETS]


def snapshot(files):
    return {os.path.relpath(f, ROOT): (sha256(f) if os.path.exists(f) else None) for f in files}


# ------------------------------------------------------------------ 面板
def switch_utc(market, tz):
    return pd.Timestamp(WIN[1], tz=tz[market]).tz_convert("UTC")


def build_panel_oot(market, raw=None, root=OOT):
    """用 build_panel.main 生成连续小时面板，写入 root/processed；只替换输出目录与切换点。"""
    import build_panel as BP
    d = paths(root)
    saved = (BP.PROC, BP.META, BP.RAW, BP.mtu_switch_utc)
    try:
        BP.PROC, BP.META = d["proc"], d["meta"]
        if raw is not None:
            BP.RAW = raw
        BP.mtu_switch_utc = lambda m: switch_utc(m, BP.TZ)
        BP.main(["--markets", market])
    finally:
        BP.PROC, BP.META, BP.RAW, BP.mtu_switch_utc = saved
    return os.path.join(d["proc"], f"{market}_hourly.parquet")


def identity(old, new, cut_utc):
    """新面板在 cut_utc 之前的行与现有面板逐列一致。返回不一致的描述列表（空 = 一致）。"""
    a = old
    b = new[new.index < cut_utc]
    bad = []
    if not a.index.equals(b.index):
        bad.append(f"行索引不同：现有 {len(a)} 行，新面板 {len(b)} 行")
        return bad
    if list(a.columns) != list(b.columns):
        bad.append(f"列不同：仅现有 {sorted(set(a) - set(b))}，仅新面板 {sorted(set(b) - set(a))}")
    for c in [c for c in a.columns if c in b.columns]:
        x, y = a[c], b[c]
        if pd.api.types.is_float_dtype(x) and pd.api.types.is_float_dtype(y):
            xv, yv = x.to_numpy(float), y.to_numpy(float)
            same = (np.isnan(xv) == np.isnan(yv)).all() and np.allclose(xv, yv, rtol=FLOAT_RTOL, atol=0, equal_nan=True)
        else:
            same = x.astype(object).where(x.notna(), None).equals(y.astype(object).where(y.notna(), None))
        if not same:
            bad.append(f"列 {c} 的取值不同")
    return bad


def gate(panel):
    """只计算扩展窗口内的数据质量数字，不计算任何价格水平或分布统计。"""
    p = panel[~panel["dst_dup"].astype(bool)] if "dst_dup" in panel else panel
    ld = pd.to_datetime(p["local_date"].astype(str))
    a, b = (pd.Timestamp(x) for x in WIN)
    w = ((ld >= a) & (ld < b)).to_numpy()
    expected = pd.date_range(a, b - pd.Timedelta(days=1), freq="D")
    present = pd.DatetimeIndex(ld[w].unique())
    n_bad = int(p.loc[w, "price"].isna().groupby(ld[w].to_numpy()).any().sum()) + len(expected.difference(present))
    g = {"window": list(WIN), "days_expected": len(expected), "price_incomplete_days": n_bad,
         "price_incomplete_share": n_bad / len(expected),
         "rl_missing_share": float(p.loc[w, "residual_load_fc"].isna().mean()) if "residual_load_fc" in p else 1.0,
         "netpos_missing_share": float(p.loc[w, "netpos"].isna().mean()) if "netpos" in p else 1.0}
    g["pass"] = bool(g["price_incomplete_share"] <= GATE_PRICE_MAX and g["rl_missing_share"] <= GATE_RL_MAX)
    g["netpos_ok"] = bool(g["netpos_missing_share"] <= GATE_NETPOS_MAX)
    return g


# ------------------------------------------------------------------ 命令
def sealed(step, cmd, root=OOT):
    log = os.path.join(paths(root)["sealed"], f"{step}.log")
    t0 = time.time()
    print(f"  [{step}] 运行中 …（输出封存于 {os.path.relpath(log, ROOT)}）", flush=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n===== {_dt.datetime.now().isoformat(timespec='seconds')}  {' '.join(cmd)}\n")
        f.flush()
        r = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": "1"})
    dt = time.time() - t0
    if r.returncode != 0:
        print(f"  [{step}] 失败（返回码 {r.returncode}，用时 {dt:.0f}s）。只看日志末尾的报错行。", flush=True)
        raise SystemExit(1)
    print(f"  [{step}] 完成，用时 {dt:.0f}s", flush=True)
    return {"cmd": cmd, "seconds": round(dt), "log": os.path.relpath(log, ROOT)}


def cmd_panel(a):
    fp = guard(a.allow_dirty)
    before = snapshot(frozen_files())
    import build_panel as BP
    out = {}
    for m in a.markets:
        print(f"\n=== {m} ===")
        run = sealed(f"panel_{m}", [sys.executable, "-m", "posthoc.t45_oot", "_build", m])
        new = pd.read_parquet(os.path.join(paths()["proc"], f"{m}_hourly.parquet"))
        old = pd.read_parquet(os.path.join(ROOT, "data", "processed", f"{m}_hourly.parquet"))
        cut = BP.mtu_switch_utc(m)                       # 原切换点 2025-10-01（本地零点）
        bad = identity(old, new, cut)
        g = gate(new)
        out[m] = {"identity_ok": not bad, "identity_issues": bad, "gate": g, **run}
        record(f"panel_{m}", {**fp, **out[m]})
        if bad:
            print("  一致性核对未通过（中止）：\n    " + "\n    ".join(bad))
            raise SystemExit(1)
        print(f"  2025-10-01 之前的行与现有面板一致：是（{len(old)} 行）")
        print(f"  价格不全的交付日：{g['price_incomplete_days']} / {g['days_expected']} = {g['price_incomplete_share']:.3%}"
              f"（上限 {GATE_PRICE_MAX:.1%}）")
        print(f"  残余负荷预测缺失：{g['rl_missing_share']:.3%}（上限 {GATE_RL_MAX:.0%}）")
        print(f"  净头寸缺失：{g['netpos_missing_share']:.3%}（上限 {GATE_NETPOS_MAX:.0%}，只记录）")
        print(f"  → {'纳入' if g['pass'] else '不纳入（补记 6 R161）'}")
    after = snapshot(frozen_files())
    if after != before:
        raise SystemExit("现有面板文件在运行中被改动（中止）")
    json.dump(out, open(os.path.join(paths()["meta"], "panel_gate.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2, default=str)
    record("panel_done", {**fp, "frozen_unchanged": True, "included": [m for m in out if out[m]["gate"]["pass"]]})


# ------------------------------------------------------------------ 第二段：基础预测（补记 6 R162、补记 7）
OLD_CACHE = os.path.join(ROOT, "data", "cache")
OLD_SAMPLES = os.path.join(OLD_CACHE, "_samples")
EXT = ("2025-10", "2026-09")                       # 扩展月份
CHECK_MONTH = "2025-09"                            # LEAR、QRA 的复现核对月
INFO = "snapshot"
TFT_DEV = {"DE": "DE", "ES": "ES", "FR": "DE", "BE": "DE"}   # FR、BE 沿用 DE 的选参文件（v9.20、v9.36）
REL_TOL = 1e-8


def oot_cache(root=OOT):
    return os.path.join(root, "cache")


def oot_panel(market, root=OOT):
    return os.path.join(paths(root)["proc"], f"{market}_hourly.parquet")


class oot_paths:
    """把 dataset.PROC、run_tft.LAST_DAY、run_tft.SAMPLES 临时指向扩展段；退出时恢复。"""

    def __init__(self, root=OOT):
        self.root = root

    def __enter__(self):
        import dataset as DS
        import run_tft as RT
        self.saved = (DS.PROC, RT.LAST_DAY, RT.SAMPLES)
        DS.PROC = paths(self.root)["proc"]
        RT.LAST_DAY = (pd.Timestamp(WIN[1]) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        RT.SAMPLES = os.path.join(oot_cache(self.root), "_samples")
        RT._A.clear()
        return self

    def __exit__(self, *exc):
        import dataset as DS
        import run_tft as RT
        DS.PROC, RT.LAST_DAY, RT.SAMPLES = self.saved
        RT._A.clear()
        return False


def max_rel_diff(new, ref, cols):
    """按 (target_date, hour) 对齐后，cols 上的最大相对差；行集合不同或缺失位置不同返回 inf。"""
    key = ["target_date", "hour"]
    a = new.assign(target_date=pd.to_datetime(new["target_date"])).set_index(key).sort_index()
    b = ref.assign(target_date=pd.to_datetime(ref["target_date"])).set_index(key).sort_index()
    if not a.index.equals(b.index):
        return float("inf")
    x, y = a[list(cols)].to_numpy(float), b[list(cols)].to_numpy(float)
    if (np.isnan(x) != np.isnan(y)).any():
        return float("inf")
    m = ~np.isnan(x)
    if not m.any():
        return 0.0
    return float(np.max(np.abs(x[m] - y[m]) / np.maximum(1.0, np.abs(y[m]))))


def concat_cache(old, new):
    """现有缓存与扩展缓存拼接：不得重叠，交付日须连续。"""
    if old.empty or new.empty:
        raise SystemExit("缓存为空")
    k_old = set(pd.to_datetime(old["target_date"]).dt.normalize().unique())
    k_new = set(pd.to_datetime(new["target_date"]).dt.normalize().unique())
    if k_old & k_new:
        raise SystemExit("现有缓存与扩展缓存的交付日重叠")
    df = pd.concat([old, new], ignore_index=True)
    td = pd.to_datetime(df["target_date"])
    days = pd.date_range(td.min(), td.max(), freq="D")
    if len(days) * 24 != len(df):
        raise SystemExit("拼接后的交付日不连续")
    return df.sort_values(["target_date", "hour"]).reset_index(drop=True)


def old_config(market, method, root=OLD_CACHE):
    import cache as C
    return json.load(open(os.path.join(C.method_dir(market, INFO, method, root), "_config.json"), encoding="utf-8"))


def method_files(market, methods, root=OLD_CACHE):
    import cache as C
    out = []
    for m in methods:
        d = C.method_dir(market, INFO, m, root)
        for dp, _, fs in os.walk(d):
            out += [os.path.join(dp, f) for f in fs]
    return sorted(out)


def _months(a, b):
    return pd.period_range(pd.Period(a, "M"), pd.Period(b, "M"), freq="M")


def lear_month(data, market, month, windows, noise, n_jobs, src):
    """与 run_lear.run_lear 的月循环逐行对应，只是不打印指标。"""
    import run_lear as RL
    m = pd.Period(month, "M")
    days = pd.date_range(m.start_time, m.end_time.normalize(), freq="D")
    idx = [data.index_of(d) for d in days]
    res = RL._parallel(RL._lear_one, [(data, i, windows, noise) for i in idx], n_jobs)
    frames = []
    for d, i, (fc, diag) in zip(days, idx, res):
        f = RL._base_rows(market, INFO, d, data.exists[i])
        for W in windows:
            f[f"point_w{W}"] = fc[W]
            f[f"n_train_w{W}"] = diag[W]["n_train"]
            f[f"n_const_x_w{W}"] = diag[W]["n_const_x"]
        f["point_ens"] = np.mean([fc[W] for W in windows], axis=0)
        frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    df["source_hash"] = src
    return df


def qra_month(F, Y, EX, days, market, month, n_jobs, src):
    """与 run_lear.run_qra 的月循环逐行对应，只是不打印指标。"""
    import cache as C
    import lear as L
    import run_lear as RL
    m = pd.Period(month, "M")
    mdays = pd.date_range(m.start_time, m.end_time.normalize(), freq="D")
    if mdays[0] < days[0] + pd.Timedelta(days=L.QRA_WINDOW) or mdays[-1] > days[-1]:
        raise SystemExit(f"{m} 超出 LEAR 缓存可支持的范围")
    idx = [int(days.get_loc(d)) for d in mdays]
    res = RL._parallel(RL._qra_one, [(F, Y, EX, i, L.QRA_WINDOW, L.QUANTILES) for i in idx], n_jobs)
    frames = []
    for d, i, r in zip(mdays, idx, res):
        if r is None:
            raise SystemExit(f"{d.date()} 的 QRA 窗口里缺 LEAR 预测")
        Q, n_cross = r
        f = RL._base_rows(market, INFO, d, EX[i])
        for k, c in enumerate(C.qcol(q) for q in L.QUANTILES):
            f[c] = Q[:, k]
        f["n_cross_fixed"] = n_cross
        frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    df["source_hash"] = src
    return df


def _oot_tag(base):
    return {"window": list(WIN), "base_config_hash": base["config_hash"], "rule": "v9.37 补记 6 R162、补记 7"}


def cmd_lear(a):
    import sklearn
    import cache as C
    import dataset as DS
    import lear as L
    fp = guard(a.allow_dirty)
    files = method_files(a.market, ["lear", "lear_qra"])
    before = snapshot(files)
    panel = DS.load_panel(a.market, info_set=INFO, path=oot_panel(a.market))
    data = L.lear_inputs(panel, a.market)
    base = old_config(a.market, "lear")
    oc = base["config"]
    windows, noise = tuple(oc["windows"]), oc["noise"]
    vcols = [f"point_w{W}" for W in windows] + ["point_ens"]
    src = C.source_hash("lear.py", "dataset.py")
    t0 = time.time()
    chk = lear_month(data, a.market, CHECK_MONTH, windows, noise, a.n_jobs, src)
    ref = pd.read_parquet(C.month_path(a.market, INFO, "lear", CHECK_MONTH, OLD_CACHE))
    dmax = max_rel_diff(chk, ref, vcols)
    ok = dmax <= REL_TOL
    print(f"  复现核对：重算 {CHECK_MONTH} 的 LEAR，与现有缓存的最大相对差 {dmax:.2e}（上限 {REL_TOL:.0e}）→ "
          f"{'一致' if ok else '不一致，中止'}（用时 {time.time() - t0:.0f}s）", flush=True)
    record(f"lear_check_{a.market}", {**fp, "max_rel_diff": dmax, "ok": ok})
    if not ok:
        raise SystemExit(1)
    config = {**oc, "panel_sha": sha256(oot_panel(a.market))[:16], "sklearn": sklearn.__version__, "oot": _oot_tag(base)}
    for m in _months(*EXT):
        if C.has_month(a.market, INFO, "lear", m.start_time, oot_cache()):
            print(f"  {m}  已在扩展缓存，跳过")
            continue
        t0 = time.time()
        st = C.write_month(lear_month(data, a.market, m, windows, noise, a.n_jobs, src), a.market, INFO, "lear",
                           config, vcols, root=oot_cache())
        print(f"  {m}  {st}（扩展段：不显示指标）  用时 {time.time() - t0:.0f}s", flush=True)
    if snapshot(files) != before:
        raise SystemExit("现有缓存在运行中被改动（中止）")
    record(f"lear_{a.market}", {**fp, "months": list(EXT), "frozen_unchanged": True})


def cmd_qra(a):
    import cache as C
    import dataset as DS
    import lear as L
    fp = guard(a.allow_dirty)
    files = method_files(a.market, ["lear", "lear_qra"])
    before = snapshot(files)
    panel = DS.load_panel(a.market, info_set=INFO, path=oot_panel(a.market))
    data = L.lear_inputs(panel, a.market)
    windows = old_config(a.market, "lear")["config"]["windows"]
    lc = concat_cache(C.read(a.market, INFO, "lear", root=OLD_CACHE), C.read(a.market, INFO, "lear", root=oot_cache()))
    days = pd.date_range(lc["target_date"].min(), lc["target_date"].max(), freq="D")
    F = np.full((len(days), 24, len(windows)), np.nan)
    di, hi = days.get_indexer(pd.to_datetime(lc["target_date"])), lc["hour"].to_numpy()
    for k, W in enumerate(windows):
        F[di, hi, k] = lc[f"point_w{W}"].to_numpy()
    rows = data.days.get_indexer(days)
    if (rows < 0).any():
        raise SystemExit("LEAR 缓存里有面板之外的日子")
    Y, EX = data.Y[rows], data.exists[rows]
    base = old_config(a.market, "lear_qra")
    qcols = [C.qcol(q) for q in L.QUANTILES]
    src = C.source_hash("lear.py", "dataset.py")
    chk = qra_month(F, Y, EX, days, a.market, CHECK_MONTH, a.n_jobs, src)
    ref = pd.read_parquet(C.month_path(a.market, INFO, "lear_qra", CHECK_MONTH, OLD_CACHE))
    dmax = max_rel_diff(chk, ref, qcols)
    ok = dmax <= REL_TOL
    print(f"  复现核对：重算 {CHECK_MONTH} 的 QRA，与现有缓存的最大相对差 {dmax:.2e}（上限 {REL_TOL:.0e}）→ "
          f"{'一致' if ok else '不一致，中止'}", flush=True)
    record(f"qra_check_{a.market}", {**fp, "max_rel_diff": dmax, "ok": ok})
    if not ok:
        raise SystemExit(1)
    lear_oot = old_config(a.market, "lear", oot_cache())
    config = {**base["config"], "oot": {**_oot_tag(base), "lear_oot_config_hash": lear_oot["config_hash"]}}
    for m in _months(*EXT):
        if C.has_month(a.market, INFO, "lear_qra", m.start_time, oot_cache()):
            print(f"  {m}  已在扩展缓存，跳过")
            continue
        st = C.write_month(qra_month(F, Y, EX, days, a.market, m, a.n_jobs, src), a.market, INFO, "lear_qra",
                           config, qcols, qcols, root=oot_cache())
        print(f"  {m}  {st}（扩展段：不显示指标）", flush=True)
    if snapshot(files) != before:
        raise SystemExit("现有缓存在运行中被改动（中止）")
    record(f"qra_{a.market}", {**fp, "months": list(EXT), "frozen_unchanged": True})


def sample_identity(z0, z1):
    """现有样本缓存 z0 的全部交付日必须是新样本 z1 的前缀，XH、XF、Y 逐元素一致。返回问题列表。"""
    d0, d1 = np.asarray(z0["days"]), np.asarray(z1["days"])
    if len(d1) < len(d0) or not np.array_equal(d1[:len(d0)], d0):
        return ["交付日序列不是前缀"]
    bad = []
    for k in ("XH", "XF", "Y"):
        a, b = np.asarray(z0[k]), np.asarray(z1[k])[:len(d0)]
        if a.shape != b.shape or not np.array_equal(a, b, equal_nan=True):
            bad.append(f"{k} 不一致")
    for k in ("feat", "hist"):
        if k in z0 and not np.array_equal(np.asarray(z0[k]), np.asarray(z1[k])):
            bad.append(f"{k} 不一致")
    return bad


def cmd_tft(a):
    import glob
    import torch
    import cache as C
    import dataset as DS
    import run_tft as RT
    fp = guard(a.allow_dirty)
    files = method_files(a.market, ["tft_full"]) + sorted(glob.glob(os.path.join(OLD_SAMPLES, f"{a.market}_{INFO}_*.npz")))
    before = snapshot(files)
    old_sha = RT._sha(os.path.join(ROOT, "data", "processed", f"{a.market}_hourly.parquet"))
    cands = sorted(glob.glob(os.path.join(OLD_SAMPLES, f"{a.market}_{INFO}_{old_sha}_*.npz")))
    if len(cands) != 1:
        raise SystemExit(f"现有样本缓存应恰有 1 个，实际 {len(cands)} 个")
    base = old_config(a.market, "tft_full")
    oc = base["config"]
    dv = json.load(open(os.path.join(RT.SPLITS, f"tft_dev_{TFT_DEV[a.market]}_TFT.json"), encoding="utf-8"))
    if dv["chosen"] != oc["cfg"]:
        raise SystemExit("选参文件的结构与现有缓存的配置不同（中止）")
    with oot_paths():
        A = RT._arrays(a.market, INFO, None)
        z1 = np.load(os.path.join(RT.SAMPLES, A["key"] + ".npz"), allow_pickle=False)
        bad = sample_identity(np.load(cands[0], allow_pickle=False), z1)
        print(f"  样本一致性：截至 2025-09-30 的 XH、XF、Y 与现有样本缓存 → {'一致' if not bad else '不一致，中止：' + '；'.join(bad)}",
              flush=True)
        record(f"tft_check_{a.market}", {**fp, "issues": bad, "old_samples": os.path.relpath(cands[0], ROOT)})
        if bad:
            raise SystemExit(1)
        config = {**oc, "samples_key": A["key"], "pipeline": RT.pipeline_tag(A),
                  "torch": torch.__version__.split("+")[0], "oot": _oot_tag(base)}
        train = None if oc["train"] == RT.TRAIN else {k: v for k, v in oc["train"].items()}
        dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
        src = C.source_hash("nets.py", "run_tft.py", "dataset.py")
        blind = pd.Timestamp(WIN[0])
        for w in DS.retrain_schedule(a.market, EXT[0], EXT[1], train_start=RT.TRAIN_START):
            if C.has_month(a.market, INFO, "tft_full", w.deploy_month, oot_cache()):
                print(f"  {w.deploy_month:%Y-%m}  已在扩展缓存，跳过")
                continue
            print(RT.month_task(a.market, INFO, "tft_full", config, "TFT", oc["cfg"], bool(oc["stop_grad"]),
                                int(oc["seeds"]), dev, w, blind, src, cache_root=oot_cache(), train=train), flush=True)
    if snapshot(files) != before:
        raise SystemExit("现有缓存或样本在运行中被改动（中止）")
    record(f"tft_{a.market}", {**fp, "months": list(EXT), "frozen_unchanged": True})


# ------------------------------------------------------------------ 第三段：校准、选参与判定（补记 6 R163–R165、补记 9）
EXTRA_FOLDS = ("2026-01-01", "2026-07-01")
SPECS = (("U0", "R_IS"), ("U0", "R_B3"), ("hour", "R_IS"), ("lag1", "R_IS"))
BASES = ("lear_qra", "tft_full")
CFG_COLS = ("family", "gamma_hour", "gamma_group", "gamma", "window", "lr", "KI", "gamma_lag")
ARR_RTOL = 1e-9


def results_dir(root=OOT):
    d = os.path.join(root, "results")
    os.makedirs(d, exist_ok=True)
    return d


def load_ext(market, base, root=OOT):
    """exp1.load_data 的扩展版：QRA/TFT 缓存 = 现有缓存 + 扩展缓存（拼接），面板 = 扩展面板。"""
    import cache as C
    import exp1 as E1
    orig = C.read
    saved_proc = E1.MT.PROC

    def read(m, info_set, method, *args, **kw):
        kw.pop("root", None)
        return concat_cache(orig(m, info_set, method, root=OLD_CACHE), orig(m, info_set, method, root=oot_cache(root)))

    try:
        C.read = read
        E1.MT.PROC = paths(root)["proc"]
        return E1.load_data(market, info_set=INFO, method=base)
    finally:
        C.read = orig
        E1.MT.PROC = saved_proc


def prefix_issues(old, new, n_old):
    """新数组在时间轴上的前 n_old 天须与任务 33/39 保存的数组一致。返回问题列表。"""
    bad = []
    for k in old:
        a = np.asarray(old[k])
        if k not in new:
            bad.append(f"{k} 缺失")
            continue
        b = np.asarray(new[k])
        if k in ("test_start", "lag_rows"):
            if not np.array_equal(a, b):
                bad.append(f"{k} 不同")
            continue
        if a.ndim == 0:
            continue
        ax = [i for i in range(a.ndim) if a.shape[i] == n_old and b.ndim == a.ndim and b.shape[i] > n_old
              and all(a.shape[j] == b.shape[j] for j in range(a.ndim) if j != i)]
        if not ax:
            bad.append(f"{k} 的形状无法对齐：{a.shape} 对 {b.shape}")
            continue
        bb = np.take(b, np.arange(n_old), axis=ax[0])
        if a.dtype.kind == "f" or bb.dtype.kind == "f":
            x, y = a.astype(float), bb.astype(float)
            same = (np.isnan(x) == np.isnan(y)).all() and np.allclose(x, y, rtol=ARR_RTOL, atol=0, equal_nan=True)
        else:
            same = np.array_equal(a, bb)
        if not same:
            bad.append(f"{k} 的测试期部分不一致")
    return bad


def cfg_issues(new, old):
    bad = []
    if len(new) != len(old):
        return [f"配置数不同：{len(new)} 对 {len(old)}"]
    for col in CFG_COLS:
        if col not in old.columns or col not in new.columns:
            continue
        x, y = new[col].reset_index(drop=True), old[col].reset_index(drop=True)
        if col == "family":
            ok = (x.astype(str) == y.astype(str)).all()
        else:
            xv, yv = pd.to_numeric(x, errors="coerce").to_numpy(float), pd.to_numeric(y, errors="coerce").to_numpy(float)
            ok = (np.isnan(xv) == np.isnan(yv)).all() and np.allclose(xv, yv, equal_nan=True)
        if not ok:
            bad.append(f"配置列 {col} 不同")
    return bad


def ref_files():
    """任务 33（DE、ES、FR）与任务 39（BE）的输出目录。"""
    from . import t33_benchmark_frontier as T33
    from . import t42_dtaci as T42
    d33, _ = T33.load_t33()
    return d33, T42.be_dir()


def cmd_calib(a):
    from . import t21_hour_tuned as T21
    from . import t33_benchmark_frontier as T33
    from . import t42_dtaci as T42
    fp = guard(a.allow_dirty)
    d33, cfg33 = T33.load_t33()
    dbe = T42.be_dir()
    refd = dbe if a.market == "BE" else d33
    import glob
    files = sorted(glob.glob(os.path.join(refd, f"daily_{a.market}_*.npz"))) + [os.path.join(refd, "configs.csv")] \
        + method_files(a.market, list(BASES) + ["lear"])
    before = snapshot(files)
    sel_h = T21.select_all([a.market])[a.market]["gamma_hour"]
    for base in BASES:
        t0 = time.time()
        c_old, arr_old = T42.load_case(a.market, base, d33, cfg33)
        D = load_ext(a.market, base)
        days = pd.DatetimeIndex(D["days"])
        s, ea = D["bounds"]["calib"][0], D["bounds"]["test"][0]
        ee_old = int(days.get_indexer([pd.Timestamp(WIN[0])])[0])
        if ee_old < 0 or days[-1] != pd.Timestamp(WIN[1]) - pd.Timedelta(days=1):
            raise SystemExit(f"{a.market} {base}：扩展数据的日期范围不对（{days[0].date()}..{days[-1].date()}）")
        n_old = ee_old - s
        if arr_old["TR"].shape[2] != n_old:
            raise SystemExit(f"{a.market} {base}：任务 33/39 数组的天数 {arr_old['TR'].shape[2]} 与 {n_old} 不同")
        cfg, arr = T33.compute_combo(a.market, base, D, s, ea, len(days), sel_h, G=None, progress=False)
        cdf = pd.DataFrame(cfg)
        bad = cfg_issues(cdf, c_old) + prefix_issues(arr_old, arr, n_old)
        print(f"  {a.market} {base}：{len(cfg)} 个配置；测试期数组与任务 {'39' if a.market == 'BE' else '33'} 一致："
              f"{'是' if not bad else '否，中止：' + '；'.join(bad)}（用时 {time.time() - t0:.0f}s）", flush=True)
        record(f"calib_check_{a.market}_{base}", {**fp, "issues": bad, "n_configs": len(cfg), "n_old_days": n_old,
                                                  "n_days": int(arr["TR"].shape[2]), "sel_h": sel_h})
        if bad:
            raise SystemExit(1)
        np.savez_compressed(os.path.join(results_dir(), f"daily_{a.market}_{base}.npz"), **arr, ext_start=np.int64(n_old))
        cdf.drop(columns=[x for x in cdf.columns if isinstance(cdf[x].iloc[0], (dict, list, np.ndarray))],
                 errors="ignore").to_csv(os.path.join(results_dir(), f"configs_{a.market}_{base}.csv"), index=False,
                                         encoding="utf-8-sig")
    if snapshot(files) != before:
        raise SystemExit("任务 33/39 的输出或现有缓存在运行中被改动（中止）")
    record(f"calib_{a.market}", {**fp, "frozen_unchanged": True})


def folds_with(days, t0, starts):
    days = pd.DatetimeIndex(pd.to_datetime(days))
    st = [int(days.searchsorted(pd.Timestamp(x))) for x in starts]
    if st[0] != t0:
        raise SystemExit("第一折起点与测试期起点不一致")
    ends = st[1:] + [len(days)]
    return [(k, starts[k], a, b) for k, (a, b) in enumerate(zip(st, ends))]


def ext_seq(arr, ch, ext_off):
    """由逐折选择拼出前向序列，只截取扩展窗口。"""
    from . import t36_forward_selection as T36
    t0, n = int(arr["test_start"]), arr["TR"].shape[2]
    f = T36.forward(arr, T36.per_day_choice(ch, t0, n), t0)
    e = ext_off - t0
    return {k: f[k][e:] for k in ("miss", "width", "V", "iss", "isn")}


def seq_metrics(f):
    from . import t23_temporal_effect as T23
    d, p01, p11 = T23.clustering(T23.transitions(f["miss"], f["V"]))
    V = f["V"]
    cov = 100 * (1 - (f["miss"] & V).sum() / V.sum())
    return {"delta_pp": 100 * d, "coverage_pct": float(cov), "cov_after_miss_pct": 100 * (1 - p11),
            "is": float(f["iss"].sum() / f["isn"].sum())}


def pct_diff(fa, fb, boots):
    """IS(fa)/IS(fb) − 1（%）的点估计与逐次重抽样值（同一组日期块）。"""
    r = lambda f, i: f["iss"][i].sum() / f["isn"][i].sum()           # noqa: E731
    allx = np.arange(len(fa["iss"]))
    p0 = 100 * (r(fa, allx) / r(fb, allx) - 1)
    pB = np.array([100 * (r(fa, i) / r(fb, i) - 1) for i in boots])
    return float(p0), pB


def judge_case(mk, base, c, arr, ref, n_orig, starts, boots):
    """返回 (每组合一行, 中位数用的 {键: (点估计, 重抽样)}, 选择记录, 问题列表)。"""
    from . import t33_benchmark_frontier as T33
    from . import t36_forward_selection as T36
    days = pd.DatetimeIndex(pd.to_datetime(arr["days"]))
    t0, off = int(arr["test_start"]), int(arr["ext_start"])
    fl = folds_with(days, t0, starts)
    fam = c["family"].to_numpy()
    M = T33.masks(fam)
    seqs, rows_ch, bad = {}, [], []
    for st, rule in SPECS:
        ch = T36.choose(arr, fam, M[st], rule, fl, "expanding")
        for k, start, a, b, j, fb, sd, si in ch:
            rows_ch.append({"market": mk, "base": base, "set": st, "rule": rule, "fold": k, "fold_start": start, "idx": j,
                            "family": fam[j], "fallback": fb})
            if k < n_orig:
                r0 = ref[(ref["market"] == mk) & (ref["base"] == base) & (ref["set"] == st) & (ref["rule"] == rule)
                         & (ref["sel_window"] == "expanding") & (ref["fold"] == k)]
                if len(r0) != 1 or int(r0["idx"].iloc[0]) != j:
                    bad.append(f"{st}:{rule} 第 {k} 折的选择与参考不同")
        seqs[f"{st}:{rule}"] = ext_seq(arr, ch, off)
    row = {"market": mk, "base": base, "n_days": int(len(days) - off)}
    for name, f in seqs.items():
        for k, v in seq_metrics(f).items():
            row[f"{name}|{k}"] = v
    per = {}
    p0, pB = pct_diff(seqs["lag1:R_IS"], seqs["hour:R_IS"], boots)
    row["lag1_vs_hour_is_pct"], per["lag1_vs_hour_is_pct"] = p0, (p0, pB)
    p0, pB = pct_diff(seqs["U0:R_B3"], seqs["U0:R_IS"], boots)
    row["rb3_vs_ris_is_pct"], per["rb3_vs_ris_is_pct"] = p0, (p0, pB)
    return row, per, rows_ch, bad


def verdict45(rows, table):
    """R156 (e)：R_IS 的中位 Δ ≥ 2；lag1 的 |中位 Δ| ≤ 2；lag1 相对只含小时项的 IS 差，中位数区间下限 ≤ 0。"""
    df = pd.DataFrame(rows)
    d_ris = float(df["U0:R_IS|delta_pp"].median())
    d_lag = float(df["lag1:R_IS|delta_pp"].median())
    d_lag_abs = float(df["lag1:R_IS|delta_pp"].abs().median())
    t = table["lag1_vs_hour_is_pct"]
    c1, c2, c3 = d_ris >= 2.0, abs(d_lag) <= 2.0, t["lo"] <= 0.0
    return {"rule": "v9.37 R156 (e)、补记 6 R165、补记 9", "n_cases": len(df),
            "ris_delta_median": d_ris, "lag1_delta_median": d_lag, "lag1_abs_delta_median": d_lag_abs,
            "lag1_is_diff": t, "rb3_is_cost": table["rb3_vs_ris_is_pct"],
            "c_ris": bool(c1), "c_lag_delta": bool(c2), "c_lag_is": bool(c3), "holds": bool(c1 and c2 and c3),
            "abs_reading_agrees": bool((d_lag_abs <= 2.0) == c2)}


def cmd_judge(a):
    import exp1 as E1
    from . import t36_forward_selection as T36
    from . import t42_dtaci as T42
    from . import t44_decisions as T44
    fp = guard(a.allow_dirty)
    gate_ok = json.load(open(os.path.join(paths()["meta"], "panel_gate.json"), encoding="utf-8"))
    markets = [m for m in MARKETS if gate_ok.get(m, {}).get("gate", {}).get("pass")]
    d36 = CM_latest("t36_forward_selection")
    ref = pd.concat([pd.read_csv(os.path.join(d36, "forward_choices.csv"), encoding="utf-8-sig"),
                     pd.read_csv(os.path.join(T42.be_dir(), "forward_choices.csv"), encoding="utf-8-sig")], ignore_index=True)
    if "info_set" in ref.columns:
        ref = ref[ref["info_set"].fillna(INFO) == INFO]
    starts = tuple(T36.FOLD_STARTS) + EXTRA_FOLDS
    rows, per, chs, issues, boots = [], {}, [], {}, None
    for mk in markets:
        for base in BASES:
            arr = dict(np.load(os.path.join(results_dir(), f"daily_{mk}_{base}.npz"), allow_pickle=False))
            c = pd.read_csv(os.path.join(results_dir(), f"configs_{mk}_{base}.csv"), encoding="utf-8-sig")
            if boots is None:
                boots = E1.boot_sets(arr["TR"].shape[2] - int(arr["ext_start"]), T36.N_BOOT, T36.BLOCK, seed=T36.SEED)
            r, p, ch, bad = judge_case(mk, base, c, arr, ref, len(T36.FOLD_STARTS), starts, boots)
            print(f"  {mk} {base}：原 {len(T36.FOLD_STARTS)} 折的选择与参考一致：{'是' if not bad else '否，中止：' + '；'.join(bad)}",
                  flush=True)
            record(f"judge_check_{mk}_{base}", {**fp, "issues": bad})
            if bad:
                raise SystemExit(1)
            rows.append(r)
            per[(mk, base)] = p
            chs += ch
    table = T44.median_table(per)
    v = verdict45(rows, table)
    out = results_dir()
    pd.DataFrame(rows).to_csv(os.path.join(out, "cases.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(chs).to_csv(os.path.join(out, "fold_choices.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame([{"key": k, **x} for k, x in table.items()]).to_csv(os.path.join(out, "medians.csv"), index=False,
                                                                       encoding="utf-8-sig")
    json.dump(v, open(os.path.join(out, "verdict.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=float)
    record("judge_done", {**fp, "markets": markets, "n_cases": len(rows)})
    print(f"完成：{len(rows)} 个组合。结果写入 {os.path.relpath(out, ROOT)}（按 R166 统一打开）。")


def CM_latest(task):
    from . import common as CM
    d = CM.latest_out(task)
    if d is None:
        raise SystemExit(f"找不到 {task} 的输出")
    return d


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("panel")
    p.add_argument("--markets", nargs="+", default=list(MARKETS))
    p.add_argument("--allow-dirty", action="store_true")
    b = sub.add_parser("_build")
    b.add_argument("market")
    for name in ("lear", "qra", "tft", "calib"):
        q = sub.add_parser(name)
        q.add_argument("--market", required=True, choices=list(MARKETS))
        q.add_argument("--n-jobs", type=int, default=8)
        q.add_argument("--device", default=None)
        q.add_argument("--allow-dirty", action="store_true")
    j = sub.add_parser("judge")
    j.add_argument("--allow-dirty", action="store_true")
    a = ap.parse_args(argv)
    {"panel": cmd_panel, "calib": cmd_calib, "judge": cmd_judge, "lear": cmd_lear, "qra": cmd_qra, "tft": cmd_tft,
     "_build": lambda x: build_panel_oot(x.market)}[a.cmd](a)


if __name__ == "__main__":
    main()
