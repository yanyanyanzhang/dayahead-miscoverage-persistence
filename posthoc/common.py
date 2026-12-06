"""公共部分：路径、协议检查、留痕、读原运行目录、测试期数据对齐、输出捕获。"""

from __future__ import annotations

import contextlib
import datetime as _dt
import glob
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

PKG = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(PKG)
RUNS = os.path.join(ROOT, "data", "meta", "runs")
PH_RUNS = os.path.join(RUNS, "posthoc")            # 事后输出单独放一层，原脚本的目录匹配永远看不到它们
POSTHOC_JSON = os.path.join(ROOT, "data", "meta", "POSTHOC.json")
MARKETS = ("DE", "ES")
LEVEL_TAG = {0.80: "a80", 0.90: None, 0.95: "a95"}


# ------------------------------------------------------------------ git 与协议
def _git(*args):
    try:
        r = subprocess.run(["git", "-C", ROOT, *args], capture_output=True, text=True)
    except FileNotFoundError:
        return None, ""
    return r.returncode, r.stdout.strip()


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def protocol_check(path, allow_dirty=False):
    """v9.19 必须先于任何事后计算提交（R85）：协议文件须被 git 跟踪且无未提交改动。

    Public release: the internal analysis notes (docs/protocol_*.md) are not distributed. When --protocol is
    omitted or the file is absent, the run proceeds and the record states that no protocol file was checked.
    The computations themselves do not read the protocol file."""
    p = (os.path.join(ROOT, path) if not os.path.isabs(path) else path) if path else None
    if not p or not os.path.exists(p):
        print(f"[note] protocol file not distributed ({path or 'none given'}); running without the protocol check")
        return {"file": path, "sha256": None, "last_commit": None, "note": "protocol file not distributed"}
    rel = os.path.relpath(p, ROOT)
    code, _ = _git("ls-files", "--error-unmatch", rel)
    if code not in (0, None):
        raise SystemExit(f"{rel} 没有被 git 跟踪：先 git add 并提交")
    code, out = _git("status", "--porcelain", "--", rel)
    if out and not allow_dirty:
        raise SystemExit(f"{rel} 有未提交的改动：先提交")
    _, head = _git("log", "-1", "--format=%H %cI", "--", rel)
    return {"file": rel, "sha256": sha256_file(p), "last_commit": head}


def code_fingerprint():
    files = sorted(glob.glob(os.path.join(PKG, "*.py")))
    _, st = _git("status", "--porcelain", "--", os.path.relpath(PKG, ROOT))
    dirty = [ln for ln in st.splitlines() if ln.strip().endswith(".py")]      # __pycache__ 等不算
    _, head = _git("rev-parse", "HEAD")
    return {"git_head": head or None, "posthoc_dirty": bool(dirty), "dirty_files": dirty,
            "sha256": {os.path.basename(f): sha256_file(f) for f in files}}


# ------------------------------------------------------------------ 输出与留痕
def new_out(task):
    d = os.path.join(PH_RUNS, f"{task}_{_dt.datetime.now():%Y%m%d_%H%M%S}_posthoc")
    os.makedirs(d, exist_ok=False)
    return d


def latest_out(task):
    ds = sorted(glob.glob(os.path.join(PH_RUNS, f"{task}_*_posthoc")))
    return ds[-1] if ds else None


def record(task, refs, argv, out, protocol, extra=None):
    rec = {"at": _dt.datetime.now().isoformat(timespec="seconds"), "script": "posthoc.run", "task": task,
           "refs": refs, "argv": list(argv), "output": os.path.relpath(out, ROOT), "protocol": protocol,
           **code_fingerprint(), "note": "测试期打开后的事后修正 / 补充分析（v9.19）；原运行目录未改动"}
    if extra:
        rec["extra"] = extra
    log = json.load(open(POSTHOC_JSON, encoding="utf-8")) if os.path.exists(POSTHOC_JSON) else []
    log.append(rec)
    tmp = POSTHOC_JSON + ".tmp"
    json.dump(log, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=str)
    os.replace(tmp, POSTHOC_JSON)
    json.dump(rec, open(os.path.join(out, "manifest.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2, default=str)
    return rec


class Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


@contextlib.contextmanager
def tee_log(path):
    """任务输出同时写到屏幕与 log.txt。"""
    with open(path, "a", encoding="utf-8") as f:
        old = sys.stdout
        sys.stdout = Tee(old, f)
        try:
            yield
        finally:
            sys.stdout = old


@contextlib.contextmanager
def capture_new_runs(dest):
    """调用原脚本（bench_deep、bench_base）时，把它们在 runs/ 下新建的目录移进 dest 并加 _posthoc 后缀。"""
    before = set(os.listdir(RUNS)) if os.path.isdir(RUNS) else set()
    moved = []
    try:
        yield moved
    finally:
        after = set(os.listdir(RUNS)) if os.path.isdir(RUNS) else set()
        for name in sorted(after - before):
            src = os.path.join(RUNS, name)
            if name == "posthoc" or not os.path.isdir(src):
                continue
            dst = os.path.join(dest, name + "_posthoc")
            shutil.move(src, dst)
            moved.append(dst)


# ------------------------------------------------------------------ 原运行目录
def find_original(base, market, tag=None, period="test"):
    """只在 runs/ 顶层找原运行目录（严格命名、取最新、带 lu.npz），与 battery.find_run 相同。"""
    from battery import find_run
    return find_run(base, market, period, RUNS, tag)


def find_exp1(market, period="test"):
    pat = re.compile(rf"^exp1_{market}_scaled_{period}_(\d{{8}}_\d{{6}})$")
    ds = sorted(d for d in glob.glob(os.path.join(RUNS, f"exp1_{market}_scaled_{period}_*"))
                if pat.match(os.path.basename(d)))
    if not ds:
        raise SystemExit(f"没有 exp1_{market}_scaled_{period}_* 运行目录")
    return ds[-1]


def load_lu(path):
    p = path if path.endswith(".npz") else os.path.join(path, "lu.npz")
    z = np.load(p, allow_pickle=False)
    out = {"methods": [str(m) for m in z["methods"]], "L": z["L"].astype(float), "U": z["U"].astype(float),
           "y": z["y"].astype(float), "med": z["med"].astype(float), "exists": z["exists"].astype(bool),
           "days": pd.DatetimeIndex(pd.to_datetime(z["days"])), "path": p}
    out["ge_names"] = [str(g) for g in z["ge_names"]] if "ge_names" in z else []
    out["ge"] = z["ge"].astype(bool) if "ge" in z and z["ge"].ndim == 3 else None
    return out


def lu_levels(market, base="tft_full"):
    """{0.8, 0.9, 0.95: lu}，并检查三份的日期、掩码与真实价格逐元素一致。"""
    lv = {lev: load_lu(find_original(base, market, tag)) for lev, tag in LEVEL_TAG.items()}
    check_aligned(lv)
    return lv


def check_aligned(lv):
    ref = lv[0.90] if 0.90 in lv else next(iter(lv.values()))
    V = ref["exists"] & np.isfinite(ref["y"])
    for lev, r in lv.items():
        if not (r["days"].equals(ref["days"]) and np.array_equal(r["exists"], ref["exists"])
                and np.array_equal(r["y"][V], ref["y"][V])):
            raise SystemExit(f"{lev} 水平与参照运行的日期、时段掩码或真实价格不一致")


# ------------------------------------------------------------------ 测试期数据
def test_data(market, method="lear_qra", info_set="snapshot"):
    """与 exp1 / bench_deep 相同的数据入口：返回 (D0, D, s, ea, ee)，D 截到测试期末。"""
    import exp1 as E1
    D0 = E1.load_data(market, info_set=info_set, method=method)
    s = D0["bounds"]["calib"][0]
    ea, ee = D0["bounds"]["test"]
    return D0, dict(E1.cut(D0, ee)), s, ea, ee


def groups_on(D, days):
    """把 D 的分组掩码对齐到 days（通常是 lu.npz 的测试期日期）。"""
    pos = pd.DatetimeIndex(D["days"]).get_indexer(pd.DatetimeIndex(days))
    if (pos < 0).any():
        raise SystemExit("分组的日期覆盖不到 lu.npz 的日期")
    return {g: m[pos] for g, m in D["G"].items()}


def write_csv(df, out, name):
    df.to_csv(os.path.join(out, name), index=False, encoding="utf-8-sig")
