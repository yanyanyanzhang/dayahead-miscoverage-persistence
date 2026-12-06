"""
run_test.py — 打开测试期前的全面检查与测试期一次性运行（v9.15 R57；R47 (6)、(7)）
==================================================================================
    python run_test.py --check                    # 只做检查，不计算任何测试期指标；随时可运行
    python run_test.py --check --run-tests        # 另外跑一遍 tests/ 下的全部测试
    python run_test.py --confirm-test             # 检查全部通过后，写入记录清单，按登记的任务表依次运行（只允许一次）
    python run_test.py --confirm-test --resume    # 中断后续跑未完成的任务

检查项（任一失败即拒绝打开测试期）：
  1. 冻结文件齐全：periods.yaml、candidate_lock.json、exp1 / bench_ext / bench_base / tft_dev / main_backbone 的冻结文件
  2. 锁定文件未改动（bench_ext.check_lock，两个市场）
  3. 缓存完整：所需的每份缓存覆盖 2019-10 至 2025-09 的每个月、配置唯一、没有正在写入的进程锁
  4. git：工作区干净（data/ 除外），记录当前提交号
  5. 测试期尚未打开（data/meta/TEST_OPENED.json 不存在），或以 --resume 续跑
  6. （--run-tests）tests/ 下的测试全部通过
打开测试期时，先把全部代码、冻结文件、缓存配置的 SHA-256 与 git 提交号写入 TEST_OPENED.json，再运行第一个任务。
续跑时若上述哈希有任何变化，须加 --accept-changes，变化的文件逐一记入清单（论文中须报告）。
每个任务的完整输出存于 data/meta/test_run/<任务编号>.log。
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

ROOT = os.path.dirname(os.path.abspath(__file__))
MARKETS = ("DE", "ES")
FIRST, LAST = "2019-10", "2025-09"
SNAPSHOT_CACHES = ("lear_qra", "ddnn_jsu", "tft_full", "tft_sg", "tcn_full", "mlp_full")
CONSERVATIVE_CACHES = ("lear_qra", "tft_full")


def _exp1_freeze_name(market, score):
    """exp1 的冻结文件名以锁定模块自己的规则为准（additive 口径沿用早期命名 exp1_calib_<市场>.json）。"""
    try:
        sys.path.insert(0, ROOT)
        import exp1
        return os.path.basename(exp1.freeze_path(market, score))
    except Exception:
        return f"exp1_calib_{market}" + ("_scaled" if score == "scaled" else "") + ".json"


def frozen_files():
    f = ["periods.yaml", "candidate_lock.json"]
    for m in MARKETS:
        f += [_exp1_freeze_name(m, "scaled"), _exp1_freeze_name(m, "additive"),
              f"bench_ext_{m}_scaled.json", f"bench_ext_{m}_additive.json",
              f"bench_base_ddnn_jsu_{m}_scaled.json", f"bench_base_tft_full_{m}_scaled.json"]
        f += [f"tft_dev_{m}_{k}.json" for k in ("TFT", "TCN", "MLP")]
    return f + ["main_backbone.json"]


def tasks():
    """事先登记的测试期任务表（顺序即运行顺序；主结果在前）。每项为 (编号, 脚本与参数)。"""
    T = "--period test --confirm-test".split()
    out = []
    for m in MARKETS:
        out += [(f"{m}_exp1_scaled", ["exp1.py", "run", "--market", m, "--score", "scaled", *T]),
                (f"{m}_deep_tft_full", ["bench_deep.py", "--market", m, "--base", "tft_full", "--save-lu", *T])]
    for m in MARKETS:
        out += [(f"{m}_exp1_additive", ["exp1.py", "run", "--market", m, "--score", "additive", *T]),
                (f"{m}_audit_ga", ["audit_ga.py", "--market", m, *T]),
                (f"{m}_cpid_scaled", ["bench_ext.py", "run", "--market", m, "--score", "scaled", *T]),
                (f"{m}_cpid_additive", ["bench_ext.py", "run", "--market", m, "--score", "additive", *T]),
                (f"{m}_ddnn_frozen", ["bench_base.py", "run", "--market", m, "--base", "ddnn_jsu", *T]),
                (f"{m}_ddnn_retuned", ["bench_base.py", "run", "--market", m, "--base", "ddnn_jsu",
                                       "--params", "retuned", *T])]
        for b in ("tft_sg", "tcn_full", "mlp_full"):
            out.append((f"{m}_deep_{b}", ["bench_deep.py", "--market", m, "--base", b, *T]))
        sens = [("retuned", ["--params", "retuned"]), ("a80", ["--alpha", "0.2", "--save-lu"]),
                ("a95", ["--alpha", "0.05", "--save-lu"])]
        sens += [(f"s{k}", ["--seed", str(k)]) for k in range(5)]
        sens += [("top10", ["--top", "0.1"]), ("top30", ["--top", "0.3"]), ("kappa0.5", ["--kappa-mult", "0.5"]),
                 ("kappa2", ["--kappa-mult", "2.0"]), ("nmin15", ["--n-min", "15"]), ("nmin60", ["--n-min", "60"]),
                 ("cons", ["--info-set", "conservative"])]
        for tag, extra in sens:
            out.append((f"{m}_deep_tft_full@{tag}", ["bench_deep.py", "--market", m, "--base", "tft_full", *extra, *T]))
        out += [(f"{m}_lear_cons", ["bench_base.py", "run", "--market", m, "--base", "lear_qra",
                                    "--info-set", "conservative", *T]),
                (f"{m}_battery", ["battery.py", "--find", "tft_full", m, "test"]),
                (f"{m}_battery_frontier", ["battery.py", "--frontier", "tft_full", m, "test"])]
    out.append(("summary", ["summarize_preview.py", "--periods", "test"]))
    return out


# ------------------------------------------------------------------ 检查
def _months(first, last):
    p = [_dt.date(int(first[:4]), int(first[5:]), 1)]
    while p[-1].strftime("%Y-%m") != last:
        y, mo = p[-1].year + (p[-1].month == 12), p[-1].month % 12 + 1
        p.append(_dt.date(y, mo, 1))
    return [d.strftime("%Y%m") for d in p]


def check_cache(d):
    if not os.path.isdir(d):
        return False, "不存在"
    have = {os.path.basename(f)[:6] for f in glob.glob(os.path.join(d, "*.parquet"))}
    miss = [mm for mm in _months(FIRST, LAST) if mm not in have]
    if miss:
        return False, f"缺 {len(miss)} 个月（{miss[0]}…）"
    if not os.path.exists(os.path.join(d, "_config.json")):
        return False, "没有 _config.json"
    if os.path.exists(os.path.join(d, ".lock")):
        return False, "存在进程锁 .lock（仍有进程在写，或上次异常退出）"
    return True, f"{len(have)} 个月"


def git_state(root):
    try:
        head = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        st = subprocess.run(["git", "-C", root, "status", "--porcelain"], capture_output=True, text=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None, None
    dirty = [ln for ln in st.splitlines() if ln[3:] and not ln[3:].startswith("data/")]
    return head, dirty


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest(root):
    files = sorted(glob.glob(os.path.join(root, "*.py")) + glob.glob(os.path.join(root, "tests", "*.py")))
    files += [os.path.join(root, "data", "splits", f) for f in frozen_files()]
    files += sorted(glob.glob(os.path.join(root, "data", "cache", "*", "*", "*", "_config.json")))
    return {os.path.relpath(f, root): sha(f) for f in files if os.path.exists(f)}


def run_checks(root, run_tests=False, lock_check=None):
    res = []
    splits = os.path.join(root, "data", "splits")
    for f in frozen_files():
        p = os.path.join(splits, f)
        res.append(("冻结文件", f, os.path.exists(p), "" if os.path.exists(p) else "缺失"))
    if lock_check is None:
        sys.path.insert(0, root)
        from bench_ext import check_lock as lock_check
    for m in MARKETS:
        try:
            lock_check(m)
            res.append(("锁定文件", m, True, "与 candidate_lock.json 一致"))
        except SystemExit as e:
            res.append(("锁定文件", m, False, str(e)))
    for info, names in (("snapshot", SNAPSHOT_CACHES), ("conservative", CONSERVATIVE_CACHES)):
        for m in MARKETS:
            for k in names:
                ok, msg = check_cache(os.path.join(root, "data", "cache", m, info, k))
                res.append(("缓存", f"{m}/{info}/{k}", ok, msg))
    head, dirty = git_state(root)
    if head is None:
        res.append(("git", "仓库", False, "不是 git 仓库或 git 不可用"))
    else:
        res.append(("git", "工作区", not dirty, f"提交 {head[:10]}" + (f"；未提交的改动：{dirty[:5]}" if dirty else "")))
    marker = os.path.join(root, "data", "meta", "TEST_OPENED.json")
    res.append(("测试期", "尚未打开", not os.path.exists(marker), "已打开过" if os.path.exists(marker) else ""))
    if run_tests:
        for t in sorted(glob.glob(os.path.join(root, "tests", "test_*.py"))):
            r = subprocess.run([sys.executable, t], cwd=root, capture_output=True, text=True)
            res.append(("测试", os.path.basename(t), r.returncode == 0, "" if r.returncode == 0 else r.stdout[-300:]))
    return res, head


def print_checks(res):
    for cat, item, ok, msg in res:
        print(f"  {'✓' if ok else '✗'}  {cat:6s} {item:42s} {msg}")


# ------------------------------------------------------------------ 打开测试期
def open_test(root, resume=False, accept_changes=False, yes=False, run_tests=False, lock_check=None, runner=None):
    marker = os.path.join(root, "data", "meta", "TEST_OPENED.json")
    res, head = run_checks(root, run_tests, lock_check)
    hard = [r for r in res if not r[2] and not (resume and r[0] == "测试期")]
    print_checks(res)
    if hard:
        raise SystemExit(f"\n有 {len(hard)} 项检查未通过，拒绝打开测试期。")
    cur = manifest(root)
    if os.path.exists(marker):
        if not resume:
            raise SystemExit("测试期已经打开过；若是中断后续跑，加 --resume。")
        rec = json.load(open(marker, encoding="utf-8"))
        changed = sorted(k for k in set(rec["manifest"]) | set(cur) if rec["manifest"].get(k) != cur.get(k))
        if changed and not accept_changes:
            raise SystemExit("打开测试期之后以下文件有变化，拒绝续跑；若确需继续，加 --accept-changes（将记入清单并须在论文中报告）：\n  "
                             + "\n  ".join(changed))
        if changed:
            rec.setdefault("changes_after_open", []).append({"at": _now(), "files": changed, "manifest": cur})
    else:
        if not yes:
            ans = input("\n即将打开测试期，所有登记的分析将各运行一次。确认请输入 OPEN TEST：")
            if ans.strip() != "OPEN TEST":
                raise SystemExit("未确认，测试期保持封存。")
        rec = {"opened_at": _now(), "git_head": head, "manifest": cur, "tasks": {}, "registry": tasks(),
               "note": "v9.15 R57：测试期一次性运行的记录清单"}
        os.makedirs(os.path.dirname(marker), exist_ok=True)
        _save(marker, rec)                                        # 先写清单，再运行第一个任务
    logdir = os.path.join(root, "data", "meta", "test_run")
    os.makedirs(logdir, exist_ok=True)
    runner = runner or _subprocess_runner
    for tid, argv in rec["registry"]:
        if rec["tasks"].get(tid, {}).get("status") == "done":
            print(f"  已完成，跳过  {tid}")
            continue
        print(f"\n▶ {tid}  {' '.join(argv)}", flush=True)
        t0 = _dt.datetime.now()
        code = runner(root, argv, os.path.join(logdir, f"{tid.replace('@', '_at_')}.log"))
        rec["tasks"][tid] = {"status": "done" if code == 0 else "failed", "returncode": code,
                             "started": t0.isoformat(timespec="seconds"), "finished": _now()}
        _save(marker, rec)
        if code != 0:
            raise SystemExit(f"任务 {tid} 失败（返回码 {code}），日志见 {logdir}。修正后用 --resume 续跑。")
    rec["completed_at"] = _now()
    _save(marker, rec)
    print(f"\n测试期任务全部完成。记录清单 → {os.path.relpath(marker, root)}；日志 → {os.path.relpath(logdir, root)}")
    return rec


def _subprocess_runner(root, argv, logpath):
    with open(logpath, "w", encoding="utf-8") as log:
        p = subprocess.Popen([sys.executable, *argv], cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1)
        for line in p.stdout:
            sys.stdout.write(line)
            log.write(line)
        return p.wait()


def _now():
    return _dt.datetime.now().isoformat(timespec="seconds")


def _save(path, rec):
    tmp = path + ".tmp"
    json.dump(rec, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--confirm-test", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--accept-changes", action="store_true")
    ap.add_argument("--run-tests", action="store_true")
    ap.add_argument("--yes", action="store_true", help="不交互确认（只用于自动化测试）")
    ap.add_argument("--list", action="store_true", help="列出登记的测试期任务")
    a = ap.parse_args(argv)
    if a.list:
        for tid, argv_ in tasks():
            print(f"  {tid:32s} {' '.join(argv_)}")
    if a.check:
        res, head = run_checks(ROOT, a.run_tests)
        print_checks(res)
        bad = [r for r in res if not r[2]]
        print(f"\n共 {len(res)} 项，未通过 {len(bad)} 项" + ("" if bad else "；可以打开测试期"))
        return 1 if bad else 0
    open_test(ROOT, a.resume, a.accept_changes, a.yes, a.run_tests)
    return 0


if __name__ == "__main__":
    sys.exit(main())
