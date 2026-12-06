"""
tests/test_run_test.py — 测试期一次性运行脚本的保护机制（v9.15 R57）

    python tests/test_run_test.py
"""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import run_test as RT  # noqa: E402

NOLOCK = lambda m: None  # noqa: E731


def build(tmp, git=True):
    sp = os.path.join(tmp, "data", "splits")
    os.makedirs(sp)
    for f in RT.frozen_files():
        open(os.path.join(sp, f), "w").write("{}")
    for info, names in (("snapshot", RT.SNAPSHOT_CACHES), ("conservative", RT.CONSERVATIVE_CACHES)):
        for m in RT.MARKETS:
            for k in names:
                d = os.path.join(tmp, "data", "cache", m, info, k)
                os.makedirs(d)
                open(os.path.join(d, "_config.json"), "w").write("{}")
                for mm in RT._months(RT.FIRST, RT.LAST):
                    open(os.path.join(d, f"{mm}.parquet"), "w").close()
    open(os.path.join(tmp, "code.py"), "w").write("x = 1\n")
    if git:
        for c in (["init", "-q"], ["add", "-A"], ["-c", "user.email=a@b", "-c", "user.name=t", "commit", "-qm", "x"]):
            subprocess.run(["git", "-C", tmp, *c], check=True)


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def test_checks_detect_problems():
    with tempfile.TemporaryDirectory() as tmp:
        build(tmp)
        res, head = RT.run_checks(tmp, lock_check=NOLOCK)
        assert all(r[2] for r in res), [r for r in res if not r[2]]
        os.remove(os.path.join(tmp, "data", "splits", "main_backbone.json"))
        os.remove(os.path.join(tmp, "data", "cache", "ES", "snapshot", "tft_sg", "202203.parquet"))
        open(os.path.join(tmp, "data", "cache", "DE", "conservative", "tft_full", ".lock"), "w").write("1")
        open(os.path.join(tmp, "code.py"), "a").write("y = 2\n")
        bad = {(r[0], r[1]) for r in quiet(RT.run_checks, tmp, lock_check=NOLOCK)[0] if not r[2]}
        assert ("冻结文件", "main_backbone.json") in bad and ("缓存", "ES/snapshot/tft_sg") in bad
        assert ("缓存", "DE/conservative/tft_full") in bad and ("git", "工作区") in bad


def test_open_once_writes_manifest_first_and_resumes():
    with tempfile.TemporaryDirectory() as tmp:
        build(tmp)
        marker = os.path.join(tmp, "data", "meta", "TEST_OPENED.json")
        calls = []

        def runner(root, argv, log):
            assert os.path.exists(marker), "必须先写记录清单，再运行任务"
            calls.append(argv)
            return 1 if (len(calls) == 3 and not getattr(runner, "fixed", False)) else 0

        try:
            quiet(RT.open_test, tmp, yes=True, lock_check=NOLOCK, runner=runner)
            raise AssertionError("第 3 个任务失败时应停止")
        except SystemExit:
            pass
        rec = json.load(open(marker, encoding="utf-8"))
        st = [rec["tasks"][t]["status"] for t, _ in rec["registry"][:3]]
        assert st == ["done", "done", "failed"] and rec["git_head"]
        try:
            quiet(RT.open_test, tmp, yes=True, lock_check=NOLOCK, runner=runner)
            raise AssertionError("测试期已打开，不带 --resume 应拒绝")
        except SystemExit:
            pass
        runner.fixed = True
        n0 = len(calls)
        quiet(RT.open_test, tmp, resume=True, yes=True, lock_check=NOLOCK, runner=runner)
        assert len(calls) - n0 == len(RT.tasks()) - 2, "续跑只运行未完成的任务"
        rec = json.load(open(marker, encoding="utf-8"))
        assert rec.get("completed_at") and all(v["status"] == "done" for v in rec["tasks"].values())


def test_changes_after_open_require_explicit_acceptance():
    with tempfile.TemporaryDirectory() as tmp:
        build(tmp)
        try:
            quiet(RT.open_test, tmp, yes=True, lock_check=NOLOCK, runner=lambda r, a, l: 1)
        except SystemExit:
            pass
        open(os.path.join(tmp, "code.py"), "a").write("z = 3\n")
        subprocess.run(["git", "-C", tmp, "-c", "user.email=a@b", "-c", "user.name=t", "commit", "-qam", "fix"], check=True)
        try:
            quiet(RT.open_test, tmp, resume=True, yes=True, lock_check=NOLOCK, runner=lambda r, a, l: 0)
            raise AssertionError("打开后代码改动时，不带 --accept-changes 应拒绝续跑")
        except SystemExit as e:
            assert "code.py" in str(e)
        quiet(RT.open_test, tmp, resume=True, accept_changes=True, yes=True, lock_check=NOLOCK, runner=lambda r, a, l: 0)
        rec = json.load(open(os.path.join(tmp, "data", "meta", "TEST_OPENED.json"), encoding="utf-8"))
        assert rec["changes_after_open"][0]["files"] == ["code.py"]


def test_registry_order_and_gates():
    t = RT.tasks()
    ids = [i for i, _ in t]
    assert len(ids) == len(set(ids)), "任务编号须唯一"
    assert ids[:4] == ["DE_exp1_scaled", "DE_deep_tft_full", "ES_exp1_scaled", "ES_deep_tft_full"], "主结果在前"
    for i, argv in t:
        if argv[0] not in ("battery.py", "summarize_preview.py"):
            assert "--confirm-test" in argv and "test" in argv, i
    assert any("--save-lu" in a for i, a in t if i.endswith("deep_tft_full"))


def main():
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    f = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except AssertionError as e:
            print(f"  FAIL  {name}\n        {e}")
            f += 1
    print(f"\n通过 {len(tests) - f}   失败 {f}   （共 {len(tests)}）")
    return 1 if f else 0


if __name__ == "__main__":
    sys.exit(main())
