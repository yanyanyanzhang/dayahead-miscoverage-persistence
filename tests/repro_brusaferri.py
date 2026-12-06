"""
tests/repro_brusaferri.py — calib_ext 的 cpid 引擎与 Brusaferri 等（2025）作者结果逐位核对
=====================================================================================
    python tests/repro_brusaferri.py --repo third_party/PefCodeBench

读取作者仓库中各集成成员的样本外分位预测（experiments/tasks/<市场>/<模型>/recalib_opt_grid_1_k），
按作者的 QuantProc.__compute_pid__ 同样做「4 个成员分位取平均 → 排序」，再用本框架的
Score('additive') + K.calibrate('cpid') 逐 α 生成区间，最后对全部分位列排序，
与作者存档的 recalib_opt_grid_1_aggr_results.p 中 OCQ-* 的结果比较。
不需要 TensorFlow：只用作者存下的 pickle。
"""
import argparse
import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import calib as K        # noqa: E402
import calib_ext as X    # noqa: E402

TASKS = ["DE_price", "MGP_NORD", "MGP_CNOR", "MGP_CSUD", "MGP_SUD", "MGP_SARD", "MGP_SICI"]
MODELS = ["N-DNN", "JSU-DNN", "STU-DNN", "QR-DNN"]
ALPHAS = [0.2, 0.4, 0.6, 0.8]
N_CALI = 182


def ours(repo, task, model):
    runs = []
    for k in range(1, 5):
        p = os.path.join(repo, "experiments", "tasks", task, model, f"recalib_opt_grid_1_{k}",
                         "results", "recalib_test_results-tuned-grid_search.p")
        runs.append(pickle.load(open(p, "rb")))
    qs = [c for c in runs[0].columns if isinstance(c, float)]
    # 与作者同样的运算与精度：QR 成员是 float32，按原 dtype 在成员维上取平均，再排序
    agg = [np.mean(np.concatenate([r[q].to_numpy().reshape(-1, 1) for r in runs], axis=1), axis=1).reshape(-1, 1)
           for q in qs]
    ens = np.sort(np.concatenate(agg, axis=1), axis=-1)
    y = runs[0][task].to_numpy(float).reshape(-1, 24)
    T = y.shape[0]
    ex = np.ones((T, 24), bool)
    out = {0.5: ens[:, qs.index(0.5)]}
    for a in ALPHAS:
        lo = ens[:, qs.index(round(a / 2, 10))].reshape(T, 24)
        hi = ens[:, qs.index(round(1 - a / 2, 10))].reshape(T, 24)
        sc = K.Score("additive", lo, hi, y, ex)
        L, U, _ = K.calibrate("cpid", sc, start=N_CALI, alpha=a, **X.CPID_DEFAULT)
        out[round(a / 2, 10)], out[round(1 - a / 2, 10)] = L.ravel(), U.ravel()
    mat = np.sort(np.stack([out[q] for q in qs], 1), axis=1)
    return qs, mat[N_CALI * 24:]


def _mutants():
    """变异自检：每个变异都应让逐位核对失败。"""
    orig = X.cpid_series

    def integrator_includes_today(s, a, lr=0.01, KI=10.0, T_burnin=7, Tin=1e9, delta=0.05):
        n, Cs, q, qt, miss = len(s), X.csat(Tin, delta), np.zeros(len(s)), 0.0, 0.0
        for t in range(n):
            lo_ = max(t - T_burnin, 0)
            lr_t = lr * (s[lo_:t].max() - s[lo_:t].min()) if t > 0 else lr
            cov = q[t] >= s[t]
            miss += 0.0 if cov else 1.0                   # 变异：本步漏覆盖提前计入积分项
            integ = KI * X._tan_sat((miss - t * a) * np.log(t + 1) / (Cs * (t + 1)))
            if t < n - 1:
                qt -= lr_t * (a if cov else -(1 - a))
                q[t + 1] = qt + integ
        return q

    def no_integrator(s, a, lr, KI, T_burnin, Tin, delta):
        return orig(s, a, lr, 0.0, T_burnin, Tin, delta)

    def burnin_14(s, a, lr, KI, T_burnin, Tin, delta):
        return orig(s, a, lr, KI, 14, Tin, delta)

    def full_alpha(s, a, lr, KI, T_burnin, Tin, delta):
        return orig(s, 2 * a, lr, KI, T_burnin, Tin, delta)

    def lr_window_sees_today(s, a, lr, KI, T_burnin, Tin, delta):
        # 前视：第 t 步的比例步长用到 s[t]（作者只用 s[t−7:t]）
        n, Cs, q, qt, miss = len(s), X.csat(Tin, delta), np.zeros(len(s)), 0.0, 0.0
        for t in range(n):
            lr_t = lr * (s[max(t - T_burnin, 0):t + 1].max() - s[max(t - T_burnin, 0):t + 1].min())
            cov = q[t] >= s[t]
            integ = KI * X._tan_sat((miss - t * a) * np.log(t + 1) / (Cs * (t + 1)))
            miss += 0.0 if cov else 1.0
            if t < n - 1:
                qt -= lr_t * (a if cov else -(1 - a))
                q[t + 1] = qt + integ
        return q

    return {"积分项提前计入当步": integrator_includes_today, "无积分项（KI=0）": no_integrator,
            "步长窗口 T_burnin=14": burnin_14, "目标漏覆盖用 α 而非 α/2": full_alpha,
            "比例步长窗口含当天（前视）": lr_window_sees_today}


def self_check(repo):
    orig = X.cpid_series
    caught = 0
    muts = _mutants()
    for name, fn in muts.items():
        X.cpid_series = fn
        try:
            qs, mine = ours(repo, "DE_price", "JSU-DNN")
        finally:
            X.cpid_series = orig
        ref = pickle.load(open(os.path.join(repo, "experiments", "tasks", "DE_price",
                                            "recalib_opt_grid_1_aggr_results.p"), "rb"))["results"]
        theirs = ref["OCQ-JSU-DNN"][qs].to_numpy(float)
        fin = np.isfinite(theirs) & np.isfinite(mine)
        hit = (not np.array_equal(np.isinf(mine), np.isinf(theirs))) or np.abs(mine[fin] - theirs[fin]).max() > 1e-8
        caught += hit
        print(f"  {'已捕获' if hit else '未捕获'}  {name}")
    print(f"\n捕获 {caught} / {len(muts)}")
    return 0 if caught == len(muts) else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.path.join(ROOT, "third_party", "PefCodeBench"))
    ap.add_argument("--tol", type=float, default=1e-8)
    ap.add_argument("--self-check", action="store_true")
    a = ap.parse_args()
    if a.self_check:
        return self_check(a.repo)
    fails = 0
    for task in TASKS:
        agg = os.path.join(a.repo, "experiments", "tasks", task, "recalib_opt_grid_1_aggr_results.p")
        if not os.path.exists(agg):
            print(f"  跳过 {task}：无存档")
            continue
        ref = pickle.load(open(agg, "rb"))["results"]
        for m in MODELS:
            qs, mine = ours(a.repo, task, m)
            theirs = ref[f"OCQ-{m}"][qs].to_numpy(float)
            fin = np.isfinite(theirs)
            same_inf = np.array_equal(np.isinf(mine), np.isinf(theirs))
            d = np.abs(mine[fin] - theirs[fin]).max() if fin.any() else 0.0
            ok = same_inf and d <= a.tol and mine.shape == theirs.shape
            fails += not ok
            print(f"  {'PASS' if ok else 'FAIL'}  {task:9s} OCQ-{m:8s} 形状 {mine.shape}  最大差 {d:.2e}"
                  + ("" if same_inf else "  （±∞ 位置不一致）"))
    print(f"\n失败 {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
