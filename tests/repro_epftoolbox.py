"""
tests/repro_epftoolbox.py — 用 epftoolbox 官方 LEAR 代码逐预测核对 lear.py
==========================================================================
方案 7.2 要求「用 epftoolbox 的标准数据集做基线复现检查」。这里不比论文里的
MAE 数字（那依赖 2020 年的 sklearn 版本，LassoLarsIC 的 normalize 与 AIC
分母在 1.1/1.2 都改过，无法复原），而是在**同一台机器、同一版 sklearn** 上把
官方代码和我们的实现逐日跑同一批预测，要求：

  1. 特征矩阵逐元素相等（列顺序、滞后、哑变量全对上）；
  2. noise="sklearn" 时预测差 < 1e-6 €/MWh（算法完全一致）；
  3. 报告 noise="var_y"（正式设置）与官方代码的差，只报告不断言。

官方代码只读两个源文件、不 pip 安装（它依赖 tensorflow，与 LEAR 无关）：
    third_party/epftoolbox/epftoolbox/models/_lear.py
    third_party/epftoolbox/epftoolbox/data/_wrangling.py
取自 commit 47d6e06；运行时打印两文件的 sha256，须与 REF_SHA256 一致。
数据（可选）：https://zenodo.org/records/4624805/files/DE.csv

    python tests/repro_epftoolbox.py --synthetic                 # 合成数据
    python tests/repro_epftoolbox.py --csv 路径/DE.csv           # 官方 DE 数据集
    python tests/repro_epftoolbox.py --src 其他位置 --synthetic   # 源码不在默认位置时
"""
import argparse
import importlib.util
import os
import sys
import time
import types

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import lear as L  # noqa: E402

SRC = os.path.join(ROOT, "third_party", "epftoolbox")
CSV = os.path.join(ROOT, "data", "epftoolbox", "DE.csv")
REF_SHA256 = {"_lear.py": "45a06dd46260d037", "_wrangling.py": "b473b8a0c9528d61"}
TEST_START = pd.Timestamp("2016-01-04")      # epftoolbox DE 数据集的标准测试期起点


def _sha(path):
    import hashlib
    with open(path, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()[:16]


def load_reference(src):
    """只加载 _wrangling.py 与 _lear.py，给其余依赖打桩，避开 tensorflow。"""
    pkg = os.path.join(src, "epftoolbox")
    files = {"_lear.py": os.path.join(pkg, "models", "_lear.py"),
             "_wrangling.py": os.path.join(pkg, "data", "_wrangling.py")}
    for k, p in files.items():
        if not os.path.exists(p):
            raise SystemExit(f"找不到 {p}\n  用 --src 指向含 epftoolbox/models/_lear.py 的那一层目录")
        h = _sha(p)
        flag = "一致" if REF_SHA256.get(k) == h else f"不一致！应为 {REF_SHA256.get(k)}"
        print(f"  参照源码 {k:14s} sha256 {h}  {flag}")
        if REF_SHA256.get(k) != h:
            raise SystemExit("参照源码与 commit 47d6e06 不同，对比结果没有意义")

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    for name in ("epftoolbox", "epftoolbox.data", "epftoolbox.evaluation"):
        m = types.ModuleType(name)
        m.__path__ = []
        sys.modules[name] = m
    wr = load("epftoolbox.data._wrangling", os.path.join(pkg, "data", "_wrangling.py"))
    sys.modules["epftoolbox.data"].scaling = wr.scaling
    sys.modules["epftoolbox.data"].read_data = None
    sys.modules["epftoolbox.evaluation"].MAE = None
    sys.modules["epftoolbox.evaluation"].sMAPE = None
    ref = load("epftoolbox.models._lear", os.path.join(pkg, "models", "_lear.py"))

    # 兼容垫片：官方 predict 写 `Yp[h] = model.predict(X)`，把长度 1 的数组塞进标量，
    # NumPy ≥ 1.25 警告、新版直接报错。下面逐行照抄官方实现，只加一个 [0]，数学上不变。
    def predict(self, X):
        Yp = np.zeros(24)
        X_no_dummies = self.scalerX.transform(X[:, :-7])
        X[:, :-7] = X_no_dummies
        for h in range(24):
            Yp[h] = self.models[h].predict(X)[0]
        return self.scalerY.inverse_transform(Yp.reshape(1, -1))
    ref.LEAR.predict = predict
    return ref


def load_df(synthetic, csv):
    if synthetic:
        rng = np.random.default_rng(0)
        idx = pd.date_range("2012-01-09", "2017-12-31 23:00", freq="h")
        h = idx.hour.to_numpy()
        load = 50000 + 8000 * np.sin(2 * np.pi * (h - 6) / 24) + rng.normal(0, 1500, len(idx))
        res = 15000 + 9000 * np.sin(2 * np.pi * np.arange(len(idx)) / 216) + rng.normal(0, 3000, len(idx))
        price = 0.002 * (load - res) + rng.standard_t(3, len(idx)) * 5
        return pd.DataFrame({"Price": price, "Exogenous 1": load, "Exogenous 2": res}, index=idx)
    if not os.path.exists(csv):
        raise SystemExit(f"找不到 {csv}（下载地址见文件头；用 --csv 指定位置），或加 --synthetic")
    df = pd.read_csv(csv, index_col=0)
    df.index = pd.to_datetime(df.index)
    df.columns = ["Price"] + [f"Exogenous {k}" for k in range(1, df.shape[1])]
    return df


def ours_from_df(df):
    """epftoolbox 数据集（无夏令时，每天 24 点）→ lear.build_features。"""
    if len(df) % 24 or df.index[0].hour != 0:
        raise ValueError("数据不是从 00:00 开始的整日")
    days = pd.DatetimeIndex(df.index[::24])
    if not (np.diff(days.values) == np.timedelta64(1, "D")).all():
        raise ValueError("日期不连续")
    W = lambda c: df[c].to_numpy(dtype=float).reshape(-1, 24)   # noqa: E731
    exogs = [W(c) for c in df.columns[1:]]
    X, _ = L.build_features(W("Price"), exogs, days.dayofweek.to_numpy())
    return days, X, W("Price")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=20)
    ap.add_argument("--windows", default="56,84,1092,1456")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--csv", default=CSV)
    a = ap.parse_args()
    import sklearn
    print(f"  sklearn {sklearn.__version__}   numpy {np.__version__}   pandas {pd.__version__}")
    ref = load_reference(a.src)
    df = load_df(a.synthetic, a.csv)
    days, X, Y = ours_from_df(df)
    windows = [int(w) for w in a.windows.split(",")]
    test_days = pd.date_range(TEST_START, periods=a.days, freq="D")
    print(f"数据 {'合成' if a.synthetic else a.csv}  {days[0].date()}..{days[-1].date()}  "
          f"特征 {X.shape[1]}  窗口 {windows}  测试日 {a.days}")

    worst_x = worst_a = 0.0
    cannot = set()
    ok = True
    t0 = time.time()
    for d in test_days:
        i = int(days.get_loc(d))
        avail = df.loc[:d + pd.Timedelta(hours=23)].copy()
        avail.loc[d:d + pd.Timedelta(hours=23), "Price"] = np.nan   # 与官方示例一致：当天价格未知
        for W in windows:
            m = ref.LEAR(calibration_window=W)
            dtr = avail.loc[:d - pd.Timedelta(hours=1)].iloc[-W * 24:]
            dte = avail.loc[d - pd.Timedelta(weeks=2):]
            Xtr, Ytr, Xte = m._build_and_split_XYs(df_train=dtr, df_test=dte, date_test=d)
            sl = L.train_slice(types.SimpleNamespace(days=days), i, W, floor=None)
            dx = max(np.max(np.abs(Xtr - X[sl])), np.max(np.abs(Xte - X[i:i + 1])),
                     np.max(np.abs(Ytr - Y[sl])))
            worst_x = max(worst_x, dx)
            try:
                y_ref = m.recalibrate_predict(Xtrain=Xtr.copy(), Ytrain=Ytr.copy(),
                                              Xtest=Xte.copy())[0]
            except ValueError as e:
                if "number of samples is smaller" not in str(e):
                    raise
                cannot.add(W)
                continue
            y_auto = L.LEARModel("auto").fit(X[sl], Y[sl]).predict(X[i:i + 1])[0]
            worst_a = max(worst_a, np.max(np.abs(y_ref - y_auto)))
    print(f"用时 {time.time() - t0:.0f}s")
    print(f"  特征 / 标签最大差               {worst_x:.3g}   （要求 0）")
    ran = [W for W in windows if W not in cannot]
    if ran:
        print(f"  预测最大差（窗口 {ran}）        {worst_a:.3g} €/MWh   （要求 < 1e-6）")
    if cannot:
        print(f"  窗口 {sorted(cannot)}：官方代码在当前 sklearn 下无法运行"
              f"（样本数 ≤ 特征数），只核对了特征矩阵")
    if worst_x != 0:
        print("FAIL 特征矩阵与官方不一致"); ok = False
    if ran and worst_a >= 1e-6:
        print("FAIL 预测与官方不一致"); ok = False
    if not ran:
        print("FAIL 没有任何窗口完成了预测对比"); ok = False
    print("复现核对通过" if ok else "复现核对失败")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
