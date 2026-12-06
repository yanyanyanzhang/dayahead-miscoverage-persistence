"""
make_table1.py — 方案A Table 1 与分组诊断 (v6)
==================================================
v5 -> v6 的修改（首轮实测与独立复核后）
  1. rolling_min_counts 在每个 key 的完整时间网格上滚动，而不是只在命中行上。
     旧版会跳过「整段没有样本」的空窗：某组若只在测试期最后一年出现，
     旧版报 365，真值是 0。
  2. 输出路径加入尖峰窗口、波动窗口与时段范围，并写入独立 run 目录。
     旧版 suf 只含市场与阈值模式，`--spike-window 365` 会覆盖 90 天的结果文件。
  3. 每次运行归档 run_manifest.json：生效配置、脚本与输入 parquet 的 sha256、
     环境版本、UTC 运行时刻。论文里的每个数字都能回指到一个 run_id。
  4. 分别统计「因变量或阈值缺失而无法判组」的行数，不再把它们静默算作组外。
  5. 被跳过的轴记入 group_config，不再只打印一行。
  6. 稀疏统计分清分母：主轴 24×5=120 格，含全样本 144 格，再含交叠 216 格。
  7. 三个纯物理交叠改称 G_A 审计交集，只作评估，不计入校准粒度判据。
  8. --vol-lookback 分别记录 requested 与 effective，不再把没生效的值写成生效值。

重要限定（论文必须照此写）
  * 本脚本默认在测试期上统计，属描述性诊断。任何据此做出的设计选择
    （尖峰窗口、校准粒度、回退规则）都必须在训练期与开发期上重做：
        python make_table1.py --market ES --test 2015-04-01 2021-01-01
    测试期的同类数字只作事后核对。
  * n_min 是工程阈值而非统计保证：p=0.9、n=30 时独立伯努利标准误约 5.5 pp，
    时序相关还会放大；MVP 维护的是「组 × 阈值桶」状态，组内总量达标不等于桶内够。

用法
    python make_table1.py --market DE
    python make_table1.py --market ES --spike-window 365
    python make_table1.py --market ES --test 2015-04-01 2021-01-01   # 开发期决策
    python make_table1.py --market DE --threshold-mode frozen        # 对照
"""

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
PROC = os.path.join(ROOT, "data", "processed")
SPLITS = os.path.join(ROOT, "data", "splits")
OUT = os.path.join(ROOT, "data", "meta")
RUNS = os.path.join(OUT, "runs")

try:
    from periods import load_periods
    _P = load_periods()
    DEFAULT_DEV = (_P["phases"]["dev_network"][0], _P["phases"]["dev_calib"][1])
    DEFAULT_TEST = tuple(_P["phases"]["test"])
except (SystemExit, FileNotFoundError, KeyError) as _e:
    print(f"  （未读到 periods.yaml：{_e}；使用内置时段）")
    DEFAULT_DEV = ("2020-01-01", "2021-01-01")
    DEFAULT_TEST = ("2021-07-01", "2025-10-01")

BLOCKS = {"00-05": range(0, 6), "06-09": range(6, 10), "10-15": range(10, 16),
          "16-20": range(16, 21), "21-23": range(21, 24)}

# 分组轴：(组名, 列名, 分位数, 方向, 阈值窗口天数)
# 窗口长度按变量的持续性尺度设定：慢变量 365 天，受制度冲击的快变量 90 天。
# res_share_fc 不作为独立轴：与 residual_load_fc 近乎恒等（实测 r ≈ −0.90）。
AXES = [
    ("高波动",     "price_vol_h14",    0.80, ">", 90),
    ("高残余负荷", "residual_load_fc", 0.80, ">", 365),
    ("低残余负荷", "residual_load_fc", 0.20, "<", 365),
    ("高爬坡",     "rl_ramp_abs",      0.80, ">", 365),
    ("高净进口",   "netpos_import_lag1d", 0.80, ">", 90),    # 事前；净头寸有制度反转
]
# 纯物理交集：不含风险头输出，不属于 G_L，只作审计/评估组（方案 5.3 的 G_A）
OVERLAPS = [("高波动", "高残余负荷"), ("高爬坡", "低残余负荷"),
            ("高爬坡", "高残余负荷")]

DIAG_VARS = ["price_vol_h14", "price_vol_7d", "residual_load_fc", "rl_ramp_abs",
             "res_share_fc", "netpos_import_lag1d", "netpos_import", "load_fc"]

REQUIRED_COLS = ["price", "delivery_hour", "local_time", "dst_dup",
                 "price_vol_h14", "residual_load_fc", "rl_ramp_abs"]

VOL_LOOKBACK_EFFECTIVE = 14        # 由 build_panel.VOL_LOOKBACK_DAYS 决定


def block_of(h):
    for name, hrs in BLOCKS.items():
        if h in hrs:
            return name
    return "NA"


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------- 阈值
def frozen_threshold(dev, panel, col, q):
    by_hour = {int(h): float(s.quantile(q))
               for h, s in dev.groupby("delivery_hour")[col]}
    return panel["delivery_hour"].map(by_hour).astype(float)


def rolling_threshold(panel, col, q, window=365, min_periods=None):
    """同交付小时、过去 window 天的滚动分位数。shift(1) 排除当期，无前视。

    小时表中每个 delivery_hour 组每天恰好一行，所以 rolling(window) 就是
    window 天。窗口太短会让阈值估计本身的噪声盖过信号，不建议短于 30 天。
    """
    if min_periods is None:
        min_periods = max(30, window // 4)
    return (panel[col]
            .groupby(panel["delivery_hour"])
            .transform(lambda s: s.shift(1).rolling(window, min_periods=min_periods)
                       .quantile(q)))


def build_groups(panel, dev, mode, spike_window, vol_window, overrides=None):
    """在全样本上构造分组掩码（阈值需要历史，不能只在测试期上算）。"""
    overrides = overrides or {}
    masks, used, eligible = {}, {}, {}
    for name, col, q, direction, win in AXES:
        if col not in panel.columns or panel[col].notna().sum() < 500:
            print(f"    （跳过 {name}：缺少 {col}）")
            used[name] = {"col": col, "skipped": True,
                          "reason": "列不存在或有效值少于 500"}
            continue

        w = overrides.get(name, vol_window if col.startswith("price_vol") else win)
        thr = (rolling_threshold(panel, col, q, window=w) if mode == "rolling"
               else frozen_threshold(dev, panel, col, q))
        raw = (panel[col] > thr) if direction == ">" else (panel[col] < thr)
        # 三值：eligible（能判）/ member（判为组内）。缺失既不是组内也不是「已知组外」，
        # 风险头训练时不得把 unknown 当负例。
        eligible[name] = panel[col].notna() & thr.notna()
        undecidable = int((~eligible[name]).sum())
        masks[name] = raw.fillna(False)
        used[name] = {"col": col, "q": q, "dir": direction, "skipped": False,
                      "window_days": w if mode == "rolling" else None,
                      "undecidable_rows": undecidable}

    for a, b in OVERLAPS:
        if a in masks and b in masks:
            masks[f"{a}∩{b}"] = masks[a] & masks[b]
            eligible[f"{a}∩{b}"] = eligible[a] & eligible[b]

    # ---- G_E：只用于评估，含出清后才知道的量 ----
    masks["[G_E] 实际负价"] = (panel["price"] < 0).fillna(False)
    eligible["[G_E] 实际负价"] = panel["price"].notna()
    ucol = f"u_high_{spike_window}d"
    if ucol not in panel.columns:
        raise SystemExit(f"缺少 {ucol}：请在 build_panel.SPIKE_WINDOWS_DAYS 里加入 "
                         f"{spike_window} 后重跑 build_panel.py")
    masks["[G_E] 实际尖峰"] = (panel["price"] > panel[ucol]).fillna(False)
    eligible["[G_E] 实际尖峰"] = panel["price"].notna() & panel[ucol].notna()
    used["[G_E] 实际尖峰"] = {"col": ucol, "undecidable_rows":
                              int((panel["price"].isna() | panel[ucol].isna()).sum())}
    if "netpos_import" in panel.columns:
        w_np = used.get("高净进口", {}).get("window_days") or 90
        thr = rolling_threshold(panel, "netpos_import", 0.80, window=w_np)
        masks["[G_E] 实际高净进口"] = (panel["netpos_import"] > thr).fillna(False)
        eligible["[G_E] 实际高净进口"] = panel["netpos_import"].notna() & thr.notna()
        used["[G_E] 实际高净进口"] = {
            "col": "netpos_import", "window_days": w_np,
            "note": "与 G_D 高净进口同变量同窗口同分位，严格满足 G_D(d,h)=G_E(d-1,h)"}

    return masks, used, eligible


# --------------------------------------------------------------- 统计
def counts_by(df, groups, key):
    tab = pd.DataFrame(index=sorted(df[key].unique()))
    for name, mask in groups.items():
        tab[name] = df.loc[mask].groupby(key).size()
    tab = tab.fillna(0).astype(int)
    tab.index.name = key
    return tab


def rolling_min_counts(df, groups, key, window="365D"):
    """每个 key 值上，测试期内任意 window 窗口内的最小命中数。

    必须在该 key 的完整时间网格上滚动，而不是只在命中行上滚动——
    否则一整段没有样本的空白期会被整体跳过，稀疏组的最差窗口被系统性高估。
    """
    rows = {}
    for name, mask in groups.items():
        per = {}
        for k, sub in df.groupby(key):          # 用全部行，不是 df.loc[mask]
            idx = sub.index.sort_values()
            hit = pd.Series(mask.reindex(idx).fillna(False).astype(int).values,
                            index=idx)
            roll = hit.rolling(window).sum()
            valid = roll[roll.index >= idx[0] + pd.Timedelta(window)]
            per[k] = int(valid.min()) if len(valid) else int(roll.iloc[-1])
        rows[name] = pd.Series(per)
    tab = pd.DataFrame(rows).fillna(0).astype(int)
    tab.index.name = key
    return tab.sort_index()


def to_markdown(tab, title):
    lines = [f"**{title}**", "",
             "| " + str(tab.index.name) + " | " + " | ".join(map(str, tab.columns)) + " |",
             "|" + "---|" * (len(tab.columns) + 1)]
    for i, row in tab.iterrows():
        lines.append(f"| {i} | " + " | ".join(str(v) for v in row.values) + " |")
    return "\n".join(lines) + "\n"


def safe_to_csv(df, path, **kw):
    try:
        df.to_csv(path, **kw)
    except PermissionError:
        alt = path.replace(".csv", "_new.csv")
        df.to_csv(alt, **kw)
        print(f"  （{os.path.basename(path)} 被占用，改写 {os.path.basename(alt)}）")


# --------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", default="DE")
    ap.add_argument("--threshold-mode", choices=["rolling", "frozen"], default="rolling")
    ap.add_argument("--vol-window", type=int, default=90,
                    help="波动率轴的阈值窗口天数，不建议短于 30")
    ap.add_argument("--vol-lookback", type=int, default=VOL_LOOKBACK_EFFECTIVE,
                    help="（只作记录）按小时波动率的回看天数，实际由 build_panel 决定")
    ap.add_argument("--spike-window", type=int, default=90)
    ap.add_argument("--dev", nargs=2, default=DEFAULT_DEV)
    ap.add_argument("--test", nargs=2, default=DEFAULT_TEST,
                    help="统计区间。做设计决策时应指向训练+开发期")
    ap.add_argument("--n-min", type=int, default=30)
    ap.add_argument("--axis-window", nargs="*", default=[], metavar="组名=天数",
                    help="覆盖单个轴的阈值窗口，如 --axis-window 高净进口=90")
    args = ap.parse_args()

    path = os.path.join(PROC, f"{args.market}_hourly.parquet")
    if not os.path.exists(path):
        raise SystemExit(f"找不到 {path}，请先跑 build_panel.py")
    panel = pd.read_parquet(path)
    if "dst_dup" in panel:
        panel = panel[~panel["dst_dup"].astype(bool)]
    miss = [c for c in REQUIRED_COLS if c not in panel.columns]
    if miss:
        raise SystemExit(f"{path} 缺少列 {miss}，请先用 build_panel.py v4 重建")
    if args.vol_lookback != VOL_LOOKBACK_EFFECTIVE:
        print(f"  注意：--vol-lookback={args.vol_lookback} 不生效，"
              f"实际回看天数由 build_panel.VOL_LOOKBACK_DAYS={VOL_LOOKBACK_EFFECTIVE} 决定；"
              f"配置里分别记录 requested 与 effective")
    panel["block"] = panel["delivery_hour"].map(block_of)

    loc = pd.to_datetime(panel["local_time"])
    dev = panel[(loc >= args.dev[0]) & (loc < args.dev[1])]
    in_test = (loc >= args.test[0]) & (loc < args.test[1])
    if not in_test.any():
        raise SystemExit("统计区间为空")
    if args.threshold_mode == "frozen" and dev.empty:
        raise SystemExit("frozen 模式需要非空的开发期")
    if args.threshold_mode == "frozen" and args.test[0] < args.dev[1]:
        print(f"  !! frozen 模式把开发期（{args.dev[0]}..{args.dev[1]}）的阈值"
              f"映射到了 {args.test[0]} 起的统计区间，其中包含开发期结束之前的时段——"
              f"这些行的分组用到了当时还不存在的信息。"
              f"该运行只能作描述性对照，不得用于任何事前预测的评估。")

    overrides = {}
    for kv in args.axis_window:
        k, v = kv.split("=")
        if k not in {n for n, *_ in AXES}:
            raise SystemExit(f"--axis-window 里的组名 {k} 不存在")
        overrides[k] = int(v)
    if overrides:
        print(f"单轴窗口覆盖: {overrides}")
    masks_all, used, elig_all = build_groups(panel, dev, args.threshold_mode,
                                             args.spike_window, args.vol_window,
                                             overrides)
    test = panel[in_test]
    groups = {"全样本": pd.Series(True, index=test.index)}
    groups.update({k: v[in_test] for k, v in masks_all.items()})

    # ---- 运行标识：任何影响结果的参数都进路径，避免互相覆盖 ----
    cfg = {
        "market": args.market,
        "threshold_mode": args.threshold_mode,
        "vol_lookback_days_requested": args.vol_lookback,
        "vol_lookback_days_effective": VOL_LOOKBACK_EFFECTIVE,
        "vol_threshold_window_days": args.vol_window,
        "spike_window_days": args.spike_window,
        "dev_period": list(args.dev), "test_period": list(args.test),
        "n_min": args.n_min, "axis_window_overrides": overrides,
        "axes": used,
        "audit_overlaps_G_A": [f"{a}∩{b}" for a, b in OVERLAPS],
        "note": "阈值只用历史信息+shift(1)，无前视；交叠组只作评估，不参与校准更新",
    }
    # 配置 ID 只描述方法；执行 ID 还要纳入输入与源码，否则改了数据或脚本
    # 再跑同一配置会静默覆盖旧 run，归档就不可信了。
    in_sha = sha256_of(path)
    src_sha = sha256_of(os.path.abspath(__file__))
    cfg_hash = hashlib.sha256(
        json.dumps(cfg, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:10]
    exec_hash = hashlib.sha256(
        (cfg_hash + in_sha + src_sha).encode()).hexdigest()[:10]
    suf = (f"{args.market}_{args.threshold_mode}"
           f"_sp{args.spike_window}_vol{args.vol_window}"
           f"_{args.test[0][:7]}-{args.test[1][:7]}")
    if overrides:
        suf += "_" + "-".join(f"{k}{v}" for k, v in sorted(overrides.items()))
    run_id = f"{suf}_{cfg_hash}_{exec_hash}"
    run_dir = os.path.join(RUNS, run_id)
    if os.path.exists(run_dir):
        print(f"  该配置+输入+源码的 run 已存在，跳过重算：{run_dir}\n"
              f"  （要强制重跑请先删除该目录）")
        return
    os.makedirs(run_dir, exist_ok=False)
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(SPLITS, exist_ok=True)

    manifest = {
        "run_id": run_id,
        "config": cfg,
        "config_hash": cfg_hash, "exec_hash": exec_hash,
        "input_parquet": os.path.relpath(path, ROOT),
        "input_sha256": in_sha,
        "script_sha256": src_sha,
        "column_roles_sha256": (sha256_of(os.path.join(OUT, "column_roles.csv"))
                                if os.path.exists(os.path.join(OUT, "column_roles.csv"))
                                else None),
        "periods_yaml_sha256": (sha256_of(os.path.join(SPLITS, "periods.yaml"))
                                if os.path.exists(os.path.join(SPLITS, "periods.yaml"))
                                else None),
        "python": sys.version.split()[0],
        "pandas": pd.__version__, "numpy": np.__version__,
        "run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows_in_range": int(len(test)),
    }
    with open(os.path.join(run_dir, "run_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    with open(os.path.join(run_dir, "group_config.yaml"), "w",
              encoding="utf-8") as f:
        f.write(f"run_id: {json.dumps(run_id, ensure_ascii=False)}\n")
        for k, v in cfg.items():
            f.write(f"{k}: {json.dumps(v, ensure_ascii=False)}\n")

    print(f"run_id: {run_id}")
    print(f"阈值模式: {args.threshold_mode}   "
          f"波动率窗口: {args.vol_window} 天（回看 {VOL_LOOKBACK_EFFECTIVE} 天）   "
          f"尖峰窗口: {args.spike_window} 天")
    print(f"统计区间 {args.test[0]} .. {args.test[1]}  共 {len(test)} 行")
    if tuple(args.test) == tuple(DEFAULT_TEST):
        print("  注意：当前统计区间就是测试期。据此做出的设计选择必须在训练+开发期"
              "重做一遍（--test 2015-04-01 2021-01-01），测试期结果只作事后核对。")
    print()

    # ---- 无法判组的行数 ----
    print("各组在本统计区间内的可判定情况（n_eligible / n_unknown / n_member）：")
    elig_rows = []
    for g in [k for k in groups if k != "全样本"]:
        e = elig_all.get(g)
        e = e[in_test] if e is not None else pd.Series(True, index=test.index)
        m = groups[g]
        elig_rows.append({"group": g, "n_total": len(test),
                          "n_eligible": int(e.sum()),
                          "n_unknown": int((~e).sum()),
                          "n_member": int((m & e).sum()),
                          "rate_on_eligible": round(float((m & e).sum() / max(e.sum(), 1)), 4)})
    elig_tab = pd.DataFrame(elig_rows).set_index("group")
    print(elig_tab.to_string())
    print("  注意：rate_on_eligible 以可判定行为分母；不同尖峰窗口的暖机长度不同，"
          "跨窗口比较必须用共同可判定支持集，不能直接比全网格命中数。\n")

    # ---- 分组变量相关性 ----
    cols = [c for c in DIAG_VARS if c in test.columns]
    if len(cols) > 1:
        print("分组变量相关系数（注意：这是原始变量相关，不等于组掩码重叠，"
              "也不等于信息冗余）：")
        corr = test[cols].corr().round(2)
        print(corr.to_string())
        safe_to_csv(corr, os.path.join(run_dir, "axis_corr.csv"), encoding="utf-8-sig")

    # ---- 组占比 ----
    print("\n组占比（校准组目标 20%）：")
    for name, mask in groups.items():
        if name == "全样本":
            continue
        s = mask.mean()
        flag = ("  <-- 退化" if (not name.startswith("[G_E]") and "∩" not in name
                                and (s > 0.35 or s < 0.08)) else "")
        print(f"    {name:22s} {int(mask.sum()):6d}  {s:6.1%}{flag}")

    # ---- 交叠冗余 ----
    print("\nG_A 审计交集的重叠度（Jaccard > 0.6 视为掩码冗余）：")
    for a, b in OVERLAPS:
        ab = f"{a}∩{b}"
        if ab not in groups:
            continue
        A, B, AB = groups[a], groups[b], groups[ab]
        print(f"    {ab:24s} P(A|B)={AB.sum() / max(B.sum(), 1):.2f}  "
              f"P(B|A)={AB.sum() / max(A.sum(), 1):.2f}  "
              f"Jaccard={AB.sum() / max((A | B).sum(), 1):.2f}")

    # ---- 样本量表 ----
    hour_tab = counts_by(test, groups, "delivery_hour")
    block_tab = counts_by(test, groups, "block")
    roll_tab = rolling_min_counts(test, groups, "delivery_hour")
    roll_block = rolling_min_counts(test, groups, "block")
    yr = pd.to_datetime(test["local_time"]).dt.year
    year_tab = pd.DataFrame({n: test.loc[m].groupby(yr[m]).size()
                             for n, m in groups.items()}).fillna(0).astype(int)
    year_tab.index.name = "year"

    safe_to_csv(elig_tab, os.path.join(run_dir, "table1_eligibility.csv"),
                encoding="utf-8-sig")
    for tab, fn in [(hour_tab, "table1_hour_counts"),
                    (block_tab, "table1_block_counts"),
                    (roll_tab, "table1_hour_rolling365_min"),
                    (roll_block, "table1_block_rolling365_min"),
                    (year_tab, "table1_by_year")]:
        safe_to_csv(tab, os.path.join(run_dir, f"{fn}.csv"), encoding="utf-8-sig")

    md = os.path.join(run_dir, "table1.md")
    with open(md, "w", encoding="utf-8") as f:
        f.write(f"# Table 1（{args.market}，{args.threshold_mode} 阈值，"
                f"尖峰窗口 {args.spike_window} 天）\n\nrun_id: `{run_id}`\n\n")
        for tab, t in [(roll_tab, "按交付小时，滚动365天窗口内最小样本量"),
                       (hour_tab, "按交付小时，区间总量"),
                       (roll_block, "按时段块，滚动365天最小样本量"),
                       (year_tab, "按年份")]:
            f.write(to_markdown(tab, t) + "\n")

    # ---- 年度均衡性诊断 ----
    print("\n各组逐年占比（判据：主轴各年应落在 10%-35%）：")
    share = year_tab.div(year_tab["全样本"], axis=0)
    main_axes = [n for n, *_ in AXES if n in groups]
    print((share[main_axes] * 100).round(1).to_string())
    for n in main_axes:
        lo, hi = share[n].min(), share[n].max()
        if lo < 0.05 or hi / max(lo, 1e-9) > 4:
            print(f"    !! {n}：年度占比 {lo:.1%} .. {hi:.1%}，波动过大。"
                  f"先排查数据缺失，再考虑缩短该轴的阈值窗口"
                  f"（也可能是需要解释的分布漂移，不必然是阈值错误）")

    # ---- 粒度决策 ----
    axis_only = [g for g in groups if g in {n for n, *_ in AXES}]
    overlap_only = [g for g in groups if "∩" in g]
    calib = [g for g in groups if not g.startswith("[G_E]")]
    print(f"\n判据：滚动365天窗口内样本量 < {args.n_min}"
          f"（注意 n_min 是工程阈值，不是覆盖率保证：p=0.9、n=30 的标准误约 5.5 pp）")
    for label, cols_ in [("主轴", axis_only), ("G_A 审计交集", overlap_only),
                         ("全部校准候选（含全样本与交叠）", calib)]:
        for gran, tab in [("24 个交付小时", roll_tab), ("5 个时段块", roll_block)]:
            sub = tab[cols_]
            bad = int((sub < args.n_min).sum().sum())
            print(f"  {label:22s} {gran:12s} {sub.size:4d} 格，"
                  f"{bad} 格过稀疏 ({bad / max(sub.size, 1):.0%})")

    bad_by_group = (roll_tab < args.n_min).sum()
    main_bad = {g: int(v) for g, v in bad_by_group.items()
                if v > 0 and g in axis_only}
    over_bad = {g: int(v) for g, v in bad_by_group.items() if v > 0 and "∩" in g}
    print("\n稀疏归因：")
    print(f"  主轴         {main_bad if main_bad else '全部干净'}")
    print(f"  G_A 审计交集 {over_bad if over_bad else '全部干净'}")
    FEW = 6          # 每个主轴最多允许几个小时格走逐格兜底
    if main_bad:
        print("  主轴稀疏格子（交付小时: 滚动最小样本量）：")
        for g in main_bad:
            cells = roll_tab[g][roll_tab[g] < args.n_min]
            print(f"    {g}: " + ", ".join(f"{h}时:{v}" for h, v in cells.items()))
    if not main_bad or max(main_bad.values()) <= FEW:
        print("\n建议：主轴按 24 个交付小时维护校准器状态"
              + ("，上面列出的个别格子按方案A 5.3 退到所在时段块" if main_bad else "")
              + "；G_A 审计交集只作评估组，按全时段汇总报告。")
    else:
        print("\n建议：先排查主轴稀疏的成因——依次检查该变量的缺失情况、"
              "年度占比是否塌陷、是否存在趋势使当期值长期够不到滚动阈值，"
              "再决定是否缩短窗口。")

    # ---- G_E ----
    ge = [g for g in groups if g.startswith("[G_E]")]
    if ge:
        print("\n事后评估组逐年分布：")
        print(year_tab[ge].to_string())
        print("\n事后组逐小时滚动365天最小样本量：")
        print(roll_tab[ge].T.to_string())
        for g in ge:
            n = int(groups[g].sum())
            rmin = int(roll_tab[g].min())
            # n=0 时标准误无定义，不能用 max(n,1) 糊成 30 pp
            se = (f"{np.sqrt(.9 * .1 / n) * 100:.2f} pp" if n > 0 else "未定义（组内无样本）")
            print(f"    {g:16s} n={n:6d}  占比 {n / len(test):5.1%}  "
                  f"逐小时滚动最小 {rmin:3d}  "
                  f"独立伯努利近似标准误（假定 p=0.9）≈ {se}")
            if n == 0:
                print(f"      !! {g} 在本区间内没有任何样本。若该组对应一个风险头，"
                      f"该头在此区间无法训练，须按冷启动规则禁用。")
        print("    上面这个数只是「若真实覆盖率恰为 0.9、且各次覆盖相互独立」时的标准误，"
              "既不是 Wilson 区间，也不代表模型已达到 90% 覆盖；"
              "覆盖事件在时间上高度聚集，实际区间须用按日分块 bootstrap 给出。")
        print("    逐小时滚动最小为 0 的事后组只能按全时段汇总并按制度分段报告。")

    print(f"\n已写出 {run_dir}")
    # latest 指针可覆盖，指向本次 run
    with open(os.path.join(SPLITS, f"group_config_{suf}_latest.yaml"), "w",
              encoding="utf-8") as f:
        f.write(f"run_id: {json.dumps(run_id, ensure_ascii=False)}\n")
        f.write(f"run_dir: {json.dumps(os.path.relpath(run_dir, ROOT), ensure_ascii=False)}\n")
    open(os.path.join(run_dir, "_COMPLETE"), "w").close()   # 写完标记
    print(f"分组配置 {os.path.join(run_dir, 'group_config.yaml')}")


if __name__ == "__main__":
    main()
