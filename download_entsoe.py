"""
download_entsoe.py — 原始层下载器
================================
把 DE 与 ES 从 2015 年至今的数据按「市场 × 变量 × 年」落盘到 data/raw/，
同时写 data/meta/manifest.csv 记录行数、时间范围、sha256 和下载时刻。

设计原则
  1. 原始层是「版本化快照」，不是字面意义的只增不改：已存在的历史文件默认跳过，
     当年（或未收齐的年份）文件会重新请求并整体替换。替换前先比对新旧快照，
     出现「丢时间戳 / 丢列 / 原本有值变缺失」时拒绝覆盖（--allow-regression 可强制）。
  2. 全部以 UTC 存储，绝不在这一层做时区转换。
  3. 德国价格按价区分段：2018-10-01 之前 DE-AT-LU，之后 DE-LU，分文件存。
  4. 重下时若 sha256 与 manifest 中不同，说明 ENTSO-E 做了追溯修订，会打印警告。
  5. 当年文件（不完整年份）每次运行都会重新下载以追加新数据，
     这种变化是正常追加，不按“追溯修订”报警。--no-refresh-current 可关闭。

v2 修改：去掉重复的配置块；token 不再写死在代码里；当年文件自动刷新；
        manifest 增加 partial_year 列。
v3 修改：
  1. fetch 在按区间裁剪之后再判一次空，避免返回空表让 main 在 df.index[0] 崩溃。
  2. 落盘改为「先写 .tmp 再 os.replace」，中途失败不会留下半截文件。
  3. 当年刷新时比较共同时间戳，区分「正常追加」与「历史值被改写 / 行数变少」。
  4. 必需变量失败时 fail closed，不再只打印后正常退出。
  5. TOKEN 清空，只从环境变量读。

用法
    export ENTSOE_TOKEN=xxxx          # Windows: setx ENTSOE_TOKEN "xxxx"
    python download_entsoe.py
    python download_entsoe.py --markets DE --series price_dayahead --years 2024 2025
"""

import argparse
import hashlib
import os
import sys
import time
from datetime import datetime, timezone

import pandas as pd

try:
    from entsoe import EntsoePandasClient
    from entsoe.exceptions import NoMatchingDataError
except ImportError:
    sys.exit("请先安装: pip install entsoe-py")

# ----------------------------------------------------------------- 配置
ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "data", "raw")
META = os.path.join(ROOT, "data", "meta")
MANIFEST = os.path.join(META, "manifest.csv")

# 优先读环境变量 ENTSOE_TOKEN；没有时才用这里的值。
# 这个文件要开源到 GitHub，提交前务必把这里清空。
TOKEN = ""   # 一律用环境变量 ENTSOE_TOKEN；不要把 token 写进代码

START_YEAR = 2015
END_YEAR = datetime.now().year

# 价格价区分段：(entsoe-py 代码, 生效起, 生效止)。止为 None 表示至今。
PRICE_ZONES = {
    "DE": [
        ("DE_AT_LU", "2015-01-01", "2018-09-30T22:00"),
        ("DE_LU", "2018-09-30T22:00", None),
    ],
    "ES": [
        ("ES", "2015-01-01", None),
    ],
    # v9.20 R87：第三市场确认性复现（FR 为主，BE 为备选）；默认下载仍只含 DE、ES
    "FR": [
        ("FR", "2015-01-01", None),
    ],
    "BE": [
        ("BE", "2015-01-01", None),
    ],
}

# 基本面变量所用价区（与价格价区可能不同，见 README）
FUNDAMENTAL_ZONE = {"DE": "DE", "ES": "ES", "FR": "FR", "BE": "BE"}


def _load_forecast(c, z, s, e):
    try:
        return c.query_load_forecast(z, start=s, end=e, process_type="A01")
    except TypeError:                      # 旧版 entsoe-py 无 process_type
        return c.query_load_forecast(z, start=s, end=e)


def _wind_solar_forecast(c, z, s, e):
    try:
        return c.query_wind_and_solar_forecast(z, start=s, end=e,
                                               psr_type=None, process_type="A01")
    except TypeError:
        return c.query_wind_and_solar_forecast(z, start=s, end=e, psr_type=None)


# 变量名 -> (取数函数, 用价格价区还是基本面价区, 是否必需)
SERIES = {
    "price_dayahead":   (lambda c, z, s, e: c.query_day_ahead_prices(z, start=s, end=e),
                         "price", True),
    "load_forecast_da": (_load_forecast, "fundamental", True),
    "load_actual":      (lambda c, z, s, e: c.query_load(z, start=s, end=e),
                         "fundamental", True),
    "wind_solar_fc_da": (_wind_solar_forecast, "fundamental", True),
    "generation_actual": (lambda c, z, s, e: c.query_generation(z, start=s, end=e,
                                                                psr_type=None),
                          "fundamental", False),
    "net_position_da": (lambda c, z, s, e: c.query_net_position(z, start=s, end=e,
                                                                dayahead=True),
                        "price", False),

}
# ---------------------------------------------------------------------


def year_is_complete(last_utc, segment_end, step):
    """该分段是否已收齐：最后一条 + 一个步长是否触及分段终点。

    不能用「last_utc 是否以次年 01-01 开头」判断——fetch 按 [start, end) 裁剪，
    完整的 2015 小时文件最后一条必然是 2015-12-31 23:00，永远不是 2016-01-01，
    于是每个历史年都会被判为未收齐、每次运行都重下并覆盖。
    """
    if last_utc is None or pd.isna(last_utc):
        return False
    last_utc = pd.Timestamp(last_utc)
    if last_utc.tzinfo is None:
        last_utc = last_utc.tz_localize("UTC")
    return last_utc + step >= pd.Timestamp(segment_end) - pd.Timedelta(seconds=1)


def compare_snapshots(old, new):
    """比较同一文件的新旧快照，返回是否出现「变差」。

    NaN 不等于 NaN，所以不能直接用 `!=` 比较——完全没变的两张表也会报出差异。
    同时必须对齐 index 与列，否则列顺序变化会被当成值改写。
    """
    out = {"regressed": False, "changed_values": 0, "why": ""}
    lost_ts = old.index.difference(new.index)
    lost_cols = old.columns.difference(new.columns)
    notes = []
    if len(lost_ts):
        out["regressed"] = True
        notes.append(f"丢失 {len(lost_ts)} 个时间戳（最早 {lost_ts.min()}）")
    if len(lost_cols):
        out["regressed"] = True
        notes.append(f"丢失列 {list(lost_cols)}")

    cols = old.columns.intersection(new.columns)
    idx = old.index.intersection(new.index)
    if len(cols) and len(idx):
        a, b = old.loc[idx, cols], new.loc[idx, cols]
        same = a.eq(b) | (a.isna() & b.isna())       # NaN 视为相等
        out["changed_values"] = int((~same).to_numpy().sum())
        newly_na = int((a.notna() & b.isna()).to_numpy().sum())
        if newly_na:
            out["regressed"] = True
            notes.append(f"{newly_na} 个原本有值的单元变成缺失")
    if len(new) > len(old):
        notes.append(f"新增 {len(new) - len(old)} 行（正常追加）")
    out["why"] = "；".join(notes)
    return out


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def segments_for_year(market, series_key, year):
    """返回该年需要下载的 [(价区, start_utc, end_utc), ...]，已按价区切分。"""
    _, zone_kind, _ = SERIES[series_key]
    y0 = pd.Timestamp(f"{year}-01-01", tz="UTC")
    y1 = pd.Timestamp(f"{year + 1}-01-01", tz="UTC")
    # 不要请求未来
    y1 = min(y1, pd.Timestamp.now(tz="UTC").floor("D") + pd.Timedelta(days=2))
    if y0 >= y1:
        return []

    if zone_kind == "fundamental":
        return [(FUNDAMENTAL_ZONE[market], y0, y1)]

    out = []
    for zone, zs, ze in PRICE_ZONES[market]:
        a = max(y0, pd.Timestamp(zs, tz="UTC"))
        b = min(y1, pd.Timestamp(ze, tz="UTC")) if ze else y1
        if a < b:
            out.append((zone, a, b))
    return out


def to_frame(obj):
    """Series / DataFrame 统一成 DataFrame；MultiIndex 列拍平。"""
    if isinstance(obj, pd.Series):
        obj = obj.rename("value").to_frame()
    obj = obj.copy()
    if isinstance(obj.columns, pd.MultiIndex):
        obj.columns = ["|".join(str(p) for p in col if str(p) != "")
                       for col in obj.columns]
    return obj


def fetch(client, func, zone, start, end, retries=3):
    for k in range(retries):
        try:
            df = to_frame(func(client, zone, start, end))
            if df.empty:
                return None
            df.index = pd.to_datetime(df.index, utc=True)
            df = df[(df.index >= start) & (df.index < end)]
            if df.empty:          # API 返回了数据但全部落在请求区间之外
                return None
            df.index.name = "timestamp_utc"
            return df.sort_index()
        except NoMatchingDataError:
            return None
        except Exception as exc:
            msg = str(exc)[:160]
            if k == retries - 1:
                print(f"      放弃: {msg}")
                return "ERROR"
            print(f"      重试 {k + 1}/{retries}: {msg}")
            time.sleep(6 * (k + 1))
    return "ERROR"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--markets", nargs="*", default=["DE", "ES"])
    ap.add_argument("--series", nargs="*", default=list(SERIES))
    ap.add_argument("--years", nargs="*", type=int,
                    default=list(range(START_YEAR, END_YEAR + 1)))
    ap.add_argument("--force", action="store_true", help="覆盖已存在的文件")
    ap.add_argument("--allow-regression", action="store_true",
                    help="即使新数据丢失时间戳/列/值，也强制覆盖旧文件")
    ap.add_argument("--no-refresh-current", action="store_true",
                    help="当年文件已存在时也跳过（默认会重新下载当年以追加新数据）")
    args = ap.parse_args()

    token = os.environ.get("ENTSOE_TOKEN") or TOKEN
    if not token:
        sys.exit("请在脚本顶部填写 TOKEN，或设置环境变量 ENTSOE_TOKEN")
    client = EntsoePandasClient(api_key=token)


    os.makedirs(META, exist_ok=True)
    _man = pd.read_csv(MANIFEST) if os.path.exists(MANIFEST) else None
    old = _man.set_index("path")["sha256"].to_dict() if _man is not None else {}
    old_complete = (_man.set_index("path")["complete"].to_dict()
                    if _man is not None and "complete" in _man.columns else {})
    rows, failures = [], []

    for market in args.markets:
        for skey in args.series:
            func, _, required = SERIES[skey]
            outdir = os.path.join(RAW, market, skey)
            os.makedirs(outdir, exist_ok=True)
            print(f"\n=== {market} / {skey} ===")

            for year in args.years:
                for zone, s, e in segments_for_year(market, skey, year):
                    fname = f"{skey}__{zone}__{year}.csv"
                    fpath = os.path.join(outdir, fname)
                    rel = os.path.relpath(fpath, ROOT)

                    # 「未收齐」不等于「就是今年」：跨年后上一年若没收满也要继续刷新。
                    # 但历史年只有在 manifest 明确记录未收齐时才重下——
                    # 没有记录时按「已收齐」处理，宁可漏刷也不要默认覆盖全部历史。
                    now = datetime.now(timezone.utc)
                    is_current = (year == now.year)
                    known_incomplete = (old_complete.get(rel) is False)
                    partial = is_current or known_incomplete
                    refresh = partial and not args.no_refresh_current
                    if os.path.exists(fpath) and not (args.force or refresh):
                        print(f"  {fname}  已存在，跳过")
                        continue

                    prev = None
                    if os.path.exists(fpath):
                        try:
                            prev = pd.read_csv(fpath, index_col=0)
                            prev.index = pd.to_datetime(prev.index, utc=True)
                        except Exception:
                            prev = None

                    df = fetch(client, func, zone, s, e)
                    if df is None:
                        tag = "无数据" if not required else "无数据(必需变量!)"
                        print(f"  {fname}  {tag}")
                        if required:
                            failures.append((rel, "empty"))
                        continue
                    if isinstance(df, str):
                        failures.append((rel, "error" if required else "error_optional"))
                        continue

                    # 先比对再落盘：原子替换只防写一半，不防「完整写入一份更差的数据」。
                    if prev is not None:
                        verdict = compare_snapshots(prev, df)
                        if verdict["regressed"] and not args.allow_regression:
                            print(f"  !! {fname} 拒绝覆盖：{verdict['why']}")
                            print(f"     旧文件保留。确认无误后加 --allow-regression 重跑。")
                            failures.append((rel, "regression"))
                            continue
                        if verdict["changed_values"]:
                            print(f"  !! {fname} 有 {verdict['changed_values']} 个历史值被改写"
                                  f"（非单纯追加）")
                        if verdict["why"]:
                            print(f"     {verdict['why']}")

                    tmp = fpath + ".tmp"
                    df.to_csv(tmp, encoding="utf-8")
                    os.replace(tmp, fpath)          # 原子替换
                    digest = sha256_of(fpath)
                    if rel in old and old[rel] != digest and not partial:
                        print(f"  !! {fname} 内容与上次不同 —— ENTSO-E 可能做了追溯修订")

                    step = df.index.to_series().diff().mode()
                    rows.append({
                        "path": rel, "market": market, "series": skey, "zone": zone,
                        "year": year, "rows": len(df), "cols": df.shape[1],
                        "first_utc": df.index[0].isoformat(),
                        "last_utc": df.index[-1].isoformat(),
                        "resolution": str(step.iloc[0]) if len(step) else "NA",
                        "sha256": digest,
                        "segment_end_utc": e.isoformat(),
                        "complete": year_is_complete(
                            df.index[-1], e,
                            step.iloc[0] if len(step) else pd.Timedelta("1h")),
                        "partial_year": partial,
                        "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    })
                    print(f"  {fname}  {len(df):>6} 行  {rows[-1]['resolution']}")
                    time.sleep(0.5)

    if rows:
        new = pd.DataFrame(rows)
        if os.path.exists(MANIFEST):
            new = pd.concat([pd.read_csv(MANIFEST), new], ignore_index=True)
            new = new.drop_duplicates(subset="path", keep="last")
        new.sort_values(["market", "series", "year"]).to_csv(
            MANIFEST, index=False, encoding="utf-8-sig")
        print(f"\n清单已更新: {MANIFEST}（{len(new)} 条）")

    if failures:
        print("\n以下条目需要关注:")
        for rel, why in failures:
            print(f"  [{why}] {rel}")
        blocking = [f for f in failures if f[1] != "error_optional"]
        if blocking:
            sys.exit(f"必需变量存在 {len(blocking)} 个缺失/错误/拒绝覆盖条目，"
                     f"本次运行视为无效；请先解决上述条目再跑 build_panel.py")
        print("（以上均为可选变量，不阻断后续建表）")


if __name__ == "__main__":
    main()
