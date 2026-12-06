"""任务 5（R74、R75）与任务 9（R78 (d)）：集合解释、以 90% 为锚的嵌套后处理、统一评分、逐小时检验。

输入：主骨干 TFT 完整版的测试期区间。90% 一律用原运行；80% / 95% 优先用任务 4 的重放结果
（规则组已固定为 q05 / q95），没有时用原运行并在输出中注明。
输出：
    sets_eval.csv   每个市场 × 水平 × 版本（original / anchor90）× 方法的集合口径指标与逐小时检验
    groups.csv      各组覆盖与分侧漏覆盖（G_D、G_E）
    nesting.csv     嵌套违例数与后处理的改动比例、覆盖与宽度变化
    final_<市场>.npz 后处理后的三水平最终集合，供任务 6（电池）读取
原校准状态不回写；本任务只是离线后处理与重新评分，不继承任何反馈保证（见 R76）。
"""

from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from . import common as CM
from . import sets as ST

LEVELS = (0.80, 0.90, 0.95)


def load_market(mk, use_t04=True):
    lv = {0.90: CM.load_lu(CM.find_original("tft_full", mk, None))}
    src = {0.90: "original"}
    t04 = CM.latest_out("t04_rule_groups") if use_t04 else None
    for lev, tag in ((0.80, "a80"), (0.95, "a95")):
        hit = glob.glob(os.path.join(t04, f"bench_deep_tft_full@{tag}_{mk}_scaled_test_*_posthoc")) if t04 else []
        if hit:
            lv[lev], src[lev] = CM.load_lu(sorted(hit)[-1]), "t04_rule_groups"
        else:
            lv[lev], src[lev] = CM.load_lu(CM.find_original("tft_full", mk, tag)), "original（规则组未修正）"
    CM.check_aligned(lv)
    methods = [m for m in lv[0.90]["methods"] if all(m in lv[k]["methods"] for k in LEVELS)]
    return lv, src, methods


def run(markets, out, use_t04=True, **_):
    import exp1 as E1
    ev_rows, grp_rows, nest_rows = [], [], []
    for mk in markets:
        lv, src, methods = load_market(mk, use_t04)
        base = lv[0.90]
        y, V = base["y"], base["exists"] & np.isfinite(base["y"])
        D0, *_ = CM.test_data(mk, "tft_full")
        G = CM.groups_on(D0, base["days"])
        gd = [g for g in E1.GD if g in G]
        ge = [g for g in E1.GE if g in G]
        S = {}
        for lev in LEVELS:
            r = lv[lev]
            for m in methods:
                i = r["methods"].index(m)
                S[(lev, "original", m)] = ST.as_sets(r["L"][i], r["U"][i])
                ST.assert_no_nan(S[(lev, "original", m)][2], V, f"{mk} {lev} {m}")
        for m in methods:
            s80, s90, s95 = ST.anchor90(S[(0.80, "original", m)], S[(0.90, "original", m)], S[(0.95, "original", m)], V)
            S[(0.80, "anchor90", m)], S[(0.90, "anchor90", m)], S[(0.95, "anchor90", m)] = s80, s90, s95
            row = {"market": mk, "method": m, "n": int(V.sum())}
            for a, b in ((0.90, 0.80), (0.95, 0.90), (0.95, 0.80)):
                o, i_ = S[(a, "original", m)], S[(b, "original", m)]
                row[f"viol_{int(a * 100)}_not_contain_{int(b * 100)}"] = int((V & ~ST.contains(o[0], o[1], i_[0], i_[1])).sum())
            for lev in (0.80, 0.95):
                o, p = S[(lev, "original", m)], S[(lev, "anchor90", m)]
                chg = V & ~((o[0] == p[0]) & (o[1] == p[1]))
                fin = V & (o[2] == ST.FIN) & (p[2] == ST.FIN)
                k = int(lev * 100)
                row.update({f"{k}_changed": int(chg.sum()), f"{k}_changed_share": chg.sum() / V.sum(),
                            f"{k}_mean_width_change_changed": float(((p[1] - p[0]) - (o[1] - o[0]))[fin & chg].mean())
                            if (fin & chg).any() else 0.0,
                            f"{k}_new_empty": int((V & (p[2] == ST.EMPTY) & (o[2] != ST.EMPTY)).sum())})
            nest_rows.append(row)
        for lev in LEVELS:
            for ver in ("original", "anchor90"):
                if lev == 0.90 and ver == "anchor90":
                    continue                                       # C90′ = C90
                alpha = 1 - lev
                common = ST.common_finite([S[(lev, ver, m)][2] for m in methods], V)
                for m in methods:
                    Ls, Us, kind = S[(lev, ver, m)]
                    sm, rows = ST.evaluate(Ls, Us, kind, y, V, alpha, G, gd, ge, common)
                    t = ST.hourly_tests(Ls, Us, kind, y, V, alpha)
                    ev_rows.append({"market": mk, "level": lev, "version": ver, "source": src[lev], "method": m,
                                    **sm, "kupiec": t["kupiec"], "ind": t["ind"], "cc": t["cc"], "hours": t["hours"]})
                    for g, r in rows.items():
                        grp_rows.append({"market": mk, "level": lev, "version": ver, "method": m, "group": g, **r})
        fin = {}
        for lev in LEVELS:
            ver = "original" if lev == 0.90 else "anchor90"
            fin[f"L{int(lev * 100)}"] = np.stack([S[(lev, ver, m)][0] for m in methods])
            fin[f"U{int(lev * 100)}"] = np.stack([S[(lev, ver, m)][1] for m in methods])
            fin[f"K{int(lev * 100)}"] = np.stack([S[(lev, ver, m)][2] for m in methods])
        np.savez_compressed(os.path.join(out, f"final_{mk}.npz"), methods=np.array(methods), y=y, med=base["med"],
                            exists=base["exists"], days=np.array(base["days"].values.astype("datetime64[D]")),
                            ge_names=np.array(base["ge_names"]), ge=base["ge"] if base["ge"] is not None else np.zeros(0),
                            **fin)
        print(f"  {mk}：80% / 95% 来源 {src[0.80]} / {src[0.95]}；最终集合 → final_{mk}.npz")
    ev = pd.DataFrame(ev_rows)
    CM.write_csv(ev, out, "sets_eval.csv")
    CM.write_csv(pd.DataFrame(grp_rows), out, "groups.csv")
    CM.write_csv(pd.DataFrame(nest_rows), out, "nesting.csv")
    cols = ["market", "level", "version", "method", "picp", "n_empty", "n_unbounded", "full_state", "wgce_joint",
            "joint_mean", "mpiw_finite", "is_finite", "is_common", "common_retention", "kupiec", "cc"]
    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.float_format", "{:.4f}".format):
        print(ev[cols].to_string(index=False))
    return {"rows": len(ev)}
