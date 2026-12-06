"""任务 4（R68 (d)）：80% / 95% 运行中规则组固定用基础 q05 / q95 构造，重放规则组分支。

R32 (b) 的规则组定义为「基础 90% 区间宽度」与「基础 5% 分位 < 0」，与名义水平无关；原 bench_deep 先把
D["lo"]、D["hi"] 换成该水平的端点再构造规则组，于是 80% 用了 q10、95% 用了 q2.5。
这里在本进程内包两层：记录 load_data 返回的 D0（其 lo / hi 即 q05 / q95），让 rule_groups 改用它们；
其余代码原样运行。核对：除 main[G_D+规则] 外，所有方法的区间必须与原运行逐元素相同。
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import common as CM


def run(markets, out, **_):
    import bench_deep as BD
    import exp1 as E1
    import groups_learned as GL
    rows = []
    orig_load, orig_rule = E1.load_data, GL.rule_groups
    box = {}

    def load_data(market, info_set="snapshot", method="lear_qra"):
        D = orig_load(market, info_set=info_set, method=method)
        box["lo"], box["hi"] = D["lo"], D["hi"]                 # 基础缓存的 q05 / q95
        return D

    def rule_groups(lo, hi, versions, exists, top=GL.TOP):
        n = len(lo)
        return orig_rule(box["lo"][:n], box["hi"][:n], versions, exists, top=top)

    E1.load_data, GL.rule_groups = load_data, rule_groups
    try:
        for mk in markets:
            for alpha, tag in ((0.2, "a80"), (0.05, "a95")):
                with CM.capture_new_runs(out) as moved:
                    BD.main(["--market", mk, "--base", "tft_full", "--period", "test", "--confirm-test",
                             "--alpha", str(alpha), "--save-lu"])
                new = next(d for d in moved if f"bench_deep_tft_full@{tag}_{mk}" in d)
                a, b = CM.load_lu(CM.find_original("tft_full", mk, tag)), CM.load_lu(new)
                for i, m in enumerate(b["methods"]):
                    j = a["methods"].index(m)
                    same = (np.array_equal(a["L"][j], b["L"][i], equal_nan=True)
                            and np.array_equal(a["U"][j], b["U"][i], equal_nan=True))
                    rows.append({"market": mk, "level": 1 - alpha, "method": m, "identical_to_original": same})
                    if m != "main[G_D+规则]" and not same:
                        raise SystemExit(f"{mk} {tag}：{m} 与原运行不同——除规则组分支外不应有任何变化")
                print(f"  {mk} {tag}：除规则组分支外与原运行逐元素相同；新运行 → {os.path.basename(new)}")
    finally:
        E1.load_data, GL.rule_groups = orig_load, orig_rule
    CM.write_csv(pd.DataFrame(rows), out, "identity_check.csv")
    return {"checked": len(rows)}
