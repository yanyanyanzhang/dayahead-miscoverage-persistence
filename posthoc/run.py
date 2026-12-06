"""v9.19 第九节事后重算的统一入口。

    python -m posthoc.run --list
    python -m posthoc.run --protocol docs/protocol_v9.19.md --tasks 1,2
    python -m posthoc.run --protocol docs/protocol_v9.19.md --tasks all
    python -m posthoc.run --protocol docs/protocol_v9.20.md --tasks 15,16,17,18 --markets DE ES FR
    python -m posthoc.run --protocol docs/protocol_v9.19.md --tasks 6 --days 30      # 电池只算前 30 天，试跑
    python -m posthoc.run --protocol docs/protocol_v9.24.md --tasks 20 --markets DE ES FR
    python -m posthoc.run --protocol docs/protocol_v9.25.md --tasks 21 --markets DE ES FR
    python -m posthoc.run --protocol docs/protocol_v9.26.md --tasks 22 --markets DE ES
    python -m posthoc.run --protocol docs/protocol_v9.26.md --tasks 18 --markets DE ES FR   # 改标签后重跑
    python -m posthoc.run --protocol docs/protocol_v9.27.md --tasks 23 --markets DE ES FR
    python -m posthoc.run --protocol docs/protocol_v9.28.md --tasks 24 --markets DE ES FR
    python -m posthoc.run --protocol docs/protocol_v9.29.md --tasks 25 --markets DE ES FR
    python -m posthoc.run --protocol docs/protocol_v9.30.md --tasks 26 --markets DE ES      # 需要 GPU，约 36 次集成训练
    python -m posthoc.run --protocol docs/protocol_v9.31.md --tasks 27 --markets DE ES FR   # 须在任务 6、23 之后
    python -m posthoc.run --protocol docs/protocol_v9.32.md --tasks 28 --markets DE ES FR   # 须在任务 21、23 之后
    python -m posthoc.run --protocol docs/protocol_v9.33.md --tasks 29 --markets DE ES FR   # 须在任务 28 之后
    python -m posthoc.run --protocol docs/protocol_v9.33.md --tasks 30 --markets DE ES      # 须在任务 3 之后
    python -m posthoc.run --protocol docs/protocol_v9.33.md --tasks 31 --markets DE ES FR   # 电池，较慢；可先 --days 30 试跑
    python -m posthoc.run --protocol docs/protocol_v9.34.md --tasks 32 --markets DE ES FR   # 须在任务 29 之后
    python -m posthoc.run --protocol docs/protocol_v9.35_20261017.md --tasks 330 --markets DE ES FR   # 原任务 33（2026-10-17）；须在任务 32 之后
    python -m posthoc.run --protocol docs/protocol_v9.35.md --tasks 33 --markets DE ES FR   # 须在任务 29、32 之后；CPU
    python -m posthoc.run --protocol docs/protocol_v9.36.md --tasks 38 --markets DE ES FR --n-jobs 8   # 须在任务 33、36 之后；结果封存
    python -m posthoc.run --protocol docs/protocol_v9.36.md --tasks 40 --markets DE ES FR             # 须在任务 33、36 之后
    python -m posthoc.run --protocol docs/protocol_v9.36.md --tasks 41                                # 合成数据，与市场无关
    python confirm_market.py run --market BE --n-jobs 8 --jobs 8      # 比利时：任务 39 作为封存步骤运行（v9.36 R142）
    python -m posthoc.run --protocol docs/protocol_v9.35.md --tasks 34 --markets DE ES FR   # 读取任务 33
    python -m posthoc.run --protocol docs/protocol_v9.35.md --tasks 36 --markets DE ES FR   # 读取任务 33；保守信息集须在任务 30 之后
    python -m posthoc.run --protocol docs/protocol_v9.35.md --tasks 37 --markets DE ES FR   # 读取任务 33、36；可先 --days 30 试跑

规则：
  · --protocol 指向已提交到 git 的 v9.19 / 现行协议文件（R85）；未跟踪或有未提交改动时拒绝运行。
  · posthoc/ 下的代码有未提交改动时拒绝运行（--allow-dirty 只用于试跑，记录中会标出）。
  · 每个任务一个输出目录 data/meta/runs/posthoc/<任务>_<时间>_posthoc/，含 log.txt 与 manifest.json，
    并向 data/meta/POSTHOC.json 追加一条记录（时间、命令、全部 posthoc 源码的 SHA-256、git 提交号、协议文件哈希）。
  · 任务按依赖顺序执行：4 → 5 → 6（电池读取任务 5 的最终集合，任务 5 优先读取任务 4 的重放结果）。
"""

from __future__ import annotations

import argparse
import sys
import traceback

from . import common as CM

TASKS = {
    1: ("t01_cache_inventory", "R84", "缓存只读清点"),
    2: ("t02_grid_ci", "R73(a)", "DE / ES 全网格降级 A 的块 bootstrap 区间"),
    3: ("t03_conservative", "R68(c)", "保守信息集：保守面板构组后重放 LEAR-QRA 与 TFT"),
    4: ("t04_rule_groups", "R68(d)", "80% / 95% 规则组固定为 q05 / q95 后重放"),
    5: ("t05_rescore", "R74 R75 R78(d)", "集合解释、以 90% 为锚的嵌套、统一评分与逐小时检验"),
    6: ("t06_battery", "R68(e)", "固定每日 1 MWh、整数约束的电池实验"),
    7: ("t07_risk_ap", "R68(f) R83", "风险头 AP 用 sklearn 重算"),
    8: ("t08_resummarize", "R68(g)", "用全部非主算法校准方法重汇总最好对照"),
    10: ("t10_sim_k5", "R68(h)", "仿真 S4-K5 原种子重跑，审计 Z1–Z5"),
    11: ("t11_block14", "R68(i)", "主判定补 14 天块 bootstrap"),
    12: ("t12_mvp", "R84", "MVP 顶格反馈核对与修正"),
    13: ("t13_descriptive", "R78(a)–(c)", "按组滚动覆盖与 24 小时 × G_D 交叉格（描述性）"),
    14: ("t14_trajectory", "R76 R78(e)", "主算法系数轨迹与恒等式核对"),
    15: ("t15_accuracy", "v9.20 R94", "测试期基础模型精度表"),
    16: ("t16_holm", "v9.20 R95", "Christoffersen 计数的 Holm 校正"),
    17: ("t17_battery_test", "v9.20 R96", "电池日收益的成对块 bootstrap 检验"),
    18: ("t18_figures", "v9.20 R97", "事先固定的图 2、4、5、6"),
    19: ("t19_ddnn_diag", "v9.21 R102", "DDNN 极端中位数预测的只读诊断"),
    20: ("t20_hour_only", "v9.24 R110", "只含小时项的 OQT 消融（时间可靠性的来源）"),
    21: ("t21_hour_tuned", "v9.25 R111", "只含小时项的 OQT：开发期按同一规则选参后再比较"),
    22: ("t22_ddnn_pipeline", "v9.26 R112", "DDNN 极端预测对 Brusaferri 完整流程（DDNN + cpid）的影响"),
    23: ("t23_temporal_effect", "v9.27 R113", "漏覆盖的聚集效应量与共享截距对照（最后一项机制分析）"),
    24: ("t24_descriptive_checks", "v9.28 R114", "描述性核对：带符号状态覆盖、块长敏感性、逐小时 Δ、状态项代价"),
    25: ("t25_v11_figures", "v9.29 R115", "论文 v11 的图 3（含共享截距的滚动覆盖）与图 5（选参准则与聚集）"),
    26: ("t26_ddnn_init", "v9.30 R116", "DDNN 成员并行训练的初始化问题是否造成极端预测（重训 2021-10 至 12 月）"),
    27: ("t27_v11_figs46", "v9.31 R117", "论文 v11 的图 4（聚集效应量与状态偏差）与图 6（储能收益与区间宽度）"),
    28: ("t28_decomposition_checks", "v9.32 R118", "分解推广到全部基础预测；共享截距自行选参；同等持续性锐度；测试期之前的证据"),
    29: ("t29_v12_checks", "v9.33 R119", "嵌套结构、AgACI 对照、带符号状态覆盖（两种口径）、增益曲线、滞后与分尾 Δ"),
    30: ("t30_conservative_structures", "v9.33 R120", "保守信息集上的反馈结构对照（DE、ES；TFT 与 LEAR-QRA）"),
    31: ("t31_battery_structures", "v9.33 R121", "储能应用补入只含小时项、共享截距、嵌套结构与 AgACI"),
    32: ("t32_pareto_frontier", "v9.34 R122", "持续性—锐度的二维帕累托前沿：四个结构族、样本内自助与交叉拟合的代价"),
    330: ("t33_crossfit_bootstrap", "v9.35(2026-10-17) R123", "交叉拟合代价差值的自助区间（原任务 33；协议 docs/protocol_v9.35_20261017.md，见 v9.35 补记 1）"),
    33: ("t33_benchmark_frontier", "v9.35 R124 R127a", "常用校准器族与 lag1 进入同一前沿；保存任务 34、36、37 共用的逐日数组"),
    34: ("t34_scope_mechanism", "v9.35 R125", "持续性的范围与机制分解：传递、分时段、按月分层"),
    36: ("t36_forward_selection", "v9.35 R127 R127a", "只用过去数据选参的前向代价；昨日失误族的直接控制；保守信息集；P1"),
    37: ("t37_multiday_risk", "v9.35 R128", "多日风险：重复违约率、连续失误与储能缺口的打乱日序对照"),
    38: ("t38_dependence_benchmarks", "v9.36 R132–R135", "两个考虑误差相关性的族（SPCI、带 scorecaster 的 PID），14 个组合；结果封存至比利时完成"),
    39: ("t39_holdout_be", "v9.36 R136–R138a", "比利时确证：任务 33、36、37、38 的任务链与 C1–C4 判定（由 confirm_market.py 在封存模式下调用）"),
    40: ("t40_reporting", "v9.36 R139", "报告改进：关键中位数的区间、分侧与分小时持续性、DDNN 敏感性"),
    41: ("t41_mechanism_sim", "v9.36 R140", "机制的受控演示（合成数据）"),
    42: ("t42_dtaci", "v9.37 R147", "动态步长基准 DtACI，14 个组合与比利时；结果封存至任务 42–44 完成"),
    43: ("t43_higher_order", "v9.37 R148–R150", "补救的 Δ_k、PID 诊断、块长与 ACI 越界敏感性"),
    44: ("t44_decisions", "v9.37 R151–R154", "路径相关的决策实验：跨日储能与滚动保证金；结果封存至任务 42–44 完成"),
    46: ("t46_storage_revenue", "v9.37 补记 4 R159", "实验 A 次指标（日均净收益）的块自助区间；报告补充，不改设定"),
}
ALIASES = {9: 5}                                  # 第九节第 9 项（TFT 的 Christoffersen）并入任务 5
ORDER = [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
         31, 32, 330, 33, 34, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46]


def parse_tasks(s):
    if s == "all":
        return ORDER
    want = {ALIASES.get(int(x), int(x)) for x in s.split(",") if x.strip()}
    bad = want - set(TASKS)
    if bad:
        raise SystemExit(f"没有任务 {sorted(bad)}；--list 查看")
    return [t for t in ORDER if t in want]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m posthoc.run")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--markets", nargs="+", default=list(CM.MARKETS))
    ap.add_argument("--protocol", default=None, help="已提交的 v9.19 / 现行协议文件（相对项目根目录）")
    ap.add_argument("--allow-dirty", action="store_true", help="只用于试跑：允许协议或 posthoc 代码有未提交改动")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--days", type=int, default=None, help="任务 6、37 试跑：只算前 N 个交付日（结果不得用于判定）")
    ap.add_argument("--also-free", action="store_true", help="任务 6：另在同一最终集合上算「每日自由 SOC」")
    ap.add_argument("--no-t04", action="store_true", help="任务 5：80% / 95% 不读取任务 4 的重放结果")
    ap.add_argument("--reps", type=int, default=20, help="任务 10 的重复数（正式为 20）")
    ap.add_argument("--n-jobs", type=int, default=1, help="任务 10 的并行进程数")
    a = ap.parse_args(argv)
    if a.list or not a.tasks:
        for k in ORDER:
            mod, refs, desc = TASKS[k]
            print(f"  {k:3d}  {refs:15s} {desc}")
        print("   9  并入任务 5（主骨干 TFT 各方法的逐小时 Christoffersen 检验）")
        return
    proto = CM.protocol_check(a.protocol, a.allow_dirty)
    fp = CM.code_fingerprint()
    if fp["posthoc_dirty"] and not a.allow_dirty:
        raise SystemExit("posthoc/ 下有未提交的改动：先提交（每次事后运行都要能追溯到确定的代码版本）")
    argv_ = sys.argv[1:] if argv is None else list(argv)
    for t in parse_tasks(a.tasks):
        mod_name, refs, desc = TASKS[t]
        mod = __import__(f"posthoc.{mod_name}", fromlist=["run"])
        out = CM.new_out(mod_name)
        print(f"\n===== 任务 {t}（{refs}）：{desc}\n输出 → {out}")
        status, res = "ok", None
        with CM.tee_log(f"{out}/log.txt"):
            try:
                res = mod.run(markets=a.markets, out=out, n_boot=a.n_boot, days=a.days, also_free=a.also_free,
                              use_t04=not a.no_t04, reps=a.reps, n_jobs=a.n_jobs)
            except BaseException as e:                       # 失败也留痕，再向上抛
                status = f"failed: {type(e).__name__}: {e}"
                traceback.print_exc()
                CM.record(mod_name, refs, argv_, out, proto, {"status": status})
                raise
        CM.record(mod_name, refs, argv_, out, proto, {"status": status, "result": res})


if __name__ == "__main__":
    main()
