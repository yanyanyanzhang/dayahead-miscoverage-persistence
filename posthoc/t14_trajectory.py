"""任务 14（R76、R78 (e)）：主算法的系数轨迹与恒等式核对（事后校准重放）。

calib.eng_mgoqt_pooled 只返回组系数、且合并两侧时只保留一侧，不足以核对 R76。这里把它逐行复制一份，
另记录每天发布前的小时系数与组系数（两侧分别记录），先核对输出阈值与 calib 原实现逐元素相同，再在测试期
[ea, ee) 上逐坐标核对：
    Σ_t g_j(t)·(1{S > τ} − α/2) = (θ_j,end − θ_j,start) / η_j
θ_start 为测试期第一天发布前（暖启动之后）的状态，θ_end 为最后一天反馈之后的状态。
另报每个坐标的平均误覆盖偏差 Δθ/(ηN) 与系数绝对值的最大值。
设定：LEAR-QRA（实验 1，组族 G_D）与主骨干 TFT 完整版（组族 G_D ∪ G_L），两个市场。
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import common as CM


def mgoqt_logged(S, exists, start, groups, gamma_hour, gamma_group, window, level):
    """calib.eng_mgoqt_pooled 的逐行副本，另返回每天更新前的状态与最终状态。"""
    import calib as K
    names, Gs = K._stack(groups, S.shape)
    Gs = Gs.astype(float)
    ok_all = exists & np.isfinite(S)
    a0 = max(0, start - window)
    hour = np.array([K.conformal_q(S[a0:start, h], level) for h in range(24)])
    if not np.isfinite(hour).all():
        raise ValueError("同池 MG-OQT 初始化窗口内分数不足")
    gth = np.zeros(len(names))
    G_ = np.zeros((S.shape[0], 24))

    def update(t, hour, gth):
        tau = hour + gth @ Gs[:, t, :]
        g = np.where(ok_all[t], (S[t] > tau).astype(float) - level, 0.0)
        return hour + gamma_hour * g, gth + gamma_group * (Gs[:, t, :] @ g), g

    for t in range(a0, start):
        hour, gth, _ = update(t, hour, gth)
    C = np.full(S.shape, np.nan)
    H_log = np.full((S.shape[0], 24), np.nan)
    T_log = np.full((S.shape[0], len(names)), np.nan)
    for t in range(start, S.shape[0]):
        tau = hour + gth @ Gs[:, t, :]
        C[t, exists[t]] = tau[exists[t]]
        H_log[t], T_log[t] = hour, gth
        hour, gth, G_[t] = update(t, hour, gth)
    return C, {"names": names, "Gs": Gs, "hour_log": H_log, "group_log": T_log, "hour_end": hour,
               "group_end": gth, "grad": G_}


def check(S, exists, s, ea, ee, groups, gh, gg, window, level):
    import calib as K
    C0, _ = K.eng_mgoqt_pooled(S, exists, s, groups, gh, gg, window, level)
    C1, lg = mgoqt_logged(S, exists, s, groups, gh, gg, window, level)
    if not np.array_equal(C0, C1, equal_nan=True):
        raise SystemExit("副本与 calib.eng_mgoqt_pooled 的输出不一致，停止")
    g = lg["grad"][ea:ee]
    rows = []
    for h in range(24):
        lhs = g[:, h].sum()
        d = lg["hour_end"][h] - lg["hour_log"][ea, h]
        n = int((exists[ea:ee, h] & np.isfinite(S[ea:ee, h])).sum())
        rows.append({"coord": f"hour_{h:02d}", "N": n, "sum_g": lhs, "delta_over_eta": d / gh,
                     "residual": lhs - d / gh, "mean_miscov_dev": d / (gh * n) if n else np.nan,
                     "theta_start": lg["hour_log"][ea, h], "theta_end": lg["hour_end"][h],
                     "theta_absmax_test": float(np.nanmax(np.abs(lg["hour_log"][ea:ee, h])))})
    for j, name in enumerate(lg["names"]):
        Gj = lg["Gs"][j, ea:ee]
        lhs = float((Gj * g).sum())
        d = lg["group_end"][j] - lg["group_log"][ea, j]
        n = int((Gj.astype(bool) & exists[ea:ee] & np.isfinite(S[ea:ee])).sum())
        rows.append({"coord": name, "N": n, "sum_g": lhs, "delta_over_eta": d / gg, "residual": lhs - d / gg,
                     "mean_miscov_dev": d / (gg * n) if n else np.nan, "theta_start": lg["group_log"][ea, j],
                     "theta_end": lg["group_end"][j],
                     "theta_absmax_test": float(np.nanmax(np.abs(lg["group_log"][ea:ee, j])))})
    return rows, lg


def run(markets, out, **_):
    import bench_deep as BD
    import exp1 as E1
    import groups_learned as GL
    rows, traj = [], []
    for mk in markets:
        fz = json.load(open(E1.freeze_path(mk, "scaled"), encoding="utf-8"))["chosen"][E1.MAIN]
        gh, gg, win = fz["gamma_hour"], fz["gamma_group"], fz.get("window", 182)
        for base in ("lear_qra", "tft_full"):
            D0, D, s, ea, ee = CM.test_data(mk, base)
            sc = E1.make_score(D, "scaled", E1.MAIN)
            if base == "lear_qra":
                groups = {k: D["G"][k] for k in E1.CAL_AXES if k in D["G"]}
            else:
                G, ex, days = D["G"], D["G"]["全样本"], D0["days"]
                Ph, Pn, ver, bc = GL.from_cache(mk, base, days[:ee])
                GLg, _ = GL.learned_groups(Ph, Pn, ver, {k: G[k] for k in ("高波动", "低残余负荷")}, ex, bc)
                groups = BD._cal_groups(D, GLg)
            for side, S in (("lo", sc.S_lo), ("hi", sc.S_hi)):
                r, lg = check(S, sc.exists, s, ea, ee, groups, gh, gg, win, E1.ALPHA / 2)
                for x in r:
                    rows.append({"market": mk, "base": base, "side": side, **x})
                days_t = D0["days"][ea:ee]
                for j, name in enumerate(lg["names"]):
                    traj += [{"market": mk, "base": base, "side": side, "coord": name, "date": d.date(), "theta": v}
                             for d, v in zip(days_t, lg["group_log"][ea:ee, j])]
            sub = pd.DataFrame([x for x in rows if x["market"] == mk and x["base"] == base])
            print(f"  {mk} {base:8s} 恒等式最大残差 {sub['residual'].abs().max():.2e}；"
                  f"组坐标平均误覆盖偏差 {sub[~sub['coord'].str.startswith('hour')]['mean_miscov_dev'].abs().max():.4%}（最大绝对值）")
    CM.write_csv(pd.DataFrame(rows), out, "identity_by_coordinate.csv")
    pd.DataFrame(traj).to_csv(f"{out}/group_theta_trajectory.csv.gz", index=False, encoding="utf-8-sig",
                              compression="gzip")
    return {"coords": len(rows)}
