"""任务 12（R84）：MVP 变体在「顶格」时的反馈不一致。

calib.eng_mvp 在选中最高桶（v = 1）时，发布的阈值被截到 v_cap < 1，但累计偏差仍按 s ≤ 1（必然覆盖）更新，
内部反馈与实际发布集合不一致；而且顶格计数只统计评估期，暖启动重放中的顶格没有记录。
这里把 eng_mvp 原样复制一份（calib 是锁定文件，不改），加两个开关：
    fix=False  与 calib.eng_mvp 逐元素一致（先核对这一点）
    fix=True   用实际发布的阈值 v_pub = min(v, v_cap) 计算覆盖事件并更新
并统计暖启动与评估期的顶格次数。若所有路径都没有顶格，则修正与原实现逐元素相同，只需在论文中披露。
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import common as CM


def eng_mvp(S, exists, start, groups, level, n_buckets=40, eta_mult=1.0, mode="pooled", window=182, horizon=None,
            seed=0, fix=False):
    """calib.eng_mvp 的逐行副本；fix 与顶格计数为唯一改动。"""
    import calib as K
    names, Gs = K._stack(groups, S.shape)
    K_ = len(names)
    T = S.shape[0]
    m = int(n_buckets)
    q = 1.0 - level
    grid = np.arange(m + 1) / m
    v_cap = 1 - 1 / (2 * m)
    Sp = np.where(np.isfinite(S), np.maximum(S, 0.0), np.nan)
    s01 = Sp / (1 + Sp)
    horizon = horizon or (T - start)
    if mode == "hourly":
        n_fam = 1 + K_
        V = np.zeros((24, n_fam, m + 1))
        eta = eta_mult * K.mvp_eta(n_fam, m, horizon)
    elif mode == "pooled":
        n_fam = 1 + 24 + K_
        V = np.zeros((n_fam, m + 1))
        eta = eta_mult * K.mvp_eta(n_fam, m, horizon * 24)
    else:
        raise ValueError(mode)
    rng = np.random.default_rng(seed)
    top = {"warmup": 0, "eval": 0}

    def active(t, h):
        g = np.where(Gs[:, t, h])[0]
        if mode == "hourly":
            return np.concatenate([[0], 1 + g])
        return np.concatenate([[0, 1 + h], 25 + g])

    def choose(Vg):
        x = np.clip(eta * Vg, -700, 700)
        Cc = (np.exp(x) - np.exp(-x)).sum(axis=0)
        if Cc[0] >= 0:
            return 0, False
        if Cc[-1] <= 0:
            return m, True
        i = int(np.argmax((Cc[:-1] < 0) & (Cc[1:] >= 0)))
        p = Cc[i + 1] / (Cc[i + 1] - Cc[i])
        return (i if rng.random() < p else i + 1), False

    def day(t, phase):
        picks = []
        for h in range(24):
            if not exists[t, h]:
                continue
            act = active(t, h)
            Vg = V[h][act] if mode == "hourly" else V[act]
            i, is_top = choose(Vg)
            top[phase] += int(is_top)
            picks.append((h, act, i))
        out = {}
        for h, act, i in picks:
            out[h] = grid[i]
            if np.isfinite(s01[t, h]):
                v_used = min(grid[i], v_cap) if fix else grid[i]
                upd = float(s01[t, h] <= v_used) - q
                if mode == "hourly":
                    V[h][act, i] += upd
                else:
                    V[act, i] += upd
        return out

    for t in range(max(0, start - window), start):
        day(t, "warmup")
    Cth = np.full(S.shape, np.nan)
    for t in range(start, T):
        for h, v in day(t, "eval").items():
            v = min(v, v_cap)
            Cth[t, h] = v / (1 - v)
    return Cth, {"eta": eta, "top": top}


def two_sided(score, start, groups, alpha, fix, **p):
    out, info = {}, {}
    for side, S, seed in (("lo", score.S_lo, p.get("seed", 0)), ("hi", score.S_hi, p.get("seed", 0) + 1)):
        kw = {k: v for k, v in p.items() if k != "seed"}
        out[side], info[side] = eng_mvp(S, score.exists, start, groups, alpha / 2, seed=seed, fix=fix, **kw)
    L, U = score.interval(out["lo"], out["hi"])
    return L, U, info


def run(markets, out, **_):
    import bench_deep as BD
    import calib as K
    import exp1 as E1
    rows = []
    for mk in markets:
        fz = json.load(open(E1.freeze_path(mk, "scaled"), encoding="utf-8"))["chosen"]
        settings = [("lear_qra", "mvp_pooled_asym", "pooled"), ("lear_qra", "mvp_hourly_asym", "hourly"),
                    ("tft_full", "mvp_pooled_asym", "pooled")]
        for base, name, mode in settings:
            D0, D, s, ea, ee = CM.test_data(mk, base)
            sc = E1.make_score(D, "scaled", name)
            groups = BD._cal_groups(D) if base != "lear_qra" else {k: D["G"][k] for k in E1.CAL_AXES if k in D["G"]}
            prm = dict(fz[name])
            kw = dict(prm, mode=mode, horizon=D["horizon"], seed=0)
            L0, U0, _ = K.calibrate("mvp", sc, start=s, groups=groups, alpha=E1.ALPHA, **kw)
            L1, U1, i1 = two_sided(sc, s, groups, E1.ALPHA, False, **kw)
            if not (np.array_equal(L0, L1, equal_nan=True) and np.array_equal(U0, U1, equal_nan=True)):
                raise SystemExit(f"{mk} {base} {name}：副本（fix=False）与 calib.eng_mvp 不一致，停止")
            L2, U2, i2 = two_sided(sc, s, groups, E1.ALPHA, True, **kw)
            same = np.array_equal(L0, L2, equal_nan=True) and np.array_equal(U0, U2, equal_nan=True)
            r = {"market": mk, "base": base, "method": name,
                 "top_warmup_lo": i1["lo"]["top"]["warmup"], "top_eval_lo": i1["lo"]["top"]["eval"],
                 "top_warmup_hi": i1["hi"]["top"]["warmup"], "top_eval_hi": i1["hi"]["top"]["eval"],
                 "fixed_identical_to_original": same}
            if not same:
                a, b = E1.evaluate(L0, U0, D["y"], D["G"], ea, ee)[1], E1.evaluate(L2, U2, D["y"], D["G"], ea, ee)[1]
                r.update({f"{k}_orig": a[k] for k in ("picp", "wgce_joint", "joint_mean", "is")})
                r.update({f"{k}_fixed": b[k] for k in ("picp", "wgce_joint", "joint_mean", "is")})
                r["slots_changed_test"] = int(((L0[ea:ee] != L2[ea:ee]) | (U0[ea:ee] != U2[ea:ee])).sum())
            rows.append(r)
            print(f"  {mk} {base:8s} {name:16s} 顶格（暖启动 / 评估）下侧 {r['top_warmup_lo']}/{r['top_eval_lo']}"
                  f"  上侧 {r['top_warmup_hi']}/{r['top_eval_hi']}  修正后与原实现相同：{same}")
    CM.write_csv(pd.DataFrame(rows), out, "mvp_topcap.csv")
    return {"rows": len(rows)}
