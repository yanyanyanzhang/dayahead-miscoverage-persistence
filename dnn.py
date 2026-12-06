"""
dnn.py — 分布式 DNN 骨干（DDNN / Brusaferri 等 2025 的基础预测层）的 PyTorch 移植
==================================================================================
原实现：github.com/bruale/PefCodeBench（tools/models/DNN.py、models_tools.py，TensorFlow 2.13 +
tensorflow-probability），其分布头沿用 Marcjasz 等（2023）的 DDNN（github.com/gmarcjasz/distributionalnn）。
TF 2.13 不支持 RTX 5090（Blackwell），故移植到 PyTorch。结构与训练规则逐项照搬：

  网络   n_hidden 层 Dense(hidden, softplus) → Dense(24 × k) 线性输出（输入不做 BatchNorm，见下）
  分布头 JSU：loc, scale = 1e−3 + 3·softplus(·), tailweight = 1 + 3·softplus(·), skewness
         STU：loc, scale = 1e−3 + 3·softplus(·), df = 1 + 3·softplus(·)
         Normal：loc, scale = 1e−3 + 3·softplus(0.05·)
         QR：24 × n_q 个分位，输出按分位维排序（作者的 tf.sort）
  损失   分布头为负对数似然（逐元素取平均），QR 为各分位 pinball 的平均
  训练   Adam(lr, ε = 1e−7)，batch 64，最多 800 轮，验证损失 100 轮不降即停，恢复验证最优权重
  初始化 Dense 用 Glorot 均匀、偏置为 0。fit_predict（逐个成员）与 Keras 默认一致；
         fit_predict_members（正式缓存所用）在 init="legacy" 下各层共用同一随机序列，
         init="independent" 才与 Keras 一致（v9.30 R116）

关于输入 BatchNorm（R24 补充）：作者代码写的是
      x_in = Input(...); x_in = BatchNormalization()(x_in); ...; Model(inputs=[x_in], ...)
  即把 BatchNorm 的输出张量当作模型输入。Keras 2 的函数式 API 会从这个张量处重新起一个
  InputLayer，BatchNorm 层被静默丢弃（用 tf_keras 按作者写法搭建，model.layers 只剩
  InputLayer 与 Dense）。所以作者实际训练的网络没有输入 BatchNorm。这里默认与作者实际
  的网络一致（input_bn = False）；input_bn = True 保留为作者「本意」的版本，只作对照。
  缩放   特征与目标各用 StandardScaler，只在训练 + 验证样本上拟合
  集成   各成员独立训练（不同种子），分位数取平均后排序（作者 QuantProc 的做法）
  超参数 作者为 DE 调好的值（AUTHOR_HP），不再另行调参

与作者实现的差别（不改变模型）：
  · 分位数用解析公式计算；作者从每个分布抽 10000 个样本取经验分位（蒙特卡洛误差约 1%）；
  · 目标中的缺失值（春季不存在的 02:00）在损失中屏蔽；作者的数据没有夏令时。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import norm, t as student_t

HEADS = {"JSU": 4, "STU": 3, "Normal": 2, "QR": None}
AUTHOR_HP = {   # PefCodeBench experiments/tasks/DE_price/<头>-DNN/recalib_opt_grid_1_*/tuned_hyperp-grid_search.json
    "JSU": {"hidden": 896, "layers": 2, "lr": 1e-3, "input_bn": False},
    "STU": {"hidden": 640, "layers": 2, "lr": 1e-3, "input_bn": False},
    "Normal": {"hidden": 896, "layers": 2, "lr": 1e-3, "input_bn": False},
    "QR": {"hidden": 640, "layers": 2, "lr": 1e-4, "input_bn": False},
}
TRAIN = {"max_epochs": 800, "batch": 64, "patience": 100}
# StackedNet 的初始化方式（v9.30 R116）。legacy 为正式缓存所用的原实现：每层用同一种子重建随机数生成器，
# 因而第 2 层及输出层的权重是第 1 层所用随机序列开头部分的缩放拷贝，各层初始权重高度相关，
# 与文件头所说的「与 Keras 默认一致」不符。independent 修正这一点。默认保持 legacy，以便复现已有缓存。
INIT_MODES = ("legacy", "independent")


class Standard:
    def fit(self, a):
        a = np.asarray(a, dtype=float)
        self.mu = np.nanmean(a, axis=0)
        sd = np.nanstd(a, axis=0)
        self.sd = np.where(sd > 0, sd, 1.0)
        return self

    def fwd(self, a):
        return (np.asarray(a, dtype=float) - self.mu) / self.sd

    def inv(self, z):
        return np.asarray(z, dtype=float) * self.sd + self.mu


class Net(nn.Module):
    def __init__(self, d_in, head, hidden, layers, horizon=24, n_q=None, input_bn=False):
        super().__init__()
        self.head, self.h = head, horizon
        self.k = n_q if head == "QR" else HEADS[head]
        # Keras 默认 BatchNorm：momentum 0.99（PyTorch 记为 0.01）、ε 1e−3
        self.bn = nn.BatchNorm1d(d_in, eps=1e-3, momentum=0.01) if input_bn else nn.Identity()
        dims = [d_in] + [hidden] * layers
        self.hidden = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.out = nn.Linear(hidden, horizon * self.k)
        for m in list(self.hidden) + [self.out]:
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        z = self.bn(x)
        for lin in self.hidden:
            z = F.softplus(lin(z))
        t = self.out(z)
        h = self.h
        if self.head == "QR":
            return torch.sort(t.reshape(-1, h, self.k), dim=-1).values
        # 与作者相同的切片顺序：前 24 个为 loc，其后每 24 个一个参数
        p = [t[:, j * h:(j + 1) * h] for j in range(self.k)]
        if self.head == "JSU":
            return {"loc": p[0], "scale": 1e-3 + 3 * F.softplus(p[1]),
                    "tailweight": 1 + 3 * F.softplus(p[2]), "skewness": p[3]}
        if self.head == "STU":
            return {"loc": p[0], "scale": 1e-3 + 3 * F.softplus(p[1]), "df": 1 + 3 * F.softplus(p[2])}
        return {"loc": p[0], "scale": 1e-3 + 3 * F.softplus(0.05 * p[1])}


_LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)


def nll(head, par, y):
    """逐元素负对数似然（与 tfp 的 log_prob 同一参数化）。"""
    if head == "JSU":
        u = (y - par["loc"]) / par["scale"]
        z = par["skewness"] + par["tailweight"] * torch.asinh(u)
        lp = (-0.5 * z ** 2 - _LOG_SQRT_2PI + torch.log(par["tailweight"]) - torch.log(par["scale"])
              - 0.5 * torch.log1p(u ** 2))
        return -lp
    if head == "STU":
        return -torch.distributions.StudentT(par["df"], par["loc"], par["scale"]).log_prob(y)
    return -torch.distributions.Normal(par["loc"], par["scale"]).log_prob(y)


def pinball(qpred, y, qs):
    e = y.unsqueeze(-1) - qpred
    q = torch.as_tensor(qs, dtype=qpred.dtype, device=qpred.device)
    return torch.maximum(q * e, (q - 1) * e)                 # (B, 24, n_q)


def loss_fn(head, out, y, mask, qs):
    yy = torch.where(mask, y, torch.zeros_like(y))
    if head == "QR":
        per = pinball(out, yy, qs).mean(-1)
    else:
        per = nll(head, out, yy)
    return (per * mask).sum() / mask.sum().clamp_min(1)


def quantiles(head, par, qs):
    """(n, 24, n_q) 解析分位（标准化尺度）。"""
    qs = np.asarray(qs, dtype=float)
    if head == "QR":
        return par
    loc = par["loc"][..., None]
    sc = par["scale"][..., None]
    if head == "JSU":
        zq = norm.ppf(qs)
        return loc + sc * np.sinh((zq - par["skewness"][..., None]) / par["tailweight"][..., None])
    if head == "STU":
        return loc + sc * student_t.ppf(qs[None, None, :], par["df"][..., None])
    return loc + sc * norm.ppf(qs)


@dataclass
class FitInfo:
    epochs: int = 0
    best_epoch: int = 0
    best_val: float = float("nan")
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)


def fit_predict(Xtr, Ytr, Xva, Yva, Xte, head="JSU", qs=(0.05, 0.5, 0.95), seed=0,
                hp=None, train=None, device=None, verbose=False, shuffle_rng=None):
    """训练一个成员并返回测试样本的分位数 (n_te, 24, n_q)，单位同 Y。

    X* 为 (n, d)；Y* 为 (n, 24)，可含 NaN（在损失中屏蔽）。缩放只在训练 + 验证样本上拟合。
    """
    hp = {**AUTHOR_HP[head], **(hp or {})}
    tr = {**TRAIN, **(train or {})}
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    rng = shuffle_rng or np.random.default_rng(seed)
    t0 = time.time()

    sx = Standard().fit(np.vstack([Xtr, Xva]))
    sy = Standard().fit(np.concatenate([np.ravel(Ytr), np.ravel(Yva)])[:, None])

    def tens(a):
        return torch.as_tensor(np.asarray(a, dtype=np.float32), device=dev)

    xtr, xva, xte = tens(sx.fwd(Xtr)), tens(sx.fwd(Xva)), tens(sx.fwd(Xte))
    ytr_raw, yva_raw = sy.fwd(np.asarray(Ytr)[..., None])[..., 0], sy.fwd(np.asarray(Yva)[..., None])[..., 0]
    ytr, yva = tens(np.nan_to_num(ytr_raw)), tens(np.nan_to_num(yva_raw))
    mtr, mva = tens(np.isfinite(ytr_raw)).bool(), tens(np.isfinite(yva_raw)).bool()

    net = Net(xtr.shape[1], head, hp["hidden"], hp["layers"], n_q=len(qs), input_bn=hp["input_bn"]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=hp["lr"], eps=1e-7)
    best, best_state, best_ep, wait, ep = float("inf"), None, 0, 0, 0
    n = xtr.shape[0]
    for ep in range(1, tr["max_epochs"] + 1):
        net.train()
        perm = torch.as_tensor(rng.permutation(n), device=dev)
        for b in range(0, n, tr["batch"]):
            idx = perm[b:b + tr["batch"]]
            if len(idx) < 2 and hp["input_bn"]:                # BatchNorm 需要 ≥ 2 个样本
                continue
            opt.zero_grad()
            loss = loss_fn(head, net(xtr[idx]), ytr[idx], mtr[idx], qs)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(loss_fn(head, net(xva), yva, mva, qs))
        if v < best:
            best, best_ep, wait = v, ep, 0
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            wait += 1
            if wait >= tr["patience"]:
                break
        if verbose and ep % 50 == 0:
            print(f"    epoch {ep:4d}  val {v:.4f}  best {best:.4f}@{best_ep}")
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        out = net(xte)
    par = out.cpu().numpy() if head == "QR" else {k: v.cpu().double().numpy() for k, v in out.items()}
    Qz = quantiles(head, par, qs)
    Q = sy.inv(Qz[..., None])[..., 0] if Qz.ndim == 3 else sy.inv(Qz)
    return np.sort(Q, axis=-1), FitInfo(ep, best_ep, best, time.time() - t0)


class StackedNet(nn.Module):
    """M 个互不相干的成员堆在一起：各层权重形状 (M, in, out)，用批量矩阵乘同时前向。
    参数逐元素属于某一个成员，Adam 又是逐元素更新，所以与 M 次单独训练在算法上等价
    （只是浮点运算顺序不同）。不支持输入 BatchNorm。"""

    def __init__(self, M, d_in, head, hidden, layers, horizon=24, n_q=None, seeds=None, init="legacy"):
        super().__init__()
        if init not in INIT_MODES:
            raise ValueError(f"init 只能是 {INIT_MODES}")
        self.head, self.h, self.M = head, horizon, M
        self.k = n_q if head == "QR" else HEADS[head]
        dims = [d_in] + [hidden] * layers + [horizon * self.k]
        self.W = nn.ParameterList()
        self.b = nn.ParameterList()
        seed_of_m = [int(seeds[m]) if seeds is not None else m for m in range(M)]
        # independent：每个成员一个生成器，各层依次从同一条随机序列取数，层与层之间互不重复（与 Keras 各层独立初始化同分布）
        gens = [torch.Generator().manual_seed(s) for s in seed_of_m] if init == "independent" else None
        for a, c in zip(dims[:-1], dims[1:]):
            w = torch.empty(M, a, c)
            bound = math.sqrt(6.0 / (a + c))
            for m in range(M):                               # 每个成员用自己的种子做 Glorot 均匀初始化
                # legacy：每一层都用同一种子重建生成器（v9.2 起的原实现，正式缓存 ddnn_jsu 由它生成；见 v9.30 R116）
                g = gens[m] if gens is not None else torch.Generator().manual_seed(seed_of_m[m])
                w[m].uniform_(-bound, bound, generator=g)
            self.W.append(nn.Parameter(w))
            self.b.append(nn.Parameter(torch.zeros(M, 1, c)))

    def forward(self, x):                                    # x: (M, B, d)
        z = x
        for j, (w, b) in enumerate(zip(self.W, self.b)):
            z = torch.baddbmm(b, z, w)
            if j < len(self.W) - 1:
                z = F.softplus(z)
        t, h = z, self.h
        if self.head == "QR":
            return torch.sort(t.reshape(self.M, -1, h, self.k), dim=-1).values
        p = [t[..., j * h:(j + 1) * h] for j in range(self.k)]
        if self.head == "JSU":
            return {"loc": p[0], "scale": 1e-3 + 3 * F.softplus(p[1]),
                    "tailweight": 1 + 3 * F.softplus(p[2]), "skewness": p[3]}
        if self.head == "STU":
            return {"loc": p[0], "scale": 1e-3 + 3 * F.softplus(p[1]), "df": 1 + 3 * F.softplus(p[2])}
        return {"loc": p[0], "scale": 1e-3 + 3 * F.softplus(0.05 * p[1])}


def _member_loss(head, out, y, mask, qs):
    """逐成员的屏蔽平均损失 → (M,)；y、mask 为 (M, B, 24)。"""
    yy = torch.where(mask, y, torch.zeros_like(y))
    per = pinball(out, yy, qs).mean(-1) if head == "QR" else nll(head, out, yy)
    return (per * mask).sum(dim=(1, 2)) / mask.sum(dim=(1, 2)).clamp_min(1)


def fit_predict_members(Xtr, Ytr, Xva, Yva, Xte, head="JSU", qs=(0.05, 0.5, 0.95), seeds=(0, 1, 2, 3),
                        hp=None, train=None, device=None, init="legacy"):
    """一次训练 len(seeds) 个成员（共用训练 / 验证集），返回 ([每个成员 (n_te, 24, n_q)], [FitInfo])。

    与逐个调用 fit_predict 的规则相同：各成员用自己的种子初始化、各自每轮打乱、
    各自按验证损失早停并恢复最优权重。已停止的成员继续被计算但不再参与挑选最优权重，
    因此不影响结果；全部成员都停止后结束。
    """
    hp = {**AUTHOR_HP[head], **(hp or {})}
    if hp.get("input_bn"):
        raise ValueError("成员并行训练不支持输入 BatchNorm；请用 fit_predict 逐个训练")
    tr = {**TRAIN, **(train or {})}
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    M = len(seeds)
    rngs = [np.random.default_rng(int(s)) for s in seeds]
    t0 = time.time()

    sx = Standard().fit(np.vstack([Xtr, Xva]))
    sy = Standard().fit(np.concatenate([np.ravel(Ytr), np.ravel(Yva)])[:, None])

    def tens(a):
        return torch.as_tensor(np.asarray(a, dtype=np.float32), device=dev)

    xtr, xva, xte = tens(sx.fwd(Xtr)), tens(sx.fwd(Xva)), tens(sx.fwd(Xte))
    ytr_raw, yva_raw = sy.fwd(np.asarray(Ytr)[..., None])[..., 0], sy.fwd(np.asarray(Yva)[..., None])[..., 0]
    ytr, yva = tens(np.nan_to_num(ytr_raw)), tens(np.nan_to_num(yva_raw))
    mtr, mva = tens(np.isfinite(ytr_raw)).bool(), tens(np.isfinite(yva_raw)).bool()

    net = StackedNet(M, xtr.shape[1], head, hp["hidden"], hp["layers"], n_q=len(qs), seeds=seeds, init=init).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=hp["lr"], eps=1e-7)
    n, B = xtr.shape[0], tr["batch"]
    best = np.full(M, np.inf)
    best_ep = np.zeros(M, int)
    stop_ep = np.zeros(M, int)
    wait = np.zeros(M, int)
    active = np.ones(M, bool)
    best_state = [None] * M
    xva_m, yva_m, mva_m = (t.unsqueeze(0).expand(M, *t.shape) for t in (xva, yva, mva))
    ep = 0
    for ep in range(1, tr["max_epochs"] + 1):
        perm = torch.as_tensor(np.stack([r.permutation(n) for r in rngs]), device=dev)   # (M, n)
        for b0 in range(0, n, B):
            idx = perm[:, b0:b0 + B]                                                    # (M, b)
            opt.zero_grad(set_to_none=True)
            loss = _member_loss(head, net(xtr[idx]), ytr[idx], mtr[idx], qs).sum()
            loss.backward()
            opt.step()
        with torch.no_grad():
            v = _member_loss(head, net(xva_m), yva_m, mva_m, qs).cpu().numpy()
        for m in np.flatnonzero(active):
            if v[m] < best[m]:
                best[m], best_ep[m], wait[m] = v[m], ep, 0
                best_state[m] = [p[m].detach().clone() for p in net.parameters()]
            else:
                wait[m] += 1
                if wait[m] >= tr["patience"]:
                    active[m], stop_ep[m] = False, ep
        if not active.any():
            break
    stop_ep[active] = ep
    with torch.no_grad():
        for j, p in enumerate(net.parameters()):
            for m in range(M):
                p[m].copy_(best_state[m][j])
        out = net(xte.unsqueeze(0).expand(M, *xte.shape))
    sec = time.time() - t0
    Qs, infos = [], []
    for m in range(M):
        if head == "QR":
            par = out[m].cpu().numpy()
        else:
            par = {k: v[m].cpu().double().numpy() for k, v in out.items()}
        Qz = quantiles(head, par, qs)
        Qs.append(np.sort(sy.inv(Qz[..., None])[..., 0], axis=-1))
        infos.append(FitInfo(int(stop_ep[m]), int(best_ep[m]), float(best[m]), sec / M))
    return Qs, infos


def ensemble(members):
    """成员分位数取平均后排序（Vincentization，作者 QuantProc 的聚合方式）。"""
    return np.sort(np.mean(np.stack(members, 0), axis=0), axis=-1)
