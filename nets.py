"""
nets.py — 风险辅助的深度多分位数预测器（方案第三、四节）
========================================================
三种骨干共用同一对输出头，保证实验 3（方法 × 骨干）与实验 5（风险辅助消融）只在骨干或损失上有差别：

  骨干   TFT（主）：变量选择网络 + LSTM 编码 / 解码 + 门控残差 + 多头注意力 + 逐位置 GRN
         MLP、TCN（对照，实验 3）
  输入   x_hist (B, H, F_h)：交付日本地零点之前 H 小时的连续历史（dataset.build_sample）
         x_fut  (B, 24, F_f)：交付日 24 个槽的事前特征
         两者都应已在训练窗口上标准化（价格可先做 asinh 变换，见 dataset.PriceTransform）
  输出   q      (B, 24, 7)：分位 TAUS = 0.025, 0.05, 0.10, 0.50, 0.90, 0.95, 0.975，结构上不交叉
                （以中位数为中心、softplus 正增量向两侧累加，方案 4.1）
         logits (B, 24, 2)：高价风险、负价风险的对数几率（方案 4.2）
  损失   L = L_Q + λ_risk · mean_{启用的风险输出}(BCE)；L_Q 为 7 个分位的平均 pinball
         无效槽（春季不存在的 02:00）在两项损失中都屏蔽；某个风险输出未启用时（如 ES 在出现
         负价之前）该项不计入，见 risk_loss 的 active 参数
  stop_grad=True 时风险头接在骨干输出的 detach() 上：风险头照常训练、可用于分组，
  但它的梯度不回传骨干——实验 5 用来区分「风险输出可用于分组」与「风险监督改善表示」。

TFT 的实现取 Lim 等（2021）的核心构件，不含静态协变量（本任务没有），注意力用标准多头注意力；
解码端 24 个槽的输入都是事前已知的协变量，不含目标值，因此解码端之间不做因果遮挡。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

TAUS = (0.025, 0.05, 0.10, 0.50, 0.90, 0.95, 0.975)
RISK_NAMES = ("high", "neg")
HORIZON = 24


# ------------------------------------------------------------------ 构件
class GLU(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.lin = nn.Linear(d_in, 2 * d_out)

    def forward(self, x):
        a, b = self.lin(x).chunk(2, dim=-1)
        return a * torch.sigmoid(b)


class GRN(nn.Module):
    """门控残差网络：LayerNorm(skip(x) + GLU(W2 · ELU(W1 x + W3 c)))。"""

    def __init__(self, d_in, d_hidden, d_out, dropout=0.1, d_ctx=None):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.ctx = nn.Linear(d_ctx, d_hidden, bias=False) if d_ctx else None
        self.fc2 = nn.Linear(d_hidden, d_hidden)
        self.drop = nn.Dropout(dropout)
        self.glu = GLU(d_hidden, d_out)
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x, c=None):
        h = self.fc1(x)
        if self.ctx is not None and c is not None:
            h = h + self.ctx(c)
        h = self.fc2(F.elu(h))
        return self.norm(self.skip(x) + self.glu(self.drop(h)))


class VSN(nn.Module):
    """变量选择网络：每个变量各自嵌入为 d 维，再由 GRN 给出 softmax 权重加权求和。
    返回 (加权表示, 变量权重)；权重可用于论文中的变量重要性图。"""

    def __init__(self, n_vars, d, dropout=0.1):
        super().__init__()
        self.n = n_vars
        self.embed = nn.ModuleList(nn.Linear(1, d) for _ in range(n_vars))
        self.var_grn = nn.ModuleList(GRN(d, d, d, dropout) for _ in range(n_vars))
        self.weight_grn = GRN(n_vars * d, d, n_vars, dropout)

    def forward(self, x):                                      # x: (B, T, n)
        e = torch.stack([emb(x[..., i:i + 1]) for i, emb in enumerate(self.embed)], dim=-2)  # (B,T,n,d)
        w = torch.softmax(self.weight_grn(e.flatten(-2)), dim=-1)                          # (B,T,n)
        v = torch.stack([g(e[..., i, :]) for i, g in enumerate(self.var_grn)], dim=-2)    # (B,T,n,d)
        return (w.unsqueeze(-1) * v).sum(-2), w


# ------------------------------------------------------------------ 骨干（输出 (B, 24, d)）
class TFTBackbone(nn.Module):
    def __init__(self, n_hist, n_fut, d=64, heads=4, dropout=0.1, lstm_layers=1):
        super().__init__()
        self.vsn_h = VSN(n_hist, d, dropout)
        self.vsn_f = VSN(n_fut, d, dropout)
        self.hour = nn.Embedding(HORIZON, d)                    # 交付槽位置（delivery_hour 不作数值特征）
        self.enc = nn.LSTM(d, d, num_layers=lstm_layers, batch_first=True)
        self.dec = nn.LSTM(d, d, num_layers=lstm_layers, batch_first=True)
        self.gate_lstm = GLU(d, d)
        self.norm_lstm = nn.LayerNorm(d)
        self.enrich = GRN(d, d, d, dropout)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.gate_attn = GLU(d, d)
        self.norm_attn = nn.LayerNorm(d)
        self.pos_grn = GRN(d, d, d, dropout)
        self.gate_out = GLU(d, d)
        self.norm_out = nn.LayerNorm(d)
        self.last_weights = None

    def forward(self, x_hist, x_fut):
        eh, wh = self.vsn_h(x_hist)                                          # (B,H,d)
        ef, wf = self.vsn_f(x_fut)                                           # (B,24,d)
        ef = ef + self.hour.weight.unsqueeze(0)
        oh, state = self.enc(eh)
        of, _ = self.dec(ef, state)
        seq_in = torch.cat([eh, ef], dim=1)
        seq = self.norm_lstm(seq_in + self.gate_lstm(torch.cat([oh, of], dim=1)))
        seq = self.enrich(seq)
        H = eh.shape[1]
        q = seq[:, H:]                                                       # 解码端 24 槽作查询
        a, attw = self.attn(q, seq, seq, need_weights=True)
        z = self.norm_attn(q + self.gate_attn(a))
        z = self.pos_grn(z)
        self.last_weights = {"hist_vars": wh.detach(), "fut_vars": wf.detach(), "attention": attw.detach()}
        return self.norm_out(seq_in[:, H:] + self.gate_out(z))


class MLPBackbone(nn.Module):
    def __init__(self, n_hist, n_fut, d=64, hidden=256, layers=2, dropout=0.1, history_hours=168):
        super().__init__()
        dims = [history_hours * n_hist + HORIZON * n_fut] + [hidden] * layers
        mods = []
        for a, b in zip(dims[:-1], dims[1:]):
            mods += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(dropout)]
        self.body = nn.Sequential(*mods)
        self.out = nn.Linear(hidden, HORIZON * d)
        self.d = d

    def forward(self, x_hist, x_fut):
        z = self.body(torch.cat([x_hist.flatten(1), x_fut.flatten(1)], dim=1))
        return self.out(z).view(-1, HORIZON, self.d)


class TCNBackbone(nn.Module):
    """历史走膨胀因果卷积（感受野覆盖 168 小时），取最后时刻作为历史摘要；
    每个交付槽的事前特征 + 槽位置嵌入经 GRN 与历史摘要融合。"""

    def __init__(self, n_hist, n_fut, d=64, kernel=3, dilations=(1, 2, 4, 8, 16, 32, 64), dropout=0.1):
        super().__init__()
        self.inp = nn.Conv1d(n_hist, d, 1)
        self.convs = nn.ModuleList(nn.Conv1d(d, d, kernel, dilation=r) for r in dilations)
        self.pads = [(kernel - 1) * r for r in dilations]
        self.drop = nn.Dropout(dropout)
        self.fut = nn.Linear(n_fut, d)
        self.hour = nn.Embedding(HORIZON, d)
        self.fuse = GRN(d, d, d, dropout, d_ctx=d)

    def forward(self, x_hist, x_fut):
        h = self.inp(x_hist.transpose(1, 2))                     # (B,d,H)
        for conv, p in zip(self.convs, self.pads):
            h = h + self.drop(F.relu(conv(F.pad(h, (p, 0)))))    # 左侧补零 = 因果
        ctx = h[:, :, -1].unsqueeze(1).expand(-1, HORIZON, -1)   # (B,24,d)
        f = self.fut(x_fut) + self.hour.weight.unsqueeze(0)
        return self.fuse(f, ctx)


# ------------------------------------------------------------------ 输出头与整体模型
class QuantileHead(nn.Module):
    """七分位非交叉头：q0.5 = m；向上 m + cumsum(softplus(a))，向下 m − cumsum(softplus(b))。"""

    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(d, 7)

    def forward(self, z):
        o = self.lin(z)
        m, a, b = o[..., 0:1], F.softplus(o[..., 1:4]), F.softplus(o[..., 4:7])
        up = m + torch.cumsum(a, dim=-1)                          # 0.90, 0.95, 0.975
        down = m - torch.cumsum(b, dim=-1)                        # 0.10, 0.05, 0.025
        return torch.cat([down.flip(-1), m, up], dim=-1)          # 按 TAUS 升序


class ProbForecaster(nn.Module):
    def __init__(self, backbone, d=64, stop_grad=False):
        super().__init__()
        self.backbone = backbone
        self.qhead = QuantileHead(d)
        self.rhead = nn.Linear(d, len(RISK_NAMES))
        self.stop_grad = stop_grad

    def forward(self, x_hist, x_fut):
        z = self.backbone(x_hist, x_fut)
        return {"q": self.qhead(z), "logits": self.rhead(z.detach() if self.stop_grad else z)}


def build(kind, n_hist, n_fut, d=64, heads=4, dropout=0.1, stop_grad=False, history_hours=168, **kw):
    if kind == "TFT":
        bb = TFTBackbone(n_hist, n_fut, d=d, heads=heads, dropout=dropout, **kw)
    elif kind == "MLP":
        bb = MLPBackbone(n_hist, n_fut, d=d, dropout=dropout, history_hours=history_hours, **kw)
    elif kind == "TCN":
        bb = TCNBackbone(n_hist, n_fut, d=d, dropout=dropout, **kw)
    else:
        raise ValueError(f"未知骨干 {kind}")
    return ProbForecaster(bb, d=d, stop_grad=stop_grad)


# ------------------------------------------------------------------ 损失
def quantile_loss(q, y, mask, taus=TAUS):
    """(1/(24|T|)) Σ ρ_τ(y − q̂_τ)，只在有效槽上平均。q: (B,24,7)；y、mask: (B,24)。"""
    t = torch.as_tensor(taus, dtype=q.dtype, device=q.device)
    yy = torch.where(mask, y, torch.zeros_like(y)).unsqueeze(-1)
    e = yy - q
    rho = torch.maximum(t * e, (t - 1) * e).mean(-1)              # (B,24)
    return (rho * mask).sum() / mask.sum().clamp_min(1)


def risk_loss(logits, z, mask, pos_weight, active):
    """启用的风险输出上 BCE（正类加权）的平均。z: (B,24,2) ∈ {0,1}；active: 长度 2 的布尔序列。"""
    terms = []
    for k in range(len(RISK_NAMES)):
        if not active[k]:
            continue
        pw = torch.as_tensor(float(pos_weight[k]), dtype=logits.dtype, device=logits.device)
        l = F.binary_cross_entropy_with_logits(logits[..., k], z[..., k].to(logits.dtype),
                                               pos_weight=pw, reduction="none")
        terms.append((l * mask).sum() / mask.sum().clamp_min(1))
    return torch.stack(terms).mean() if terms else logits.sum() * 0.0


def total_loss(out, y, z, mask, lam, pos_weight, active):
    lq = quantile_loss(out["q"], y, mask)
    lr = risk_loss(out["logits"], z, mask, pos_weight, active)
    return lq + lam * lr, lq.detach(), lr.detach()


def pos_weight_of(z, mask):
    """方案 4.2：权重取训练期 sqrt(N_neg / N_pos)；没有正例时返回 nan（该输出不得启用）。"""
    zz = z[mask]
    p = float(zz.sum())
    n = float(zz.numel() - p)
    return math.sqrt(n / p) if p > 0 else float("nan")
