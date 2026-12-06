"""
tests/test_nets.py — nets.py 的结构不变量（方案 4.1、4.2 与实验 5 的 stop-gradient）

    python tests/test_nets.py
"""
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import nets as N  # noqa: E402

B, H, FH, FF = 5, 168, 2, 9


def _inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, H, FH, generator=g), torch.randn(B, 24, FF, generator=g)


def test_shapes_and_non_crossing_all_backbones():
    xh, xf = _inputs()
    for kind in ("TFT", "MLP", "TCN"):
        torch.manual_seed(1)
        m = N.build(kind, FH, FF, d=16, heads=2, history_hours=H)
        out = m(xh * 5, xf * 5)                                    # 放大输入，检查任意权重下都不交叉
        assert out["q"].shape == (B, 24, 7) and out["logits"].shape == (B, 24, 2), kind
        assert (torch.diff(out["q"], dim=-1) >= 0).all(), f"{kind} 分位交叉"


def test_quantile_loss_matches_manual_and_masks():
    torch.manual_seed(0)
    q = torch.sort(torch.randn(3, 24, 7), dim=-1).values
    y = torch.randn(3, 24)
    mask = torch.ones(3, 24, dtype=torch.bool)
    mask[1, 2] = False
    y2 = y.clone()
    y2[1, 2] = 1e6                                                 # 无效槽的目标值不得影响损失
    t = np.array(N.TAUS)
    e = y.numpy()[..., None] - q.numpy()
    rho = np.maximum(t * e, (t - 1) * e).mean(-1)
    ref = rho[mask.numpy()].mean()
    assert np.isclose(float(N.quantile_loss(q, y, mask)), ref, atol=1e-6)
    assert np.isclose(float(N.quantile_loss(q, y2, mask)), ref, atol=1e-6)


def test_stop_grad_blocks_risk_gradient_to_backbone():
    xh, xf = _inputs(2)
    mask = torch.ones(B, 24, dtype=torch.bool)
    z = (torch.rand(B, 24, 2) < 0.2).float()
    for sg, expect_zero in ((True, True), (False, False)):
        torch.manual_seed(3)
        m = N.build("TFT", FH, FF, d=16, heads=2, stop_grad=sg)
        out = m(xh, xf)
        N.risk_loss(out["logits"], z, mask, (2.0, 2.0), (True, True)).backward()
        gb = sum(float(p.grad.abs().sum()) for p in m.backbone.parameters() if p.grad is not None)
        gr = float(m.rhead.weight.grad.abs().sum())
        assert gr > 0, "风险头自身必须被训练"
        assert (gb == 0) == expect_zero, f"stop_grad={sg} 时骨干梯度 {gb}"


def test_inactive_risk_output_contributes_nothing():
    torch.manual_seed(0)
    logits = torch.randn(2, 24, 2, requires_grad=True)
    z = torch.zeros(2, 24, 2)
    mask = torch.ones(2, 24, dtype=torch.bool)
    N.risk_loss(logits, z, mask, (1.0, float("nan")), (True, False)).backward()
    assert float(logits.grad[..., 1].abs().sum()) == 0.0, "未启用的负价输出不应有梯度"
    assert np.isnan(N.pos_weight_of(z, mask)), "没有正例时正类权重应无定义"


def test_tft_learns_simple_signal():
    """冒烟：目标 = 某个未来特征的线性函数 + 噪声，几十步后中位数应显著优于常数。"""
    g = torch.Generator().manual_seed(5)
    n = 256
    xh, xf = torch.randn(n, 24, 1, generator=g), torch.randn(n, 24, 3, generator=g)
    y = 2 * xf[..., 0] + 0.3 * torch.randn(n, 24, generator=g)
    mask = torch.ones(n, 24, dtype=torch.bool)
    torch.manual_seed(0)
    m = N.build("TFT", 1, 3, d=16, heads=2, dropout=0.0)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    for _ in range(150):
        opt.zero_grad()
        loss, _, _ = N.total_loss(m(xh, xf), y, torch.zeros(n, 24, 2), mask, 0.0, (1, 1), (False, False))
        loss.backward()
        opt.step()
    med = m(xh, xf)["q"][..., 3].detach()
    assert float((med - y).abs().mean()) < 0.5 * float((y - y.median()).abs().mean()), "TFT 未学到简单信号"


def main():
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    f = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except AssertionError as e:
            print(f"  FAIL  {name}\n        {e}")
            f += 1
    print(f"\n通过 {len(tests) - f}   失败 {f}   （共 {len(tests)}）")
    return 1 if f else 0


if __name__ == "__main__":
    sys.exit(main())
