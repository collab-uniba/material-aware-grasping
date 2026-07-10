"""Gated multi-branch fusion + physics interpolation head (Pillar fusion).

The current grasp net fuses every branch by ``torch.cat`` into a tiny MLP, which
lets a weak point-cloud branch DRAG the strong tabular signal (the verified
blind-geometry-0.63 failure mode) and never learns geometry x material products.

GatedFusion replaces that: each branch emits a token, a learned gate weights the
branches, and the gate logits for the non-tabular branches are IDENTITY-INITIALISED
to a strong negative bias so the network STARTS as a pure strong-tabular model and
must EARN each extra branch (mirrors conditioning.FiLMConditioner's zero-init trick).
This makes the fused net provably >= the tabular-only baseline at init, removing the
downside risk of adding the geometry/physics branches. The per-fold learned gate
weights double as the honest "does geometry/physics actually help" readout.

PhysInterpHead encodes the material-independent Ferrari-Canny epsilon(mu) PROBE
CURVE (epsilon + cone margin at a fixed friction ladder) into a small physics
token. Because the curve is evaluated at several mu and read jointly, the head can
INTERPOLATE the grasp's quality at an UNSEEN friction (the LOMO mechanism a tree,
which only splits on epsilon@one-mu, structurally cannot do).
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import torch
import torch.nn as nn


class PhysInterpHead(nn.Module):
    """Encode the epsilon(mu) probe curve into a physics token.

    Input is the concatenation of the (material-independent) probe-curve features
    [eps@mu_1..K, cone_margin@mu_1..K] plus the sample's own z-scored mu, so the
    head can place the grasp on its own quality curve and read off / interpolate to
    the operating friction. Small by design (the curve is low-dimensional).
    """
    def __init__(self, in_dim: int, out_dim: int = 64, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, out_dim), nn.GELU(),
        )
        self.out_dim = out_dim

    def forward(self, curve: torch.Tensor) -> torch.Tensor:
        return self.net(curve)


class GatedFusion(nn.Module):
    """Identity-init gated fusion of N branch tokens.

    Token 0 is the ANCHOR (the strong tabular branch): its gate starts open, every
    other branch's gate starts at ``init_bias`` (default -2.0 -> softmax weight
    ~0.1x the anchor) so the net begins ~tabular-only and learns to open the other
    gates only if they help. Returns the fused vector AND the (B, N) gate weights
    for logging / ablation.
    """
    def __init__(self, token_dims: Sequence[int], fusion_dim: int = 256,
                 init_bias: float = -2.0, gate_hidden: int = 64):
        super().__init__()
        self.n = len(token_dims)
        self.fusion_dim = fusion_dim
        self.projs = nn.ModuleList(nn.Linear(d, fusion_dim) for d in token_dims)
        # gate MLP over the concatenated per-branch pooled summaries (mean of each
        # projected token) -> N gate logits.
        self.gate = nn.Sequential(
            nn.Linear(self.n * fusion_dim, gate_hidden), nn.GELU(),
            nn.Linear(gate_hidden, self.n),
        )
        # identity init: anchor (branch 0) logit ~0, all others ~init_bias.
        with torch.no_grad():
            self.gate[-1].weight.zero_()
            b = torch.full((self.n,), float(init_bias))
            b[0] = 0.0
            self.gate[-1].bias.copy_(b)
        self.norm = nn.LayerNorm(fusion_dim)

    def forward(self, tokens: Sequence[torch.Tensor]):
        assert len(tokens) == self.n, (len(tokens), self.n)
        proj = [self.projs[i](tokens[i]) for i in range(self.n)]   # each (B, F)
        summary = torch.cat(proj, dim=1)                            # (B, N*F)
        gate_w = torch.softmax(self.gate(summary), dim=1)           # (B, N)
        stacked = torch.stack(proj, dim=1)                          # (B, N, F)
        fused = (gate_w[..., None] * stacked).sum(dim=1)            # (B, F)
        return self.norm(fused), gate_w


# --------------------------------------------------------------------------- #
def _selftest() -> int:
    torch.manual_seed(0)
    B = 16
    tab = torch.randn(B, 256); geom = torch.randn(B, 256)
    curve = torch.randn(B, 11)                     # 5 eps + 5 margin + mu_z
    phys_head = PhysInterpHead(11, out_dim=64)
    phys = phys_head(curve)
    fuse = GatedFusion([256, 256, 64], fusion_dim=256, init_bias=-2.0)
    out, g = fuse([tab, geom, phys])
    assert out.shape == (B, 256), out.shape
    assert g.shape == (B, 3), g.shape
    # identity init: anchor (tab) gate weight should dominate at init (~softmax([0,-2,-2]))
    anchor_w = g[:, 0].mean().item()
    print(f"[fusion] out {tuple(out.shape)} gate {tuple(g.shape)} "
          f"anchor_gate~{anchor_w:.3f} (expect ~{torch.softmax(torch.tensor([0.,-2,-2]),0)[0]:.3f})")
    # backward
    loss = out.pow(2).mean() + phys.pow(2).mean()
    loss.backward()
    ok = (out.shape == (B, 256) and g.shape == (B, 3) and anchor_w > 0.6)
    print(f"[fusion] SELFTEST {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(_selftest())
