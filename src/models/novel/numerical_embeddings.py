"""Per-feature numerical embeddings for the deep-TABULAR branch (Pillar 1).

The verified reason a plain MLP loses to GBDTs on tabular inputs (Grinsztajn et al.
NeurIPS 2022) is that an MLP on raw scalars is rotation-invariant and biased to
overly smooth functions, so it cannot fit the axis-aligned, irregular thresholds
that trees exploit. The cheapest, highest-ROI fix (Gorishniy et al., "On Embeddings
for Numerical Features in Tabular Deep Learning", NeurIPS 2022) is to give EACH
continuous feature a learned embedding before the MLP:

    Periodic(x) = concat( sin(2*pi*c*x), cos(2*pi*c*x) )   # c = learned frequencies
    PLR(x)      = ReLU( Linear( Periodic(x) ) )            # per-feature Linear

A PLR-embedded MLP becomes competitive with / ties GBDTs — which is exactly the
floor the grasp-success deep net needs on the (pose + rho,mu,e,H + geom +
Ferrari-Canny) tabular block so that the fused point-cloud branch can push PAST the
0.839 tree bar instead of fighting it with a structurally inferior head.

This module is self-contained (torch only) and exposes the pre-logit fused tabular
embedding so it can be concatenated / gated with the geometry and material branches
in the new hybrid net.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class PeriodicEmbedding(nn.Module):
    """Periodic feature embedding: x -> [sin(2*pi*c*x), cos(2*pi*c*x)].

    A separate bank of `n_frequencies` learned frequencies per feature. The init
    scale `sigma` of the frequencies is the single most important hyperparameter
    (Gorishniy 2022): too large overfits, too small underfits. Default 0.05 follows
    the paper's robust range for standardized inputs.
    """
    def __init__(self, n_features: int, n_frequencies: int = 48, sigma: float = 0.05):
        super().__init__()
        # (n_features, n_frequencies); learned, initialised N(0, sigma)
        self.coefficients = nn.Parameter(torch.randn(n_features, n_frequencies) * sigma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, n_features) -> (B, n_features, 2*n_frequencies)
        v = 2.0 * torch.pi * self.coefficients[None] * x[..., None]
        return torch.cat([torch.sin(v), torch.cos(v)], dim=-1)


class PLREmbedding(nn.Module):
    """PLR = Periodic -> per-feature Linear -> ReLU. Output (B, n_features, d_emb)."""
    def __init__(self, n_features: int, d_embedding: int = 24,
                 n_frequencies: int = 48, sigma: float = 0.05):
        super().__init__()
        self.n_features = n_features
        self.d_embedding = d_embedding
        self.periodic = PeriodicEmbedding(n_features, n_frequencies, sigma)
        d_in = 2 * n_frequencies
        # per-feature linear: weight (n_features, d_in, d_emb), bias (n_features, d_emb)
        self.weight = nn.Parameter(torch.empty(n_features, d_in, d_embedding))
        self.bias = nn.Parameter(torch.zeros(n_features, d_embedding))
        nn.init.normal_(self.weight, std=d_in ** -0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, n_features) -> periodic (B, F, d_in) -> einsum per-feature linear
        p = self.periodic(x)                                  # (B, F, d_in)
        out = torch.einsum("bfi,fio->bfo", p, self.weight) + self.bias  # (B, F, d_emb)
        return torch.relu(out)


class _ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = torch.relu(self.fc1(h))
        h = self.drop(h)
        h = self.fc2(h)
        return x + h


class DeepTabularPLR(nn.Module):
    """Strong deep-tabular branch: PLR-embed every continuous feature, flatten, run
    a residual MLP. Returns (logit, embedding); the embedding is the fusion handle.

    This is the tie-the-trees floor of the new grasp net: feed it the SAME features
    the trees win on (pose + material rho,mu,e,H + geom + Ferrari-Canny epsilon) and
    it should reach ~GBDT accuracy, so the geometry branch only has to add.
    """
    def __init__(self, n_features: int, *, d_embedding: int = 24,
                 n_frequencies: int = 48, sigma: float = 0.05,
                 hidden: int = 256, depth: int = 3, dropout: float = 0.1,
                 out_dim: int = 1, use_plr: bool = True):
        super().__init__()
        self.use_plr = bool(use_plr)
        if self.use_plr:
            self.plr = PLREmbedding(n_features, d_embedding, n_frequencies, sigma)
            self.proj = nn.Linear(n_features * d_embedding, hidden)
        else:
            # ABLATION (--wfn-no-plr): plain MLP on RAW standardized scalars =
            # the "MLP loses to trees" baseline (Grinsztajn 2022), no periodic embed.
            self.plr = None
            self.proj = nn.Linear(n_features, hidden)
        self.blocks = nn.ModuleList(_ResidualBlock(hidden, dropout) for _ in range(depth))
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, out_dim)
        self.embedding_dim = hidden

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """(B, n_features) -> (B, hidden) fused tabular embedding (pre-logit)."""
        if self.use_plr:
            e = self.plr(x).flatten(1)                        # (B, F*d_emb)
            h = torch.relu(self.proj(e))
        else:
            h = torch.relu(self.proj(x))                      # plain MLP on raw scalars
        for blk in self.blocks:
            h = blk(h)
        return self.norm(h)

    def forward(self, x: torch.Tensor, return_embedding: bool = False):
        h = self.encode(x)
        logit = self.head(h).squeeze(-1)
        if return_embedding:
            return logit, h
        return logit


# --------------------------------------------------------------------------- #
def _selftest() -> int:
    torch.manual_seed(0)
    B, F = 32, 28                                             # 28 = geom(8)+pose(20)
    x = torch.randn(B, F)
    net = DeepTabularPLR(F, d_embedding=24, hidden=256, depth=3)
    logit, emb = net(x, return_embedding=True)
    assert logit.shape == (B,), logit.shape
    assert emb.shape == (B, 256), emb.shape
    # backward works
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logit, (torch.rand(B) > 0.5).float())
    loss.backward()
    n_params = sum(p.numel() for p in net.parameters())
    g_ok = all(p.grad is not None for p in net.parameters())
    print(f"[plr] out {tuple(logit.shape)} emb {tuple(emb.shape)} "
          f"params={n_params:,} grads_ok={g_ok} loss={loss.item():.4f}")
    print(f"[plr] SELFTEST {'PASS' if (logit.shape==(B,) and g_ok) else 'FAIL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_selftest())
