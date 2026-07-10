"""Compact DGCNN (Dynamic Graph CNN, Wang et al. 2019, arXiv:1801.07829) point
encoder for the CanonGrasp net. EdgeConv captures LOCAL contact micro-geometry
(curvature, edges, antipodal shape) that the vanilla single-maxpool PointNet
throws away.

Drop-in for PointNetEncoder: __init__(in_channels, emb_dim); forward accepts
(B, N, C) or (B, C, N) and returns (B, emb_dim).

MEMORY NOTE: EdgeConv builds an O(N^2) kNN distance matrix and a (B, 2C, N, k)
edge tensor -> memory grows with B*N^2 and B*C*N*k. The CALLER must encode unique
grasps in modest CHUNKS (e.g. 128) and keep N small (<=512) on big batches. With
N=512, k=20, chunk=128 a forward is ~1-2 GB; do NOT feed thousands of clouds at once.
"""
from __future__ import annotations

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None; nn = object; F = None  # type: ignore
    _HAS_TORCH = False


if _HAS_TORCH:

    def _knn(x, k):
        """x: (B, C, N) -> idx (B, N, k) of the k nearest neighbours by xyz distance."""
        inner = -2.0 * torch.matmul(x.transpose(2, 1), x)            # (B,N,N)
        xx = torch.sum(x ** 2, dim=1, keepdim=True)                   # (B,1,N)
        pair = -xx - inner - xx.transpose(2, 1)                       # (B,N,N) = -||xi-xj||^2
        return pair.topk(k=k, dim=-1)[1]                              # (B,N,k)

    def _graph_feature(x, k):
        """x: (B, C, N) -> edge features (B, 2C, N, k): [x_j - x_i, x_i]."""
        B, C, N = x.shape
        idx = _knn(x, k)                                              # (B,N,k)
        base = torch.arange(0, B, device=x.device).view(-1, 1, 1) * N
        idx = (idx + base).view(-1)
        xt = x.transpose(2, 1).contiguous().view(B * N, C)           # (B*N, C)
        nb = xt[idx].view(B, N, k, C)                                 # neighbours
        xi = x.transpose(2, 1).view(B, N, 1, C).repeat(1, 1, k, 1)
        return torch.cat((nb - xi, xi), dim=3).permute(0, 3, 1, 2).contiguous()  # (B,2C,N,k)

    def _gn(C):
        """GroupNorm (NOT BatchNorm): batch-independent -> the chunked encode is
        numerically EQUIVALENT to unchunked, and it is robust to small/variable
        batches. Group count divides C (8 for 64/128/256)."""
        import torch.nn as _nn
        g = 8 if C % 8 == 0 else (4 if C % 4 == 0 else 1)
        return _nn.GroupNorm(g, C)

    class AttnPool(nn.Module):
        """Learned-query cross-attention readout (transformer mechanism): H learned
        query tokens attend over the N per-point features -> a global vector. A
        stronger, content-aware alternative to maxpool (the "cross-attention readout"
        of the CGCN design). Batch-independent (so chunk-safe)."""
        def __init__(self, dim: int, heads: int = 4):
            super().__init__()
            h = heads if dim % heads == 0 else 1
            self.h = h; self.dk = dim // h
            self.q = nn.Parameter(torch.randn(h, self.dk) * 0.02)
            self.proj = nn.Linear(dim, dim)

        def forward(self, x):                                        # x: (B, C, N)
            B, C, N = x.shape
            xt = x.permute(0, 2, 1).reshape(B, N, self.h, self.dk)  # (B,N,h,dk)
            scores = torch.einsum('bnhd,hd->bnh', xt, self.q) / (self.dk ** 0.5)
            attn = torch.softmax(scores, dim=1)                      # over N points
            out = torch.einsum('bnh,bnhd->bhd', attn, xt).reshape(B, C)
            return self.proj(out)                                    # (B,C)

    class DGCNNEncoder(nn.Module):
        def __init__(self, in_channels: int = 4, emb_dim: int = 256, k: int = 20,
                     readout: str = "max"):
            super().__init__()
            self.in_channels = int(in_channels)
            self.emb_dim = int(emb_dim)
            self.k = int(k)
            self.readout = readout

            def ec(cin, cout):
                return nn.Sequential(nn.Conv2d(cin * 2, cout, 1, bias=False),
                                     _gn(cout), nn.LeakyReLU(0.2, inplace=True))
            self.e1 = ec(in_channels, 64)
            self.e2 = ec(64, 64)
            self.e3 = ec(64, 128)
            self.head = nn.Sequential(nn.Conv1d(64 + 64 + 128, emb_dim, 1, bias=False),
                                      _gn(emb_dim), nn.LeakyReLU(0.2, inplace=True))
            self.attn = AttnPool(emb_dim) if readout == "attn" else None

        def forward(self, x):
            # accept (B,N,C) -> (B,C,N)
            if x.dim() == 3 and x.shape[1] != self.in_channels and x.shape[2] == self.in_channels:
                x = x.transpose(1, 2).contiguous()
            k = min(self.k, x.shape[2] - 1)
            x1 = self.e1(_graph_feature(x, k)).max(dim=-1)[0]         # (B,64,N)
            x2 = self.e2(_graph_feature(x1, k)).max(dim=-1)[0]        # (B,64,N)
            x3 = self.e3(_graph_feature(x2, k)).max(dim=-1)[0]        # (B,128,N)
            xc = self.head(torch.cat([x1, x2, x3], dim=1))           # (B,emb,N)
            return self.attn(xc) if self.attn is not None else xc.max(dim=-1)[0]  # (B,emb)


def _smoke() -> int:
    if not _HAS_TORCH:
        print("[dgcnn] torch missing; imports OK; exit 0."); return 0
    torch.manual_seed(0)
    net = DGCNNEncoder(in_channels=4, emb_dim=64, k=8)
    x = torch.randn(4, 64, 4)            # (B=4, N=64, C=4)
    y = net(x)
    assert y.shape == (4, 64), y.shape
    print("[dgcnn] SMOKE OK: (4,64,4) -> ", tuple(y.shape))
    return 0


if __name__ == "__main__":
    raise SystemExit(_smoke())
