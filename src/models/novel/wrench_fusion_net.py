"""WrenchFusionNet (WFN) — the novel grasp-success net designed to DOMINATE GBDTs.

Diagnosis-driven design (every choice is grounded in the verified analysis):
  * The usable signal is largely TABULAR (material rho,mu,e,H + contact geom). A
    plain MLP loses to GBDTs there by construction (Grinsztajn 2022); the fix is
    per-feature PLR numerical embeddings (Gorishniy 2022) -> ties/edges the trees.
    => Pillar 1: a strong PLR deep-tabular TRUNK over the SAME features the trees
       win on (8 geom + pose + raw material scalars [+ Ferrari-Canny eps later]).
  * The trees CANNOT consume the raw point cloud. The geometry token (a grasp-
    conditioned, gripper-canonicalised PointNet embedding, reused via the existing
    harness encoder) is the structural edge — but it is currently net-zero and only
    becomes positive with more objects, so it must be ADDED SAFELY, never allowed to
    drag the strong tabular signal.
    => Pillar 3: identity-init GATED fusion. At init the geometry gate is ~closed,
       so the net STARTS == a strong PLR-tabular model and must EARN the geometry.
  * Material as a learned embedding is a verified DEAD END (V2/V3/V4 tie raw). Use
    RAW scalars, but let them MODULATE the geometry via FiLM (multiplicative
    mu x antipodal / rho x volume coupling a shared concat-MLP fails to discover).

This class keeps CandidateCNet's exact forward signature
``forward(geom, mat_idx, cat_idx, phys_vec, point_emb=None, mat_desc=None)`` and
exposes ``self.pnet`` / ``self.pnet_local`` so it is a DROP-IN inside
run_candidateC._make_encode / _fit / _predict and inherits the frozen folds,
decisive filter, real-only eval, LOMO re-z-score and significance contract
unchanged.

variant: 'NONE' (geometry+geom-tabular, NO material — the blind control) or
'Vraw_scalars' (material as raw z-scored scalars). The embedding ladder
(V0..V4) is intentionally NOT supported here (closed-negative).
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from src.models.foundation.pointnet import PointNetEncoder
from src.models.novel.conditioning import FiLMConditioner
from src.models.novel.fusion import GatedFusion
from src.models.novel.numerical_embeddings import DeepTabularPLR


class WrenchFusionNet(nn.Module):
    def __init__(self, variant: str, tab_dim: int, n_mat: int, n_cat: int, phys_z,
                 *, use_pointnet: bool = True, point_emb_dim: int = 256,
                 point_in_channels: int = 4, encoder: str = "pointnet",
                 dual_stream: bool = False, xattn_readout: bool = False,
                 eps_dim: int = 0,
                 plr_dim: int = 16, plr_freqs: int = 24, plr_sigma: float = 0.05,
                 tab_hidden: int = 256, tab_depth: int = 3, dropout: float = 0.1,
                 fusion_dim: int = 256, geom_gate_bias: float = -2.0,
                 film_hidden: int = 16, aux: bool = False,
                 no_plr: bool = False, no_geom: bool = False, **_ignore):
        super().__init__()
        self.variant = variant
        self.use_material = (variant == "Vraw_scalars")
        # ABLATION (--wfn-no-geom): keep the encoder built (harness compat) but drop
        # the geometry token from the fusion -> tabular-only WFN.
        self.use_geom = bool(use_pointnet) and not no_geom
        self.dual_stream = bool(dual_stream) and self.use_geom
        K = int(phys_z.shape[1]) if hasattr(phys_z, "shape") else 4

        # ---- geometry encoder (mirrors CandidateCNet so _make_encode works) ----
        def _mk_encoder():
            if encoder == "dgcnn":
                from src.models.novel.dgcnn import DGCNNEncoder
                return DGCNNEncoder(in_channels=point_in_channels, emb_dim=point_emb_dim,
                                    readout=("attn" if xattn_readout else "max"))
            return PointNetEncoder(in_channels=point_in_channels, emb_dim=point_emb_dim)

        if use_pointnet:
            self.pnet = _mk_encoder()
            self.pnet_local = _mk_encoder() if self.dual_stream else None
        else:
            self.pnet = None
            self.pnet_local = None
        pt_dim = (point_emb_dim * (2 if self.dual_stream else 1)) if use_pointnet else 0
        self.pt_dim = pt_dim

        # ---- Pillar 1: PLR deep-tabular trunk over geom(+pose)(+material)(+eps) ----
        tab_in = int(tab_dim) + (K if self.use_material else 0) + int(eps_dim)
        self.eps_dim = int(eps_dim)
        self.tab_in = tab_in
        self.tab = DeepTabularPLR(tab_in, d_embedding=plr_dim, n_frequencies=plr_freqs,
                                  sigma=plr_sigma, hidden=tab_hidden, depth=tab_depth,
                                  dropout=dropout, out_dim=1, use_plr=not no_plr)
        tab_token_dim = self.tab.embedding_dim                          # == tab_hidden

        # ---- material FiLM modulation of the geometry token (Vraw only) ----
        self.film = (FiLMConditioner(cond_dim=K, geom_dim=pt_dim, hidden=film_hidden)
                     if (self.use_material and self.use_geom) else None)

        # ---- Pillar 3: identity-init gated fusion of {tab, geom} tokens ----
        token_dims = [tab_token_dim] + ([pt_dim] if self.use_geom else [])
        self.fusion = GatedFusion(token_dims, fusion_dim=fusion_dim,
                                  init_bias=geom_gate_bias)
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(fusion_dim // 2, 1),
        )
        # leak-free aux geometry-only supervision head (regularises the encoder)
        self.aux_head = nn.Linear(pt_dim, 1) if (aux and use_pointnet and pt_dim > 0) else None
        self.last_gate = None                                           # logged per batch

    # --- API parity with CandidateCNet (the harness calls these) ---
    def material_rows(self):
        return None                                                    # no embedding ladder

    def aux_logit(self, point_emb):
        if self.aux_head is None or point_emb is None:
            return None
        return self.aux_head(point_emb).view(-1)

    def forward(self, geom, mat_idx, cat_idx, phys_vec, point_emb=None,
                mat_desc=None, eps_vec=None):
        parts = [geom]
        if self.use_material:
            parts.append(phys_vec)
        if self.eps_dim > 0 and eps_vec is not None:
            parts.append(eps_vec)
        tab_in = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
        tab_token = self.tab.encode(tab_in)                            # (B, tab_hidden)

        tokens = [tab_token]
        if point_emb is not None and self.use_geom:
            g = point_emb
            if self.film is not None:
                g = self.film(g, phys_vec)                             # material modulates geometry
            tokens.append(g)
        fused, gate = self.fusion(tokens)
        self.last_gate = gate.detach()
        return self.head(fused).view(-1)


# --------------------------------------------------------------------------- #
def _selftest() -> int:
    torch.manual_seed(0)
    B, tab_dim, K = 24, 28, 4
    phys_z = torch.randn(40, K)
    for variant in ("NONE", "Vraw_scalars"):
        net = WrenchFusionNet(variant, tab_dim, n_mat=40, n_cat=20, phys_z=phys_z,
                              use_pointnet=True, point_emb_dim=256, point_in_channels=4,
                              aux=True)
        geom = torch.randn(B, tab_dim)
        phys = torch.randn(B, K)
        pe = torch.randn(B, 256)
        logit = net(geom, None, None, phys, point_emb=pe)
        assert logit.shape == (B,), (variant, logit.shape)
        # identity-init gate: tabular branch should dominate at init
        anchor = net.last_gate[:, 0].mean().item()
        aux = net.aux_logit(pe)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logit, (torch.rand(B) > 0.5).float())
        if aux is not None:
            loss = loss + 0.3 * torch.nn.functional.binary_cross_entropy_with_logits(
                aux, (torch.rand(B) > 0.5).float())
        loss.backward()
        gok = all(p.grad is not None for p in net.parameters() if p.requires_grad)
        nparams = sum(p.numel() for p in net.parameters())
        print(f"[wfn] {variant:14s} logit{tuple(logit.shape)} tab_in={net.tab_in} "
              f"anchor_gate~{anchor:.3f} params={nparams:,} grads_ok={gok}")
    # tab-only (no geometry) path
    net2 = WrenchFusionNet("Vraw_scalars", tab_dim, 40, 20, phys_z, use_pointnet=False)
    out2 = net2(torch.randn(B, tab_dim), None, None, torch.randn(B, K), point_emb=None)
    assert out2.shape == (B,)
    print(f"[wfn] tab-only path OK logit{tuple(out2.shape)}")
    print("[wfn] SELFTEST PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(_selftest())
