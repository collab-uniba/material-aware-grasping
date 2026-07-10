"""Material-branch embedding variants V0..V4 + density-aware composite loss.

Owner: Michele De Carolis (NOVEL / "la rete strana", src/models/novel/*).
(For reference: Antonio owns src/models/foundation/*; data/eval layers are Shared.)

This module implements the MATERIAL-BRANCH ABLATION LADDER that is the core of
the algorithmic contribution:

    V0 = OneHotMaterial                  -> one-hot(argmax material)        [control-ish baseline]
    V1 = LearnableMaterialEmbedding      -> nn.Embedding, random init       [baseline]
    V2 = LearnableMaterialEmbedding      -> nn.Embedding, PHYSICS init      [baseline]  (init_from_physics=True)
    V3 = LearnableMaterialEmbedding + DensityAwareLoss
         L = BCEWithLogits + lambda * MSE(d_emb_norm, d_phys_norm)          [original novelty]
         where d_phys is the pairwise distance in the 2D z-scored (rho, mu) space.
    V4 = PhysicsConditionedEmbedding     -> g_theta MLP: [rho_z, mu_z] (2) -> hidden -> d
         applied over the SOFT per-category material distribution; the material
         channel carries ONLY physics, so leave-one-material-out is genuinely
         zero-shot (an unseen material's row is generated from its known (rho,mu)).

HONEST FRAMING (do not contradict): ACRONYM labels were simulated with CONSTANT
density (150) and friction (1.0); the real (rho, mu) never influenced any label.
"Material helps" is an EMPIRICAL question; V2/V3/V4 must beat BOTH control
baselines (V-raw raw scalars, V-cat category embedding) on per-fold LOMO to claim it.

Heavy imports (torch) are guarded so this file COMPILES and its __main__ smoke
test exits 0 with a clear message even when torch is not installed (current env
has no ML libs). Data paths, where referenced, are relative to the repo root.
"""

from __future__ import annotations

# --- Guarded heavy import -----------------------------------------------------
# torch is optional at import time so the module always py_compiles. Every class
# that subclasses nn.Module is defined ONLY when torch is present; a clear stub
# is provided otherwise so that `import`ing this module never explodes.
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _HAS_TORCH = True
except Exception as _torch_err:  # pragma: no cover - exercised only without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _HAS_TORCH = False
    _TORCH_IMPORT_ERROR = _torch_err


__all__ = [
    "OneHotMaterial",
    "LearnableMaterialEmbedding",
    "PhysicsConditionedEmbedding",
    "DensityAwareLoss",
    "physics_init",
    "HAS_TORCH",
]

HAS_TORCH = _HAS_TORCH


# =============================================================================
# Functional helpers (torch-dependent, but only CALLED when torch is present)
# =============================================================================
def physics_init(embedding, rho_z=None, mu_z=None, scale: float = 1.0, phys_z=None) -> None:
    """In-place initialise an ``nn.Embedding`` from z-scored physics vectors.

    Two modes:
      * MULTI-ATTRIBUTE (preferred): pass ``phys_z`` of shape (M, K). The first
        min(K, d) embedding columns are seeded with the z-scored attributes; the
        rest (if d > K) stay at random init.
      * LEGACY 2-attribute: pass ``rho_z`` and ``mu_z`` (1-D, length M); columns
        0,1 are seeded with (rho, mu). Kept for backward compatibility.

    This is the V2 initialisation hook; ``LearnableMaterialEmbedding`` calls it
    automatically when ``init_from_physics=True``.

    Args:
        embedding: an ``nn.Embedding`` of shape (M, d).
        rho_z, mu_z: legacy 1-D z-scored physics, length M.
        scale: optional multiplier on the injected physics columns.
        phys_z: (M, K) z-scored multi-attribute physics matrix (takes priority).
    """
    if not _HAS_TORCH:  # pragma: no cover
        raise RuntimeError("physics_init requires torch, which is not installed.")
    M, d = embedding.weight.shape
    if phys_z is not None:
        P = torch.as_tensor(phys_z, dtype=embedding.weight.dtype)
        if P.ndim != 2:
            raise ValueError("phys_z must be 2-D (M, K).")
        if P.shape[0] != M:
            raise ValueError(f"phys_z rows {P.shape[0]} != num_materials {M}.")
        k = min(P.shape[1], d)
        P = P.to(embedding.weight.device)
        with torch.no_grad():
            embedding.weight[:, :k] = scale * P[:, :k]
        return
    rho = torch.as_tensor(rho_z, dtype=embedding.weight.dtype)
    mu = torch.as_tensor(mu_z, dtype=embedding.weight.dtype)
    if rho.ndim != 1 or mu.ndim != 1 or rho.shape[0] != mu.shape[0]:
        raise ValueError("rho_z and mu_z must be 1-D and the same length (M).")
    if rho.shape[0] != M:
        raise ValueError(f"physics vectors length {rho.shape[0]} != num_materials {M}.")
    if d < 2:
        raise ValueError(f"embedding dim must be >= 2 to inject (rho, mu); got d={d}.")
    with torch.no_grad():
        embedding.weight[:, 0] = scale * rho
        embedding.weight[:, 1] = scale * mu


def _pairwise_l2(rows):
    """Full (M, M) pairwise L2 distance matrix of embedding rows (M, d)."""
    return torch.cdist(rows, rows, p=2.0)


def _normalize_dist(dmat, eps: float = 1e-8):
    """Scale a distance matrix to unit RMS over its off-diagonal entries.

    Normalising both d_emb and d_phys to a comparable scale before the MSE keeps
    lambda interpretable and prevents the loss from merely matching magnitudes.
    """
    M = dmat.shape[0]
    if M < 2:
        return dmat
    off = ~torch.eye(M, dtype=torch.bool, device=dmat.device)
    vals = dmat[off]
    rms = torch.sqrt(torch.mean(vals * vals) + eps)
    return dmat / (rms + eps)


# =============================================================================
# Module definitions (only when torch is available)
# =============================================================================
if _HAS_TORCH:

    class OneHotMaterial(nn.Module):
        """V0: deterministic one-hot encoding of the argmax material.

        No learnable parameters. Accepts a LongTensor of material indices and
        returns one-hot rows. This is the simplest material channel; it is a
        sanity baseline (and overlaps in spirit with the V-cat control when the
        material is a near-deterministic function of category).

        Args:
            num_materials: M, the size of the canonical material vocabulary
                (19 for this codebase; see MaterialResolver.materials).

        forward(material_idx: LongTensor[B]) -> FloatTensor[B, M]
        """

        def __init__(self, num_materials: int):
            super().__init__()
            self.num_materials = int(num_materials)
            # Expose a stable output dim attribute for the downstream head.
            self.out_dim = self.num_materials

        def forward(self, material_idx):
            if material_idx.dtype not in (torch.int64, torch.int32, torch.long):
                material_idx = material_idx.long()
            return F.one_hot(material_idx, num_classes=self.num_materials).float()

        def extra_repr(self) -> str:
            return f"num_materials={self.num_materials}"

    class LearnableMaterialEmbedding(nn.Module):
        """V1 / V2: a learnable ``nn.Embedding`` over the material vocabulary.

        V1 = random init (default). V2 = physics init: pass
        ``init_from_physics=True`` together with ``rho_z`` and ``mu_z`` so the
        first two embedding columns are seeded with the z-scored (rho, mu) of
        each material via :func:`physics_init`.

        Args:
            num_materials: M.
            embed_dim: d, the embedding dimension (>= 2 if init_from_physics).
            init_from_physics: if True, seed columns 0,1 from (rho_z, mu_z).
            rho_z, mu_z: required iff init_from_physics; 1-D, length M.

        forward(material_idx: LongTensor[B]) -> FloatTensor[B, d]
        """

        def __init__(
            self,
            num_materials: int,
            embed_dim: int = 8,
            init_from_physics: bool = False,
            rho_z=None,
            mu_z=None,
            phys_z=None,
        ):
            super().__init__()
            self.num_materials = int(num_materials)
            self.embed_dim = int(embed_dim)
            self.out_dim = self.embed_dim
            self.embedding = nn.Embedding(self.num_materials, self.embed_dim)
            self.init_from_physics = bool(init_from_physics)
            if self.init_from_physics:
                if phys_z is not None:
                    physics_init(self.embedding, phys_z=phys_z)
                elif rho_z is not None and mu_z is not None:
                    physics_init(self.embedding, rho_z, mu_z)
                else:
                    raise ValueError(
                        "init_from_physics=True (V2) requires phys_z (M,K) or (rho_z, mu_z)."
                    )

        def forward(self, material_idx):
            if material_idx.dtype not in (torch.int64, torch.int32, torch.long):
                material_idx = material_idx.long()
            return self.embedding(material_idx)

        def material_embedding_rows(self):
            """Return the full (M, d) weight matrix (for the V3 DensityAwareLoss)."""
            return self.embedding.weight

        def extra_repr(self) -> str:
            return (
                f"num_materials={self.num_materials}, embed_dim={self.embed_dim}, "
                f"init_from_physics={self.init_from_physics}"
            )

    class PhysicsConditionedEmbedding(nn.Module):
        """V4: hypernetwork that GENERATES each material row from its physics.

        E(material c) = g_theta([rho_z_c, mu_z_c]) where g_theta is a tiny MLP
        (2 -> hidden -> d). The forward accepts EITHER:
          * a LongTensor[B] of material indices (hard / argmax), or
          * a FloatTensor[B, M] soft distribution over the M materials
            (e.g. the per-category material prior),
        and returns FloatTensor[B, d] as the distribution-weighted sum of
        g_theta over all materials:  E(obj) = sum_c p_c * g_theta([rho_z_c, mu_z_c]).

        Because the channel carries ONLY physics, an UNSEEN material at LOMO test
        time is genuinely zero-shot: register its (rho_z, mu_z) and g_theta emits
        a valid row with no untrained/dead parameter. Use
        :meth:`embedding_for_physics` for an ad-hoc held-out material.

        Args:
            num_materials: M (size of the registered physics table).
            rho_z, mu_z: 1-D, length M; z-scored physics for each material.
            embed_dim: output d.
            hidden_dim: hidden width of g_theta.

        forward(material_input) -> FloatTensor[B, d]
        """

        def __init__(
            self,
            num_materials: int,
            rho_z=None,
            mu_z=None,
            embed_dim: int = 8,
            hidden_dim: int = 16,
            phys_z=None,
        ):
            super().__init__()
            self.num_materials = int(num_materials)
            self.embed_dim = int(embed_dim)
            self.hidden_dim = int(hidden_dim)
            self.out_dim = self.embed_dim

            if phys_z is not None:
                physics = torch.as_tensor(phys_z, dtype=torch.float32)
                if physics.ndim != 2 or physics.shape[0] != self.num_materials:
                    raise ValueError("phys_z must be (num_materials, K).")
            else:
                rho = torch.as_tensor(rho_z, dtype=torch.float32).view(-1)
                mu = torch.as_tensor(mu_z, dtype=torch.float32).view(-1)
                if rho.shape[0] != self.num_materials or mu.shape[0] != self.num_materials:
                    raise ValueError("rho_z / mu_z length must equal num_materials.")
                physics = torch.stack([rho, mu], dim=1)  # (M, 2)
            self.phys_dim = int(physics.shape[1])
            # (M, K) physics register; a buffer so it moves with .to(device) and
            # is saved in the state_dict, but is NOT a learnable parameter.
            self.register_buffer("physics_table", physics)

            # g_theta: K -> hidden -> d
            self.g_theta = nn.Sequential(
                nn.Linear(self.phys_dim, self.hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(self.hidden_dim, self.embed_dim),
            )

        def all_rows(self):
            """Generate the full (M, d) embedding table from the physics register."""
            return self.g_theta(self.physics_table)

        def embedding_for_physics(self, rho_z=None, mu_z=None, phys_z=None):
            """Zero-shot row(s) for arbitrary physics of held-out material(s).

            MULTI-ATTRIBUTE: pass ``phys_z`` of shape (k, K). LEGACY: pass
            (rho_z, mu_z) scalars or 1-D sequences. Returns (k, d).
            """
            if phys_z is not None:
                phys = torch.as_tensor(phys_z, dtype=torch.float32)
                if phys.ndim == 1:
                    phys = phys.view(1, -1)
            else:
                rho = torch.as_tensor(rho_z, dtype=torch.float32).view(-1)
                mu = torch.as_tensor(mu_z, dtype=torch.float32).view(-1)
                phys = torch.stack([rho, mu], dim=1)
            return self.g_theta(phys.to(self.physics_table.device))

        def material_embedding_rows(self):
            """Generated (M, d) rows (exposed for diagnostics / alignment checks)."""
            return self.all_rows()

        def forward(self, material_input):
            rows = self.all_rows()  # (M, d)
            if material_input.dtype in (torch.int64, torch.int32, torch.long):
                # Hard index path.
                return rows[material_input.long()]
            # Soft-distribution path: (B, M) @ (M, d) -> (B, d).
            dist = material_input.to(rows.dtype)
            if dist.ndim != 2 or dist.shape[1] != self.num_materials:
                raise ValueError(
                    f"soft distribution must be [B, {self.num_materials}]; "
                    f"got {tuple(dist.shape)}."
                )
            return dist @ rows

        def extra_repr(self) -> str:
            return (
                f"num_materials={self.num_materials}, embed_dim={self.embed_dim}, "
                f"hidden_dim={self.hidden_dim}"
            )

    class DensityAwareLoss(nn.Module):
        """V3: BCEWithLogits + lambda * MSE(normalized d_emb, normalized d_phys).

        The regulariser pulls the geometry of the learned material embedding
        toward the physics geometry: the pairwise L2 distances between embedding
        rows are matched (after RMS normalisation) to the pairwise distances in
        the 2D z-scored (rho, mu) space (d_phys, from MaterialResolver.d_phys_matrix).

        Note (novelty honesty): this distance-matching term is equivalent to
        metric-MDS stress / Relational-Knowledge-Distillation distance-wise loss
        / retrofitting; we frame it as a domain transfer, with V4 as the cleaner
        variant.

        Args:
            lambda_reg: weight of the distance-matching term.
            pos_weight: optional BCE positive-class weight (class imbalance).

        forward(bce_logits[B], targets[B], emb_rows[M, d], d_phys[M, M]) -> scalar loss
        """

        def __init__(self, lambda_reg: float = 1.0, pos_weight=None):
            super().__init__()
            self.lambda_reg = float(lambda_reg)
            if pos_weight is not None:
                pos_weight = torch.as_tensor(pos_weight, dtype=torch.float32)
            self.register_buffer(
                "pos_weight", pos_weight if pos_weight is not None else None
            )

        def forward(self, bce_logits, targets, emb_rows, d_phys):
            logits = bce_logits.view(-1)
            tgt = targets.view(-1).to(logits.dtype)
            bce = F.binary_cross_entropy_with_logits(
                logits, tgt, pos_weight=self.pos_weight
            )

            if self.lambda_reg == 0.0 or emb_rows is None or d_phys is None:
                reg = logits.new_zeros(())
            else:
                d_emb = _pairwise_l2(emb_rows)  # (M, M)
                d_phys_t = torch.as_tensor(
                    d_phys, dtype=d_emb.dtype, device=d_emb.device
                )
                d_emb_n = _normalize_dist(d_emb)
                d_phys_n = _normalize_dist(d_phys_t)
                # Match only off-diagonal pairs (diagonal is trivially 0).
                M = d_emb_n.shape[0]
                off = ~torch.eye(M, dtype=torch.bool, device=d_emb_n.device)
                reg = F.mse_loss(d_emb_n[off], d_phys_n[off])

            total = bce + self.lambda_reg * reg
            # Return total; expose components for logging via attributes.
            self.last_bce = float(bce.detach())
            self.last_reg = float(reg.detach())
            return total

        def extra_repr(self) -> str:
            return f"lambda_reg={self.lambda_reg}"

else:  # pragma: no cover - torch absent: provide informative stubs

    class _TorchMissing:
        """Placeholder raised-on-use stand-in when torch is not installed."""

        _name = "material-embedding module"

        def __init__(self, *_, **__):
            raise RuntimeError(
                f"{type(self).__name__} requires PyTorch, which is not installed "
                f"in this environment ({_TORCH_IMPORT_ERROR}). Install torch to use "
                f"the material-branch variants V0..V4 and the density-aware loss."
            )

    class OneHotMaterial(_TorchMissing):  # type: ignore[no-redef]
        pass

    class LearnableMaterialEmbedding(_TorchMissing):  # type: ignore[no-redef]
        pass

    class PhysicsConditionedEmbedding(_TorchMissing):  # type: ignore[no-redef]
        pass

    class DensityAwareLoss(_TorchMissing):  # type: ignore[no-redef]
        pass


# =============================================================================
# __main__ smoke test
# =============================================================================
def _smoke_test() -> int:
    if not _HAS_TORCH:
        print(
            "[material_embedding] torch NOT installed -> skipping smoke test "
            f"(reason: {_TORCH_IMPORT_ERROR}). Module imports cleanly; exiting 0."
        )
        return 0

    torch.manual_seed(0)

    M = 19          # 19 canonical materials (see MaterialResolver.materials)
    d = 8           # embedding dim
    B = 32          # batch
    # Synthetic z-scored physics table (real values come from densities.csv).
    rho_z = torch.randn(M)
    mu_z = torch.randn(M)

    idx = torch.randint(0, M, (B,))
    targets = torch.randint(0, 2, (B,)).float()
    # A fake downstream-head logit per sample, to exercise DensityAwareLoss.
    logits = torch.randn(B)

    # V0
    v0 = OneHotMaterial(num_materials=M)
    e0 = v0(idx)
    assert e0.shape == (B, M), e0.shape

    # V1 (random init)
    v1 = LearnableMaterialEmbedding(num_materials=M, embed_dim=d)
    e1 = v1(idx)
    assert e1.shape == (B, d), e1.shape

    # V2 (physics init)
    v2 = LearnableMaterialEmbedding(
        num_materials=M, embed_dim=d, init_from_physics=True, rho_z=rho_z, mu_z=mu_z
    )
    e2 = v2(idx)
    assert e2.shape == (B, d), e2.shape
    col0_ok = torch.allclose(v2.embedding.weight[:, 0], rho_z)
    col1_ok = torch.allclose(v2.embedding.weight[:, 1], mu_z)

    # V4 (physics-conditioned hypernetwork) — hard index + soft distribution
    v4 = PhysicsConditionedEmbedding(
        num_materials=M, rho_z=rho_z, mu_z=mu_z, embed_dim=d, hidden_dim=16
    )
    e4_idx = v4(idx)
    soft = torch.softmax(torch.randn(B, M), dim=1)
    e4_soft = v4(soft)
    assert e4_idx.shape == (B, d) and e4_soft.shape == (B, d)
    # Zero-shot row for a brand-new held-out material from its (rho, mu).
    zshot = v4.embedding_for_physics(0.5, -0.3)
    assert zshot.shape == (1, d), zshot.shape

    # V3 (density-aware composite loss) on the V2 rows.
    d_phys = torch.cdist(
        torch.stack([rho_z, mu_z], dim=1), torch.stack([rho_z, mu_z], dim=1), p=2.0
    )
    loss_fn = DensityAwareLoss(lambda_reg=0.5)
    loss_v3 = loss_fn(logits, targets, v2.material_embedding_rows(), d_phys)
    # Also exercise it on V4-generated rows.
    loss_v3_v4 = loss_fn(logits, targets, v4.material_embedding_rows(), d_phys)
    # Backward pass to prove the graph is differentiable through g_theta.
    loss_v3_v4.backward()

    print("[material_embedding] SMOKE TEST OK")
    print(f"  V0 OneHotMaterial         out {tuple(e0.shape)}")
    print(f"  V1 LearnableEmbedding     out {tuple(e1.shape)}")
    print(
        f"  V2 PhysicsInitEmbedding   out {tuple(e2.shape)}  "
        f"(rho col matches={col0_ok}, mu col matches={col1_ok})"
    )
    print(
        f"  V4 PhysicsConditioned     idx {tuple(e4_idx.shape)} "
        f"soft {tuple(e4_soft.shape)} zeroshot {tuple(zshot.shape)}"
    )
    print(
        f"  V3 DensityAwareLoss(V2)   loss={float(loss_v3.detach()):.4f} "
        f"(bce={loss_fn.last_bce:.4f}, reg={loss_fn.last_reg:.4f})"
    )
    print(
        f"  V3 DensityAwareLoss(V4)   loss={float(loss_v3_v4.detach()):.4f} "
        f"(grad flows through g_theta = OK)"
    )
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(_smoke_test())
