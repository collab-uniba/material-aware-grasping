"""A3 hybrid grasp-success network (Michele, "la rete strana" = novel branch).

Owner map for this codebase:
    - Antonio  -> foundation models (src/models/foundation/*: A1 tabular, A2 PointNet)
    - Michele  -> novel models     (src/models/novel/*: A3 hybrid + material branch V0..V4)
    - Shared   -> data + eval       (src/data/*, src/eval/*)

This module implements ``HybridGraspNet``, the 3-branch architecture for the
algorithmic contribution:

    PointNet(geom)  +  tabular-MLP  +  MATERIAL branch   -> late concat -> head -> logit

The material branch is swappable via ``material_variant``:
    V0   one-hot material (argmax)                          [control / baseline]
    V1   learnable nn.Embedding, random init                [baseline]
    V2   learnable nn.Embedding, physics init from (rho,mu) [baseline]
    V3   like V2 + DENSITY-AWARE COMPOSITE LOSS at train    [original novelty]
         (the loss lives in DensityAwareLoss; this net only exposes the
          embedding rows via ``material_embedding_rows()`` so the loss can
          regularize them toward the physics distance matrix)
    V4   PHYSICS-CONDITIONED EMBEDDING (the strongest variant): a tiny
         hypernetwork g_theta([rho_hat, mu_hat]) generates the material vector,
         applied over the SOFT per-category material distribution -> genuinely
         zero-shot for leave-one-material-out.
    Vraw CONTROL: feed (rho,mu) as two raw scalars into the tabular branch,
         NO material embedding.
    Vcat CONTROL: a learnable CATEGORY embedding instead of a material one.

Honest framing (see internal notes): ACRONYM trained with CONSTANT density
(150 kg/m3) and friction (1.0), and ShapeNetSem material is a per-category
distribution, so this is an EMPIRICAL study of when a physics prior helps,
not a causal claim. The mandatory controls Vraw / Vcat make the claim
falsifiable: V2/V3/V4 must beat BOTH to claim "material helps".

Heavy imports (torch) are guarded so the file always compiles and the
__main__ smoke test exits 0 with a clear message when torch is absent.
The sibling modules ``foundation.pointnet`` and ``novel.material_embedding``
are imported lazily with light local fallbacks so this file is usable while
they are still being written (the team works in parallel).
"""

from __future__ import annotations

from typing import Optional, Sequence

# Canonical material set order MUST match MaterialResolver.materials.
# Kept here only as a default so the net is constructible standalone; in real
# runs pass n_materials explicitly from the resolver.
_DEFAULT_MATERIALS: tuple[str, ...] = (
    "Brick", "Cardboard", "Carpet", "Ceramic", "Concrete", "Fabric",
    "Foliage", "Food", "Fur", "Glass", "Granite", "Leather", "Metal",
    "Paper", "Plastic", "Rubber", "Stone", "Wallpaper", "Wood",
)

# Set of variants that own a per-material embedding regularizable by V3 loss.
_EMBEDDING_VARIANTS = frozenset({"V1", "V2", "V3"})
_ALL_VARIANTS = frozenset(
    {"V0", "V1", "V2", "V3", "V4", "Vraw", "Vcat"}
)

# --------------------------------------------------------------------------- #
# torch guard
# --------------------------------------------------------------------------- #
try:  # pragma: no cover - exercised by env, not unit-tested
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _HAS_TORCH = True
except Exception:  # noqa: BLE001 - any import failure means "no torch"
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _HAS_TORCH = False

    class _NNStub:
        """Minimal stand-in so ``class X(nn.Module)`` parses without torch."""

        class Module:  # noqa: D401 - trivial base
            def __init__(self, *a, **k):
                raise ImportError(
                    "PyTorch is required to instantiate HybridGraspNet. "
                    "Install torch to use the novel A3 model."
                )

    nn = _NNStub()  # type: ignore[assignment]


# --------------------------------------------------------------------------- #
# Lazy / fallback access to sibling modules (parallel-development friendly)
# --------------------------------------------------------------------------- #
def _get_pointnet_encoder_cls():
    """Return foundation.PointNetEncoder, or a small local fallback.

    Antonio owns ``src/models/foundation/pointnet.py``. While it is being
    written we fall back to a minimal shared-MLP + maxpool encoder so the
    hybrid net is testable in isolation. The fallback intentionally matches
    the contracted role (point cloud (B,N,3) -> embedding (B, emb_dim)).
    """
    try:
        from src.models.foundation.pointnet import PointNetEncoder  # type: ignore
        return PointNetEncoder
    except Exception:
        try:
            from ..foundation.pointnet import PointNetEncoder  # type: ignore
            return PointNetEncoder
        except Exception:
            return _FallbackPointNetEncoder


def _get_material_modules():
    """Return (LearnableMaterialEmbedding, PhysicsConditionedEmbedding) classes.

    Michele owns ``src/models/novel/material_embedding.py``. If absent, use
    local fallbacks with the same forward contract so the variants run.
    """
    learnable = None
    phys = None
    try:
        from src.models.novel.material_embedding import (  # type: ignore
            LearnableMaterialEmbedding as learnable,
            PhysicsConditionedEmbedding as phys,
        )
    except Exception:
        try:
            from .material_embedding import (  # type: ignore
                LearnableMaterialEmbedding as learnable,
                PhysicsConditionedEmbedding as phys,
            )
        except Exception:
            learnable = _FallbackLearnableMaterialEmbedding
            phys = _FallbackPhysicsConditionedEmbedding
    return learnable, phys


# The fallbacks below are only defined when torch is present (they subclass
# nn.Module). They are tiny re-implementations of the contracted behavior so
# the hybrid net can run before the sibling files land.
if _HAS_TORCH:

    class _FallbackPointNetEncoder(nn.Module):
        """Vanilla PointNet encoder: shared MLP per point + global maxpool."""

        def __init__(self, in_dim: int = 3, emb_dim: int = 256):
            super().__init__()
            self.emb_dim = emb_dim
            self.mlp = nn.Sequential(
                nn.Linear(in_dim, 64), nn.ReLU(inplace=True),
                nn.Linear(64, 128), nn.ReLU(inplace=True),
                nn.Linear(128, emb_dim),
            )

        def forward(self, points):  # points: (B, N, in_dim)
            x = self.mlp(points)          # (B, N, emb_dim)
            x, _ = torch.max(x, dim=1)    # (B, emb_dim) global feature
            return x

    class _FallbackLearnableMaterialEmbedding(nn.Module):
        """V1/V2 fallback: nn.Embedding over the material index."""

        def __init__(
            self,
            n_materials: int,
            emb_dim: int = 16,
            init_from_physics: bool = False,
            rho_z: Optional[Sequence[float]] = None,
            mu_z: Optional[Sequence[float]] = None,
        ):
            super().__init__()
            self.emb = nn.Embedding(n_materials, emb_dim)
            if init_from_physics and rho_z is not None and mu_z is not None:
                # crude physics init: write (rho_z, mu_z) into first 2 dims.
                with torch.no_grad():
                    w = self.emb.weight
                    m = min(len(rho_z), w.shape[0])
                    rho = torch.as_tensor(rho_z[:m], dtype=w.dtype)
                    mu = torch.as_tensor(mu_z[:m], dtype=w.dtype)
                    if w.shape[1] >= 2:
                        w[:m, 0] = rho
                        w[:m, 1] = mu

        @property
        def output_dim(self) -> int:
            return self.emb.embedding_dim

        def forward(self, material_idx):  # (B,) long -> (B, emb_dim)
            return self.emb(material_idx)

        def rows(self):
            return self.emb.weight

    class _FallbackPhysicsConditionedEmbedding(nn.Module):
        """V4 fallback hypernetwork g_theta([rho_hat, mu_hat]) -> emb.

        Accepts either a soft per-material distribution (B, M) mixed against the
        registered (rho,mu) table, or hard material indices (B,).
        """

        def __init__(
            self,
            phys_table: "torch.Tensor",  # (M, 2) z-scored (rho, mu)
            emb_dim: int = 16,
            hidden: int = 32,
        ):
            super().__init__()
            self.register_buffer("phys_table", phys_table.float())
            self._out = emb_dim
            self.g = nn.Sequential(
                nn.Linear(2, hidden), nn.ReLU(inplace=True),
                nn.Linear(hidden, emb_dim),
            )

        @property
        def output_dim(self) -> int:
            return self._out

        def forward(self, material_input):
            # all-material vectors generated from physics
            all_emb = self.g(self.phys_table)  # (M, emb_dim)
            if material_input.dim() == 2:
                # soft distribution (B, M) -> weighted sum over materials
                return material_input.float() @ all_emb
            # hard index (B,)
            return all_emb[material_input.long()]

        def rows(self):
            return self.g(self.phys_table)


# --------------------------------------------------------------------------- #
# The hybrid net
# --------------------------------------------------------------------------- #
class HybridGraspNet(nn.Module):
    """3-branch hybrid grasp-success classifier (A3).

    forward(points, tab_feats, material_input) -> logit  (B, 1) raw logit.

    Args
    ----
    material_variant : one of {V0,V1,V2,V3,V4,Vraw,Vcat}.
    n_materials      : size of the canonical material set (default 19).
    n_categories     : needed only for the Vcat control (category embedding).
    tab_dim          : dimensionality of the handcrafted tabular feature vector
                       (pose feats + gripper width + shape feats). For Vraw the
                       two raw (rho,mu) scalars are concatenated, so the tabular
                       MLP input becomes tab_dim + 2.
    point_emb_dim    : output dim of the PointNet encoder.
    mat_emb_dim      : dim of the material vector (V0..V4).
    phys_table       : (n_materials, 2) z-scored (rho,mu); REQUIRED for V2/V4,
                       used for physics init (V2) and the hypernetwork (V4).
    hidden           : width of the classifier head hidden layer.

    Material-input contract by variant (what to pass as ``material_input``):
        V0      : long (B,) argmax material index  -> internally one-hot
        V1/V2/V3: long (B,) material index
        V4      : either soft distribution float (B, n_materials) [preferred,
                  uses p(c|category)] or hard long (B,)
        Vraw    : float (B, 2) the raw (rho_bar, mu_bar) pair
        Vcat    : long (B,) category index
    """

    def __init__(
        self,
        material_variant: str = "V2",
        n_materials: int = len(_DEFAULT_MATERIALS),
        n_categories: int = 91,
        tab_dim: int = 32,
        point_emb_dim: int = 256,
        mat_emb_dim: int = 16,
        phys_table=None,
        hidden: int = 128,
        point_in_dim: int = 3,
    ):
        if not _HAS_TORCH:
            raise ImportError(
                "PyTorch is required to instantiate HybridGraspNet."
            )
        super().__init__()

        if material_variant not in _ALL_VARIANTS:
            raise ValueError(
                f"material_variant must be one of {sorted(_ALL_VARIANTS)}, "
                f"got {material_variant!r}"
            )
        self.material_variant = material_variant
        self.n_materials = n_materials
        self.mat_emb_dim = mat_emb_dim

        # ---- geometry branch (reuse Antonio's PointNetEncoder) ------------ #
        # Antonio's PointNetEncoder uses `in_channels`; the local fallback uses
        # `in_dim`. Try the contracted signature first, then the fallback's,
        # then a last-ditch positional call.
        EncoderCls = _get_pointnet_encoder_cls()
        try:
            self.point_encoder = EncoderCls(
                in_channels=point_in_dim, emb_dim=point_emb_dim
            )
        except TypeError:
            try:
                self.point_encoder = EncoderCls(
                    in_dim=point_in_dim, emb_dim=point_emb_dim
                )
            except TypeError:
                self.point_encoder = EncoderCls(point_emb_dim)  # type: ignore[call-arg]
        self.point_emb_dim = point_emb_dim

        # ---- material branch ---------------------------------------------- #
        Learnable, Physics = _get_material_modules()
        self.material_module = None  # set for V1/V2/V3/V4
        mat_out_dim = 0

        # physics z-scored table -> tensor (M, K) for init / hypernetwork.
        # K = number of physics attributes (2 = legacy rho,mu; 4 = rho,mu,e,H resim).
        self._phys_table = None
        if phys_table is not None:
            self._phys_table = torch.as_tensor(phys_table, dtype=torch.float32)
        self._phys_K = int(self._phys_table.shape[1]) if self._phys_table is not None else 2

        if material_variant == "V0":
            # one-hot of the argmax material; no learnable embedding.
            mat_out_dim = n_materials

        elif material_variant in _EMBEDDING_VARIANTS:  # V1, V2, V3
            init_phys = material_variant in {"V2", "V3"}
            # Multi-attribute physics (M, K): pass the WHOLE table as phys_z so V2
            # is seeded from ALL K attributes (resim: rho,mu,e,H). Keep rho_z/mu_z
            # for the legacy fallback signature.
            phys_z = self._phys_table if (init_phys and self._phys_table is not None) else None
            rho_z = mu_z = None
            if init_phys and self._phys_table is not None and self._phys_table.shape[1] >= 2:
                rho_z = self._phys_table[:, 0].tolist()
                mu_z = self._phys_table[:, 1].tolist()
            # Contracted material_embedding.LearnableMaterialEmbedding accepts
            # phys_z=(M,K); the local fallback uses (n_materials, emb_dim, rho_z, mu_z).
            try:
                self.material_module = Learnable(
                    num_materials=n_materials,
                    embed_dim=mat_emb_dim,
                    init_from_physics=init_phys,
                    phys_z=phys_z,
                )
            except TypeError:
                try:
                    self.material_module = Learnable(
                        n_materials=n_materials,
                        emb_dim=mat_emb_dim,
                        init_from_physics=init_phys,
                        rho_z=rho_z,
                        mu_z=mu_z,
                    )
                except TypeError:
                    self.material_module = Learnable(n_materials, mat_emb_dim)
            mat_out_dim = mat_emb_dim

        elif material_variant == "V4":
            if self._phys_table is None:
                # construct a zero physics table so the net is still buildable;
                # real runs MUST pass phys_table from the resolver.
                self._phys_table = torch.zeros(n_materials, self._phys_K)
            # Contracted PhysicsConditionedEmbedding accepts phys_z=(M,K) so the
            # hypernetwork g_theta is conditioned on ALL K attributes (resim 4).
            try:
                self.material_module = Physics(
                    num_materials=n_materials,
                    phys_z=self._phys_table,
                    embed_dim=mat_emb_dim,
                )
            except TypeError:
                try:
                    self.material_module = Physics(
                        phys_table=self._phys_table,
                        emb_dim=mat_emb_dim,
                    )
                except TypeError:
                    self.material_module = Physics(self._phys_table, mat_emb_dim)
            mat_out_dim = mat_emb_dim

        elif material_variant == "Vcat":
            self.category_embedding = nn.Embedding(n_categories, mat_emb_dim)
            mat_out_dim = mat_emb_dim

        elif material_variant == "Vraw":
            # raw (rho,mu) folded into the tabular branch; no material vector.
            mat_out_dim = 0

        # ---- tabular branch ------------------------------------------------ #
        tab_in = tab_dim + (self._phys_K if material_variant == "Vraw" else 0)
        self.tab_in = tab_in
        self.tab_mlp = nn.Sequential(
            nn.Linear(tab_in, 64), nn.ReLU(inplace=True),
            nn.Linear(64, 64), nn.ReLU(inplace=True),
        )
        tab_out_dim = 64

        # ---- classifier head (late concat) -------------------------------- #
        fused = point_emb_dim + tab_out_dim + mat_out_dim
        self.head = nn.Sequential(
            nn.Linear(fused, hidden), nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden, 1),
        )

    # ------------------------------------------------------------------ #
    def _material_features(self, material_input):
        """Return the material-branch feature tensor (B, mat_out_dim) or None."""
        v = self.material_variant
        if v == "V0":
            idx = material_input.long().view(-1)
            return F.one_hot(idx, num_classes=self.n_materials).float()
        if v in _EMBEDDING_VARIANTS:  # V1/V2/V3
            return self.material_module(material_input.long().view(-1))
        if v == "V4":
            return self.material_module(material_input)
        if v == "Vcat":
            return self.category_embedding(material_input.long().view(-1))
        # Vraw: handled inside the tabular branch, no separate features.
        return None

    def forward(self, points, tab_feats, material_input):
        """points: (B,N,3); tab_feats: (B, tab_dim); material_input per variant.

        Returns a raw logit of shape (B, 1) (apply BCEWithLogitsLoss / sigmoid).
        """
        point_emb = self.point_encoder(points)  # (B, point_emb_dim)

        if self.material_variant == "Vraw":
            # material_input is the (B,2) raw (rho,mu); concat into tabular.
            tab_in = torch.cat([tab_feats, material_input.float()], dim=-1)
            tab_emb = self.tab_mlp(tab_in)
            mat_feats = None
        else:
            tab_emb = self.tab_mlp(tab_feats)
            mat_feats = self._material_features(material_input)

        parts = [point_emb, tab_emb]
        if mat_feats is not None:
            parts.append(mat_feats)
        fused = torch.cat(parts, dim=-1)
        return self.head(fused)  # (B, 1) logit

    # ------------------------------------------------------------------ #
    def material_embedding_rows(self):
        """Per-material embedding rows (M, mat_emb_dim) for DensityAwareLoss (V3).

        Returns ``None`` for variants without a regularizable per-material
        table (V0 one-hot, Vraw, Vcat). For V4 the rows are generated by the
        hypernetwork from the physics table.
        """
        mm = self.material_module
        if mm is None:
            return None
        # Contracted classes (material_embedding.py) expose material_embedding_rows():
        # LearnableMaterialEmbedding returns the (M, d) embedding weight; the V4
        # PhysicsConditionedEmbedding regenerates the (M, d) rows from g_theta.
        if hasattr(mm, "material_embedding_rows"):
            return mm.material_embedding_rows()
        # V4 contracted accessor for generated rows.
        if hasattr(mm, "all_rows"):
            return mm.all_rows()
        # Local fallbacks expose .rows().
        if hasattr(mm, "rows"):
            return mm.rows()
        # Last resort: a raw nn.Embedding exposed as .embedding or .emb.
        for attr in ("embedding", "emb"):
            sub = getattr(mm, attr, None)
            if sub is not None and hasattr(sub, "weight"):
                return sub.weight
        return None


# --------------------------------------------------------------------------- #
# smoke test
# --------------------------------------------------------------------------- #
def _smoke_test() -> int:
    if not _HAS_TORCH:
        print("[hybrid] torch not installed -> skipping forward smoke test. "
              "File compiles; install torch to run HybridGraspNet.")
        return 0

    torch.manual_seed(0)
    B, N, M = 4, 256, len(_DEFAULT_MATERIALS)
    tab_dim = 32
    points = torch.randn(B, N, 3)
    tab = torch.randn(B, tab_dim)
    # fake z-scored physics table (M, 2)
    phys = torch.randn(M, 2)

    # V2: physics-init embedding
    net2 = HybridGraspNet("V2", n_materials=M, tab_dim=tab_dim, phys_table=phys)
    mat_idx = torch.randint(0, M, (B,))
    out2 = net2(points, tab, mat_idx)
    rows2 = net2.material_embedding_rows()
    assert out2.shape == (B, 1), out2.shape
    assert rows2 is not None and rows2.shape[0] == M

    # V4: physics-conditioned hypernetwork over a soft distribution
    net4 = HybridGraspNet("V4", n_materials=M, tab_dim=tab_dim, phys_table=phys)
    soft = torch.softmax(torch.randn(B, M), dim=-1)
    out4 = net4(points, tab, soft)
    assert out4.shape == (B, 1), out4.shape

    # Vraw control: raw (rho,mu) concatenated into the tabular branch
    netr = HybridGraspNet("Vraw", n_materials=M, tab_dim=tab_dim)
    raw = torch.randn(B, 2)
    outr = netr(points, tab, raw)
    assert outr.shape == (B, 1), outr.shape
    assert netr.material_embedding_rows() is None

    # backward pass sanity on V2
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        out2, torch.randint(0, 2, (B, 1)).float()
    )
    loss.backward()

    print(f"[hybrid] OK: V2 out {tuple(out2.shape)}, V4 out {tuple(out4.shape)}, "
          f"Vraw out {tuple(outr.shape)}, rows {tuple(rows2.shape)}, "
          f"loss={loss.item():.4f}")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(_smoke_test())
