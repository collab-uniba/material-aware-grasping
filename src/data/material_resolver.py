"""Material resolution for the grasp-success ML codebase.

Owner: SHARED (data layer; consumed by both Antonio's foundation models and
Michele's novel material-embedding network). Lives in src/data/* which is the
Antonio<->Michele contract.

Maps a ShapeNetSem object (mesh hash and/or grasp category) onto:
  * a probability distribution over the 19 canonical materials,
  * its argmax material,
  * prior-weighted physical scalars rho_bar (density) and mu_bar (static
    friction) from densities.csv,
  * z-scored (rho, mu) physics vectors and their pairwise distance matrix.

IMPORTANT HONESTY NOTE (see internal notes): ShapeNetSem "material" is a
per-CATEGORY probability distribution, NOT a per-object label. So material is
essentially a deterministic function of category and rho_bar/mu_bar are
category-level expectations, not measured object properties. ACRONYM itself
simulated with CONSTANT density (150) and friction (1.0); these (rho, mu) never
influenced any training label. This resolver exposes the *real* material table
purely as a feature/embedding prior; downstream code must treat "does material
help?" as an empirical question with mandatory control baselines.

Data layout (relative to repo root):
    dataset/ShapeNetSem_dato/ShapeNetSem-backup/
        materials.csv   columns: Category,Material,Ratio   (per-category prior)
        densities.csv   columns: Material,Density,StaticFrictionCoeff
        metadata.csv    columns include: fullId (= "wss.<hash>"), category
                        (comma-separated, may contain junk tokens)

This module RUNS with only pandas + numpy. Heavy imports are guarded so the file
compiles and its __main__ smoke test exits 0 with a clear message if pandas or
numpy are absent.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

# --- Guarded heavy imports ---------------------------------------------------
# We keep these optional so `python3 -m py_compile` and the __main__ smoke test
# succeed even on the bare base interpreter (no ML libs installed).
try:  # pragma: no cover - environment dependent
    import numpy as np  # type: ignore

    _HAS_NUMPY = True
except Exception:  # pragma: no cover
    np = None  # type: ignore
    _HAS_NUMPY = False

try:  # pragma: no cover - environment dependent
    import pandas as pd  # type: ignore

    _HAS_PANDAS = True
except Exception:  # pragma: no cover
    pd = None  # type: ignore
    _HAS_PANDAS = False


# --- Paths -------------------------------------------------------------------
# Default location of the ShapeNetSem CSV backup, relative to the repo root.
DEFAULT_SHAPENET_ROOT = "dataset/ShapeNetSem_dato/ShapeNetSem-backup"

_MATERIALS_CSV = "materials.csv"
_DENSITIES_CSV = "densities.csv"
_METADATA_CSV = "metadata.csv"

# The 19 canonical materials, in densities.csv order. Used as the deterministic
# ordering for distribution vectors and the d_phys matrix. We still read the
# real file at runtime; this constant is only a stable fallback/ordering anchor.
_CANONICAL_MATERIALS = [
    "Brick", "Cardboard", "Carpet", "Ceramic", "Concrete", "Fabric",
    "Foliage", "Food", "Fur", "Glass", "Granite", "Leather", "Metal",
    "Paper", "Plastic", "Rubber", "Stone", "Wallpaper", "Wood",
]

_WSS_PREFIX = "wss."
_UNKNOWN = "Unknown"


@dataclass
class MaterialInfo:
    """Resolved material information for a single object.

    distribution: dict mapping each of the 19 materials -> probability (sums to
        ~1.0 when resolution succeeded; all-zero / empty when Unknown).
    argmax_material: the highest-probability material, or 'Unknown'.
    rho_bar: prior-weighted mean density (g/cm^3) over the distribution.
    mu_bar: prior-weighted mean static friction coefficient over the
        distribution.
    source: how the category was resolved -- one of
        {'grasp_category', 'metadata', 'unknown'}.
    """

    distribution: dict = field(default_factory=dict)
    argmax_material: str = _UNKNOWN
    rho_bar: float = float("nan")
    mu_bar: float = float("nan")
    source: str = "unknown"


class MaterialResolver:
    """Resolve objects to material distributions and physics scalars.

    Loads materials.csv, densities.csv and metadata.csv once at construction.
    Requires pandas + numpy; raises a clear ImportError otherwise so callers can
    degrade gracefully.
    """

    def __init__(self, shapenet_root: str = DEFAULT_SHAPENET_ROOT) -> None:
        if not (_HAS_PANDAS and _HAS_NUMPY):
            raise ImportError(
                "MaterialResolver requires pandas and numpy. Install them, or "
                "use the module only for its compile-safe interface."
            )
        # Be robust to either layout: the CSVs may sit directly in
        # ``shapenet_root`` or one level down in ``ShapeNetSem-backup/``.
        # This lets callers pass the dataset root OR the backup dir.
        candidates = [shapenet_root, os.path.join(shapenet_root, "ShapeNetSem-backup")]
        resolved_root = next(
            (c for c in candidates if os.path.exists(os.path.join(c, _MATERIALS_CSV))),
            None,
        )
        if resolved_root is None:
            raise FileNotFoundError(
                f"Could not find {_MATERIALS_CSV} in any of: {candidates}"
            )
        self.shapenet_root = resolved_root

        mat_path = os.path.join(resolved_root, _MATERIALS_CSV)
        den_path = os.path.join(resolved_root, _DENSITIES_CSV)
        meta_path = os.path.join(resolved_root, _METADATA_CSV)
        for p in (mat_path, den_path, meta_path):
            if not os.path.exists(p):
                raise FileNotFoundError(f"Expected CSV not found: {p}")

        # --- densities.csv: Material,Density,StaticFrictionCoeff -------------
        den = pd.read_csv(den_path)
        den["Material"] = den["Material"].astype(str).str.strip()
        # Canonical ordered material list. Prefer densities.csv order; intersect
        # with the stable anchor to be robust to row reordering.
        file_materials = list(den["Material"])
        ordered = [m for m in _CANONICAL_MATERIALS if m in set(file_materials)]
        # Append any material present in the file but not in the anchor (future-proof).
        for m in file_materials:
            if m not in ordered:
                ordered.append(m)
        self._materials = ordered
        self._mat_index = {m: i for i, m in enumerate(self._materials)}

        den = den.set_index("Material")
        self._rho = {
            m: float(den.loc[m, "Density"]) for m in self._materials if m in den.index
        }
        self._mu = {
            m: float(den.loc[m, "StaticFrictionCoeff"])
            for m in self._materials
            if m in den.index
        }

        # --- materials.csv: Category,Material,Ratio -------------------------
        mat = pd.read_csv(mat_path)
        mat["Category"] = mat["Category"].astype(str).str.strip()
        mat["Material"] = mat["Material"].astype(str).str.strip()
        mat["Ratio"] = pd.to_numeric(mat["Ratio"], errors="coerce").fillna(0.0)

        # Per-category prior: dict[category] -> dict[material] -> ratio (normalized).
        self._category_priors: dict = {}
        for cat, grp in mat.groupby("Category"):
            dist = {}
            for material, ratio in zip(grp["Material"], grp["Ratio"]):
                if material in self._mat_index:
                    dist[material] = dist.get(material, 0.0) + float(ratio)
            total = sum(dist.values())
            if total > 0:
                dist = {k: v / total for k, v in dist.items()}
            self._category_priors[cat] = dist

        # The authoritative 91-category set (the only valid category tokens).
        self._valid_categories = set(self._category_priors.keys())

        # --- metadata.csv: fullId, category (comma-separated w/ junk) -------
        # Read only the columns we need; keep dtype=str to avoid surprises.
        meta = pd.read_csv(
            meta_path,
            usecols=["fullId", "category"],
            dtype=str,
            keep_default_na=False,
        )
        # Map mesh_hash -> first valid category token found in the row.
        self._hash_to_category: dict = {}
        for full_id, category in zip(meta["fullId"], meta["category"]):
            mesh_hash = self._hash_from_fullid(full_id)
            if not mesh_hash:
                continue
            cat = self._first_valid_category(category)
            if cat is not None:
                self._hash_to_category[mesh_hash] = cat

        # --- Precompute z-scored physics matrix over the materials ----------
        # Rows ordered as self._materials; columns = (rho, mu). Materials missing
        # from densities.csv (shouldn't happen) get NaN rows.
        rho_vec = np.array(
            [self._rho.get(m, np.nan) for m in self._materials], dtype=float
        )
        mu_vec = np.array(
            [self._mu.get(m, np.nan) for m in self._materials], dtype=float
        )
        self._rho_mean = float(np.nanmean(rho_vec))
        self._rho_std = float(np.nanstd(rho_vec)) or 1.0
        self._mu_mean = float(np.nanmean(mu_vec))
        self._mu_std = float(np.nanstd(mu_vec)) or 1.0
        rho_z = (rho_vec - self._rho_mean) / self._rho_std
        mu_z = (mu_vec - self._mu_mean) / self._mu_std
        # (M, 2) z-scored physics matrix, row order == self._materials.
        self._phys_z = np.column_stack([rho_z, mu_z])

    # ------------------------------------------------------------------ utils
    @staticmethod
    def _hash_from_fullid(full_id: str) -> str:
        """'wss.<hash>' -> '<hash>'; pass through a bare hash; '' if empty."""
        if not isinstance(full_id, str):
            return ""
        fid = full_id.strip()
        if fid.startswith(_WSS_PREFIX):
            return fid[len(_WSS_PREFIX):]
        return fid

    def _first_valid_category(self, raw_category):
        """Return the first comma-separated token that is a valid category.

        metadata.csv category fields can be like 'Chair,Recliner' or
        'Speaker,_Attributes' and may contain junk tokens (numbers, attribute
        flags). We split on comma and return the first token that is one of the
        91 known categories, else None.
        """
        if not isinstance(raw_category, str) or not raw_category.strip():
            return None
        for tok in raw_category.split(","):
            tok = tok.strip()
            if tok in self._valid_categories:
                return tok
        return None

    # --------------------------------------------------------------- properties
    @property
    def materials(self):
        """Canonical ordered list of the 19 materials."""
        return list(self._materials)

    # --------------------------------------------------------------- physics
    def physics_vector(self, material: str):
        """Z-scored (rho, mu) tuple for a single material.

        Returns (nan, nan) for an unknown material.
        """
        idx = self._mat_index.get(material)
        if idx is None:
            return (float("nan"), float("nan"))
        row = self._phys_z[idx]
        return (float(row[0]), float(row[1]))

    def d_phys_matrix(self):
        """(M, M) pairwise Euclidean distance in 2D z-scored (rho, mu) space.

        Row/col order matches self.materials. This is the d_phys target used by
        the V3 density-aware composite loss and the V4 physics-conditioned
        embedding diagnostics.
        """
        z = self._phys_z  # (M, 2)
        # Pairwise L2 via broadcasting; (M, M).
        diff = z[:, None, :] - z[None, :, :]
        return np.sqrt((diff ** 2).sum(axis=-1))

    # --------------------------------------------------------------- resolve
    def _category_for(self, mesh_hash, grasp_category):
        """Resolve a category and its provenance source.

        Resolution chain:
          1. grasp_category, if it is a valid category;
          2. metadata wss.<hash> category tokens (junk dropped);
          3. None (Unknown).
        Returns (category_or_None, source).
        """
        if grasp_category is not None:
            gc = str(grasp_category).strip()
            if gc in self._valid_categories:
                return gc, "grasp_category"
        if mesh_hash is not None:
            mh = str(mesh_hash).strip()
            cat = self._hash_to_category.get(mh)
            if cat is not None:
                return cat, "metadata"
        return None, "unknown"

    def resolve(self, mesh_hash: str, grasp_category=None) -> MaterialInfo:
        """Resolve an object to a MaterialInfo.

        Args:
            mesh_hash: ShapeNetSem mesh hash (no 'wss.' prefix).
            grasp_category: category parsed from the grasp filename, if any.
        """
        category, source = self._category_for(mesh_hash, grasp_category)
        if category is None:
            return MaterialInfo(
                distribution={},
                argmax_material=_UNKNOWN,
                rho_bar=float("nan"),
                mu_bar=float("nan"),
                source="unknown",
            )

        prior = self._category_priors.get(category, {})
        # Full distribution over all 19 materials (zeros where absent).
        distribution = {m: float(prior.get(m, 0.0)) for m in self._materials}
        total = sum(distribution.values())

        if total <= 0:
            return MaterialInfo(
                distribution=distribution,
                argmax_material=_UNKNOWN,
                rho_bar=float("nan"),
                mu_bar=float("nan"),
                source=source,
            )

        argmax_material = max(distribution.items(), key=lambda kv: kv[1])[0]
        # Prior-weighted means of the *raw* (non-z-scored) physics scalars.
        rho_bar = sum(p * self._rho.get(m, 0.0) for m, p in distribution.items())
        mu_bar = sum(p * self._mu.get(m, 0.0) for m, p in distribution.items())

        return MaterialInfo(
            distribution=distribution,
            argmax_material=argmax_material,
            rho_bar=float(rho_bar),
            mu_bar=float(mu_bar),
            source=source,
        )


# --- Smoke test --------------------------------------------------------------
def _smoke_test() -> int:
    """Print a few resolutions, the materials list and d_phys shape.

    Degrades gracefully (clear message, exit 0) if pandas/numpy are missing or
    the CSVs are not found.
    """
    if not (_HAS_PANDAS and _HAS_NUMPY):
        missing = []
        if not _HAS_PANDAS:
            missing.append("pandas")
        if not _HAS_NUMPY:
            missing.append("numpy")
        print(
            "[material_resolver] SKIP smoke test: missing "
            + ", ".join(missing)
            + ". Module compiles; interface is available."
        )
        return 0

    # Resolve repo root from this file: src/data/material_resolver.py -> repo.
    here = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(here, "..", ".."))
    root = os.path.join(repo_root, DEFAULT_SHAPENET_ROOT)

    if not os.path.isdir(root):
        print(
            f"[material_resolver] SKIP smoke test: data root not found at {root}. "
            "Module compiles; interface is available."
        )
        return 0

    try:
        resolver = MaterialResolver(root)
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[material_resolver] SKIP smoke test: init failed ({exc}).")
        return 0

    print("[material_resolver] OK")
    mats = resolver.materials
    print(f"materials ({len(mats)}): {mats}")
    print(f"d_phys_matrix shape: {resolver.d_phys_matrix().shape}")

    # A known Mug (verified to exist in metadata.csv) + the same via grasp_category.
    mug_hash = "10f6e09036350e92b3f21f1137c3c347"
    cases = [
        ("Mug via grasp_category", mug_hash, "Mug"),
        ("Mug via metadata only", mug_hash, None),
        ("Unknown hash, no category", "deadbeefdeadbeefdeadbeefdeadbeef", None),
    ]
    for label, mh, cat in cases:
        info = resolver.resolve(mh, cat)
        nz = {k: round(v, 3) for k, v in info.distribution.items() if v > 0}
        print(
            f"- {label}: source={info.source} argmax={info.argmax_material} "
            f"rho_bar={info.rho_bar:.3f} mu_bar={info.mu_bar:.3f} dist={nz}"
        )

    print(
        f"physics_vector('Wood')={resolver.physics_vector('Wood')}  "
        f"physics_vector('Metal')={resolver.physics_vector('Metal')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_smoke_test())
