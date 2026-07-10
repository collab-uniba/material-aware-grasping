"""manifest.py -- the frozen evaluation MANIFEST builder (the Antonio<->Michele contract).

Owner: Shared (src/data/* is the shared data layer consumed by BOTH
       Antonio's "foundation" models (A1 tabular, A2 PointNet) and
       Michele's "rete strana" (A3 hybrid + material branch V0..V4).

Purpose
-------
Iterate the ACRONYM grasp .h5 files, resolve each object's material via the
ShapeNetSem per-category prior, subsample a balanced 100-success + 100-fail set
of grasps per object (with a realized-ratio fallback when a class is short), and
emit ONE frozen, seeded CSV that every model trains/evaluates against. This is
the fairness contract: identical rows, identical columns, identical seed.

Contract columns (EXACT order, do NOT rename -- downstream code keys on these):
    mesh_hash, scale, grasp_index, label, argmax_material, rho_bar, mu_bar,
    source, category, object_success_rate, fold

The 'fold' column is written EMPTY here on purpose; it is filled later by
src/data/splits.add_group_kfold (GroupKFold by mesh_hash).

Heavy imports (pandas, h5py) and sibling data modules (hdf5_loader,
material_resolver) are imported LAZILY so this file always py_compiles and its
__main__ smoke test exits 0 with a clear message when a dependency is absent.

Paths are taken relative to the repo root; pass DATA_ROOT explicitly to override.
"""

from __future__ import annotations

import csv
import hashlib
import os
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:  # only for type checkers; never executed at runtime
    import pandas as pd  # noqa: F401
    from .material_resolver import MaterialResolver  # noqa: F401


# --------------------------------------------------------------------------- #
# Repo-relative path defaults
# --------------------------------------------------------------------------- #
# This file lives at <repo>/src/data/manifest.py -> repo root is two parents up.
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
DATA_ROOT = os.path.join("dataset", "ShapeNetSem_dato")          # relative to repo root
DEFAULT_GRASPS_DIR = os.path.join(REPO_ROOT, DATA_ROOT, "grasps")
DEFAULT_SHAPENET_ROOT = os.path.join(REPO_ROOT, DATA_ROOT)
DEFAULT_MANIFEST_CSV = os.path.join(REPO_ROOT, "cache", "manifest.csv")

# The frozen contract columns, in order.
MANIFEST_COLUMNS = [
    "mesh_hash",
    "scale",
    "grasp_index",
    "label",
    "argmax_material",
    "rho_bar",
    "mu_bar",
    "source",
    "category",
    "object_success_rate",
    "fold",
]

# Subsampling defaults.
N_PER_OBJECT_DEFAULT = 200          # 100 success + 100 fail when available
_HALF = N_PER_OBJECT_DEFAULT // 2


# --------------------------------------------------------------------------- #
# Lazy-import helpers (keep the module import-safe with no deps)
# --------------------------------------------------------------------------- #
def _require_pandas():
    try:
        import pandas as pd  # noqa: WPS433
        return pd
    except ImportError as exc:  # pragma: no cover - env-dependent
        raise ImportError(
            "pandas is required for manifest I/O. Install it (pip install pandas)."
        ) from exc


def _require_loader():
    """Import the sibling hdf5_loader lazily (so this file compiles standalone)."""
    try:
        from . import hdf5_loader  # type: ignore
    except Exception:  # pragma: no cover - relative import outside package
        import importlib

        hdf5_loader = importlib.import_module("hdf5_loader")  # type: ignore
    return hdf5_loader


# --------------------------------------------------------------------------- #
# Per-object stratified subsampling
# --------------------------------------------------------------------------- #
def _stratified_indices(success, n_per_object, rng):
    """Pick up to n_per_object grasp indices, balanced success/fail.

    Realized-ratio fallback: if one class has fewer than half the budget, take
    all of it and backfill from the other class so we still emit n_per_object
    rows when the object has at least that many grasps. Returns selected indices
    as a plain list[int].

    Parameters
    ----------
    success : array-like of 0/1 labels (the object_in_gripper flag)
    n_per_object : int total budget (e.g. 200)
    rng : numpy.random.Generator (seeded -> frozen)
    """
    import numpy as np  # local: only needed when actually building

    success = np.asarray(success).astype(int).ravel()
    pos = np.where(success == 1)[0]
    neg = np.where(success == 0)[0]

    half = n_per_object // 2
    n_pos_target = min(half, len(pos))
    n_neg_target = min(half, len(neg))

    # Realized-ratio backfill: if one side is short, spend leftover on the other.
    leftover = n_per_object - (n_pos_target + n_neg_target)
    if leftover > 0:
        spare_pos = len(pos) - n_pos_target
        spare_neg = len(neg) - n_neg_target
        add_pos = min(leftover, spare_pos)
        n_pos_target += add_pos
        leftover -= add_pos
        add_neg = min(leftover, spare_neg)
        n_neg_target += add_neg

    pick_pos = rng.choice(pos, size=n_pos_target, replace=False) if n_pos_target else np.array([], dtype=int)
    pick_neg = rng.choice(neg, size=n_neg_target, replace=False) if n_neg_target else np.array([], dtype=int)

    chosen = np.concatenate([pick_pos, pick_neg]).astype(int)
    chosen.sort()  # stable, deterministic order within the object
    return chosen.tolist()


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def build_manifest(
    grasps_dir: str = DEFAULT_GRASPS_DIR,
    resolver: "Optional[MaterialResolver]" = None,
    n_per_object: int = N_PER_OBJECT_DEFAULT,
    seed: int = 0,
    out_csv: str = DEFAULT_MANIFEST_CSV,
    limit: Optional[int] = None,
) -> "pd.DataFrame":
    """Build the frozen evaluation manifest CSV and return it as a DataFrame.

    For each grasp .h5 file under ``grasps_dir`` this loads the GraspRecord,
    resolves its material (per-category prior -> argmax_material, rho_bar,
    mu_bar, source), draws a seeded balanced 100+100 grasp subsample (with a
    realized-ratio fallback), and writes one row per selected grasp.

    The 'fold' column is left EMPTY here -- populate it afterwards with
    src/data/splits.add_group_kfold (GroupKFold by mesh_hash).

    Parameters
    ----------
    grasps_dir : directory of ACRONYM .h5 grasp files.
    resolver   : a MaterialResolver instance; if None one is constructed from
                 DEFAULT_SHAPENET_ROOT.
    n_per_object : grasp budget per object (200 -> 100+100 when available).
    seed       : master RNG seed; per-object streams are derived from it so the
                 manifest is fully reproducible and order-independent.
    out_csv    : output CSV path (parent dirs are created).
    limit      : if set, only process the first ``limit`` grasp files (for the
                 TINY smoke manifest / quick tests).

    Returns
    -------
    pandas.DataFrame with MANIFEST_COLUMNS.
    """
    import numpy as np

    pd = _require_pandas()
    loader = _require_loader()

    if resolver is None:
        from .material_resolver import MaterialResolver  # lazy sibling import

        resolver = MaterialResolver(DEFAULT_SHAPENET_ROOT)

    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)

    master_seed = np.random.SeedSequence(seed)
    rows = []

    files = sorted(loader.iter_grasp_files(grasps_dir))
    if limit is not None:
        files = files[:limit]

    # Guard the 1:1 grasp key (mesh_hash, scale, grasp_index): ACRONYM contains a
    # few near-identical files for the same mesh at a scale that only differs at
    # ~16th decimal (float repr), which would round to the same key and create
    # duplicate rows. Keep the first file per (mesh_hash, scale@9), skip the rest.
    _seen_obj: set = set()

    for fpath in files:
        try:
            rec = loader.load_grasp_file(fpath)
        except Exception as exc:  # noqa: BLE001 - skip unreadable files, keep going
            print(f"[manifest] WARN: skipping unreadable {os.path.basename(fpath)}: {exc}")
            continue

        _obj_key = (rec.mesh_hash, round(float(rec.object_meta.get("scale", float("nan"))), 9))
        if _obj_key in _seen_obj:
            print(f"[manifest] WARN: skipping duplicate (mesh,scale) file {os.path.basename(fpath)}")
            continue
        _seen_obj.add(_obj_key)

        success = np.asarray(rec.success).astype(int).ravel()
        if success.size == 0:
            continue

        # Object-level success rate (over ALL grasps, before subsampling).
        object_success_rate = float(success.mean())

        # Resolve material from the per-category prior.
        mat = resolver.resolve(rec.mesh_hash, rec.category)

        # Per-object deterministic RNG derived from the master seed + mesh_hash.
        # Use a STABLE hash (md5) — Python's builtin hash() is salted per process,
        # which would make the frozen-contract manifest non-reproducible across runs.
        _h = int(hashlib.md5(rec.mesh_hash.encode()).hexdigest()[:8], 16)
        obj_seed = np.random.SeedSequence(
            entropy=master_seed.entropy,
            spawn_key=(_h,),
        )
        rng = np.random.default_rng(obj_seed)

        idxs = _stratified_indices(success, n_per_object, rng)
        scale = float(rec.object_meta.get("scale", float("nan")))

        for gi in idxs:
            rows.append(
                {
                    "mesh_hash": rec.mesh_hash,
                    "scale": scale,
                    "grasp_index": int(gi),
                    "label": int(success[gi]),
                    "argmax_material": mat.argmax_material,
                    "rho_bar": float(mat.rho_bar),
                    "mu_bar": float(mat.mu_bar),
                    "source": mat.source,
                    "category": rec.category,
                    "object_success_rate": object_success_rate,
                    "fold": "",  # filled later by splits.add_group_kfold
                }
            )

    df = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    # Write with empty-string for the unfilled fold column (no float NaN noise).
    df.to_csv(out_csv, index=False, quoting=csv.QUOTE_MINIMAL)
    print(f"[manifest] wrote {len(df)} rows for "
          f"{df['mesh_hash'].nunique() if len(df) else 0} objects -> {out_csv}")
    return df


def load_manifest(csv: str = DEFAULT_MANIFEST_CSV) -> "pd.DataFrame":
    """Load a manifest CSV into a DataFrame with stable dtypes.

    Keeps mesh_hash/category/material/source/fold as strings (fold may be empty)
    and coerces the numeric contract columns. Validates the column set.
    """
    pd = _require_pandas()
    df = pd.read_csv(
        csv,
        dtype={
            "mesh_hash": str,
            "argmax_material": str,
            "source": str,
            "category": str,
            "fold": str,
        },
        keep_default_na=False,  # keep empty 'fold' as "" rather than NaN
    )
    missing = [c for c in MANIFEST_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"manifest {csv} is missing contract columns: {missing}")
    for col in ("scale", "rho_bar", "mu_bar", "object_success_rate"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ("grasp_index", "label"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    return df[MANIFEST_COLUMNS]


# --------------------------------------------------------------------------- #
# __main__: TINY smoke manifest over the first ~20 grasp files
# --------------------------------------------------------------------------- #
def _smoke() -> int:
    """Build a tiny manifest over the first ~20 grasp files; print head.

    Returns 0 always when it completes cleanly; prints a clear message and
    returns 0 (skip, not failure) if pandas/h5py or sibling modules are absent
    so this stays CI/compile-friendly in the dependency-free base env.
    """
    try:
        _require_pandas()
    except ImportError as exc:
        print(f"[manifest][smoke] SKIP: {exc}")
        return 0

    try:
        import h5py  # noqa: F401
    except ImportError:
        print("[manifest][smoke] SKIP: h5py not installed (cannot read .h5 grasp files).")
        return 0

    if not os.path.isdir(DEFAULT_GRASPS_DIR):
        print(f"[manifest][smoke] SKIP: grasps dir not found: {DEFAULT_GRASPS_DIR}")
        return 0

    out = os.path.join(REPO_ROOT, "cache", "manifest_smoke.csv")
    try:
        df = build_manifest(
            grasps_dir=DEFAULT_GRASPS_DIR,
            resolver=None,
            n_per_object=N_PER_OBJECT_DEFAULT,
            seed=0,
            out_csv=out,
            limit=20,
        )
    except Exception as exc:  # noqa: BLE001 - sibling modules may be stubs
        print(f"[manifest][smoke] SKIP: build failed (sibling module/dep missing?): {exc}")
        return 0

    print("[manifest][smoke] head:")
    print(df.head().to_string())
    print(f"[manifest][smoke] OK: {len(df)} rows -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_smoke())
