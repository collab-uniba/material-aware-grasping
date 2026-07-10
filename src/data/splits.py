"""Cross-validation and cross-material split utilities.

Owner: Shared (data/eval layer) -- this is part of the Antonio<->Michele
contract. Both the "foundation" models (Antonio: src/models/foundation/*) and
the "rete strana" (Michele: src/models/novel/*) consume splits through this
module so that every model is trained/evaluated on identical partitions.

Provides:
    - add_group_kfold(manifest, n_splits=10, seed, label_col, group_col,
      stratify=True): StratifiedGroupKFold by `mesh_hash` with stratification
      on `label` (keeps every scale of a hash and every grasp of an object
      together AND keeps ~50/50 class balance per fold). Uses
      sklearn.model_selection.StratifiedGroupKFold when available; falls back to
      sklearn.model_selection.GroupKFold(n_splits) with a warning (no
      stratification then), and to a deterministic stdlib hash-bucketing
      fallback when sklearn is absent entirely. The `seed` actually moves
      groups (it drives a deterministic permutation of the grouped rows fed to
      sklearn, so different seeds produce genuinely different fold assignments).
      Adds/overwrites a 'fold' column. Default K=10 per the CV protocol.
    - leave_one_material_out(manifest): yields (material, train_idx, test_idx)
      using the per-row argmax material; skips the 'Unknown' material.
    - material_category_counts(resolver): counts how many categories have each
      material as their argmax -> used to flag single-category materials
      (for which LOMO degenerates to leave-one-category-out).

Heavy deps (numpy / pandas / sklearn) are guarded: this file imports and
py_compiles with none of them installed, and the __main__ smoke test prints a
clear message and exits 0 when a required lib is missing.

Data paths are kept relative to the repo root (DATA_ROOT = dataset/ShapeNetSem_dato).
"""

from __future__ import annotations

import hashlib
import warnings
from typing import Iterator, Tuple, TYPE_CHECKING

# ---------------------------------------------------------------------------
# Guarded heavy imports. We keep references (possibly None) at module scope so
# the file always compiles; runtime helpers re-check and raise/skip cleanly.
# ---------------------------------------------------------------------------
try:  # numpy
    import numpy as np  # type: ignore
except Exception:  # pragma: no cover - environment without numpy
    np = None  # type: ignore

try:  # pandas
    import pandas as pd  # type: ignore
except Exception:  # pragma: no cover - environment without pandas
    pd = None  # type: ignore

try:  # sklearn (optional; we have a fallback)
    from sklearn.model_selection import GroupKFold as _SkGroupKFold  # type: ignore
    _HAS_SKLEARN = True
except Exception:  # pragma: no cover - environment without sklearn
    _SkGroupKFold = None  # type: ignore
    _HAS_SKLEARN = False

try:  # StratifiedGroupKFold landed in sklearn 0.24; may be absent on old/odd installs
    from sklearn.model_selection import (  # type: ignore
        StratifiedGroupKFold as _SkStratifiedGroupKFold,
    )
    _HAS_STRATIFIED_GROUP_KFOLD = True
except Exception:  # pragma: no cover - older sklearn without StratifiedGroupKFold
    _SkStratifiedGroupKFold = None  # type: ignore
    _HAS_STRATIFIED_GROUP_KFOLD = False

if TYPE_CHECKING:  # for type hints only; never executed at runtime
    import pandas as pd  # noqa: F401
    from .material_resolver import MaterialResolver  # noqa: F401

# Sentinel used for rows with no resolvable material; LOMO must ignore it.
UNKNOWN_MATERIAL = "Unknown"

# Canonical group / label column names (match manifest.py contract).
GROUP_COL = "mesh_hash"
LABEL_COL = "label"
FOLD_COL = "fold"
MATERIAL_COL = "argmax_material"


def _require(lib, name: str) -> None:
    """Raise a clear ImportError if a hard dependency is missing."""
    if lib is None:
        raise ImportError(
            f"splits.py needs '{name}' for this operation but it is not "
            f"installed. Install it (e.g. `pip install {name}`) and retry."
        )


def _stable_bucket(key: str, n_buckets: int, seed: int) -> int:
    """Deterministic, cross-process-stable bucket for a group key.

    Python's builtin hash() is salted per-process, so we use md5 of the
    (seed, key) pair to get reproducible folds without numpy/sklearn.
    """
    payload = f"{seed}:{key}".encode("utf-8")
    digest = hashlib.md5(payload).hexdigest()  # noqa: S324 (not security-sensitive)
    return int(digest, 16) % n_buckets


def add_group_kfold(
    manifest: "pd.DataFrame",
    n_splits: int = 10,
    seed: int = 0,
    label_col: str = LABEL_COL,
    group_col: str = GROUP_COL,
    stratify: bool = True,
) -> "pd.DataFrame":
    """Add a 'fold' column to `manifest` -- grouped by `mesh_hash`, stratified
    on `label`.

    This is Protocol A of the CV design: 10-fold StratifiedGroupKFold. All rows
    sharing a `group_col` value (i.e. all scales of a mesh and all grasps of an
    object) land in the SAME fold (prevents the 2000-grasps-per-object leakage);
    stratification on `label_col` keeps each fold ~50/50 so accuracy stays
    interpretable.

    Backend preference (in order):
      1. sklearn.model_selection.StratifiedGroupKFold -> group safety + class
         balance (used when `stratify=True` and the class is available).
      2. sklearn.model_selection.GroupKFold(n_splits) -> group safety ONLY, with
         a warning that per-fold class balance is not guaranteed (caller should
         inspect the reported balance). Used when `stratify=False` or
         StratifiedGroupKFold is unavailable.
      3. Pure-stdlib deterministic md5 hash-bucketing of the group key -> group
         safety only, fully reproducible, when sklearn is absent entirely.

    The `seed` genuinely moves groups: sklearn's *GroupKFold variants are
    deterministic in the *order* groups are presented, so we deterministically
    permute the manifest rows by md5(seed, group) before splitting and map the
    resulting fold ids back to the original row order. Different seeds therefore
    produce different (still leakage-free, still balanced) partitions. The
    stdlib fallback folds `seed` directly into the bucket hash.

    Returns a NEW DataFrame (the input is not mutated) with an int 'fold'
    column in [0, n_splits).
    """
    _require(pd, "pandas")
    if group_col not in manifest.columns:
        raise KeyError(
            f"manifest is missing the '{group_col}' column required for "
            f"group k-fold splitting."
        )
    if stratify and label_col not in manifest.columns:
        raise KeyError(
            f"manifest is missing the '{label_col}' column required for "
            f"stratified group k-fold splitting (pass stratify=False to skip)."
        )
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}.")

    out = manifest.copy()
    groups = out[group_col].astype(str)
    n_groups = groups.nunique()
    if n_groups < n_splits:
        raise ValueError(
            f"Cannot make {n_splits} folds from only {n_groups} distinct "
            f"'{group_col}' groups."
        )

    if _HAS_SKLEARN and np is not None:
        n = len(out)
        # Seed-dependent permutation of ROW positions, ordered by a per-row
        # md5(seed, group) so that (a) `seed` actually changes which groups land
        # together / in which fold and (b) rows of the same group stay adjacent
        # in the permuted order (group identity is what sklearn keys on anyway).
        order = sorted(
            range(n),
            key=lambda i: hashlib.md5(
                f"{seed}:{groups.iloc[i]}".encode("utf-8")
            ).hexdigest(),
        )
        order = np.asarray(order, dtype=int)
        groups_perm = groups.values[order]
        dummy_x = np.zeros((n, 1))

        use_stratified = stratify and _HAS_STRATIFIED_GROUP_KFOLD
        fold_ids_perm = np.full(n, -1, dtype=int)

        if use_stratified:
            y_perm = out[label_col].values[order]
            sgkf = _SkStratifiedGroupKFold(
                n_splits=n_splits, shuffle=True, random_state=seed
            )
            splitter = sgkf.split(dummy_x, y=y_perm, groups=groups_perm)
        else:
            if stratify and not _HAS_STRATIFIED_GROUP_KFOLD:
                warnings.warn(
                    "StratifiedGroupKFold is unavailable in this sklearn "
                    "version; falling back to GroupKFold(n_splits) WITHOUT "
                    "stratification. Per-fold class balance is not guaranteed "
                    "-- inspect the reported balance and consider class "
                    "weights / PR-AUC.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            gkf = _SkGroupKFold(n_splits=n_splits)
            splitter = gkf.split(dummy_x, groups=groups_perm)

        for fold_idx, (_, test_pos) in enumerate(splitter):
            fold_ids_perm[test_pos] = fold_idx

        # Undo the permutation: place each permuted fold id back at its original
        # row position.
        fold_ids = np.empty(n, dtype=int)
        fold_ids[order] = fold_ids_perm
        out[FOLD_COL] = fold_ids
    else:
        # Pure-stdlib deterministic fallback (group-safe, not stratified).
        if stratify:
            warnings.warn(
                "sklearn is not installed; using a stdlib md5 hash-bucketing "
                "fallback for group k-fold. This is group-safe and "
                "reproducible but NOT stratified -- per-fold class balance is "
                "not guaranteed; inspect the reported balance.",
                RuntimeWarning,
                stacklevel=2,
            )
        out[FOLD_COL] = [
            _stable_bucket(g, n_splits, seed) for g in groups.tolist()
        ]

    return out


def leave_one_material_out(
    manifest: "pd.DataFrame",
) -> Iterator[Tuple[str, "object", "object"]]:
    """Yield (material, train_idx, test_idx) for leave-one-material-out CV.

    For each distinct argmax material (skipping `UNKNOWN_MATERIAL`), the test
    fold is all rows whose argmax material equals it; the train fold is every
    other row (also excluding any UNKNOWN rows from training, since they carry
    no usable material signal).

    `train_idx` / `test_idx` are numpy integer arrays of POSITIONAL row indices
    (0..len(manifest)-1) when numpy is available, else plain python lists.

    CAVEAT (documented in the codebase framing): ShapeNetSem material is roughly
    a deterministic function of category, so LOMO is largely leave-one-category
    -out; callers should tier materials via material_category_counts and report
    single-category materials separately. TODO: optionally accept a
    `min_categories` filter to skip degenerate single-category materials here.
    """
    _require(pd, "pandas")
    if MATERIAL_COL not in manifest.columns:
        raise KeyError(
            f"manifest is missing the '{MATERIAL_COL}' column required for "
            f"leave-one-material-out."
        )

    materials_series = manifest[MATERIAL_COL].astype(str)
    not_unknown = materials_series != UNKNOWN_MATERIAL

    # Stable, sorted iteration order over real materials.
    distinct = sorted(m for m in materials_series.unique() if m != UNKNOWN_MATERIAL)

    n = len(manifest)
    if np is not None:
        positions = np.arange(n)
        is_unknown = (~not_unknown).values
        for material in distinct:
            test_mask = (materials_series == material).values
            test_idx = positions[test_mask]
            # train = everything that is neither this material nor unknown.
            train_mask = (~test_mask) & (~is_unknown)
            train_idx = positions[train_mask]
            if len(test_idx) == 0 or len(train_idx) == 0:
                continue
            yield material, train_idx, test_idx
    else:  # pragma: no cover - numpy-less fallback
        unknown_list = (~not_unknown).tolist()
        mats = materials_series.tolist()
        for material in distinct:
            test_idx = [i for i in range(n) if mats[i] == material]
            train_idx = [
                i for i in range(n)
                if mats[i] != material and not unknown_list[i]
            ]
            if not test_idx or not train_idx:
                continue
            yield material, train_idx, test_idx


def material_category_counts(resolver: "MaterialResolver") -> dict:
    """Count how many categories have each material as their argmax.

    Returns {material: n_categories_for_which_it_is_the_argmax}. Materials with
    a count of 1 are single-category -> for them LOMO == leave-one-category-out
    and the headline cross-material claim must NOT rest on them. Materials with
    count 0 never win an argmax (e.g. Stone, Fur, Leather, Wallpaper).

    Implementation: iterate the resolver's per-category material distribution
    and tally the argmax of each category. We access it defensively so this
    works whether the resolver exposes a public `category_distribution`
    mapping or a private `_category_material` table.

    TODO: once material_resolver.py is finalized, pin this to its exact public
    API instead of duck-typing.
    """
    # Find a {category: {material: ratio}} style mapping on the resolver.
    cat_dist = None
    for attr in (
        "category_distribution",
        "category_material_distribution",
        "_category_priors",          # the actual MaterialResolver attribute
        "_category_distribution",
        "_category_material",
    ):
        candidate = getattr(resolver, attr, None)
        if isinstance(candidate, dict) and candidate:
            cat_dist = candidate
            break

    counts: dict = {}
    # Seed every known material with 0 so zero-argmax materials are visible.
    materials = getattr(resolver, "materials", None)
    if materials:
        for m in materials:
            counts[m] = 0

    if cat_dist is None:
        # Could not introspect the resolver; return the seeded (all-zero) dict
        # rather than crash. Caller can fall back to manifest-based counting.
        # TODO: add a resolver method to expose the distribution explicitly.
        return counts

    for _category, dist in cat_dist.items():
        if not isinstance(dist, dict) or not dist:
            continue
        argmax_material = max(dist.items(), key=lambda kv: kv[1])[0]
        counts[argmax_material] = counts.get(argmax_material, 0) + 1

    return counts


# ---------------------------------------------------------------------------
# Smoke test: builds a tiny synthetic manifest and exercises the public API.
# Exits 0 with a clear message whether or not numpy/pandas/sklearn are present.
# ---------------------------------------------------------------------------
def _smoke_test() -> int:
    if pd is None or np is None:
        print(
            "[splits] SMOKE SKIPPED: numpy and/or pandas not installed; "
            "module imports and compiles fine. (No ML libs in this env.)"
        )
        return 0

    # Synthetic manifest: 40 mesh hashes, 6 grasps each (enough for K=10 default).
    # Each object has a single (per-object) label so grouping == leakage control;
    # ~50/50 overall so stratification has something to balance.
    rows = []
    materials = ["Wood", "Metal", "Glass", UNKNOWN_MATERIAL]
    n_hashes = 40
    grasps_per_hash = 6
    for h in range(n_hashes):
        mesh_hash = f"hash{h:02d}"
        mat = materials[h % len(materials)]
        obj_label = h % 2  # object-level label (constant within a group)
        for g in range(grasps_per_hash):
            rows.append(
                {
                    GROUP_COL: mesh_hash,
                    "scale": 1.0,
                    "grasp_index": g,
                    LABEL_COL: obj_label,
                    MATERIAL_COL: mat,
                    "rho_bar": 0.1 * h,
                    "mu_bar": 0.05 * h,
                    "category": f"Cat{h}",
                }
            )
    manifest = pd.DataFrame(rows)

    # 1) StratifiedGroupKFold (default K=10).
    n_splits = 10
    folded = add_group_kfold(manifest, n_splits=n_splits, seed=0)
    assert FOLD_COL in folded.columns, "fold column not added"
    assert folded[FOLD_COL].nunique() == n_splits, "wrong number of folds"
    # No mesh_hash may straddle two folds (zero group leakage).
    per_group_folds = folded.groupby(GROUP_COL)[FOLD_COL].nunique()
    assert (per_group_folds == 1).all(), "group leaked across folds!"
    # train/test groups must be disjoint for every fold.
    groups_by_fold = {
        f: set(folded.loc[folded[FOLD_COL] == f, GROUP_COL])
        for f in range(n_splits)
    }
    for f in range(n_splits):
        test_groups = groups_by_fold[f]
        train_groups = set().union(
            *(groups_by_fold[o] for o in range(n_splits) if o != f)
        )
        assert test_groups.isdisjoint(train_groups), (
            f"fold {f}: groups leak between train and test!"
        )

    if _HAS_STRATIFIED_GROUP_KFOLD:
        backend = "sklearn-StratifiedGroupKFold"
    elif _HAS_SKLEARN:
        backend = "sklearn-GroupKFold(fallback)"
    else:
        backend = "stdlib-hash-fallback"
    print(
        f"[splits] GroupKFold OK ({backend}): "
        f"{len(folded)} rows -> {folded[FOLD_COL].nunique()} folds, "
        f"zero group leakage (train/test groups disjoint per fold)."
    )

    # 1b) Per-fold class balance report (Mod 2.1 / Mod 4: balance keeps accuracy
    # interpretable; report so an imbalanced fallback fold is visible).
    print("[splits] per-fold class balance (fold: n, pos, neg, pos_rate):")
    for f in range(n_splits):
        sub = folded.loc[folded[FOLD_COL] == f, LABEL_COL]
        n_f = len(sub)
        n_pos = int((sub == 1).sum())
        n_neg = n_f - n_pos
        pos_rate = (n_pos / n_f) if n_f else float("nan")
        print(
            f"    fold {f:>2d}: n={n_f:>4d}  pos={n_pos:>4d}  "
            f"neg={n_neg:>4d}  pos_rate={pos_rate:.3f}"
        )

    # 1c) The seed must actually move groups (different group->fold mapping).
    folded_s1 = add_group_kfold(manifest, n_splits=n_splits, seed=123)
    map0 = folded.groupby(GROUP_COL)[FOLD_COL].first()
    map1 = folded_s1.groupby(GROUP_COL)[FOLD_COL].first()
    moved = int((map0 != map1.reindex(map0.index)).sum())
    assert moved > 0, "changing the seed did not move any group across folds!"
    print(
        f"[splits] seed sensitivity OK: {moved}/{len(map0)} groups changed "
        f"fold between seed=0 and seed=123."
    )

    # 1d) Demonstrate the shared eval contract: score the prevalence baseline on
    # each held-out fold with src/eval/metrics.compute_metrics (same numbers all
    # models report). Guarded so a missing eval module never fails the smoke.
    try:
        from src.eval.metrics import compute_metrics  # type: ignore
    except Exception:  # pragma: no cover - eval module path may differ in CI
        compute_metrics = None  # type: ignore
    if compute_metrics is not None:
        accs = []
        for f in range(n_splits):
            y_te = folded.loc[folded[FOLD_COL] == f, LABEL_COL].to_numpy()
            # constant prevalence "score" from the TRAIN folds (fit-on-train).
            train_prev = float(
                folded.loc[folded[FOLD_COL] != f, LABEL_COL].mean()
            )
            y_score = np.full(len(y_te), train_prev, dtype=float)
            accs.append(compute_metrics(y_te, y_score)["acc"])
        print(
            f"[splits] compute_metrics contract OK: prevalence-baseline mean "
            f"acc over {n_splits} folds = {float(np.mean(accs)):.3f}."
        )

    # 2) Leave-one-material-out (must skip Unknown).
    lomo = list(leave_one_material_out(manifest))
    seen_materials = {m for m, _, _ in lomo}
    assert UNKNOWN_MATERIAL not in seen_materials, "Unknown leaked into LOMO!"
    for mat, tr, te in lomo:
        assert len(tr) > 0 and len(te) > 0
        # Test rows are exactly this material; train rows never are.
        assert (manifest.iloc[te][MATERIAL_COL] == mat).all()
        assert (manifest.iloc[tr][MATERIAL_COL] != mat).all()
        # Unknown must not appear in train either.
        assert (manifest.iloc[tr][MATERIAL_COL] != UNKNOWN_MATERIAL).all()
    print(
        f"[splits] LOMO OK: {len(lomo)} material folds "
        f"({sorted(seen_materials)}); Unknown correctly skipped."
    )

    # 3) material_category_counts on a tiny fake resolver.
    class _FakeResolver:
        materials = ["Wood", "Metal", "Glass", "Stone"]
        category_distribution = {
            "Chair": {"Wood": 0.8, "Metal": 0.2},
            "Table": {"Wood": 0.6, "Glass": 0.4},
            "Pan": {"Metal": 0.9, "Glass": 0.1},
        }

    counts = material_category_counts(_FakeResolver())
    assert counts["Wood"] == 2, counts
    assert counts["Metal"] == 1, counts
    assert counts["Glass"] == 0, counts  # never an argmax in this fake table
    assert counts["Stone"] == 0, counts
    single_cat = sorted(m for m, c in counts.items() if c == 1)
    print(
        f"[splits] material_category_counts OK: {counts}; "
        f"single-category (LOMO==LOCO) materials: {single_cat}."
    )

    print("[splits] ALL SMOKE CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(_smoke_test())
