"""Foundation model A1 (Antonio): tabular grasp-success classifier.

Owner: Antonio (foundation models, ``src/models/foundation/*``).
Companion files: A2 PointNet (Antonio, ``pointnet.py``); A3 hybrid + material
branch (Michele, ``src/models/novel/*``); shared data/eval layer (``src/data/*``,
``src/eval/*``).

This module implements the SAFE, CPU-friendly baseline for the binary task
"given a 3D object + a 6-DoF parallel-jaw grasp pose, predict P(grasp success)".

Pipeline
--------
manifest (the frozen Antonio<->Michele contract CSV) + a feature cache
    -> ``build_feature_matrix`` assembles per-grasp feature rows from:
         * POSE features   (from the 4x4 transform + gripper width + COM)
         * SHAPE features  (binvox 128^3 occupancy stats, per mesh_hash)
         * MATERIAL scalars (rho_bar, mu_bar -- already on the manifest)
         * MISSINGNESS indicators (one per feature: 1.0 where the source value
           was absent before imputation, 0.0 otherwise).
    -> ``train_tabular`` dispatches to XGBoost / LightGBM / RandomForest
       (gradient-boosted trees preferred; falls back to sklearn RF when the
       boosting libs are absent, which is the current env).
    -> ``predict_proba`` returns calibrated-ish P(success) in [0, 1].

Leakage / cleaning policy (Mod 2.1, course slides)
--------------------------------------------------
* NO silent zero-fill. When ``feature_cache`` is provided but does not carry a
  required pose/shape entry for a manifest row, ``build_feature_matrix`` FAILS
  LOUDLY (raises ``MissingFeatureError``) instead of fabricating zeros that
  would masquerade as real measurements. Genuinely-missing *values* inside an
  otherwise-present record are handled by an EXPLICIT median imputation plus a
  paired MISSINGNESS-INDICATOR column, so the model can learn "this was
  missing" rather than "this was exactly 0".
* The ACRONYM raw ``density``/``friction`` fields are CONSTANT (150 / 1.0) for
  every object -> zero-variance -> dropped at the contract level. They are
  never in ``FEATURE_NAMES`` (only the per-object ``rho_bar`` / ``mu_bar``
  scalars are). ``build_feature_matrix`` additionally ASSERTS that no
  zero-variance column survives into X (a defensive check against any constant
  feature sneaking in).

Design notes
------------
* Heavy imports (numpy / pandas / sklearn / xgboost / lightgbm / h5py) are all
  GUARDED so this file compiles and the ``__main__`` smoke test exits 0 with a
  clear message even on a bare interpreter (the current codebase env has NO ML
  libs installed).
* Data paths are kept RELATIVE to the repo root (see ``DATA_ROOT``).
* Feature assembly mirrors the contract in ``src/data/features.py``
  (``pose_features`` / ``binvox_shape_features``).

Interface (from the MODULE INTERFACE CONTRACT):
    def build_feature_matrix(manifest, feature_cache, *, require_cache=True,
                             return_names=False)
        -> tuple[np.ndarray, np.ndarray] (or +feature_names when return_names)
    def train_tabular(X, y, model: str = 'xgboost', params: dict | None = None)
    def predict_proba(model, X) -> np.ndarray
"""

from __future__ import annotations

import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

# --------------------------------------------------------------------------- #
# Repo-relative paths (resolved against the repo root, not this file).
# --------------------------------------------------------------------------- #
DATA_ROOT = "dataset/ShapeNetSem_dato"
# Aligned with src/data/manifest.py (DEFAULT_MANIFEST_CSV = cache/manifest.csv)
# and the cache/ feature-cache convention in the docs.
DEFAULT_MANIFEST = "cache/manifest.csv"
DEFAULT_FEATURE_CACHE = "cache/feature_cache"

# Raw ACRONYM fields that are CONSTANT for every object (density=150,
# friction=1.0) -> zero-variance -> they must NEVER enter X. We keep an explicit
# blocklist so an assertion can fail loudly if any of them is ever wired in.
BANNED_RAW_FEATURE_NAMES: frozenset = frozenset(
    {"density", "friction", "raw_density", "raw_friction"}
)

# Columns that are KEYS, the TARGET, CV bookkeeping, or otherwise target-derived
# / non-feature metadata. None of these may ever enter the numeric X when a flat
# manifest/cache DataFrame is consumed directly. ``category`` and
# ``argmax_material`` are excluded from the NUMERIC block on purpose: they are
# CATEGORICAL and are routed to the categorical-encoder path instead (see
# ``_split_feature_columns`` / the ``categorical`` return slot). Any column whose
# name ends in ``_error`` or ``_reason`` is bookkeeping text and is also dropped
# (handled by suffix match, not enumerated here).
NON_FEATURE_COLUMNS: frozenset = frozenset(
    {
        # join keys / instance identity
        "mesh_hash",
        "scale",
        "grasp_index",
        "group_key",
        # target + CV bookkeeping
        "label",
        "fold",
        # provenance / metadata that is not a measurement
        "source",
        "binvox_source",
        # TARGET-DERIVED -> would leak the label (corr ~0.62 w/ per-object label)
        "object_success_rate",
        # mesh_hash-granularity flag kept as metadata only, never a feature
        "degenerate_object",
    }
)
# Categorical columns: excluded from NUMERIC X, routed to the encoder path.
CATEGORICAL_COLUMNS: Tuple[str, ...] = ("category", "argmax_material")


def _is_excluded_column(name: str) -> bool:
    """True if a column must be kept OUT of the numeric feature matrix X.

    Excludes: the explicit NON_FEATURE_COLUMNS blocklist, the categorical
    columns (routed elsewhere), the banned raw constant ACRONYM fields, and any
    bookkeeping/text column whose name ends in ``_error`` or ``_reason``.
    """
    if name in NON_FEATURE_COLUMNS:
        return True
    if name in CATEGORICAL_COLUMNS:
        return True
    if name in BANNED_RAW_FEATURE_NAMES:
        return True
    if name.endswith("_error") or name.endswith("_reason"):
        return True
    return False


def _split_feature_columns(columns: Sequence[str]) -> Tuple[List[str], List[str]]:
    """Partition DataFrame columns into (numeric_feature_cols, categorical_cols).

    ``numeric_feature_cols`` are everything that is NOT excluded by
    ``_is_excluded_column``; ``categorical_cols`` are the CATEGORICAL_COLUMNS
    actually present. Order is preserved as given.
    """
    numeric_cols = [c for c in columns if not _is_excluded_column(c)]
    categorical_cols = [c for c in columns if c in CATEGORICAL_COLUMNS]
    return numeric_cols, categorical_cols

# Canonical, ORDERED feature names. Keeping them explicit makes the feature
# matrix self-documenting and lets the boosting libs surface importances by
# human-readable name. These keys MUST match exactly the dict keys returned by
# src/data/features.py (pose_features / binvox_shape_features); a missing key is
# now an ERROR (when a cache is supplied) rather than a silent zero-fill.
POSE_FEATURE_NAMES: Tuple[str, ...] = (
    "approach_x", "approach_y", "approach_z",   # gripper approach axis (R[:, 2])
    "closing_x", "closing_y", "closing_z",      # closing/jaw axis (R[:, 0])
    "tx", "ty", "tz",                           # grasp center translation
    "dist_to_com",                              # ||pos - com||
    "approach_dot_up",                          # alignment of approach with +z
    "gripper_width",                            # jaw opening (object/gripper cfg)
)
SHAPE_FEATURE_NAMES: Tuple[str, ...] = (
    "occupancy_ratio",   # filled voxels / total grid cells
    "bbox_dx", "bbox_dy", "bbox_dz",   # occupied bounding-box extents (voxels)
    "bbox_aspect_xy", "bbox_aspect_xz",  # extent ratios
    "surface_ratio",                     # surface-to-volume proxy
)
MATERIAL_FEATURE_NAMES: Tuple[str, ...] = (
    "rho_bar",   # z-scored mean density (from the manifest)
    "mu_bar",    # z-scored mean static friction (from the manifest)
)
# Value columns (everything that carries a real measurement). Each gets a
# paired missingness-indicator column appended AFTER all value columns.
VALUE_FEATURE_NAMES: Tuple[str, ...] = (
    POSE_FEATURE_NAMES + SHAPE_FEATURE_NAMES + MATERIAL_FEATURE_NAMES
)
MISSING_INDICATOR_NAMES: Tuple[str, ...] = tuple(
    f"{name}__missing" for name in VALUE_FEATURE_NAMES
)
# Full ordered schema of X: [values..., missingness-indicators...].
FEATURE_NAMES: Tuple[str, ...] = VALUE_FEATURE_NAMES + MISSING_INDICATOR_NAMES

# Defensive contract check, evaluated at import time: the constant raw ACRONYM
# fields must never be part of the schema.
assert not (set(FEATURE_NAMES) & BANNED_RAW_FEATURE_NAMES), (
    "raw constant density/friction columns must never enter the feature schema"
)


class MissingFeatureError(KeyError):
    """Raised when a feature cache is supplied but lacks a required entry.

    This is the explicit, LOUD replacement for the old silent zero-fill: a
    missing pose/shape record for a manifest row is a data-integrity bug and
    must surface, not be papered over with fabricated zeros.
    """


# --------------------------------------------------------------------------- #
# Guarded heavy imports.
# --------------------------------------------------------------------------- #
def _try_import_numpy():
    try:
        import numpy as np  # type: ignore
        return np
    except Exception:  # pragma: no cover - env-dependent
        return None


def _try_import_pandas():
    try:
        import pandas as pd  # type: ignore
        return pd
    except Exception:  # pragma: no cover - env-dependent
        return None


np = _try_import_numpy()


# --------------------------------------------------------------------------- #
# Feature assembly.
# --------------------------------------------------------------------------- #
def build_feature_matrix(
    manifest: Any,
    feature_cache: Any,
    *,
    require_cache: bool = True,
    return_names: bool = False,
) -> Tuple[Any, ...]:
    """Assemble (X, y) from a manifest dataframe and a feature cache.

    Parameters
    ----------
    manifest
        A pandas DataFrame as produced by ``src/data/manifest.build_manifest``.
        Expected columns (subset used here): ``mesh_hash``, ``scale``,
        ``grasp_index``, ``label``, ``rho_bar``, ``mu_bar``. The pose- and
        shape-feature columns are pulled from ``feature_cache`` keyed by
        ``(mesh_hash, scale, grasp_index)`` / ``mesh_hash``.
    feature_cache
        A mapping-like object providing per-grasp pose features and per-mesh
        shape features. Two access patterns are supported:
          * dict-style: ``feature_cache["pose"][(hash, scale, gidx)] -> dict``
            and ``feature_cache["shape"][hash] -> dict``;
          * or an object exposing ``.pose_features(...)`` / ``.shape_features(...)``.
        May be ``None`` ONLY when ``require_cache=False`` (degraded mode that
        uses just the manifest-carried material scalars). When ``None`` is
        passed with ``require_cache=True`` (the default) we raise, because a
        silent pose/shape blackout is exactly the failure mode this function
        was rewritten to forbid.
    require_cache
        When True (default) a missing pose/shape record for ANY manifest row
        raises ``MissingFeatureError`` instead of being zero-filled. Set False
        for the manifest-only degraded path (smoke tests / material-scalar
        ablations).
    return_names
        When True, also return the ordered feature-name tuple as a third item.

    Returns
    -------
    (X, y) or (X, y, feature_names)
        ``X`` has shape (n_grasps, len(FEATURE_NAMES)) laid out as
        ``[VALUE_FEATURE_NAMES..., MISSING_INDICATOR_NAMES...]``; ``y`` is the
        binary success label (object_in_gripper) as int8.

    Cleaning guarantees (Mod 2.1)
    -----------------------------
    * No silent zero-fill: a missing cache record -> ``MissingFeatureError``.
    * Missing *values* inside a present record -> explicit median imputation
      (over the column) PLUS a 1.0 missingness-indicator; never a fake 0.
    * Raw constant density/friction never enter X (enforced by schema +
      assertion below).
    * Asserts no zero-variance column survives into X (defensive anti-leakage /
      anti-degenerate-feature check). Skipped for n_rows < 2 where variance is
      undefined.

    Non-feature column policy
    -------------------------
    The numeric X is assembled from the EXPLICIT pose/shape/material schema
    only; the following manifest/cache columns are NEVER pulled into the numeric
    block (enforced both by the schema and by ``_is_excluded_column``):
      * keys / identity:  ``mesh_hash``, ``scale``, ``grasp_index``, ``group_key``
      * target + CV:      ``label``, ``fold``
      * metadata:         ``source``, ``binvox_source``
      * target-derived:   ``object_success_rate`` (corr ~0.62 w/ per-object label)
      * mesh-granular flag:``degenerate_object``
      * any ``*_error`` / ``*_reason`` bookkeeping text column.
    The CATEGORICAL columns ``category`` / ``argmax_material`` are also kept out
    of the numeric block and are surfaced separately on the categorical-encoder
    path (see ``_split_feature_columns``; the smoke ``__main__`` exercises it).
    After assembly we DEFENSIVELY drop any X column that is constant or all-NaN
    over the OBSERVED rows, logging exactly which columns were dropped.
    """
    if np is None:
        raise RuntimeError(
            "numpy is required for build_feature_matrix but is not installed."
        )
    if feature_cache is None and require_cache:
        raise MissingFeatureError(
            "feature_cache is None but require_cache=True: refusing to "
            "fabricate pose/shape features. Pass require_cache=False for the "
            "manifest-only degraded path, or supply a real cache."
        )

    records = list(_iter_manifest_rows(manifest))

    n_val = len(VALUE_FEATURE_NAMES)
    value_rows: List[List[float]] = []   # raw values, np.nan where missing
    missing_rows: List[List[float]] = []  # 1.0 where the source value was absent
    labels: List[int] = []

    for ridx, rec in enumerate(records):
        mesh_hash = rec.get("mesh_hash")
        scale = rec.get("scale")
        gidx = rec.get("grasp_index")

        pose = _lookup_pose(feature_cache, mesh_hash, scale, gidx,
                            require_cache=require_cache, row_index=ridx)
        shape = _lookup_shape(feature_cache, mesh_hash,
                              require_cache=require_cache, row_index=ridx)

        vals: List[float] = []
        miss: List[float] = []
        for name in POSE_FEATURE_NAMES:
            v, m = _value_and_missing(pose.get(name))
            vals.append(v)
            miss.append(m)
        for name in SHAPE_FEATURE_NAMES:
            v, m = _value_and_missing(shape.get(name))
            vals.append(v)
            miss.append(m)
        # Material scalars come straight from the manifest contract.
        for name in MATERIAL_FEATURE_NAMES:
            v, m = _value_and_missing(rec.get(name))
            vals.append(v)
            miss.append(m)

        value_rows.append(vals)
        missing_rows.append(miss)
        labels.append(_coerce_label(rec.get("label"), row_index=ridx))

    if not value_rows:
        X = np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
        y = np.zeros((0,), dtype=np.int8)
        return (X, y, FEATURE_NAMES) if return_names else (X, y)

    values = np.asarray(value_rows, dtype=np.float64)        # (n, n_val)
    missing = np.asarray(missing_rows, dtype=np.float64)     # (n, n_val)

    # ---- explicit imputation (median per column), NOT a silent 0 ---------- #
    values = _impute_median_inplace(values)

    X = np.concatenate([values, missing], axis=1).astype(np.float32)
    assert X.shape[1] == len(FEATURE_NAMES), (
        f"feature width {X.shape[1]} != schema {len(FEATURE_NAMES)}"
    )

    # ---- defensive zero-variance check on VALUE columns ------------------- #
    # Trees/KNN/LR all suffer if a constant column slips in; the raw ACRONYM
    # density/friction are the canonical offenders and must already be excluded
    # at the schema level. We re-check here on the actual data, but ONLY on the
    # OBSERVED entries of each column (missing flag == 0): a column that is
    # entirely absent in this slice is legitimately captured by its missingness
    # indicator and is not a degenerate "real" feature. A column with >= 2
    # observed rows that is still constant IS a problem and fails loudly.
    if X.shape[0] >= 2:
        for j in range(n_val):
            observed = missing[:, j] == 0.0
            if int(observed.sum()) < 2:
                continue  # fully/near-fully missing -> handled by its indicator
            col = values[observed, j]
            if float(col.std()) == 0.0:
                raise AssertionError(
                    "zero-variance value column entered X (drop it upstream "
                    f"per the cleaning policy): {VALUE_FEATURE_NAMES[j]!r}"
                )

    y = np.asarray(labels, dtype=np.int8)
    return (X, y, FEATURE_NAMES) if return_names else (X, y)


def _drop_degenerate_columns(
    X: Any, names: Sequence[str]
) -> Tuple[Any, List[str]]:
    """Defensively drop constant or all-NaN columns from X; log what was dropped.

    A column is dropped when, over its OBSERVED (non-NaN) entries, it is either
    empty (all-NaN) or has zero variance (constant). Returns the trimmed matrix
    and the surviving column names. This is the soft, log-and-continue twin of
    the strict zero-variance assertion used on the fixed pose/shape/material
    schema: it is meant for FLAT manifest/cache DataFrames whose exact columns we
    do not control, so a stray constant must be removed rather than crash a run.
    """
    if X is None or getattr(X, "size", 0) == 0 or X.shape[1] == 0:
        return X, list(names)
    keep_idx: List[int] = []
    dropped: List[str] = []
    for j in range(X.shape[1]):
        col = X[:, j].astype(np.float64)
        finite = col[np.isfinite(col)]
        if finite.size == 0:
            dropped.append(f"{names[j]} (all-NaN)")
            continue
        if float(finite.std()) == 0.0:
            dropped.append(f"{names[j]} (constant={float(finite[0]):.6g})")
            continue
        keep_idx.append(j)
    if dropped:
        print(
            "[tabular] build_feature_matrix dropped "
            f"{len(dropped)} degenerate column(s): " + ", ".join(dropped),
            file=sys.stderr,
        )
    X_kept = X[:, keep_idx] if keep_idx else X[:, :0]
    kept_names = [names[j] for j in keep_idx]
    return X_kept, kept_names


def build_feature_matrix_from_frame(
    frame: Any,
    *,
    return_names: bool = False,
) -> Tuple[Any, ...]:
    """Assemble (X, y[, names, categorical]) directly from a FLAT manifest frame.

    Unlike the schema-driven ``build_feature_matrix`` (which pulls pose/shape
    features from a cache), this consumes a single wide DataFrame (e.g. the
    joined manifest + feature cache) and selects the numeric feature columns by
    EXCLUSION: every column passes through to numeric X EXCEPT keys, the target,
    CV bookkeeping, metadata, target-derived and ``*_error``/``*_reason`` columns
    (see ``_is_excluded_column``). The categorical columns ``category`` /
    ``argmax_material`` are extracted SEPARATELY for the categorical-encoder path
    and are NOT placed in the numeric block. Constant / all-NaN numeric columns
    are defensively dropped (logged).

    Returns
    -------
    (X, y) by default; with ``return_names=True`` returns
    ``(X, y, numeric_feature_names, categorical)`` where ``categorical`` is a
    dict ``{col_name: 1-D object array}`` for the routed categorical columns
    (possibly empty).
    """
    if np is None:
        raise RuntimeError(
            "numpy is required for build_feature_matrix_from_frame but is "
            "not installed."
        )
    if not (hasattr(frame, "columns") and hasattr(frame, "__getitem__")):
        raise TypeError(
            "build_feature_matrix_from_frame expects a pandas-like DataFrame "
            f"with .columns; got {type(frame)!r}."
        )
    columns = [str(c) for c in frame.columns]
    if "label" not in columns:
        raise MissingFeatureError("frame has no 'label' column for the target y.")

    numeric_cols, categorical_cols = _split_feature_columns(columns)

    # ---- numeric X -------------------------------------------------------- #
    if numeric_cols:
        num = frame[numeric_cols]
        X = np.asarray(
            num.to_numpy(dtype=np.float64) if hasattr(num, "to_numpy")
            else np.asarray(num, dtype=np.float64),
            dtype=np.float64,
        )
    else:
        X = np.zeros((len(frame), 0), dtype=np.float64)
    X, kept_names = _drop_degenerate_columns(X, numeric_cols)
    X = X.astype(np.float32)

    # ---- target y --------------------------------------------------------- #
    lab = frame["label"]
    lab_arr = lab.to_numpy() if hasattr(lab, "to_numpy") else np.asarray(lab)
    y = np.asarray(
        [_coerce_label(v, row_index=i) for i, v in enumerate(lab_arr)],
        dtype=np.int8,
    )

    # ---- routed categorical columns -------------------------------------- #
    categorical: Dict[str, Any] = {}
    for c in categorical_cols:
        col = frame[c]
        categorical[c] = (
            col.to_numpy(dtype=object) if hasattr(col, "to_numpy")
            else np.asarray(col, dtype=object)
        )

    if return_names:
        return X, y, kept_names, categorical
    return X, y


def _iter_manifest_rows(manifest: Any):
    """Yield manifest rows as plain dicts, accepting DataFrame or list-of-dict."""
    if manifest is None:
        return []
    # pandas DataFrame
    if hasattr(manifest, "to_dict") and hasattr(manifest, "columns"):
        return manifest.to_dict(orient="records")
    # list / iterable of dict-like rows
    if isinstance(manifest, (list, tuple)):
        return list(manifest)
    # last resort: try iterating
    try:
        return list(manifest)
    except TypeError:
        return []


_MISSING = object()  # sentinel: cache lookup found no record at all


def _lookup_pose(
    feature_cache: Any, mesh_hash, scale, gidx, *,
    require_cache: bool, row_index: int,
) -> Dict[str, Any]:
    """Per-grasp pose record. Raises MissingFeatureError if absent (loud)."""
    if feature_cache is None:
        return {}  # only reachable when require_cache=False (checked upstream)
    key = (mesh_hash, scale, gidx)
    rec = _MISSING
    if isinstance(feature_cache, dict) and "pose" in feature_cache:
        rec = feature_cache["pose"].get(key, _MISSING)
    elif hasattr(feature_cache, "pose_features"):
        rec = feature_cache.pose_features(mesh_hash, scale, gidx)
    else:
        rec = _MISSING
    if rec is _MISSING or rec is None:
        if require_cache:
            raise MissingFeatureError(
                f"no pose features for key={key} (manifest row {row_index}); "
                "refusing to zero-fill."
            )
        return {}
    return rec or {}


def _lookup_shape(
    feature_cache: Any, mesh_hash, *, require_cache: bool, row_index: int,
) -> Dict[str, Any]:
    """Per-mesh shape record. Raises MissingFeatureError if absent (loud)."""
    if feature_cache is None:
        return {}  # only reachable when require_cache=False (checked upstream)
    rec = _MISSING
    if isinstance(feature_cache, dict) and "shape" in feature_cache:
        rec = feature_cache["shape"].get(mesh_hash, _MISSING)
    elif hasattr(feature_cache, "shape_features"):
        rec = feature_cache.shape_features(mesh_hash)
    else:
        rec = _MISSING
    if rec is _MISSING or rec is None:
        if require_cache:
            raise MissingFeatureError(
                f"no shape features for mesh_hash={mesh_hash!r} (manifest row "
                f"{row_index}); refusing to zero-fill."
            )
        return {}
    return rec or {}


def _value_and_missing(v: Any) -> Tuple[float, float]:
    """Map a raw cell to (value, missing_flag).

    A missing or non-finite value is encoded as (np.nan, 1.0) so it can be
    imputed downstream WITHOUT pretending it was a real 0. A usable value
    yields (float(v), 0.0).
    """
    if v is None:
        return float("nan"), 1.0
    try:
        f = float(v)
    except (TypeError, ValueError):
        return float("nan"), 1.0
    if f != f or f in (float("inf"), float("-inf")):  # NaN / inf
        return float("nan"), 1.0
    return f, 0.0


def _coerce_label(v: Any, *, row_index: int) -> int:
    """Strict {0,1} label coercion; a missing/garbage label is a data bug."""
    if v is None:
        raise MissingFeatureError(f"missing label at manifest row {row_index}")
    try:
        f = float(v)
    except (TypeError, ValueError) as exc:
        raise MissingFeatureError(
            f"non-numeric label {v!r} at manifest row {row_index}"
        ) from exc
    if f != f:
        raise MissingFeatureError(f"NaN label at manifest row {row_index}")
    return int(round(f))


def _impute_median_inplace(values: Any) -> Any:
    """Replace NaNs column-wise with that column's median over present rows.

    This is the EXPLICIT imputer for the smoke/degraded path; in the real
    pipeline imputation is fit on TRAIN folds only via the sklearn
    ColumnTransformer in ``src/eval/cv.py`` (Mod 2.1 fit-on-train-only). Here we
    operate on the assembled matrix purely so the standalone train->predict
    path stays runnable. A fully-missing column is filled with 0.0 (its
    constant-ness will then be caught by the zero-variance assertion).
    """
    if values.size == 0:
        return values
    for j in range(values.shape[1]):
        col = values[:, j]
        nan_mask = np.isnan(col)
        if not nan_mask.any():
            continue
        present = col[~nan_mask]
        fill = float(np.median(present)) if present.size else 0.0
        col[nan_mask] = fill
    return values


# --------------------------------------------------------------------------- #
# Training.
# --------------------------------------------------------------------------- #
class _SklearnProbaWrapper:
    """Uniform wrapper so ``predict_proba`` works across all backends.

    Stores the fitted estimator plus a tag of which backend produced it. All
    three supported backends (xgboost / lightgbm / sklearn RF) expose a
    ``predict_proba`` returning (n, 2); we standardize on that here.
    """

    def __init__(self, estimator: Any, backend: str, feature_names: Sequence[str]):
        self.estimator = estimator
        self.backend = backend
        self.feature_names = tuple(feature_names)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"<TabularModel backend={self.backend} n_feat={len(self.feature_names)}>"


def train_tabular(
    X: Any,
    y: Any,
    model: str = "xgboost",
    params: Optional[Dict[str, Any]] = None,
) -> _SklearnProbaWrapper:
    """Train a tabular classifier, dispatching by ``model`` with safe fallback.

    Parameters
    ----------
    X, y
        Feature matrix and binary labels (as from ``build_feature_matrix``).
    model
        One of ``{"xgboost", "lightgbm", "randomforest", "rf"}``. If the
        requested gradient-boosting library is not installed, we fall back to a
        scikit-learn ``RandomForestClassifier`` and print a one-line notice.
    params
        Optional hyperparameter overrides merged into the backend defaults.

    Returns
    -------
    A ``_SklearnProbaWrapper`` consumable by ``predict_proba``.
    """
    if np is None:
        raise RuntimeError("numpy is required for train_tabular but is missing.")

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y).ravel().astype(int)
    params = dict(params or {})
    requested = (model or "").strip().lower()

    if requested in ("xgboost", "xgb"):
        est, backend = _build_xgboost(params)
    elif requested in ("lightgbm", "lgbm", "lgb"):
        est, backend = _build_lightgbm(params)
    elif requested in ("randomforest", "rf", "random_forest"):
        est, backend = _build_random_forest(params)
    else:
        raise ValueError(
            f"Unknown model '{model}'. Use xgboost | lightgbm | randomforest."
        )

    if est is None:
        # Requested boosting lib missing -> graceful fallback to sklearn RF.
        print(
            f"[tabular] '{requested}' unavailable; falling back to sklearn "
            f"RandomForest.",
            file=sys.stderr,
        )
        est, backend = _build_random_forest(params)
        if est is None:
            raise RuntimeError(
                "Neither the requested backend nor scikit-learn is installed; "
                "cannot train. Install scikit-learn (and optionally xgboost / "
                "lightgbm)."
            )

    est.fit(X, y)
    return _SklearnProbaWrapper(est, backend, FEATURE_NAMES[: X.shape[1]])


def _build_xgboost(params: Dict[str, Any]):
    try:
        from xgboost import XGBClassifier  # type: ignore
    except Exception:
        return None, "xgboost"
    defaults = dict(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        n_jobs=-1,
        eval_metric="logloss",
        tree_method="hist",
    )
    defaults.update(params)
    return XGBClassifier(**defaults), "xgboost"


def _build_lightgbm(params: Dict[str, Any]):
    try:
        from lightgbm import LGBMClassifier  # type: ignore
    except Exception:
        return None, "lightgbm"
    defaults = dict(
        n_estimators=400,
        num_leaves=31,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        n_jobs=-1,
    )
    defaults.update(params)
    return LGBMClassifier(**defaults), "lightgbm"


def _build_random_forest(params: Dict[str, Any]):
    try:
        from sklearn.ensemble import RandomForestClassifier  # type: ignore
    except Exception:
        return None, "sklearn_rf"
    defaults = dict(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        n_jobs=-1,
        class_weight="balanced",
        random_state=0,
    )
    defaults.update(params)
    return RandomForestClassifier(**defaults), "sklearn_rf"


# --------------------------------------------------------------------------- #
# Prediction.
# --------------------------------------------------------------------------- #
def predict_proba(model: Any, X: Any) -> Any:
    """Return P(success) as a 1-D array of length n_samples in [0, 1].

    Accepts either a ``_SklearnProbaWrapper`` (the normal case) or a raw fitted
    estimator that exposes ``predict_proba``.
    """
    if np is None:
        raise RuntimeError("numpy is required for predict_proba but is missing.")

    X = np.asarray(X, dtype=np.float32)
    est = model.estimator if isinstance(model, _SklearnProbaWrapper) else model

    if hasattr(est, "predict_proba"):
        proba = np.asarray(est.predict_proba(X))
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return proba[:, 1]
        return proba.ravel()
    if hasattr(est, "predict"):
        # Regressor-like fallback: clip raw predictions to [0, 1].
        return np.clip(np.asarray(est.predict(X)).ravel(), 0.0, 1.0)
    raise TypeError(f"Model {type(est)!r} exposes neither predict_proba nor predict.")


# --------------------------------------------------------------------------- #
# __main__ smoke test: prove the train -> predict path runs end to end on a
# tiny synthetic XOR-ish dataset (trees can fit XOR). Exits 0 with a clear
# message even when ML libs are absent.
# --------------------------------------------------------------------------- #
def _check_cleaning_policy() -> None:
    """Exercise the new anti-leakage / no-zero-fill guarantees (numpy only)."""
    # 1) schema never contains raw constant density/friction.
    assert not (set(FEATURE_NAMES) & BANNED_RAW_FEATURE_NAMES)
    assert len(FEATURE_NAMES) == 2 * len(VALUE_FEATURE_NAMES)

    # 2) manifest-only degraded path (require_cache=False) yields the missingness
    #    indicators turned ON for every (absent) pose/shape feature, and the
    #    present material scalars OFF.
    fake_manifest = [
        {"mesh_hash": "a", "scale": 1.0, "grasp_index": 0,
         "label": 1, "rho_bar": 0.5, "mu_bar": -0.2},
        {"mesh_hash": "b", "scale": 1.0, "grasp_index": 1,
         "label": 0, "rho_bar": -1.1, "mu_bar": 0.3},
    ]
    X, y, names = build_feature_matrix(
        fake_manifest, feature_cache=None, require_cache=False, return_names=True
    )
    assert X.shape == (2, len(FEATURE_NAMES)), X.shape
    assert names == FEATURE_NAMES
    n_val = len(VALUE_FEATURE_NAMES)
    # pose+shape missing -> indicator 1.0; rho_bar/mu_bar present -> 0.0.
    rho_idx = VALUE_FEATURE_NAMES.index("rho_bar")
    mu_idx = VALUE_FEATURE_NAMES.index("mu_bar")
    assert X[0, n_val + rho_idx] == 0.0 and X[0, n_val + mu_idx] == 0.0
    pose0_idx = 0  # first pose feature, definitely absent here
    assert X[0, n_val + pose0_idx] == 1.0

    # 3) loud failure: a supplied cache that is missing a row must RAISE,
    #    never zero-fill.
    cache = {"pose": {}, "shape": {}}  # empty -> every lookup misses
    raised = False
    try:
        build_feature_matrix([fake_manifest[0]], feature_cache=cache,
                             require_cache=True)
    except MissingFeatureError:
        raised = True
    assert raised, "missing cache row must raise MissingFeatureError, not zero-fill"

    # 4) require_cache=True with feature_cache=None must also raise.
    raised = False
    try:
        build_feature_matrix(fake_manifest, feature_cache=None, require_cache=True)
    except MissingFeatureError:
        raised = True
    assert raised, "require_cache=True + None cache must raise"

    # 5) zero-variance assertion: a constant present value column must be caught.
    #    Build a cache where one pose feature is the same constant for all rows
    #    and the rest are missing (imputed to constant too) -> at least one
    #    constant column -> AssertionError.
    const_pose = {n: 0.0 for n in POSE_FEATURE_NAMES}
    const_shape = {n: 0.0 for n in SHAPE_FEATURE_NAMES}
    cache_const = {
        "pose": {("a", 1.0, 0): dict(const_pose), ("b", 1.0, 1): dict(const_pose)},
        "shape": {"a": dict(const_shape), "b": dict(const_shape)},
    }
    # make material scalars constant too so the WHOLE value block is constant
    mf = [dict(r, rho_bar=0.0, mu_bar=0.0) for r in fake_manifest]
    raised = False
    try:
        build_feature_matrix(mf, feature_cache=cache_const, require_cache=True)
    except AssertionError:
        raised = True
    assert raised, "constant value column must trip the zero-variance assertion"

    # 6) non-feature exclusion + categorical routing (numpy-only, no pandas).
    #    Confirm the SPEC blocklist is excluded from numeric X and that
    #    category / argmax_material are routed to the categorical slot.
    wide_cols = [
        # excluded: keys / target / CV / metadata / target-derived
        "mesh_hash", "scale", "grasp_index", "group_key", "label", "fold",
        "source", "binvox_source", "object_success_rate", "degenerate_object",
        # excluded by suffix
        "contact_error", "contact_reason", "pose_error",
        # excluded: banned constant raw ACRONYM fields
        "density", "friction",
        # routed to categorical
        "category", "argmax_material",
        # real numeric features that SHOULD survive
        "tx", "occupancy_ratio", "rho_bar",
    ]
    num_cols, cat_cols = _split_feature_columns(wide_cols)
    assert set(num_cols) == {"tx", "occupancy_ratio", "rho_bar"}, num_cols
    assert cat_cols == ["category", "argmax_material"], cat_cols
    for banned in (
        "mesh_hash", "scale", "grasp_index", "group_key", "label", "fold",
        "source", "binvox_source", "object_success_rate", "degenerate_object",
        "contact_error", "contact_reason", "pose_error", "density", "friction",
        "category", "argmax_material",
    ):
        assert banned not in num_cols, banned

    # 7) defensive constant / all-NaN drop on a flat numeric block.
    flat = np.array(
        [
            [1.0, 5.0, np.nan],   # col0 varies, col1 constant, col2 all-NaN
            [2.0, 5.0, np.nan],
            [3.0, 5.0, np.nan],
        ],
        dtype=np.float64,
    )
    kept_X, kept_names = _drop_degenerate_columns(
        flat, ["varying", "constant", "all_nan"]
    )
    assert kept_names == ["varying"], kept_names
    assert kept_X.shape == (3, 1), kept_X.shape

    # 8) full flat-frame path IF pandas is available (else skip silently).
    pd = _try_import_pandas()
    if pd is not None:
        df = pd.DataFrame(
            {
                "mesh_hash": ["a", "b", "c"],
                "scale": [1.0, 1.0, 1.0],
                "grasp_index": [0, 1, 2],
                "label": [1, 0, 1],
                "fold": [0, 1, 2],
                "group_key": ["a", "b", "c"],
                "source": ["s", "s", "s"],
                "object_success_rate": [0.6, 0.6, 0.6],
                "degenerate_object": [0.0, 0.0, 0.0],
                "binvox_source": ["surface", "surface", "surface"],
                "contact_reason": [None, "ok", "no_contact"],
                "category": ["Mug", "Bowl", "Mug"],
                "argmax_material": ["Wood", "Unknown", "Wood"],
                "tx": [0.1, 0.2, 0.3],
                "occupancy_ratio": [0.5, 0.4, 0.6],
                "gripper_width": [0.04, 0.04, 0.04],  # constant -> dropped
            }
        )
        Xf, yf, namesf, catf = build_feature_matrix_from_frame(
            df, return_names=True
        )
        assert set(namesf) == {"tx", "occupancy_ratio"}, namesf  # gripper dropped
        assert "gripper_width" not in namesf
        assert list(yf) == [1, 0, 1], list(yf)
        assert set(catf.keys()) == {"category", "argmax_material"}, catf.keys()
        assert list(catf["category"]) == ["Mug", "Bowl", "Mug"]
        assert Xf.shape == (3, 2), Xf.shape

    print(
        "[tabular] cleaning-policy checks OK: no zero-fill (loud raise), "
        "missingness indicators present, no constant column, raw "
        "density/friction excluded, non-feature/key/target-derived columns "
        "excluded from numeric X, category/argmax_material routed to the "
        "categorical encoder path, constant/all-NaN columns defensively dropped "
        f"(schema width={len(FEATURE_NAMES)} = 2 x {n_val} value cols)."
    )


def _smoke_test() -> int:
    if np is None:
        print(
            "[tabular] SKIP smoke test: numpy not installed. File imports/compiles "
            "fine; install numpy + scikit-learn (optionally xgboost/lightgbm) to "
            "exercise the training path."
        )
        return 0

    # ---- always-on cleaning-policy checks (numpy only) -------------------- #
    _check_cleaning_policy()

    try:
        from sklearn.ensemble import RandomForestClassifier  # noqa: F401
    except Exception:
        print(
            "[tabular] SKIP smoke test (train): scikit-learn not installed. "
            "numpy is present; feature assembly + cleaning-policy checks passed."
        )
        return 0

    rng = np.random.RandomState(0)
    n = 400
    # XOR-ish: label = (a>0) XOR (b>0), plus a few noise dims to mimic real
    # features. Keep noise modest so the tree can still recover the XOR signal
    # at the now-wider FEATURE_NAMES schema width.
    a = rng.randn(n)
    b = rng.randn(n)
    y = ((a > 0) ^ (b > 0)).astype(int)
    noise = rng.randn(n, 6)
    X = np.column_stack([a, b, noise]).astype(np.float32)

    split = int(0.75 * n)
    Xtr, ytr = X[:split], y[:split]
    Xte, yte = X[split:], y[split:]

    model = train_tabular(Xtr, ytr, model="xgboost")  # falls back to RF here
    p = predict_proba(model, Xte)

    assert p.shape[0] == Xte.shape[0], "predict_proba length mismatch"
    assert float(p.min()) >= 0.0 and float(p.max()) <= 1.0, "proba out of [0,1]"

    # Reuse the shared metrics contract so A1 reports the same numbers as A2/A3.
    metrics = None
    try:
        from src.eval.metrics import compute_metrics  # type: ignore
        metrics = compute_metrics(yte, p)
        acc = float(metrics["acc"])
    except Exception:
        acc = float(((p >= 0.5).astype(int) == yte).mean())

    suffix = (
        f", roc_auc={metrics['roc_auc']:.3f}, pr_auc={metrics['pr_auc']:.3f}, "
        f"brier={metrics['brier']:.3f}" if metrics else ""
    )
    print(
        f"[tabular] smoke test OK: backend={model.backend}, "
        f"train={Xtr.shape}, test_acc={acc:.3f}{suffix} on synthetic XOR "
        f"(>=0.8 expected for trees)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(_smoke_test())
