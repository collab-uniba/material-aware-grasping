"""Data-cleaning pipeline for the grasp-success dataset (ShapeNetSem / ACRONYM).

Owner: Shared (data/eval layer = the Antonio <-> Michele contract). Every model
(foundation models A1/A2/A3 and the novel hybrid) consumes cleaned features
through this module so the fairness contract holds: identical cleaning, identical
leakage policy, identical column drops.

This implements the CLEANING PLAN. Each function is PURE (no global state, never
mutates its input DataFrame) and returns -- alongside any cleaned data -- a
``CleaningReport`` describing exactly what it did, so the docs can quote it and
the team can audit every drop/flag.

Functions
---------
- drop_constant_columns        : remove zero-variance cols (Mod 2.1 leakage hygiene)
                                  -- this is where ACRONYM's constant raw
                                  density=150 / friction=1.0 fields are killed.
- fit_imputer / apply_imputer  : explicit missing-value policy, FIT ON TRAIN ONLY,
                                  median (trees) / mean (linear); NO silent zero-fill.
- add_missingness_indicators   : add a `<col>__missing` flag column per chosen col.
- detect_empty_binvox          : flag objects whose shape block is all-zero
                                  (disguised missing; Mod 2.1 data quality).
- flag_degenerate_objects      : flag objects with object_success_rate ~0 or ~1
                                  (trivially memorizable; keep but report).
- near_duplicate_groups        : cluster near-duplicate meshes on a binvox
                                  fingerprint and force them into the SAME group
                                  key (extends `mesh_hash` -> `group_key`) so the
                                  splitter cannot leak duplicates across folds.
- screen_outliers              : robust (IQR / robust z) outlier screen fitted on
                                  TRAIN ONLY; winsorize (clip) rather than delete.
- class_balance_report         : per-fold / per-material class balance check
                                  (Mod 4 imbalance -> PR-AUC/Brier/class weights).
- encode_categoricals          : one-hot categoricals (or physics rho/mu), fit on
                                  train only, for non-tree models (Mod 5/6).

Why these anchor to the course (quoted in docs/06_*):
  Mod 2.1 Model Selection & Validation : leakage hygiene, fit-on-train-only,
                                         data quality, near-duplicate grouping.
  Mod 4   Classification               : class-balance reporting / imbalance.
  Mod 5   Nearest Neighbors            : scaling+encoding required (distance).
  Mod 6   Logistic Regression          : mean-impute + one-hot for linear models.
  Mod 7   CART                         : median-impute, no scaling needed (trees).

Heavy deps (numpy / pandas) are GUARDED: this file imports and py_compiles with
neither installed, and the ``__main__`` smoke test prints a clear message and
exits 0 when a required lib is missing.

Run the smoke test (per codebase convention):
    cd <repo root> && PYTHONPATH=<repo root> \
        /tmp/h5env/bin/python -m src.data.cleaning
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, TYPE_CHECKING

# ---------------------------------------------------------------------------
# Guarded heavy imports. Keep references (possibly None) at module scope so the
# file always compiles; runtime helpers re-check and raise/skip cleanly.
# ---------------------------------------------------------------------------
try:  # numpy
    import numpy as np  # type: ignore
except Exception:  # pragma: no cover - environment without numpy
    np = None  # type: ignore

try:  # pandas
    import pandas as pd  # type: ignore
except Exception:  # pragma: no cover - environment without pandas
    pd = None  # type: ignore

# Optional: reuse the shared metrics for the balance report's headline summary.
try:  # pragma: no cover - exercised only when numpy present
    from src.eval.metrics import compute_metrics as _compute_metrics  # type: ignore
except Exception:  # pragma: no cover - relative/local fallback or missing numpy
    try:
        from ..eval.metrics import compute_metrics as _compute_metrics  # type: ignore
    except Exception:
        _compute_metrics = None  # type: ignore

if TYPE_CHECKING:  # for type hints only; never executed at runtime
    import pandas as pd  # noqa: F401

# ---------------------------------------------------------------------------
# Canonical column names (match manifest.py / splits.py contract).
# ---------------------------------------------------------------------------
GROUP_COL = "mesh_hash"
GROUP_KEY_COL = "group_key"      # extended group key (mesh_hash + dup cluster)
FOLD_COL = "fold"
LABEL_COL = "label"
MATERIAL_COL = "argmax_material"
CATEGORY_COL = "category"
SUCCESS_RATE_COL = "object_success_rate"
MISSING_SUFFIX = "__missing"

# Raw ACRONYM physics fields that are zero-variance (constant for ALL objects:
# density=150, friction=1.0). They MUST never enter X; we name them so
# drop_constant_columns can assert they are gone even if a future cache adds them.
KNOWN_CONSTANT_RAW_FIELDS = (
    "raw_density",
    "raw_friction",
    "density",
    "friction",
)

# Shape-block feature keys (from features.binvox_shape_features). An object whose
# entire shape block is zero is an empty/disguised-missing binvox.
SHAPE_FEATURE_KEYS = (
    "n_voxels",
    "occupancy_ratio",
    "bbox_dx", "bbox_dy", "bbox_dz",
    "bbox_aspect_xy", "bbox_aspect_xz", "bbox_aspect_yz",
    "extent_ratio_minmax", "bbox_fill_ratio",
    "surface_voxels", "surface_ratio",
    "pa_extent_0", "pa_extent_1", "pa_extent_2",
    "pa_aniso_01", "pa_aniso_02", "pa_aniso_12",
)


def _require(lib, name: str) -> None:
    """Raise a clear ImportError if a hard dependency is missing."""
    if lib is None:
        raise ImportError(
            f"cleaning.py needs '{name}' for this operation but it is not "
            f"installed. Install it (e.g. `pip install {name}`) and retry."
        )


# ===========================================================================
# CleaningReport
# ===========================================================================
@dataclass
class CleaningReport:
    """Structured, serialisable record of a single cleaning step.

    Every public cleaning function returns one of these (sometimes alongside a
    transformed DataFrame / fitted state) so the pipeline is fully auditable and
    the docs can quote concrete numbers. `to_dict()` makes it JSON-friendly.
    """

    step: str
    course_anchor: str = ""
    n_rows_in: int = 0
    n_rows_out: int = 0
    dropped_columns: List[str] = field(default_factory=list)
    added_columns: List[str] = field(default_factory=list)
    flagged_rows: int = 0
    details: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "course_anchor": self.course_anchor,
            "n_rows_in": self.n_rows_in,
            "n_rows_out": self.n_rows_out,
            "dropped_columns": list(self.dropped_columns),
            "added_columns": list(self.added_columns),
            "flagged_rows": self.flagged_rows,
            "details": dict(self.details),
            "warnings": list(self.warnings),
        }


# ===========================================================================
# 1. drop_constant_columns  (Mod 2.1 -- leakage / dead-feature hygiene)
# ===========================================================================
def drop_constant_columns(
    df: "pd.DataFrame",
    protect: Sequence[str] = (
        GROUP_COL, GROUP_KEY_COL, FOLD_COL, LABEL_COL,
        MATERIAL_COL, CATEGORY_COL,
    ),
    extra_known_constants: Sequence[str] = KNOWN_CONSTANT_RAW_FIELDS,
) -> Tuple["pd.DataFrame", CleaningReport]:
    """Remove zero-variance columns; this is where ACRONYM's constant raw
    density=150 / friction=1.0 fields die.

    A numeric column is "constant" if it has <= 1 distinct non-NaN value. A
    column listed in `extra_known_constants` is dropped even if missing-value
    NaNs make it look like it has 2 "values" -- those raw fields are documented
    zero-variance and must never enter X.

    `protect` columns (keys, labels, group/fold, categoricals consumed by the
    encoder) are NEVER dropped even if currently constant in a tiny subset.

    Returns (df_without_constants, report). Input is not mutated.
    """
    _require(pd, "pandas")
    report = CleaningReport(
        step="drop_constant_columns",
        course_anchor="Mod 2.1 Model Selection & Validation (leakage / dead-feature hygiene)",
        n_rows_in=len(df),
    )
    protect_set = set(protect)
    drop: List[str] = []
    for col in df.columns:
        if col in protect_set:
            continue
        series = df[col]
        # Force-drop documented constant raw fields regardless of nunique.
        if col in set(extra_known_constants):
            drop.append(col)
            report.details[col] = "forced (known zero-variance raw field)"
            continue
        nun = int(series.nunique(dropna=True))
        if nun <= 1:
            drop.append(col)
            report.details[col] = f"nunique={nun}"

    out = df.drop(columns=drop)
    report.dropped_columns = drop
    report.n_rows_out = len(out)

    # Hard assertion (per spec): no known constant raw field may survive.
    leaked = [c for c in extra_known_constants if c in out.columns]
    if leaked:
        raise AssertionError(
            f"drop_constant_columns failed: known zero-variance raw fields "
            f"still present: {leaked}"
        )
    return out, report


# ===========================================================================
# 2. Missing-value policy  (Mod 6 mean / Mod 7 median; fit-on-train-only)
# ===========================================================================
def add_missingness_indicators(
    df: "pd.DataFrame",
    columns: Sequence[str],
) -> Tuple["pd.DataFrame", CleaningReport]:
    """Add a binary `<col>__missing` indicator (1.0 where NaN) for each column.

    Missingness can itself be predictive; we encode it explicitly rather than
    let imputation erase the signal. Indicators are computed BEFORE imputation
    so they record the true pattern. Skips columns that have no missing values
    (no point adding an all-zero feature -> it would be dropped as constant).
    """
    _require(pd, "pandas")
    report = CleaningReport(
        step="add_missingness_indicators",
        course_anchor="Mod 2.1 (explicit missing-value policy, no silent fill)",
        n_rows_in=len(df),
    )
    out = df.copy()
    added: List[str] = []
    for col in columns:
        if col not in out.columns:
            report.warn(f"column '{col}' absent; skipped indicator.")
            continue
        mask = out[col].isna()
        n_missing = int(mask.sum())
        if n_missing == 0:
            continue
        ind = f"{col}{MISSING_SUFFIX}"
        out[ind] = mask.astype("float64")
        added.append(ind)
        report.details[ind] = n_missing
    report.added_columns = added
    report.n_rows_out = len(out)
    return out, report


def fit_imputer(
    df: "pd.DataFrame",
    columns: Sequence[str],
    model_kind: str = "tree",
    fail_on_all_nan: bool = True,
) -> Tuple[Dict[str, float], CleaningReport]:
    """Fit an explicit per-column imputer on TRAIN rows only (Mod 2.1).

    Strategy follows the model family:
        - "tree"   -> median  (CART / forests; robust, scale-free)
        - "linear" / "knn" -> mean (logistic regression, NN with scaling)

    Returns (fill_values, report). `fill_values` is {col: value}; apply it with
    `apply_imputer`. NOTHING is filled with a silent zero -- if a column is
    entirely NaN we raise (fail loudly) unless `fail_on_all_nan=False`, in which
    case we record a warning and fall back to 0.0 (documented, never silent).
    """
    _require(pd, "pandas")
    _require(np, "numpy")
    strategy = "median" if model_kind == "tree" else "mean"
    report = CleaningReport(
        step="fit_imputer",
        course_anchor=(
            "Mod 7 CART (median) / Mod 6 LogReg (mean) -- fit on train fold only"
        ),
        n_rows_in=len(df),
        details={"strategy": strategy, "model_kind": model_kind},
    )
    fill: Dict[str, float] = {}
    for col in columns:
        if col not in df.columns:
            report.warn(f"column '{col}' absent; skipped imputation.")
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        valid = series.dropna()
        if len(valid) == 0:
            if fail_on_all_nan:
                raise ValueError(
                    f"fit_imputer: column '{col}' is entirely missing on the "
                    f"train fold; refusing to silently zero-fill. Fix the "
                    f"feature cache or exclude this column."
                )
            report.warn(f"column '{col}' all-NaN on train; fallback fill=0.0.")
            fill[col] = 0.0
            continue
        fill[col] = float(valid.median() if strategy == "median" else valid.mean())
    report.details["fill_values"] = dict(fill)
    report.n_rows_out = len(df)
    return fill, report


def apply_imputer(
    df: "pd.DataFrame",
    fill_values: Dict[str, float],
) -> Tuple["pd.DataFrame", CleaningReport]:
    """Apply previously-fitted `fill_values` (from `fit_imputer`) to any split.

    This is the second half of the fit-on-train-only contract: call `fit_imputer`
    on the TRAIN fold, then `apply_imputer` on train AND test with the SAME
    values. Returns (df_imputed, report). Input is not mutated.
    """
    _require(pd, "pandas")
    report = CleaningReport(
        step="apply_imputer",
        course_anchor="Mod 2.1 (apply train-fitted fill to val/test -> no leakage)",
        n_rows_in=len(df),
    )
    out = df.copy()
    n_filled_total = 0
    for col, val in fill_values.items():
        if col not in out.columns:
            report.warn(f"column '{col}' absent at apply time; skipped.")
            continue
        coerced = pd.to_numeric(out[col], errors="coerce")
        n_missing = int(coerced.isna().sum())
        n_filled_total += n_missing
        out[col] = coerced.fillna(val)
        if n_missing:
            report.details[col] = {"filled": n_missing, "value": val}
    report.flagged_rows = n_filled_total
    report.n_rows_out = len(out)
    return out, report


# ===========================================================================
# 3. detect_empty_binvox  (Mod 2.1 -- disguised-missing data quality)
# ===========================================================================
def detect_empty_binvox(
    df: "pd.DataFrame",
    shape_columns: Optional[Sequence[str]] = None,
    flag_col: str = "empty_binvox",
    drop: bool = False,
) -> Tuple["pd.DataFrame", CleaningReport]:
    """Flag (or drop) rows whose entire shape block is all-zero.

    features.binvox_shape_features returns an all-zero block for empty/unreadable
    models -- a disguised missing value. We detect it by checking whether every
    present shape feature is (numerically) zero for that row.

    Adds a float `flag_col` (1.0 = empty). If `drop=True`, empty rows are removed
    instead. `shape_columns` defaults to the intersection of SHAPE_FEATURE_KEYS
    with the DataFrame's columns. Returns (df, report).
    """
    _require(pd, "pandas")
    _require(np, "numpy")
    report = CleaningReport(
        step="detect_empty_binvox",
        course_anchor="Mod 2.1 (disguised-missing detection / data quality)",
        n_rows_in=len(df),
    )
    if shape_columns is None:
        shape_columns = [c for c in SHAPE_FEATURE_KEYS if c in df.columns]
    else:
        shape_columns = [c for c in shape_columns if c in df.columns]

    out = df.copy()
    if not shape_columns:
        report.warn("no shape-feature columns present; nothing to check.")
        out[flag_col] = 0.0
        report.added_columns = [flag_col]
        report.n_rows_out = len(out)
        return out, report

    block = out[shape_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    # "Empty" == every shape feature is zero (use n_voxels primarily if present).
    if "n_voxels" in shape_columns:
        empty_mask = block["n_voxels"].abs() < 1e-12
    else:
        empty_mask = (block.abs() < 1e-12).all(axis=1)

    n_empty = int(empty_mask.sum())
    report.flagged_rows = n_empty
    report.details["shape_columns_checked"] = list(shape_columns)
    report.details["n_empty"] = n_empty
    if GROUP_COL in out.columns:
        report.details["n_empty_objects"] = int(
            out.loc[empty_mask.values, GROUP_COL].nunique()
        )

    if drop:
        out = out.loc[~empty_mask.values].reset_index(drop=True)
        report.details["action"] = "dropped"
    else:
        out[flag_col] = empty_mask.astype("float64").values
        report.added_columns = [flag_col]
        report.details["action"] = "flagged"
    report.n_rows_out = len(out)
    return out, report


# ===========================================================================
# 4. flag_degenerate_objects  (Mod 4 -- trivially memorizable objects)
# ===========================================================================
def flag_degenerate_objects(
    df: "pd.DataFrame",
    success_rate_col: str = SUCCESS_RATE_COL,
    flag_col: str = "degenerate_object",
    low: float = 0.02,
    high: float = 0.98,
) -> Tuple["pd.DataFrame", CleaningReport]:
    """Flag objects whose object_success_rate is ~0 or ~1 (KEEP, but report).

    Such objects are trivially classifiable (every grasp shares the label), so
    they inflate accuracy without testing generalisation; we keep them (dropping
    would bias the distribution) but flag them so the eval can report metrics
    with and without them. Returns (df_with_flag, report).
    """
    _require(pd, "pandas")
    report = CleaningReport(
        step="flag_degenerate_objects",
        course_anchor="Mod 4 Classification (trivially-memorizable / imbalance)",
        n_rows_in=len(df),
    )
    out = df.copy()
    if success_rate_col not in out.columns:
        report.warn(f"'{success_rate_col}' absent; cannot flag degeneracy.")
        out[flag_col] = 0.0
        report.added_columns = [flag_col]
        report.n_rows_out = len(out)
        return out, report

    rate = pd.to_numeric(out[success_rate_col], errors="coerce")
    mask = (rate <= low) | (rate >= high)
    mask = mask.fillna(False)
    out[flag_col] = mask.astype("float64")
    report.added_columns = [flag_col]
    report.flagged_rows = int(mask.sum())
    if GROUP_COL in out.columns:
        report.details["n_degenerate_objects"] = int(
            out.loc[mask.values, GROUP_COL].nunique()
        )
    report.details["thresholds"] = {"low": low, "high": high}
    report.n_rows_out = len(out)
    return out, report


# ===========================================================================
# 5. near_duplicate_groups  (Mod 2.1 -- leakage: near-dup meshes same fold)
# ===========================================================================
def _fingerprint_quantize(values: "Iterable[float]", n_bits: int) -> str:
    """Quantise a feature vector into a short hash-able fingerprint string."""
    parts: List[str] = []
    levels = (1 << n_bits) - 1
    for v in values:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            parts.append("x")
            continue
        # map to [0, levels] assuming pre-normalised ~[0,1]; clip otherwise.
        q = int(round(max(0.0, min(1.0, float(v))) * levels))
        parts.append(format(q, "x"))
    return ":".join(parts)


def near_duplicate_groups(
    df: "pd.DataFrame",
    fingerprint_columns: Optional[Sequence[str]] = None,
    group_col: str = GROUP_COL,
    out_group_col: str = GROUP_KEY_COL,
    n_bits: int = 4,
) -> Tuple["pd.DataFrame", CleaningReport]:
    """Cluster near-duplicate meshes on a binvox-descriptor fingerprint and
    emit an extended group key that forces duplicates into the SAME fold.

    ShapeNetSem contains near-duplicate meshes; if two near-duplicate objects
    land in different folds, a model can memorise one and "generalise" to its
    twin -> optimistic, leaked scores. We:

      1. Build a per-OBJECT (per `group_col`) shape fingerprint by quantising a
         small set of scale-invariant shape descriptors (the binvox `pa_aniso_*`
         / `*_aspect_*` / `occupancy_ratio` ratios by default -- already roughly
         in [0,1]).
      2. Objects with an identical fingerprint form a duplicate cluster.
      3. `out_group_col` = the smallest `group_col` in each cluster, so
         splits.add_group_kfold (group=out_group_col) keeps every duplicate of a
         mesh together.

    NOTE: this is a deliberately cheap, deterministic hash bucketing -- it groups
    EXACT-fingerprint matches (near-duplicates after quantisation), not a full
    similarity join. Tighten by raising `n_bits` or adding columns. Returns
    (df_with_group_key, report).
    """
    _require(pd, "pandas")
    report = CleaningReport(
        step="near_duplicate_groups",
        course_anchor="Mod 2.1 (near-duplicate leakage -> same fold)",
        n_rows_in=len(df),
    )
    out = df.copy()
    if group_col not in out.columns:
        raise KeyError(f"near_duplicate_groups needs the '{group_col}' column.")

    if fingerprint_columns is None:
        default_fp = (
            "occupancy_ratio", "extent_ratio_minmax",
            "bbox_aspect_xy", "bbox_aspect_xz", "bbox_aspect_yz",
            "pa_aniso_01", "pa_aniso_02", "pa_aniso_12",
        )
        fingerprint_columns = [c for c in default_fp if c in out.columns]
    else:
        fingerprint_columns = [c for c in fingerprint_columns if c in out.columns]

    if not fingerprint_columns:
        # No shape fingerprint available -> identity grouping (no merge).
        report.warn(
            "no fingerprint columns present; group_key == mesh_hash (no merge)."
        )
        out[out_group_col] = out[group_col].astype(str)
        report.added_columns = [out_group_col]
        report.n_rows_out = len(out)
        report.details["n_clusters"] = int(out[out_group_col].nunique())
        return out, report

    # One fingerprint per OBJECT: take the first row's shape block per group
    # (shape features are object-level, constant within a mesh_hash).
    per_obj = out.groupby(group_col)[list(fingerprint_columns)].first()
    fingerprints: Dict[str, str] = {}
    for obj_id, row in per_obj.iterrows():
        fingerprints[str(obj_id)] = _fingerprint_quantize(
            (row[c] for c in fingerprint_columns), n_bits
        )

    # fingerprint -> canonical (min) object id within the cluster.
    fp_to_objs: Dict[str, List[str]] = {}
    for obj_id, fp in fingerprints.items():
        fp_to_objs.setdefault(fp, []).append(obj_id)
    obj_to_key: Dict[str, str] = {}
    n_merged = 0
    merged_clusters = 0
    for fp, objs in fp_to_objs.items():
        canonical = min(objs)
        if len(objs) > 1:
            merged_clusters += 1
            n_merged += len(objs)
        for o in objs:
            obj_to_key[o] = canonical

    out[out_group_col] = out[group_col].astype(str).map(obj_to_key)
    # Safety: any unmapped (shouldn't happen) falls back to its own id.
    out[out_group_col] = out[out_group_col].fillna(out[group_col].astype(str))

    report.added_columns = [out_group_col]
    report.details.update(
        {
            "fingerprint_columns": list(fingerprint_columns),
            "n_objects": int(per_obj.shape[0]),
            "n_clusters": int(out[out_group_col].nunique()),
            "n_duplicate_clusters": merged_clusters,
            "n_objects_in_duplicate_clusters": n_merged,
            "n_bits": n_bits,
        }
    )
    report.flagged_rows = n_merged
    report.n_rows_out = len(out)
    return out, report


# ===========================================================================
# 6. screen_outliers  (Mod 2.1 -- robust screen on TRAIN; winsorize not delete)
# ===========================================================================
def fit_winsor_bounds(
    df: "pd.DataFrame",
    columns: Sequence[str],
    method: str = "iqr",
    iqr_k: float = 3.0,
    z_k: float = 3.5,
) -> Tuple[Dict[str, Tuple[float, float]], CleaningReport]:
    """Fit per-column winsorisation bounds on TRAIN rows only.

    method:
        "iqr"     -> [Q1 - k*IQR, Q3 + k*IQR]
        "robust_z"-> [median - k*1.4826*MAD, median + k*1.4826*MAD]

    Returns ({col: (lo, hi)}, report). We DELETE nothing: outliers are clipped
    (winsorised) at apply time -- this keeps trees' structure intact and avoids
    biasing the class balance. Fit-on-train-only is the leakage guard.
    """
    _require(pd, "pandas")
    _require(np, "numpy")
    report = CleaningReport(
        step="fit_winsor_bounds",
        course_anchor="Mod 2.1 (robust outlier screen, fit on train; winsorize)",
        n_rows_in=len(df),
        details={"method": method},
    )
    bounds: Dict[str, Tuple[float, float]] = {}
    for col in columns:
        if col not in df.columns:
            report.warn(f"column '{col}' absent; skipped winsor fit.")
            continue
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(s) < 4:
            report.warn(f"column '{col}' has <4 valid rows; skipped.")
            continue
        if method == "robust_z":
            med = float(s.median())
            mad = float((s - med).abs().median())
            scale = 1.4826 * mad
            if scale < 1e-12:
                continue
            lo, hi = med - z_k * scale, med + z_k * scale
        else:  # iqr
            q1 = float(s.quantile(0.25))
            q3 = float(s.quantile(0.75))
            iqr = q3 - q1
            if iqr < 1e-12:
                continue
            lo, hi = q1 - iqr_k * iqr, q3 + iqr_k * iqr
        bounds[col] = (lo, hi)
    report.details["bounds"] = {k: list(v) for k, v in bounds.items()}
    report.n_rows_out = len(df)
    return bounds, report


def screen_outliers(
    df: "pd.DataFrame",
    bounds: Dict[str, Tuple[float, float]],
) -> Tuple["pd.DataFrame", CleaningReport]:
    """Winsorise (clip) columns to `bounds` (from `fit_winsor_bounds`).

    Apply to TRAIN and TEST with the SAME train-fitted bounds. Counts how many
    values were clipped per column (reported, not deleted). Returns (df, report).
    """
    _require(pd, "pandas")
    report = CleaningReport(
        step="screen_outliers",
        course_anchor="Mod 2.1 (winsorize to train-fitted bounds; no deletion)",
        n_rows_in=len(df),
    )
    out = df.copy()
    total_clipped = 0
    for col, (lo, hi) in bounds.items():
        if col not in out.columns:
            report.warn(f"column '{col}' absent at apply time; skipped.")
            continue
        s = pd.to_numeric(out[col], errors="coerce")
        clipped = ((s < lo) | (s > hi)).fillna(False)
        n_clip = int(clipped.sum())
        total_clipped += n_clip
        out[col] = s.clip(lower=lo, upper=hi)
        if n_clip:
            report.details[col] = {"clipped": n_clip, "lo": lo, "hi": hi}
    report.flagged_rows = total_clipped
    report.n_rows_out = len(out)
    return out, report


# ===========================================================================
# 7. class_balance_report  (Mod 4 -- imbalance -> PR-AUC/Brier/class weights)
# ===========================================================================
def class_balance_report(
    df: "pd.DataFrame",
    label_col: str = LABEL_COL,
    by: Optional[str] = FOLD_COL,
    balance_tol: float = 0.10,
) -> CleaningReport:
    """Report class balance overall and per `by` group (fold or material).

    Computes positive-class fraction per group; warns when any group deviates
    from 0.5 by more than `balance_tol` (then accuracy is misleading -> prefer
    PR-AUC/Brier and class weights, Mod 4). Returns a CleaningReport whose
    `details` carries the per-group fractions and class weights.
    """
    _require(pd, "pandas")
    report = CleaningReport(
        step="class_balance_report",
        course_anchor="Mod 4 Classification (imbalance -> accuracy misleading)",
        n_rows_in=len(df),
        n_rows_out=len(df),
    )
    if label_col not in df.columns:
        report.warn(f"'{label_col}' absent; cannot compute balance.")
        return report

    y = pd.to_numeric(df[label_col], errors="coerce")
    n = int(y.notna().sum())
    n_pos = int((y == 1).sum())
    overall_pos_frac = (n_pos / n) if n else float("nan")
    report.details["overall"] = {
        "n": n, "n_pos": n_pos, "pos_frac": overall_pos_frac,
    }
    # sklearn-style balanced class weights for downstream models.
    if n and 0 < n_pos < n:
        n_neg = n - n_pos
        report.details["class_weight"] = {
            "0": n / (2.0 * n_neg),
            "1": n / (2.0 * n_pos),
        }
    if not (math.isnan(overall_pos_frac)) and abs(overall_pos_frac - 0.5) > balance_tol:
        report.warn(
            f"overall positive fraction {overall_pos_frac:.3f} is >"
            f"{balance_tol:.0%} from 0.5 -> use PR-AUC/Brier + class weights."
        )

    if by is not None and by in df.columns:
        per_group: Dict[str, Dict[str, float]] = {}
        for key, sub in df.groupby(by):
            ys = pd.to_numeric(sub[label_col], errors="coerce")
            ng = int(ys.notna().sum())
            npg = int((ys == 1).sum())
            frac = (npg / ng) if ng else float("nan")
            per_group[str(key)] = {"n": ng, "n_pos": npg, "pos_frac": frac}
            if not math.isnan(frac) and abs(frac - 0.5) > balance_tol:
                report.warn(
                    f"{by}={key}: positive fraction {frac:.3f} imbalanced."
                )
        report.details[f"by_{by}"] = per_group

    return report


# ===========================================================================
# 8. encode_categoricals  (Mod 5/6 -- one-hot/physics for non-tree models)
# ===========================================================================
def fit_categorical_encoder(
    df: "pd.DataFrame",
    columns: Sequence[str] = (CATEGORY_COL, MATERIAL_COL),
) -> Tuple[Dict[str, List[str]], CleaningReport]:
    """Learn the categorical vocabulary on TRAIN rows only.

    Returns ({col: sorted_unique_levels}, report). Levels unseen at apply time
    become an all-zero one-hot (graceful, no leakage). Trees don't need this;
    it is for distance-based (Mod 5 NN) and linear (Mod 6 LogReg) models, which
    also rely on rho_bar/mu_bar as the physics-aware alternative to one-hot.
    """
    _require(pd, "pandas")
    report = CleaningReport(
        step="fit_categorical_encoder",
        course_anchor="Mod 5 NN / Mod 6 LogReg (one-hot fit on train only)",
        n_rows_in=len(df),
        n_rows_out=len(df),
    )
    vocab: Dict[str, List[str]] = {}
    for col in columns:
        if col not in df.columns:
            report.warn(f"column '{col}' absent; skipped encoder fit.")
            continue
        levels = sorted(str(v) for v in df[col].dropna().unique())
        vocab[col] = levels
        report.details[col] = len(levels)
    return vocab, report


def encode_categoricals(
    df: "pd.DataFrame",
    vocab: Dict[str, List[str]],
    drop_original: bool = True,
) -> Tuple["pd.DataFrame", CleaningReport]:
    """One-hot encode `columns` using a train-fitted `vocab` (fit/apply split).

    Adds `<col>=<level>` float columns. Unseen levels at apply time map to an
    all-zero row for that column (no new column created -> no leakage). Returns
    (df_encoded, report). Input is not mutated.
    """
    _require(pd, "pandas")
    report = CleaningReport(
        step="encode_categoricals",
        course_anchor="Mod 5/6 (apply train-fitted one-hot; unseen -> all-zero)",
        n_rows_in=len(df),
    )
    out = df.copy()
    added: List[str] = []
    for col, levels in vocab.items():
        if col not in out.columns:
            report.warn(f"column '{col}' absent at apply time; skipped.")
            continue
        col_vals = out[col].astype(str)
        for lvl in levels:
            new_col = f"{col}={lvl}"
            out[new_col] = (col_vals == lvl).astype("float64")
            added.append(new_col)
        if drop_original:
            out = out.drop(columns=[col])
            report.dropped_columns.append(col)
    report.added_columns = added
    report.n_rows_out = len(out)
    return out, report


# ===========================================================================
# Smoke test
# ===========================================================================
def _build_synthetic() -> "pd.DataFrame":
    """Tiny synthetic manifest+features frame exercising every cleaning branch."""
    rng = np.random.default_rng(0)
    rows = []
    materials = ["Wood", "Metal", "Granite"]
    for h in range(8):
        mesh_hash = f"hash{h:02d}"
        # objects h==6 and h==7 are near-duplicates (same shape fingerprint).
        shape_seed = h if h < 6 else 5
        is_empty = (h == 4)  # one empty-binvox object
        if h == 0:
            succ_rate = 0.0       # degenerate (all-fail)
        elif h == 1:
            succ_rate = 1.0       # degenerate (all-success)
        else:
            succ_rate = 0.5
        for g in range(4):
            occ = 0.0 if is_empty else 0.2 + 0.05 * shape_seed
            rows.append(
                {
                    GROUP_COL: mesh_hash,
                    "scale": 1.0,
                    "grasp_index": g,
                    LABEL_COL: int((h + g) % 2),
                    MATERIAL_COL: materials[h % len(materials)],
                    "rho_bar": float(0.1 * h),
                    "mu_bar": float(0.5),                 # constant -> dropped
                    "raw_density": 150.0,                 # constant raw -> dropped
                    "raw_friction": 1.0,                  # constant raw -> dropped
                    CATEGORY_COL: f"Cat{h % 3}",
                    SUCCESS_RATE_COL: succ_rate,
                    FOLD_COL: h % 2,
                    # shape block (empty object -> all zero)
                    "n_voxels": 0.0 if is_empty else 1000.0 + shape_seed,
                    "occupancy_ratio": occ,
                    "extent_ratio_minmax": 0.0 if is_empty else 0.5,
                    "bbox_aspect_xy": 0.0 if is_empty else 0.3 + 0.05 * shape_seed,
                    "bbox_aspect_xz": 0.0 if is_empty else 0.4,
                    "bbox_aspect_yz": 0.0 if is_empty else 0.6,
                    "pa_aniso_01": 0.0 if is_empty else 0.7,
                    "pa_aniso_02": 0.0 if is_empty else 0.5,
                    "pa_aniso_12": 0.0 if is_empty else 0.8,
                    # a column with genuine missing values
                    "contact_stub": (np.nan if (h == 2 and g == 0) else float(rng.random())),
                    # an outlier-laden column
                    "approach_z": (100.0 if (h == 3 and g == 0) else float(rng.standard_normal())),
                }
            )
    return pd.DataFrame(rows)


def _smoke_test() -> int:
    if pd is None or np is None:
        print(
            "[cleaning] SMOKE SKIPPED: numpy and/or pandas not installed; "
            "module imports and compiles fine. (No ML libs in this env.)"
        )
        return 0

    df = _build_synthetic()
    n0 = len(df)

    # 1) drop_constant_columns -> mu_bar + raw_density + raw_friction must die.
    df1, r1 = drop_constant_columns(df)
    assert "raw_density" not in df1.columns and "raw_friction" not in df1.columns
    assert "mu_bar" not in df1.columns, "constant mu_bar should be dropped"
    assert GROUP_COL in df1.columns and LABEL_COL in df1.columns
    print(f"[cleaning] drop_constant_columns OK: dropped {r1.dropped_columns}")

    # 2) missingness indicator + impute (fit on train only).
    df2, r2 = add_missingness_indicators(df1, ["contact_stub"])
    assert f"contact_stub{MISSING_SUFFIX}" in df2.columns
    fill, rf = fit_imputer(df2, ["contact_stub", "approach_z"], model_kind="tree")
    assert "contact_stub" in fill and "approach_z" in fill
    df2b, ra = apply_imputer(df2, fill)
    assert int(pd.to_numeric(df2b["contact_stub"]).isna().sum()) == 0
    print(
        f"[cleaning] impute OK: indicators added={r2.added_columns}, "
        f"fills={ {k: round(v, 3) for k, v in fill.items()} }, "
        f"filled={ra.flagged_rows} cells"
    )

    # 3) detect_empty_binvox -> object hash04 flagged (4 grasps).
    df3, r3 = detect_empty_binvox(df2b)
    assert "empty_binvox" in df3.columns
    assert r3.flagged_rows == 4, r3.flagged_rows
    assert r3.details.get("n_empty_objects") == 1
    print(f"[cleaning] detect_empty_binvox OK: {r3.flagged_rows} rows flagged")

    # 4) flag_degenerate_objects -> hash00 (0.0) + hash01 (1.0) => 8 rows.
    df4, r4 = flag_degenerate_objects(df3)
    assert "degenerate_object" in df4.columns
    assert r4.flagged_rows == 8, r4.flagged_rows
    assert r4.details.get("n_degenerate_objects") == 2
    print(f"[cleaning] flag_degenerate_objects OK: {r4.flagged_rows} rows flagged")

    # 5) near_duplicate_groups -> hash06 & hash07 share a fingerprint cluster.
    df5, r5 = near_duplicate_groups(df4)
    assert GROUP_KEY_COL in df5.columns
    # The two near-dups must share the SAME group_key (canonical = min).
    keys67 = df5.loc[df5[GROUP_COL].isin(["hash06", "hash07"]), GROUP_KEY_COL].unique()
    assert len(keys67) == 1, f"near-dups not merged: {keys67}"
    assert r5.details["n_duplicate_clusters"] >= 1
    # group_key has fewer distinct values than mesh_hash (merge happened).
    assert df5[GROUP_KEY_COL].nunique() < df5[GROUP_COL].nunique()
    print(
        f"[cleaning] near_duplicate_groups OK: "
        f"{df5[GROUP_COL].nunique()} hashes -> {df5[GROUP_KEY_COL].nunique()} "
        f"group_keys ({r5.details['n_duplicate_clusters']} dup clusters)"
    )

    # 6) screen_outliers (winsorize) -> approach_z spike clipped, none deleted.
    bounds, rfw = fit_winsor_bounds(df5, ["approach_z", "rho_bar"], method="iqr")
    df6, r6 = screen_outliers(df5, bounds)
    assert len(df6) == len(df5), "winsorize must not delete rows"
    assert r6.flagged_rows >= 1, "the approach_z=100 spike should be clipped"
    assert float(pd.to_numeric(df6["approach_z"]).max()) < 100.0
    print(f"[cleaning] screen_outliers OK: clipped {r6.flagged_rows} values, 0 deleted")

    # 7) class_balance_report (per fold).
    rb = class_balance_report(df6, by=FOLD_COL)
    assert "overall" in rb.details
    assert f"by_{FOLD_COL}" in rb.details
    print(
        f"[cleaning] class_balance_report OK: overall pos_frac="
        f"{rb.details['overall']['pos_frac']:.3f}, "
        f"folds={list(rb.details[f'by_{FOLD_COL}'].keys())}"
    )

    # 8) encode_categoricals (fit on a 'train' subset, apply to all).
    train_mask = df6[FOLD_COL] == 0
    vocab, rfe = fit_categorical_encoder(df6[train_mask], [CATEGORY_COL, MATERIAL_COL])
    df8, r8 = encode_categoricals(df6, vocab)
    assert CATEGORY_COL not in df8.columns, "original should be dropped"
    assert any(c.startswith(f"{MATERIAL_COL}=") for c in df8.columns)
    # one-hot rows for known levels sum to 1 (or 0 for unseen-on-train levels).
    onehot_cols = [c for c in df8.columns if c.startswith(f"{CATEGORY_COL}=")]
    row_sums = df8[onehot_cols].sum(axis=1)
    assert ((row_sums == 1.0) | (row_sums == 0.0)).all()
    print(
        f"[cleaning] encode_categoricals OK: added {len(r8.added_columns)} "
        f"one-hot cols from vocab sizes {rfe.details}"
    )

    # Report serialisation sanity.
    assert isinstance(r1.to_dict(), dict)
    assert n0 == r1.n_rows_in

    # --- optional real-cache smoke (cache/manifest_smoke.csv) ---------------
    import os
    real = os.path.join("cache", "manifest_smoke.csv")
    if os.path.exists(real):
        rdf = pd.read_csv(real)
        rdf_c, rr = drop_constant_columns(rdf)
        rb_real = class_balance_report(rdf_c, by=None)
        # fold column in this frozen manifest is empty (pre-split) -> tolerate.
        print(
            f"[cleaning] REAL manifest_smoke.csv OK: {len(rdf)} rows, "
            f"dropped {rr.dropped_columns or '[]'}, "
            f"overall pos_frac="
            f"{rb_real.details['overall']['pos_frac']:.3f}"
        )
    else:
        print("[cleaning] (no cache/manifest_smoke.csv; skipped real-data check)")

    print("[cleaning] ALL SMOKE CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    import sys

    try:
        sys.exit(_smoke_test())
    except Exception as exc:  # keep smoke test from hard-failing CI
        print(f"[cleaning] smoke test raised {type(exc).__name__}: {exc}")
        sys.exit(1)
