"""run_dataprep.py -- END-TO-END data-preparation ORCHESTRATOR.

Owner: Shared (src/data/* is the Antonio <-> Michele contract). This is the one
command that turns the raw ACRONYM grasps + ShapeNetSem assets into the frozen,
cleaned, fold-assigned, feature-cached artifacts the MODELING phase consumes.

It does NOT re-implement any logic. It COMPOSES the already-tested building
blocks, in the canonical order, logging the real numbers each step produced:

    (1) manifest.build_manifest            -- frozen 100+100 grasp subsample
    (2) build_cache.build_shape_cache      -- per-mesh SURFACE binvox features
    (3) structural cleaning on the OBJECT table:
           cleaning.drop_constant_columns  -- kill zero-variance shape cols
           cleaning.detect_empty_binvox    -- flag disguised-missing shapes
           cleaning.near_duplicate_groups  -- extend group key (dups -> same fold)
           cleaning.flag_degenerate_objects-- flag (keep) trivially-memorizable
    (4) splits.add_group_kfold(n_splits=10)-- StratifiedGroupKFold by group_key
    (5) build_cache.build_grasp_cache      -- per-grasp pose (+contact sample)
    (6) cleaning.class_balance_report      -- per-fold balance (Mod 4)
    (7) build_cache.integrity_check        -- every manifest row has cache rows
    (8) write artifacts to --out-dir + print a final SUMMARY block.

Design rules honoured here:
  * Shape + material features are PER mesh_hash (computed once, broadcast).
  * Pose + contact features are PER grasp (1:1 with manifest rows).
  * Near-duplicate clusters are merged into 'group_key' BEFORE the split, and the
    split groups on 'group_key' so duplicates can never straddle folds.
  * Degenerate objects are FLAGGED, never dropped (keeps the real distribution).
  * Everything is reproducible: a single --seed drives manifest subsampling and
    the fold permutation.
  * NEVER do the full ~8k-object run inside an agent: --limit caps #objects so
    main() finishes quickly on the venv.

Heavy deps (pandas/numpy) and the sibling data modules are imported LAZILY inside
main(), so this file always py_compiles on the bare interpreter and `--help`
works without any ML lib installed.

Run (per codebase convention):
    cd <repo root> && PYTHONPATH=<repo root> /tmp/h5env/bin/python \
        -m src.data.run_dataprep --limit 8 --with-contact --contact-sample 16
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

# This file lives at <repo>/src/data/run_dataprep.py -> repo root is two up.
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
DATA_ROOT = os.path.join("dataset", "ShapeNetSem_dato")
DEFAULT_GRASPS_DIR = os.path.join(REPO_ROOT, DATA_ROOT, "grasps")
DEFAULT_SHAPENET_ROOT = os.path.join(REPO_ROOT, DATA_ROOT)
DEFAULT_OUT_DIR = os.path.join(REPO_ROOT, "data", "processed", "dataprep_full")


# --------------------------------------------------------------------------- #
# Small logging helpers (plain prints; the script is run from a shell/CI).
# --------------------------------------------------------------------------- #
def _header(step_no: int, title: str) -> None:
    bar = "=" * 78
    print(f"\n{bar}")
    print(f"[dataprep] STEP {step_no}: {title}")
    print(bar)


def _info(msg: str) -> None:
    print(f"[dataprep]   {msg}")


def _fmt_secs(s: float) -> str:
    return f"{s:.2f}s"


# --------------------------------------------------------------------------- #
# Artifact writers
# --------------------------------------------------------------------------- #
def _write_table(df, csv_path: str) -> Dict[str, Optional[str]]:
    """Write a DataFrame to CSV and (best-effort) Parquet alongside it.

    Returns {'csv': path, 'parquet': path_or_None}. Parquet is optional: if no
    parquet engine (pyarrow/fastparquet) is installed we log it and keep the CSV.
    """
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    df.to_csv(csv_path, index=False)
    parquet_path = os.path.splitext(csv_path)[0] + ".parquet"
    written_parquet: Optional[str] = None
    try:
        df.to_parquet(parquet_path, index=False)
        written_parquet = parquet_path
    except Exception as exc:  # noqa: BLE001 - parquet engine optional
        _info(f"(parquet skipped for {os.path.basename(csv_path)}: {exc})")
    return {"csv": csv_path, "parquet": written_parquet}


def _write_json(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def _default(o: Any):
        # Make numpy scalars / arrays and CleaningReport-like objects JSON-safe.
        if hasattr(o, "to_dict"):
            return o.to_dict()
        if hasattr(o, "tolist"):
            return o.tolist()
        if hasattr(o, "item"):
            try:
                return o.item()
            except Exception:
                return str(o)
        return str(o)

    with open(path, "w", encoding="utf-8") as fp:
        json.dump(obj, fp, indent=2, default=_default)


def _report_to_dict(report) -> Dict[str, Any]:
    """CleaningReport -> dict (it has .to_dict); tolerate a plain dict too."""
    if report is None:
        return {}
    if hasattr(report, "to_dict"):
        return report.to_dict()
    if isinstance(report, dict):
        return report
    return {"repr": str(report)}


# --------------------------------------------------------------------------- #
# Per-object table: collapse the grasp-level manifest to one row per mesh_hash
# and join the shape-feature cache. This is the OBJECT table that structural
# cleaning + the splitter group key operate on.
# --------------------------------------------------------------------------- #
def _build_object_table(pd, manifest_df, shape_cache_df):
    """One row per mesh_hash: object-level manifest cols + shape features.

    Object-level manifest columns (constant within a mesh_hash) are taken from
    the first row of each group; the shape cache is merged on mesh_hash.
    """
    obj_cols = [
        c
        for c in (
            "mesh_hash", "scale", "argmax_material", "rho_bar", "mu_bar",
            "source", "category", "object_success_rate",
        )
        if c in manifest_df.columns
    ]
    obj = manifest_df[obj_cols].groupby("mesh_hash", as_index=False).first()
    if shape_cache_df is not None and len(shape_cache_df):
        obj = obj.merge(shape_cache_df, on="mesh_hash", how="left", suffixes=("", "_shape"))
    return obj


# --------------------------------------------------------------------------- #
# Feature-dimension accounting for the final SUMMARY.
#
# feature_dims is computed from the ACTUAL columns of the SAVED, cleaned caches
# (not from a probe of features.py), so dataprep_summary.feature_dims is always
# in lock-step with the artifacts on disk -- no 22-vs-18 / 10-vs-12 drift.
# --------------------------------------------------------------------------- #

# Columns that are KEYS or METADATA, never numeric feature dims, in any cache.
# (mesh_hash/scale/grasp_index are keys; binvox_source is shape metadata;
# *_error/*_reason are bookkeeping; the material scalars are counted separately.)
_NON_FEATURE_COLS = frozenset(
    {
        "mesh_hash",
        "scale",
        "grasp_index",
        "binvox_source",
        "binvox_empty",
        "binvox_error",
        "rho_bar",
        "mu_bar",
    }
)


# The contact block's column names (whatever survives cleaning), so the grasp
# cache can be partitioned pose-vs-contact by NAME without re-importing features.
# These are exactly the contact_features schema keys (features._CONTACT_KEYS);
# 'contact_found' is a flag (not a numeric dim) and 'contact_reason' is dropped
# by _is_feature_col, so neither inflates the contact count.
_CONTACT_COLS = frozenset(
    {
        "contact_found",
        "n_contacts",
        "grasp_width_mesh",
        "width_slack",
        "antipodal_left",
        "antipodal_right",
        "antipodal_min",
        "normal_disagreement",
        "moment_arm",
        "contact_reason",
        "contact_error",
    }
)


def _is_feature_col(col: str) -> bool:
    """True iff ``col`` is a real (numeric) feature column of a cache."""
    if col in _NON_FEATURE_COLS:
        return False
    if col in ("label", "fold", "group_key", "contact_found"):
        return False
    if col.endswith("_error") or col.endswith("_reason"):
        return False
    return True


def _feature_columns(df, exclude=()) -> List[str]:
    """Feature columns of a saved cache DataFrame (keys/metadata excluded).

    ``exclude`` lets the caller drop extra columns the cache may carry that are
    not features here (e.g. the material scalars counted under 'material').
    """
    if df is None:
        return []
    extra = set(exclude)
    return [c for c in df.columns if c not in extra and _is_feature_col(c)]


# =========================================================================== #
# Orchestrator
# =========================================================================== #
def run_dataprep(
    grasps_dir: str = DEFAULT_GRASPS_DIR,
    shapenet_root: str = DEFAULT_SHAPENET_ROOT,
    out_dir: str = DEFAULT_OUT_DIR,
    limit: Optional[int] = None,
    n_per_object: int = 200,
    n_splits: int = 10,
    with_contact: bool = False,
    contact_sample: int = 0,
    seed: int = 0,
) -> Dict[str, Any]:
    """Run the full data-prep pipeline and return the summary dict.

    See module docstring for the 8 steps. Writes all artifacts under ``out_dir``
    and returns the same ``dataprep_summary`` dict it serialises there.
    """
    t_start = time.time()
    timings: Dict[str, float] = {}

    # ---- lazy heavy imports (so --help / py_compile never need ML libs) -----
    import pandas as pd  # noqa: F401  (used throughout)
    from . import manifest as manifest_mod
    from . import cleaning as cleaning_mod
    from . import splits as splits_mod
    from .material_resolver import MaterialResolver

    try:
        from . import build_cache as build_cache_mod  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise ImportError(
            "run_dataprep requires src/data/build_cache.py "
            "(build_shape_cache / build_grasp_cache / integrity_check). "
            f"Import failed: {exc}"
        ) from exc

    os.makedirs(out_dir, exist_ok=True)
    print("=" * 78)
    print("[dataprep] DATA-PREP ORCHESTRATOR")
    print("=" * 78)
    _info(f"repo_root      = {REPO_ROOT}")
    _info(f"grasps_dir     = {grasps_dir}")
    _info(f"shapenet_root  = {shapenet_root}")
    _info(f"out_dir        = {out_dir}")
    _info(
        f"limit={limit}  n_per_object={n_per_object}  n_splits={n_splits}  "
        f"with_contact={with_contact}  contact_sample={contact_sample}  seed={seed}"
    )

    reports: Dict[str, Any] = {}

    # ===================================================================== #
    # STEP 1 -- build_manifest (frozen, seeded, limited #objects)
    # ===================================================================== #
    _header(1, "build_manifest (frozen 100+100 grasp subsample)")
    t0 = time.time()
    resolver = MaterialResolver(shapenet_root)
    n_materials = len(getattr(resolver, "materials", []) or [])
    manifest_csv = os.path.join(out_dir, "manifest_raw.csv")
    manifest_df = manifest_mod.build_manifest(
        grasps_dir=grasps_dir,
        resolver=resolver,
        n_per_object=n_per_object,
        seed=seed,
        out_csv=manifest_csv,
        limit=limit,
    )
    timings["build_manifest"] = time.time() - t0
    n_rows = len(manifest_df)
    n_objects = int(manifest_df["mesh_hash"].nunique()) if n_rows else 0
    _info(f"manifest rows  = {n_rows}")
    _info(f"distinct objs  = {n_objects}")
    _info(f"materials known= {n_materials}")
    if n_rows:
        pos = int((manifest_df["label"] == 1).sum())
        _info(f"overall pos_frac = {pos / n_rows:.3f} ({pos}/{n_rows})")
    _info(f"({_fmt_secs(timings['build_manifest'])})")
    if n_rows == 0:
        raise RuntimeError("build_manifest produced 0 rows; cannot continue.")

    # ===================================================================== #
    # STEP 2 -- build_shape_cache (per-mesh SURFACE binvox features)
    # ===================================================================== #
    _header(2, "build_shape_cache (per mesh_hash, SURFACE binvox)")
    t0 = time.time()
    shape_csv = os.path.join(out_dir, "shape_features.csv")
    shape_cache_df = build_cache_mod.build_shape_cache(
        manifest_df, shapenet_root, shape_csv
    )
    timings["build_shape_cache"] = time.time() - t0
    n_shape_rows = len(shape_cache_df)
    n_empty_cache = 0
    if "binvox_empty" in shape_cache_df.columns:
        n_empty_cache = int(
            pd.to_numeric(shape_cache_df["binvox_empty"], errors="coerce")
            .fillna(0).astype(float).gt(0.5).sum()
        )
    # Feature dims from the ACTUAL saved cache columns (keys/metadata/error cols
    # excluded) so the SUMMARY matches the artifact regardless of what
    # build_shape_cache dropped during cleaning.
    shape_feature_cols = _feature_columns(shape_cache_df)
    _info(f"shape rows (distinct meshes) = {n_shape_rows}")
    _info(f"shape feature columns        = {len(shape_feature_cols)}")
    _info(f"empty/missing binvox (cache) = {n_empty_cache}")
    _info(f"({_fmt_secs(timings['build_shape_cache'])})")

    # ===================================================================== #
    # STEP 3 -- structural cleaning on the OBJECT table
    # ===================================================================== #
    _header(3, "structural cleaning on the OBJECT table")
    t0 = time.time()
    obj_table = _build_object_table(pd, manifest_df, shape_cache_df)
    _info(f"object table: {len(obj_table)} rows x {obj_table.shape[1]} cols")

    # 3a) drop zero-variance columns (kills constant shape cols on small limits;
    #     protects keys/labels/material/category; force-drops known raw fields).
    obj_table, r_drop = cleaning_mod.drop_constant_columns(obj_table)
    _info(f"drop_constant_columns -> dropped {len(r_drop.dropped_columns)}: "
          f"{r_drop.dropped_columns or '[]'}")

    # 3b) detect empty binvox (disguised-missing; FLAG, do not drop).
    obj_table, r_empty = cleaning_mod.detect_empty_binvox(obj_table)
    n_empty_obj = r_empty.details.get("n_empty", r_empty.flagged_rows)
    _info(f"detect_empty_binvox -> flagged {r_empty.flagged_rows} object rows "
          f"(n_empty={n_empty_obj})")

    # 3c) near-duplicate clustering -> extend group key so dups share a fold.
    obj_table, r_dup = cleaning_mod.near_duplicate_groups(obj_table)
    n_dup_clusters = r_dup.details.get("n_duplicate_clusters", 0)
    n_group_keys = r_dup.details.get("n_clusters", int(obj_table["group_key"].nunique())
                                     if "group_key" in obj_table.columns else 0)
    _info(f"near_duplicate_groups -> {len(obj_table)} objs -> {n_group_keys} "
          f"group_keys ({n_dup_clusters} duplicate clusters)")

    # 3d) flag degenerate objects (object_success_rate ~0 / ~1) -> FLAG only.
    obj_table, r_degen = cleaning_mod.flag_degenerate_objects(obj_table)
    n_degen = r_degen.details.get("n_degenerate_objects", 0)
    _info(f"flag_degenerate_objects -> flagged {r_degen.flagged_rows} rows "
          f"({n_degen} objects)")

    timings["structural_cleaning"] = time.time() - t0
    reports["drop_constant_columns"] = _report_to_dict(r_drop)
    reports["detect_empty_binvox"] = _report_to_dict(r_empty)
    reports["near_duplicate_groups"] = _report_to_dict(r_dup)
    reports["flag_degenerate_objects"] = _report_to_dict(r_degen)
    _info(f"({_fmt_secs(timings['structural_cleaning'])})")

    # ----- propagate the per-object cleaning results back to the manifest -----
    # The manifest is grasp-level; broadcast group_key + the object flags onto it
    # via mesh_hash so the splitter and downstream code see them per row.
    broadcast_cols = [
        c for c in ("group_key", "empty_binvox", "degenerate_object")
        if c in obj_table.columns
    ]
    manifest_df = manifest_df.merge(
        obj_table[["mesh_hash"] + broadcast_cols], on="mesh_hash", how="left"
    )
    if "group_key" not in manifest_df.columns:
        # Safety net: identity group key if cleaning produced none.
        manifest_df["group_key"] = manifest_df["mesh_hash"].astype(str)

    # ===================================================================== #
    # STEP 4 -- add_group_kfold (StratifiedGroupKFold by group_key)
    # ===================================================================== #
    _header(4, f"add_group_kfold (StratifiedGroupKFold, K={n_splits}, group=group_key)")
    t0 = time.time()
    n_group_keys_total = int(manifest_df["group_key"].nunique())
    eff_splits = n_splits
    if n_group_keys_total < n_splits:
        eff_splits = max(2, n_group_keys_total)
        _info(f"only {n_group_keys_total} group_keys (< K={n_splits}); "
              f"reducing K -> {eff_splits} for this (limited) run.")
    manifest_df = splits_mod.add_group_kfold(
        manifest_df,
        n_splits=eff_splits,
        seed=seed,
        group_col="group_key",
        stratify=True,
    )
    timings["add_group_kfold"] = time.time() - t0
    fold_sizes = manifest_df["fold"].value_counts().sort_index().to_dict()
    # group-leakage assertion: no group_key may straddle folds.
    per_group_folds = manifest_df.groupby("group_key")["fold"].nunique()
    leaked = int((per_group_folds > 1).sum())
    _info(f"folds = {eff_splits}; sizes per fold = "
          f"{{{', '.join(f'{int(k)}:{int(v)}' for k, v in fold_sizes.items())}}}")
    _info(f"group leakage (group_keys straddling folds) = {leaked} (must be 0)")
    _info(f"({_fmt_secs(timings['add_group_kfold'])})")

    # ===================================================================== #
    # STEP 5 -- build_grasp_cache (pose; +contact on a small sample)
    # ===================================================================== #
    _header(5, "build_grasp_cache (per-grasp pose features"
              + (" + contact sample" if with_contact else "") + ")")
    t0 = time.time()
    grasp_csv = os.path.join(out_dir, "grasp_features.csv")
    contact_limit = contact_sample if (with_contact and contact_sample) else None
    grasp_cache_df = build_cache_mod.build_grasp_cache(
        manifest_df,
        grasps_dir,
        shapenet_root,
        grasp_csv,
        with_contact=with_contact,
        contact_limit=contact_limit,
    )
    timings["build_grasp_cache"] = time.time() - t0
    n_grasp_rows = len(grasp_cache_df)
    # Partition the SAVED grasp cache by NAME into pose vs contact feature blocks
    # (keys/label/bookkeeping excluded) so pose/contact dims match the artifact.
    grasp_feature_cols = _feature_columns(grasp_cache_df)
    contact_feature_cols = [c for c in grasp_feature_cols if c in _CONTACT_COLS]
    pose_feature_cols = [c for c in grasp_feature_cols if c not in _CONTACT_COLS]
    # How many rows actually had contact computed. `contact_found` is broadcast
    # (a bool, mostly False) over ALL rows, so it cannot be used to count
    # attempts; the per-row 'contact_reason' is only set on rows we ran contact
    # on, so its non-null count is the true #attempts. Fall back to the cap.
    n_contact_computed = 0
    if with_contact:
        if "contact_reason" in grasp_cache_df.columns:
            n_contact_computed = int(grasp_cache_df["contact_reason"].notna().sum())
        elif contact_limit:
            n_contact_computed = int(min(contact_limit, n_grasp_rows))
    _info(f"grasp rows (1:1 with manifest) = {n_grasp_rows}")
    _info(f"grasp feature columns          = {len(grasp_feature_cols)} "
          f"(pose={len(pose_feature_cols)}, contact={len(contact_feature_cols)})")
    if with_contact:
        _info(f"contact rows attempted         = {n_contact_computed}")
    _info(f"({_fmt_secs(timings['build_grasp_cache'])})")

    # ===================================================================== #
    # STEP 6 -- class_balance_report per fold (Mod 4)
    # ===================================================================== #
    _header(6, "class_balance_report (per fold)")
    t0 = time.time()
    balance_report = cleaning_mod.class_balance_report(
        manifest_df, label_col="label", by="fold"
    )
    timings["class_balance_report"] = time.time() - t0
    overall = balance_report.details.get("overall", {})
    _info(f"overall: n={overall.get('n')} pos={overall.get('n_pos')} "
          f"pos_frac={overall.get('pos_frac')}")
    by_fold = balance_report.details.get("by_fold", {})
    for fk in sorted(by_fold, key=lambda x: int(float(x)) if str(x).strip() not in ("", "nan") else 0):
        d = by_fold[fk]
        pf = d.get("pos_frac")
        pf_s = f"{pf:.3f}" if isinstance(pf, (int, float)) and pf == pf else str(pf)
        _info(f"  fold {fk}: n={d.get('n')} pos={d.get('n_pos')} pos_frac={pf_s}")
    for w in balance_report.warnings:
        _info(f"  WARN: {w}")
    reports["class_balance_report"] = _report_to_dict(balance_report)
    _info(f"({_fmt_secs(timings['class_balance_report'])})")

    # ===================================================================== #
    # STEP 7 -- integrity_check (every manifest row has cache entries)
    # ===================================================================== #
    _header(7, "integrity_check (manifest <-> caches)")
    t0 = time.time()
    integrity_ok = True
    integrity_msg = "ok"
    try:
        build_cache_mod.integrity_check(manifest_df, shape_cache_df, grasp_cache_df)
        _info("integrity_check PASSED: every manifest row maps to a shape "
              "row (by mesh_hash) and a grasp row (by mesh_hash+grasp_index).")
    except Exception as exc:  # noqa: BLE001 - surface but still write artifacts
        integrity_ok = False
        integrity_msg = f"{type(exc).__name__}: {exc}"
        _info(f"integrity_check FAILED: {integrity_msg}")
    timings["integrity_check"] = time.time() - t0
    _info(f"({_fmt_secs(timings['integrity_check'])})")

    # ===================================================================== #
    # STEP 8 -- write artifacts
    # ===================================================================== #
    _header(8, f"write artifacts -> {out_dir}")
    t0 = time.time()

    manifest_out = _write_table(
        manifest_df, os.path.join(out_dir, "manifest_folds.csv")
    )
    shape_out = _write_table(shape_cache_df, os.path.join(out_dir, "shape_features.csv"))
    grasp_out = _write_table(grasp_cache_df, os.path.join(out_dir, "grasp_features.csv"))

    cleaning_report_path = os.path.join(out_dir, "cleaning_report.json")
    _write_json(reports, cleaning_report_path)

    # Object counts at BOTH granularities. The true per-object unit is the
    # (mesh_hash, scale) INSTANCE; n_meshes is the coarser distinct-geometry count.
    n_meshes = int(manifest_df["mesh_hash"].nunique())
    if "scale" in manifest_df.columns:
        n_instances = int(
            manifest_df[["mesh_hash", "scale"]].drop_duplicates().shape[0]
        )
    else:
        n_instances = n_meshes

    # feature_dims from the ACTUAL saved feature columns (NOT a features.py
    # probe), so dataprep_summary.feature_dims is identical to the artifacts on
    # disk -- no pose/shape/contact dim drift vs the CSVs.
    pose_dims = len(pose_feature_cols)
    contact_dims = len(contact_feature_cols)
    shape_dims = len(shape_feature_cols)
    # material feature dim = the two physics scalars in the manifest contract.
    material_dims = sum(1 for c in ("rho_bar", "mu_bar") if c in manifest_df.columns)

    split_summary = {
        "n_splits_requested": n_splits,
        "n_splits_effective": eff_splits,
        "group_col": "group_key",
        "seed": seed,
        "n_group_keys": n_group_keys_total,
        "n_duplicate_clusters": int(n_dup_clusters),
        "group_leakage": leaked,
        "fold_sizes": {str(int(k)): int(v) for k, v in fold_sizes.items()},
        "per_fold_balance": by_fold,
    }
    split_summary_path = os.path.join(out_dir, "split_summary.json")
    _write_json(split_summary, split_summary_path)

    summary: Dict[str, Any] = {
        "config": {
            "grasps_dir": grasps_dir,
            "shapenet_root": shapenet_root,
            "out_dir": out_dir,
            "limit": limit,
            "n_per_object": n_per_object,
            "n_splits": n_splits,
            "n_splits_effective": eff_splits,
            "with_contact": with_contact,
            "contact_sample": contact_sample,
            "seed": seed,
        },
        "counts": {
            "manifest_rows": n_rows,
            "objects": n_objects,
            "n_meshes": n_meshes,
            "n_instances": n_instances,
            "distinct_group_keys": n_group_keys_total,
            "shape_cache_rows": n_shape_rows,
            "grasp_cache_rows": n_grasp_rows,
            "empty_binvox_objects": int(n_empty_obj),
            "near_dup_clusters": int(n_dup_clusters),
            "degenerate_objects": int(n_degen),
            "contact_rows_attempted": int(n_contact_computed) if with_contact else 0,
        },
        "dropped_columns": list(r_drop.dropped_columns),
        "feature_dims": {
            "pose": pose_dims,
            "shape": shape_dims,
            "material": material_dims,
            "contact": contact_dims,
        },
        "per_fold_balance": by_fold,
        "overall_balance": overall,
        "group_leakage": leaked,
        "integrity_ok": integrity_ok,
        "integrity_msg": integrity_msg,
        "artifacts": {
            "manifest_folds": manifest_out,
            "shape_features": shape_out,
            "grasp_features": grasp_out,
            "cleaning_report": cleaning_report_path,
            "split_summary": split_summary_path,
        },
        "timings_sec": timings,
        "total_sec": time.time() - t_start,
    }
    summary_path = os.path.join(out_dir, "dataprep_summary.json")
    _write_json(summary, summary_path)
    summary["artifacts"]["dataprep_summary"] = summary_path

    timings["write_artifacts"] = time.time() - t0
    summary["timings_sec"] = timings
    _info(f"wrote: {os.path.basename(manifest_out['csv'])}, "
          f"{os.path.basename(shape_out['csv'])}, "
          f"{os.path.basename(grasp_out['csv'])}, "
          f"cleaning_report.json, split_summary.json, dataprep_summary.json")
    _info(f"({_fmt_secs(timings['write_artifacts'])})")

    # ===================================================================== #
    # FINAL SUMMARY
    # ===================================================================== #
    bar = "#" * 78
    print(f"\n{bar}")
    print("[dataprep] FINAL SUMMARY")
    print(bar)
    print(f"  rows (grasps)        : {n_rows}")
    print(f"  objects              : {n_objects}")
    print(f"  n_meshes / n_instances: {n_meshes} / {n_instances}")
    print(f"  distinct group_keys  : {n_group_keys_total}")
    print(f"  shape-cache rows     : {n_shape_rows}")
    print(f"  grasp-cache rows     : {n_grasp_rows}")
    print(f"  dropped columns      : {r_drop.dropped_columns or '[]'}")
    print(f"  empty-binvox objects : {int(n_empty_obj)}")
    print(f"  near-dup clusters    : {int(n_dup_clusters)}")
    print(f"  degenerate objects   : {int(n_degen)}")
    print(f"  feature dims         : pose={pose_dims}  shape={shape_dims}"
          f"  material={material_dims}  contact={contact_dims}")
    print(f"  folds (effective)    : {eff_splits}  (requested {n_splits})")
    print(f"  group leakage        : {leaked}  (must be 0)")
    print("  per-fold balance     :")
    for fk in sorted(by_fold, key=lambda x: int(float(x)) if str(x).strip() not in ("", "nan") else 0):
        d = by_fold[fk]
        pf = d.get("pos_frac")
        pf_s = f"{pf:.3f}" if isinstance(pf, (int, float)) and pf == pf else str(pf)
        print(f"      fold {fk}: n={d.get('n')} pos_frac={pf_s}")
    print(f"  integrity_check      : {'PASS' if integrity_ok else 'FAIL -> ' + integrity_msg}")
    print("  timings (s)          :")
    for k, v in timings.items():
        print(f"      {k:<22s}: {_fmt_secs(v)}")
    print(f"  TOTAL                : {_fmt_secs(summary['total_sec'])}")
    print(f"  artifacts in         : {out_dir}")
    print(bar)

    return summary


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run_dataprep",
        description=(
            "End-to-end data-prep orchestrator: manifest -> shape cache -> "
            "structural cleaning -> 10-fold split -> grasp cache -> balance -> "
            "integrity check -> artifacts. Use --limit for a fast smoke run."
        ),
    )
    p.add_argument("--grasps-dir", default=DEFAULT_GRASPS_DIR,
                   help="directory of ACRONYM .h5 grasp files.")
    p.add_argument("--shapenet-root", default=DEFAULT_SHAPENET_ROOT,
                   help="ShapeNetSem dataset root (or its ShapeNetSem-backup dir).")
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR,
                   help="output directory for all artifacts (gitignored cache/).")
    p.add_argument("--limit", type=int, default=None,
                   help="process only the first N grasp objects (smoke runs). "
                        "Omit for the (slow!) full run -- do NOT do that in an agent.")
    p.add_argument("--n-per-object", type=int, default=200,
                   help="grasps sampled per object (100 success + 100 fail).")
    p.add_argument("--n-splits", type=int, default=10,
                   help="number of CV folds (StratifiedGroupKFold).")
    p.add_argument("--with-contact", action="store_true",
                   help="also compute contact features on a small validation sample.")
    p.add_argument("--contact-sample", type=int, default=0,
                   help="max #grasp rows to compute contact features for "
                        "(0 = none even with --with-contact unless you pass a value).")
    p.add_argument("--seed", type=int, default=0,
                   help="master seed (manifest subsample + fold permutation).")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_argparser().parse_args(argv)

    # Friendly pre-flight: if the heavy deps / dataset are absent, say so cleanly
    # rather than dump a traceback (keeps the orchestrator polite in bare envs).
    try:
        import pandas  # noqa: F401
        import numpy  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        print(f"[dataprep] SKIP: numpy/pandas not installed ({exc}). "
              f"Install the ML env (e.g. /tmp/h5env) and retry.")
        return 0

    if not os.path.isdir(args.grasps_dir):
        print(f"[dataprep] SKIP: grasps dir not found: {args.grasps_dir}")
        return 0

    try:
        run_dataprep(
            grasps_dir=args.grasps_dir,
            shapenet_root=args.shapenet_root,
            out_dir=args.out_dir,
            limit=args.limit,
            n_per_object=args.n_per_object,
            n_splits=args.n_splits,
            with_contact=args.with_contact,
            contact_sample=args.contact_sample,
            seed=args.seed,
        )
    except Exception as exc:  # noqa: BLE001 - report failure clearly, non-zero exit
        import traceback

        print(f"\n[dataprep] FAILED: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
