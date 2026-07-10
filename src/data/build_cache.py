"""build_cache.py -- precompute and persist the handcrafted feature CACHES.

Owner: Shared data layer (src/data/*). Consumed by the modeling phase via the
caches it writes, and orchestrated by src/data/run_dataprep.py.

This module turns the frozen MANIFEST (one row per sampled grasp) into two
on-disk feature tables so the (expensive) feature extraction is done ONCE:

  * SHAPE cache  -- one row per distinct ``mesh_hash`` holding the voxel-derived
    descriptors from ``features.binvox_shape_features`` on the SURFACE binvox set
    (``models-binvox``), plus a ``binvox_empty`` flag. Shape is a per-object
    property, so it is computed once and later broadcast across that object's
    grasps. (DECISION: standardize shape features on the SURFACE binvox; the
    SOLID set has ~3% empty/truncated files.)

  * GRASP cache  -- 1:1 with the manifest rows (key ``mesh_hash`` + ``scale`` +
    ``grasp_index``) holding ``features.pose_features`` and, optionally,
    ``features.contact_features``. Each object's ``.h5`` is opened EXACTLY ONCE
    to fetch ``transforms[grasp_index]`` for its sampled indices.

  * ``integrity_check`` -- asserts every manifest row is covered by both caches.

Design constraints (verified env: Python 3.12, numpy/pandas/h5py present;
NO trimesh/open3d; torch present but unused here):
  - numpy/pandas and the sibling data modules (features, hdf5_loader) are
    imported LAZILY so this file always ``py_compile``s and its __main__ smoke
    test exits 0 with a clear message when a dependency/data is missing.
  - On any per-row failure we record NaNs / flags and KEEP GOING (a batch over
    thousands of objects must not abort on one bad mesh); cleaning's missingness
    handling deals with the NaNs downstream.

Paths are repo-root relative; pass ``shapenet_root`` / ``grasps_dir`` explicitly.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

if TYPE_CHECKING:  # type-checkers only; never executed at runtime
    import pandas as pd  # noqa: F401


# --------------------------------------------------------------------------- #
# Repo-relative path defaults (this file: <repo>/src/data/build_cache.py).
# --------------------------------------------------------------------------- #
REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)
)
DATA_ROOT = os.path.join("dataset", "ShapeNetSem_dato")
DEFAULT_GRASPS_DIR = os.path.join(REPO_ROOT, DATA_ROOT, "grasps")
DEFAULT_SHAPENET_ROOT = os.path.join(REPO_ROOT, DATA_ROOT)

# ShapeNetSem-backup sub-dirs (relative to either <root> or <root>/ShapeNetSem-backup).
_BACKUP_DIRNAME = "ShapeNetSem-backup"
_SURFACE_BINVOX_SUBDIR = "models-binvox"        # DECISION: surface set (default)
_SOLID_BINVOX_SUBDIR = "models-binvox-solid"
_OBJ_SUBDIR = os.path.join("models-OBJ", "models")

# Stable column prefixes so the modeling phase can slice feature blocks.
SHAPE_KEY = "mesh_hash"
GRASP_KEYS = ["mesh_hash", "scale", "grasp_index"]


# --------------------------------------------------------------------------- #
# Lazy-import helpers
# --------------------------------------------------------------------------- #
def _require_pandas():
    try:
        import pandas as pd  # noqa: WPS433
        return pd
    except ImportError as exc:  # pragma: no cover - env-dependent
        raise ImportError(
            "pandas is required for build_cache I/O (pip install pandas)."
        ) from exc


def _require_numpy():
    try:
        import numpy as np  # noqa: WPS433
        return np
    except ImportError as exc:  # pragma: no cover - env-dependent
        raise ImportError(
            "numpy is required for build_cache (pip install numpy)."
        ) from exc


def _import_features():
    """Import the sibling features module (works as package or flat module)."""
    try:
        from . import features  # type: ignore
    except Exception:  # pragma: no cover - relative import outside package
        import importlib

        features = importlib.import_module("features")  # type: ignore
    return features


def _import_loader():
    try:
        from . import hdf5_loader  # type: ignore
    except Exception:  # pragma: no cover
        import importlib

        hdf5_loader = importlib.import_module("hdf5_loader")  # type: ignore
    return hdf5_loader


def _import_cleaning():
    """Import the sibling cleaning module (for drop_constant_columns)."""
    try:
        from . import cleaning  # type: ignore
    except Exception:  # pragma: no cover - relative import outside package
        import importlib

        cleaning = importlib.import_module("cleaning")  # type: ignore
    return cleaning


def _drop_constant_features(df, feature_cols, label):
    """Run cleaning.drop_constant_columns over ``feature_cols`` only.

    Protects every NON-feature column (keys, metadata, bookkeeping) so the
    drop only ever removes zero-variance FEATURE columns. Returns the pruned
    DataFrame; logs whatever it removed. Never raises on a missing engine --
    falls back to a no-op so the batch keeps going.
    """
    try:
        cleaning = _import_cleaning()
    except Exception as exc:  # noqa: BLE001 - cleaning optional at build time
        print("[%s] drop_constant SKIP (cleaning unavailable): %s" % (label, exc))
        return df
    feature_set = set(feature_cols)
    protect = [c for c in df.columns if c not in feature_set]
    try:
        out, report = cleaning.drop_constant_columns(
            df, protect=protect, extra_known_constants=()
        )
    except Exception as exc:  # noqa: BLE001 - never abort the cache build
        print("[%s] drop_constant SKIP (failed): %s" % (label, exc))
        return df
    dropped = list(getattr(report, "dropped_columns", []) or [])
    if dropped:
        print("[%s] drop_constant removed %d zero-variance feature col(s): %s"
              % (label, len(dropped), dropped))
    return out


# --------------------------------------------------------------------------- #
# Path resolution (prefer features.resolve_binvox_path; otherwise local fallback)
# --------------------------------------------------------------------------- #
def _backup_root(shapenet_root: str) -> str:
    """Return the dir that actually contains the models-* sub-dirs.

    Accepts either the dataset root OR the ShapeNetSem-backup dir (mirrors
    MaterialResolver's robustness).
    """
    candidates = [
        os.path.join(shapenet_root, _BACKUP_DIRNAME),
        shapenet_root,
    ]
    for c in candidates:
        if os.path.isdir(os.path.join(c, _SURFACE_BINVOX_SUBDIR)) or os.path.isdir(
            os.path.join(c, _OBJ_SUBDIR)
        ):
            return c
    # Fall back to the conventional layout even if not present yet.
    return os.path.join(shapenet_root, _BACKUP_DIRNAME)


def _resolve_binvox(features, shapenet_root: str, mesh_hash: str,
                    prefer: str = "surface") -> Tuple[Optional[str], str]:
    """(path, source) of the binvox for ``mesh_hash``.

    Delegates to ``features.resolve_binvox_path`` when that interface exists
    (it is the features.py owner's job to add it); otherwise uses the verified
    on-disk convention ``<backup>/models-binvox/<mesh_hash>.binvox``.
    ``source`` is one of {"surface", "solid", "missing"}.
    """
    fn = getattr(features, "resolve_binvox_path", None)
    if callable(fn):
        try:
            res = fn(shapenet_root, mesh_hash, prefer=prefer)
        except TypeError:
            res = fn(shapenet_root, mesh_hash)
        if isinstance(res, (tuple, list)) and len(res) >= 2:
            return res[0], str(res[1])
        return res, prefer  # function returned just a path

    # --- local fallback (surface preferred, solid as non-default) ---
    backup = _backup_root(shapenet_root)
    order = (
        [(_SURFACE_BINVOX_SUBDIR, "surface"), (_SOLID_BINVOX_SUBDIR, "solid")]
        if prefer == "surface"
        else [(_SOLID_BINVOX_SUBDIR, "solid"), (_SURFACE_BINVOX_SUBDIR, "surface")]
    )
    for subdir, src in order:
        p = os.path.join(backup, subdir, mesh_hash + ".binvox")
        if os.path.isfile(p):
            return p, src
    # Not found anywhere: report the conventional surface path + "missing".
    return os.path.join(backup, _SURFACE_BINVOX_SUBDIR, mesh_hash + ".binvox"), "missing"


def _resolve_obj(features, shapenet_root: str, mesh_hash: str,
                 mesh_rel_path: Optional[str] = None) -> Optional[str]:
    """Absolute path to the object's .obj mesh, or None if not found.

    Tries (1) an optional ``features.resolve_obj_path`` helper, (2) the h5's
    ``object/file`` relative path under the backup root, (3) the verified
    convention ``<backup>/models-OBJ/models/<mesh_hash>.obj``.
    """
    fn = getattr(features, "resolve_obj_path", None)
    if callable(fn):
        try:
            p = fn(shapenet_root, mesh_hash)
            if p and os.path.isfile(p):
                return p
        except Exception:
            pass

    backup = _backup_root(shapenet_root)
    if mesh_rel_path:
        cand = os.path.join(backup, mesh_rel_path)
        if os.path.isfile(cand):
            return cand
    cand = os.path.join(backup, _OBJ_SUBDIR, mesh_hash + ".obj")
    if os.path.isfile(cand):
        return cand
    return None


# --------------------------------------------------------------------------- #
# SHAPE cache  (one row per distinct mesh_hash, SURFACE binvox)
# --------------------------------------------------------------------------- #
def build_shape_cache(
    manifest_df: "pd.DataFrame",
    shapenet_root: str = DEFAULT_SHAPENET_ROOT,
    out_path: Optional[str] = None,
    prefer: str = "surface",
) -> "pd.DataFrame":
    """One row per distinct ``mesh_hash`` with binvox shape features.

    For every distinct ``mesh_hash`` in ``manifest_df`` we resolve its SURFACE
    binvox (``resolve_binvox_path``) and run ``features.binvox_shape_features``.
    During the build each row also tracks ``binvox_empty`` (True if the file is
    missing/empty/unreadable OR has 0 occupied voxels) and ``binvox_error`` (a
    reason string) so we can keep the batch alive; on any failure the feature
    columns are NaN.

    HYGIENE (saved cache): the build-time bookkeeping fields {grid_dim,
    binvox_empty, binvox_error, scale} are DROPPED before saving -- grid_dim is
    a constant (128), binvox_empty/binvox_error are bookkeeping, and ``scale``
    (the binvox-header world size) is a corrupt, redundant, ~11-order-of-
    magnitude field. ``binvox_source`` is KEPT as metadata (NOT a feature).
    After dropping these we run ``drop_constant_columns`` over the remaining
    NUMERIC FEATURE columns to catch any other zero-variance descriptor.

    Writes CSV (and a parquet sibling when an engine is available) to
    ``out_path`` and returns the DataFrame. Column order: [mesh_hash,
    binvox_source, <feature cols sorted>].
    """
    pd = _require_pandas()
    np = _require_numpy()
    features = _import_features()

    hashes = (
        manifest_df[SHAPE_KEY].astype(str).drop_duplicates().tolist()
        if SHAPE_KEY in manifest_df.columns
        else []
    )

    rows: List[Dict[str, Any]] = []
    feat_keys: List[str] = []  # union of feature keys (stable schema)

    for mh in hashes:
        path, source = _resolve_binvox(features, shapenet_root, mh, prefer=prefer)
        row: Dict[str, Any] = {
            SHAPE_KEY: mh,
            "binvox_source": source,
            "binvox_empty": False,
            "binvox_error": "",
        }

        if source == "missing" or path is None or not os.path.isfile(path):
            row["binvox_empty"] = True
            row["binvox_error"] = "binvox_missing"
            rows.append(row)
            continue

        try:
            feats = features.binvox_shape_features(path)
        except Exception as exc:  # noqa: BLE001 - keep the batch alive
            row["binvox_empty"] = True
            row["binvox_error"] = "shape_features_failed: %s" % (exc,)
            rows.append(row)
            continue

        # n_voxels == 0 is the documented "empty model" signal.
        if int(feats.get("n_voxels", 0)) == 0:
            row["binvox_empty"] = True
            if not row["binvox_error"]:
                row["binvox_error"] = "zero_voxels"

        for k, v in feats.items():
            row[k] = v
            if k not in feat_keys:
                feat_keys.append(k)
        rows.append(row)

    # Build-time bookkeeping/constant/corrupt fields that must NOT reach the
    # saved cache. (binvox_empty/binvox_error are needed only for the build-time
    # tally; the 0-voxel / missing signal stays recoverable from the NaN feature
    # rows.) binvox_source is metadata and is KEPT.
    SHAPE_DROP_BEFORE_SAVE = ("grid_dim", "binvox_empty", "binvox_error", "scale")

    feat_keys = sorted(feat_keys)
    meta_cols = [SHAPE_KEY, "binvox_source", "binvox_empty", "binvox_error"]
    columns = meta_cols + feat_keys

    df = pd.DataFrame(rows)
    # Ensure every column exists even if all rows failed.
    for c in columns:
        if c not in df.columns:
            df[c] = np.nan
    df = df.reindex(columns=columns)

    # Build-time empty/missing tally BEFORE we drop the bookkeeping flag.
    n_empty = int(df["binvox_empty"].sum()) if ("binvox_empty" in df and len(df)) else 0

    # --- HYGIENE: drop bookkeeping/constant/corrupt cols before saving ---
    df = df.drop(columns=[c for c in SHAPE_DROP_BEFORE_SAVE if c in df.columns])

    # Numeric FEATURE columns = everything except the surviving meta cols.
    shape_meta = {SHAPE_KEY, "binvox_source"}
    feature_cols = [c for c in df.columns if c not in shape_meta]
    df = _drop_constant_features(df, feature_cols, "build_shape_cache")

    if out_path is not None:
        _write_df(df, out_path)
        print("[build_shape_cache] %d objects (%d empty/missing) -> %s"
              % (len(df), n_empty, out_path))
    return df


# --------------------------------------------------------------------------- #
# GRASP cache  (1:1 with manifest rows; .h5 opened once per object)
# --------------------------------------------------------------------------- #
def build_grasp_cache(
    manifest_df: "pd.DataFrame",
    grasps_dir: str = DEFAULT_GRASPS_DIR,
    shapenet_root: str = DEFAULT_SHAPENET_ROOT,
    out_path: Optional[str] = None,
    with_contact: bool = False,
    contact_limit: Optional[int] = None,
) -> "pd.DataFrame":
    """Per-manifest-row pose (+optional contact) features.

    Output is 1:1 with ``manifest_df`` (keyed by mesh_hash + scale +
    grasp_index). Each object's ``.h5`` is RE-OPENED EXACTLY ONCE: we group the
    manifest by (mesh_hash, scale), find the matching grasp file, load it once,
    then slice ``transforms[grasp_index]`` for that object's sampled indices.

    Parameters
    ----------
    with_contact : also compute ``features.contact_features`` (raycast finger
        pads vs the .obj mesh). Treated as OPTIONAL + VALIDATED: on any failure
        we store contact_found=False + NaNs WITH a reason and keep going.
    contact_limit : if set, compute contact features for at most this many rows
        total (a small VALIDATION sample); remaining rows get NaN contact cols
        with reason "contact_not_sampled". Ignored when with_contact is False.

    Returns a DataFrame with the manifest keys, the manifest 'label' (carried
    through for convenience if present), pose feature columns, and -- when
    requested -- contact feature columns. Rows preserve the manifest order.

    HYGIENE (saved cache): build-time bookkeeping text columns {pose_error,
    contact_error, contact_reason} and the zero-variance constant pose field
    ``gripper_width`` (the ACRONYM gripper opening is always 0.04 -- a dead
    feature) are DROPPED before saving. The 6 ``no_contact`` rows stay
    recoverable via ``n_contacts == 0`` / ``contact_found == False``, so no
    information is lost. After dropping these we run ``drop_constant_columns``
    over the remaining NUMERIC POSE feature columns to catch any other
    zero-variance descriptor.
    """
    pd = _require_pandas()
    np = _require_numpy()
    features = _import_features()
    loader = _import_loader()

    if not {"mesh_hash", "grasp_index"}.issubset(manifest_df.columns):
        raise ValueError(
            "manifest_df must contain at least 'mesh_hash' and 'grasp_index' "
            "columns (got %s)." % (list(manifest_df.columns),)
        )

    # Build an index of available grasp files by mesh_hash so we can open each
    # object exactly once. Multiple scales per hash are disambiguated by the
    # nearest scale token in the filename.
    file_index = _index_grasp_files(grasps_dir, loader)

    # Reset to a positional copy so we can fill columns by original order.
    work = manifest_df.reset_index(drop=False).rename(columns={"index": "_orig_index"})
    has_scale = "scale" in work.columns
    group_keys = ["mesh_hash", "scale"] if has_scale else ["mesh_hash"]

    pose_keys: List[str] = []
    contact_keys: List[str] = []
    # Pre-size the per-row output dicts keyed by the working positional index.
    out_rows: Dict[int, Dict[str, Any]] = {}

    n_contact_done = 0
    n_files_opened = 0
    n_missing_files = 0

    for keys, sub in work.groupby(group_keys, sort=False):
        mesh_hash = keys[0] if isinstance(keys, tuple) else keys
        scale = keys[1] if (isinstance(keys, tuple) and has_scale) else None
        mesh_hash = str(mesh_hash)

        fpath = _pick_grasp_file(file_index, mesh_hash, scale, loader)
        rec = None
        load_err = ""
        if fpath is None:
            n_missing_files += 1
            load_err = "grasp_file_not_found"
        else:
            try:
                rec = loader.load_grasp_file(fpath)
                n_files_opened += 1
            except Exception as exc:  # noqa: BLE001
                load_err = "load_failed: %s" % (exc,)

        # Object-level constants reused across this object's grasps.
        com = None
        gripper_width = float("nan")
        obj_mesh_path = None
        obj_scale = None
        transforms = None
        n_tf = 0
        if rec is not None:
            try:
                com = rec.object_meta.get("com", None)
                try:
                    obj_scale = float(rec.object_meta.get("scale"))
                except (TypeError, ValueError):
                    obj_scale = None
                gripper_width = float(rec.gripper_width)
                transforms = rec.transforms
                n_tf = int(transforms.shape[0]) if transforms is not None else 0
                if with_contact:
                    obj_mesh_path = _resolve_obj(
                        features, shapenet_root, mesh_hash,
                        rec.object_meta.get("mesh_rel_path"),
                    )
            except Exception as exc:  # noqa: BLE001
                load_err = load_err or ("record_access_failed: %s" % (exc,))

        for pos, gi in zip(sub.index.tolist(), sub["grasp_index"].tolist()):
            row: Dict[str, Any] = {}
            try:
                gi_int = int(gi)
            except Exception:
                gi_int = -1

            if rec is None or transforms is None or not (0 <= gi_int < n_tf):
                reason = load_err or "grasp_index_out_of_range"
                row["pose_error"] = reason
                # leave pose features NaN
            else:
                try:
                    pf = features.pose_features(
                        transforms[gi_int], gripper_width, com=com
                    )
                    row.update(pf)
                    row["pose_error"] = ""
                    for k in pf:
                        if k not in pose_keys:
                            pose_keys.append(k)
                except Exception as exc:  # noqa: BLE001
                    row["pose_error"] = "pose_features_failed: %s" % (exc,)

            # --- optional contact features (validated sample) ---
            if with_contact:
                do_it = (contact_limit is None) or (n_contact_done < contact_limit)
                if not do_it:
                    row["contact_found"] = False
                    row["contact_error"] = "contact_not_sampled"
                elif rec is None or transforms is None or not (0 <= gi_int < n_tf):
                    row["contact_found"] = False
                    row["contact_error"] = (
                        load_err or "grasp_index_out_of_range"
                    )
                    n_contact_done += 1
                elif obj_mesh_path is None:
                    row["contact_found"] = False
                    row["contact_error"] = "mesh_obj_not_found"
                    n_contact_done += 1
                else:
                    cf = _safe_contact_features(
                        features, transforms[gi_int], gripper_width,
                        obj_mesh_path, com, object_scale=obj_scale,
                    )
                    row.update(cf)
                    for k in cf:
                        if k not in contact_keys:
                            contact_keys.append(k)
                    n_contact_done += 1

            out_rows[pos] = row

    # --- assemble in the original manifest order ---
    pose_keys = sorted(pose_keys)
    contact_keys = sorted(contact_keys)

    key_cols = [c for c in GRASP_KEYS if c in work.columns]
    carry_cols = [c for c in ("label",) if c in work.columns]

    records: List[Dict[str, Any]] = []
    for pos in work.index.tolist():
        base = {c: work.at[pos, c] for c in key_cols + carry_cols}
        feats = out_rows.get(pos, {})
        # pose block
        for k in pose_keys:
            base[k] = feats.get(k, np.nan)
        base["pose_error"] = feats.get("pose_error", "no_row")
        # contact block
        if with_contact:
            for k in contact_keys:
                base[k] = feats.get(k, np.nan)
            if "contact_found" not in base:
                base["contact_found"] = feats.get("contact_found", False)
            if "contact_error" not in base:
                base["contact_error"] = feats.get("contact_error", "")
        records.append(base)

    columns = (
        key_cols + carry_cols + pose_keys + ["pose_error"]
        + (contact_keys + ["contact_found", "contact_error"] if with_contact else [])
    )
    # de-dup columns while preserving order (contact_found/error may already be in contact_keys)
    seen: set = set()
    columns = [c for c in columns if not (c in seen or seen.add(c))]

    df = pd.DataFrame.from_records(records)
    for c in columns:
        if c not in df.columns:
            df[c] = np.nan
    df = df.reindex(columns=columns)

    # Build-time pose-failure tally BEFORE we drop the bookkeeping text columns.
    n_pose_fail = int((df["pose_error"].astype(str) != "").sum()) if "pose_error" in df else 0

    # --- HYGIENE: drop bookkeeping text cols + the dead constant gripper_width.
    # contact_reason is included defensively (not emitted here, but the audit
    # found it in the saved artifact). The no_contact rows stay recoverable via
    # n_contacts==0 / contact_found==False, so nothing is lost.
    GRASP_DROP_BEFORE_SAVE = ("pose_error", "contact_error", "contact_reason",
                              "gripper_width")
    # gripper_width is part of the pose block -> prune it from pose_keys too so
    # the post-drop numeric-feature scoping stays correct.
    pose_keys = [k for k in pose_keys if k != "gripper_width"]
    df = df.drop(columns=[c for c in GRASP_DROP_BEFORE_SAVE if c in df.columns])

    # Numeric POSE feature block = the surviving pose_keys (keys/label/contact
    # are protected by exclusion from this list).
    pose_feature_cols = [c for c in pose_keys if c in df.columns]
    df = _drop_constant_features(df, pose_feature_cols, "build_grasp_cache")

    if out_path is not None:
        _write_df(df, out_path)
        msg = ("[build_grasp_cache] %d rows | opened %d .h5 files | "
               "%d missing files | %d pose failures"
               % (len(df), n_files_opened, n_missing_files, n_pose_fail))
        if with_contact:
            msg += " | contact computed on %d rows" % (n_contact_done,)
        print(msg + " -> " + out_path)
    return df


def _safe_contact_features(features, transform, gripper_width, mesh_path, com,
                           object_scale=None) -> Dict[str, Any]:
    """Call features.contact_features defensively across signature orderings.

    The SPEC signature is contact_features(transform, gripper_width, mesh_path,
    com=None, object_scale=None). Passing ``object_scale`` (the ACRONYM
    ``object/scale`` for this mesh) is REQUIRED for fidelity: the grasp
    transforms live in the (raw_obj_vertices * object_scale) frame, so without
    it the raycaster falls back to a rough extent-matching estimate that misses
    the mesh entirely (verified: 0/40 hits without scale vs 40/40 with it).
    We pass keyword args so we are robust to whichever signature features.py
    ships, and NEVER raise -- on failure return contact_found=False + a reason.
    """
    try:
        try:
            cf = features.contact_features(
                transform=transform,
                gripper_width=gripper_width,
                mesh_path=mesh_path,
                com=com,
                object_scale=object_scale,
            )
        except TypeError:
            # Older signature without object_scale -- retry without it.
            cf = features.contact_features(
                transform=transform,
                gripper_width=gripper_width,
                mesh_path=mesh_path,
                com=com,
            )
        if not isinstance(cf, dict):
            return {"contact_found": False,
                    "contact_error": "contact_features_returned_non_dict"}
        cf.setdefault("contact_found", bool(cf.get("contact_found", False)))
        cf.setdefault("contact_error", "")
        return cf
    except NotImplementedError as exc:
        return {"contact_found": False, "contact_error": "not_implemented: %s" % (exc,)}
    except TypeError:
        # Signature mismatch (e.g. positional-only) -- try positional SPEC order.
        try:
            cf = features.contact_features(transform, gripper_width, mesh_path, com)
            if isinstance(cf, dict):
                cf.setdefault("contact_found", bool(cf.get("contact_found", False)))
                cf.setdefault("contact_error", "")
                return cf
            return {"contact_found": False,
                    "contact_error": "contact_features_returned_non_dict"}
        except Exception as exc:  # noqa: BLE001
            return {"contact_found": False, "contact_error": "call_failed: %s" % (exc,)}
    except Exception as exc:  # noqa: BLE001
        return {"contact_found": False, "contact_error": "failed: %s" % (exc,)}


# --------------------------------------------------------------------------- #
# Grasp-file indexing (open each object's .h5 only once)
# --------------------------------------------------------------------------- #
def _index_grasp_files(grasps_dir: str, loader) -> Dict[str, List[Tuple[float, str]]]:
    """Map mesh_hash -> [(scale, path), ...] for every .h5 under grasps_dir.

    The scale is parsed from the filename so we can match the manifest's scale
    when an object exists at multiple scales. Robust to unparseable names.
    """
    index: Dict[str, List[Tuple[float, str]]] = {}
    if not os.path.isdir(grasps_dir):
        return index
    try:
        files = list(loader.iter_grasp_files(grasps_dir))
    except Exception:  # noqa: BLE001
        files = [
            os.path.join(grasps_dir, n)
            for n in sorted(os.listdir(grasps_dir))
            if n.endswith(".h5")
        ]
    for fp in files:
        try:
            mh = loader.mesh_hash_from_filename(fp)
        except Exception:  # noqa: BLE001
            continue
        try:
            sc = float(loader.scale_from_filename(fp))
        except Exception:  # noqa: BLE001
            sc = float("nan")
        index.setdefault(mh, []).append((sc, fp))
    return index


def _pick_grasp_file(file_index, mesh_hash: str, scale, loader) -> Optional[str]:
    """Pick the .h5 for (mesh_hash, scale): exact-ish scale match, else first."""
    entries = file_index.get(mesh_hash)
    if not entries:
        return None
    if scale is None:
        return entries[0][1]
    try:
        target = float(scale)
    except Exception:
        return entries[0][1]
    # nearest scale (handles float formatting differences in filenames)
    best = min(entries, key=lambda e: abs(e[0] - target)
               if e[0] == e[0] else float("inf"))  # NaN-safe
    return best[1]


# --------------------------------------------------------------------------- #
# Integrity check
# --------------------------------------------------------------------------- #
def integrity_check(
    manifest_df: "pd.DataFrame",
    shape_cache_df: "pd.DataFrame",
    grasp_cache_df: "pd.DataFrame",
) -> Dict[str, Any]:
    """Assert both caches fully cover the manifest. Raises on any gap.

    Checks:
      (1) every distinct manifest mesh_hash has a row in the shape cache;
      (2) the grasp cache has exactly one row per manifest (mesh_hash, scale,
          grasp_index) key (1:1 coverage, no missing, no duplicate keys).

    Returns a small report dict on success; raises ValueError otherwise.
    """
    pd = _require_pandas()

    report: Dict[str, Any] = {}

    # (1) shape coverage
    man_hashes = set(manifest_df[SHAPE_KEY].astype(str).unique())
    shape_hashes = set(shape_cache_df[SHAPE_KEY].astype(str).unique())
    missing_shape = sorted(man_hashes - shape_hashes)
    report["n_manifest_objects"] = len(man_hashes)
    report["n_shape_rows"] = int(len(shape_cache_df))
    report["missing_shape_objects"] = len(missing_shape)
    if missing_shape:
        raise ValueError(
            "integrity_check FAILED: %d manifest mesh_hash(es) missing from the "
            "shape cache (e.g. %s)."
            % (len(missing_shape), missing_shape[:5])
        )

    # (2) grasp 1:1 coverage by the available key columns
    key_cols = [c for c in GRASP_KEYS if c in manifest_df.columns and c in grasp_cache_df.columns]
    if "grasp_index" not in key_cols:
        raise ValueError(
            "integrity_check FAILED: grasp cache lacks a 'grasp_index' key column."
        )

    def _key_frame(df):
        k = df[key_cols].copy()
        k["mesh_hash"] = k["mesh_hash"].astype(str)
        if "scale" in k.columns:
            # round scale to avoid float-format mismatch between manifest & cache
            k["scale"] = pd.to_numeric(k["scale"], errors="coerce").round(9)
        k["grasp_index"] = pd.to_numeric(k["grasp_index"], errors="coerce").astype("Int64")
        return k

    man_keys = _key_frame(manifest_df)
    cache_keys = _key_frame(grasp_cache_df)

    report["n_manifest_rows"] = int(len(man_keys))
    report["n_grasp_rows"] = int(len(cache_keys))

    # duplicates in the grasp cache?
    dup_mask = cache_keys.duplicated(keep=False)
    n_dup = int(dup_mask.sum())
    report["duplicate_grasp_keys"] = n_dup
    if n_dup:
        raise ValueError(
            "integrity_check FAILED: grasp cache has %d duplicate key rows." % n_dup
        )

    # every manifest key present in the cache?
    merged = man_keys.merge(
        cache_keys.assign(_present=1), on=key_cols, how="left"
    )
    n_missing = int(merged["_present"].isna().sum())
    report["missing_grasp_rows"] = n_missing
    if n_missing:
        raise ValueError(
            "integrity_check FAILED: %d manifest row(s) have no grasp-cache "
            "entry (key cols=%s)." % (n_missing, key_cols)
        )

    report["ok"] = True
    return report


# --------------------------------------------------------------------------- #
# I/O helper
# --------------------------------------------------------------------------- #
def _write_df(df, out_path: str) -> None:
    """Write CSV at out_path and, when an engine exists, a .parquet sibling."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    base, ext = os.path.splitext(out_path)
    csv_path = out_path if ext.lower() == ".csv" else base + ".csv"
    df.to_csv(csv_path, index=False)
    parquet_path = base + ".parquet"
    try:
        df.to_parquet(parquet_path, index=False)
    except Exception:  # noqa: BLE001 - pyarrow/fastparquet may be absent; CSV is canonical
        pass


# --------------------------------------------------------------------------- #
# __main__ smoke test: tiny caches over the first ~10 grasp files
# --------------------------------------------------------------------------- #
def _smoke() -> int:
    """Build tiny shape+grasp caches over the first ~10 grasp files; print heads.

    Exits 0 (skip, not failure) with a clear message if deps/data/sibling
    modules are missing, so it stays compile/CI friendly.
    """
    try:
        pd = _require_pandas()
        _require_numpy()
    except ImportError as exc:
        print("[build_cache][smoke] SKIP: %s" % exc)
        return 0

    try:
        import h5py  # noqa: F401
    except ImportError:
        print("[build_cache][smoke] SKIP: h5py not installed (cannot read .h5).")
        return 0

    if not os.path.isdir(DEFAULT_GRASPS_DIR):
        print("[build_cache][smoke] SKIP: grasps dir not found: %s"
              % DEFAULT_GRASPS_DIR)
        return 0

    # Build a tiny manifest over the first ~10 objects via the sibling builder.
    try:
        try:
            from . import manifest as manifest_mod  # type: ignore
        except Exception:  # pragma: no cover
            import importlib

            manifest_mod = importlib.import_module("manifest")  # type: ignore
        out_manifest = os.path.join(REPO_ROOT, "cache", "manifest_smoke.csv")
        man = manifest_mod.build_manifest(
            grasps_dir=DEFAULT_GRASPS_DIR,
            resolver=None,
            n_per_object=manifest_mod.N_PER_OBJECT_DEFAULT,
            seed=0,
            out_csv=out_manifest,
            limit=10,
        )
    except Exception as exc:  # noqa: BLE001 - sibling/dep issue -> skip cleanly
        print("[build_cache][smoke] SKIP: could not build tiny manifest: %s" % exc)
        return 0

    if man is None or len(man) == 0:
        print("[build_cache][smoke] SKIP: empty manifest (no usable grasp files).")
        return 0

    cache_dir = os.path.join(REPO_ROOT, "cache")
    shape_out = os.path.join(cache_dir, "shape_features_smoke.csv")
    grasp_out = os.path.join(cache_dir, "grasp_features_smoke.csv")

    print("[build_cache][smoke] manifest: %d rows / %d objects"
          % (len(man), man[SHAPE_KEY].nunique()))

    # --- shape cache ---
    try:
        shape_df = build_shape_cache(
            man, shapenet_root=DEFAULT_SHAPENET_ROOT, out_path=shape_out
        )
    except Exception as exc:  # noqa: BLE001
        print("[build_cache][smoke] FAIL build_shape_cache: %s" % exc)
        return 1
    print("[build_cache][smoke] SHAPE head:")
    # Note: binvox_empty/binvox_error/grid_dim/scale are DROPPED before save;
    # show only surviving feature/metadata cols.
    show_cols = [c for c in (SHAPE_KEY, "binvox_source",
                             "n_voxels", "occupancy_ratio", "surface_ratio")
                 if c in shape_df.columns]
    print(shape_df[show_cols].head().to_string(index=False))

    # --- grasp cache (pose only + tiny contact validation sample) ---
    try:
        grasp_df = build_grasp_cache(
            man,
            grasps_dir=DEFAULT_GRASPS_DIR,
            shapenet_root=DEFAULT_SHAPENET_ROOT,
            out_path=grasp_out,
            with_contact=True,
            contact_limit=5,
        )
    except Exception as exc:  # noqa: BLE001
        print("[build_cache][smoke] FAIL build_grasp_cache: %s" % exc)
        return 1
    print("[build_cache][smoke] GRASP head:")
    # Note: gripper_width / pose_error / contact_error are DROPPED before save
    # (dead constant + bookkeeping); show only surviving feature/metadata cols.
    gshow = [c for c in (*GRASP_KEYS, "label", "tx", "approach_z",
                         "contact_found")
             if c in grasp_df.columns]
    print(grasp_df[gshow].head().to_string(index=False))

    # --- integrity check ---
    try:
        rep = integrity_check(man, shape_df, grasp_df)
    except Exception as exc:  # noqa: BLE001
        print("[build_cache][smoke] FAIL integrity_check: %s" % exc)
        return 1
    print("[build_cache][smoke] integrity_check PASS: %s" % rep)
    print("[build_cache][smoke] OK -> %s ; %s" % (shape_out, grasp_out))
    return 0


if __name__ == "__main__":
    raise SystemExit(_smoke())
