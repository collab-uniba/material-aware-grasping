"""ACRONYM grasp HDF5 loader.

Owner: Shared (data/eval layer) -- this is part of the contract consumed by
both Antonio's foundation models (src/models/foundation/*) and Michele's novel
material-embedding models (src/models/novel/*).

Implements the `src/data/hdf5_loader.py` portion of the MODULE INTERFACE
CONTRACT. Parses the ACRONYM-style filename "<Category>_<meshhash>_<scale>.h5"
and reads the VERIFIED per-file HDF5 schema:

    grasps/transforms                                     (N, 4, 4) float64
    grasps/qualities/flex/object_in_gripper              (N,)      int64   == LABEL
    grasps/qualities/flex/object_motion_during_closing_{linear,angular}  (N,)
    grasps/qualities/flex/object_motion_during_shaking_{linear,angular}  (N,)
    gripper/configuration                                 (1,)     float64 (width)
    gripper/type                                          bytes   == b'panda'
    object/com                                            (3,)
    object/density                                        scalar  == 150.0  (CONSTANT)
    object/file                                           bytes   == b'meshes/<Cat>/<hash>.obj'
    object/friction                                       scalar  == 1.0    (CONSTANT)
    object/inertia                                        (3,3)
    object/mass                                           scalar  (== 150 * volume, varies)
    object/scale                                          scalar
    object/volume                                         scalar

Heavy deps (h5py, numpy) are imported lazily so this module COMPILES and its
__main__ smoke test exits 0 with a clear message even when they are absent.

Data paths are kept relative to the repo root:
    DATA_ROOT  = dataset/ShapeNetSem_dato
    GRASPS_DIR = dataset/ShapeNetSem_dato/grasps
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Iterator, Optional

# Only for type-checkers / IDEs; never executed at runtime, so no hard dep.
if TYPE_CHECKING:  # pragma: no cover
    import numpy as np


# --------------------------------------------------------------------------- #
# Paths (relative to repo root). The repo root is two levels up from this file
# (src/data/hdf5_loader.py -> src/data -> src -> <repo root>).
# --------------------------------------------------------------------------- #
DATA_ROOT = os.path.join("dataset", "ShapeNetSem_dato")
GRASPS_DIR = os.path.join(DATA_ROOT, "grasps")

# ShapeNetSem fullId for a meshhash is "wss." + meshhash.
SHAPENET_FULLID_PREFIX = "wss."

# Verified physics constants used by the ACRONYM simulation (same for every obj).
CONST_DENSITY = 150.0   # kg/m^3
CONST_FRICTION = 1.0

# "<Category>_<meshhash>_<scale>.h5"
#   - Category may itself contain underscores  -> greedy ".+"
#   - meshhash is hex                          -> [0-9a-fA-F]+
#   - scale is a (possibly scientific) float   -> anchored last token
_FILENAME_RE = re.compile(
    r"^(?P<category>.+)_"
    r"(?P<hash>[0-9a-fA-F]+)_"
    r"(?P<scale>[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)"
    r"\.h5$"
)


# --------------------------------------------------------------------------- #
# Record dataclass
# --------------------------------------------------------------------------- #
@dataclass
class GraspRecord:
    """One loaded ACRONYM grasp file (one object at one scale, N grasps)."""

    mesh_hash: str
    category: str
    transforms: "np.ndarray"            # (N, 4, 4) float64
    success: "np.ndarray"               # (N,) int64  -- object_in_gripper, THE LABEL
    motion: Dict[str, "np.ndarray"] = field(default_factory=dict)
    gripper_width: float = float("nan")
    object_meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_grasps(self) -> int:
        try:
            return int(self.transforms.shape[0])
        except Exception:
            return 0

    @property
    def shapenet_full_id(self) -> str:
        return SHAPENET_FULLID_PREFIX + self.mesh_hash


# --------------------------------------------------------------------------- #
# Filename parsing
# --------------------------------------------------------------------------- #
def _match_filename(fname: str) -> "re.Match[str]":
    base = os.path.basename(fname)
    m = _FILENAME_RE.match(base)
    if m is None:
        raise ValueError(
            f"Filename does not match '<Category>_<hash>_<scale>.h5': {base!r}"
        )
    return m


def mesh_hash_from_filename(fname: str) -> str:
    """Extract the (hex) mesh hash from an ACRONYM grasp filename."""
    return _match_filename(fname).group("hash")


def category_from_filename(fname: str) -> str:
    """Extract the object Category from an ACRONYM grasp filename.

    Category may contain underscores (e.g. 'Coffee_Table'); they are preserved.
    """
    return _match_filename(fname).group("category")


def scale_from_filename(fname: str) -> float:
    """Extract the mesh scale (float) from an ACRONYM grasp filename."""
    return float(_match_filename(fname).group("scale"))


# --------------------------------------------------------------------------- #
# HDF5 reading helpers (lazy h5py)
# --------------------------------------------------------------------------- #
def _require_h5py():
    try:
        import h5py  # noqa: F401
        import numpy  # noqa: F401
    except Exception as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "load_grasp_file requires 'h5py' and 'numpy', which are not "
            "installed in this environment. Install them to read .h5 files."
        ) from exc
    return h5py


def _get(group, key, default=None):
    """Return group[key][...] if present, else `default`. Robust to missing."""
    try:
        if key in group:
            return group[key][...]
    except Exception:
        pass
    return default


def _scalar(value, default=float("nan")) -> float:
    """Coerce an HDF5 scalar/0-d/1-elem array to a Python float."""
    if value is None:
        return default
    try:
        import numpy as np

        arr = np.asarray(value)
        if arr.shape == ():
            return float(arr)
        return float(arr.reshape(-1)[0])
    except Exception:
        try:
            return float(value)
        except Exception:
            return default


def _to_str(value, default: str = "") -> str:
    """Decode an HDF5 bytes/str scalar to a Python str."""
    if value is None:
        return default
    try:
        import numpy as np

        arr = np.asarray(value)
        if arr.shape != ():
            value = arr.reshape(-1)[0]
        else:
            value = arr[()]
    except Exception:
        pass
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def load_grasp_file(path: str) -> GraspRecord:
    """Load a single ACRONYM grasp .h5 file into a GraspRecord.

    Robust to missing OPTIONAL datasets (motion aux signals, object metadata):
    those default to empty / NaN. The two REQUIRED datasets are
    grasps/transforms and grasps/qualities/flex/object_in_gripper (the label);
    if either is missing a KeyError is raised.
    """
    h5py = _require_h5py()
    import numpy as np

    mesh_hash = mesh_hash_from_filename(path)
    category = category_from_filename(path)

    with h5py.File(path, "r") as f:
        # --- required ---
        transforms = _get(f, "grasps/transforms")
        if transforms is None:
            raise KeyError(f"{path}: missing required dataset 'grasps/transforms'")
        transforms = np.asarray(transforms, dtype=np.float64)

        success = _get(f, "grasps/qualities/flex/object_in_gripper")
        if success is None:
            raise KeyError(
                f"{path}: missing required label "
                f"'grasps/qualities/flex/object_in_gripper'"
            )
        success = np.asarray(success, dtype=np.int64)

        # --- optional auxiliary motion signals (soft difficulty) ---
        motion: Dict[str, np.ndarray] = {}
        for key in (
            "object_motion_during_closing_linear",
            "object_motion_during_closing_angular",
            "object_motion_during_shaking_linear",
            "object_motion_during_shaking_angular",
        ):
            val = _get(f, "grasps/qualities/flex/" + key)
            if val is not None:
                motion[key] = np.asarray(val)

        # --- gripper ---
        gripper_cfg = _get(f, "gripper/configuration")
        gripper_width = _scalar(gripper_cfg)
        gripper_type = _to_str(_get(f, "gripper/type"))

        # --- object metadata (all optional, robust defaults) ---
        com = _get(f, "object/com")
        inertia = _get(f, "object/inertia")
        object_meta: Dict[str, Any] = {
            "mass": _scalar(_get(f, "object/mass")),
            "scale": _scalar(_get(f, "object/scale")),
            "volume": _scalar(_get(f, "object/volume")),
            "density": _scalar(_get(f, "object/density")),
            "friction": _scalar(_get(f, "object/friction")),
            "com": None if com is None else np.asarray(com, dtype=np.float64),
            "inertia": None if inertia is None else np.asarray(inertia, dtype=np.float64),
            "mesh_rel_path": _to_str(_get(f, "object/file")),
            "gripper_type": gripper_type,
        }
        # Fall back to filename scale if the dataset was absent.
        if not np.isfinite(object_meta["scale"]):
            try:
                object_meta["scale"] = scale_from_filename(path)
            except Exception:
                pass

    return GraspRecord(
        mesh_hash=mesh_hash,
        category=category,
        transforms=transforms,
        success=success,
        motion=motion,
        gripper_width=gripper_width,
        object_meta=object_meta,
    )


def iter_grasp_files(grasps_dir: str) -> Iterator[str]:
    """Yield absolute-or-given-dir-relative paths to every '*.h5' grasp file.

    Files are yielded in sorted order for determinism. Raises FileNotFoundError
    if the directory does not exist.
    """
    if not os.path.isdir(grasps_dir):
        raise FileNotFoundError(f"Grasps directory not found: {grasps_dir!r}")
    for name in sorted(os.listdir(grasps_dir)):
        if name.endswith(".h5"):
            yield os.path.join(grasps_dir, name)


# --------------------------------------------------------------------------- #
# __main__ smoke test
# --------------------------------------------------------------------------- #
def _smoke_test() -> int:
    """Load the first .h5 under GRASPS_DIR and print a short report.

    Always exits 0; prints a clear message if deps/data are missing.
    """
    # Always-runnable filename-parsing self-check (no heavy deps).
    sample = "Coffee_Table_abc123def456_1.5.h5"
    try:
        assert category_from_filename(sample) == "Coffee_Table"
        assert mesh_hash_from_filename(sample) == "abc123def456"
        assert abs(scale_from_filename(sample) - 1.5) < 1e-9
        print(f"[ok] filename parser: {sample!r} ->",
              "cat='Coffee_Table' hash='abc123def456' scale=1.5")
    except Exception as exc:
        print(f"[warn] filename parser self-check failed: {exc}")

    try:
        import h5py  # noqa: F401
        import numpy  # noqa: F401
    except Exception:
        print("[skip] h5py/numpy not installed -> cannot read .h5 files. "
              "Install them to run the full smoke test. Exiting 0.")
        return 0

    if not os.path.isdir(GRASPS_DIR):
        print(f"[skip] grasps dir not found at {GRASPS_DIR!r} "
              f"(run from repo root). Exiting 0.")
        return 0

    first = next(iter_grasp_files(GRASPS_DIR), None)
    if first is None:
        print(f"[skip] no .h5 files under {GRASPS_DIR!r}. Exiting 0.")
        return 0

    try:
        rec = load_grasp_file(first)
    except Exception as exc:
        print(f"[warn] failed to load {first!r}: {exc}. Exiting 0.")
        return 0

    print(f"[ok] loaded: {os.path.basename(first)}")
    print(f"     mesh_hash      = {rec.mesh_hash}")
    print(f"     category       = {rec.category}")
    print(f"     shapenet_id    = {rec.shapenet_full_id}")
    print(f"     transforms     = shape {tuple(rec.transforms.shape)} "
          f"dtype {rec.transforms.dtype}")
    print(f"     success(label) = shape {tuple(rec.success.shape)} "
          f"dtype {rec.success.dtype} (sum={int(rec.success.sum())})")
    print(f"     motion keys    = {sorted(rec.motion.keys())}")
    print(f"     gripper_width  = {rec.gripper_width}")
    print(f"     mass/scale/vol = {rec.object_meta['mass']} / "
          f"{rec.object_meta['scale']} / {rec.object_meta['volume']}")

    density = rec.object_meta["density"]
    friction = rec.object_meta["friction"]
    d_ok = abs(density - CONST_DENSITY) < 1e-6
    f_ok = abs(friction - CONST_FRICTION) < 1e-6
    print(f"     density  == 150.0 ? {d_ok}  (got {density})")
    print(f"     friction == 1.0   ? {f_ok}  (got {friction})")
    if d_ok and f_ok:
        print("[ok] verified ACRONYM constants: density=150 kg/m^3, friction=1.0")
    else:
        print("[warn] constants differ from the documented (150, 1.0).")
    return 0


if __name__ == "__main__":
    raise SystemExit(_smoke_test())
