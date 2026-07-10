"""Feature extraction for grasp-success prediction.

Owner: Shared (data layer; consumed by both Antonio=foundation and Michele=novel).
Part of the data/eval CONTRACT: every model must derive its handcrafted features
from these functions so A1/A2/A3 are compared on identical inputs.

Provides:
  - pose_features(transform, gripper_width, com=None)  -> dict of scalar/array pose features
  - binvox_shape_features(binvox_path)                 -> dict of voxel-derived shape features
  - resolve_binvox_path(root, mesh_hash, prefer)       -> (path, source) for the binvox set
  - contact_features(transform, gripper_width, mesh_path, com=None)
                                                       -> physics-aware contact features
                                                          (pure-python .obj + numpy
                                                          Moller-Trumbore raycast;
                                                          graceful NaN-on-failure)

Design constraints (verified env: base Python 3.12, numpy only, NO ML libs, NO GPU):
  - Only hard dependency is numpy, and even that is import-guarded so the module
    COMPILES and its __main__ smoke test exits 0 with a clear message if numpy is
    absent.
  - binvox is parsed with a tiny PURE-PYTHON header + RLE-voxel reader, so NO
    open3d / trimesh / binvox_rw is required. Files are the standard "#binvox 1"
    format: ASCII header lines (dim / translate / scale / data) then run-length
    encoded (value, count) byte pairs over a flat z-fastest voxel grid.

All data paths are RELATIVE to the repo root.
"""

from __future__ import annotations

import os
import struct
from typing import Any, Dict, Optional

# ---------------------------------------------------------------------------
# Guarded heavy import. numpy is the only hard dep; guard it so this file still
# imports/compiles (and the smoke test reports cleanly) when numpy is missing.
# ---------------------------------------------------------------------------
try:
    import numpy as np  # type: ignore

    _HAVE_NUMPY = True
except Exception:  # pragma: no cover - exercised only on a bare interpreter
    np = None  # type: ignore
    _HAVE_NUMPY = False


# Repo-root-relative location of the data tree.
DATA_ROOT = "dataset/ShapeNetSem_dato"
SHAPENET_BACKUP = os.path.join(DATA_ROOT, "ShapeNetSem-backup")

# Two binvox sets ship with ShapeNetSem:
#   * models-binvox        -> SURFACE voxelisation (thin shell). VERIFIED to be
#                             valid for every object; this is the DEFAULT set the
#                             shape features standardise on (see internal notes:
#                             ~3% of the SOLID files are empty/truncated).
#   * models-binvox-solid  -> SOLID voxelisation (filled interior). Kept as a
#                             non-default option for callers who explicitly want
#                             filled-volume statistics.
BINVOX_SURFACE_DIR = os.path.join(SHAPENET_BACKUP, "models-binvox")
BINVOX_SOLID_DIR = os.path.join(SHAPENET_BACKUP, "models-binvox-solid")
# Backwards-compatible alias used by the original smoke test and any older
# caller. Points at the solid set it has always pointed at; new code should use
# resolve_binvox_path(...) (default prefer="surface") instead.
BINVOX_DIR = BINVOX_SOLID_DIR

# ShapeNetSem .obj meshes live here, one "<mesh_hash>.obj" per object.
OBJ_DIR = os.path.join(SHAPENET_BACKUP, "models-OBJ", "models")

# ---------------------------------------------------------------------------
# Panda parallel-jaw gripper geometry (NAMED CONSTANTS == documented ASSUMPTIONS)
# ---------------------------------------------------------------------------
# These describe how we cast the two finger contact rays in contact_features.
# They are our best-effort transcription of the Franka Panda hand used by
# ACRONYM and SHOULD BE VERIFIED against the NVlabs/acronym repo
# (acronym/scripts + the Panda gripper marker mesh) before being trusted as
# ground truth. The grasp frame convention (VERIFIED against the HDF5 schema and
# pose_features above): rotation column 0 = closing/jaw axis (+x), column 1 =
# binormal (+y), column 2 = approach (+z).
#
# CRITICAL geometry note (VERIFIED empirically on real grasps, see codebase
# memory): the ACRONYM grasp transform ORIGIN sits at the Panda HAND ROOT, NOT
# between the fingertips. The fingertips are offset FORWARD along +approach by a
# standoff of ~0.10-0.11 m; the contact pads then span back from the fingertip
# toward the hand over the finger depth. We measured the +approach distance from
# the grasp origin to the object surface over hundreds of SUCCESS grasps and
# found it tightly clustered around 0.09-0.10 m, which matches the documented
# Panda standoff minus part of the pad. We therefore cast the finger rays from a
# band of points along +approach spanning the contact pad, and keep the nearest
# antipodal pair.
PANDA_MAX_WIDTH = 0.08          # m, max jaw opening (fingertip-to-fingertip)
PANDA_FINGER_DEPTH = 0.041      # m, contact pad length along the approach (+z)
# Standoff from the grasp-frame origin (hand root) to the FINGERTIP plane along
# +approach. NVlabs/acronym uses ~0.1066 m; our empirical surface-hit median
# (~0.095 m) is consistent with the contact landing within the pad just behind
# the tip. VERIFY against acronym's gripper definition before trusting.
PANDA_FINGERTIP_STANDOFF = 0.1066
# Number of ray pairs swept along the pad (from the fingertip back toward the
# hand over PANDA_FINGER_DEPTH) -- robustly captures the real contact band.
PANDA_PAD_SAMPLES = 7
# Half-width search margin: we cast each finger ray from a little OUTSIDE the
# maximum half-opening so a contact anywhere within the jaw is captured even if
# gripper_width is unknown/under-reported.
PANDA_RAY_MARGIN = 0.005        # m, extra reach beyond the half-opening per side


def _require_numpy() -> None:
    if not _HAVE_NUMPY:
        raise ImportError(
            "numpy is required for feature extraction but is not installed "
            "(`pip install numpy`)."
        )


# ===========================================================================
# POSE FEATURES
# ===========================================================================
def pose_features(
    transform: "np.ndarray",
    gripper_width: float,
    com: "Optional[np.ndarray]" = None,
) -> Dict[str, Any]:
    """Features describing a single 6-DoF parallel-jaw grasp pose.

    Parameters
    ----------
    transform : (4, 4) array
        Homogeneous gripper pose in the object frame (ACRONYM grasps/transforms).
        Columns 0..2 of the upper-left 3x3 are the gripper x/y/z axes; for the
        Panda gripper the +z axis is the approach direction and the +x axis is
        the closing (jaw) direction.
    gripper_width : float
        Gripper opening width (gripper/configuration in the HDF5 file).
    com : (3,) array, optional
        Object centre of mass (object/com). If given we add
        distance-to-COM features, a cheap proxy for grasp leverage / torque.

    Returns
    -------
    dict
        Flat, JSON/CSV-friendly feature dict. Keys:
          tx, ty, tz                  : translation (gripper origin)
          dist_origin                 : ||translation||
          approach_x/y/z              : approach axis (rotation column 2)
          closing_x/y/z               : closing/jaw axis (rotation column 0)
          rot6d_0..rot6d_5            : continuous 6D rotation rep (Zhou 2019):
                                        first two rotation columns flattened
                                        (closing axis then binormal axis).
          quat_w/x/y/z                : unit quaternion of the rotation
          approach_dot_up             : alignment of approach with world +z
          gripper_width               : pass-through
          dist_to_com                 : ||translation - com||           (if com)
          approach_dot_to_com         : approach . unit(com - translation) (if com)
    """
    _require_numpy()

    T = np.asarray(transform, dtype=np.float64).reshape(4, 4)
    R = T[:3, :3]
    t = T[:3, 3]

    # Re-orthonormalise defensively (float64 transforms can drift slightly).
    R = _orthonormalize(R)

    closing = R[:, 0]   # x axis = jaw closing direction
    binormal = R[:, 1]  # y axis
    approach = R[:, 2]  # z axis = approach direction (Panda convention)

    feats: Dict[str, Any] = {
        "tx": float(t[0]),
        "ty": float(t[1]),
        "tz": float(t[2]),
        "dist_origin": float(np.linalg.norm(t)),
        "approach_x": float(approach[0]),
        "approach_y": float(approach[1]),
        "approach_z": float(approach[2]),
        "closing_x": float(closing[0]),
        "closing_y": float(closing[1]),
        "closing_z": float(closing[2]),
        # 6D continuous rotation representation (first two columns).
        "rot6d_0": float(closing[0]),
        "rot6d_1": float(closing[1]),
        "rot6d_2": float(closing[2]),
        "rot6d_3": float(binormal[0]),
        "rot6d_4": float(binormal[1]),
        "rot6d_5": float(binormal[2]),
        "approach_dot_up": float(approach[2]),  # approach . world +z
        "gripper_width": float(gripper_width),
    }

    qw, qx, qy, qz = _rotation_matrix_to_quaternion(R)
    feats["quat_w"] = float(qw)
    feats["quat_x"] = float(qx)
    feats["quat_y"] = float(qy)
    feats["quat_z"] = float(qz)

    if com is not None:
        com = np.asarray(com, dtype=np.float64).reshape(3)
        to_com = com - t
        d = float(np.linalg.norm(to_com))
        feats["dist_to_com"] = d
        if d > 1e-9:
            feats["approach_dot_to_com"] = float(np.dot(approach, to_com / d))
        else:
            feats["approach_dot_to_com"] = 0.0

    return feats


def _orthonormalize(R: "np.ndarray") -> "np.ndarray":
    """Nearest orthonormal matrix via SVD (handles minor float drift)."""
    try:
        U, _, Vt = np.linalg.svd(R)
        Ro = U @ Vt
        if np.linalg.det(Ro) < 0:  # keep it a proper rotation
            U[:, -1] *= -1.0
            Ro = U @ Vt
        return Ro
    except Exception:
        return R


def _rotation_matrix_to_quaternion(R: "np.ndarray"):
    """Convert a 3x3 rotation matrix to a (w, x, y, z) unit quaternion."""
    m00, m11, m22 = R[0, 0], R[1, 1], R[2, 2]
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif (m00 > m11) and (m00 > m22):
        s = np.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif m11 > m22:
        s = np.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    n = np.linalg.norm(q)
    if n > 1e-12:
        q = q / n
    # Canonical sign (w >= 0) to remove the double-cover ambiguity.
    if q[0] < 0:
        q = -q
    return q[0], q[1], q[2], q[3]


# ===========================================================================
# BINVOX PARSING + SHAPE FEATURES
# ===========================================================================
def _read_binvox(binvox_path: str):
    """Tiny pure-python reader for the binary "#binvox 1" format.

    Returns (voxels, dims, translate, scale) where ``voxels`` is a 3D
    boolean numpy array indexed [x, y, z]. The on-disk RLE stores voxels in
    x-major, then z, then y (z varies fastest) over a flat index; binvox's own
    convention is index = x*dim*dim + z*dim + y, which we reshape accordingly.
    """
    _require_numpy()

    with open(binvox_path, "rb") as fp:
        # --- ASCII header ---
        line = fp.readline().strip()
        if not line.startswith(b"#binvox"):
            raise ValueError(
                "Not a binvox file (bad magic): %r" % (line[:32],)
            )

        dims = None
        translate = (0.0, 0.0, 0.0)
        scale = 1.0
        while True:
            line = fp.readline()
            if not line:
                raise ValueError("Unexpected EOF in binvox header.")
            line = line.strip()
            if line == b"data":
                break
            parts = line.split()
            key = parts[0]
            if key == b"dim":
                dims = tuple(int(p) for p in parts[1:4])
            elif key == b"translate":
                translate = tuple(float(p) for p in parts[1:4])
            elif key == b"scale":
                scale = float(parts[1])
            # ignore any other header keys for forward-compat

        if dims is None:
            raise ValueError("binvox header missing 'dim'.")

        nx, ny, nz = dims
        total = nx * ny * nz

        # --- RLE voxel payload: (value, count) byte pairs ---
        raw = fp.read()

    flat = np.zeros(total, dtype=np.bool_)
    idx = 0
    i = 0
    n_raw = len(raw)
    while i + 1 < n_raw and idx < total:
        value = raw[i]
        count = raw[i + 1]
        i += 2
        if value:
            end = idx + count
            if end > total:
                end = total
            flat[idx:end] = True
        idx += count

    # binvox linear index = x * (ny*nz) + z * ny + y  ->  reshape (nx, nz, ny)
    vox = flat.reshape((nx, nz, ny))
    # transpose to a natural [x, y, z] layout
    vox = np.transpose(vox, (0, 2, 1))
    return vox, dims, translate, scale


def binvox_shape_features(binvox_path: str) -> Dict[str, Any]:
    """Voxel-derived global shape descriptors from a 128^3 (solid) binvox.

    Returns a flat dict of scale-free / lightly-scaled features so it can feed
    the A1 tabular branch and serve as side-info elsewhere:
      n_voxels            : number of occupied voxels
      grid_dim            : voxel grid resolution (assumes cubic)
      occupancy_ratio     : occupied / total grid cells  (fill fraction)
      bbox_dx/dy/dz       : occupied bounding-box extents in voxels
      bbox_aspect_xy      : dx / dy   (>=0; 0 if degenerate)
      bbox_aspect_xz      : dx / dz
      bbox_aspect_yz      : dy / dz
      extent_ratio_minmax : min(bbox extent) / max(bbox extent)  (flatness)
      bbox_fill_ratio     : n_voxels / bbox_volume   (how solid within its box)
      surface_voxels      : occupied voxels with >=1 empty 6-neighbour (proxy)
      surface_ratio       : surface_voxels / n_voxels  (surface-to-volume proxy)
      pa_extent_0/1/2     : principal-axis extents (sqrt of eigenvalues of the
                            voxel covariance, i.e. std-devs), sorted descending
      pa_aniso_01/02/12   : ratios of those principal extents (anisotropy)
      scale               : binvox 'scale' header (world size of the grid)
    All ratios are guarded against division-by-zero (return 0.0).

    NOTE: 'surface_voxels' is a boundary PROXY on the solid voxelisation, not a
    true mesh surface area. TODO: optionally use the non-solid (surface) binvox
    set if a more faithful surface estimate is needed.
    """
    _require_numpy()

    vox, dims, _translate, scale = _read_binvox(binvox_path)

    nx, ny, nz = dims
    total = float(nx * ny * nz)
    n_vox = int(vox.sum())

    feats: Dict[str, Any] = {
        "n_voxels": n_vox,
        "grid_dim": int(nx),
        "occupancy_ratio": (n_vox / total) if total > 0 else 0.0,
        "scale": float(scale),
    }

    if n_vox == 0:
        # Empty model: emit zeroed feature keys so the schema stays stable.
        for k in (
            "bbox_dx", "bbox_dy", "bbox_dz",
            "bbox_aspect_xy", "bbox_aspect_xz", "bbox_aspect_yz",
            "extent_ratio_minmax", "bbox_fill_ratio",
            "surface_voxels", "surface_ratio",
            "pa_extent_0", "pa_extent_1", "pa_extent_2",
            "pa_aniso_01", "pa_aniso_02", "pa_aniso_12",
        ):
            feats[k] = 0.0
        feats["surface_voxels"] = 0
        return feats

    xs, ys, zs = np.nonzero(vox)

    # --- axis-aligned bounding box of occupied voxels ---
    dx = float(xs.max() - xs.min() + 1)
    dy = float(ys.max() - ys.min() + 1)
    dz = float(zs.max() - zs.min() + 1)
    feats["bbox_dx"] = dx
    feats["bbox_dy"] = dy
    feats["bbox_dz"] = dz
    feats["bbox_aspect_xy"] = _safe_div(dx, dy)
    feats["bbox_aspect_xz"] = _safe_div(dx, dz)
    feats["bbox_aspect_yz"] = _safe_div(dy, dz)
    ext = [dx, dy, dz]
    feats["extent_ratio_minmax"] = _safe_div(min(ext), max(ext))
    bbox_vol = dx * dy * dz
    feats["bbox_fill_ratio"] = _safe_div(float(n_vox), bbox_vol)

    # --- boundary/surface proxy: occupied voxel with an empty 6-neighbour ---
    feats["surface_voxels"] = _count_surface_voxels(vox)
    feats["surface_ratio"] = _safe_div(float(feats["surface_voxels"]), float(n_vox))

    # --- principal-axis extents via second moments of the voxel cloud ---
    pts = np.stack([xs, ys, zs], axis=1).astype(np.float64)
    pts -= pts.mean(axis=0, keepdims=True)
    cov = (pts.T @ pts) / float(n_vox)
    try:
        eigvals = np.linalg.eigvalsh(cov)  # ascending
    except Exception:
        eigvals = np.array([0.0, 0.0, 0.0])
    eigvals = np.clip(eigvals[::-1], 0.0, None)  # descending
    e0, e1, e2 = (np.sqrt(eigvals) if eigvals.size == 3 else (0.0, 0.0, 0.0))
    feats["pa_extent_0"] = float(e0)
    feats["pa_extent_1"] = float(e1)
    feats["pa_extent_2"] = float(e2)
    feats["pa_aniso_01"] = _safe_div(float(e1), float(e0))
    feats["pa_aniso_02"] = _safe_div(float(e2), float(e0))
    feats["pa_aniso_12"] = _safe_div(float(e2), float(e1))

    return feats


def _safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b not in (0, 0.0) else 0.0


def _count_surface_voxels(vox: "np.ndarray") -> int:
    """Count occupied voxels exposed to empty space across any 6-neighbour.

    Vectorised: a voxel is "surface" if it is occupied AND at least one of its
    6 axis neighbours is empty (grid border counts as empty).
    """
    occ = vox
    # padded "empty everywhere outside" view via shifted comparisons
    exposed = np.zeros_like(occ, dtype=np.bool_)

    def _neighbor_empty(axis: int, direction: int) -> "np.ndarray":
        shifted = np.zeros_like(occ, dtype=np.bool_)
        sl_dst = [slice(None)] * 3
        sl_src = [slice(None)] * 3
        if direction > 0:
            sl_dst[axis] = slice(0, occ.shape[axis] - 1)
            sl_src[axis] = slice(1, occ.shape[axis])
        else:
            sl_dst[axis] = slice(1, occ.shape[axis])
            sl_src[axis] = slice(0, occ.shape[axis] - 1)
        shifted[tuple(sl_dst)] = occ[tuple(sl_src)]
        # neighbour empty where shifted-in occupancy is False; border = empty
        return ~shifted

    for axis in (0, 1, 2):
        for direction in (+1, -1):
            exposed |= _neighbor_empty(axis, direction)

    return int(np.count_nonzero(occ & exposed))


# ===========================================================================
# BINVOX PATH RESOLUTION
# ===========================================================================
def resolve_binvox_path(
    shapenet_root: str,
    mesh_hash: str,
    prefer: str = "surface",
):
    """Locate the binvox voxelisation file for an object.

    Standardises the codebase on the SURFACE binvox set (``models-binvox``),
    which is verified valid for every object, while still allowing the SOLID set
    (``models-binvox-solid``) as an explicit, non-default choice. The other set
    is always used as a fallback so a missing file in one set is recovered from
    the other when possible.

    Parameters
    ----------
    shapenet_root : str
        Either the dataset root, the ``ShapeNetSem-backup`` directory, or a
        directory that directly contains ``models-binvox`` /
        ``models-binvox-solid``. We try each layout, so callers can pass any of
        the conventional roots.
    mesh_hash : str
        Bare ShapeNetSem mesh hash (no ``wss.`` prefix, no extension).
    prefer : {"surface", "solid"}
        Which set to try first. Defaults to "surface" per the codebase decision.

    Returns
    -------
    (path, source) : (str, str) or (None, None)
        ``path`` is the resolved ``.binvox`` file and ``source`` is one of
        {"surface", "solid"} indicating which set it came from. If neither set
        has the file, returns ``(None, None)`` (caller should flag the object;
        cf. cleaning.detect_empty_binvox) rather than raising.
    """
    prefer = (prefer or "surface").strip().lower()
    order = ["surface", "solid"] if prefer != "solid" else ["solid", "surface"]

    # Resolve the directory that actually holds the two binvox subdirs. Accept
    # the dataset root, the backup dir, or a dir already containing them.
    backup_candidates = [
        shapenet_root,
        os.path.join(shapenet_root, "ShapeNetSem-backup"),
    ]
    backup = next(
        (
            c
            for c in backup_candidates
            if os.path.isdir(os.path.join(c, "models-binvox"))
            or os.path.isdir(os.path.join(c, "models-binvox-solid"))
        ),
        shapenet_root,  # fall back to the given root (file checks below fail soft)
    )

    dirs = {
        "surface": os.path.join(backup, "models-binvox"),
        "solid": os.path.join(backup, "models-binvox-solid"),
    }
    fname = "%s.binvox" % mesh_hash
    for src in order:
        cand = os.path.join(dirs[src], fname)
        if os.path.isfile(cand):
            return cand, src
    return None, None


# ===========================================================================
# CONTACT FEATURES
# ===========================================================================
# Stable schema for contact_features: every key is always present so the cache
# table has fixed columns even when a grasp fails to produce contacts.
_CONTACT_KEYS = (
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
)


def _empty_contact_features(
    reason: str, gripper_width: float
) -> Dict[str, Any]:
    """A fully-populated contact-feature dict for the failure / no-hit path.

    ``contact_found=False``, ``n_contacts=0``, all geometric features NaN, and a
    human-readable ``contact_reason``. NEVER raises -- batch extraction must keep
    going and cleaning's missingness handling deals with the NaNs.
    """
    nan = float("nan")
    feats: Dict[str, Any] = {
        "contact_found": False,
        "n_contacts": 0,
        "grasp_width_mesh": nan,
        "width_slack": nan,
        "antipodal_left": nan,
        "antipodal_right": nan,
        "antipodal_min": nan,
        "normal_disagreement": nan,
        "moment_arm": nan,
        "contact_reason": reason,
    }
    return feats


def _parse_obj_vertices_faces(mesh_path: str):
    """Pure-python .obj parser returning (vertices Nx3 float64, faces Mx3 int).

    Only ``v`` and ``f`` records are read. Faces are triangulated by a simple fan
    (so quads/n-gons become n-2 triangles) and the ``v/vt/vn`` token form is
    handled by taking the first slash-separated field. OBJ indices are 1-based
    and may be negative (relative to the end); both are normalised to 0-based.
    Returns (None, None) on any read/parse failure.
    """
    verts = []
    faces = []
    try:
        with open(mesh_path, "r", errors="replace") as fp:
            for line in fp:
                if not line:
                    continue
                c0 = line[0]
                if c0 == "v" and line[:2] == "v ":
                    parts = line.split()
                    if len(parts) >= 4:
                        verts.append(
                            (float(parts[1]), float(parts[2]), float(parts[3]))
                        )
                elif c0 == "f" and line[:2] == "f ":
                    parts = line.split()[1:]
                    idx = []
                    for tok in parts:
                        # token may be "v", "v/vt", "v//vn", "v/vt/vn"
                        vstr = tok.split("/", 1)[0]
                        if not vstr:
                            continue
                        idx.append(int(vstr))
                    if len(idx) >= 3:
                        # fan triangulation
                        for k in range(1, len(idx) - 1):
                            faces.append((idx[0], idx[k], idx[k + 1]))
    except Exception:
        return None, None

    if not verts or not faces:
        return None, None

    V = np.asarray(verts, dtype=np.float64)
    nV = V.shape[0]

    # Normalise 1-based / negative OBJ indices to 0-based, dropping bad faces.
    F = np.asarray(faces, dtype=np.int64)
    # negative -> relative to end (i + nV); positive -> i - 1
    F = np.where(F < 0, F + nV, F - 1)
    valid = np.all((F >= 0) & (F < nV), axis=1)
    F = F[valid]
    if F.shape[0] == 0:
        return None, None
    return V, F


def _raycast_moller_trumbore(origin, direction, V, F, max_t):
    """Vectorised Moller-Trumbore ray/triangle intersection.

    Casts a single ray ``origin + t*direction`` (``direction`` unit-length)
    against all triangles ``F`` over ``V`` and returns the NEAREST forward hit
    within (0, max_t].

    Returns (t, point, normal) for the closest hit, or (None, None, None) when
    the ray misses every triangle within range. The returned ``normal`` is the
    unit geometric face normal, sign-flipped so it points back toward the ray
    origin (the side the finger actually pushes against).
    """
    eps = 1e-12
    v0 = V[F[:, 0]]
    v1 = V[F[:, 1]]
    v2 = V[F[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0

    d = np.asarray(direction, dtype=np.float64)
    o = np.asarray(origin, dtype=np.float64)

    pvec = np.cross(d, e2)              # (M,3)
    det = np.einsum("ij,ij->i", e1, pvec)   # (M,)
    # Cull only true degeneracies; keep both face orientations (we shoot at a
    # closed-ish surface from inside the jaw, so either winding may face us).
    nondeg = np.abs(det) > eps
    if not np.any(nondeg):
        return None, None, None
    inv_det = np.zeros_like(det)
    inv_det[nondeg] = 1.0 / det[nondeg]

    tvec = o - v0                       # (M,3)
    u = np.einsum("ij,ij->i", tvec, pvec) * inv_det
    qvec = np.cross(tvec, e1)
    v = (d @ qvec.T) * inv_det
    t = np.einsum("ij,ij->i", e2, qvec) * inv_det

    hit = (
        nondeg
        & (u >= -1e-7)
        & (v >= -1e-7)
        & (u + v <= 1.0 + 1e-7)
        & (t > 1e-9)
        & (t <= max_t)
    )
    if not np.any(hit):
        return None, None, None

    t_hit = np.where(hit, t, np.inf)
    j = int(np.argmin(t_hit))
    t_best = float(t_hit[j])

    point = o + t_best * d
    n = np.cross(e1[j], e2[j])
    nn = np.linalg.norm(n)
    if nn <= eps:
        return None, None, None
    n = n / nn
    # Orient the normal toward the incoming ray (against the push direction).
    if np.dot(n, d) > 0:
        n = -n
    return t_best, point, n


def contact_features(
    transform: "np.ndarray",
    gripper_width: float,
    mesh_path: str,
    com: "Optional[np.ndarray]" = None,
    object_scale: "Optional[float]" = None,
) -> Dict[str, Any]:
    """Physics-aware parallel-jaw contact features via .obj raycasting.

    Casts the two finger contact rays of a Panda parallel-jaw gripper toward
    each other along the closing axis and intersects them with the object mesh
    to recover the actual contact geometry implied by a 6-DoF grasp pose.

    Frame / units (VERIFIED against the data, see internal notes): ACRONYM grasp
    transforms live in the object frame whose coordinates equal the raw .obj
    vertices multiplied by ``object/scale`` (confirmed empirically: raw .obj
    extents are ~100x the grasp-translation magnitudes, and raw_extent*scale
    matches them). We therefore scale the parsed mesh vertices by ``object/scale``
    BEFORE raycasting.

    Parameters
    ----------
    transform : (4, 4) array
        Gripper pose in the object frame. Column 0 = closing/jaw axis (+x),
        column 2 = approach (+z); translation = grasp origin between the fingers.
    gripper_width : float
        Commanded jaw opening (m); used for the width-slack feature.
    mesh_path : str
        Path to the object's ``.obj`` (raw ShapeNetSem units). Parsed pure-python.
    com : (3,) array, optional
        Object centre of mass in the object frame (object/com, ALREADY scaled);
        used for the moment-arm feature. If absent, ``moment_arm`` is NaN.
    object_scale : float, optional
        The ACRONYM ``object/scale`` for this mesh. PREFERRED input: when given,
        vertices are mapped to the grasp frame exactly as ``V * object_scale``.
        When omitted, we FALL BACK to an extent-matching estimate (documented as
        an assumption) that maps the raw bounding-box diagonal onto the grasp's
        reference magnitude; pass ``object_scale`` from the .h5 for fidelity.

    Returns
    -------
    dict
        Stable schema (keys always present), see ``_CONTACT_KEYS``:
          contact_found        : bool  -- True only if BOTH fingers hit
          n_contacts           : int   -- 0, 1 or 2 finger hits
          grasp_width_mesh     : float -- distance between the two contact points
          width_slack          : float -- gripper_width - grasp_width_mesh
          antipodal_left       : float -- |normal_L . closing_axis| in [0,1]
          antipodal_right      : float -- |normal_R . closing_axis| in [0,1]
          antipodal_min        : float -- min of the two (force-closure proxy)
          normal_disagreement  : float -- angle (rad) between the two normals;
                                          pi == perfectly opposed (ideal)
          moment_arm           : float -- ||contact_midpoint - com||  (if com)
          contact_reason       : str   -- "ok" or a short failure reason
        On ANY failure (missing/empty mesh, parse error, no hits) returns
        ``contact_found=False`` and NaNs with a reason -- it NEVER raises.
    """
    if not _HAVE_NUMPY:
        return _empty_contact_features("numpy_unavailable", gripper_width)

    gw = float(gripper_width) if gripper_width is not None else float("nan")

    if not mesh_path or not os.path.isfile(mesh_path):
        return _empty_contact_features("mesh_missing", gw)

    V, F = _parse_obj_vertices_faces(mesh_path)
    if V is None or F is None:
        return _empty_contact_features("mesh_parse_failed", gw)

    try:
        T = np.asarray(transform, dtype=np.float64).reshape(4, 4)
        R = _orthonormalize(T[:3, :3])
        origin = T[:3, 3].astype(np.float64)
        closing = R[:, 0]   # +x jaw axis
        approach = R[:, 2]  # +z approach axis

        # --- bring the raw mesh into the grasp/object frame -----------------
        # Grasp transforms are expressed in (raw_obj_vertices * object_scale).
        if object_scale is not None and np.isfinite(float(object_scale)) and float(object_scale) > 0:
            scale_used = float(object_scale)
        else:
            # FALLBACK assumption (no object_scale supplied): match the raw mesh
            # bounding-box diagonal to the grasp-frame reference magnitude. This
            # reproduces object/scale only approximately -- prefer passing the
            # real object_scale from the .h5.
            raw_diag = float(np.linalg.norm(V.max(axis=0) - V.min(axis=0))) or 1.0
            ref = (
                np.asarray(com, dtype=np.float64).reshape(3)
                if com is not None
                else origin
            )
            ref_mag = float(np.linalg.norm(ref)) or float(np.linalg.norm(origin)) or 1.0
            scale_used = ref_mag / raw_diag if raw_diag > 0 else 1.0
            if not np.isfinite(scale_used) or scale_used <= 0:
                scale_used = 1.0
        Vs = V * scale_used

        # --- finger ray geometry -------------------------------------------
        # The ACRONYM grasp origin is at the Panda HAND ROOT; the fingertips are
        # offset FORWARD along +approach by PANDA_FINGERTIP_STANDOFF, and the
        # contact pads span back from the tip toward the hand over
        # PANDA_FINGER_DEPTH (verified empirically: see the constants block).
        # Each finger sits a half-opening out along +/- closing and pushes INWARD.
        half = 0.5 * (gw if np.isfinite(gw) and gw > 0 else PANDA_MAX_WIDTH)
        reach = half + PANDA_RAY_MARGIN
        max_t = 2.0 * reach  # a ray may have to cross the whole jaw

        # Sweep a band of ray pairs along the pad (tip -> tip-minus-depth) and
        # keep the pad position whose two contacts are the closest antipodal pair
        # (smallest residual gap = the spot where the fingers actually clamp).
        n_samples = max(1, int(PANDA_PAD_SAMPLES))
        if n_samples == 1:
            depths = [PANDA_FINGERTIP_STANDOFF]
        else:
            depths = [
                PANDA_FINGERTIP_STANDOFF - PANDA_FINGER_DEPTH * (k / (n_samples - 1))
                for k in range(n_samples)
            ]

        # Best BOTH-sided pair (by smallest residual closing-axis gap).
        pL = pR = nL = nR = None
        best_gap = float("inf")
        # Fallback SINGLE-sided contact (nearest along its ray) if no pair found.
        sL_p = sL_n = None
        sR_p = sR_n = None
        sL_t = sR_t = float("inf")
        for depth in depths:
            center = origin + approach * depth
            # Left finger: outside on +closing, pushes -closing inward.
            lO = center + closing * reach
            # Right finger: outside on -closing, pushes +closing inward.
            rO = center - closing * reach
            t_l, p_l, n_l = _raycast_moller_trumbore(lO, -closing, Vs, F, max_t)
            t_r, p_r, n_r = _raycast_moller_trumbore(rO, closing, Vs, F, max_t)
            if p_l is not None and p_r is not None:
                # residual gap between the two contact points projected on the
                # closing axis (how far the fingers must still travel to clamp)
                gap = abs(float(np.dot(p_l - p_r, closing)))
                if gap < best_gap:
                    best_gap = gap
                    pL, pR, nL, nR = p_l, p_r, n_l, n_r
            if p_l is not None and t_l is not None and t_l < sL_t:
                sL_t, sL_p, sL_n = t_l, p_l, n_l
            if p_r is not None and t_r is not None and t_r < sR_t:
                sR_t, sR_p, sR_n = t_r, p_r, n_r

        if best_gap == float("inf"):
            # No depth produced a both-sided clamp; fall back to whatever single
            # side(s) we saw so antipodal_left/right can still be reported.
            pL, nL = sL_p, sL_n
            pR, nR = sR_p, sR_n
    except Exception as exc:  # never propagate -- keep the batch alive
        return _empty_contact_features("raycast_error:%s" % type(exc).__name__, gw)

    # A genuine two-finger clamp requires a both-sided hit AT THE SAME pad depth
    # (best_gap finite). Single-sided hits at different depths do NOT count as a
    # force-closure pair even if both pL and pR are set from the fallback.
    paired = best_gap != float("inf")
    n_contacts = 2 if paired else (int(pL is not None) + int(pR is not None))
    if n_contacts == 0:
        return _empty_contact_features("no_contact", gw)

    feats = _empty_contact_features("ok", gw)
    feats["n_contacts"] = n_contacts

    # Antipodal alignment of each available contact normal with the closing axis.
    if nL is not None:
        feats["antipodal_left"] = float(abs(np.dot(nL, closing)))
    if nR is not None:
        feats["antipodal_right"] = float(abs(np.dot(nR, closing)))

    if not paired:
        # Single-sided contact: not force-closure; report what we have, no
        # width/disagreement/midpoint (needs both points). n_contacts here is 1
        # or 2 single-sided touches, but never a validated clamp.
        feats["contact_found"] = False
        feats["contact_reason"] = "single_contact"
        vals = [v for v in (feats["antipodal_left"], feats["antipodal_right"])
                if isinstance(v, float) and np.isfinite(v)]
        if vals:
            feats["antipodal_min"] = float(min(vals))
        return feats

    # --- both fingers hit: full force-closure-style geometry ----------------
    feats["contact_found"] = True
    feats["contact_reason"] = "ok"

    width = float(np.linalg.norm(pL - pR))
    feats["grasp_width_mesh"] = width
    feats["width_slack"] = float(gw - width) if np.isfinite(gw) else float("nan")

    feats["antipodal_min"] = float(
        min(feats["antipodal_left"], feats["antipodal_right"])
    )

    # Angle between the two contact normals. For an ideal antipodal grasp the
    # normals are opposed -> angle == pi.
    cosang = float(np.clip(np.dot(nL, nR), -1.0, 1.0))
    feats["normal_disagreement"] = float(np.arccos(cosang))

    if com is not None:
        com_arr = np.asarray(com, dtype=np.float64).reshape(3)
        midpoint = 0.5 * (pL + pR)
        feats["moment_arm"] = float(np.linalg.norm(midpoint - com_arr))

    return feats


# ===========================================================================
# __main__ smoke test
# ===========================================================================
def _smoke() -> int:
    if not _HAVE_NUMPY:
        print("[features] SMOKE SKIPPED: numpy not installed; module still "
              "imports/compiles. Install numpy to run feature extraction.")
        return 0

    # --- pose_features always-runnable check (identity pose) ---
    T = np.eye(4)
    T[:3, 3] = [0.1, -0.2, 0.3]
    pf = pose_features(T, gripper_width=0.08, com=np.array([0.0, 0.0, 0.0]))
    assert "approach_z" in pf and "quat_w" in pf and "dist_to_com" in pf
    print("[features] pose_features OK: %d features (approach_z=%.3f, "
          "dist_to_com=%.3f)" % (len(pf), pf["approach_z"], pf["dist_to_com"]))

    # --- resolve_binvox_path on one real mesh hash (surface set default) ---
    sample_hash = None
    sample = None
    src = None
    if os.path.isdir(BINVOX_SURFACE_DIR):
        for name in sorted(os.listdir(BINVOX_SURFACE_DIR)):
            if name.endswith(".binvox"):
                sample_hash = name[: -len(".binvox")]
                break
    if sample_hash is None and os.path.isdir(BINVOX_SOLID_DIR):
        for name in sorted(os.listdir(BINVOX_SOLID_DIR)):
            if name.endswith(".binvox"):
                sample_hash = name[: -len(".binvox")]
                break

    if sample_hash is not None:
        sample, src = resolve_binvox_path(
            SHAPENET_BACKUP, sample_hash, prefer="surface"
        )
        print("[features] resolve_binvox_path('%s', prefer='surface') -> "
              "source=%s path=%s"
              % (sample_hash, src,
                 os.path.basename(sample) if sample else None))

    # --- binvox_shape_features on the resolved file ---
    if sample is None:
        print("[features] SMOKE: no .binvox found under '%s' / '%s'; binvox "
              "parser untested but module is OK."
              % (BINVOX_SURFACE_DIR, BINVOX_SOLID_DIR))
    else:
        try:
            sf = binvox_shape_features(sample)
            print("[features] binvox_shape_features OK on '%s' (set=%s):"
                  % (os.path.basename(sample), src))
            print("           dim=%d n_voxels=%d occ=%.4f surf_ratio=%.3f "
                  "extent_minmax=%.3f pa_aniso_01=%.3f"
                  % (sf["grid_dim"], sf["n_voxels"], sf["occupancy_ratio"],
                     sf["surface_ratio"], sf["extent_ratio_minmax"],
                     sf["pa_aniso_01"]))
        except Exception as exc:  # pragma: no cover
            print("[features] SMOKE FAILED on %s: %s" % (sample, exc))
            return 1

    # --- contact_features on one real object (graceful if .obj absent) ---
    # Use the resolved sample hash to find a matching .obj. The grasp pose here
    # is synthetic (we have no .h5 in this lightweight smoke), so we point the
    # closing axis straight at the object centroid -- this still exercises the
    # parser + Moller-Trumbore raycaster end to end.
    obj_path = None
    if sample_hash is not None:
        cand = os.path.join(OBJ_DIR, sample_hash + ".obj")
        if os.path.isfile(cand):
            obj_path = cand
    if obj_path is None and os.path.isdir(OBJ_DIR):
        for name in sorted(os.listdir(OBJ_DIR)):
            if name.endswith(".obj"):
                obj_path = os.path.join(OBJ_DIR, name)
                break

    if obj_path is None:
        print("[features] SMOKE: no .obj found under '%s'; contact_features "
              "untested but module is OK (it returns NaNs gracefully)." % OBJ_DIR)
        # Exercise the graceful-failure path so the function is at least called.
        cf = contact_features(np.eye(4), gripper_width=0.08, mesh_path="does/not/exist.obj")
        assert cf["contact_found"] is False and cf["contact_reason"] == "mesh_missing"
        print("[features] contact_features graceful-failure OK: reason=%s"
              % cf["contact_reason"])
        return 0

    # Build a plausible grasp pose centred on the mesh centroid, closing axis
    # along the mesh's shortest extent (a graspable direction for most objects).
    V, F = _parse_obj_vertices_faces(obj_path)
    if V is None:
        print("[features] SMOKE: could not parse '%s'; contact returns graceful "
              "failure." % os.path.basename(obj_path))
        cf = contact_features(np.eye(4), gripper_width=0.08, mesh_path=obj_path)
        print("[features] contact_features OK: found=%s n=%d reason=%s"
              % (cf["contact_found"], cf["n_contacts"], cf["contact_reason"]))
        return 0

    centroid = V.mean(axis=0)
    extent = V.max(axis=0) - V.min(axis=0)
    short_axis = int(np.argmin(extent))
    closing = np.zeros(3); closing[short_axis] = 1.0
    # any orthonormal completion
    tmp = np.array([1.0, 0.0, 0.0]) if short_axis != 0 else np.array([0.0, 1.0, 0.0])
    binormal = np.cross(closing, tmp); binormal /= (np.linalg.norm(binormal) or 1.0)
    approach = np.cross(closing, binormal)
    Tg = np.eye(4)
    Tg[:3, 0] = closing
    Tg[:3, 1] = binormal
    Tg[:3, 2] = approach
    Tg[:3, 3] = centroid  # origin at the mesh centroid (raw frame -> scale=1)

    cf = contact_features(
        Tg, gripper_width=0.08, mesh_path=obj_path,
        com=centroid, object_scale=1.0,
    )
    print("[features] contact_features OK on '%s':" % os.path.basename(obj_path))
    print("           found=%s n_contacts=%d width_mesh=%.4f slack=%.4f "
          "antipodal_min=%.3f norm_disagree=%.3f moment_arm=%.4f reason=%s"
          % (cf["contact_found"], cf["n_contacts"],
             cf["grasp_width_mesh"] if cf["grasp_width_mesh"] == cf["grasp_width_mesh"] else float("nan"),
             cf["width_slack"] if cf["width_slack"] == cf["width_slack"] else float("nan"),
             cf["antipodal_min"] if cf["antipodal_min"] == cf["antipodal_min"] else float("nan"),
             cf["normal_disagreement"] if cf["normal_disagreement"] == cf["normal_disagreement"] else float("nan"),
             cf["moment_arm"] if cf["moment_arm"] == cf["moment_arm"] else float("nan"),
             cf["contact_reason"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(_smoke())
