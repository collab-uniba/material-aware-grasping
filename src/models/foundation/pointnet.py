"""Foundation model A2: PointNet grasp-success classifier.

Owner: Antonio Bottalico ("modelli foundation", src/models/foundation/*).
(Shared = data/eval; Michele = novel "rete strana", src/models/novel/*.)

BINARY task: given a 3D object point cloud + a 6-DoF parallel-jaw grasp
pose, predict P(grasp success).

This module provides:
  - PointNetEncoder         : shared-MLP (Conv1d) + global max-pool -> embedding
  - PointNetGraspClassifier : object points (+ optional transformed gripper
                              points, 6-DOF-GraspNet "strong" variant) + pose
                              MLP, late fusion -> single logit
  - sample_point_cloud      : uniform mesh-surface sampling (trimesh), with a
                              documented fallback to binvox voxel-center sampling

Design references (to cite / position against):
  - 6-DOF GraspNet evaluator (Mousavian et al. 2019): concatenates transformed
    gripper points into the object cloud -> our `concat_gripper_points=True`
    "strong" variant.
  - PointNetGPD (Liang et al. 2019); PointNet (Qi et al. 2017) backbone.

torch is imported at module top (this is fine for `py_compile`); the __main__
smoke test degrades gracefully and exits 0 if torch is unavailable.

Data paths used here are RELATIVE to the repo root (DATA_ROOT =
dataset/ShapeNetSem_dato).
"""

from __future__ import annotations

import os
from typing import Optional

# --- Heavy imports guarded so the file always COMPILES and __main__ exits 0. ---
try:
    import numpy as np
    _HAS_NUMPY = True
except Exception:  # pragma: no cover - exercised only when numpy is absent
    np = None  # type: ignore
    _HAS_NUMPY = False

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _HAS_TORCH = True
except Exception:  # pragma: no cover - exercised only when torch is absent
    torch = None  # type: ignore
    F = None  # type: ignore
    _HAS_TORCH = False

    class _NNStub:
        """Minimal stand-in so `class X(nn.Module)` parses without torch."""

        class Module:  # noqa: D401 - simple placeholder
            def __init__(self, *a, **k):
                raise ImportError(
                    "PyTorch is not installed. Install torch to use the "
                    "PointNet foundation models (src/models/foundation/pointnet.py)."
                )

    nn = _NNStub()  # type: ignore


# Canonical panda parallel-jaw gripper width (metres). ACRONYM uses the Franka
# Panda gripper (gripper/type == b'panda'); per-file gripper/configuration gives
# the actual opening. Used to synthesise gripper geometry for the strong variant.
DEFAULT_GRIPPER_WIDTH = 0.08


# ----------------------------------------------------------------------------- #
# Gripper geometry (for the 6-DOF-GraspNet "strong" variant)
# ----------------------------------------------------------------------------- #
def gripper_control_points(width: float = DEFAULT_GRIPPER_WIDTH) -> np.ndarray:
    """Return a small (K, 3) point set sketching a parallel-jaw gripper.

    A coarse stick-figure (two fingers + a base bridge) in the gripper frame,
    with the grasp approach along +z and the closing axis along x. This is the
    canonical 6-DOF-GraspNet trick: these points get transformed by the grasp
    pose and concatenated to the object cloud so the network can "see" the
    gripper relative to the geometry.

    TODO(antonio): tune to the exact Franka Panda finger dimensions / depth.
    """
    hw = float(width) / 2.0
    depth = 0.06   # finger length along approach (+z)
    base = -0.02   # base plate offset behind the fingers
    pts = np.array(
        [
            [-hw, 0.0, 0.0],      # left finger tip
            [-hw, 0.0, depth],    # left finger base
            [hw, 0.0, 0.0],       # right finger tip
            [hw, 0.0, depth],     # right finger base
            [-hw, 0.0, base],     # left bridge end
            [hw, 0.0, base],      # right bridge end
            [0.0, 0.0, base],     # bridge centre
        ],
        dtype=np.float32,
    )
    return pts


def _transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Apply a 4x4 homogeneous transform to (N, 3) points -> (N, 3)."""
    points = np.asarray(points, dtype=np.float32)
    transform = np.asarray(transform, dtype=np.float32)
    homog = np.concatenate([points, np.ones((points.shape[0], 1), np.float32)], axis=1)
    out = homog @ transform.T
    return out[:, :3]


# ----------------------------------------------------------------------------- #
# PointNet encoder
# ----------------------------------------------------------------------------- #
class PointNetEncoder(nn.Module):
    """Shared-MLP (via Conv1d over points) + global max-pool -> embedding.

    Input : (B, C_in, N) point tensor (channels-first; default C_in=3 for xyz).
    Output: (B, emb_dim) permutation-invariant global feature.

    A deliberately small vanilla PointNet (no T-Net) for a CPU-friendly first
    implementation. TODO(antonio): optional input/feature T-Net alignment.
    """

    def __init__(self, in_channels: int = 3, emb_dim: int = 512):
        super().__init__()
        self.in_channels = in_channels
        self.emb_dim = emb_dim

        self.conv1 = nn.Conv1d(in_channels, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, emb_dim, 1)

        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(emb_dim)

    def forward(self, x):  # type: ignore[override]
        # Accept (B, N, C) as well as (B, C, N) for convenience.
        if x.dim() == 3 and x.shape[1] != self.in_channels and x.shape[2] == self.in_channels:
            x = x.transpose(1, 2).contiguous()
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.bn3(self.conv3(x))
        x = torch.max(x, dim=2)[0]  # global max-pool over the N points
        return x


# ----------------------------------------------------------------------------- #
# Pose MLP
# ----------------------------------------------------------------------------- #
class _PoseMLP(nn.Module):
    """Encodes the flattened 6-DoF grasp pose (+ gripper width) into a vector."""

    def __init__(self, in_dim: int = 17, hidden: int = 64, out_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
            nn.ReLU(),
        )

    def forward(self, p):  # type: ignore[override]
        return self.net(p)


# ----------------------------------------------------------------------------- #
# Full classifier
# ----------------------------------------------------------------------------- #
class PointNetGraspClassifier(nn.Module):
    """Object point cloud (+ optional gripper points) + pose -> success logit.

    Args:
        emb_dim: PointNet global feature size.
        pose_dim: dimensionality of the raw pose vector. Default 17 = flattened
            4x4 transform (16) + gripper width (1). If you only feed the upper
            3x4 + width, set pose_dim=13.
        concat_gripper_points: if True, run the 6-DOF-GraspNet "strong" variant
            where transformed gripper control points are concatenated to the
            object cloud with a 4th 0/1 channel marking gripper vs object; the
            pose branch is then optional/redundant but still fused for stability.
        n_classes: kept at 1 (BCEWithLogits binary head).

    Forward:
        points : (B, N, 3) object points (xyz). When concat_gripper_points is
                 set, the caller may pass (B, N, 4) where the last channel is the
                 gripper indicator; otherwise build it via `prepare_input`.
        pose   : (B, pose_dim) pose features. May be None when only the strong
                 geometric variant is used.
        returns: (B,) logits (squeeze of (B, 1)).
    """

    def __init__(
        self,
        emb_dim: int = 512,
        pose_dim: int = 17,
        concat_gripper_points: bool = False,
        hidden: int = 256,
        n_classes: int = 1,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.concat_gripper_points = concat_gripper_points
        self.pose_dim = pose_dim
        # When concatenating gripper points we add a 4th indicator channel.
        in_channels = 4 if concat_gripper_points else 3
        self.encoder = PointNetEncoder(in_channels=in_channels, emb_dim=emb_dim)

        self.use_pose = pose_dim is not None and pose_dim > 0
        pose_out = 64 if self.use_pose else 0
        if self.use_pose:
            self.pose_mlp = _PoseMLP(in_dim=pose_dim, out_dim=pose_out)

        fused_dim = emb_dim + pose_out
        self.head = nn.Sequential(
            nn.Linear(fused_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, n_classes),
        )

    def forward(self, points, pose=None):  # type: ignore[override]
        feat = self.encoder(points)  # (B, emb_dim)
        if self.use_pose:
            if pose is None:
                raise ValueError(
                    "pose is required (pose_dim>0); pass pose features or build "
                    "the model with pose_dim=0 for a geometry-only variant."
                )
            pfeat = self.pose_mlp(pose)
            feat = torch.cat([feat, pfeat], dim=1)
        logit = self.head(feat)
        return logit.squeeze(-1)

    # --- Strong-variant input builder -------------------------------------- #
    def prepare_input(self, object_points, transform, gripper_width: float = DEFAULT_GRIPPER_WIDTH):
        """Build the (N+K, 4) strong-variant cloud for ONE example (numpy).

        Concatenates the object cloud (indicator 0) with the gripper control
        points transformed by `transform` (indicator 1), per 6-DOF GraspNet.
        Returns a float32 numpy array; batch/tensor-ize downstream.
        """
        object_points = np.asarray(object_points, dtype=np.float32)[:, :3]
        gp = _transform_points(gripper_control_points(gripper_width), transform)
        obj = np.concatenate(
            [object_points, np.zeros((object_points.shape[0], 1), np.float32)], axis=1
        )
        grip = np.concatenate([gp, np.ones((gp.shape[0], 1), np.float32)], axis=1)
        return np.concatenate([obj, grip], axis=0)


# ----------------------------------------------------------------------------- #
# Point-cloud sampling
# ----------------------------------------------------------------------------- #
def sample_point_cloud(mesh_path: str, n: int = 2048, seed: int = 0) -> np.ndarray:
    """Uniformly sample `n` surface points from a mesh -> (n, 3) float32.

    Primary path uses `trimesh.sample.sample_surface` (area-weighted uniform
    sampling). If trimesh is unavailable OR the mesh cannot be loaded, falls
    back to sampling occupied voxel centres from the sibling 128^3 binvox file
    (this gives a volumetric, not strictly surface, cloud -- acceptable for a
    CPU-only first pass; documented limitation).

    Args:
        mesh_path: path to the .obj (relative to repo root is fine).
        n: number of points to return.
        seed: RNG seed for reproducibility (shared eval contract is seeded).

    Raises:
        FileNotFoundError if neither the mesh nor a fallback binvox exists.
    """
    rng = np.random.default_rng(seed)

    # --- Primary: trimesh surface sampling. --- #
    try:
        import trimesh  # type: ignore

        mesh = trimesh.load(mesh_path, force="mesh", process=False)
        if hasattr(mesh, "vertices") and len(getattr(mesh, "faces", [])) > 0:
            pts, _ = trimesh.sample.sample_surface(mesh, n, seed=seed)
            return np.asarray(pts, dtype=np.float32)
        # Some loads return a Scene / empty mesh -> fall through to fallback.
    except Exception:
        pass  # trimesh missing or load failed -> binvox fallback below.

    # --- Fallback: binvox voxel-centre sampling. --- #
    binvox_path = _binvox_path_for_mesh(mesh_path)
    if binvox_path is not None and os.path.exists(binvox_path):
        centres = _binvox_voxel_centres(binvox_path)
        if centres.shape[0] == 0:
            raise ValueError(f"binvox fallback returned no occupied voxels: {binvox_path}")
        # Sample with replacement if fewer occupied voxels than n.
        replace = centres.shape[0] < n
        idx = rng.choice(centres.shape[0], size=n, replace=replace)
        return centres[idx].astype(np.float32)

    raise FileNotFoundError(
        f"Could not sample point cloud: mesh '{mesh_path}' not loadable via "
        f"trimesh and no binvox fallback found at '{binvox_path}'."
    )


def _binvox_path_for_mesh(mesh_path: str) -> Optional[str]:
    """Guess the sibling binvox path for a given .obj path."""
    root, _ = os.path.splitext(mesh_path)
    cand = root + ".binvox"
    return cand


def _binvox_voxel_centres(binvox_path: str) -> np.ndarray:
    """Read a binvox file and return centres of occupied voxels in [0,1]^3.

    Minimal self-contained binvox reader (no external dep): parses the ASCII
    header (dims/translate/scale) then RLE-decodes the binary payload. Returns
    (K, 3) float32 coordinates normalised into the unit cube; the binvox
    translate/scale are NOT re-applied here (the eval pipeline z-scores /
    re-centres clouds anyway). TODO(antonio): honour translate+scale to put the
    fallback cloud in the same metric frame as the trimesh cloud.
    """
    with open(binvox_path, "rb") as f:
        line = f.readline().strip()
        if line != b"#binvox 1":
            raise ValueError(f"Not a binvox v1 file: {binvox_path} (got {line!r})")
        dims = None
        while True:
            line = f.readline().strip()
            if line.startswith(b"dim"):
                dims = [int(v) for v in line.split()[1:]]
            elif line.startswith(b"translate") or line.startswith(b"scale"):
                continue
            elif line == b"data":
                break
            else:
                # Unknown header line; stop if we hit data unexpectedly.
                if not line:
                    raise ValueError(f"Malformed binvox header: {binvox_path}")
        if dims is None or len(dims) != 3:
            raise ValueError(f"Missing/invalid dims in binvox: {binvox_path}")

        raw = f.read()

    # RLE decode: pairs of (value, count).
    values = np.frombuffer(raw, dtype=np.uint8)
    if values.size % 2 != 0:
        values = values[: values.size - (values.size % 2)]
    vals = values[0::2]
    counts = values[1::2].astype(np.int64)
    total = int(counts.sum())
    voxels = np.zeros(total, dtype=np.uint8)
    idx = 0
    for v, c in zip(vals.tolist(), counts.tolist()):
        if v:
            voxels[idx : idx + c] = 1
        idx += c

    nx, ny, nz = dims
    expected = nx * ny * nz
    if voxels.size < expected:
        voxels = np.concatenate([voxels, np.zeros(expected - voxels.size, np.uint8)])
    voxels = voxels[:expected]

    # binvox storage order is x, then z, then y (index = x*ny*nz + z*ny + y).
    occ = np.nonzero(voxels)[0]
    x = occ // (ny * nz)
    rem = occ % (ny * nz)
    z = rem // ny
    y = rem % ny
    coords = np.stack([x, y, z], axis=1).astype(np.float32)
    # Normalise voxel indices to centre coordinates in [0, 1].
    coords = (coords + 0.5) / np.array([nx, ny, nz], dtype=np.float32)
    return coords


# ----------------------------------------------------------------------------- #
# Smoke test
# ----------------------------------------------------------------------------- #
def _smoke_test() -> int:
    if not _HAS_NUMPY or not _HAS_TORCH:
        missing = ", ".join(
            n for n, ok in (("numpy", _HAS_NUMPY), ("torch", _HAS_TORCH)) if not ok
        )
        print(
            f"[pointnet] missing dependency: {missing} -> skipping forward-pass "
            "smoke test. File imports and compiles cleanly. exit 0."
        )
        return 0

    torch.manual_seed(0)
    B, N = 4, 1024

    # Vanilla late-fusion variant (object xyz + pose).
    model = PointNetGraspClassifier(emb_dim=256, pose_dim=17, concat_gripper_points=False)
    model.eval()
    pts = torch.randn(B, N, 3)
    pose = torch.randn(B, 17)
    with torch.no_grad():
        out = model(pts, pose)
    print(f"[pointnet] vanilla variant  -> logits shape {tuple(out.shape)}")
    assert out.shape == (B,)

    # Strong 6-DOF-GraspNet variant (4-channel cloud with gripper indicator).
    strong = PointNetGraspClassifier(emb_dim=256, pose_dim=17, concat_gripper_points=True)
    strong.eval()
    pts4 = torch.randn(B, N, 4)
    with torch.no_grad():
        out2 = strong(pts4, pose)
    print(f"[pointnet] strong variant   -> logits shape {tuple(out2.shape)}")
    assert out2.shape == (B,)

    # prepare_input numpy helper (single example).
    obj_np = np.random.randn(N, 3).astype(np.float32)
    tf = np.eye(4, dtype=np.float32)
    fused = strong.prepare_input(obj_np, tf, gripper_width=0.08)
    print(f"[pointnet] prepare_input    -> fused cloud shape {fused.shape}")

    print("[pointnet] smoke test OK. exit 0.")
    return 0


if __name__ == "__main__":
    raise SystemExit(_smoke_test())
