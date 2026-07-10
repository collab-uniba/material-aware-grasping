"""A2 experiment driver: PointNet grasp-success classifier (descoped, CPU).

Owner: Antonio Bottalico ("modelli foundation", src/models/foundation/*).
Turns the written A2 module (``src/models/foundation/pointnet.py``) into the
rung-4 deliverable: train a SMALL PointNet over the FROZEN GroupKFold folds and
produce valid predictions + metrics on the same manifest as A1/A3.

First-cut design (rung-4 = "valid predictions, even if descoped")
-----------------------------------------------------------------
* VARIANT = vanilla late-fusion: a PointNet global feature over the object point
  cloud + an MLP over the grasp pose vector, concatenated -> logit. The cloud and
  the pose are in DIFFERENT coordinate frames (raw ShapeNetSem .obj vs the
  ACRONYM normalized-and-scaled grasp frame), which is fine for late fusion
  because the two branches are independent. The "strong" 6-DOF-GraspNet variant
  (transformed gripper points concatenated INTO the cloud) needs the two frames
  reconciled via the per-object ``scale`` + centroid -- deferred (see TODO).
* Point clouds are sampled once per mesh_hash (trimesh surface sampling, binvox
  fallback), CENTERED + unit-sphere NORMALIZED, and cached to disk as .npy.
* Pose vector = approach/closing axes + alignment dot-products + rot6d + (tx,ty,tz)
  + distance scalars + gripper width (20-D, A1's informative pose set), z-scored
  with TRAIN-fold statistics only (leakage-safe).
* CV = leave-one-fold-out over the precomputed ``fold`` column (the frozen split,
  identical to A1/A3). Default: evaluate one held-out fold for a fast read;
  pass --folds N to evaluate N folds and average.

Descoping knobs (PointNet is the CPU-bound rung, roadmap risk R1): --max-objects,
--max-per-object, --n-points, --epochs, --emb-dim keep it small on CPU.

Honest framing: on the balanced data the OBJECT shape carries little label signal
(success depends on the grasp pose relative to local geometry); vanilla late
fusion can only weakly model that interaction, so A2-vanilla is expected to sit
near the pose-only baseline. The strong variant is where the cloud earns its keep.

Usage
-----
    python -m src.experiments.run_a2_pointnet                       # sample, 1 fold
    python -m src.experiments.run_a2_pointnet --max-per-object 100 --epochs 12
    python -m src.experiments.run_a2_pointnet --dataprep data/processed/dataprep_full \
        --max-objects 1500 --max-per-object 60 --folds 2

    # NEW re-sim physics data (data/processed/resim_ext): A2 is the material-BLIND
    # deep baseline here (no material input) -> on the decisive subset it should
    # collapse toward the per-geometry base rate, the foil to A1-material/A3.
    # The package freezes the split as `fold_kfold` (auto-accepted) and ships raw
    # clouds at cache/clouds/2048_raw/, so run the strong variant at --n-points 2048.
    python -m src.experiments.run_a2_pointnet --dataprep data/processed/resim_ext \
        --variant strong --n-points 2048 --max-per-object 200 --folds 3 --device cuda
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd

from src.eval.metrics import compute_metrics
from src.data.features import OBJ_DIR, DATA_ROOT, resolve_binvox_path
from src.models.foundation.pointnet import (
    sample_point_cloud, PointNetGraspClassifier, gripper_control_points,
    DEFAULT_GRIPPER_WIDTH,
)

try:
    import torch
    from torch.utils.data import Dataset, DataLoader
except Exception as exc:  # pragma: no cover
    raise SystemExit(f"PyTorch is required to run A2 ({exc}); install torch in the venv.")

POSE_COLS = (
    "approach_x", "approach_y", "approach_z",       # gripper approach axis
    "closing_x", "closing_y", "closing_z",          # jaw closing axis
    "approach_dot_to_com", "approach_dot_up",        # alignment scalars
    "rot6d_0", "rot6d_1", "rot6d_2", "rot6d_3", "rot6d_4", "rot6d_5",  # rotation
    "tx", "ty", "tz",                                # translation
    "dist_origin", "dist_to_com",                    # distance scalars
    "gripper_width",                                 # jaw opening
)
CLOUD_CACHE_ROOT = os.path.join("cache", "clouds")


# --------------------------------------------------------------------------- #
# Point-cloud cache (per mesh_hash): sample -> center -> unit-sphere -> .npy
# --------------------------------------------------------------------------- #
def _normalize_cloud(pc: np.ndarray) -> np.ndarray:
    """Center to centroid and scale to unit max-norm (standard PointNet prep)."""
    pc = np.asarray(pc, dtype=np.float32)
    pc = pc - pc.mean(axis=0, keepdims=True)
    scale = float(np.max(np.linalg.norm(pc, axis=1)))
    if scale > 1e-9:
        pc = pc / scale
    return pc.astype(np.float32)


def get_cloud(mesh_hash: str, n_points: int, normalize: bool = True) -> Optional[np.ndarray]:
    """Return an (n_points, 3) cloud for a mesh_hash, or None if absent.

    normalize=True  -> centered + unit-sphere (vanilla branch).
    normalize=False -> RAW sampled coords (the strong variant scales them into the
                       grasp frame per row via the manifest object_scale).
    Disk-cached under cache/clouds/<n_points | n_points_raw>/<hash>.npy.
    """
    sub = str(n_points) if normalize else f"{n_points}_raw"
    cache_dir = os.path.join(CLOUD_CACHE_ROOT, sub)
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"{mesh_hash}.npy")
    if os.path.exists(cache_path):
        return np.load(cache_path)

    obj = os.path.join(OBJ_DIR, f"{mesh_hash}.obj")
    src_path = obj if os.path.exists(obj) else None
    if src_path is None:
        bv, _ = resolve_binvox_path(DATA_ROOT, mesh_hash, "surface")
        src_path = bv if (bv and os.path.exists(bv)) else None
    if src_path is None:
        return None
    try:
        pc = sample_point_cloud(src_path, n=n_points, seed=0)
    except Exception:
        return None
    pc = _normalize_cloud(pc) if normalize else np.asarray(pc, dtype=np.float32)
    np.save(cache_path, pc)
    return pc


def preload_clouds(mesh_hashes: Sequence[str], n_points: int,
                   normalize: bool = True) -> Dict[str, np.ndarray]:
    """Sample+cache clouds for all unique mesh_hashes; return {hash: (n,3)}."""
    uniq = sorted(set(mesh_hashes))
    clouds: Dict[str, np.ndarray] = {}
    t0 = time.time()
    for i, h in enumerate(uniq, 1):
        c = get_cloud(h, n_points, normalize=normalize)
        if c is not None:
            clouds[h] = c
        if i % 200 == 0 or i == len(uniq):
            print(f"  clouds {i}/{len(uniq)} ({len(clouds)} ok) "
                  f"[{time.time()-t0:.1f}s]", flush=True)
    return clouds


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class GraspCloudDataset(Dataset):
    def __init__(self, clouds: Dict[str, np.ndarray], hashes, poses, labels):
        self.clouds = clouds
        self.hashes = list(hashes)
        self.poses = np.asarray(poses, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.hashes)

    def __getitem__(self, i):
        cloud = torch.from_numpy(self.clouds[self.hashes[i]])      # (N, 3)
        pose = torch.from_numpy(self.poses[i])                     # (P,)
        y = torch.tensor(self.labels[i], dtype=torch.float32)      # scalar
        return cloud, pose, y


# --------------------------------------------------------------------------- #
# STRONG variant (6-DOF-GraspNet): gripper points reconciled INTO the cloud
# --------------------------------------------------------------------------- #
STRONG_EXTRA_COLS = ("quat_w", "quat_x", "quat_y", "quat_z")


def quat_to_R(q) -> np.ndarray:
    """(w, x, y, z) unit quaternion -> (3, 3) rotation matrix (float32)."""
    w, x, y, z = (float(v) for v in q)
    n = (w * w + x * x + y * y + z * z) ** 0.5
    if n < 1e-12:
        return np.eye(3, dtype=np.float32)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ], dtype=np.float32)


def build_strong_input(raw_cloud, scale, quat, t, gripper_width) -> np.ndarray:
    """Reconcile object cloud + transformed gripper points into one (N+K, 4) cloud.

    Per the VERIFIED ACRONYM frame convention (features.contact_features): grasp
    transforms live in the frame ``raw_obj_vertices * object_scale`` (no centering).
    So: (1) map the raw object cloud into the grasp frame by ``* scale``;
    (2) place the Panda gripper control points via the grasp pose R|t (R from the
    quaternion, t = translation); (3) tag object points with indicator channel 0
    and gripper points with 1; (4) jointly center + unit-sphere normalize the xyz
    so the net sees the gripper in the correct RELATIVE position to the geometry.
    """
    obj = raw_cloud.astype(np.float32) * float(scale)             # (N,3) grasp frame
    R = quat_to_R(quat)
    gp_local = gripper_control_points(float(gripper_width))       # (K,3) gripper frame
    gp = gp_local @ R.T + np.asarray(t, dtype=np.float32)         # (K,3) grasp frame
    obj4 = np.concatenate([obj, np.zeros((obj.shape[0], 1), np.float32)], axis=1)
    gp4 = np.concatenate([gp, np.ones((gp.shape[0], 1), np.float32)], axis=1)
    comb = np.concatenate([obj4, gp4], axis=0)                   # (N+K, 4)
    xyz = comb[:, :3] - comb[:, :3].mean(axis=0, keepdims=True)
    s = float(np.max(np.linalg.norm(xyz, axis=1)))
    if s > 1e-9:
        xyz = xyz / s
    comb[:, :3] = xyz
    return comb.astype(np.float32)


def build_canon_input(raw_cloud, scale, quat, t, gripper_width) -> np.ndarray:
    """CANONICALIZED grasp-conditioned cloud (CanonGrasp) -> (N+K, 4).

    Same scene as build_strong_input, but expressed in the GRIPPER FRAME:
        p' = R^T (p - t)        (R from the grasp quaternion, t = grasp translation)
    so the gripper is ALWAYS axis-aligned at the origin (approach=+z, closing=+x).
    The encoder then sees only CONTACT GEOMETRY, not orientation (pose-invariant) ->
    this is the fix for the broken pose-agnostic deep net (PointNetGPD-style canon).
    Object points get indicator 0, the K Panda gripper control points (already in the
    gripper frame) get indicator 1; then center + unit-sphere normalize.
    """
    R = quat_to_R(quat)                                          # (3,3) gripper axes in obj frame
    obj = raw_cloud.astype(np.float32) * float(scale)            # (N,3) grasp/obj frame
    obj_c = (obj - np.asarray(t, dtype=np.float32)) @ R          # (N,3) gripper frame = R^T (p - t)
    gp = gripper_control_points(float(gripper_width))            # (K,3) ALREADY in gripper frame
    obj4 = np.concatenate([obj_c, np.zeros((obj_c.shape[0], 1), np.float32)], axis=1)
    gp4 = np.concatenate([gp, np.ones((gp.shape[0], 1), np.float32)], axis=1)
    comb = np.concatenate([obj4, gp4], axis=0)                   # (N+K, 4)
    xyz = comb[:, :3] - comb[:, :3].mean(axis=0, keepdims=True)
    s = float(np.max(np.linalg.norm(xyz, axis=1)))
    if s > 1e-9:
        xyz = xyz / s
    comb[:, :3] = xyz
    return comb.astype(np.float32)


def build_canon_local_input(raw_cloud, scale, quat, t, gripper_width,
                            n_local=256, seed=0) -> np.ndarray:
    """LOCAL contact-region stream (CanonGrasp dual-stream) -> (n_local+K, 4).

    Canonicalize into the gripper frame (R^T (p-t)), then KEEP only points in the
    contact box around the fingers (|x|<=w/2+m, |y|<=ym, -m<=z<=depth+m) — where
    hold/fail is decided. Pad/subsample object points to a FIXED n_local (so the
    precompute tensor stays fixed-size), append the K gripper control points, add
    a 0/1 indicator channel, center+unit-sphere normalize. Falls back to the whole
    canon object if too few points fall in the box.
    """
    R = quat_to_R(quat)
    obj = raw_cloud.astype(np.float32) * float(scale)
    obj_c = (obj - np.asarray(t, dtype=np.float32)) @ R          # gripper frame
    w = float(gripper_width); m = 0.02
    box = ((np.abs(obj_c[:, 0]) <= w / 2 + m) & (np.abs(obj_c[:, 1]) <= 0.04) &
           (obj_c[:, 2] >= -m) & (obj_c[:, 2] <= 0.10))
    pts = obj_c[box] if int(box.sum()) >= 16 else obj_c
    rng = np.random.default_rng(seed)
    if pts.shape[0] >= n_local:
        sel = rng.choice(pts.shape[0], n_local, replace=False)
    else:
        sel = rng.choice(pts.shape[0], n_local, replace=True)    # pad by resampling
    pts = pts[sel]
    gp = gripper_control_points(w)
    obj4 = np.concatenate([pts, np.zeros((pts.shape[0], 1), np.float32)], axis=1)
    gp4 = np.concatenate([gp, np.ones((gp.shape[0], 1), np.float32)], axis=1)
    comb = np.concatenate([obj4, gp4], axis=0)
    xyz = comb[:, :3] - comb[:, :3].mean(axis=0, keepdims=True)
    s = float(np.max(np.linalg.norm(xyz, axis=1)))
    if s > 1e-9:
        xyz = xyz / s
    comb[:, :3] = xyz
    return comb.astype(np.float32)


class StrongGraspDataset(Dataset):
    """Builds the (N+K, 4) 6-DOF-GraspNet input per grasp from RAW (unnormalized) clouds."""

    def __init__(self, raw_clouds, hashes, scales, quats, trans, widths, poses, labels):
        self.raw_clouds = raw_clouds
        self.hashes = list(hashes)
        self.scales = np.asarray(scales, dtype=np.float32)
        self.quats = np.asarray(quats, dtype=np.float32)
        self.trans = np.asarray(trans, dtype=np.float32)
        self.widths = np.asarray(widths, dtype=np.float32)
        self.poses = np.asarray(poses, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.hashes)

    def __getitem__(self, i):
        comb = build_strong_input(self.raw_clouds[self.hashes[i]], self.scales[i],
                                  self.quats[i], self.trans[i], self.widths[i])
        return (torch.from_numpy(comb), torch.from_numpy(self.poses[i]),
                torch.tensor(self.labels[i], dtype=torch.float32))


# --------------------------------------------------------------------------- #
# Data prep: load manifest + pose, descope, attach clouds
# --------------------------------------------------------------------------- #
def load_rows(
    dataprep_dir: str, *, max_objects: Optional[int], max_per_object: Optional[int],
    seed: int, variant: str = "vanilla",
) -> pd.DataFrame:
    extra = list(STRONG_EXTRA_COLS) if variant == "strong" else []
    man = pd.read_csv(os.path.join(dataprep_dir, "manifest_folds.csv"))
    # The RESIM package (data/processed/resim_ext) freezes its split as `fold_kfold`;
    # the ACRONYM dataprep uses `fold`. Accept either so A2 runs unchanged on the
    # new physics data. (manifest is long-form one row per (grasp, material); A2 is
    # material-blind, so it just sees each geometry once per material with its label.)
    if "fold" not in man.columns and "fold_kfold" in man.columns:
        man = man.rename(columns={"fold_kfold": "fold"})
    grasp_path = os.path.join(dataprep_dir, "grasp_features.csv")
    # The full build may drop columns the sample keeps (e.g. constant
    # gripper_width); read only the columns actually present, warn on the rest.
    header = pd.read_csv(grasp_path, nrows=0).columns.tolist()
    want = ["mesh_hash", "scale", "grasp_index", *POSE_COLS, *extra]
    use = [c for c in want if c in header]
    missing = [c for c in want if c not in header]
    if missing:
        print(f"[A2] note: columns absent in {os.path.basename(dataprep_dir)}/"
              f"grasp_features.csv -> dropped: {missing}")
    grasp = pd.read_csv(grasp_path, low_memory=False, usecols=use)
    df = man.merge(grasp, on=["mesh_hash", "scale", "grasp_index"], how="inner")

    rng = np.random.RandomState(seed)
    if max_objects is not None:
        keep = rng.permutation(df["mesh_hash"].unique())[:max_objects]
        df = df[df["mesh_hash"].isin(set(keep))]
    if max_per_object is not None and max_per_object > 0:   # 0 -> no cap = ALL rows
        # Shuffle globally, then keep the first <=max_per_object rows per object.
        # (groupby.head preserves the group-key column, unlike groupby.apply.)
        df = (df.sample(frac=1.0, random_state=seed)
                .groupby("mesh_hash", group_keys=False)
                .head(max_per_object)
                .reset_index(drop=True))
    cols = [c for c in (list(POSE_COLS) + extra) if c in df.columns]
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    df = df.dropna(subset=cols).reset_index(drop=True)
    return df


# --------------------------------------------------------------------------- #
# Train / eval one held-out fold
# --------------------------------------------------------------------------- #
def train_eval_fold(
    df: pd.DataFrame, clouds: Dict[str, np.ndarray], test_fold: int, *,
    emb_dim: int, epochs: int, batch: int, lr: float, seed: int,
    variant: str = "vanilla", lr_schedule: str = "cosine", eval_every: int = 0,
    device=None, workers: int = 0, return_preds: bool = False,
    out_dir: Optional[str] = None, resume: bool = True,
) -> Optional[Dict[str, float]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = device if device is not None else torch.device("cpu")

    has_cloud = df["mesh_hash"].isin(clouds.keys()).to_numpy()
    fold = df["fold"].astype(int).to_numpy()
    tr_mask = has_cloud & (fold != test_fold)
    te_mask = has_cloud & (fold == test_fold)
    # RESIM contract: evaluate on REAL materials only (synthetics stay train-only).
    if "is_real" in df.columns:
        _real = df["is_real"].astype(str).str.lower().isin(["true", "1"]).to_numpy()
        te_mask = te_mask & _real
    if tr_mask.sum() < batch or te_mask.sum() == 0:
        print(f"  fold {test_fold}: not enough data (tr={tr_mask.sum()}, te={te_mask.sum()})")
        return None

    # Pose z-scored on TRAIN only (leakage-safe). Use only the pose columns
    # present in this dataprep (the full build dropped constant gripper_width).
    pose_cols = [c for c in POSE_COLS if c in df.columns]
    pose = df[pose_cols].to_numpy(dtype=np.float32)
    mu = pose[tr_mask].mean(axis=0, keepdims=True)
    sd = pose[tr_mask].std(axis=0, keepdims=True) + 1e-6
    pose = (pose - mu) / sd

    hashes = df["mesh_hash"].to_numpy()
    labels = df["label"].astype(np.float32).to_numpy()

    if variant == "strong":
        scales = df["scale"].to_numpy(dtype=np.float32)
        quats = df[list(STRONG_EXTRA_COLS)].to_numpy(dtype=np.float32)
        trans = df[["tx", "ty", "tz"]].to_numpy(dtype=np.float32)
        widths = (df["gripper_width"].to_numpy(dtype=np.float32)
                  if "gripper_width" in df.columns
                  else np.full(len(df), DEFAULT_GRIPPER_WIDTH, dtype=np.float32))
        ds_tr = StrongGraspDataset(clouds, hashes[tr_mask], scales[tr_mask],
                                   quats[tr_mask], trans[tr_mask], widths[tr_mask],
                                   pose[tr_mask], labels[tr_mask])
        ds_te = StrongGraspDataset(clouds, hashes[te_mask], scales[te_mask],
                                   quats[te_mask], trans[te_mask], widths[te_mask],
                                   pose[te_mask], labels[te_mask])
    else:
        ds_tr = GraspCloudDataset(clouds, hashes[tr_mask], pose[tr_mask], labels[tr_mask])
        ds_te = GraspCloudDataset(clouds, hashes[te_mask], pose[te_mask], labels[te_mask])
    pin = dev.type == "cuda"
    dl_tr = DataLoader(ds_tr, batch_size=batch, shuffle=True, drop_last=True,
                       num_workers=workers, pin_memory=pin, persistent_workers=workers > 0)
    dl_te = DataLoader(ds_te, batch_size=512, shuffle=False,
                       num_workers=workers, pin_memory=pin, persistent_workers=workers > 0)

    model = PointNetGraspClassifier(
        emb_dim=emb_dim, pose_dim=len(pose_cols),
        concat_gripper_points=(variant == "strong"),
        hidden=128, dropout=0.3,
    ).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = torch.nn.BCEWithLogitsLoss()
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
             if lr_schedule == "cosine" else None)

    # --- epoch-level checkpoint/resume (reboot-safety) ----------------------- #
    # Atomically save {model, opt, sched, epoch} after every epoch so a reboot
    # mid-fold resumes from the last finished epoch instead of restarting the fold.
    ckpt_file = None
    start_epoch = 0
    if out_dir is not None:
        _ckdir = os.path.join(out_dir, "ckpt")
        os.makedirs(_ckdir, exist_ok=True)
        ckpt_file = os.path.join(_ckdir, f"fold{test_fold}.pt")
        if resume and os.path.isfile(ckpt_file):
            try:
                ck = torch.load(ckpt_file, map_location=dev)
                model.load_state_dict(ck["model"])
                opt.load_state_dict(ck["opt"])
                if sched is not None and ck.get("sched") is not None:
                    sched.load_state_dict(ck["sched"])
                start_epoch = int(ck["epoch"]) + 1
                print(f"  fold {test_fold}: RESUME da epoch {start_epoch}/{epochs} "
                      f"({os.path.basename(ckpt_file)})", flush=True)
            except Exception as _e:
                print(f"  fold {test_fold}: checkpoint illeggibile ({_e}) -> riparto da 0",
                      flush=True)
                start_epoch = 0

    def _save_epoch_ckpt(ep):
        if ckpt_file is None:
            return
        tmp = ckpt_file + ".tmp"
        torch.save({"epoch": int(ep), "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "sched": (sched.state_dict() if sched is not None else None)}, tmp)
        os.replace(tmp, ckpt_file)        # atomico: nessun file mezzo-scritto dopo un reboot

    def _predict(dl):
        model.eval()
        ys, ps = [], []
        with torch.no_grad():
            for cloud, pose_b, y in dl:
                cloud = cloud.to(dev, non_blocking=True)
                pose_b = pose_b.to(dev, non_blocking=True)
                p = torch.sigmoid(model(cloud, pose_b))
                ps.append(p.cpu().numpy()); ys.append(y.numpy())
        model.train()
        return np.concatenate(ys), np.concatenate(ps)

    model.train()
    for ep in range(start_epoch, epochs):
        tot, nb = 0.0, 0
        for cloud, pose_b, y in dl_tr:
            cloud = cloud.to(dev, non_blocking=True)
            pose_b = pose_b.to(dev, non_blocking=True)
            y = y.to(dev, non_blocking=True)
            opt.zero_grad()
            logit = model(cloud, pose_b)
            loss = lossf(logit, y)
            loss.backward()
            opt.step()
            tot += loss.item(); nb += 1
        if sched is not None:
            sched.step()
        msg = f"  fold {test_fold} epoch {ep+1}/{epochs}  loss={tot/max(nb,1):.4f}"
        if eval_every and ((ep + 1) % eval_every == 0 or ep + 1 == epochs):
            yt, ysc = _predict(dl_te)
            msg += f"  test_roc_auc={compute_metrics(yt, ysc)['roc_auc']:.3f}"
        print(msg, flush=True)
        _save_epoch_ckpt(ep)              # persisti SUBITO la fine epoca (reboot-safe)

    y_true, y_score = _predict(dl_te)
    m = compute_metrics(y_true, y_score)                       # POOLED (all test rows)
    m["fold"] = int(test_fold)
    m["n_train"] = int(tr_mask.sum()); m["n_test"] = int(te_mask.sum())
    # DECISIVE subset of the test fold. dl_te is shuffle=False, so y_true/y_score are
    # in te_mask order and align row-for-row with df["decisive"][te_mask]. The flag is
    # present iff the manifest was built --all-rows. Report pooled AND decisive (dec_*)
    # -> docs/PER_ANTONIO_DATI_E_METRICHE.md §5. (Mirrors run_a1_tabular.run_model_cv.)
    if "decisive" in df.columns:
        dmask = df["decisive"].to_numpy().astype(bool)[te_mask]
        if dmask.any():
            for _k, _v in compute_metrics(y_true[dmask], y_score[dmask]).items():
                m["dec_" + _k] = _v
            m["n_test_decisive"] = int(dmask.sum())
    if return_preds:
        m["_y_true"] = y_true
        m["_y_score"] = y_score
    return m


def _aggregate(per_fold: List[Dict[str, float]]) -> Dict[str, float]:
    if not per_fold:
        return {}
    out: Dict[str, float] = {}
    _base = ("acc", "balanced_acc", "roc_auc", "pr_auc", "f1", "precision",
             "recall", "kappa", "ece", "brier")
    # aggregate the pooled keys AND their decisive counterparts (dec_*), present
    # when the run used an --all-rows manifest (the 'decisive' flag column).
    for k in (*_base, *(f"dec_{b}" for b in _base)):
        vals = np.array([d[k] for d in per_fold if k in d], dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size:
            out[f"{k}_mean"] = float(vals.mean()); out[f"{k}_std"] = float(vals.std())
    out["n_folds"] = len(per_fold)
    return out


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="A2 PointNet experiment (descoped, CPU)")
    ap.add_argument("--dataprep", default="data/processed/dataprep_full")
    ap.add_argument("--max-objects", type=int, default=None)
    ap.add_argument("--max-per-object", type=int, default=80,
                    help="max rows per object (descope); 0 = no cap = ALL rows")
    ap.add_argument("--n-points", type=int, default=1024)
    ap.add_argument("--emb-dim", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--folds", type=int, default=1, help="number of held-out folds to eval")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--workers", type=int, default=None,
                    help="DataLoader workers (default: 8 on cuda, 0 on cpu)")
    ap.add_argument("--variant", choices=["vanilla", "strong"], default="vanilla",
                    help="vanilla late-fusion | strong 6-DOF-GraspNet (gripper in cloud)")
    ap.add_argument("--lr-schedule", choices=["none", "cosine"], default="cosine")
    ap.add_argument("--eval-every", type=int, default=0,
                    help="log held-out test ROC-AUC every N epochs (0=off)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    torch.set_num_threads(args.threads or os.cpu_count() or 4)
    if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()):
        dev = torch.device("cuda")
    else:
        dev = torch.device("cpu")
    workers = args.workers if args.workers is not None else (8 if dev.type == "cuda" else 0)
    print(f"[A2] device = {dev}"
          + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else "")
          + f"  workers={workers}")
    t0 = time.time()
    name = os.path.basename(os.path.normpath(args.dataprep))
    out_dir = args.out or os.path.join("outputs", f"a2_{args.variant}_{name}")
    os.makedirs(out_dir, exist_ok=True)

    print(f"[A2] loading {args.dataprep} "
          f"(max_objects={args.max_objects}, max_per_object={args.max_per_object}) ...")
    df = load_rows(args.dataprep, max_objects=args.max_objects,
                   max_per_object=args.max_per_object, seed=args.seed,
                   variant=args.variant)
    print(f"[A2] rows={len(df):,}  objects={df['mesh_hash'].nunique():,}  "
          f"pos_frac={df['label'].mean():.3f}")

    print(f"[A2] [{args.variant}] sampling/caching point clouds "
          f"(n_points={args.n_points}) ...")
    clouds = preload_clouds(df["mesh_hash"].tolist(), args.n_points,
                            normalize=(args.variant == "vanilla"))
    n_missing = df["mesh_hash"].nunique() - len(clouds)
    if n_missing:
        print(f"[A2] WARNING: {n_missing} objects had no mesh/binvox -> their rows skipped")

    # --- per-fold checkpoint/resume (reboot-safety): each finished fold is saved
    #     to kfold_ckpt.json + oof/fold{f}.npz and SKIPPED on restart (mirrors
    #     run_candidateC). A fold interrupted mid-training resumes from its last
    #     epoch ckpt inside train_eval_fold -> a reboot loses (at most) the current
    #     epoch, nothing already finished.
    ckpt_path = os.path.join(out_dir, "kfold_ckpt.json")
    oof_dir = os.path.join(out_dir, "oof"); os.makedirs(oof_dir, exist_ok=True)
    fold_ckpt: Dict[str, dict] = {}
    if os.path.isfile(ckpt_path):
        try:
            fold_ckpt = json.load(open(ckpt_path))
            print(f"[A2] resume KFOLD da {ckpt_path}: fold gia' fatti = "
                  f"{sorted(int(k) for k in fold_ckpt)}", flush=True)
        except Exception:
            fold_ckpt = {}

    def _save_fold_ckpt():
        tmp = ckpt_path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(fold_ckpt, fh, default=float)
        os.replace(tmp, ckpt_path)        # atomico

    per_fold: List[Dict[str, float]] = []
    oof_y: List[np.ndarray] = []; oof_p: List[np.ndarray] = []; oof_fold: List[np.ndarray] = []
    # reload metrics + OOF of the folds already on disk
    for k in sorted(fold_ckpt, key=int):
        per_fold.append(fold_ckpt[k])
        _of = os.path.join(oof_dir, f"fold{k}.npz")
        if os.path.isfile(_of):
            d = np.load(_of)
            oof_y.append(d["y"]); oof_p.append(d["p"])
            oof_fold.append(np.full(len(d["y"]), int(k), dtype=int))

    for f in range(args.folds):
        if str(f) in fold_ckpt:
            print(f"[A2] === fold {f} === gia' fatto (checkpoint) -> skip", flush=True)
            continue
        print(f"[A2] === fold {f} ===", flush=True)
        m = train_eval_fold(
            df, clouds, test_fold=f, emb_dim=args.emb_dim, epochs=args.epochs,
            batch=args.batch, lr=args.lr, seed=args.seed, variant=args.variant,
            lr_schedule=args.lr_schedule, eval_every=args.eval_every,
            device=dev, workers=workers, return_preds=True, out_dir=out_dir,
        )
        if m is not None:
            yt = m.pop("_y_true", None); ysc = m.pop("_y_score", None)
            if yt is not None and ysc is not None:
                np.savez_compressed(os.path.join(oof_dir, f"fold{f}.npz"),
                                    y=np.asarray(yt), p=np.asarray(ysc))
                oof_y.append(np.asarray(yt)); oof_p.append(np.asarray(ysc))
                oof_fold.append(np.full(len(yt), f, dtype=int))
            per_fold.append(m)
            fold_ckpt[str(f)] = m
            _save_fold_ckpt()             # persisti SUBITO il fold finito (reboot-safe)
            _epc = os.path.join(out_dir, "ckpt", f"fold{f}.pt")   # fold chiuso -> via il ckpt epoca
            if os.path.isfile(_epc):
                try:
                    os.remove(_epc)
                except OSError:
                    pass
            _decp = f" dec_roc={m['dec_roc_auc']:.3f}" if "dec_roc_auc" in m else ""
            print(f"[A2] fold {f}: acc={m['acc']:.3f} bacc={m['balanced_acc']:.3f} "
                  f"roc_auc={m['roc_auc']:.3f}{_decp} pr_auc={m['pr_auc']:.3f} "
                  f"brier={m['brier']:.3f} "
                  f"(train={m['n_train']}, test={m['n_test']})", flush=True)

    agg = _aggregate(per_fold)
    print("\n" + "=" * 70)
    print(f"[A2] {args.variant.upper()} PointNet  ({len(per_fold)} fold(s))")
    for k in ("acc", "balanced_acc", "roc_auc", "pr_auc", "f1", "precision",
              "recall", "kappa", "ece", "brier",
              "dec_roc_auc", "dec_balanced_acc", "dec_pr_auc", "dec_acc"):
        if f"{k}_mean" in agg:
            print(f"    {k:17s} {agg[f'{k}_mean']:.3f} ± {agg[f'{k}_std']:.3f}")
    print("=" * 70)

    # ---- Sanity oracle: majority (no-skill floor) on the SAME folds (Mod 4) --- #
    y_all = df["label"].astype(int).to_numpy()
    fold_all = df["fold"].astype(int).to_numpy()
    _real_all = (df["is_real"].astype(str).str.lower().isin(["true", "1"]).to_numpy()
                 if "is_real" in df.columns else None)
    maj_per_fold: List[Dict[str, float]] = []
    for f in range(args.folds):
        tr, te = fold_all != f, fold_all == f
        if _real_all is not None:
            te = te & _real_all
        if tr.sum() == 0 or te.sum() == 0:
            continue
        p = np.full(int(te.sum()), float(y_all[tr].mean()), dtype=float)
        mm = compute_metrics(y_all[te], p); mm["fold"] = int(f)
        maj_per_fold.append(mm)
    maj_agg = _aggregate(maj_per_fold)

    # ---- Significance (Mod 2.1/2.2): A2 vs majority, paired per fold ---------- #
    significance = None
    try:
        from src.eval.metrics import corrected_resampled_ttest, paired_wilcoxon
        rho = 1.0 / max(len(per_fold), 1)
        significance = {}
        for metric in ("roc_auc", "balanced_acc"):
            A = {m["fold"]: m.get(metric, float("nan")) for m in per_fold}
            B = {m["fold"]: m.get(metric, float("nan")) for m in maj_per_fold}
            keys = sorted(set(A) & set(B))
            a_vals = np.array([A[k] for k in keys], float)
            b_vals = np.array([B[k] for k in keys], float)
            ok = np.isfinite(a_vals - b_vals)
            a_vals, b_vals = a_vals[ok], b_vals[ok]
            if len(a_vals):
                tt = corrected_resampled_ttest(a_vals - b_vals, rho)
                tt["wilcoxon"] = paired_wilcoxon(list(a_vals), list(b_vals))
                significance[f"a2_vs_majority__{metric}"] = tt
        print("\n[A2] significance vs majority (corrected resampled t-test + Wilcoxon, paired per fold):")
        for k, v in significance.items():
            wx = v.get("wilcoxon", {})
            print(f"  {k}: Δ={v.get('mean', float('nan')):+.4f}  t={v.get('t', float('nan')):.3f} "
                  f"p={v.get('p', float('nan')):.3g}  |  Wilcoxon p={wx.get('p', float('nan')):.3g}")
    except Exception as exc:
        print(f"[A2] WARNING: significance skipped ({exc})")

    # ---- Calibration (Mod 2.1): reliability diagram + temperature scaling ---- #
    # Pool the in-memory out-of-fold preds (NO refit) and reuse the shared tools.
    cal_payload = None
    if oof_y:
        try:
            from src.experiments.calibration_analysis import (
                _stratified_halves, _save_figure, _logit, _sigmoid, _brier,
            )
            from src.eval.metrics import (
                reliability_curve, temperature_scale, expected_calibration_error,
            )
            yc = np.concatenate(oof_y); pc = np.concatenate(oof_p)
            np.savez_compressed(os.path.join(out_dir, "oof_preds.npz"),
                                y=yc, p=pc, fold=np.concatenate(oof_fold))
            val, test = _stratified_halves(yc, seed=args.seed)
            T = float(temperature_scale(_logit(pc[val]), yc[val]))
            p_te = pc[test]; p_te_s = _sigmoid(_logit(p_te) / T)
            ece_b = float(expected_calibration_error(yc[test], p_te))
            ece_a = float(expected_calibration_error(yc[test], p_te_s))
            rc_b = reliability_curve(yc[test], p_te, n_bins=10)
            rc_a = reliability_curve(yc[test], p_te_s, n_bins=10)
            has_fig = _save_figure(os.path.join(out_dir, "reliability.png"), rc_b, rc_a, T)
            cal_payload = {
                "n_oof": int(len(yc)), "temperature_T": T,
                "pooled": {"ece": float(expected_calibration_error(yc, pc)),
                           "brier": _brier(yc, pc)},
                "test_half": {"n": int(len(test)), "ece_before": ece_b, "ece_after": ece_a,
                              "brier_before": _brier(yc[test], p_te),
                              "brier_after": _brier(yc[test], p_te_s),
                              "roc_before": float(compute_metrics(yc[test], p_te)["roc_auc"]),
                              "roc_after": float(compute_metrics(yc[test], p_te_s)["roc_auc"])},
            }
            with open(os.path.join(out_dir, "calibration.json"), "w") as fh:
                json.dump(cal_payload, fh, indent=2, default=float)
            th = cal_payload["test_half"]
            print(f"[A2] calibration: T={T:.3f}  ECE {ece_b:.4f} -> {ece_a:.4f}  "
                  f"(ROC unchanged {th['roc_before']:.4f} -> {th['roc_after']:.4f}; "
                  f"reliability.png {'saved' if has_fig else 'skipped: no matplotlib'})")
        except Exception as exc:
            print(f"[A2] WARNING: calibration skipped ({exc})")

    declared_deviations = {
        "protocol": "KFOLD (frozen StratifiedGroupKFold by mesh_hash, stratify=decisive) on the "
                    "DECISIVE subset; headline metric = balanced-acc / ROC-AUC. A2 is the "
                    "material-BLIND deep baseline (no material input): on decisive cross-material it "
                    "is expected near the per-geometry base rate (the foil to A1-material).",
        "model_selection": "no nested CV; A2 model selection = LR-schedule + epochs/early-read "
                           "tuning (cosine LR, --eval-every; the overfitting analysis in docs/10 §2.4).",
        "seeds": "1 seed (descoped-CPU-rung budget); fold variance reported as std.",
        "oracles": "no-skill floor = majority (paired-tested vs A2). The material-aware reference is "
                   "A1-material (separate run, SAME frozen folds -> A2-vs-A1 is pairable post-hoc); "
                   "the A1/A2/A3 cross-model table is the joint deliverable.",
    }
    print("[A2] declared deviations (Mod 2.1): model-selection via LR/epochs tuning · "
          "1 seed (fold-std) · oracle = majority.")

    elapsed = time.time() - t0
    payload = {
        "dataprep": args.dataprep, "variant": args.variant,
        "config": vars(args), "n_rows": int(len(df)),
        "n_objects": int(df["mesh_hash"].nunique()),
        "per_fold": per_fold, "agg": agg,
        "majority": {"per_fold": maj_per_fold, "agg": maj_agg},
        "significance": significance, "calibration": cal_payload,
        "declared_deviations": declared_deviations, "elapsed_sec": elapsed,
    }
    with open(os.path.join(out_dir, "results.json"), "w") as fh:
        json.dump(payload, fh, indent=2, default=float)
    print(f"[A2] wrote {out_dir}/results.json  (elapsed {elapsed:.1f}s)")
    from src.eval.timing import log_training_run
    log_training_run(out_dir, model="A2_pointnet", run=os.path.basename(out_dir.rstrip("/")),
                     protocol="kfold", elapsed_s=elapsed, device=str(getattr(args, "device", "")),
                     n_grasps=int(len(df)), n_points=getattr(args, "n_points", ""),
                     seeds=getattr(args, "seed", ""), extra=str(getattr(args, "variant", "")))
    # rung-4 DoD: valid predictions produced on the frozen folds.
    ok = bool(per_fold) and all(np.isfinite(m.get("roc_auc", np.nan)) for m in per_fold)
    print("RUNG 4 (valid A2 predictions on the manifest): "
          + ("PASS ✅" if ok else "FAIL ❌"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
