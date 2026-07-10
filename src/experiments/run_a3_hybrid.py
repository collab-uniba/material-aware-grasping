"""A3 experiment driver: 3-branch HYBRID grasp-success classifier (descoped, CPU).

Owner: Michele De Carolis (NOVEL / "la rete strana", src/models/novel/*).

This is the application+algorithmic core of the codebase: a 3-branch hybrid
classifier (PointNet geometry branch + tabular-MLP branch + MATERIAL branch)
with the ablation ladder V0..V4 and the mandatory controls Vraw / Vcat. The
algorithmic novelty lives in the MATERIAL branch (a physics-property-conditioned
material embedding) + the DensityAwareLoss (V3).

It MIRRORS ``src/experiments/run_a2_pointnet.py`` and REUSES its cloud machinery
(get_cloud / preload_clouds / GraspCloudDataset / quat_to_R / _aggregate), the
novel ``HybridGraspNet`` + ``DensityAwareLoss`` modules, ``compute_metrics`` /
``embedding_physics_alignment`` from the shared eval layer, and the tabular
branch's column-exclusion logic (``_is_excluded_column`` / NON_FEATURE_COLUMNS).
The only NEW code is glue: the canonical material table, the per-variant
material_input builder, an A3Dataset that carries (cloud, tab, material, target),
the V3 loss wiring, and the LOMO splitter.

HONEST FRAMING (must shape "what we achieve"): ACRONYM labels were simulated
with CONSTANT density (150) and friction (1.0) -> material physics NEVER
influenced labels, AND material ~= a deterministic function of category. So
"does the material embedding help?" is an EMPIRICAL, falsifiable question with an
acceptable NULL result. The controls Vraw (rho,mu as 2 scalars) and Vcat
(category embedding) are MANDATORY: the embedding "earns its place" only if
V2/V3/V4 beat BOTH on held-out material (Protocol B, LOMO).

DATA: data/processed/dataprep_full/ (manifest_folds.csv + grasp_features.csv +
shape_features.csv). 13 materials (incl 'Unknown'), 260 categories. rho_bar/mu_bar
are the PRIOR-weighted physics per object (NaN iff Unknown).

Descoping (PointNet is the CPU bottleneck, roadmap risk R1): --max-objects,
--max-per-object, --n-points, --epochs, --batch, --point-emb-dim, --folds,
--variants. Clouds are sampled ONCE and SHARED across all variants in a single
process (variants differ only in the material channel).

Usage
-----
    # fast smoke (a couple minutes on CPU)
    python -m src.experiments.run_a3_hybrid --max-objects 30 --max-per-object 40 \
        --n-points 256 --epochs 2 --folds 1 --variants V0 V2 V4 Vraw

    # descoped-full Protocol A (overnight)
    python -m src.experiments.run_a3_hybrid --max-per-object 80 --n-points 1024 \
        --point-emb-dim 128 --epochs 10 --folds 10 \
        --variants V0 V1 V2 V3 V4 Vraw Vcat

    # leave-one-material-out (the decisive cross-material test)
    python -m src.experiments.run_a3_hybrid --protocol lomo \
        --variants V2 V3 V4 Vraw Vcat --materials Wood Fabric Ceramic Glass

    # V3 lambda sweep on a single fold
    python -m src.experiments.run_a3_hybrid --variants V3 --lambda-sweep 0 0.1 0.3 1.0 3.0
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

from src.eval.metrics import compute_metrics, embedding_physics_alignment
from src.models.novel.hybrid import HybridGraspNet
from src.models.novel.material_embedding import DensityAwareLoss
from src.models.foundation.tabular import _is_excluded_column

# Reuse the A2 cloud machinery verbatim (sampling/caching + the dataset shape).
from src.experiments.run_a2_pointnet import (
    POSE_COLS, get_cloud, preload_clouds, _aggregate, CLOUD_CACHE_ROOT,
)

try:
    import torch
    from torch.utils.data import Dataset, DataLoader
    # Fix "OSError: [Errno 24] Too many open files": we build ~112 DataLoaders
    # (one per fold x variant) each with num_workers; PyTorch's default
    # 'file_descriptor' sharing strategy leaks one fd per shared tensor and
    # exhausts the limit. 'file_system' backs shared tensors with /dev/shm files.
    torch.multiprocessing.set_sharing_strategy("file_system")
except Exception as exc:  # pragma: no cover
    raise SystemExit(f"PyTorch is required to run A3 ({exc}); install torch in the venv.")


# Canonical material vocabulary: the 13 argmax classes, sorted, 'Unknown' LAST so
# the index is stable across every variant/fold (fairness of the ablation).
MATERIALS: Tuple[str, ...] = (
    "Brick", "Cardboard", "Carpet", "Ceramic", "Fabric", "Food",
    "Glass", "Metal", "Paper", "Plastic", "Rubber", "Wood", "Unknown",
)
MATERIAL_TO_IDX: Dict[str, int] = {m: i for i, m in enumerate(MATERIALS)}
UNKNOWN_IDX = MATERIAL_TO_IDX["Unknown"]
N_MATERIALS = len(MATERIALS)            # 13
N_CATEGORIES = 260                      # verified from the manifest

# Variants that carry a regularizable per-material embedding (for the alignment
# diagnostic and the V3 loss). V0 one-hot / Vraw scalars / Vcat category have no
# per-material table to align.
ALIGN_VARIANTS = frozenset({"V1", "V2", "V3", "V4"})
ALL_VARIANTS = ("V0", "V1", "V2", "V3", "V4", "Vraw", "Vcat")

# Tabular branch: pose cols (always present) + numeric shape cols. rho/mu are
# NOT in the tabular block (they go through the material channel; Vraw is the one
# variant that folds the 2 raw scalars in, handled inside HybridGraspNet).
SHAPE_DROP = {"mesh_hash", "binvox_source"}

# Contact features (Leva CONTATTO): force-closure/antipodal + moment-arm columns.
# Folded into the TABULAR branch when --with-contact <csv> is given.
CONTACT_COLS = ["antipodal_left", "antipodal_min", "antipodal_right",
                "grasp_width_mesh", "moment_arm", "n_contacts",
                "normal_disagreement", "width_slack"]


# --------------------------------------------------------------------------- #
# Data load + join + descope (mirrors A2 load_rows, adds shape + material cols)
# --------------------------------------------------------------------------- #
def _shape_numeric_cols(shape_df: pd.DataFrame) -> List[str]:
    """Numeric shape feature columns, excluding keys/metadata via tabular logic."""
    cols = []
    for c in shape_df.columns:
        if c in SHAPE_DROP or _is_excluded_column(c):
            continue
        cols.append(c)
    return cols


def _cached_hashes(n_points: int) -> set:
    """mesh_hashes that already have a cached normalized cloud at n_points."""
    cache_dir = os.path.join(CLOUD_CACHE_ROOT, str(n_points))
    if not os.path.isdir(cache_dir):
        return set()
    return {f[:-4] for f in os.listdir(cache_dir) if f.endswith(".npy")}


def load_rows(
    dataprep_dir: str, *, max_objects: Optional[int], max_per_object: Optional[int],
    seed: int, only_cached_n_points: Optional[int] = None,
    contact_path: Optional[str] = None, contact_feats: bool = True,
) -> Tuple[pd.DataFrame, List[str]]:
    """Load+join manifest+grasp(pose)+shape, descope, return (df, tab_cols).

    tab_cols = the numeric tabular feature columns (pose + shape) used by the
    tabular branch. rho_bar/mu_bar/argmax_material/category travel on df for the
    material channel but are NOT tabular features.

    only_cached_n_points: if set, restrict to objects that ALREADY have a cached
    cloud at that resolution (this env has no trimesh -> fresh sampling fails, so
    runs must reuse the pre-populated cache/clouds/<n>/).
    """
    man = pd.read_csv(
        os.path.join(dataprep_dir, "manifest_folds.csv"),
        usecols=[
            "mesh_hash", "scale", "grasp_index", "label", "fold", "group_key",
            "argmax_material", "rho_bar", "mu_bar", "category", "source",
        ],
        low_memory=False,
    )
    # Use the A2 pose set, intersected with what this dataprep actually carries
    # (e.g. gripper_width is absent in dataprep_full's grasp_features).
    grasp_header = set(
        pd.read_csv(os.path.join(dataprep_dir, "grasp_features.csv"), nrows=0).columns
    )
    pose_cols = [c for c in POSE_COLS if c in grasp_header]
    grasp = pd.read_csv(
        os.path.join(dataprep_dir, "grasp_features.csv"), low_memory=False,
        usecols=["mesh_hash", "scale", "grasp_index", *pose_cols],
    )
    shape = pd.read_csv(os.path.join(dataprep_dir, "shape_features.csv"),
                        low_memory=False)
    shape_cols = _shape_numeric_cols(shape)
    shape = shape[["mesh_hash", *shape_cols]]

    df = man.merge(grasp, on=["mesh_hash", "scale", "grasp_index"], how="inner")
    df = df.merge(shape, on="mesh_hash", how="left")

    # Optional CONTACT features -> INNER join (restricts to grasps that have them).
    contact_cols: List[str] = []
    if contact_path:
        chead = set(pd.read_csv(contact_path, nrows=0).columns)
        cc_cols = [c for c in CONTACT_COLS if c in chead]
        cc = pd.read_csv(contact_path, low_memory=False,
                         usecols=["mesh_hash", "scale", "grasp_index", *cc_cols])
        df = df.merge(cc, on=["mesh_hash", "scale", "grasp_index"], how="inner")
        if contact_feats:            # else: same grasps, NO contact cols (baseline)
            contact_cols = cc_cols

    if only_cached_n_points is not None:
        cached = _cached_hashes(only_cached_n_points)
        df = df[df["mesh_hash"].isin(cached)]

    rng = np.random.RandomState(seed)
    if max_objects is not None:
        keep = rng.permutation(df["mesh_hash"].unique())[:max_objects]
        df = df[df["mesh_hash"].isin(set(keep))]
    if max_per_object is not None:
        df = (df.sample(frac=1.0, random_state=seed)
                .groupby("mesh_hash", group_keys=False)
                .head(max_per_object)
                .reset_index(drop=True))

    tab_cols = list(pose_cols) + shape_cols + contact_cols
    for c in tab_cols + ["rho_bar", "mu_bar", "scale"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    # Only DROP rows on the ALWAYS-present pose cols. shape NaN -> imputed;
    # rho/mu NaN (Unknown) -> imputed + missingness indicator (never dropped).
    df = df.dropna(subset=list(pose_cols)).reset_index(drop=True)

    # material index (Unknown is a first-class 13th class) + category index.
    df["mat_idx"] = (df["argmax_material"].fillna("Unknown")
                     .map(MATERIAL_TO_IDX).fillna(UNKNOWN_IDX).astype(np.int64))
    cats = sorted(df["category"].astype(str).unique())
    cat_to_idx = {c: i for i, c in enumerate(cats)}
    df["cat_idx"] = df["category"].astype(str).map(cat_to_idx).astype(np.int64)
    df.attrs["n_categories_present"] = len(cats)
    return df, tab_cols


# --------------------------------------------------------------------------- #
# Per-fold material table + per-variant material_input (built TRAIN-ONLY)
# --------------------------------------------------------------------------- #
def build_phys_table(df: pd.DataFrame, tr_mask: np.ndarray) -> np.ndarray:
    """(M,2) z-scored physics table from TRAIN-fold per-material median (rho,mu).

    Unknown's physics is set to the train-fold GLOBAL median (neutral seed), so
    d_phys is well-defined for every material (leakage-safe: train rows only).
    """
    rho = df["rho_bar"].to_numpy(dtype=np.float64)
    mu = df["mu_bar"].to_numpy(dtype=np.float64)
    midx = df["mat_idx"].to_numpy()

    tr_rho = rho[tr_mask]
    tr_mu = mu[tr_mask]
    g_rho = float(np.nanmedian(tr_rho)) if np.isfinite(tr_rho).any() else 0.0
    g_mu = float(np.nanmedian(tr_mu)) if np.isfinite(tr_mu).any() else 0.0

    table = np.zeros((N_MATERIALS, 2), dtype=np.float64)
    for m in range(N_MATERIALS):
        sel = tr_mask & (midx == m)
        r = rho[sel]; u = mu[sel]
        r = r[np.isfinite(r)]; u = u[np.isfinite(u)]
        table[m, 0] = float(np.median(r)) if r.size else g_rho
        table[m, 1] = float(np.median(u)) if u.size else g_mu

    # z-score the (M,2) table columns across the M materials.
    mean = table.mean(axis=0, keepdims=True)
    std = table.std(axis=0, keepdims=True) + 1e-6
    return ((table - mean) / std).astype(np.float32)


def d_phys_matrix(phys_table: np.ndarray) -> np.ndarray:
    """(M,M) pairwise L2 distances in the 2D z-scored (rho,mu) space."""
    diff = phys_table[:, None, :] - phys_table[None, :, :]
    return np.sqrt((diff * diff).sum(axis=-1)).astype(np.float32)


def build_soft_material_dist(df: pd.DataFrame, tr_mask: np.ndarray) -> np.ndarray:
    """(n_categories_present, M) Laplace-smoothed p(material|category) from TRAIN.

    Used by V4: each object's material channel = its category's soft material
    distribution (genuinely zero-shot for unseen materials at LOMO time).
    """
    n_cat = int(df.attrs.get("n_categories_present", df["cat_idx"].max() + 1))
    counts = np.ones((n_cat, N_MATERIALS), dtype=np.float64)  # Laplace +1
    cidx = df["cat_idx"].to_numpy()
    midx = df["mat_idx"].to_numpy()
    for c, m in zip(cidx[tr_mask], midx[tr_mask]):
        counts[c, m] += 1.0
    return (counts / counts.sum(axis=1, keepdims=True)).astype(np.float32)


def make_material_input(df: pd.DataFrame, variant: str, rows: np.ndarray,
                        rho_imp: np.ndarray, mu_imp: np.ndarray,
                        soft_dist: Optional[np.ndarray]):
    """Build the per-variant material_input array for the given row subset.

    Returns a numpy array; A3Dataset converts to the right tensor dtype.
        V0/V1/V2/V3 -> int64 (k,)    material index
        V4          -> float32 (k,M) soft p(material|category)
        Vraw        -> float32 (k,2) [rho_z, mu_z]  (imputed + train-z-scored)
        Vcat        -> int64 (k,)    category index

    Note: rho/mu are NaN iff material=='Unknown'; they are train-fold median
    imputed before z-scoring (the Vraw channel of HybridGraspNet takes exactly
    2 scalars, so the missingness indicator is captured implicitly by the
    index-based variants' dedicated 'Unknown' token rather than here).
    """
    if variant in ("V0", "V1", "V2", "V3"):
        return df["mat_idx"].to_numpy()[rows].astype(np.int64)
    if variant == "V4":
        cidx = df["cat_idx"].to_numpy()[rows]
        return soft_dist[cidx].astype(np.float32)
    if variant == "Vcat":
        return df["cat_idx"].to_numpy()[rows].astype(np.int64)
    if variant == "Vraw":
        return np.stack([rho_imp[rows], mu_imp[rows]], axis=1).astype(np.float32)
    raise ValueError(f"unknown variant {variant!r}")


# --------------------------------------------------------------------------- #
# Dataset: (cloud, tab_feats, material_input, target)
# --------------------------------------------------------------------------- #
class A3Dataset(Dataset):
    """Generalizes A2's GraspCloudDataset to carry tabular + a material channel."""

    def __init__(self, clouds, hashes, tab, material_input, labels):
        self.clouds = clouds
        self.hashes = list(hashes)
        self.tab = np.asarray(tab, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.float32)
        self.material_input = np.asarray(material_input)
        self.mat_is_long = self.material_input.dtype.kind in ("i", "u")

    def __len__(self) -> int:
        return len(self.hashes)

    def __getitem__(self, i):
        cloud = torch.from_numpy(self.clouds[self.hashes[i]])     # (N,3)
        tab = torch.from_numpy(self.tab[i])                       # (T,)
        if self.mat_is_long:
            mat = torch.tensor(int(self.material_input[i]), dtype=torch.long)
        else:
            mat = torch.from_numpy(self.material_input[i].astype(np.float32))
        y = torch.tensor(self.labels[i], dtype=torch.float32)
        return cloud, tab, mat, y


# --------------------------------------------------------------------------- #
# Fit-on-train transforms (z-score pose+shape, impute rho/mu) -> leakage-safe
# --------------------------------------------------------------------------- #
def fit_transforms(df: pd.DataFrame, tab_cols: List[str], tr_mask: np.ndarray):
    """Return (tab_z (N,T), rho_imp (N,), mu_imp (N,)) using TRAIN stats only."""
    tab = df[tab_cols].to_numpy(dtype=np.float64)
    tr = tab[tr_mask]
    med = np.nanmedian(tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    # impute NaN (shape) with train median, then z-score with train mean/std.
    inds = np.where(np.isnan(tab))
    tab[inds] = np.take(med, inds[1])
    tr = tab[tr_mask]
    mu = tr.mean(axis=0, keepdims=True)
    sd = tr.std(axis=0, keepdims=True) + 1e-6
    tab_z = ((tab - mu) / sd).astype(np.float32)

    rho = df["rho_bar"].to_numpy(dtype=np.float64)
    mu_f = df["mu_bar"].to_numpy(dtype=np.float64)
    rho_med = float(np.nanmedian(rho[tr_mask])) if np.isfinite(rho[tr_mask]).any() else 0.0
    mu_med = float(np.nanmedian(mu_f[tr_mask])) if np.isfinite(mu_f[tr_mask]).any() else 0.0
    rho_i = np.where(np.isfinite(rho), rho, rho_med)
    mu_i = np.where(np.isfinite(mu_f), mu_f, mu_med)
    # z-score rho/mu on TRAIN (for the Vraw scalar channel).
    r_mu, r_sd = rho_i[tr_mask].mean(), rho_i[tr_mask].std() + 1e-6
    u_mu, u_sd = mu_i[tr_mask].mean(), mu_i[tr_mask].std() + 1e-6
    rho_z = ((rho_i - r_mu) / r_sd).astype(np.float32)
    mu_z = ((mu_i - u_mu) / u_sd).astype(np.float32)
    return tab_z, rho_z, mu_z


# --------------------------------------------------------------------------- #
# Train / eval one (train_mask, test_mask) split for ONE variant
# --------------------------------------------------------------------------- #
DEVICE = torch.device("cpu")  # resolved in main(): --device auto -> cuda (H200) if available


def train_eval_split(
    df: pd.DataFrame, tab_cols: List[str], clouds, tr_mask: np.ndarray,
    te_mask: np.ndarray, variant: str, *, point_emb_dim: int, mat_emb_dim: int,
    epochs: int, batch: int, lr: float, lambda_reg: float, seed: int,
    calibrate: bool = False,
) -> Optional[Dict[str, float]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    if tr_mask.sum() < max(batch, 2) or te_mask.sum() == 0:
        return None

    tab_z, rho_z, mu_z = fit_transforms(df, tab_cols, tr_mask)
    phys_table = build_phys_table(df, tr_mask)            # (M,2)
    d_phys = d_phys_matrix(phys_table)                    # (M,M)
    soft_dist = build_soft_material_dist(df, tr_mask) if variant == "V4" else None

    hashes = df["mesh_hash"].to_numpy()
    labels = df["label"].astype(np.float32).to_numpy()
    tr_rows = np.nonzero(tr_mask)[0]
    te_rows = np.nonzero(te_mask)[0]

    mat_tr = make_material_input(df, variant, tr_rows, rho_z, mu_z, soft_dist)
    mat_te = make_material_input(df, variant, te_rows, rho_z, mu_z, soft_dist)

    ds_tr = A3Dataset(clouds, hashes[tr_rows], tab_z[tr_rows], mat_tr, labels[tr_rows])
    ds_te = A3Dataset(clouds, hashes[te_rows], tab_z[te_rows], mat_te, labels[te_rows])
    # Feed the GPU properly: parallel data loading + pinned host memory.
    # (Without this the DataLoader is single-threaded and starves the H200.)
    _nw = min(4, os.cpu_count() or 1)  # 4 (not 8): 2 run in parallelo -> non saturare i 16 core/fd
    _pin = (DEVICE.type == "cuda")
    _dl_kw = dict(num_workers=_nw, pin_memory=_pin,
                  persistent_workers=(_nw > 0), prefetch_factor=(4 if _nw > 0 else None))
    dl_tr = DataLoader(ds_tr, batch_size=batch, shuffle=True, drop_last=True, **_dl_kw)
    dl_te = DataLoader(ds_te, batch_size=512, shuffle=False, **_dl_kw)

    tab_dim = len(tab_cols)
    net = HybridGraspNet(
        material_variant=variant, n_materials=N_MATERIALS,
        n_categories=N_CATEGORIES, tab_dim=tab_dim, point_emb_dim=point_emb_dim,
        mat_emb_dim=mat_emb_dim, phys_table=phys_table,
    )
    net = net.to(DEVICE)

    # Class-imbalance pos_weight from TRAIN labels.
    pos = float(labels[tr_rows].sum())
    neg = float(len(tr_rows) - pos)
    pos_weight = torch.tensor(neg / max(pos, 1.0), dtype=torch.float32).to(DEVICE)

    use_v3_loss = (variant == "V3")
    if use_v3_loss:
        loss_fn = DensityAwareLoss(lambda_reg=lambda_reg, pos_weight=pos_weight)
        d_phys_t = torch.from_numpy(d_phys).to(DEVICE)
    else:
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    net.train()
    last_bce = last_reg = float("nan")
    for ep in range(epochs):
        tot, nb = 0.0, 0
        for cloud, tab, mat, y in dl_tr:
            cloud, tab, mat, y = cloud.to(DEVICE), tab.to(DEVICE), mat.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            logit = net(cloud, tab, mat).view(-1)
            if use_v3_loss:
                loss = loss_fn(logit, y, net.material_embedding_rows(), d_phys_t)
                last_bce, last_reg = loss_fn.last_bce, loss_fn.last_reg
            else:
                loss = loss_fn(logit, y)
            loss.backward()
            opt.step()
            tot += float(loss.item()); nb += 1
        msg = f"    [{variant}] epoch {ep+1}/{epochs} loss={tot/max(nb,1):.4f}"
        if use_v3_loss:
            msg += f" (bce={last_bce:.4f} reg={last_reg:.4f})"
        print(msg, flush=True)

    net.eval()
    ys, ps, lg = [], [], []
    with torch.no_grad():
        for cloud, tab, mat, y in dl_te:
            cloud, tab, mat = cloud.to(DEVICE), tab.to(DEVICE), mat.to(DEVICE)
            logit = net(cloud, tab, mat).view(-1)
            ps.append(torch.sigmoid(logit).cpu().numpy())
            lg.append(logit.cpu().numpy())
            ys.append(y.numpy())
    y_true = np.concatenate(ys); y_score = np.concatenate(ps)
    m = compute_metrics(y_true, y_score)

    # Embedding-physics alignment diagnostic (only for variants with a table).
    if variant in ALIGN_VARIANTS:
        rows = net.material_embedding_rows()
        if rows is not None:
            r, p = embedding_physics_alignment(
                rows.detach().cpu().numpy(), d_phys, n_perm=2000, seed=seed)
            m["alignment_r"] = float(r); m["alignment_p"] = float(p)
    m["n_train"] = int(tr_mask.sum()); m["n_test"] = int(te_mask.sum())
    if use_v3_loss:
        m["lambda"] = float(lambda_reg)
        m["last_reg"] = float(last_reg)
    return m


# --------------------------------------------------------------------------- #
# Protocol A: standard k-fold (frozen 'fold' column)
# --------------------------------------------------------------------------- #
def run_kfold(df, tab_cols, clouds, variant, args) -> List[Dict[str, float]]:
    has_cloud = df["mesh_hash"].isin(clouds.keys()).to_numpy()
    fold = df["fold"].astype(int).to_numpy()
    avail = sorted(set(fold[has_cloud]))
    per_fold = []
    for f in avail[: args.folds]:
        tr_mask = has_cloud & (fold != f)
        te_mask = has_cloud & (fold == f)
        m = train_eval_split(
            df, tab_cols, clouds, tr_mask, te_mask, variant,
            point_emb_dim=args.point_emb_dim, mat_emb_dim=args.mat_emb_dim,
            epochs=args.epochs, batch=args.batch, lr=args.lr,
            lambda_reg=args.lambda_reg, seed=args.seed,
        )
        if m is not None:
            m["fold"] = int(f)
            per_fold.append(m)
            print(f"  [{variant}] fold {f}: roc_auc={m['roc_auc']:.3f} "
                  f"pr_auc={m['pr_auc']:.3f} acc={m['acc']:.3f} "
                  f"brier={m['brier']:.3f}"
                  + (f" align_r={m.get('alignment_r', float('nan')):.3f}"
                     if 'alignment_r' in m else ""), flush=True)
    return per_fold


# --------------------------------------------------------------------------- #
# Protocol B: leave-one-material-out (LOMO) cross-material generalization
# --------------------------------------------------------------------------- #
def run_lomo(df, tab_cols, clouds, variant, args, materials) -> List[Dict[str, float]]:
    has_cloud = df["mesh_hash"].isin(clouds.keys()).to_numpy()
    midx = df["mat_idx"].to_numpy()
    per_mat = []
    for mat_name in materials:
        if mat_name not in MATERIAL_TO_IDX:
            print(f"  [{variant}] skip unknown material {mat_name!r}")
            continue
        m_id = MATERIAL_TO_IDX[mat_name]
        tr_mask = has_cloud & (midx != m_id)
        te_mask = has_cloud & (midx == m_id)
        if te_mask.sum() == 0:
            print(f"  [{variant}] {mat_name}: no test rows, skip")
            continue
        m = train_eval_split(
            df, tab_cols, clouds, tr_mask, te_mask, variant,
            point_emb_dim=args.point_emb_dim, mat_emb_dim=args.mat_emb_dim,
            epochs=args.epochs, batch=args.batch, lr=args.lr,
            lambda_reg=args.lambda_reg, seed=args.seed,
        )
        if m is not None:
            m["held_out_material"] = mat_name
            per_mat.append(m)
            print(f"  [{variant}] LOMO {mat_name}: roc_auc={m['roc_auc']:.3f} "
                  f"pr_auc={m['pr_auc']:.3f} (test={m['n_test']})", flush=True)
    return per_mat


# --------------------------------------------------------------------------- #
# Results table printer
# --------------------------------------------------------------------------- #
def print_table(results: Dict[str, dict], protocol: str) -> None:
    print("\n" + "=" * 86)
    print(f"[A3] HYBRID material-ablation comparison  (protocol={protocol})")
    print("-" * 86)
    hdr = f"{'variant':8s} {'roc_auc':>16s} {'pr_auc':>16s} {'acc':>14s} {'brier':>12s} {'align_r':>9s}"
    print(hdr)
    print("-" * 86)
    for v, res in results.items():
        agg = res.get("agg", {})
        def fmt(k):
            mk, sk = f"{k}_mean", f"{k}_std"
            if mk in agg:
                return f"{agg[mk]:.3f}±{agg[sk]:.3f}"
            return "   n/a"
        ar = agg.get("alignment_r_mean")
        ar_s = f"{ar:.3f}" if ar is not None else "  -"
        print(f"{v:8s} {fmt('roc_auc'):>16s} {fmt('pr_auc'):>16s} "
              f"{fmt('acc'):>14s} {fmt('brier'):>12s} {ar_s:>9s}")
    print("=" * 86)


def _agg_with_alignment(per: List[Dict[str, float]]) -> Dict[str, float]:
    out = _aggregate(per)
    for k in ("alignment_r", "alignment_p", "last_reg"):
        vals = np.array([d[k] for d in per if k in d], dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size:
            out[f"{k}_mean"] = float(vals.mean())
            out[f"{k}_std"] = float(vals.std())
    return out


# =========================================================================== #
# RESIM path (Antonio): A3 on the re-simulated 40-material counterfactual data.
# Material = per-row APPLIED material (hard material_idx); physics (rho,mu,e,H)
# z-scored TRAIN-ONLY per split (leakage-safe; CRITICAL for the neural net,
# unlike A1's scale-invariant trees). Vanilla object cloud (3ch) + pose/geom in
# the tabular branch (HybridGraspNet's native design). KFOLD + LOMO (synth
# materials train-only) + slide compliance (Mod-4 agg + t-test/Wilcoxon +
# calibration + declared deviations). Mirrors A1/A2's `_run_resim`.
# =========================================================================== #
def _resim_phys_raw(df: pd.DataFrame) -> np.ndarray:
    """(M,4) raw physics (rho,mu,e,H) indexed by material_idx, from the long-form df."""
    M = int(df["material_idx"].max()) + 1
    tab = np.zeros((M, 4), dtype=np.float64)
    sub = df.drop_duplicates("material_idx")
    for _, r in sub.iterrows():
        tab[int(r["material_idx"])] = [float(r["rho"]), float(r["mu"]),
                                       float(r["e"]), float(r["H"])]
    return tab


def _resim_zscore(raw: np.ndarray, train_ids) -> np.ndarray:
    """z-score the (M,4) raw physics using stats from TRAIN materials only.

    Held-out (LOMO) materials are expressed in the TRAIN scale -> genuinely
    zero-shot, no leakage of the held-out material's distribution."""
    tr = raw[np.asarray(sorted(set(int(i) for i in train_ids)), dtype=int)]
    mean = tr.mean(axis=0, keepdims=True)
    std = tr.std(axis=0, keepdims=True) + 1e-6
    return ((raw - mean) / std).astype(np.float32)


def _resim_tab_z(df: pd.DataFrame, tab_cols: List[str], tr_mask: np.ndarray) -> np.ndarray:
    """Train-only impute(median)+z-score of the tabular (pose+geom) features."""
    tab = df[tab_cols].to_numpy(dtype=np.float64)
    med = np.nanmedian(tab[tr_mask], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    inds = np.where(np.isnan(tab))
    tab[inds] = np.take(med, inds[1])
    tr = tab[tr_mask]
    mu = tr.mean(axis=0, keepdims=True)
    sd = tr.std(axis=0, keepdims=True) + 1e-6
    return ((tab - mu) / sd).astype(np.float32)


def _resim_material_input(df: pd.DataFrame, variant: str, rows: np.ndarray,
                          phys_z: np.ndarray):
    """Per-variant material_input for the row subset (A3Dataset casts dtype).

    V0/V2/V3/V4 -> int64 (k,) hard material index (V4 hypernet GENERATES the row
    from phys_z[idx], so an unseen LOMO material is zero-shot). Vraw -> float32
    (k,4) z-scored (rho,mu,e,H). Vcat -> int64 (k,) category index."""
    mi = df["material_idx"].to_numpy()[rows].astype(np.int64)
    if variant in ("V0", "V1", "V2", "V3", "V4"):
        return mi
    if variant == "Vcat":
        return df["cat_idx"].to_numpy()[rows].astype(np.int64)
    if variant == "Vraw":
        return phys_z[mi].astype(np.float32)
    raise ValueError(f"unknown variant {variant!r}")


def _train_eval_resim(df, tab_cols, clouds, tr_mask, te_mask, variant, *,
                      phys_z, n_materials, n_categories, point_emb_dim, mat_emb_dim,
                      epochs, batch, lr, lambda_reg, seed, return_preds=False):
    """One (train,test) split for one variant on the resim data. Mirrors
    train_eval_split but with the 40-material/4-attr material branch."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if tr_mask.sum() < max(batch, 2) or te_mask.sum() == 0:
        return None
    tab_z = _resim_tab_z(df, tab_cols, tr_mask)
    d_phys = d_phys_matrix(phys_z)                         # (M,M) pairwise L2 in 4D
    hashes = df["mesh_hash"].to_numpy()
    labels = df["label"].astype(np.float32).to_numpy()
    tr_rows = np.nonzero(tr_mask)[0]
    te_rows = np.nonzero(te_mask)[0]
    mat_tr = _resim_material_input(df, variant, tr_rows, phys_z)
    mat_te = _resim_material_input(df, variant, te_rows, phys_z)
    ds_tr = A3Dataset(clouds, hashes[tr_rows], tab_z[tr_rows], mat_tr, labels[tr_rows])
    ds_te = A3Dataset(clouds, hashes[te_rows], tab_z[te_rows], mat_te, labels[te_rows])
    _nw = min(4, os.cpu_count() or 1)
    _pin = (DEVICE.type == "cuda")
    _dl = dict(num_workers=_nw, pin_memory=_pin, persistent_workers=(_nw > 0),
               prefetch_factor=(4 if _nw > 0 else None))
    dl_tr = DataLoader(ds_tr, batch_size=batch, shuffle=True, drop_last=True, **_dl)
    dl_te = DataLoader(ds_te, batch_size=512, shuffle=False, **_dl)

    net = HybridGraspNet(
        material_variant=variant, n_materials=n_materials, n_categories=n_categories,
        tab_dim=len(tab_cols), point_emb_dim=point_emb_dim, mat_emb_dim=mat_emb_dim,
        phys_table=phys_z,
    ).to(DEVICE)
    pos = float(labels[tr_rows].sum())
    neg = float(len(tr_rows) - pos)
    pw = torch.tensor(neg / max(pos, 1.0), dtype=torch.float32).to(DEVICE)
    use_v3 = (variant == "V3")
    if use_v3:
        loss_fn = DensityAwareLoss(lambda_reg=lambda_reg, pos_weight=pw)
        d_phys_t = torch.from_numpy(d_phys).to(DEVICE)
    else:
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    net.train()
    for ep in range(epochs):
        tot, nb = 0.0, 0
        for cloud, tab, mat, y in dl_tr:
            cloud, tab, mat, y = (cloud.to(DEVICE), tab.to(DEVICE),
                                  mat.to(DEVICE), y.to(DEVICE))
            opt.zero_grad()
            logit = net(cloud, tab, mat).view(-1)
            loss = (loss_fn(logit, y, net.material_embedding_rows(), d_phys_t)
                    if use_v3 else loss_fn(logit, y))
            loss.backward()
            opt.step()
            tot += float(loss.item()); nb += 1
        print(f"    [{variant}] epoch {ep+1}/{epochs} loss={tot/max(nb,1):.4f}", flush=True)

    net.eval()
    ys, ps = [], []
    with torch.no_grad():
        for cloud, tab, mat, y in dl_te:
            cloud, tab, mat = cloud.to(DEVICE), tab.to(DEVICE), mat.to(DEVICE)
            ps.append(torch.sigmoid(net(cloud, tab, mat).view(-1)).cpu().numpy())
            ys.append(y.numpy())
    y_true = np.concatenate(ys); y_score = np.concatenate(ps)
    m = compute_metrics(y_true, y_score)
    if variant in ALIGN_VARIANTS:
        rows = net.material_embedding_rows()
        if rows is not None:
            r, p = embedding_physics_alignment(
                rows.detach().cpu().numpy(), d_phys, n_perm=1000, seed=seed)
            m["alignment_r"] = float(r); m["alignment_p"] = float(p)
    m["n_train"] = int(tr_mask.sum()); m["n_test"] = int(te_mask.sum())
    if return_preds:
        m["_y_true"] = y_true; m["_y_score"] = y_score
    return m


def _resim_majority(df, mask_fn, split_ids) -> Dict[str, object]:
    """Majority (train-prior) oracle on the SAME splits, for paired significance."""
    y = df["label"].astype(int).to_numpy()
    per = []
    for sid in split_ids:
        tr, te = mask_fn(sid)
        if tr.sum() == 0 or te.sum() == 0:
            continue
        p = np.full(int(te.sum()), float(y[tr].mean()), dtype=float)
        mm = compute_metrics(y[te], p); mm["fold"] = int(sid)
        per.append(mm)
    from src.experiments.run_a2_pointnet import _aggregate as _agg
    return {"per_fold": per, "agg": _agg(per)}


def _run_resim_a3(args) -> int:
    from src.experiments.run_a1_tabular import load_resim_frame
    from src.experiments.run_a2_pointnet import _aggregate as _agg
    from src.eval.metrics import corrected_resampled_ttest, paired_wilcoxon
    t0 = time.time()
    out_dir = args.out or "outputs/a3_resim"
    os.makedirs(out_dir, exist_ok=True)
    print(f"[A3-resim] loading {args.resim_pkg} ...")
    df, grp = load_resim_frame(args.resim_pkg, max_rows=args.max_rows, seed=args.seed)
    if "material_idx" not in df.columns or "is_real" not in df.columns:
        print("[A3-resim] ERROR: resim pkg lacks material_idx/is_real."); return 1
    tab_cols = list(grp["geom"]) + list(grp["pose"])
    cats = sorted(df["category"].astype(str).unique())
    cat_to_idx = {c: i for i, c in enumerate(cats)}
    df["cat_idx"] = df["category"].astype(str).map(cat_to_idx).astype(np.int64)
    n_categories = len(cats)
    # optional descope by objects / rows-per-object
    rng = np.random.RandomState(args.seed)
    if args.max_objects is not None:
        keep = set(rng.permutation(df["mesh_hash"].unique())[:args.max_objects])
        df = df[df["mesh_hash"].isin(keep)].reset_index(drop=True)
    if args.max_per_object is not None:
        df = (df.sample(frac=1.0, random_state=args.seed)
                .groupby("mesh_hash", group_keys=False)
                .head(args.max_per_object).reset_index(drop=True))
    raw_phys = _resim_phys_raw(df)
    n_materials = raw_phys.shape[0]
    real_ids = sorted(df.loc[df["is_real"].astype(str).str.lower().isin(["true", "1"]),
                             "material_idx"].astype(int).unique())
    # per-row REAL mask: synthetics are TRAIN-ONLY, never in the test set (matches
    # the exotic net's KFOLD/LOMO which evaluate on the 19 REAL materials only).
    is_real_row = df["is_real"].astype(str).str.lower().isin(["true", "1"]).to_numpy()
    print(f"[A3-resim] rows={len(df):,} objects={df['mesh_hash'].nunique():,} "
          f"materials={n_materials} (real={len(real_ids)}) cats={n_categories} "
          f"tab_dim={len(tab_cols)} pos_frac={df['label'].mean():.3f}")
    print(f"[A3-resim] clouds (n_points={args.n_points}, normalized) ...")
    clouds = preload_clouds(df["mesh_hash"].tolist(), args.n_points, normalize=True)
    has_cloud = df["mesh_hash"].isin(clouds.keys()).to_numpy()

    headline = next((v for v in ("V4", "V3", "V2", "Vraw") if v in args.variants),
                    args.variants[0])
    protocols = ["kfold", "lomo"] if args.protocol == "both" else [args.protocol]

    def _common(variant, splits, mask_fn, phys_fn, kind):
        per, oofy, oofp = [], [], []
        for sid in splits:
            tr, te = mask_fn(sid)
            m = _train_eval_resim(
                df, tab_cols, clouds, tr, te, variant, phys_z=phys_fn(sid),
                n_materials=n_materials, n_categories=n_categories,
                point_emb_dim=args.point_emb_dim, mat_emb_dim=args.mat_emb_dim,
                epochs=args.epochs, batch=args.batch, lr=args.lr,
                lambda_reg=args.lambda_reg, seed=args.seed,
                return_preds=(variant == headline))
            if m is None:
                continue
            if "_y_true" in m:
                oofy.append(m.pop("_y_true")); oofp.append(m.pop("_y_score"))
            m["fold"] = int(sid)
            per.append(m)
            print(f"  [{kind} {variant}] split {sid}: roc_auc={m['roc_auc']:.3f} "
                  f"bacc={m['balanced_acc']:.3f}", flush=True)
        out = {"per_fold": per, "agg": _agg(per)}
        if oofy:
            out["_oof"] = (np.concatenate(oofy), np.concatenate(oofp))
        return out

    def run_proto(proto):
        if proto == "kfold":
            fold = df["fold"].astype(int).to_numpy()
            splits = sorted(set(fold[has_cloud]))[: (args.folds or 10)]
            phys_kf = _resim_zscore(raw_phys, range(n_materials))   # all mats in train
            # train on all 40 materials, but EVAL on REAL only (synth never tested)
            mask_fn = lambda f: (has_cloud & (fold != f), has_cloud & (fold == f) & is_real_row)
            phys_fn = lambda f: phys_kf
        else:  # lomo
            mat = df["material_idx"].to_numpy()
            splits = real_ids
            mask_fn = lambda mid: (has_cloud & (mat != mid), has_cloud & (mat == mid))
            phys_fn = lambda mid: _resim_zscore(
                raw_phys, [i for i in range(n_materials) if i != mid])
        results = {}
        for v in args.variants:
            results[v] = _common(v, splits, mask_fn, phys_fn, proto.upper())
        results["majority"] = _resim_majority(df, mask_fn, splits)
        oof = results.get(headline, {}).pop("_oof", None)
        for v in list(results):
            results[v].pop("_oof", None)

        # ---- significance: emb vs raw/cat/identity + each vs majority -------- #
        rho = 1.0 / max(len(splits), 1)
        def paired(a, b):
            o = {}
            for metric in ("roc_auc", "balanced_acc"):
                A = {r["fold"]: r.get(metric, float("nan")) for r in results[a]["per_fold"]}
                B = {r["fold"]: r.get(metric, float("nan")) for r in results[b]["per_fold"]}
                ks = sorted(set(A) & set(B))
                av = np.array([A[k] for k in ks], float)
                bv = np.array([B[k] for k in ks], float)
                ok = np.isfinite(av - bv); av, bv = av[ok], bv[ok]
                if len(av):
                    tt = corrected_resampled_ttest(av - bv, rho)
                    tt["wilcoxon"] = paired_wilcoxon(list(av), list(bv))
                    o[metric] = tt
            return o
        sig = {}
        embs = [v for v in ("V2", "V3", "V4") if v in results]
        ctrls = [v for v in ("Vraw", "Vcat", "V0") if v in results]
        for e in embs:
            for c in ctrls:
                sig[f"{e}_vs_{c}"] = paired(e, c)
        for v in args.variants:
            sig[f"{v}_vs_majority"] = paired(v, "majority")

        print(f"\n[A3-resim::{proto}] AGGREGATE (mean over splits):")
        for v in list(args.variants) + ["majority"]:
            a = results[v]["agg"]
            print(f"  {v:10s} bacc={a.get('balanced_acc_mean', float('nan')):.4f} "
                  f"AUROC={a.get('roc_auc_mean', float('nan')):.4f}")
        print(f"[A3-resim::{proto}] key significance (AUROC):")
        for e in embs:
            for c in ctrls:
                tt = sig[f"{e}_vs_{c}"].get("roc_auc", {})
                wx = tt.get("wilcoxon", {})
                print(f"  {e} vs {c}: Δ={tt.get('mean', float('nan')):+.4f} "
                      f"p={tt.get('p', float('nan')):.3g} Wilcoxon p={wx.get('p', float('nan')):.3g}")

        # ---- calibration on the headline variant's OOF ----------------------- #
        cal = None
        if oof is not None:
            try:
                from src.experiments.calibration_analysis import (
                    _stratified_halves, _save_figure, _logit, _sigmoid, _brier)
                from src.eval.metrics import (
                    reliability_curve, temperature_scale, expected_calibration_error)
                yc, pc = oof
                val, test = _stratified_halves(yc, seed=args.seed)
                T = float(temperature_scale(_logit(pc[val]), yc[val]))
                p_te = pc[test]; p_te_s = _sigmoid(_logit(p_te) / T)
                rc_b = reliability_curve(yc[test], p_te, n_bins=10)
                rc_a = reliability_curve(yc[test], p_te_s, n_bins=10)
                _save_figure(os.path.join(out_dir, f"reliability_{proto}.png"), rc_b, rc_a, T)
                cal = {"variant": headline, "n_oof": int(len(yc)), "temperature_T": T,
                       "ece_before": float(expected_calibration_error(yc[test], p_te)),
                       "ece_after": float(expected_calibration_error(yc[test], p_te_s)),
                       "roc_before": float(compute_metrics(yc[test], p_te)["roc_auc"]),
                       "roc_after": float(compute_metrics(yc[test], p_te_s)["roc_auc"])}
                print(f"[A3-resim::{proto}] calibration[{headline}]: T={T:.3f} "
                      f"ECE {cal['ece_before']:.4f}->{cal['ece_after']:.4f}")
            except Exception as exc:
                print(f"[A3-resim::{proto}] WARNING: calibration skipped ({exc})")

        declared = {
            "protocol": ("KFOLD = unseen OBJECT, material seen (in-distribution)"
                         if proto == "kfold" else
                         "LOMO = leave-one-of-%d-real-materials-out (21 synth train-only); "
                         "zero-shot cross-material. Same geom in train/test = causal probe, "
                         "not leakage." % len(real_ids)),
            "zscore": "material physics (rho,mu,e,H) z-scored TRAIN-ONLY per split "
                      "(leakage-safe; required for the neural net).",
            "geometry": "vanilla object cloud (3ch, normalized) + pose/geom in the tabular "
                        "branch (HybridGraspNet native); strong gripper-in-cloud is A2's, "
                        "orthogonal to A3's material question.",
            "seeds": "1 seed; per-split variance reported as std.",
            "descope": f"variants={list(args.variants)}, epochs={args.epochs}, "
                       f"max_per_object={args.max_per_object} (descoped for GPU budget).",
            "oracles": "majority + V0/Vcat (identity controls) + Vraw (raw-physics control). "
                       "Claim 'embedding helps' requires V2/V3/V4 to beat BOTH Vraw AND Vcat.",
        }
        payload = {"resim_pkg": args.resim_pkg, "protocol": proto,
                   "n_rows": int(len(df)), "n_objects": int(df["mesh_hash"].nunique()),
                   "n_materials": n_materials, "n_real_materials": len(real_ids),
                   "variants": list(args.variants), "headline_variant": headline,
                   "results": results, "significance": sig, "calibration": cal,
                   "declared_deviations": declared}
        fname = ("results.json" if len(protocols) == 1 else f"results_{proto}.json")
        with open(os.path.join(out_dir, fname), "w") as fh:
            json.dump(payload, fh, indent=2, default=float)
        print(f"[A3-resim::{proto}] wrote {out_dir}/{fname}")

    for proto in protocols:
        run_proto(proto)
    print(f"\n[A3-resim] done ({time.time()-t0:.1f}s)  variants={list(args.variants)} "
          f"protocols={protocols}")
    return 0


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="A3 hybrid material-ablation (descoped, CPU)")
    ap.add_argument("--dataprep", default="data/processed/dataprep_full")
    ap.add_argument("--resim-pkg", default=None,
                    help="run A3 on the RESIM package (e.g. data/processed/resim_ext): "
                         "40-material counterfactual, V0..V4/Vraw/Vcat, material physics "
                         "z-scored train-only per split. Use with --protocol kfold|lomo|both.")
    ap.add_argument("--max-rows", type=int, default=None,
                    help="subsample long-form rows (resim debug/smoke)")
    ap.add_argument("--max-objects", type=int, default=None)
    ap.add_argument("--max-per-object", type=int, default=80)
    ap.add_argument("--n-points", type=int, default=1024)
    ap.add_argument("--point-emb-dim", type=int, default=128)
    ap.add_argument("--mat-emb-dim", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--folds", type=int, default=1, help="number of held-out folds (Protocol A)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                    help="auto = use the H200 GPU if available")
    ap.add_argument("--variants", nargs="+", default=["V0", "V2", "V4", "Vraw", "Vcat"],
                    help=f"subset of {ALL_VARIANTS}")
    ap.add_argument("--protocol", choices=["kfold", "lomo", "both"], default="kfold")
    ap.add_argument("--materials", nargs="+",
                    default=["Wood", "Fabric", "Ceramic", "Glass", "Paper", "Metal"],
                    help="held-out materials for Protocol B (LOMO)")
    ap.add_argument("--lambda-reg", type=float, default=1.0,
                    help="V3 DensityAwareLoss weight (single value)")
    ap.add_argument("--lambda-sweep", nargs="+", type=float, default=None,
                    help="V3 lambda sweep on a single fold, e.g. 0 0.1 0.3 1.0 3.0")
    ap.add_argument("--only-cached", action="store_true",
                    help="restrict to objects already cached at --n-points "
                         "(required in envs without trimesh, e.g. this one)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--with-contact", default=None,
                    help="path to grasp_contact_full.csv: folds the 8 contact "
                         "features into the tabular branch (inner-join on grasps "
                         "that have contact computed). The contact-centric A3.")
    ap.add_argument("--no-contact-feats", action="store_true",
                    help="with --with-contact: restrict to the SAME contact grasps "
                         "but DON'T add the 8 features (matched A3 baseline).")
    ap.add_argument("--fresh", action="store_true",
                    help="ignore an existing results.json and recompute all variants "
                         "(default: RESUME = skip variants already saved)")
    args = ap.parse_args(argv)

    for v in args.variants:
        if v not in ALL_VARIANTS:
            raise SystemExit(f"unknown variant {v!r}; choose from {ALL_VARIANTS}")

    torch.set_num_threads(args.threads or os.cpu_count() or 4)
    global DEVICE
    DEVICE = torch.device("cuda" if (args.device in ("auto", "cuda") and torch.cuda.is_available()) else "cpu")
    print(f"[A3] device = {DEVICE}"
          + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""))
    if getattr(args, "resim_pkg", None):
        return _run_resim_a3(args)
    t0 = time.time()
    name = os.path.basename(os.path.normpath(args.dataprep))
    out_dir = args.out or os.path.join("outputs", f"a3_{args.protocol}_{name}")
    os.makedirs(out_dir, exist_ok=True)

    print(f"[A3] loading {args.dataprep} "
          f"(max_objects={args.max_objects}, max_per_object={args.max_per_object}) ...")
    df, tab_cols = load_rows(
        args.dataprep, max_objects=args.max_objects,
        max_per_object=args.max_per_object, seed=args.seed,
        only_cached_n_points=args.n_points if args.only_cached else None,
        contact_path=args.with_contact, contact_feats=not args.no_contact_feats)
    if args.with_contact:
        mode = ("RESTRICT-ONLY (matched baseline, no contact feats)"
                if args.no_contact_feats else "folded into tabular branch")
        print(f"[A3] CONTACT {mode} from {args.with_contact}")
    print(f"[A3] rows={len(df):,}  objects={df['mesh_hash'].nunique():,}  "
          f"tab_dim={len(tab_cols)}  pos_frac={df['label'].mean():.3f}  "
          f"materials={df['argmax_material'].fillna('Unknown').nunique()}  "
          f"categories_present={df.attrs['n_categories_present']}")

    # Preload clouds ONCE and SHARE across all variants (CPU amortization).
    print(f"[A3] sampling/caching point clouds (n_points={args.n_points}) ...")
    clouds = preload_clouds(df["mesh_hash"].tolist(), args.n_points, normalize=True)
    n_missing = df["mesh_hash"].nunique() - len(clouds)
    if n_missing:
        print(f"[A3] WARNING: {n_missing} objects had no mesh/binvox -> rows skipped")

    # --- V3 lambda sweep (single fold) ------------------------------------- #
    if args.lambda_sweep is not None:
        has_cloud = df["mesh_hash"].isin(clouds.keys()).to_numpy()
        fold = df["fold"].astype(int).to_numpy()
        f = sorted(set(fold[has_cloud]))[0]
        tr_mask = has_cloud & (fold != f); te_mask = has_cloud & (fold == f)
        sweep = []
        print(f"[A3] V3 lambda sweep on fold {f}: {args.lambda_sweep}")
        for lam in args.lambda_sweep:
            m = train_eval_split(
                df, tab_cols, clouds, tr_mask, te_mask, "V3",
                point_emb_dim=args.point_emb_dim, mat_emb_dim=args.mat_emb_dim,
                epochs=args.epochs, batch=args.batch, lr=args.lr,
                lambda_reg=lam, seed=args.seed)
            if m is not None:
                sweep.append(m)
                print(f"  lambda={lam:>5}: roc_auc={m['roc_auc']:.3f} "
                      f"align_r={m.get('alignment_r', float('nan')):.3f} "
                      f"reg={m.get('last_reg', float('nan')):.4f}", flush=True)
        with open(os.path.join(out_dir, "lambda_sweep.json"), "w") as fh:
            json.dump({"fold": int(f), "sweep": sweep}, fh, indent=2, default=float)
        print(f"[A3] wrote {out_dir}/lambda_sweep.json")
        return 0

    # --- run each variant (INCREMENTAL save + RESUME) ---------------------- #
    results_path = os.path.join(out_dir, "results.json")

    def _write_results(res: Dict[str, dict]) -> None:
        """Atomically write results.json (after EACH variant, so an interrupt
        loses at most the variant in progress)."""
        payload = {
            "dataprep": args.dataprep, "protocol": args.protocol,
            "config": {k: (v if not isinstance(v, (list, tuple)) else list(v))
                       for k, v in vars(args).items()},
            "n_rows": int(len(df)), "n_objects": int(df["mesh_hash"].nunique()),
            "tab_dim": len(tab_cols), "materials": list(MATERIALS),
            "results": res, "elapsed_sec": time.time() - t0,
        }
        tmp = results_path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(payload, fh, indent=2, default=float)
        os.replace(tmp, results_path)            # atomic swap

    results: Dict[str, dict] = {}
    if (not args.fresh) and os.path.exists(results_path):
        try:
            prev = json.load(open(results_path)).get("results", {})
            results.update(prev)
            if results:
                print(f"[A3] RESUME: {len(results)} variant(s) già fatti "
                      f"{list(results)} -> li salto (usa --fresh per ricalcolare)")
        except Exception as exc:  # pragma: no cover
            print(f"[A3] (resume: impossibile leggere {results_path}: {exc})")

    for v in args.variants:
        if v in results:
            print(f"[A3] === variant {v}: già fatto, skip (resume) ===", flush=True)
            continue
        print(f"\n[A3] === variant {v} ({args.protocol}) ===", flush=True)
        if args.protocol == "kfold":
            per = run_kfold(df, tab_cols, clouds, v, args)
        else:
            per = run_lomo(df, tab_cols, clouds, v, args, args.materials)
        results[v] = {"per": per, "agg": _agg_with_alignment(per)}
        _write_results(results)                  # <-- incremental save after each variant
        print(f"[A3] progress saved ({len([x for x in args.variants if x in results])}"
              f"/{len(args.variants)}) -> {results_path}", flush=True)

    print_table(results, args.protocol)
    _write_results(results)
    print(f"[A3] wrote {results_path}  (elapsed {time.time()-t0:.1f}s)")
    from src.eval.timing import log_training_run
    log_training_run(out_dir, model="A3_hybrid", run=os.path.basename(out_dir.rstrip("/")),
                     protocol=str(getattr(args, "protocol", "")), elapsed_s=time.time() - t0,
                     device=str(getattr(args, "device", "")), n_points=getattr(args, "n_points", ""),
                     extra=",".join(getattr(args, "variants", []) or []))
    return 0

    ok = all(
        results[v]["per"] and
        all(np.isfinite(m.get("roc_auc", np.nan)) for m in results[v]["per"])
        for v in args.variants
    )
    print("RUNG (valid A3 predictions on the frozen folds for every variant): "
          + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
