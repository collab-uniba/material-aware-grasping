"""Via B — material-CAUSAL grasp-robustness task (force-closure under friction).

We re-label each grasp with an analytic, material-dependent target:

    robusta = 1  iff  antipodal_min >= 1 / sqrt(1 + mu^2)

i.e. the worst contact's normal lies inside the Coulomb friction cone of the
gripper closing axis (half-angle arctan(mu)). This is the textbook 2-contact
antipodal/force-closure criterion and matches GraspNet-1Billion's labeling
scheme (score = 1.1 - mu). Crucially it is material-CAUSAL: the SAME geometry
(antipodal_min) flips label with the material's friction mu -> d(label)/d(mu)!=0.

We then ask the novelty question: which MATERIAL REPRESENTATION lets a model
predict this label for a material NEVER SEEN in training (leave-one-material-out)?
  identity-based (V0 one-hot, V1 random-emb, V-cat category-emb) -> a held-out
      material is a dead index -> should COLLAPSE cross-material.
  physics-based  (V-raw raw (rho,mu), V2 physics-init emb, V4 hypernet g(rho,mu))
      -> knows the unseen material's physics -> should GENERALIZE zero-shot.

HONESTY: the label is ANALYTIC (computed by us), deterministic in
(antipodal_min, mu). Absolute AUROC is therefore high; the scientific content is
the GAP between physics-aware and identity-based reps under LOMO.

Usage:
    python -m src.experiments.run_viaB_forceclosure --data cache/contact_strat/grasp_contact_strat.csv
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

from src.models.novel.material_embedding import (  # noqa: E402
    OneHotMaterial, LearnableMaterialEmbedding, PhysicsConditionedEmbedding,
)

GEOM = ["antipodal_min", "antipodal_left", "antipodal_right", "grasp_width_mesh",
        "width_slack", "normal_disagreement", "moment_arm", "n_contacts"]
VARIANTS = ["NONE", "V0_onehot", "V1_randemb", "V2_physemb", "Vcat_category",
            "Vraw_scalars", "V4_hypernet"]
EMB_DIM = 8


# --------------------------------------------------------------------------- #
# Model: geometry block (+) a material channel -> shared MLP head
# --------------------------------------------------------------------------- #
class ViaBNet(nn.Module):
    def __init__(self, variant, geom_dim, n_mat, n_cat, rho_z, mu_z, hidden=64):
        super().__init__()
        self.variant = variant
        self.geom_dim = geom_dim
        if variant == "NONE":
            self.mat = None
            mat_dim = 0
        elif variant == "V0_onehot":
            self.mat = OneHotMaterial(n_mat)
            mat_dim = self.mat.out_dim
        elif variant == "V1_randemb":
            self.mat = LearnableMaterialEmbedding(n_mat, EMB_DIM)
            mat_dim = EMB_DIM
        elif variant == "V2_physemb":
            self.mat = LearnableMaterialEmbedding(
                n_mat, EMB_DIM, init_from_physics=True, rho_z=rho_z, mu_z=mu_z)
            mat_dim = EMB_DIM
        elif variant == "Vcat_category":
            self.mat = nn.Embedding(n_cat, EMB_DIM)
            mat_dim = EMB_DIM
        elif variant == "Vraw_scalars":
            self.mat = "raw"     # identity on (rho_z, mu_z)
            mat_dim = 2
        elif variant == "V4_hypernet":
            self.mat = PhysicsConditionedEmbedding(
                n_mat, rho_z=rho_z, mu_z=mu_z, embed_dim=EMB_DIM, hidden_dim=16)
            mat_dim = EMB_DIM
        else:
            raise ValueError(variant)
        self.head = nn.Sequential(
            nn.Linear(geom_dim + mat_dim, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
        )

    def forward(self, geom, mat_idx, cat_idx, rhomu):
        if self.variant == "NONE":
            x = geom
        elif self.variant == "Vraw_scalars":
            x = torch.cat([geom, rhomu], dim=1)
        elif self.variant == "Vcat_category":
            x = torch.cat([geom, self.mat(cat_idx)], dim=1)
        else:
            x = torch.cat([geom, self.mat(mat_idx)], dim=1)
        return self.head(x).view(-1)


def _zscore_cols(arr):
    m = np.nanmean(arr, axis=0)
    s = np.nanstd(arr, axis=0)
    s[~np.isfinite(s) | (s == 0)] = 1.0
    m[~np.isfinite(m)] = 0.0
    return m, s


def _train_eval(variant, tr, te, ctx, epochs=80, lr=1e-3, seed=0):
    """Train a variant on rows `tr`, eval ROC-AUC on rows `te`. Returns AUROC."""
    torch.manual_seed(seed)
    geom_m, geom_s = ctx["geom_m"], ctx["geom_s"]

    def pack(rows):
        g = (ctx["geom"][rows] - geom_m) / geom_s
        g = np.where(np.isfinite(g), g, 0.0)
        return (torch.tensor(g, dtype=torch.float32),
                torch.tensor(ctx["mat_idx"][rows], dtype=torch.long),
                torch.tensor(ctx["cat_idx"][rows], dtype=torch.long),
                torch.tensor(ctx["rhomu"][rows], dtype=torch.float32),
                torch.tensor(ctx["y"][rows], dtype=torch.float32))

    gtr, mtr, ctr, rtr, ytr = pack(tr)
    gte, mte, cte, rte, yte = pack(te)
    if len(np.unique(ctx["y"][te])) < 2:
        return float("nan")   # AUROC undefined

    net = ViaBNet(variant, ctx["geom_dim"], ctx["n_mat"], ctx["n_cat"],
                  ctx["rho_z"], ctx["mu_z"])
    pos = float(ytr.mean())
    pos_weight = torch.tensor([(1 - pos) / pos]) if 0 < pos < 1 else torch.tensor([1.0])
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)

    net.train()
    n = len(tr)
    bs = min(4096, n)
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            logit = net(gtr[b], mtr[b], ctr[b], rtr[b])
            loss = lossf(logit, ytr[b])
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        p = torch.sigmoid(net(gte, mte, cte, rte)).numpy()
    try:
        return float(roc_auc_score(yte.numpy(), p))
    except ValueError:
        return float("nan")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="cache/contact_strat/grasp_contact_strat.csv")
    ap.add_argument("--out", default="outputs/viaB_forceclosure")
    ap.add_argument("--kfolds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--min-objs-lomo", type=int, default=3,
                    help="skip held-out materials with fewer objects than this")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    df = pd.read_csv(args.data)
    df = df[df["contact_found"] == True].copy()  # noqa: E712
    df = df[df["antipodal_min"].notna() & df["mu_bar"].notna()].reset_index(drop=True)

    # --- the material-causal label ----------------------------------------
    thr = 1.0 / np.sqrt(1.0 + df["mu_bar"].to_numpy() ** 2)
    df["robusta"] = (df["antipodal_min"].to_numpy() >= thr).astype(int)

    mats = sorted(df["argmax_material"].unique())
    cats = sorted(df["category"].astype(str).unique())
    mat2i = {m: i for i, m in enumerate(mats)}
    cat2i = {c: i for i, c in enumerate(cats)}
    df["mat_idx"] = df["argmax_material"].map(mat2i)
    df["cat_idx"] = df["category"].astype(str).map(cat2i)

    # physics table per material (known constants) -> z-score over materials
    phys = df.drop_duplicates("argmax_material").set_index("argmax_material")[
        ["rho_bar", "mu_bar"]].reindex(mats)
    rho = phys["rho_bar"].to_numpy(float)
    mu = phys["mu_bar"].to_numpy(float)
    rho_z = (rho - rho.mean()) / (rho.std() or 1.0)
    mu_z = (mu - mu.mean()) / (mu.std() or 1.0)

    print(f"[viaB] grasps={len(df):,}  objects={df['mesh_hash'].nunique()}  "
          f"materials={len(mats)}  positive(robusta)={df['robusta'].mean():.1%}")
    print("[viaB] per-material: ")
    perm = df.groupby("argmax_material").agg(
        grasps=("robusta", "count"), objs=("mesh_hash", "nunique"),
        mu=("mu_bar", "first"), pos=("robusta", "mean"))
    print(perm.to_string())

    geom = df[GEOM].to_numpy(float)
    ctx_full = {
        "geom": geom, "y": df["robusta"].to_numpy(int),
        "mat_idx": df["mat_idx"].to_numpy(int), "cat_idx": df["cat_idx"].to_numpy(int),
        "rhomu": np.stack([rho_z[df["mat_idx"]], mu_z[df["mat_idx"]]], axis=1),
        "geom_dim": geom.shape[1], "n_mat": len(mats), "n_cat": len(cats),
        "rho_z": rho_z, "mu_z": mu_z,
    }

    results = {"kfold": {}, "lomo": {}, "lomo_per_material": {}}

    # ===================== Protocol A: in-distribution k-fold ==============
    print("\n========== PROTOCOL A: in-distribution StratifiedGroupKFold ==========")
    sgkf = StratifiedGroupKFold(n_splits=args.kfolds, shuffle=True, random_state=0)
    groups = df["mesh_hash"].to_numpy()
    folds = list(sgkf.split(geom, df["robusta"], groups))
    for v in VARIANTS:
        aucs = []
        for tr, te in folds:
            ctx = dict(ctx_full)
            ctx["geom_m"], ctx["geom_s"] = _zscore_cols(geom[tr])
            aucs.append(_train_eval(v, tr, te, ctx, epochs=args.epochs))
        m = float(np.nanmean(aucs))
        results["kfold"][v] = m
        print(f"  {v:16s} ROC-AUC = {m:.4f}  (folds {[f'{a:.3f}' for a in aucs]})")

    # ===================== Protocol B: leave-one-material-out ==============
    print("\n========== PROTOCOL B: LEAVE-ONE-MATERIAL-OUT (zero-shot) ==========")
    obj_per_mat = df.groupby("argmax_material")["mesh_hash"].nunique()
    test_mats = [m for m in mats if obj_per_mat[m] >= args.min_objs_lomo]
    print(f"  held-out materials tested: {test_mats}")
    for v in VARIANTS:
        per = {}
        for hm in test_mats:
            te = np.where(df["argmax_material"].to_numpy() == hm)[0]
            tr = np.where(df["argmax_material"].to_numpy() != hm)[0]
            ctx = dict(ctx_full)
            ctx["geom_m"], ctx["geom_s"] = _zscore_cols(geom[tr])
            per[hm] = _train_eval(v, tr, te, ctx, epochs=args.epochs)
        macro = float(np.nanmean(list(per.values())))
        results["lomo"][v] = macro
        results["lomo_per_material"][v] = per
        print(f"  {v:16s} LOMO macro ROC-AUC = {macro:.4f}")

    # ===================== summary ========================================
    print("\n================== SUMMARY ==================")
    print(f"{'variant':16s} {'kfold':>8s} {'LOMO':>8s}   class")
    cls = {"NONE": "none", "V0_onehot": "identity", "V1_randemb": "identity",
           "Vcat_category": "identity", "V2_physemb": "physics",
           "Vraw_scalars": "physics", "V4_hypernet": "physics"}
    for v in VARIANTS:
        print(f"{v:16s} {results['kfold'][v]:8.4f} {results['lomo'][v]:8.4f}   {cls[v]}")
    phys_lomo = np.mean([results["lomo"][v] for v in ("V2_physemb", "Vraw_scalars", "V4_hypernet")])
    idr_lomo = np.mean([results["lomo"][v] for v in ("V0_onehot", "V1_randemb", "Vcat_category")])
    print(f"\n  physics-aware  LOMO mean = {phys_lomo:.4f}")
    print(f"  identity-based LOMO mean = {idr_lomo:.4f}")
    print(f"  GAP (physics - identity) = {phys_lomo - idr_lomo:+.4f}")
    verdict = ("CONFERMATO: la rappresentazione FISICA del materiale generalizza "
               "cross-material, quella per IDENTITA' no."
               if phys_lomo - idr_lomo > 0.03 else
               "Gap debole: la storia physics>identity non e' netta su questi dati.")
    print(f"  -> {verdict}")

    with open(os.path.join(args.out, "viaB_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[viaB] wrote -> {os.path.join(args.out, 'viaB_results.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
