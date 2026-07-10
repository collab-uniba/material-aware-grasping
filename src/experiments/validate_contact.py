"""Validate the CONTACT-features lever (Leva 2): do force-closure/antipodal +
moment-arm contact features push grasp-success accuracy above the ~0.80 plateau?

Owner: Michele. CPU-only (no GPU). Reads a dataprep dir whose grasp_features.csv
already has the 8 contact columns COMPUTED (build it first with
``run_dataprep --with-contact --contact-sample <big> --out <dir>``).

It trains the A1 tabular model (XGBoost, RF fallback) under GroupKFold-by-object
TWICE on the IDENTICAL folds:
  base          = pose + shape + (rho_bar, mu_bar)
  base+contact  = base + the 8 contact features
and reports ROC-AUC mean±std for each + the delta (with a paired check). If
base+contact clearly beats base, the contact-centric direction is confirmed.

Usage:
    python -m src.experiments.validate_contact --dataprep cache/contact_val
    python -m src.experiments.validate_contact --dataprep cache/contact_val --model rf --folds 5
"""
from __future__ import annotations

import argparse
import os
import sys
import numpy as np
import pandas as pd

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

CONTACT_COLS = ["antipodal_left", "antipodal_min", "antipodal_right",
                "grasp_width_mesh", "moment_arm", "n_contacts",
                "normal_disagreement", "width_slack"]
POSE_COLS = ["approach_x", "approach_y", "approach_z", "closing_x", "closing_y",
             "closing_z", "approach_dot_to_com", "approach_dot_up",
             "rot6d_0", "rot6d_1", "rot6d_2", "rot6d_3", "rot6d_4", "rot6d_5",
             "tx", "ty", "tz", "dist_origin", "dist_to_com"]
MATERIAL_COLS = ["rho_bar", "mu_bar"]


def _train_auc(Xtr, ytr, Xte, yte, model: str):
    if model == "xgboost":
        try:
            import xgboost as xgb
            m = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                                  subsample=0.8, colsample_bytree=0.8, n_jobs=8,
                                  eval_metric="logloss", tree_method="hist")
            m.fit(Xtr, ytr)
            return roc_auc_score(yte, m.predict_proba(Xte)[:, 1])
        except Exception as e:
            print(f"  (xgboost unavailable: {e}; using RandomForest)")
    from sklearn.ensemble import RandomForestClassifier
    m = RandomForestClassifier(n_estimators=300, n_jobs=8, max_depth=None,
                               min_samples_leaf=5, random_state=0)
    m.fit(Xtr, ytr)
    return roc_auc_score(yte, m.predict_proba(Xte)[:, 1])


def _eval(df, feat_cols, groups, y, folds, model):
    aucs = []
    gkf = GroupKFold(n_splits=folds)
    for tr, te in gkf.split(df, y, groups):
        Xtr = df.iloc[tr][feat_cols].to_numpy(float)
        Xte = df.iloc[te][feat_cols].to_numpy(float)
        # median-impute on TRAIN only (xgboost handles NaN too, but be safe/fair)
        med = np.nanmedian(Xtr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        Xtr = np.where(np.isnan(Xtr), med, Xtr)
        Xte = np.where(np.isnan(Xte), med, Xte)
        aucs.append(_train_auc(Xtr, y[tr], Xte, y[te], model))
    return np.array(aucs)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Validate contact features lever (CPU)")
    ap.add_argument("--dataprep", default="cache/contact_val",
                    help="dataprep dir with grasp_features.csv containing contact cols")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--model", choices=["xgboost", "rf"], default="xgboost")
    ap.add_argument("--max-objects", type=int, default=None)
    args = ap.parse_args(argv)

    man = pd.read_csv(os.path.join(args.dataprep, "manifest_folds.csv"))
    grasp = pd.read_csv(os.path.join(args.dataprep, "grasp_features.csv"), low_memory=False)
    shape = pd.read_csv(os.path.join(args.dataprep, "shape_features.csv"))
    grasp = grasp.drop(columns=[c for c in ("label",) if c in grasp.columns])
    shape = shape.drop(columns=[c for c in ("binvox_source",) if c in shape.columns])

    df = man.merge(grasp, on=["mesh_hash", "scale", "grasp_index"], how="inner") \
            .merge(shape, on="mesh_hash", how="left")

    if args.max_objects:
        keep = pd.Index(df["mesh_hash"].drop_duplicates()[: args.max_objects])
        df = df[df["mesh_hash"].isin(keep)].reset_index(drop=True)

    # how much contact is actually computed?
    have_contact = df[CONTACT_COLS].notna().any(axis=1)
    print(f"[validate] rows={len(df):,} objects={df['mesh_hash'].nunique():,} "
          f"| rows with contact computed = {int(have_contact.sum()):,} "
          f"({100*have_contact.mean():.1f}%)")
    if have_contact.mean() < 0.5:
        print("[validate] WARNING: <50% rows have contact -> build the dir with "
              "--with-contact --contact-sample <big> first. Result not meaningful.")

    shape_num = [c for c in shape.columns if c != "mesh_hash"
                 and pd.api.types.is_numeric_dtype(df[c])]
    base = [c for c in POSE_COLS + shape_num + MATERIAL_COLS if c in df.columns]
    contact = [c for c in CONTACT_COLS if c in df.columns]
    y = df["label"].to_numpy(int)
    groups = df["mesh_hash"].to_numpy()

    print(f"[validate] base feats={len(base)}  contact feats={len(contact)}  "
          f"model={args.model}  folds={args.folds}")
    a_base = _eval(df, base, groups, y, args.folds, args.model)
    a_cont = _eval(df, base + contact, groups, y, args.folds, args.model)

    print("\n==================== RISULTATO ====================")
    print(f"  base            ROC-AUC = {a_base.mean():.4f} ± {a_base.std():.4f}")
    print(f"  base + contact  ROC-AUC = {a_cont.mean():.4f} ± {a_cont.std():.4f}")
    delta = a_cont.mean() - a_base.mean()
    print(f"  delta           = {delta:+.4f}")
    wins = int((a_cont > a_base).sum())
    print(f"  contact wins in {wins}/{args.folds} fold")
    verdict = ("LEVA CONFERMATA: il contatto alza l'accuratezza"
               if delta > 0.005 and wins >= max(3, args.folds - 1)
               else "NESSUN guadagno chiaro: vicini al tetto di rumore o leva debole")
    print(f"  -> {verdict}")
    print("===================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
