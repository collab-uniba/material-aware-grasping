"""A1 (tabular XGBoost) base vs base+CONTACT on the SAME grasp set as the
contact-centric A3 (cache/contact_full), under GroupKFold-by-object.

Sources pose+shape from dataprep_full and the 8 contact features from
contact_full, inner-joined on (mesh_hash, scale, grasp_index) so A1 and A3 see
the identical grasps. Reports ROC-AUC base vs +contact + the delta -> the contact
lever's effect on the tabular model (companion to the A3 ±contact comparison).
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

DP = "data/processed/dataprep_full"
CONTACT = "cache/contact_full/grasp_contact_full.csv"
POSE_COLS = ["approach_x", "approach_y", "approach_z", "closing_x", "closing_y",
             "closing_z", "approach_dot_to_com", "approach_dot_up",
             "rot6d_0", "rot6d_1", "rot6d_2", "rot6d_3", "rot6d_4", "rot6d_5",
             "tx", "ty", "tz", "dist_origin", "dist_to_com"]
CONTACT_COLS = ["antipodal_left", "antipodal_min", "antipodal_right",
                "grasp_width_mesh", "moment_arm", "n_contacts",
                "normal_disagreement", "width_slack"]
MATERIAL_COLS = ["rho_bar", "mu_bar"]


def _auc(Xtr, ytr, Xte, yte):
    import xgboost as xgb
    m = xgb.XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.08,
                          subsample=0.8, colsample_bytree=0.8, n_jobs=6,
                          eval_metric="logloss", tree_method="hist")
    m.fit(Xtr, ytr)
    return roc_auc_score(yte, m.predict_proba(Xte)[:, 1])


def _eval(df, cols, y, groups, folds=5):
    aucs = []
    for tr, te in GroupKFold(n_splits=folds).split(df, y, groups):
        Xtr = df.iloc[tr][cols].to_numpy(float); Xte = df.iloc[te][cols].to_numpy(float)
        med = np.nanmedian(Xtr, axis=0); med = np.where(np.isfinite(med), med, 0.0)
        Xtr = np.where(np.isnan(Xtr), med, Xtr); Xte = np.where(np.isnan(Xte), med, Xte)
        aucs.append(_auc(Xtr, y[tr], Xte, y[te]))
    return np.array(aucs)


def main():
    man = pd.read_csv(os.path.join(DP, "manifest_folds.csv"),
                      usecols=["mesh_hash", "scale", "grasp_index", "label",
                               "rho_bar", "mu_bar"], low_memory=False)
    gh = set(pd.read_csv(os.path.join(DP, "grasp_features.csv"), nrows=0).columns)
    pose = [c for c in POSE_COLS if c in gh]
    grasp = pd.read_csv(os.path.join(DP, "grasp_features.csv"), low_memory=False,
                        usecols=["mesh_hash", "scale", "grasp_index", *pose])
    shape = pd.read_csv(os.path.join(DP, "shape_features.csv"), low_memory=False)
    shape_cols = [c for c in shape.columns if c != "mesh_hash"
                  and c != "binvox_source" and pd.api.types.is_numeric_dtype(shape[c])]
    contact = pd.read_csv(CONTACT, low_memory=False,
                          usecols=["mesh_hash", "scale", "grasp_index", *CONTACT_COLS])

    df = (man.merge(grasp, on=["mesh_hash", "scale", "grasp_index"], how="inner")
             .merge(shape[["mesh_hash", *shape_cols]], on="mesh_hash", how="left")
             .merge(contact, on=["mesh_hash", "scale", "grasp_index"], how="inner"))
    df = df.dropna(subset=pose).reset_index(drop=True)
    print(f"[A1c] grasps={len(df):,} objects={df.mesh_hash.nunique():,} "
          f"pos_frac={df.label.mean():.3f}")

    base = [c for c in pose + shape_cols + MATERIAL_COLS if c in df.columns]
    y = df["label"].to_numpy(int); groups = df["mesh_hash"].to_numpy()
    print(f"[A1c] base feats={len(base)}  +contact=+{len(CONTACT_COLS)}  folds=5  (XGBoost)")

    a_base = _eval(df, base, y, groups)
    a_cont = _eval(df, base + CONTACT_COLS, y, groups)
    print("\n==================== A1 ± CONTATTO (full set) ====================")
    print(f"  A1 base           ROC-AUC = {a_base.mean():.4f} ± {a_base.std():.4f}")
    print(f"  A1 base + contact ROC-AUC = {a_cont.mean():.4f} ± {a_cont.std():.4f}")
    print(f"  delta = {a_cont.mean()-a_base.mean():+.4f}  "
          f"(contact wins {int((a_cont>a_base).sum())}/5 fold)")
    print("==================================================================")
    os.makedirs("outputs/a1_contact_full", exist_ok=True)
    import json
    json.dump({"base": a_base.tolist(), "contact": a_cont.tolist(),
               "base_mean": float(a_base.mean()), "contact_mean": float(a_cont.mean()),
               "delta": float(a_cont.mean()-a_base.mean())},
              open("outputs/a1_contact_full/results.json", "w"), indent=2)
    print("[A1c] wrote outputs/a1_contact_full/results.json")


if __name__ == "__main__":
    main()
