"""Finish a pose-scaled re-sim into a WFN-trainable package.

Given a resim_v2_mjx `build` output dir (--src) that already has
  base_grasps_sim.csv, sim_labels.npy, physics_table.json   (19 REAL materials)
this adds the two artefacts run_candidateC needs that the sim does not emit:
  grasp_pose.csv   — 6-DoF pose per grasp (reuses the TESTED step_pose extractor)
  materials.json   — material table with is_real flags (all 19 REAL here)

Folds are NOT baked: train with run_candidateC --ignore-frozen-folds --kfolds 10
(it recomputes StratifiedGroupKFold group=mesh_hash stratify=decisive internally),
so this package is self-contained for the pose-scaled COMPLETE-data run.

Usage:
    PYTHONPATH=. .venv/bin/python -m src.data.build_complete_package --src cache/resim_pose_big
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from src.data.build_resim_dataprep import step_pose


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="resim_v2_mjx build output dir")
    args = ap.parse_args(argv)
    src = args.src

    base = pd.read_csv(os.path.join(src, "base_grasps_sim.csv"))
    print(f"[pkg] base: {len(base):,} grasps, {base['mesh_hash'].nunique()} objects")

    # --- grasp_pose.csv (reuse the tested ACRONYM pose extractor) ---
    pose = step_pose(base)
    # DEDUP on the grasp key: multi-scale objects can yield repeated
    # (mesh_hash, scale, grasp_index) rows; a duplicated pose table INFLATES the
    # base via run_candidateC's left-merge (rows != labels). Keep one row per key.
    pose = pose.drop_duplicates(subset=["mesh_hash", "scale", "grasp_index"]).reset_index(drop=True)
    pose_path = os.path.join(src, "grasp_pose.csv")
    pose.to_csv(pose_path, index=False)
    print(f"[pkg] wrote {pose_path} ({len(pose):,} rows)")

    # --- materials.json (all 19 REAL; is_real flags for the LOMO/real-only eval) ---
    pt = json.load(open(os.path.join(src, "physics_table.json")))
    mats = list(pt["materials"])
    raw = np.asarray(pt["raw"], float)
    z = pt.get("z")
    if z is None:
        mean = raw.mean(0); std = raw.std(0); std[std == 0] = 1.0
        z = ((raw - mean) / std).tolist()
    matj = {
        "materials": mats, "cols": pt.get("cols", ["rho", "mu", "e", "H"]),
        "raw": raw.tolist(), "z": z,
        "is_real": [True] * len(mats), "n_real": len(mats), "n_synth": 0,
    }
    mat_path = os.path.join(src, "materials.json")
    json.dump(matj, open(mat_path, "w"), indent=2)
    print(f"[pkg] wrote {mat_path} ({len(mats)} REAL materials)")

    # --- integrity check ---
    lab = np.load(os.path.join(src, "sim_labels.npy"))
    dec = ((lab.min(1) == 0) & (lab.max(1) == 1))
    assert lab.shape[0] == len(base), f"labels {lab.shape[0]} != base {len(base)}"
    assert lab.shape[1] == len(mats), f"label cols {lab.shape[1]} != materials {len(mats)}"
    print(f"[pkg] OK: {len(base):,} grasps x {lab.shape[1]} materials | "
          f"decisive={dec.mean():.3f} ({int(dec.sum()):,}) | pos={lab.mean():.3f}")
    print(f"[pkg] package ready in {src}/ — train with run_candidateC --ignore-frozen-folds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
