"""Build the unified RE-SIM dataprep package — the single source of truth for the
definitive 2M (52,290 grasps x 40 materials) re-simulated dataset, consumable by
BOTH the exotic net (matrix form via run_candidateC --sim-labels) AND the
foundation baselines A1/A2/A3 (long form, one row per (grasp, material)).

This script does NOT launch training.
It is CPU/IO only and stays well under the <80% CPU budget.

WHY this exists
---------------
- The exotic net runs on cache/resim_v2_mjx_ext (counterfactual matrix); A1/A2/A3
  hard-read the OLD material-blind data/processed/dataprep_full. Comparing across
  those two data regimes is apples-to-oranges. This package gives every model the
  SAME rows + SAME frozen folds on the new physics labels.
- The grasp POSE was never extracted into the prepared data — only 8 derived
  geom scalars existed. The exotic net the user wants ("point cloud + pose +
  learned material embedding") needs the pose. We extract it here from the
  ACRONYM .h5 transforms (grasp_index indexes grasps/transforms directly,
  VERIFIED), via the shared features.pose_features (the same contract A2/A3 use).

Outputs (data/processed/resim_ext/)
-----------------------------------
  grasp_pose.csv        52,290 rows: mesh_hash, scale, grasp_index + the 24
                        pose_features keys (POSE_COLS + quat_* + dist_to_com etc).
                        Late-fusion pose vector (POSE_COLS) AND the strong-variant
                        inputs (quat_*, tx/ty/tz, gripper_width) both live here.
  base_grasps_sim.csv   copy of the resim base + a frozen `fold_kfold` column.
  sim_labels.npy        copy of the (52290, 40) label matrix (row-aligned to base).
  grasp_features.csv     A2/A3-compatible view = grasp_pose.csv joined to the 8
                        GEOM cols (mirror of dataprep_full/grasp_features.csv).
  folds.json            frozen KFOLD (StratifiedGroupKFold, group=mesh_hash,
                        stratify=decisive) + LOMO definition (19 real materials).
  materials.json        copy of materials_extended.json (40 mats, raw+z+is_real).
  physics_table.json    copy of the resim physics table.
  manifest_folds.csv    [--steps longform] LONG form for A1/A2/A3. By default the
                        DECISIVE subset only (20,672 grasps x 40 = 826,880 rows);
                        --all-rows writes all 52,290 x 40 = 2,091,600.
  data_dictionary.md    human-readable schema + frame conventions + caveats.
  build_summary.json    counts / timings / integrity asserts.

Usage
-----
  PYTHONPATH=. .venv/bin/python -m src.data.build_resim_dataprep --steps pose folds package dict
  PYTHONPATH=. .venv/bin/python -m src.data.build_resim_dataprep --steps longform        # heavy, run after
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.data import features as F
from src.data.hdf5_loader import load_grasp_file

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# overridabili via env (default = pacchetto 40-mat storico, comportamento invariato)
RESIM_SRC = os.path.join(_REPO, os.environ.get("RESIM_SRC", "cache/resim_v2_mjx_ext"))
MATERIALS_SRC = os.path.join(_REPO, os.environ.get("MATERIALS_SRC", "cache/counterfactual/materials_extended.json"))
GRASP_DIR = os.path.join(_REPO, "dataset", "ShapeNetSem_dato", "grasps")
OUT = os.path.join(_REPO, os.environ.get("DATAPREP_OUT", "data/processed/resim_ext"))

# The 8 geometry features already in base_grasps_sim.csv (run_candidateC GEOM_MODEL).
GEOM_COLS = [
    "antipodal_min", "antipodal_left", "antipodal_right", "grasp_width_mesh",
    "width_slack", "normal_disagreement", "moment_arm", "logV",
]
# Full, stable pose_features schema (24 keys) — forced present even when com is None.
POSE_KEYS = [
    "tx", "ty", "tz", "dist_origin",
    "approach_x", "approach_y", "approach_z",
    "closing_x", "closing_y", "closing_z",
    "rot6d_0", "rot6d_1", "rot6d_2", "rot6d_3", "rot6d_4", "rot6d_5",
    "approach_dot_up", "gripper_width",
    "quat_w", "quat_x", "quat_y", "quat_z",
    "dist_to_com", "approach_dot_to_com",
]


def _index_h5_by_hash() -> Dict[str, list]:
    """Map each ShapeNetSem mesh_hash -> list of (scale_float, .h5 path).

    Filename = <Category>_<meshhash>_<scale>.h5  ->  rsplit('_', 2) = [cat, hash, scale].
    The SAME object can appear at MULTIPLE scales (86/665 resim objects do), and
    grasp poses live in the raw*scale frame, so step_pose must pick the h5 whose
    scale matches the resim row — NOT an arbitrary one. (VERIFIED: keep-last would
    mis-bind 41/665 objects.)
    """
    out: Dict[str, list] = {}
    for name in os.listdir(GRASP_DIR):
        if not name.endswith(".h5"):
            continue
        parts = name[:-3].rsplit("_", 2)
        if len(parts) != 3:
            continue
        _cat, h, sc = parts
        try:
            scf = float(sc)
        except ValueError:
            continue
        out.setdefault(h, []).append((scf, os.path.join(GRASP_DIR, name)))
    multi = sum(1 for v in out.values() if len(v) > 1)
    print(f"  [h5] indexed {sum(len(v) for v in out.values())} files, "
          f"{len(out)} hashes ({multi} multi-scale)")
    return out


def step_pose(base: pd.DataFrame) -> pd.DataFrame:
    """Extract the 6-DoF pose per grasp from the ACRONYM .h5 transforms."""
    print("[pose] indexing h5 files ...", flush=True)
    h5_by_hash = _index_h5_by_hash()
    hashes = base["mesh_hash"].unique().tolist()
    miss = [h for h in hashes if h not in h5_by_hash]
    if miss:
        print(f"  [warn] {len(miss)}/{len(hashes)} hashes have NO h5 "
              f"(pose will be NaN): {miss[:5]}...")

    # group rows by object so we open each h5 exactly once
    by_obj = base.groupby("mesh_hash", sort=False)
    rows: List[dict] = []
    t0 = time.time()
    n_obj = 0
    scale_mismatch = 0
    for h, g in by_obj:
        n_obj += 1
        cands = h5_by_hash.get(h)
        csv_scale = float(g["scale"].iloc[0])
        if not cands:
            for _, r in g.iterrows():
                d = {"mesh_hash": h, "scale": r["scale"],
                     "grasp_index": int(r["grasp_index"])}
                d.update({k: np.nan for k in POSE_KEYS})
                rows.append(d)
            continue
        # pick the h5 whose filename scale matches the resim row (nearest-scale)
        fscale, path = min(cands, key=lambda t: abs(t[0] - csv_scale))
        if csv_scale > 0 and abs(fscale - csv_scale) / csv_scale > 1e-3:
            scale_mismatch += 1
        rec = load_grasp_file(path)
        T = rec.transforms                       # (2000,4,4)
        com = rec.object_meta.get("com")
        gw = rec.gripper_width
        h5_scale = rec.object_meta.get("scale")
        for _, r in g.iterrows():
            gi = int(r["grasp_index"])
            d = {"mesh_hash": h, "scale": r["scale"], "grasp_index": gi}
            if 0 <= gi < T.shape[0]:
                pf = F.pose_features(T[gi], gw, com=com)
                for k in POSE_KEYS:
                    d[k] = float(pf.get(k, np.nan))
            else:
                d.update({k: np.nan for k in POSE_KEYS})
            rows.append(d)
        # cross-check: the chosen file's INTERNAL object/scale must match too
        if h5_scale is not None and np.isfinite(h5_scale) and csv_scale > 0:
            assert abs(h5_scale - csv_scale) / csv_scale < 1e-2, (
                f"{h}: h5 object/scale {h5_scale} != csv scale {csv_scale}")
        if n_obj % 100 == 0 or n_obj == len(hashes):
            print(f"  [pose] {n_obj}/{len(hashes)} objects "
                  f"[{time.time()-t0:.1f}s]", flush=True)
    if scale_mismatch:
        print(f"  [warn] {scale_mismatch} objects: h5 scale != csv scale (>1e-3)")
    df = pd.DataFrame(rows)
    # restore the exact base row order (mesh_hash, grasp_index)
    df = base[["mesh_hash", "scale", "grasp_index"]].merge(
        df, on=["mesh_hash", "scale", "grasp_index"], how="left")
    n_nan = int(df[POSE_KEYS].isna().any(axis=1).sum())
    print(f"[pose] DONE: {len(df)} rows, {n_nan} with any-NaN pose "
          f"({100*n_nan/max(1,len(df)):.2f}%)")
    return df


def step_folds(base: pd.DataFrame, labels: np.ndarray, materials: dict,
               n_splits: int = 10, seed: int = 0) -> dict:
    """Frozen KFOLD (StratifiedGroupKFold, group=mesh_hash, stratify=decisive)
    + LOMO definition over the 19 REAL materials."""
    from sklearn.model_selection import StratifiedGroupKFold
    decisive = (labels.min(axis=1) != labels.max(axis=1)).astype(int)
    groups = base["mesh_hash"].to_numpy()
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold = np.full(len(base), -1, dtype=int)
    for k, (_, te) in enumerate(skf.split(np.zeros(len(base)), decisive, groups)):
        fold[te] = k
    assert (fold >= 0).all(), "some rows unassigned to a fold"
    # group-leakage assertion: no mesh_hash spans >1 fold
    gdf = pd.DataFrame({"g": groups, "f": fold})
    spans = gdf.groupby("g")["f"].nunique()
    assert int(spans.max()) == 1, f"group leakage: {int((spans>1).sum())} objects span folds"

    is_real = materials["is_real"]
    names = materials["materials"]
    real_materials = [names[i] for i in range(len(names)) if is_real[i]]
    synth_materials = [names[i] for i in range(len(names)) if not is_real[i]]
    # serve >=1 materiale reale per il LOMO; i synth possono essere 0 (es. resim_combined a 19 reali)
    assert len(real_materials) >= 1, \
        f"servono >=1 materiali reali (trovati {len(real_materials)} reali, {len(synth_materials)} synth)"

    folds = {
        "kfold": {
            "n_splits": n_splits, "seed": seed,
            "group_col": "mesh_hash", "stratify_on": "decisive",
            "fold_per_grasp": fold.tolist(),
        },
        "lomo": {
            "axis": "counterfactual_material_column",
            "real_materials_test": real_materials,   # held out one at a time
            "synth_materials_train_only": synth_materials,
            "note": "train = all-but-held-out (incl. 21 synth); test = held-out REAL only.",
        },
        "decisive_fraction": float(decisive.mean()),
        "n_decisive": int(decisive.sum()),
    }
    print(f"[folds] {n_splits}-fold OK (no group leakage); decisive={decisive.mean():.4f}; "
          f"LOMO over {len(real_materials)} real materials")
    return folds, fold, decisive


def step_longform(base: pd.DataFrame, labels: np.ndarray, materials: dict,
                  fold: np.ndarray, decisive: np.ndarray, *,
                  all_rows: bool, out_csv: str) -> int:
    """Cartesian (grasp x 40 materials) long form for A1/A2/A3. Chunked by
    material to bound memory. Default: decisive grasps only."""
    raw = np.asarray(materials["raw"], dtype=np.float64)   # (40,4) rho,mu,e,H
    z = np.asarray(materials["z"], dtype=np.float64)        # (40,4)
    names = materials["materials"]
    is_real = materials["is_real"]
    cols4 = ["rho", "mu", "e", "H"]

    sel = np.ones(len(base), dtype=bool) if all_rows else decisive.astype(bool)
    bsel = base.loc[sel].reset_index(drop=True)
    fsel = fold[sel]
    lsel = labels[sel]                                      # (Nsel, 40)
    keep_cols = ["mesh_hash", "scale", "grasp_index", "group_key", "category"] + GEOM_COLS
    keep_cols = [c for c in keep_cols if c in bsel.columns]
    base_block = bsel[keep_cols].copy()
    base_block["fold_kfold"] = fsel
    base_block["decisive"] = decisive[sel].astype(int)        # flag per separare pooled vs decisive

    if os.path.exists(out_csv):
        os.remove(out_csv)
    n_written = 0
    t0 = time.time()
    for m in range(len(names)):
        blk = base_block.copy()
        blk["material"] = names[m]
        blk["material_idx"] = m
        blk["is_real"] = bool(is_real[m])
        for j, c in enumerate(cols4):
            blk[c] = raw[m, j]
            blk[c + "_z"] = z[m, j]
        blk["label"] = lsel[:, m].astype(int)
        blk.to_csv(out_csv, mode="a", header=(m == 0), index=False)
        n_written += len(blk)
        if (m + 1) % 10 == 0 or m == len(names) - 1:
            print(f"  [longform] {m+1}/{len(names)} materials, {n_written} rows "
                  f"[{time.time()-t0:.1f}s]", flush=True)
    print(f"[longform] DONE: {n_written} rows -> {os.path.relpath(out_csv, _REPO)}")
    return n_written


DATA_DICT = """# Data dictionary — `data/processed/resim_ext/`

Definitive re-simulated grasp dataset: **52,290 grasps x 40 materials = 2,091,600
(grasp, material) outcomes**, 665 objects, MuJoCo-Warp physics (gravity ON, real
per-material rho/mu/e/H). Built by `src/data/build_resim_dataprep.py`.

## Consumers
- **Exotic net** (`run_candidateC.py --sim-labels`): reads `base_grasps_sim.csv` +
  `sim_labels.npy` + `physics_table.json` (the MATRIX form).
- **A1/A2/A3 baselines**: read `manifest_folds.csv` (LONG form) + `grasp_features.csv`.

## Files
- `base_grasps_sim.csv` — 52,290 rows. Keys `mesh_hash, scale, grasp_index`
  (grasp_index 0..1999 indexes the ACRONYM h5 `grasps/transforms` directly).
  Geometry: `antipodal_min/left/right, grasp_width_mesh, width_slack,
  normal_disagreement, moment_arm, V, logV`. `group_key` (== mesh_hash here),
  `category`, `fold_kfold` (frozen 10-fold).
- `sim_labels.npy` — (52290, 40) int{0,1}, **row-aligned to base**; column j =
  outcome under material j (order = `materials.json["materials"]`).
- `grasp_pose.csv` — 52,290 rows. The 6-DoF pose per grasp extracted from the
  ACRONYM 4x4 transforms via the shared `features.pose_features` (same contract as
  A2/A3). 24 columns: translation `tx,ty,tz`, axes `approach_*`/`closing_*`,
  `rot6d_0..5`, `quat_w/x/y/z`, `dist_origin/dist_to_com`, `approach_dot_up/_to_com`,
  `gripper_width`. **Frame**: grasp frame = `raw_obj_vertices * object_scale`
  (rotation is frame-invariant under translation+uniform scale). The STRONG /
  6-DoF-GraspNet geometry (`build_strong_input`) reconciles cloud+gripper frames at
  train time from `(raw_cloud, scale, quat_*, tx/ty/tz, gripper_width)` — all here.
- `grasp_features.csv` — `grasp_pose.csv` joined to the 8 GEOM cols (A2/A3 view).
- `materials.json` — 40 materials: `materials` (names), `raw` (40x4 rho,mu,e,H),
  `z` (40x4 z-scored over all 40), `is_real` (19 True / 21 False). Synth = on-manifold
  convex blends of real pairs (train-only).
- `physics_table.json` — engine/grip/a_mu + the (rho,mu,e,H) raw table the sim used.
- `folds.json` — frozen KFOLD (StratifiedGroupKFold, group=mesh_hash,
  stratify=decisive, 10-fold, seed=0) + LOMO def (held out one of the 19 REAL
  materials; synth always train-only).
- `manifest_folds.csv` — LONG form for A1/A2/A3 (default DECISIVE subset only =
  20,672 x 40 = 826,880 rows; `--all-rows` = 2,091,600). Columns: keys + 8 GEOM +
  `material, material_idx, is_real, rho,mu,e,H (+ _z), label, fold_kfold`.

## Protocol caveats (READ before modeling)
- **Metric**: report **balanced-accuracy + AUROC** on the DECISIVE subset (raw
  accuracy is base-rate-inflated: 60% of grasps always-fail, pos-rate 0.15).
- **KFOLD** = unseen OBJECT, material seen (in-distribution). **LOMO** = leave-one
  -of-19-real-materials-out = zero-shot cross-material.
- **z-score leakage**: for LOMO the material `*_z` columns baked here are global
  (all 40). For a leakage-safe zero-shot LOMO you MUST re-z-score (rho,mu,e,H) from
  TRAIN materials only per held-out material (run_candidateC does this internally;
  A1/A3 drivers must too). KFOLD (material seen) global-z is fine.
- **Synthetics**: the 21 synth materials are train-only; never hold one out in LOMO.
- "**2M**" = 52,290 grasps x 40 materials (counterfactual expansion); effective
  geometry diversity = 665 objects / 20,672 decisive grasps. State this honestly.
"""


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the unified resim dataprep package")
    ap.add_argument("--steps", nargs="+",
                    default=["pose", "folds", "package", "dict"],
                    choices=["pose", "folds", "package", "dict", "longform", "all"])
    ap.add_argument("--all-rows", action="store_true",
                    help="longform writes ALL 2.09M rows (default: decisive only)")
    ap.add_argument("--n-splits", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    steps = set(args.steps)
    if "all" in steps:
        steps = {"pose", "folds", "package", "dict", "longform"}

    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    summary: dict = {}

    print("[load] reading resim base + labels + materials ...", flush=True)
    base = pd.read_csv(os.path.join(RESIM_SRC, "base_grasps_sim.csv"))
    labels = np.load(os.path.join(RESIM_SRC, "sim_labels.npy"))
    materials = json.load(open(MATERIALS_SRC))
    assert labels.shape == (len(base), len(materials["materials"])), \
        f"shape mismatch: labels {labels.shape} vs base {len(base)} x {len(materials['materials'])}"
    summary["n_grasps"] = len(base)
    summary["n_materials"] = len(materials["materials"])
    summary["n_records"] = int(labels.size)

    pose_df = None
    if "pose" in steps:
        pose_df = step_pose(base)
        pose_df.to_csv(os.path.join(OUT, "grasp_pose.csv"), index=False)
        summary["pose_rows"] = len(pose_df)

    folds = fold = decisive = None
    if "folds" in steps:
        folds, fold, decisive = step_folds(base, labels, materials,
                                           n_splits=args.n_splits, seed=args.seed)
        json.dump(folds, open(os.path.join(OUT, "folds.json"), "w"), indent=2)
        summary["decisive_fraction"] = folds["decisive_fraction"]

    if "package" in steps:
        # base + fold_kfold
        if fold is None:
            folds, fold, decisive = step_folds(base, labels, materials,
                                               n_splits=args.n_splits, seed=args.seed)
        base_out = base.copy()
        base_out["fold_kfold"] = fold
        base_out.to_csv(os.path.join(OUT, "base_grasps_sim.csv"), index=False)
        np.save(os.path.join(OUT, "sim_labels.npy"), labels)
        json.dump(materials, open(os.path.join(OUT, "materials.json"), "w"))
        # copy physics table
        pt = json.load(open(os.path.join(RESIM_SRC, "physics_table.json")))
        json.dump(pt, open(os.path.join(OUT, "physics_table.json"), "w"), indent=2)
        # grasp_features = pose joined to GEOM (A2/A3 view)
        if pose_df is None and os.path.exists(os.path.join(OUT, "grasp_pose.csv")):
            pose_df = pd.read_csv(os.path.join(OUT, "grasp_pose.csv"))
        if pose_df is not None:
            geom = base[["mesh_hash", "scale", "grasp_index"] + GEOM_COLS]
            gf = pose_df.merge(geom, on=["mesh_hash", "scale", "grasp_index"], how="left")
            gf.to_csv(os.path.join(OUT, "grasp_features.csv"), index=False)
            summary["grasp_features_cols"] = list(gf.columns)
        print("[package] wrote base_grasps_sim.csv, sim_labels.npy, materials.json, "
              "physics_table.json, grasp_features.csv")

    if "dict" in steps:
        with open(os.path.join(OUT, "data_dictionary.md"), "w") as fp:
            fp.write(DATA_DICT)
        print("[dict] wrote data_dictionary.md")

    if "longform" in steps:
        if fold is None or decisive is None:
            folds, fold, decisive = step_folds(base, labels, materials,
                                               n_splits=args.n_splits, seed=args.seed)
        n = step_longform(base, labels, materials, fold, decisive,
                          all_rows=args.all_rows,
                          out_csv=os.path.join(OUT, "manifest_folds.csv"))
        summary["longform_rows"] = n
        summary["longform_all_rows"] = bool(args.all_rows)

    summary["elapsed_s"] = round(time.time() - t0, 1)
    json.dump(summary, open(os.path.join(OUT, "build_summary.json"), "w"), indent=2)
    print(f"\n[done] {summary} in {summary['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
