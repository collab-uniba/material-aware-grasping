"""Build a MATERIAL-STRATIFIED contact-feature table for the Via B experiment.

Why: cache/contact_val happened to be dominated by Wood+Fabric (only ~2 usable
materials), which is too thin for a cross-material (leave-one-material-out) test
of the density-aware material channel. This script samples objects STRATIFIED by
argmax_material from the full manifest, computes the contact features
(antipodal_min etc.) with the EXACT same raycaster used in dataprep
(``features.contact_features``), and writes a compact grasp table carrying the
material/physics/fold columns Via B needs.

It is faithful to src/data/build_cache.py:
  * grasp transforms / gripper_width / com / object_scale come from
    hdf5_loader.load_grasp_file(...)
  * the .obj mesh is the verified ShapeNetSem models-OBJ path
  * object_scale is passed to contact_features (REQUIRED for the raycast to hit)

Speed: we wrap features._parse_obj_vertices_faces in an lru_cache so each object's
.obj is parsed once (not once per grasp), without changing the contact logic.

Usage:
    python -m src.experiments.build_contact_stratified \
        --per-material 25 --grasps-per-object 100 --out cache/contact_strat
"""
from __future__ import annotations

import argparse
import functools
import os
import sys
import time

import numpy as np
import pandas as pd

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from src.data import hdf5_loader as loader  # noqa: E402
from src.data import features  # noqa: E402

USABLE_DROP = {"Unknown"}  # materials with NaN physics -> cannot define mu threshold
DEFAULT_MANIFEST = "data/processed/dataprep_full/manifest_folds.csv"
DEFAULT_GRASPS = "dataset/ShapeNetSem_dato/grasps"
DEFAULT_OBJ_DIR = "dataset/ShapeNetSem_dato/ShapeNetSem-backup/models-OBJ/models"

KEEP_CONTACT = ["contact_found", "n_contacts", "grasp_width_mesh", "width_slack",
                "antipodal_left", "antipodal_right", "antipodal_min",
                "normal_disagreement", "moment_arm"]


def _index_grasp_files(grasps_dir):
    """mesh_hash -> [(scale, path), ...]."""
    index = {}
    for fp in loader.iter_grasp_files(grasps_dir):
        try:
            mh = loader.mesh_hash_from_filename(fp)
            sc = float(loader.scale_from_filename(fp))
        except Exception:
            continue
        index.setdefault(mh, []).append((sc, fp))
    return index


def _pick_file(index, mesh_hash, scale):
    entries = index.get(mesh_hash)
    if not entries:
        return None
    try:
        target = float(scale)
    except Exception:
        return entries[0][1]
    return min(entries, key=lambda e: abs(e[0] - target))[1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--grasps-dir", default=DEFAULT_GRASPS)
    ap.add_argument("--obj-dir", default=DEFAULT_OBJ_DIR)
    ap.add_argument("--out", default="cache/contact_strat")
    ap.add_argument("--per-material", type=int, default=25,
                    help="max objects sampled per argmax_material")
    ap.add_argument("--grasps-per-object", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)

    # Speed: parse each .obj once (read-only use inside contact_features).
    features._parse_obj_vertices_faces = functools.lru_cache(maxsize=4)(
        features._parse_obj_vertices_faces
    )

    man = pd.read_csv(args.manifest)
    man = man[~man["argmax_material"].isin(USABLE_DROP)]
    man = man[man["mu_bar"].notna() & man["rho_bar"].notna()].copy()
    print(f"[strat] usable manifest rows={len(man):,} "
          f"objects={man['mesh_hash'].nunique():,} "
          f"materials={man['argmax_material'].nunique()}")

    # --- stratified object selection ---------------------------------------
    objs = man.drop_duplicates(["mesh_hash", "scale"])[
        ["mesh_hash", "scale", "argmax_material", "rho_bar", "mu_bar", "fold",
         "category"]
    ].reset_index(drop=True)
    chosen = []
    for mat, grp in objs.groupby("argmax_material"):
        idx = rng.permutation(len(grp))[: args.per_material]
        chosen.append(grp.iloc[idx])
    chosen = pd.concat(chosen).reset_index(drop=True)
    print("[strat] selected objects per material:")
    print(chosen["argmax_material"].value_counts().to_string())
    print(f"[strat] total objects selected: {len(chosen)}")

    file_index = _index_grasp_files(args.grasps_dir)

    # --- per-object contact computation ------------------------------------
    rows = []
    t0 = time.time()
    n_obj = len(chosen)
    n_miss_file = n_miss_mesh = n_load_err = 0
    for oi, obj in chosen.iterrows():
        mh, scale = obj["mesh_hash"], obj["scale"]
        fpath = _pick_file(file_index, mh, scale)
        if fpath is None:
            n_miss_file += 1
            continue
        mesh_path = os.path.join(args.obj_dir, mh + ".obj")
        if not os.path.isfile(mesh_path):
            n_miss_mesh += 1
            continue
        try:
            rec = loader.load_grasp_file(fpath)
        except Exception:
            n_load_err += 1
            continue
        com = rec.object_meta.get("com", None)
        try:
            obj_scale = float(rec.object_meta.get("scale"))
        except (TypeError, ValueError):
            obj_scale = None
        gw = float(rec.gripper_width)
        T = rec.transforms
        n_tf = int(T.shape[0]) if T is not None else 0
        labels = rec.success  # ACRONYM material-blind label (kept for reference)

        # sample grasp indices for this object
        gidx = man[(man["mesh_hash"] == mh) & (man["scale"] == scale)][
            "grasp_index"].to_numpy()
        if len(gidx) == 0:
            gidx = np.arange(n_tf)
        gidx = gidx[(gidx >= 0) & (gidx < n_tf)]
        if len(gidx) > args.grasps_per_object:
            gidx = rng.choice(gidx, size=args.grasps_per_object, replace=False)

        for gi in gidx:
            gi = int(gi)
            cf = features.contact_features(
                transform=T[gi], gripper_width=gw, mesh_path=mesh_path,
                com=com, object_scale=obj_scale,
            )
            row = {
                "mesh_hash": mh, "scale": scale, "grasp_index": gi,
                "acronym_label": int(labels[gi]) if gi < len(labels) else -1,
                "argmax_material": obj["argmax_material"],
                "rho_bar": float(obj["rho_bar"]), "mu_bar": float(obj["mu_bar"]),
                "fold": int(obj["fold"]) if pd.notna(obj["fold"]) else -1,
                "category": obj["category"],
            }
            for k in KEEP_CONTACT:
                row[k] = cf.get(k, np.nan)
            rows.append(row)

        if (oi + 1) % 20 == 0 or (oi + 1) == n_obj:
            dt = time.time() - t0
            print(f"[strat] {oi + 1}/{n_obj} objects | {len(rows):,} grasps | "
                  f"{dt:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    out_csv = os.path.join(args.out, "grasp_contact_strat.csv")
    df.to_csv(out_csv, index=False)
    hit = df["contact_found"].mean() if "contact_found" in df and len(df) else 0.0
    print(f"\n[strat] DONE: {len(df):,} grasps, "
          f"contact_found={hit:.1%}, "
          f"missing_file={n_miss_file}, missing_mesh={n_miss_mesh}, "
          f"load_err={n_load_err}")
    print(f"[strat] materials in output: "
          f"{df['argmax_material'].nunique() if len(df) else 0}")
    if len(df):
        print(df.groupby("argmax_material").agg(
            grasps=("grasp_index", "count"),
            objs=("mesh_hash", "nunique"),
            mu=("mu_bar", "first"),
            anti_med=("antipodal_min", "median")).to_string())
    print(f"[strat] wrote -> {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
