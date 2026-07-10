"""Compute CONTACT features for ALL objects in dataprep_full (capped grasps/object).

For the contact-centric A3 (Leva CONTATTO, +0.046 AUROC validated on a subset),
we need the 8 contact features over a REPRESENTATIVE slice of the whole dataset:
every object, capped at --cap grasps each (keeps it representative + tractable).
Reuses features.contact_features (Möller-Trumbore raycaster) with an lru_cache on
the .obj parser so each mesh is parsed once.

Output: <out>/grasp_contact_full.csv keyed by (mesh_hash, scale, grasp_index) with
the original label/fold/material columns, ready to MERGE into A3's tabular branch.

Usage:
    python -m src.experiments.build_contact_full --cap 80 --out cache/contact_full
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

DEFAULT_MANIFEST = "data/processed/dataprep_full/manifest_folds.csv"
DEFAULT_GRASPS = "dataset/ShapeNetSem_dato/grasps"
DEFAULT_OBJ_DIR = "dataset/ShapeNetSem_dato/ShapeNetSem-backup/models-OBJ/models"
KEEP_CONTACT = ["contact_found", "n_contacts", "grasp_width_mesh", "width_slack",
                "antipodal_left", "antipodal_right", "antipodal_min",
                "normal_disagreement", "moment_arm"]


def _index_grasp_files(grasps_dir):
    index = {}
    for fp in loader.iter_grasp_files(grasps_dir):
        try:
            mh = loader.mesh_hash_from_filename(fp)
            sc = float(loader.scale_from_filename(fp))
        except Exception:
            continue
        index.setdefault(mh, []).append((sc, fp))
    return index


def _pick(index, mh, scale):
    e = index.get(mh)
    if not e:
        return None
    try:
        t = float(scale)
    except Exception:
        return e[0][1]
    return min(e, key=lambda x: abs(x[0] - t))[1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--grasps-dir", default=DEFAULT_GRASPS)
    ap.add_argument("--obj-dir", default=DEFAULT_OBJ_DIR)
    ap.add_argument("--out", default="cache/contact_full")
    ap.add_argument("--cap", type=int, default=80, help="max grasps per object")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    features._parse_obj_vertices_faces = functools.lru_cache(maxsize=4)(
        features._parse_obj_vertices_faces)

    man = pd.read_csv(args.manifest)
    keep_cols = [c for c in ["mesh_hash", "scale", "grasp_index", "label", "fold",
                             "argmax_material", "rho_bar", "mu_bar", "category"]
                 if c in man.columns]
    man = man[keep_cols]
    objs = man.drop_duplicates(["mesh_hash", "scale"])[["mesh_hash", "scale"]]
    print(f"[full] objects={len(objs)}  total grasps in manifest={len(man):,}  "
          f"cap={args.cap}/obj")

    file_index = _index_grasp_files(args.grasps_dir)
    rows = []
    t0 = time.time()
    n = len(objs)
    miss_file = miss_mesh = load_err = 0
    for oi, (_, o) in enumerate(objs.iterrows()):
        mh, scale = o["mesh_hash"], o["scale"]
        fpath = _pick(file_index, mh, scale)
        if fpath is None:
            miss_file += 1
            continue
        mesh_path = os.path.join(args.obj_dir, mh + ".obj")
        if not os.path.isfile(mesh_path):
            miss_mesh += 1
            continue
        try:
            rec = loader.load_grasp_file(fpath)
        except Exception:
            load_err += 1
            continue
        com = rec.object_meta.get("com", None)
        try:
            obj_scale = float(rec.object_meta.get("scale"))
        except (TypeError, ValueError):
            obj_scale = None
        gw = float(rec.gripper_width)
        T = rec.transforms
        n_tf = int(T.shape[0]) if T is not None else 0

        sub = man[(man["mesh_hash"] == mh) & (man["scale"] == scale)]
        gidx = sub["grasp_index"].to_numpy()
        gidx = gidx[(gidx >= 0) & (gidx < n_tf)]
        if len(gidx) > args.cap:
            gidx = rng.choice(gidx, size=args.cap, replace=False)
        meta = sub.set_index("grasp_index")

        for gi in gidx:
            gi = int(gi)
            cf = features.contact_features(transform=T[gi], gripper_width=gw,
                                           mesh_path=mesh_path, com=com,
                                           object_scale=obj_scale)
            row = {"mesh_hash": mh, "scale": scale, "grasp_index": gi}
            try:
                mrow = meta.loc[gi]
                for c in ["label", "fold", "argmax_material", "rho_bar", "mu_bar",
                          "category"]:
                    if c in meta.columns:
                        row[c] = mrow[c]
            except Exception:
                pass
            for k in KEEP_CONTACT:
                row[k] = cf.get(k, np.nan)
            rows.append(row)

        if (oi + 1) % 500 == 0 or (oi + 1) == n:
            dt = time.time() - t0
            rate = len(rows) / dt if dt else 0
            eta = (n - (oi + 1)) / ((oi + 1) / dt) if dt else 0
            print(f"[full] {oi+1}/{n} obj | {len(rows):,} grasps | {dt:.0f}s | "
                  f"{rate:.0f} g/s | ETA {eta:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    out_csv = os.path.join(args.out, "grasp_contact_full.csv")
    df.to_csv(out_csv, index=False)
    hit = df["contact_found"].mean() if "contact_found" in df and len(df) else 0.0
    print(f"\n[full] DONE: {len(df):,} grasps | contact_found={hit:.1%} | "
          f"miss_file={miss_file} miss_mesh={miss_mesh} load_err={load_err}")
    print(f"[full] wrote -> {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
