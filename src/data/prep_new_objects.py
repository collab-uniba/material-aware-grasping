"""Object-scaling prep: pick N NEW objects (not already simulated), VHACD-decompose
them (parallel), and write a filtered ACRONYM manifest for the contact extractor.

CPU only (PyBullet p.vhacd + multiprocessing) — runs fine alongside a GPU training
job. After this, run build_contact_full on the manifest, then resim_v2_mjx build
--contact-csv to simulate the new objects' material-causal labels.

Usage:
  PYTHONPATH=. .venv/bin/python -m src.data.prep_new_objects --n 2000 \
    --exclude cache/resim_pose_big/base_grasps_sim.csv \
    --out-manifest cache/_obj2000/man.csv --workers 16
"""
from __future__ import annotations

import argparse
import glob
import os
import time
from multiprocessing import Pool

import pandas as pd

OBJ_DIR = "dataset/ShapeNetSem_dato/ShapeNetSem-backup/models-OBJ/models"
GRASP_DIR = "dataset/ShapeNetSem_dato/grasps"
VHACD_DIR = "cache/vhacd"


def _vhacd_one(h: str):
    """VHACD one mesh -> cache/vhacd/<h>_vhacd.obj. Idempotent. CPU ~0.1-0.5s."""
    import pybullet as p
    out = os.path.join(VHACD_DIR, h + "_vhacd.obj")
    if os.path.isfile(out):
        return (h, True)
    src = os.path.join(OBJ_DIR, h + ".obj")
    if not os.path.isfile(src):
        return (h, False)
    try:
        p.vhacd(src, out, out + ".log", resolution=50000,
                maxNumVerticesPerCH=64, concavity=0.0025)
    except Exception:
        return (h, False)
    return (h, os.path.isfile(out))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000, help="how many NEW objects")
    ap.add_argument("--exclude", default="cache/resim_pose_big/base_grasps_sim.csv",
                    help="base csv of objects ALREADY simulated (to exclude)")
    ap.add_argument("--manifest", default="data/processed/dataprep_full/manifest_folds.csv")
    ap.add_argument("--out-manifest", default="cache/_obj2000/man.csv")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args(argv)

    os.makedirs(VHACD_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(args.out_manifest), exist_ok=True)

    ours = set(pd.read_csv(args.exclude, usecols=["mesh_hash"])["mesh_hash"].astype(str).unique())
    h5 = set(os.path.basename(f).rsplit("_", 2)[1] for f in glob.glob(os.path.join(GRASP_DIR, "*.h5")))

    man = pd.read_csv(args.manifest, usecols=["mesh_hash", "scale", "grasp_index"])
    man["mesh_hash"] = man["mesh_hash"].astype(str)
    # candidate NEW objects: in the grasp manifest, have an .h5 + .obj, not ours
    cand = [h for h in man["mesh_hash"].unique()
            if h in h5 and h not in ours and os.path.isfile(os.path.join(OBJ_DIR, h + ".obj"))]
    sel = cand[:args.n]
    print(f"[prep] candidates={len(cand)}  selected NEW={len(sel)}", flush=True)

    t0 = time.time()
    with Pool(args.workers) as pool:
        res = pool.map(_vhacd_one, sel, chunksize=4)
    ok = [h for h, s in res if s]
    print(f"[prep] VHACD: {len(ok)}/{len(sel)} ok in {time.time()-t0:.0f}s "
          f"({(time.time()-t0)/max(1,len(sel)):.2f}s/obj)", flush=True)

    sub = man[man["mesh_hash"].isin(set(ok))].drop_duplicates(
        ["mesh_hash", "scale", "grasp_index"])
    sub.to_csv(args.out_manifest, index=False)
    print(f"[prep] manifest: {len(sub):,} grasps, {sub['mesh_hash'].nunique()} objects "
          f"-> {args.out_manifest}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
