"""Generate VHACD convex decompositions for contact-cache objects that have a
source mesh but no cached decomposition yet (so they become simulable by
resim_v2_mjx). Parallel on CPU (PyBullet p.vhacd, same params as resim_spike).
Writes cache/vhacd/<hash>_vhacd.obj. Safe to re-run (skips existing).

  PYTHONPATH=. .venv/bin/python scripts/gen_vhacd_missing.py --workers 16 --limit 0
"""
import os, sys, argparse, time
import multiprocessing as mp
sys.path.insert(0, os.path.abspath("."))

OBJ_DIR = "dataset/ShapeNetSem_dato/ShapeNetSem-backup/models-OBJ/models"
VHACD_DIR = "cache/vhacd"
CONTACT_CSV = "cache/contact_full/grasp_contact_full.csv"


def _one(mesh_hash):
    import pybullet as p
    src = os.path.join(OBJ_DIR, mesh_hash + ".obj")
    out = os.path.join(VHACD_DIR, mesh_hash + "_vhacd.obj")
    if os.path.isfile(out) or not os.path.isfile(src):
        return (mesh_hash, "skip")
    cid = p.connect(p.DIRECT)
    try:
        p.vhacd(src, out, out + ".log", resolution=50000, maxNumVerticesPerCH=64,
                concavity=0.0025)
        ok = os.path.isfile(out)
    except Exception as e:
        ok = False
    finally:
        p.disconnect(cid)
    return (mesh_hash, "ok" if ok else "FAIL")


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="0 = all missing")
    args = ap.parse_args()
    os.makedirs(VHACD_DIR, exist_ok=True)

    cc = pd.read_csv(CONTACT_CSV, usecols=["mesh_hash", "contact_found", "n_contacts"])
    cc = cc[(cc.contact_found == True) & (cc.n_contacts == 2)]  # noqa: E712
    objs = sorted(cc.mesh_hash.unique())
    have = set(f[:-len("_vhacd.obj")] for f in os.listdir(VHACD_DIR) if f.endswith("_vhacd.obj"))
    srcs = set(f[:-4] for f in os.listdir(OBJ_DIR) if f.endswith(".obj"))
    todo = [h for h in objs if h not in have and h in srcs]
    if args.limit:
        todo = todo[:args.limit]
    print(f"objects: {len(objs)} | already decomposed: {len(have & set(objs))} | to generate: {len(todo)}")
    if not todo:
        print("nothing to do."); return
    t0 = time.time(); done = 0; failed = 0
    with mp.Pool(args.workers) as pool:
        for i, (h, st) in enumerate(pool.imap_unordered(_one, todo)):
            done += 1
            if st == "FAIL":
                failed += 1
            if done % 50 == 0:
                print(f"  {done}/{len(todo)}  ({failed} fail)  {time.time()-t0:.0f}s", flush=True)
    print(f"done {done}, failed {failed}, {time.time()-t0:.0f}s. "
          f"VHACD files now: {len([f for f in os.listdir(VHACD_DIR) if f.endswith('_vhacd.obj')])}")


if __name__ == "__main__":
    main()
