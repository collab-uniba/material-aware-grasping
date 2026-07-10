"""Merge le build di simulazione disponibili in UN dataset combinato per la WFN.

Unisce (quelle che esistono):
  cache/resim_sim2gpu_A   (1500 oggetti nuovi, GPU0)
  cache/resim_sim2gpu_B   (1500 oggetti nuovi, GPU1)
  cache/resim_pose_big    (665 oggetti gia' usati, dato pose-scaled)
-> cache/resim_combined/{base_grasps_sim.csv, sim_labels.npy, physics_table.json}

Sicurezze:
- check che i materiali siano lo STESSO insieme (riordina le colonne label se l'ordine differisce);
- concat base + vstack label allineati;
- DEDUP su (mesh_hash, scale, grasp_index) -> tiene la prima occorrenza (oggetti che
  capitano in piu' build non gonfiano il dataset).

Uso:  PYTHONPATH=. .venv/bin/python scripts/merge_combined.py
"""
from __future__ import annotations
import json
import os
import shutil
import sys

import glob

import numpy as np
import pandas as pd

# tutti gli shard sim2gpu (_A/_B/_C/_D/...) + i 665 pose-scaled
SRCS = sorted(glob.glob("cache/resim_sim2gpu_*")) + ["cache/resim_pose_big"]
OUT = "cache/resim_combined"


def main() -> int:
    avail = [d for d in SRCS if os.path.isfile(os.path.join(d, "sim_labels.npy"))
             and os.path.isfile(os.path.join(d, "base_grasps_sim.csv"))]
    if not avail:
        print("[merge] NESSUNA build disponibile -> stop")
        return 1
    print(f"[merge] build trovate: {avail}")

    mats_ref = None
    ref_dir = None
    bases, labs = [], []
    for d in avail:
        pt = json.load(open(os.path.join(d, "physics_table.json")))
        mats = list(pt["materials"])
        if mats_ref is None:
            mats_ref, ref_dir = mats, d
        b = pd.read_csv(os.path.join(d, "base_grasps_sim.csv"))
        l = np.load(os.path.join(d, "sim_labels.npy"))
        if l.shape[0] != len(b):
            print(f"[merge] SKIP {d}: labels {l.shape[0]} != base {len(b)}")
            continue
        if mats != mats_ref:
            if set(mats) == set(mats_ref):
                idx = [mats.index(m) for m in mats_ref]   # riordina colonne all'ordine di riferimento
                l = l[:, idx]
                print(f"[merge] {d}: riordinate {len(mats)} colonne materiali all'ordine di {ref_dir}")
            else:
                print(f"[merge] ABORT: insieme materiali diverso in {d}\n  {sorted(mats)}\n  vs {sorted(mats_ref)}")
                return 2
        b["mesh_hash"] = b["mesh_hash"].astype(str)
        bases.append(b)
        labs.append(l)
        print(f"[merge]   {d}: {len(b):,} prese, {b['mesh_hash'].nunique()} oggetti")

    base = pd.concat(bases, ignore_index=True)
    lab = np.vstack(labs)
    assert lab.shape[0] == len(base)

    # DEDUP sulla chiave presa: tiene la prima occorrenza, allinea le label
    key = (base["mesh_hash"].astype(str) + "|" + base["scale"].astype(str)
           + "|" + base["grasp_index"].astype(str))
    keep = ~key.duplicated().values
    n_dup = int((~keep).sum())
    base = base[keep].reset_index(drop=True)
    lab = lab[keep]
    assert lab.shape[0] == len(base)

    os.makedirs(OUT, exist_ok=True)
    base.to_csv(os.path.join(OUT, "base_grasps_sim.csv"), index=False)
    np.save(os.path.join(OUT, "sim_labels.npy"), lab)
    shutil.copy(os.path.join(ref_dir, "physics_table.json"), os.path.join(OUT, "physics_table.json"))

    dec = ((lab.min(1) == 0) & (lab.max(1) == 1))
    print(f"[merge] COMBINATO -> {OUT}/")
    print(f"[merge]   {len(base):,} prese, {base['mesh_hash'].nunique()} oggetti, "
          f"{lab.shape[1]} materiali | dedup tolti {n_dup:,} | "
          f"decisive {dec.mean():.3f} ({int(dec.sum()):,}) | pos {lab.mean():.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
