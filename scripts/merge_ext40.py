"""Merge the existing 19-material labels + the newly-simulated 21 synth labels into
the 40-material extended dataset. Reuses cache/resim_v2_mjx_full (same recalibrated
config: grip 11, A_MU 2.0, e/H, shake 0.05) for the first 19 columns and
cache/resim_v2_mjx_synth21 for the last 21, aligned per (mesh_hash, grasp_index),
in the column order of materials_extended.json. -> cache/resim_v2_mjx_ext/

  PYTHONPATH=. .venv/bin/python scripts/merge_ext40.py
"""
import os, sys, json, argparse
import numpy as np, pandas as pd


def load(d):
    b = pd.read_csv(f"{d}/base_grasps_sim.csv")
    L = np.load(f"{d}/sim_labels.npy")
    m = json.load(open(f"{d}/physics_table.json"))
    assert len(b) == L.shape[0], f"{d}: base {len(b)} != labels {L.shape[0]}"
    return b, L, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig19", default="cache/resim_v2_mjx_full")
    ap.add_argument("--synth21", default="cache/resim_v2_mjx_synth21")
    ap.add_argument("--ext-table", default="cache/counterfactual/materials_extended.json")
    ap.add_argument("--out", default="cache/resim_v2_mjx_ext")
    a = ap.parse_args()

    b19, L19, m19 = load(a.orig19)
    b21, L21, m21 = load(a.synth21)
    ext = json.load(open(a.ext_table))
    mats40 = list(ext["materials"]); M = len(mats40)
    assert M == 40, f"ext table has {M} materials, expected 40"
    assert L19.shape[1] == 19 and L21.shape[1] == 21, (L19.shape, L21.shape)
    # column order must be [orig19 | synth21] to match the extended table
    assert mats40[:19] == m19["materials"], "ext[:19] != orig19 build materials"
    assert mats40[19:] == m21["materials"], "ext[19:] != synth21 build materials"

    key19 = {(r.mesh_hash, int(r.grasp_index)): i for i, r in enumerate(b19.itertuples())}
    rows, lab, miss = [], [], 0
    for i, r in enumerate(b21.itertuples()):
        j = key19.get((r.mesh_hash, int(r.grasp_index)))
        if j is None:
            miss += 1; continue
        lab.append(np.concatenate([L19[j], L21[i]]))
        rows.append(i)
    print(f"synth21 rows {len(b21)} | matched to orig19 {len(rows)} | missing {miss}")
    if not rows:
        raise SystemExit("no rows matched — check grasp alignment")
    labels = np.asarray(lab, dtype=np.int64)
    base = b21.iloc[rows].reset_index(drop=True)
    assert labels.shape == (len(base), 40), labels.shape

    os.makedirs(a.out, exist_ok=True)
    base.to_csv(f"{a.out}/base_grasps_sim.csv", index=False)
    np.save(f"{a.out}/sim_labels.npy", labels)
    meta = dict(ext)
    meta.update(engine="mujoco_warp", grip_force=m21.get("grip_force"),
                shake_ang=m21.get("shake_ang"), shake_lin=m21.get("shake_lin"),
                shake_cycles=m21.get("shake_cycles"), timestep=m21.get("timestep"),
                condim=m21.get("condim"), impact_g=0.0, a_mu=2.0,
                n_grasps=int(len(base)), pos_rate=float(labels.mean()),
                decisive_fraction=float(((labels.min(1) == 0) & (labels.max(1) == 1)).mean()),
                per_material_pos={mats40[i]: float(labels[:, i].mean()) for i in range(M)},
                source_orig19=a.orig19, source_synth21=a.synth21)
    json.dump(meta, open(f"{a.out}/physics_table.json", "w"), indent=2)
    print(f"-> {a.out}  labels {labels.shape}  pos {labels.mean():.3f}  "
          f"decisive {meta['decisive_fraction']:.3f}")
    print("verify: len(base)==rows", len(base) == labels.shape[0], "| 40 cols", labels.shape[1] == 40)


if __name__ == "__main__":
    main()
