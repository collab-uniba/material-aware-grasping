"""Compare two re-sim datasets (CPU PyBullet vs GPU MJX-Warp) on the SAME grasps.

Two simulators with DIFFERENT contact models will NOT agree per-grasp 100% (and
shouldn't). What must hold for the GPU dataset to be trustworthy:
  (1) per-material hold-rate TRENDS are coherent (high correlation),
  (2) decisive fraction is comparable,
  (3) downstream ML verdict is the SAME (run run_candidateC --sim-labels on each
      and compare MATERIAL-HELPS and EMBEDDING-vs-RAW — done separately).

This script reports (1)+(2) plus the raw per-grasp agreement (a diagnostic, not a
pass/fail) on the grasps present in BOTH datasets (aligned by mesh_hash+grasp_index).

Usage:
  python -m src.experiments.resim_compare --cpu cache/resim_v2 --gpu cache/resim_v2_mjx
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd


def _load(d):
    base = pd.read_csv(os.path.join(d, "base_grasps_sim.csv")).reset_index(drop=True)
    lab = np.load(os.path.join(d, "sim_labels.npy"))
    meta = json.load(open(os.path.join(d, "physics_table.json")))
    base["_row"] = np.arange(len(base))
    return base, lab, meta["materials"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", default="cache/resim_v2")
    ap.add_argument("--gpu", default="cache/resim_v2_mjx")
    args = ap.parse_args(argv)

    bc, Lc, matc = _load(args.cpu)
    bg, Lg, matg = _load(args.gpu)
    print(f"[cmp] CPU: {len(bc)} grasps, {len(matc)} materials | GPU: {len(bg)} grasps, {len(matg)} materials")

    # align materials (column order) -> use CPU order, reindex GPU columns
    if matc != matg:
        idx = [matg.index(m) for m in matc if m in matg]
        common_mats = [m for m in matc if m in matg]
        Lg = Lg[:, idx]
        Lc = Lc[:, [matc.index(m) for m in common_mats]]
        mats = common_mats
        print(f"[cmp] material sets differ; comparing {len(mats)} common materials")
    else:
        mats = matc

    # align grasps on (mesh_hash, grasp_index)
    key = ["mesh_hash", "grasp_index"]
    m = bc.merge(bg, on=key, suffixes=("_c", "_g"))
    if len(m) == 0:
        raise SystemExit("[cmp] NO common grasps — did the GPU sim use grasp_list.csv (same mesh_hash+grasp_index)?")
    rc = m["_row_c"].to_numpy(); rg = m["_row_g"].to_numpy()
    Ac = Lc[rc]; Ag = Lg[rg]          # (N, M) aligned
    print(f"[cmp] {len(m)} grasps in BOTH ({m['mesh_hash'].nunique()} objects)")

    # (1) per-grasp/per-cell agreement (diagnostic)
    agree = float((Ac == Ag).mean())
    pos_c, pos_g = float(Ac.mean()), float(Ag.mean())
    # Cohen's kappa over all cells
    po = agree
    pe = pos_c * pos_g + (1 - pos_c) * (1 - pos_g)
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    print(f"\n[1] per-cell agreement = {agree:.3f}  (CPU pos {pos_c:.3f}, GPU pos {pos_g:.3f}, kappa {kappa:.3f})")

    # (2) per-material hold-rate trend
    hc = Ac.mean(0); hg = Ag.mean(0)
    r = float(np.corrcoef(hc, hg)[0, 1])
    sp = pd.Series(hc).corr(pd.Series(hg), method="spearman")
    print(f"\n[2] per-material hold-rate (CPU vs GPU), Pearson r={r:.3f}, Spearman={sp:.3f}")
    print(f"    {'material':12s} {'CPU':>6s} {'GPU':>6s} {'agree':>7s}")
    for i, mat in enumerate(mats):
        a = float((Ac[:, i] == Ag[:, i]).mean())
        print(f"    {mat:12s} {hc[i]:6.2f} {hg[i]:6.2f} {a:7.2f}")

    # (3) decisive fraction
    dec_c = float(((Ac.min(1) == 0) & (Ac.max(1) == 1)).mean())
    dec_g = float(((Ag.min(1) == 0) & (Ag.max(1) == 1)).mean())
    print(f"\n[3] decisive fraction: CPU {dec_c:.3f} | GPU {dec_g:.3f}")

    print("\n[verdict] trust the GPU sim for the full run iff: per-material Pearson r is HIGH "
          "(>~0.8), decisive fractions comparable, AND the downstream gate (run_candidateC) "
          "gives the SAME material-causal + embedding-vs-raw conclusion on both.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
