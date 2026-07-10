"""Via D spike — CALIBRATION SWEEP: does the PyBullet re-sim discriminate like ACRONYM?

The shake magnitude/force are unpublished, so we sweep them. The decisive
fidelity metric is NOT global agreement (which just depends on hitting ACRONYM's
~50% positive rate) but DISCRIMINATION:

    discr = P(sim holds | ACRONYM=1) - P(sim holds | ACRONYM=0)

discr >> 0 means: at ANY threshold, the sim ranks good grasps above bad ones the
way ACRONYM does -> real per-grasp fidelity -> re-sim is worth scaling.
discr ~ 0 means: the sim's verdict is uncorrelated with ACRONYM -> PyBullet !=
FleX here -> re-sim will NOT faithfully reproduce ACRONYM (no-go for "match", even
if it could be a valid independent benchmark).

Usage:
    python -m src.experiments.resim_calibrate --n-objects 8 --grasps-per-object 10
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import pybullet as p  # noqa: E402

from src.data import hdf5_loader as loader  # noqa: E402
from src.experiments import resim_spike as rs  # noqa: E402


def build_calib_set(n_objects, grasps_per_object, seed, object_filter=None):
    """Pick objects + balanced grasps; return list of dicts with ACRONYM labels."""
    rng = np.random.default_rng(seed)
    files = [f for f in os.listdir(rs.GRASPS_DIR) if f.endswith(".h5")]
    if object_filter:
        files = [f for f in files if object_filter.lower() in f.lower()]
    files.sort()
    files = list(rng.permutation(files))
    calib = []
    for fname in files:
        if len({c['mesh'] for c in calib}) >= n_objects:
            break
        path = os.path.join(rs.GRASPS_DIR, fname)
        try:
            rec = loader.load_grasp_file(path)
        except Exception:
            continue
        mh = rec.mesh_hash
        if not os.path.isfile(os.path.join(rs.OBJ_DIR, mh + ".obj")):
            continue
        if rs._vhacd_obj(mh) is None:        # ensure decomposable
            continue
        scale = float(rec.object_meta.get("scale"))
        mass = float(rec.object_meta.get("mass"))
        labels = rec.success
        pos = np.where(labels == 1)[0]
        neg = np.where(labels == 0)[0]
        k = grasps_per_object // 2
        if len(pos) < 2 or len(neg) < 2:
            continue
        sel = np.concatenate([
            rng.choice(pos, min(k, len(pos)), replace=False),
            rng.choice(neg, min(k, len(neg)), replace=False)]).astype(int)
        for gi in sel:
            calib.append({"mesh": mh, "scale": scale, "mass": mass,
                          "T": rec.transforms[int(gi)], "acr": int(labels[int(gi)]),
                          "cat": rec.category})
    return calib


def evaluate(calib, shake_lin, shake_ang, shake_cycles, force):
    """Run all calib grasps at one parameter setting; return metrics."""
    sims, acrs = [], []
    for c in calib:
        res = rs.execute_grasp(c["mesh"], c["scale"], c["T"], mass=c["mass"],
                               friction=1.0, shake_lin=shake_lin, shake_ang=shake_ang,
                               shake_cycles=shake_cycles, grip_force=force)
        s = res.get("success")
        if s is None:
            continue
        sims.append(int(s))
        acrs.append(c["acr"])
    sims, acrs = np.array(sims), np.array(acrs)
    if len(sims) == 0:
        return None
    hold_pos = sims[acrs == 1].mean() if (acrs == 1).any() else float("nan")
    hold_neg = sims[acrs == 0].mean() if (acrs == 0).any() else float("nan")
    return {
        "n": len(sims), "sim_pos": sims.mean(), "acr_pos": acrs.mean(),
        "hold_pos": hold_pos, "hold_neg": hold_neg,
        "discr": hold_pos - hold_neg,
        "agree": (sims == acrs).mean(),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-objects", type=int, default=8)
    ap.add_argument("--grasps-per-object", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--object", default=None)
    args = ap.parse_args(argv)

    p.connect(p.DIRECT)
    rs._GRIPPER_URDF = rs._gripper_urdf()

    print("[calib] building calibration set ...")
    calib = build_calib_set(args.n_objects, args.grasps_per_object, args.seed,
                            args.object)
    nobj = len({c['mesh'] for c in calib})
    acr_pos = np.mean([c['acr'] for c in calib]) if calib else float('nan')
    print(f"[calib] {len(calib)} grasps over {nobj} objects | "
          f"ACRONYM positive rate={acr_pos:.2f}")

    # grid: (shake_lin, shake_ang, shake_cycles, force) -- isolate phases + ramp
    grid = [("no-shake", 0.0, 0.0, 0, None)]
    for lin in (0.01, 0.03, 0.06, 0.12):          # linear-only ramp
        grid.append((f"lin{lin}_only", lin, 0.0, 4, None))
    for ang in (0.2, 0.5, 1.0, 1.5):              # angular-only ramp
        grid.append((f"ang{ang}_only", 0.0, ang, 4, None))
    for lin, ang in ((0.02, 0.3), (0.04, 0.6), (0.08, 1.0)):  # combined ramp
        grid.append((f"lin{lin}_ang{ang}", lin, ang, 4, None))
    grid.append(("combo_force40", 0.04, 0.6, 4, 40.0))  # firmer grip variant

    print(f"\n[calib] sweeping {len(grid)} settings over {len(calib)} grasps "
          f"(~{len(grid)*len(calib)} sims)\n")
    print(f"{'setting':16s} {'simpos':>7s} {'hold|1':>7s} {'hold|0':>7s} "
          f"{'DISCR':>7s} {'agree':>7s}")
    t0 = time.time()
    rows = []
    for name, lin, ang, cyc, force in grid:
        m = evaluate(calib, lin, ang, cyc, force)
        if m is None:
            print(f"{name:16s}  (all sims failed to load)")
            continue
        rows.append((name, m))
        print(f"{name:16s} {m['sim_pos']:7.2f} {m['hold_pos']:7.2f} "
              f"{m['hold_neg']:7.2f} {m['discr']:+7.2f} {m['agree']:7.2f}")
    dt = time.time() - t0

    print(f"\n[calib] wall={dt:.0f}s")
    if rows:
        best = max(rows, key=lambda r: (r[1]['discr'] if np.isfinite(r[1]['discr']) else -9))
        print(f"\n  BEST discrimination: '{best[0]}'  "
              f"discr={best[1]['discr']:+.2f}  "
              f"(hold|ACR=1 {best[1]['hold_pos']:.2f} vs hold|ACR=0 {best[1]['hold_neg']:.2f})")
        d = best[1]['discr']
        if d > 0.25:
            print("  -> GO signal: the sim ranks grasps like ACRONYM (real fidelity).")
        elif d > 0.10:
            print("  -> WEAK signal: some fidelity, needs more tuning to be convincing.")
        else:
            print("  -> NO-GO for matching ACRONYM: sim verdict ~ uncorrelated with FleX.")
    p.disconnect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
