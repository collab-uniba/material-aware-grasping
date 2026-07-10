"""Does the re-sim RESPOND to material at all? (mass -> inertia -> drop during shake)

Separate question from fidelity-vs-ACRONYM: we hold the grasps + shake fixed and
only scale the object DENSITY (=> mass). If heavier objects drop more during the
shake, the sim IS material-causal (the IDEA works), even if it doesn't match
ACRONYM. Gravity is OFF, so mass only matters via shake inertia.
"""
from __future__ import annotations
import os, sys
import numpy as np

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import pybullet as p
from src.experiments import resim_spike as rs
from src.experiments.resim_calibrate import build_calib_set

p.connect(p.DIRECT)
rs._GRIPPER_URDF = rs._gripper_urdf()

calib = build_calib_set(n_objects=8, grasps_per_object=10, seed=1)
print(f"[mat] {len(calib)} grasps over {len({c['mesh'] for c in calib})} objects")

# mild shake so there is room to see the hold rate fall as mass rises
SHAKE_LIN, SHAKE_ANG, CYC = 0.015, 0.3, 4
DENSITIES = [150, 300, 600, 1200, 2400]   # kg/m^3 (ACRONYM uses 150)

print(f"\n[mat] shake lin={SHAKE_LIN} ang={SHAKE_ANG}; varying DENSITY (mass) at fixed friction=1.0\n")
print(f"{'density':>8s} {'massx':>6s} {'hold_rate':>10s}")
base = {}
for dens in DENSITIES:
    held = tot = 0
    for c in calib:
        mass = c["mass"] * (dens / rs.ACRONYM_DENSITY)   # scale mass by density
        res = rs.execute_grasp(c["mesh"], c["scale"], c["T"], mass=mass,
                               friction=1.0, shake_lin=SHAKE_LIN,
                               shake_ang=SHAKE_ANG, shake_cycles=CYC)
        s = res.get("success")
        if s is None:
            continue
        tot += 1
        held += int(s)
    rate = held / tot if tot else float("nan")
    print(f"{dens:8d} {dens/150:6.1f} {rate:10.2f}")

# also: friction effect at fixed mass (slippery -> drops more)
print(f"\n[mat] varying FRICTION at fixed density=150\n")
print(f"{'friction':>8s} {'hold_rate':>10s}")
for mu in [0.2, 0.5, 1.0, 1.5]:
    held = tot = 0
    for c in calib:
        res = rs.execute_grasp(c["mesh"], c["scale"], c["T"], mass=c["mass"],
                               friction=mu, shake_lin=SHAKE_LIN,
                               shake_ang=SHAKE_ANG, shake_cycles=CYC)
        s = res.get("success")
        if s is None:
            continue
        tot += 1
        held += int(s)
    rate = held / tot if tot else float("nan")
    print(f"{mu:8.2f} {rate:10.2f}")

p.disconnect()
