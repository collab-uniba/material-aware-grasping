"""RIGOROUS fidelity test: at ACRONYM's STATIC params (density 150, friction 1.0),
does the PyBullet re-sim reproduce ACRONYM's grasp labels on a dignified sample?

Two metrics (among grasps the sim manages to grip):
  * binary:    held/dropped vs ACRONYM label -> discrimination + agreement
  * continuous (more powerful): object INSTABILITY during the shake (linear &
    angular displacement). If faithful, ACRONYM-FAILURES should be MORE unstable
    -> AUROC(instability -> predicts ACRONYM=fail) >> 0.5.

If fidelity holds -> green light to re-simulate with real materials. If not,
the sim is not a trustworthy stand-in for FleX.
"""
from __future__ import annotations
import os, sys
import numpy as np

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import pybullet as p
from sklearn.metrics import roc_auc_score
from src.experiments import resim_spike as rs
from src.experiments.resim_calibrate import build_calib_set

SHAKE_LIN, SHAKE_ANG, CYC = 0.02, 0.4, 4

p.connect(p.DIRECT)
rs._GRIPPER_URDF = rs._gripper_urdf()

calib = build_calib_set(n_objects=30, grasps_per_object=20, seed=7)
print(f"[fid] {len(calib)} grasps over {len({c['mesh'] for c in calib})} objects | "
      f"ACRONYM pos rate={np.mean([c['acr'] for c in calib]):.2f}")
print(f"[fid] shake lin={SHAKE_LIN} ang={SHAKE_ANG} cyc={CYC}; physics density=150 friction=1.0\n")

acr, sim_succ, gripped, lin_d, ang_d = [], [], [], [], []
for i, c in enumerate(calib):
    res = rs.execute_grasp(c["mesh"], c["scale"], c["T"], mass=c["mass"],
                           friction=1.0, shake_lin=SHAKE_LIN, shake_ang=SHAKE_ANG,
                           shake_cycles=CYC)
    if res.get("success") is None:
        continue
    acr.append(c["acr"])
    gripped.append(bool(res.get("gripped", False)))
    sim_succ.append(int(bool(res.get("success"))))
    lin_d.append(res.get("lin_disp", np.nan))
    ang_d.append(res.get("ang_disp", np.nan))
    if (i + 1) % 100 == 0:
        print(f"  ...{i+1}/{len(calib)}")

acr = np.array(acr); sim_succ = np.array(sim_succ); gripped = np.array(gripped)
lin_d = np.array(lin_d, float); ang_d = np.array(ang_d, float)

print(f"\n[fid] simulated={len(acr)}  grip-established={gripped.mean():.1%}")

# ---- binary fidelity (all grasps) ----
hold_pos = sim_succ[acr == 1].mean()
hold_neg = sim_succ[acr == 0].mean()
print("\n--- BINARY (held/dropped vs ACRONYM) ---")
print(f"  P(sim holds | ACRONYM=1) = {hold_pos:.3f}")
print(f"  P(sim holds | ACRONYM=0) = {hold_neg:.3f}")
print(f"  discrimination           = {hold_pos - hold_neg:+.3f}")
print(f"  agreement                = {(sim_succ == acr).mean():.3f}")

# ---- continuous fidelity (among grasps that gripped) ----
m = gripped & np.isfinite(lin_d) & np.isfinite(ang_d)
print(f"\n--- CONTINUOUS instability among gripped grasps (n={m.sum()}) ---")
fail = (acr[m] == 0).astype(int)           # 1 = ACRONYM failure (should be unstable)
if fail.sum() >= 3 and (fail == 0).sum() >= 3:
    for name, score in (("lin_disp", lin_d[m]), ("ang_disp", ang_d[m]),
                        ("lin+ang(z)", (lin_d[m] - lin_d[m].mean()) / (lin_d[m].std() + 1e-9)
                         + (ang_d[m] - ang_d[m].mean()) / (ang_d[m].std() + 1e-9))):
        try:
            auc = roc_auc_score(fail, score)
            print(f"  AUROC({name:10s} -> predicts ACRONYM failure) = {auc:.3f}")
        except ValueError:
            print(f"  AUROC({name}) undefined")
    print("  (0.5 = no fidelity, >0.6 = real signal, <0.5 = anti-correlated)")
else:
    print("  not enough class balance among gripped grasps for AUROC")

p.disconnect()
