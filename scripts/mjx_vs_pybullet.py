"""§6 gate: compare MJX-Warp vs PyBullet per-material hold TRENDS on the SAME
grasps. They need not match 1:1 (different engines) but the per-material trends
(density down, friction up) must be coherent. Read-only on cached data."""
import os, sys, time
os.environ.setdefault("MUJOCO_GL", "disable"); os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
sys.path.insert(0, os.path.abspath("."))
from src.experiments import resim_v2_mjx as RX
from src.data import hdf5_loader as loader
import warp as wp, mujoco
wp.init()

N_OBJ = 6
N_GR = 6
GRIP = 16.0
objs = RX.contact_objects(N_OBJ, N_GR, seed=1)
P = RX.material_table(); mats, raw = P["materials"], P["raw"]
M = len(mats)
print(f"comparison: {len(objs)} objects x {N_GR} grasps x {M} materials, grip={GRIP}N")

# ---------- MJX ----------
cfg = RX.RolloutCfg()   # calibrated defaults
mjx_holds = []   # rows aligned to (obj,grasp) ; cols = materials
t0 = time.time()
for mh, scale, V, parts, items in objs:
    Pn = len(items)
    Tg = np.stack([it[1] for it in items])
    T = np.repeat(Tg, M, axis=0)
    rho = np.tile(raw[:, 0], Pn); mu = np.tile(raw[:, 1], Pn)
    mass = np.clip(rho * V, 0.005, 5.0); grip = np.full(T.shape[0], GRIP)
    mjm = mujoco.MjModel.from_xml_string(RX.build_xml(parts, scale, timestep=cfg.timestep))
    r = RX.simulate(mjm, T, mass, mu, grip, cfg)
    mjx_holds.append(r["success"].reshape(Pn, M).astype(int))
mjx_holds = np.concatenate(mjx_holds, 0)
print(f"MJX done {time.time()-t0:.0f}s  rows={len(mjx_holds)} hold={mjx_holds.mean():.3f}")

# ---------- PyBullet ----------
import pybullet as p
from src.experiments import resim_v2 as RC
from src.experiments import resim_spike as RS
p.connect(p.DIRECT)
RC._GRIPPER_URDF = RS._gripper_urdf()
pb_holds = []
t0 = time.time()
for mh, scale, V, parts, items in objs:
    for gi, T, _ in items:
        row = []
        for (rho, mu, e, H) in [tuple(float(x) for x in raw[i]) for i in range(M)]:
            mass = float(np.clip(rho * V, 0.005, 5.0))
            res = RC.execute_grasp_gravity(mh, scale, T, mass, mu, restitution=e,
                                           grip_force=GRIP, shake_lin=0.01, shake_ang=0.25)
            s = res.get("success")
            row.append(0 if s is None else int(s))
        pb_holds.append(row)
pb_holds = np.array(pb_holds, int)
p.disconnect()
print(f"PyBullet done {time.time()-t0:.0f}s  rows={len(pb_holds)} hold={pb_holds.mean():.3f}")

# ---------- compare per-material trends ----------
mjx_pm = mjx_holds.mean(0); pb_pm = pb_holds.mean(0)
from scipy.stats import spearmanr
rho_arr = raw[:, 0]; mu_arr = raw[:, 1]
print(f"\n{'material':>10} {'rho':>6} {'mu':>4} {'MJX':>5} {'PyB':>5}")
order = np.argsort(rho_arr)
for i in order:
    print(f"{mats[i]:>10} {rho_arr[i]:>6.0f} {mu_arr[i]:>4.2f} {mjx_pm[i]:>5.2f} {pb_pm[i]:>5.2f}")

sp = spearmanr(mjx_pm, pb_pm).correlation
# density trend: corr(hold, rho) should be NEGATIVE for both
d_mjx = spearmanr(mjx_pm, rho_arr).correlation
d_pb = spearmanr(pb_pm, rho_arr).correlation
f_mjx = spearmanr(mjx_pm, mu_arr).correlation
f_pb = spearmanr(pb_pm, mu_arr).correlation
# per-row agreement
agree = (mjx_holds == pb_holds).mean()
print(f"\nper-material hold Spearman(MJX, PyBullet) = {sp:+.2f}")
print(f"density trend  Spearman(hold, rho):  MJX={d_mjx:+.2f}  PyBullet={d_pb:+.2f}  (want both <0)")
print(f"friction trend Spearman(hold, mu):   MJX={f_mjx:+.2f}  PyBullet={f_pb:+.2f}  (want both >0)")
print(f"per-grasp verdict agreement = {agree:.2f} (should NOT be 1.0; trends matter)")
