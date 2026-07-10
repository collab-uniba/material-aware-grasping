"""Re-sim v2 — SELF-CONSISTENT, gravity-ON, material-causal grasp-HOLD simulation.

Unlike the Via-D spike (resim_spike.py, which tried to MATCH ACRONYM's gravity-off
FleX label and failed on fidelity), this builds a NEW benchmark whose label is the
emergent outcome of contact dynamics under REAL gravity and REAL per-material
properties. We do NOT calibrate to ACRONYM. The grasp POSES come from ACRONYM
(a reasonable grasp-proposal set); the LABEL is re-computed by PyBullet.

Why this is the right move (see docs/CAMBIO_APPROCCIO_MATERIALE.md):
  * NON-CIRCULAR: the hold label is the LCP contact solver integrating Coulomb
    friction, multi-contact, inertia and gravity over thousands of steps on the
    real decomposed geometry — NOT a closed-form f(rho,mu,e,H). Two materials with
    the same analytic margin can flip differently depending on contact geometry.
  * MATERIAL-CAUSAL: real mass = rho*V (gravity loads it), lateralFriction = mu,
    restitution = e. The SAME (object, pose) is simulated under every material
    (built-in counterfactual) -> the label flips with material by physics.

THE MAKE-OR-BREAK (measured): the spike used grip_force = 200*mass, which AUTO-
COMPENSATES weight so density does not matter (the heavier the object, the harder
it is squeezed). Here grip force is DECOUPLED from mass (a fixed clamp), so heavy
materials genuinely drop more -> density becomes causal. The `calibrate` mode
finds the clamp where BOTH friction and density move the hold rate.

Modes:
  python -m src.experiments.resim_v2 calibrate --n-objects 10 --grasps 12
  python -m src.experiments.resim_v2 build --n-objects 2000 --grasps 20 --workers 16
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import pybullet as p  # noqa: E402
import pybullet_data  # noqa: E402

from src.data import hdf5_loader as loader  # noqa: E402
from src.experiments.resim_spike import (  # noqa: E402  reuse the solid pieces
    _gripper_urdf, _rot_to_quat, _vhacd_obj, _axis_angle_quat,
    GRASPS_DIR, OBJ_DIR, ACRONYM_DENSITY, HALF_OPEN,
)

_GRIPPER_URDF = None
G = 9.81


def _load_object_grav(mesh_hash, scale, mass, friction, restitution=0.0,
                      contact_stiffness=None):
    """Create the graspable body (VHACD collision). Returns body id or None."""
    decomp = _vhacd_obj(mesh_hash)
    if decomp is None:
        return None
    try:
        col = p.createCollisionShape(p.GEOM_MESH, fileName=decomp, meshScale=[scale] * 3)
        vis = p.createVisualShape(p.GEOM_MESH, fileName=decomp, meshScale=[scale] * 3,
                                  rgbaColor=[0.7, 0.7, 0.9, 1])
        body = p.createMultiBody(baseMass=float(mass), baseCollisionShapeIndex=col,
                                 baseVisualShapeIndex=vis, basePosition=[0, 0, 0])
        kw = dict(lateralFriction=float(friction), spinningFriction=0.003,
                  rollingFriction=0.001, restitution=float(restitution))
        if contact_stiffness is not None:
            kw["contactStiffness"] = float(contact_stiffness)
            kw["contactDamping"] = float(contact_stiffness) * 0.1
        p.changeDynamics(body, -1, **kw)
        return body
    except Exception:
        return None


def execute_grasp_gravity(mesh_hash, scale, T, mass, friction,
                          restitution=0.0, grip_force=6.0, preload=0.003,
                          settle_steps=120, shake_lin=0.01, shake_ang=0.25,
                          shake_cycles=3, impact_g=0.0, steps_per=240,
                          contact_stiffness=None):
    """Close under a FIXED clamp, release, SETTLE under gravity, shake; return dict.

    Object frame == world frame (object at origin). Gravity = world -Z. grip_force
    is FIXED (decoupled from mass) so weight matters. success = both fingers still
    touching after settle + shake (+ optional impact).
    """
    p.resetSimulation()
    p.setGravity(0, 0, -G)
    p.setPhysicsEngineParameter(numSolverIterations=200, fixedTimeStep=1 / 240.0, numSubSteps=4)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())

    body = _load_object_grav(mesh_hash, scale, mass, friction, restitution, contact_stiffness)
    if body is None:
        return {"success": None, "reason": "object_load_failed"}

    R = np.asarray(T[:3, :3], float)
    pos = np.asarray(T[:3, 3], float)
    quat = _rot_to_quat(R)
    approach = R[:, 2]; closing = R[:, 0]

    grip = p.loadURDF(_GRIPPER_URDF, basePosition=pos.tolist(), baseOrientation=quat,
                      useFixedBase=False)
    jl, jr = 0, 1
    for j in (jl, jr):
        p.changeDynamics(grip, j, lateralFriction=float(friction), spinningFriction=0.003,
                         restitution=float(restitution))
    p.changeDynamics(grip, -1, lateralFriction=float(friction))
    p.resetJointState(grip, jl, HALF_OPEN)
    p.resetJointState(grip, jr, -HALF_OPEN)
    cid = p.createConstraint(grip, -1, -1, -1, p.JOINT_FIXED, [0, 0, 0], [0, 0, 0],
                             pos.tolist(), childFrameOrientation=quat)
    p.changeConstraint(cid, pos.tolist(), jointChildFrameOrientation=quat, maxForce=1e4)

    def touch():
        cl = p.getContactPoints(bodyA=body, bodyB=grip, linkIndexB=jl)
        cr = p.getContactPoints(bodyA=body, bodyB=grip, linkIndexB=jr)
        return len(cl) > 0, len(cr) > 0

    # close GENTLY with the object PINNED (avoids grams-light ejection artifact)
    objpin = p.createConstraint(body, -1, -1, -1, p.JOINT_FIXED, [0, 0, 0], [0, 0, 0], [0, 0, 0])
    max_v = 0.02
    close_force = max(grip_force, 5.0)  # enough to drive fingers; object is pinned
    for _ in range(800):
        cL, cR = touch()
        p.setJointMotorControl2(grip, jl, p.VELOCITY_CONTROL, targetVelocity=0.0 if cL else -max_v, force=close_force)
        p.setJointMotorControl2(grip, jr, p.VELOCITY_CONTROL, targetVelocity=0.0 if cR else +max_v, force=close_force)
        p.stepSimulation()
        ql = p.getJointState(grip, jl)[0]; qr = p.getJointState(grip, jr)[0]
        if cL and cR:
            break
        if ql <= 0.0005 and qr >= -0.0005:
            break
    # FIXED clamp (decoupled from mass — THE density lever). hold_force = grip_force.
    ql = p.getJointState(grip, jl)[0]; qr = p.getJointState(grip, jr)[0]
    p.setJointMotorControl2(grip, jl, p.POSITION_CONTROL, targetPosition=ql - preload, force=grip_force)
    p.setJointMotorControl2(grip, jr, p.POSITION_CONTROL, targetPosition=qr + preload, force=grip_force)
    for _ in range(120):
        p.stepSimulation()

    # RELEASE the object: gravity + grip alone now decide.
    p.removeConstraint(objpin)
    # keep clamping at the fixed force throughout settle + shake
    def reclamp():
        ql = p.getJointState(grip, jl)[0]; qr = p.getJointState(grip, jr)[0]
        p.setJointMotorControl2(grip, jl, p.POSITION_CONTROL, targetPosition=ql - preload, force=grip_force)
        p.setJointMotorControl2(grip, jr, p.POSITION_CONTROL, targetPosition=qr + preload, force=grip_force)

    # SETTLE under gravity
    for _ in range(settle_steps):
        reclamp(); p.stepSimulation()

    tl, tr = touch()
    if not (tl and tr):
        return {"success": False, "gripped": False, "reason": "dropped_on_settle"}

    ps0, _ = p.getBasePositionAndOrientation(body)
    obj0 = np.array(ps0)

    def set_palm(offset_vec, dquat):
        newpos = (pos + offset_vec).tolist()
        _, neworn = p.multiplyTransforms([0, 0, 0], dquat, [0, 0, 0], quat)
        p.changeConstraint(cid, newpos, jointChildFrameOrientation=neworn, maxForce=500.0)

    n = shake_cycles * steps_per
    for i in range(n):  # linear shake along approach
        ph = math.sin(2 * math.pi * shake_cycles * i / n)
        set_palm(approach * shake_lin * ph, [0, 0, 0, 1]); reclamp(); p.stepSimulation()
    for i in range(n):  # angular shake about closing
        ang = shake_ang * math.sin(2 * math.pi * shake_cycles * i / n)
        dq = _axis_angle_quat(closing, ang)
        set_palm(np.zeros(3), dq); reclamp(); p.stepSimulation()
    set_palm(np.zeros(3), [0, 0, 0, 1])
    for _ in range(steps_per // 2):
        reclamp(); p.stepSimulation()

    # optional IMPACT sub-phase: sharp downward jolt so restitution/hardness bite
    if impact_g and impact_g > 0:
        p.setGravity(0, 0, -G * impact_g)
        for _ in range(steps_per // 4):
            reclamp(); p.stepSimulation()
        p.setGravity(0, 0, -G)
        for _ in range(steps_per // 4):
            reclamp(); p.stepSimulation()

    tl, tr = touch()
    ps1, _ = p.getBasePositionAndOrientation(body)
    disp = float(np.linalg.norm(np.array(ps1) - obj0))
    return {"success": bool(tl and tr), "gripped": True, "reason": "ok", "obj_disp": disp}


# --------------------------------------------------------------------------- #
# Calibration: find a grip force where BOTH friction and density move the label
# --------------------------------------------------------------------------- #
def _build_pose_set(n_objects, grasps, seed=0):
    rng = np.random.default_rng(seed)
    files = sorted(f for f in os.listdir(GRASPS_DIR) if f.endswith(".h5"))
    files = list(rng.permutation(files))
    out = []
    for fname in files:
        if len(out) >= n_objects:
            break
        try:
            rec = loader.load_grasp_file(os.path.join(GRASPS_DIR, fname))
        except Exception:
            continue
        mesh_hash = rec.mesh_hash
        if _vhacd_obj(mesh_hash) is None:
            continue
        scale = float(rec.object_meta.get("scale"))
        h5_mass = float(rec.object_meta.get("mass"))
        V = h5_mass / ACRONYM_DENSITY  # h5_mass = 150 * V
        n_tf = rec.transforms.shape[0]
        sel = rng.choice(n_tf, min(grasps, n_tf), replace=False)
        out.append({"mesh": mesh_hash, "scale": scale, "V": V,
                    "T": [rec.transforms[int(i)] for i in sel]})
    return out


def _hold_rate(poses, rho, mu, e, grip_force, **kw):
    held = grip = 0
    for o in poses:
        mass = float(np.clip(rho * o["V"], 0.005, 5.0))
        for T in o["T"]:
            r = execute_grasp_gravity(o["mesh"], o["scale"], T, mass, mu,
                                      restitution=e, grip_force=grip_force, **kw)
            if r.get("success") is None:
                continue
            grip += 1
            held += int(r["success"])
    return held / max(grip, 1), grip


def calibrate(args):
    global _GRIPPER_URDF
    p.connect(p.DIRECT); _GRIPPER_URDF = _gripper_urdf()
    poses = _build_pose_set(args.n_objects, args.grasps, args.seed)
    nposes = sum(len(o["T"]) for o in poses)
    print(f"[calib] {len(poses)} objects, {nposes} poses")
    grid = [float(x) for x in args.grip_grid.split(",")]
    print(f"[calib] grip-force grid: {grid}  (impact_g={args.impact_g})")
    t0 = time.time()
    for gf in grid:
        # friction sweep at mid density
        fr = [(_hold_rate(poses, 1200.0, mu, 0.3, gf, impact_g=args.impact_g, shake_lin=args.shake_lin)[0]) for mu in (0.2, 0.5, 0.8)]
        # density sweep at mid friction
        dn = [(_hold_rate(poses, rho, 0.5, 0.3, gf, impact_g=args.impact_g, shake_lin=args.shake_lin)[0]) for rho in (300.0, 1000.0, 2000.0, 2740.0)]
        d_fric = fr[-1] - fr[0]; d_dens = dn[0] - dn[-1]
        mid = np.mean(fr + dn)
        flag = "<== both move" if (d_fric > 0.12 and d_dens > 0.08) else ""
        print(f"  grip={gf:5.1f}N  hold~{mid:.2f} | friction(mu .2/.5/.8)={[f'{x:.2f}' for x in fr]} d={d_fric:+.2f} "
              f"| density(rho 300/1k/2k/2740)={[f'{x:.2f}' for x in dn]} d={d_dens:+.2f} {flag}")
    print(f"[calib] elapsed {time.time()-t0:.0f}s")
    p.disconnect()


# --------------------------------------------------------------------------- #
# BUILD: counterfactual sim-label dataset (one row per grasp x all materials)
# --------------------------------------------------------------------------- #
GEOM_COLS = ["antipodal_min", "antipodal_left", "antipodal_right", "grasp_width_mesh",
             "width_slack", "normal_disagreement", "moment_arm"]

_BUILD = {}   # per-worker globals


def _winit(grip_force, shake_lin, shake_ang, impact_g, mats_raw):
    global _GRIPPER_URDF
    p.connect(p.DIRECT)
    _GRIPPER_URDF = _gripper_urdf()
    _BUILD.update(grip_force=grip_force, shake_lin=shake_lin, shake_ang=shake_ang,
                  impact_g=impact_g, mats_raw=mats_raw)


def _wjob(task):
    """task = (mesh_hash, scale, V, [(grasp_index, T, geomdict), ...]). Returns rows."""
    mesh_hash, scale, V, grasps = task
    if _vhacd_obj(mesh_hash) is None:
        return []
    mr = _BUILD["mats_raw"]
    rows = []
    for gi, T, geom in grasps:
        holds = []
        ok = True
        for (rho, mu, e, H) in mr:
            mass = float(np.clip(rho * V, 0.005, 5.0))
            r = execute_grasp_gravity(mesh_hash, scale, T, mass, mu, restitution=e,
                                      grip_force=_BUILD["grip_force"], shake_lin=_BUILD["shake_lin"],
                                      shake_ang=_BUILD["shake_ang"], impact_g=_BUILD["impact_g"])
            s = r.get("success")
            if s is None:
                ok = False; break
            holds.append(int(s))
        if not ok:
            continue
        row = {"mesh_hash": mesh_hash, "scale": scale, "grasp_index": int(gi),
               "V": V, "logV": math.log(V), "category": geom["category"],
               "group_key": mesh_hash, **{c: geom[c] for c in GEOM_COLS}}
        row["_holds"] = holds
        rows.append(row)
    return rows


def build(args):
    import multiprocessing as mp
    import pandas as pd
    from src.data.material_attributes import build_physics_table, describable_materials

    P = build_physics_table(describable_materials())
    materials, raw = P["materials"], P["raw"]
    mats_raw = [tuple(float(x) for x in raw[i]) for i in range(len(materials))]

    # contact cache gives geometry features + grasp_index per object
    cc = pd.read_csv(os.path.join(_REPO, args.contact))
    cc = cc[(cc["contact_found"] == True) & (cc["n_contacts"] == 2)]  # noqa: E712
    cc = cc.dropna(subset=GEOM_COLS).copy()
    vm = pd.read_csv(os.path.join(_REPO, "cache/counterfactual/mesh_volume.csv"))
    vm = vm[vm["volume"] > 0]
    vmap = {(r.mesh_hash, round(r.scale, 6)): r.volume for r in vm.itertuples()}

    rng = np.random.default_rng(args.seed)
    objs = list(cc.groupby("mesh_hash"))
    rng.shuffle(objs)
    tasks = []
    for mesh_hash, g in objs:
        if len(tasks) >= args.n_objects:
            break
        scale = float(g["scale"].iloc[0]); V = vmap.get((mesh_hash, round(scale, 6)))
        if V is None:
            continue
        try:
            rec = loader.load_grasp_file(os.path.join(GRASPS_DIR, _find_h5(mesh_hash)))
        except Exception:
            continue
        gg = g.sample(min(args.grasps, len(g)), random_state=args.seed)
        items = []
        for r in gg.itertuples():
            gi = int(r.grasp_index)
            if gi >= rec.transforms.shape[0]:
                continue
            geom = {c: float(getattr(r, c)) for c in GEOM_COLS}
            geom["category"] = str(r.category)
            items.append((gi, rec.transforms[gi], geom))
        if items:
            tasks.append((mesh_hash, scale, float(V), items))
    nsims = sum(len(t[3]) for t in tasks) * len(materials)
    print(f"[build] {len(tasks)} objects, {sum(len(t[3]) for t in tasks)} grasps x {len(materials)} materials "
          f"= {nsims:,} sims; grip={args.grip_force}N impact_g={args.impact_g}")

    t0 = time.time()
    out_rows = []
    with mp.Pool(args.workers, initializer=_winit,
                 initargs=(args.grip_force, args.shake_lin, args.shake_ang, args.impact_g, mats_raw)) as pool:
        for i, rows in enumerate(pool.imap_unordered(_wjob, tasks)):
            out_rows.extend(rows)
            if (i + 1) % 25 == 0:
                print(f"  {i+1}/{len(tasks)} objects, {len(out_rows)} grasps kept, {time.time()-t0:.0f}s", flush=True)

    if not out_rows:
        raise SystemExit("[build] no grasps survived (all object loads failed?)")
    holds = np.array([r.pop("_holds") for r in out_rows], dtype=np.int64)  # (n, M)
    df = pd.DataFrame(out_rows)
    outdir = os.path.join(_REPO, args.out); os.makedirs(outdir, exist_ok=True)
    df.to_csv(os.path.join(outdir, "base_grasps_sim.csv"), index=False)
    np.save(os.path.join(outdir, "sim_labels.npy"), holds)
    import json
    meta = {"materials": materials, "cols": P["cols"], "raw": raw.tolist(), "z": P["z"].tolist(),
            "grip_force": args.grip_force, "shake_lin": args.shake_lin, "shake_ang": args.shake_ang,
            "impact_g": args.impact_g, "n_grasps": len(df), "pos_rate": float(holds.mean()),
            "decisive_fraction": float(((holds.min(1) == 0) & (holds.max(1) == 1)).mean()),
            "per_material_pos": {materials[i]: float(holds[:, i].mean()) for i in range(len(materials))}}
    with open(os.path.join(outdir, "physics_table.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[build] kept {len(df):,} grasps, pos={holds.mean():.3f}, "
          f"decisive={meta['decisive_fraction']:.3f}, elapsed {time.time()-t0:.0f}s -> {outdir}/")
    print(f"[build] per-material hold rate: { {m: round(v,2) for m,v in meta['per_material_pos'].items()} }")


_H5_INDEX = {}


def _find_h5(mesh_hash):
    if not _H5_INDEX:
        for f in os.listdir(GRASPS_DIR):
            if f.endswith(".h5"):
                parts = f[:-3].rsplit("_", 2)
                if len(parts) == 3:
                    _H5_INDEX[parts[1]] = f
    return _H5_INDEX.get(mesh_hash)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["calibrate", "build"])
    ap.add_argument("--n-objects", type=int, default=10)
    ap.add_argument("--grasps", type=int, default=12)
    ap.add_argument("--grip-grid", default="3,5,8,12,20")
    ap.add_argument("--grip-force", type=float, default=8.0, help="build: the calibrated fixed clamp (N)")
    ap.add_argument("--impact-g", type=float, default=0.0)
    ap.add_argument("--shake-lin", type=float, default=0.01)
    ap.add_argument("--shake-ang", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--contact", default="cache/contact_full/grasp_contact_full.csv")
    ap.add_argument("--out", default="cache/resim_v2")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.mode == "calibrate":
        calibrate(args)
    else:
        build(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
