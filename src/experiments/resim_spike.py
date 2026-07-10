"""Via D SPIKE — re-simulate ACRONYM grasps in PyBullet with REAL material.

Feasibility probe (go/no-go), NOT a finished dataset. It re-implements the
ACRONYM shake-test faithfully enough to ask two questions:

  (1) FIDELITY: at ACRONYM's own physics (density 150 kg/m^3, friction 1.0,
      gravity OFF), does our sim's held/dropped verdict AGREE with ACRONYM's
      stored object_in_gripper label? -> measures whether PyBullet ~ FleX here.
  (2) MATERIAL CAUSALITY: re-running the SAME grasps with each object's REAL
      density+friction, do labels FLIP? -> shows material becomes causal.

Faithful choices (sources: ACRONYM paper 2011.09584, NVlabs gripper code):
  * gripper frame: T = pose of the hand WRIST; approach=+Z, closing=X; fingers
    span local z in [0.066, 0.112] at x=+/-0.041 (Panda marker geometry).
  * grasp frame = object mesh frame AFTER object/scale (object placed at world
    origin, so object frame == world frame here).
  * GRAVITY OFF. Close fingers (force control) then shake: linear oscillation
    along approach (+Z), then angular oscillation about closing (X).
  * success = object still in contact with BOTH fingers at the end.
  * real mass = rho * volume, with volume = h5_mass / 150 (h5_mass = 150*volume).

The shake magnitude/freq/duration are NOT published by ACRONYM; we pick plausible
values and EXPOSE them as flags (this is the main fidelity knob to tune).

Usage:
    python -m src.experiments.resim_spike --smoke --object Mug   # 1 object debug
    python -m src.experiments.resim_spike --n-objects 12 --grasps-per-object 24
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
import time

import numpy as np

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import pybullet as p  # noqa: E402
import pybullet_data  # noqa: E402

from src.data import hdf5_loader as loader  # noqa: E402

GRASPS_DIR = "dataset/ShapeNetSem_dato/grasps"
OBJ_DIR = "dataset/ShapeNetSem_dato/ShapeNetSem-backup/models-OBJ/models"
DENSITIES = "dataset/ShapeNetSem_dato/ShapeNetSem-backup/densities.csv"
ACRONYM_DENSITY = 150.0  # kg/m^3 used by ACRONYM for ALL objects

# Panda gripper geometry in the grasp frame (metres) -- from NVlabs marker.
FINGER_Z0, FINGER_Z1 = 0.066, 0.112      # finger pad span along +approach
HALF_OPEN = 0.04                          # finger half-aperture (max)
PAD_X, PAD_Y = 0.004, 0.02                # pad thickness (close axis), width


# --------------------------------------------------------------------------- #
# Gripper URDF (custom parallel-jaw matching ACRONYM convention)
# --------------------------------------------------------------------------- #
def _gripper_urdf() -> str:
    """Write a minimal parallel-jaw URDF; return its path.

    base 'palm' = stem along +Z (0..0.066). Two finger pads on +/-X with prismatic
    joints along X (closing). Joint value = signed X position of the pad; both
    drive toward 0 to clamp.
    """
    padz = 0.5 * (FINGER_Z0 + FINGER_Z1)      # pad centre z = 0.089
    padlen = FINGER_Z1 - FINGER_Z0            # 0.046
    urdf = f"""<?xml version="1.0"?>
<robot name="pj_gripper">
  <link name="palm">
    <inertial><mass value="2.0"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><origin xyz="0 0 0.033"/><geometry><box size="0.03 0.03 0.066"/></geometry></collision>
    <visual><origin xyz="0 0 0.033"/><geometry><box size="0.03 0.03 0.066"/></geometry></visual>
  </link>
  <link name="left_finger">
    <inertial><mass value="0.1"/><inertia ixx="1e-4" iyy="1e-4" izz="1e-4" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><box size="{PAD_X} {PAD_Y} {padlen}"/></geometry></collision>
    <visual><geometry><box size="{PAD_X} {PAD_Y} {padlen}"/></geometry></visual>
  </link>
  <link name="right_finger">
    <inertial><mass value="0.1"/><inertia ixx="1e-4" iyy="1e-4" izz="1e-4" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><box size="{PAD_X} {PAD_Y} {padlen}"/></geometry></collision>
    <visual><geometry><box size="{PAD_X} {PAD_Y} {padlen}"/></geometry></visual>
  </link>
  <joint name="jl" type="prismatic">
    <parent link="palm"/><child link="left_finger"/>
    <origin xyz="0 0 {padz}"/><axis xyz="1 0 0"/>
    <limit lower="0.0" upper="0.05" effort="200" velocity="1"/>
  </joint>
  <joint name="jr" type="prismatic">
    <parent link="palm"/><child link="right_finger"/>
    <origin xyz="0 0 {padz}"/><axis xyz="1 0 0"/>
    <limit lower="-0.05" upper="0.0" effort="200" velocity="1"/>
  </joint>
</robot>
"""
    fd, path = tempfile.mkstemp(suffix=".urdf", prefix="pjg_")
    with os.fdopen(fd, "w") as f:
        f.write(urdf)
    return path


def _rot_to_quat(R):
    """3x3 rotation matrix -> (x,y,z,w) quaternion (PyBullet order)."""
    R = np.asarray(R, float)
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w])
    return (q / (np.linalg.norm(q) + 1e-12)).tolist()


# --------------------------------------------------------------------------- #
# Object loading (VHACD convex decomposition, cached)
# --------------------------------------------------------------------------- #
_VHACD_CACHE = {}


def _vhacd_obj(mesh_hash):
    """Return path to a VHACD-decomposed .obj for this mesh (cached)."""
    if mesh_hash in _VHACD_CACHE:
        return _VHACD_CACHE[mesh_hash]
    src = os.path.join(OBJ_DIR, mesh_hash + ".obj")
    if not os.path.isfile(src):
        return None
    os.makedirs("cache/vhacd", exist_ok=True)
    out = os.path.join("cache/vhacd", mesh_hash + "_vhacd.obj")
    if not os.path.isfile(out):
        log = out + ".log"
        try:
            p.vhacd(src, out, log, resolution=50000, maxNumVerticesPerCH=64,
                    concavity=0.0025)
        except Exception:
            return None
    if not os.path.isfile(out):
        return None
    _VHACD_CACHE[mesh_hash] = out
    return out


def _load_object(mesh_hash, scale, mass, friction):
    """Create the graspable rigid body at the world origin. Returns body id."""
    decomp = _vhacd_obj(mesh_hash)
    if decomp is None:
        return None
    try:
        col = p.createCollisionShape(p.GEOM_MESH, fileName=decomp,
                                     meshScale=[scale] * 3)
        vis = p.createVisualShape(p.GEOM_MESH, fileName=decomp,
                                  meshScale=[scale] * 3, rgbaColor=[0.7, 0.7, 0.9, 1])
        body = p.createMultiBody(baseMass=float(mass),
                                 baseCollisionShapeIndex=col,
                                 baseVisualShapeIndex=vis,
                                 basePosition=[0, 0, 0])
        p.changeDynamics(body, -1, lateralFriction=float(friction),
                         spinningFriction=0.001, rollingFriction=0.0,
                         restitution=0.0)
        return body
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# One grasp execution
# --------------------------------------------------------------------------- #
def execute_grasp(mesh_hash, scale, T, mass, friction, shake_lin=0.03,
                  shake_ang=0.5, shake_cycles=4, grip_force=None, steps_per=240,
                  verbose=False):
    """Run close + shake; return dict(success, ...). Object frame == world frame."""
    p.resetSimulation()
    p.setGravity(0, 0, 0)                                  # ACRONYM: no gravity
    p.setPhysicsEngineParameter(numSolverIterations=200, fixedTimeStep=1 / 240.0,
                                numSubSteps=4)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())

    body = _load_object(mesh_hash, scale, mass, friction)
    if body is None:
        return {"success": None, "reason": "object_load_failed"}

    # Mass-aware grip force: ACRONYM's density=150 makes objects grams-light, so a
    # fixed 50 N force ejects them on contact (F/m ~ 1e4 m/s^2). Scale it.
    if grip_force is None:
        grip_force = float(np.clip(200.0 * float(mass), 0.3, 20.0))

    R = np.asarray(T[:3, :3], float)
    pos = np.asarray(T[:3, 3], float)
    quat = _rot_to_quat(R)
    approach = R[:, 2]
    closing = R[:, 0]

    grip = p.loadURDF(_GRIPPER_URDF, basePosition=pos.tolist(),
                      baseOrientation=quat, useFixedBase=False)
    # finger link indices
    jl, jr = 0, 1
    p.changeDynamics(grip, jl, lateralFriction=float(friction), spinningFriction=0.001)
    p.changeDynamics(grip, jr, lateralFriction=float(friction), spinningFriction=0.001)
    p.changeDynamics(grip, -1, lateralFriction=float(friction))
    # open fingers
    p.resetJointState(grip, jl, HALF_OPEN)
    p.resetJointState(grip, jr, -HALF_OPEN)
    # pin the palm at T with a movable fixed constraint
    cid = p.createConstraint(grip, -1, -1, -1, p.JOINT_FIXED, [0, 0, 0],
                             [0, 0, 0], pos.tolist(), childFrameOrientation=quat)
    p.changeConstraint(cid, pos.tolist(), jointChildFrameOrientation=quat,
                       maxForce=1e4)

    def both_fingers_touch():
        cl = p.getContactPoints(bodyA=body, bodyB=grip, linkIndexB=jl)
        cr = p.getContactPoints(bodyA=body, bodyB=grip, linkIndexB=jr)
        return len(cl) > 0, len(cr) > 0

    # --- close fingers GENTLY + SYMMETRICALLY (contact-aware) ---------------
    # A free-floating object (no gravity, no ground) squirts away the instant one
    # finger touches it (F*dt/m is huge for grams-light objects), a SIM ARTIFACT
    # not present in FleX. Since the ACRONYM pre-grasp already encloses the object
    # between the open fingers, we PIN the object while closing, then RELEASE it
    # for the shake test (the grip must then hold it on its own).
    objpin = p.createConstraint(body, -1, -1, -1, p.JOINT_FIXED, [0, 0, 0],
                                [0, 0, 0], [0, 0, 0])
    max_v = 0.02   # m/s per finger (Panda real ~0.05)
    for _ in range(800):
        cL, cR = both_fingers_touch()
        p.setJointMotorControl2(grip, jl, p.VELOCITY_CONTROL,
                                targetVelocity=0.0 if cL else -max_v, force=grip_force)
        p.setJointMotorControl2(grip, jr, p.VELOCITY_CONTROL,
                                targetVelocity=0.0 if cR else +max_v, force=grip_force)
        p.stepSimulation()
        ql = p.getJointState(grip, jl)[0]
        qr = p.getJointState(grip, jr)[0]
        if cL and cR:
            break
        if ql <= 0.0005 and qr >= -0.0005:   # fully closed -> missed object
            break
    # FIRM clamp with PRELOAD: drive fingers ~2mm past contact with a firm force
    # so there is real normal force (a grip that can actually resist the shake).
    # Safe to be firm because the object is still pinned here (no ejection).
    preload = 0.003
    hold_force = max(grip_force, 30.0)
    ql = p.getJointState(grip, jl)[0]
    qr = p.getJointState(grip, jr)[0]
    p.setJointMotorControl2(grip, jl, p.POSITION_CONTROL, targetPosition=ql - preload,
                            force=hold_force)
    p.setJointMotorControl2(grip, jr, p.POSITION_CONTROL, targetPosition=qr + preload,
                            force=hold_force)
    for _ in range(120):
        p.stepSimulation()

    # RELEASE the object pin: from now on the grip alone must hold it.
    p.removeConstraint(objpin)
    for _ in range(120):
        p.stepSimulation()

    tl, tr = both_fingers_touch()
    if verbose:
        ql = p.getJointState(grip, jl)[0]
        qr = p.getJointState(grip, jr)[0]
        print(f"      after close: touchL={tl} touchR={tr} ql={ql:.4f} qr={qr:.4f}")
    if not (tl and tr):
        return {"success": False, "gripped": False, "reason": "no_grip_after_close",
                "touchL": tl, "touchR": tr, "lin_disp": float("nan"),
                "ang_disp": float("nan")}

    ps0, qs0 = p.getBasePositionAndOrientation(body)
    obj_pos0 = np.array(ps0)
    obj_orn0 = np.array(qs0)

    # --- shake: linear along approach, then angular about closing ---
    def set_palm(offset_vec, dquat):
        newpos = (pos + offset_vec).tolist()
        # dquat is a WORLD-frame rotation about the closing axis -> PRE-multiply
        # the base orientation (dq ∘ quat) so we rotate about that world axis.
        _, neworn = p.multiplyTransforms([0, 0, 0], dquat, [0, 0, 0], quat)
        p.changeConstraint(cid, newpos, jointChildFrameOrientation=neworn,
                           maxForce=200.0)

    n = shake_cycles * steps_per
    # linear phase
    for i in range(n):
        ph = math.sin(2 * math.pi * shake_cycles * i / n)
        set_palm(approach * shake_lin * ph, [0, 0, 0, 1])
        p.stepSimulation()
    # angular phase (rotate about local closing axis X)
    for i in range(n):
        ang = shake_ang * math.sin(2 * math.pi * shake_cycles * i / n)
        dq = p.getQuaternionFromAxisAngle(closing.tolist(), ang) \
            if hasattr(p, "getQuaternionFromAxisAngle") else \
            _axis_angle_quat(closing, ang)
        set_palm(np.zeros(3), dq)
        p.stepSimulation()
    # settle back
    set_palm(np.zeros(3), [0, 0, 0, 1])
    for _ in range(steps_per // 2):
        p.stepSimulation()

    tl, tr = both_fingers_touch()
    ps1, qs1 = p.getBasePositionAndOrientation(body)
    disp = float(np.linalg.norm(np.array(ps1) - obj_pos0))
    # angular displacement of the object during the shake (radians)
    dotq = abs(float(np.dot(obj_orn0, np.array(qs1))))
    ang_disp = float(2.0 * math.acos(min(1.0, dotq)))
    success = bool(tl and tr)
    return {"success": success, "gripped": True, "reason": "ok",
            "touchL": tl, "touchR": tr, "obj_disp": disp,
            "lin_disp": disp, "ang_disp": ang_disp}


def _axis_angle_quat(axis, angle):
    axis = np.asarray(axis, float)
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    s = math.sin(angle / 2)
    return [axis[0] * s, axis[1] * s, axis[2] * s, math.cos(angle / 2)]


# --------------------------------------------------------------------------- #
# Material density lookup
# --------------------------------------------------------------------------- #
def _load_densities():
    import csv
    d = {}
    with open(DENSITIES) as f:
        for row in csv.DictReader(f):
            try:
                d[row["Material"]] = (float(row["Density"]),
                                      float(row["StaticFrictionCoeff"]))
            except Exception:
                pass
    return d


_GRIPPER_URDF = None


def main(argv=None) -> int:
    global _GRIPPER_URDF
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--object", default=None, help="category substring to pick one object")
    ap.add_argument("--n-objects", type=int, default=8)
    ap.add_argument("--grasps-per-object", type=int, default=20)
    ap.add_argument("--shake-lin", type=float, default=0.015)
    ap.add_argument("--shake-ang", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    p.connect(p.DIRECT)
    _GRIPPER_URDF = _gripper_urdf()
    rng = np.random.default_rng(args.seed)

    files = [f for f in os.listdir(GRASPS_DIR) if f.endswith(".h5")]
    if args.object:
        files = [f for f in files if args.object.lower() in f.lower()]
    files.sort()

    if args.smoke:
        files = files[:1]
    else:
        files = list(rng.permutation(files))[: args.n_objects]

    print(f"[resim] gripper urdf: {_GRIPPER_URDF}")
    print(f"[resim] objects to test: {len(files)}")
    t0 = time.time()
    agree = tot = 0
    rows = []
    for fi, fname in enumerate(files):
        path = os.path.join(GRASPS_DIR, fname)
        try:
            rec = loader.load_grasp_file(path)
        except Exception as e:
            print(f"  [{fname}] load failed: {e}")
            continue
        scale = float(rec.object_meta.get("scale"))
        h5_mass = float(rec.object_meta.get("mass"))
        mesh_hash = rec.mesh_hash
        if not os.path.isfile(os.path.join(OBJ_DIR, mesh_hash + ".obj")):
            print(f"  [{rec.category}] mesh .obj missing; skip")
            continue
        n_tf = rec.transforms.shape[0]
        labels = rec.success
        # sample a balanced set of grasps (some pos, some neg per ACRONYM)
        pos_idx = np.where(labels == 1)[0]
        neg_idx = np.where(labels == 0)[0]
        k = args.grasps_per_object // 2
        sel = np.concatenate([
            rng.choice(pos_idx, min(k, len(pos_idx)), replace=False) if len(pos_idx) else np.array([], int),
            rng.choice(neg_idx, min(k, len(neg_idx)), replace=False) if len(neg_idx) else np.array([], int),
        ]).astype(int)

        print(f"\n[{fi+1}/{len(files)}] {rec.category} {mesh_hash[:8]} "
              f"scale={scale:.4f} h5_mass={h5_mass:.4f} grasps={len(sel)}")
        for j, gi in enumerate(sel):
            T = rec.transforms[int(gi)]
            # VALIDATION physics: ACRONYM density 150, friction 1.0
            res = execute_grasp(mesh_hash, scale, T, mass=h5_mass, friction=1.0,
                                shake_lin=args.shake_lin, shake_ang=args.shake_ang,
                                verbose=(args.smoke and j < 4))
            sim = res.get("success")
            acr = int(labels[int(gi)])
            if sim is not None:
                tot += 1
                agree += int(int(sim) == acr)
            rows.append({"mesh": mesh_hash, "gi": int(gi), "acronym": acr,
                         "sim": sim, "reason": res.get("reason")})
            if args.smoke:
                print(f"    grasp {gi}: ACRONYM={acr}  SIM={sim}  "
                      f"({res.get('reason')}, disp={res.get('obj_disp', float('nan')):.3f})")

    dt = time.time() - t0
    print(f"\n================= VALIDATION vs ACRONYM (density=150, mu=1.0) =================")
    print(f"  grasps simulated: {tot}   wall: {dt:.0f}s")
    if tot:
        print(f"  agreement with ACRONYM label: {agree}/{tot} = {agree/tot:.1%}")
        sims = [r['sim'] for r in rows if r['sim'] is not None]
        acrs = [r['acronym'] for r in rows if r['sim'] is not None]
        print(f"  sim positive rate={np.mean(sims):.2f}  acronym positive rate={np.mean(acrs):.2f}")
    fails = {}
    for r in rows:
        if r['sim'] is None:
            fails[r['reason']] = fails.get(r['reason'], 0) + 1
    if fails:
        print(f"  sim failures (object/load): {fails}")
    p.disconnect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
