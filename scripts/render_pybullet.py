"""PyBullet (CPU) version of the grasp-lift contrast video — same protocol as
src/experiments/resim_v2.py (gravity ON, real per-material mass+friction, fixed
grip clamp) plus a LIFT, rendered headless with the TINY software renderer.

Side-by-side: matA (grippy/light) LIFTS & HOLDS vs matB (slippery/heavy) DROPS.

  PYTHONPATH=. .venv/bin/python scripts/render_pybullet.py --matA Foliage --matB Metal
  PYTHONPATH=. .venv/bin/python scripts/render_pybullet.py --matA Cardboard --matB Paper
"""
import os, sys, math, argparse, subprocess
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
sys.path.insert(0, os.path.abspath("."))
import pybullet as p
from PIL import Image, ImageDraw, ImageFont
from src.experiments import resim_v2 as RC
from src.experiments import resim_spike as RS
from src.experiments import resim_v2_mjx as RX

try:
    FONT = ImageFont.load_default(size=20); FONT_S = ImageFont.load_default(size=16)
except TypeError:
    FONT = FONT_S = ImageFont.load_default()

HALF_OPEN = RS.HALF_OPEN
G = 9.81


def rollout(GRIP_URDF, mesh_hash, scale, T, mass, mu, grip, color, every=5, capture=False,
            W=560, H=520):
    p.resetSimulation()
    p.setGravity(0, 0, -G)
    p.setPhysicsEngineParameter(numSolverIterations=200, fixedTimeStep=1/240.0, numSubSteps=4)
    body = RC._load_object_grav(mesh_hash, scale, mass, mu, restitution=0.0)
    if body is None:
        return None, []
    p.changeVisualShape(body, -1, rgbaColor=color)
    aabb = p.getAABB(body); ext = float(np.linalg.norm(np.array(aabb[1]) - np.array(aabb[0])))
    lift_h = float(np.clip(ext * 0.9, 0.12, 0.25))

    R = np.asarray(T[:3, :3], float); pos = np.asarray(T[:3, 3], float)
    quat = RS._rot_to_quat(R); approach = R[:, 2]; closing = R[:, 0]
    grip_id = p.loadURDF(GRIP_URDF, basePosition=pos.tolist(), baseOrientation=quat, useFixedBase=False)
    jl, jr = 0, 1
    for j in (jl, jr):
        p.changeDynamics(grip_id, j, lateralFriction=float(mu), spinningFriction=0.003)
    p.changeVisualShape(grip_id, -1, rgbaColor=[0.6, 0.6, 0.62, 1])
    p.changeVisualShape(grip_id, jl, rgbaColor=[0.9, 0.75, 0.15, 1])
    p.changeVisualShape(grip_id, jr, rgbaColor=[0.9, 0.75, 0.15, 1])
    p.resetJointState(grip_id, jl, HALF_OPEN); p.resetJointState(grip_id, jr, -HALF_OPEN)
    cid = p.createConstraint(grip_id, -1, -1, -1, p.JOINT_FIXED, [0, 0, 0], [0, 0, 0],
                             pos.tolist(), childFrameOrientation=quat)
    p.changeConstraint(cid, pos.tolist(), jointChildFrameOrientation=quat, maxForce=1e4)
    objpin = p.createConstraint(body, -1, -1, -1, p.JOINT_FIXED, [0, 0, 0], [0, 0, 0], [0, 0, 0])

    pm = p.computeProjectionMatrixFOV(55, W / H, 0.02, 6)
    frames = []
    cam = {"yaw": 130.0}

    def cap(target):
        if not capture:
            return
        cam["yaw"] += 0.1
        vm = p.computeViewMatrixFromYawPitchRoll(
            [float(target[0]), float(target[1]), float(target[2]) - 0.04],
            max(ext, 0.16) * 2.2, cam["yaw"], -16, 0, 2)
        _, _, rgba, _, _ = p.getCameraImage(W, H, vm, pm, renderer=p.ER_TINY_RENDERER,
                                            flags=p.ER_NO_SEGMENTATION_MASK)
        frames.append(np.reshape(rgba, (H, W, 4))[:, :, :3].astype(np.uint8).copy())

    def touch():
        cl = len(p.getContactPoints(bodyA=body, bodyB=grip_id, linkIndexB=jl)) > 0
        cr = len(p.getContactPoints(bodyA=body, bodyB=grip_id, linkIndexB=jr)) > 0
        return cl, cr

    # close (object pinned), velocity control
    max_v = 0.02; cf = max(grip, 5.0)
    for i in range(300):
        cL, cR = touch()
        p.setJointMotorControl2(grip_id, jl, p.VELOCITY_CONTROL, targetVelocity=0.0 if cL else -max_v, force=cf)
        p.setJointMotorControl2(grip_id, jr, p.VELOCITY_CONTROL, targetVelocity=0.0 if cR else +max_v, force=cf)
        p.stepSimulation(); (i % every == 0) and cap(pos)

    preload = 0.003

    def reclamp():
        ql = p.getJointState(grip_id, jl)[0]; qr = p.getJointState(grip_id, jr)[0]
        p.setJointMotorControl2(grip_id, jl, p.POSITION_CONTROL, targetPosition=ql - preload, force=grip)
        p.setJointMotorControl2(grip_id, jr, p.POSITION_CONTROL, targetPosition=qr + preload, force=grip)

    for i in range(80):
        reclamp(); p.stepSimulation(); (i % every == 0) and cap(pos)
    p.removeConstraint(objpin)
    for i in range(70):
        reclamp(); p.stepSimulation(); (i % every == 0) and cap(pos)
    # LIFT (smoothstep)
    L = 460
    for i in range(L):
        u = (i + 1) / L; sm = u * u * (3 - 2 * u)
        tgt = pos + np.array([0.0, 0.0, lift_h * sm])
        p.changeConstraint(cid, tgt.tolist(), jointChildFrameOrientation=quat, maxForce=500)
        reclamp(); p.stepSimulation(); (i % every == 0) and cap(tgt)
    top = pos + np.array([0.0, 0.0, lift_h])
    # spin-shake at top
    for i in range(300):
        ang = 0.08 * math.sin(2 * math.pi * 1.0 * i / 240.0)
        dq = RS._axis_angle_quat(closing, ang)
        _, orn = p.multiplyTransforms([0, 0, 0], dq, [0, 0, 0], quat)
        p.changeConstraint(cid, top.tolist(), jointChildFrameOrientation=orn, maxForce=500)
        reclamp(); p.stepSimulation(); (i % every == 0) and cap(top)
    for i in range(140):
        p.changeConstraint(cid, top.tolist(), jointChildFrameOrientation=quat, maxForce=500)
        reclamp(); p.stepSimulation(); (i % every == 0) and cap(top)

    tl, tr = touch()
    objz = p.getBasePositionAndOrientation(body)[0][2]
    held = bool(tl and tr and objz > 0.35 * lift_h and np.isfinite(objz))
    return held, frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matA", default="Foliage")
    ap.add_argument("--matB", default="Metal")
    ap.add_argument("--grip", type=float, default=16.0)
    ap.add_argument("--scan-objects", type=int, default=60)
    ap.add_argument("--scan-grasps", type=int, default=12)
    ap.add_argument("--width", type=int, default=560)
    ap.add_argument("--height", type=int, default=520)
    ap.add_argument("--out", default=None)
    ap.add_argument("--hold-out", default=None)
    args = ap.parse_args()
    out = args.out or f"outputs/resim_v2_mjx/pybullet_contrast_{args.matA}_{args.matB}.mp4"
    hold_out = args.hold_out or f"outputs/resim_v2_mjx/pybullet_hold_{args.matA}.mp4"
    W, Hh = args.width, args.height

    P = RX.material_table(); mats, raw = P["materials"], P["raw"]
    iA, iB = mats.index(args.matA), mats.index(args.matB)
    rhoA, muA = float(raw[iA, 0]), float(raw[iA, 1])
    rhoB, muB = float(raw[iB, 0]), float(raw[iB, 1])
    print(f"[pybullet] {args.matA}(rho={rhoA:.0f} mu={muA}) HOLD  vs  {args.matB}(rho={rhoB:.0f} mu={muB}) DROP")

    cands = RX.contact_objects(args.scan_objects, args.scan_grasps, seed=1)

    def ext_of(parts, scale):
        v = np.concatenate([q * scale for q in parts], 0); return float(np.linalg.norm(v.max(0) - v.min(0)))
    cands = sorted(cands, key=lambda o: ext_of(o[3], o[1]))

    p.connect(p.DIRECT)
    GRIP_URDF = RS._gripper_urdf()

    chosen = None
    for mh, scale, V, parts, items in cands:
        mA = float(np.clip(rhoA * V, 0.005, 5.0)); mB = float(np.clip(rhoB * V, 0.005, 5.0))
        a_drops = 0
        for gi, T, _ in items:
            hA, _ = rollout(GRIP_URDF, mh, scale, T, mA, muA, args.grip, [0, 0, 0, 1])
            if hA is None:
                break
            if not hA:
                a_drops += 1
                if a_drops >= 3:
                    break
                continue
            hB, _ = rollout(GRIP_URDF, mh, scale, T, mB, muB, args.grip, [0, 0, 0, 1])
            if not hB:
                chosen = (mh, scale, V, gi, T, mA, mB)
                print(f"  picked {mh[:8]} grasp {gi}: {args.matA}=LIFT&HOLD {args.matB}=drop")
                break
        if chosen:
            break
        print(f"  {mh[:8]} ({ext_of(parts, scale)*100:.0f}cm): no decisive grasp")
    if chosen is None:
        raise SystemExit("no decisive grasp found in PyBullet; try other materials")

    mh, scale, V, gi, T, mA, mB = chosen
    hA, fA = rollout(GRIP_URDF, mh, scale, T, mA, muA, args.grip, [0.20, 0.70, 0.35, 1], capture=True, W=W, H=Hh)
    hB, fB = rollout(GRIP_URDF, mh, scale, T, mB, muB, args.grip, [0.85, 0.30, 0.30, 1], capture=True, W=W, H=Hh)
    p.disconnect()

    n = min(len(fA), len(fB)); gap, bar = 8, 56; OW = 2 * W + gap
    os.makedirs(os.path.dirname(out), exist_ok=True)
    labA = f"{args.matA}:  rho={rhoA:.0f}  mu={muA:.2f}  ->  {'HELD' if hA else 'DROPPED'}"
    labB = f"{args.matB}:  rho={rhoB:.0f}  mu={muB:.2f}  ->  {'HELD' if hB else 'DROPPED'}"

    ff = subprocess.Popen(["ffmpeg", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", f"{OW}x{Hh+bar}", "-framerate", "30", "-i", "-", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", "-loglevel", "error", out], stdin=subprocess.PIPE)
    for i in range(n):
        cv = Image.new("RGB", (OW, Hh + bar), (250, 250, 250))
        cv.paste(Image.fromarray(fA[i]), (0, bar)); cv.paste(Image.fromarray(fB[i]), (W + gap, bar))
        dr = ImageDraw.Draw(cv)
        dr.text((10, 6), "PyBullet - same object & grasp, only material changes (gripper lifts)", fill=(30, 30, 30), font=FONT_S)
        dr.text((10, 28), labA, fill=(20, 120, 40), font=FONT)
        dr.text((W + gap + 10, 28), labB, fill=(170, 40, 40), font=FONT)
        ff.stdin.write(np.asarray(cv, np.uint8).tobytes())
    ff.stdin.close(); ff.wait()

    fh = subprocess.Popen(["ffmpeg", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", f"{W}x{Hh+bar}", "-framerate", "30", "-i", "-", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", "-loglevel", "error", hold_out], stdin=subprocess.PIPE)
    for i in range(len(fA)):
        cv = Image.new("RGB", (W, Hh + bar), (250, 250, 250))
        cv.paste(Image.fromarray(fA[i]), (0, bar)); dr = ImageDraw.Draw(cv)
        dr.text((10, 6), f"PyBullet - {mh[:8]} - gripper lifts the object", fill=(30, 30, 30), font=FONT_S)
        dr.text((10, 28), labA, fill=(20, 120, 40), font=FONT)
        fh.stdin.write(np.asarray(cv, np.uint8).tobytes())
    fh.stdin.close(); fh.wait()
    print(f"\n{args.matA}: {'HELD' if hA else 'DROPPED'} | {args.matB}: {'HELD' if hB else 'DROPPED'}")
    print(f"-> {out}\n-> {hold_out}")


if __name__ == "__main__":
    main()
