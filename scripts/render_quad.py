"""2x2 comparison video: the SAME object+grasp simulated in BOTH engines, under a
LIGHT material (holds) and a HEAVY material (drops), with a lift.
Rows = engine (MuJoCo / PyBullet), Cols = material (light / heavy).

  PYTHONPATH=. .venv/bin/python scripts/render_quad.py --light Foliage --heavy Metal
"""
import os, sys, math, argparse, subprocess
os.environ["MUJOCO_GL"] = "egl"; os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
sys.path.insert(0, os.path.abspath("."))
import mujoco
import pybullet as p
from PIL import Image, ImageDraw, ImageFont
from src.experiments import resim_v2_mjx as RX
from src.experiments import resim_v2 as RC
from src.experiments import resim_spike as RS

try:
    FONT = ImageFont.load_default(size=18); FONT_S = ImageFont.load_default(size=15)
except TypeError:
    FONT = FONT_S = ImageFont.load_default()
HALF_OPEN = RS.HALF_OPEN
cfg = RX.RolloutCfg()
GRIP = 12.0   # set from --grip in main (a bit below the calibrated 16 so BOTH engines discriminate)


def qmul(a, b):
    aw, ax, ay, az = a; bw, bx, by, bz = b
    return np.array([aw*bw-ax*bx-ay*by-az*bz, aw*bx+ax*bw+ay*bz-az*by,
                     aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw])


def aa(axis, ang):
    axis = axis/(np.linalg.norm(axis)+1e-12); s = math.sin(ang/2)
    return np.array([math.cos(ang/2), axis[0]*s, axis[1]*s, axis[2]*s])


# ---------------- MuJoCo (CPU mj_step, EGL render) ----------------
def mj_roll(mjm, ID, bm, bI, ext, T, mass, mu, color, ren=None, W=480, H=460):
    objb = ID["objb"]; lift_h = float(np.clip(ext*0.9, 0.12, 0.25))
    mjm.body_mass[objb] = mass; mjm.body_inertia[objb] = bI*(mass/bm)
    for g in ID["obj_geoms"]:
        mjm.geom_friction[g, 0] = mu; mjm.geom_rgba[g] = color
    mjm.geom_friction[ID["lpad"], 0] = mu; mjm.geom_friction[ID["rpad"], 0] = mu
    mjm.geom_rgba[ID["lpad"]] = mjm.geom_rgba[ID["rpad"]] = [0.9, 0.75, 0.15, 1]
    d = mujoco.MjData(mjm); mujoco.mj_resetData(mjm, d)
    jl, jr, oq = ID["jl_adr"], ID["jr_adr"], ID["obj_qadr"]
    d.qpos[jl] = HALF_OPEN; d.qpos[jr] = -HALF_OPEN; d.qpos[oq+3] = 1
    pos = T[:3, 3].astype(float); Rm = T[:3, :3].astype(float)
    quat = RX._rot_to_quat_wxyz(Rm); clos = Rm[:, 0]
    d.mocap_pos[0] = pos; d.mocap_quat[0] = quat
    if hasattr(d, "eq_active"): d.eq_active[ID["pin"]] = 1
    mujoco.mj_forward(mjm, d)
    frames = []; cam = mujoco.MjvCamera(); cam.distance = max(ext, 0.16)*2.2
    cam.azimuth = 130.0; cam.elevation = -16.0

    def emit():
        if ren is None: return
        cam.azimuth += 0.1; cam.lookat[:] = np.array(d.mocap_pos[0])+[0, 0, -0.04]
        ren.update_scene(d, cam); frames.append(ren.render().copy())

    def ctrl(fc): d.ctrl[0] = -fc; d.ctrl[1] = fc
    ev = 5; f = cfg.shake_freq; dt = cfg.timestep
    ctrl(cfg.close_force)
    for i in range(250): mujoco.mj_step(mjm, d); (i % ev == 0) and emit()
    ctrl(GRIP)
    for i in range(cfg.clamp_steps): mujoco.mj_step(mjm, d); (i % ev == 0) and emit()
    if hasattr(d, "eq_active"): d.eq_active[ID["pin"]] = 0
    for i in range(70): mujoco.mj_step(mjm, d); (i % ev == 0) and emit()
    L = 420                             # moderate lift (stable)
    for i in range(L):
        u = (i+1)/L; d.mocap_pos[0] = pos+[0, 0, lift_h*u*u*(3-2*u)]
        mujoco.mj_step(mjm, d); (i % ev == 0) and emit()
    top = pos+np.array([0, 0, lift_h])
    for i in range(300):
        d.mocap_pos[0] = top; d.mocap_quat[0] = qmul(aa(clos, cfg.shake_ang*math.sin(2*math.pi*f*i*dt)), quat)
        mujoco.mj_step(mjm, d); (i % ev == 0) and emit()
    d.mocap_quat[0] = quat
    for i in range(140): d.mocap_pos[0] = top; mujoco.mj_step(mjm, d); (i % ev == 0) and emit()
    mujoco.mj_forward(mjm, d)
    tl = tr = False
    for c in range(d.ncon):
        pr = {d.contact[c].geom1, d.contact[c].geom2}
        if ID["lpad"] in pr and (ID["obj_geoms"] & pr): tl = True
        if ID["rpad"] in pr and (ID["obj_geoms"] & pr): tr = True
    held = bool(tl and tr and d.qpos[oq+2] > pos[2]+0.35*lift_h)
    return held, frames


# ---------------- PyBullet (CPU, TINY render) ----------------
def pb_roll(URDF, mh, scale, T, mass, mu, color, capture=False, W=480, H=460):
    p.resetSimulation(); p.setGravity(0, 0, -9.81)
    p.setPhysicsEngineParameter(numSolverIterations=200, fixedTimeStep=1/240.0, numSubSteps=4)
    body = RC._load_object_grav(mh, scale, mass, mu, restitution=0.0)
    if body is None: return None, []
    p.changeVisualShape(body, -1, rgbaColor=color)
    ab = p.getAABB(body); ext = float(np.linalg.norm(np.array(ab[1])-np.array(ab[0])))
    lift_h = float(np.clip(ext*0.9, 0.12, 0.25))
    R = np.asarray(T[:3, :3], float); pos = np.asarray(T[:3, 3], float)
    quat = RS._rot_to_quat(R); clos = R[:, 0]
    gid = p.loadURDF(URDF, basePosition=pos.tolist(), baseOrientation=quat)
    for j in (0, 1): p.changeDynamics(gid, j, lateralFriction=float(mu), spinningFriction=0.003)
    p.changeVisualShape(gid, 0, rgbaColor=[0.9, 0.75, 0.15, 1]); p.changeVisualShape(gid, 1, rgbaColor=[0.9, 0.75, 0.15, 1])
    p.resetJointState(gid, 0, HALF_OPEN); p.resetJointState(gid, 1, -HALF_OPEN)
    cid = p.createConstraint(gid, -1, -1, -1, p.JOINT_FIXED, [0, 0, 0], [0, 0, 0], pos.tolist(), childFrameOrientation=quat)
    p.changeConstraint(cid, pos.tolist(), jointChildFrameOrientation=quat, maxForce=1e4)
    pin = p.createConstraint(body, -1, -1, -1, p.JOINT_FIXED, [0, 0, 0], [0, 0, 0], [0, 0, 0])
    pm = p.computeProjectionMatrixFOV(55, W/H, 0.02, 6); frames = []; yaw = [130.0]

    def cap(tg):
        if not capture: return
        yaw[0] += 0.1
        vm = p.computeViewMatrixFromYawPitchRoll([float(tg[0]), float(tg[1]), float(tg[2])-0.04], max(ext, 0.16)*2.2, yaw[0], -16, 0, 2)
        _, _, rgba, _, _ = p.getCameraImage(W, H, vm, pm, renderer=p.ER_TINY_RENDERER, flags=p.ER_NO_SEGMENTATION_MASK)
        frames.append(np.reshape(rgba, (H, W, 4))[:, :, :3].astype(np.uint8).copy())

    def tch():
        return (len(p.getContactPoints(bodyA=body, bodyB=gid, linkIndexB=0)) > 0,
                len(p.getContactPoints(bodyA=body, bodyB=gid, linkIndexB=1)) > 0)
    ev = 5
    for i in range(300):
        cL, cR = tch()
        p.setJointMotorControl2(gid, 0, p.VELOCITY_CONTROL, targetVelocity=0 if cL else -0.02, force=max(GRIP, 5))
        p.setJointMotorControl2(gid, 1, p.VELOCITY_CONTROL, targetVelocity=0 if cR else 0.02, force=max(GRIP, 5))
        p.stepSimulation(); (i % ev == 0) and cap(pos)

    def rec():
        ql = p.getJointState(gid, 0)[0]; qr = p.getJointState(gid, 1)[0]
        p.setJointMotorControl2(gid, 0, p.POSITION_CONTROL, targetPosition=ql-0.003, force=GRIP)
        p.setJointMotorControl2(gid, 1, p.POSITION_CONTROL, targetPosition=qr+0.003, force=GRIP)
    for i in range(80): rec(); p.stepSimulation(); (i % ev == 0) and cap(pos)
    p.removeConstraint(pin)
    for i in range(70): rec(); p.stepSimulation(); (i % ev == 0) and cap(pos)
    L = 420                             # moderate lift (stable)
    for i in range(L):
        u = (i+1)/L; tg = pos+np.array([0, 0, lift_h*u*u*(3-2*u)])
        p.changeConstraint(cid, tg.tolist(), jointChildFrameOrientation=quat, maxForce=500)
        rec(); p.stepSimulation(); (i % ev == 0) and cap(tg)
    top = pos+np.array([0, 0, lift_h])
    for i in range(300):
        ang = cfg.shake_ang*math.sin(2*math.pi*1.0*i/240.0); dq = RS._axis_angle_quat(clos, ang)
        _, orn = p.multiplyTransforms([0, 0, 0], dq, [0, 0, 0], quat)
        p.changeConstraint(cid, top.tolist(), jointChildFrameOrientation=orn, maxForce=500)
        rec(); p.stepSimulation(); (i % ev == 0) and cap(top)
    for i in range(140):
        p.changeConstraint(cid, top.tolist(), jointChildFrameOrientation=quat, maxForce=500)
        rec(); p.stepSimulation(); (i % ev == 0) and cap(top)
    tl, tr = tch(); objz = p.getBasePositionAndOrientation(body)[0][2]
    held = bool(tl and tr and objz > 0.35*lift_h)
    return held, frames


def resample(frames, n):
    if not frames: return [np.zeros((1, 1, 3), np.uint8)]*n
    idx = np.linspace(0, len(frames)-1, n).round().astype(int)
    return [frames[i] for i in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--light", default="Foliage"); ap.add_argument("--heavy", default="Metal")
    ap.add_argument("--scan-objects", type=int, default=70); ap.add_argument("--scan-grasps", type=int, default=12)
    ap.add_argument("--cw", type=int, default=480); ap.add_argument("--ch", type=int, default=440)
    ap.add_argument("--grip", type=float, default=12.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    global GRIP; GRIP = args.grip
    out = args.out or f"outputs/resim_v2_mjx/quad_{args.light}_{args.heavy}.mp4"
    W, H = args.cw, args.ch
    P = RX.material_table(); mats, raw = P["materials"], P["raw"]
    iL, iH = mats.index(args.light), mats.index(args.heavy)
    rhoL, muL = float(raw[iL, 0]), float(raw[iL, 1]); rhoH, muH = float(raw[iH, 0]), float(raw[iH, 1])
    print(f"[quad] {args.light}(rho{rhoL:.0f}) vs {args.heavy}(rho{rhoH:.0f}); searching doubly-decisive grasp")

    cands = RX.contact_objects(args.scan_objects, args.scan_grasps, seed=1)
    def ext_of(parts, s): v = np.concatenate([q*s for q in parts], 0); return float(np.linalg.norm(v.max(0)-v.min(0)))
    cands = sorted(cands, key=lambda o: ext_of(o[3], o[1]))
    p.connect(p.DIRECT); URDF = RS._gripper_urdf()

    chosen = None; fallback = None
    for mh, scale, V, parts, items in cands:
        ext = ext_of(parts, scale)
        xml = RX.build_xml(parts, scale, timestep=cfg.timestep).replace(
            '<compiler angle="radian"/>', f'<compiler angle="radian"/>\n  <visual><global offwidth="{W}" offheight="{H}"/></visual>')
        mjm = mujoco.MjModel.from_xml_string(xml); ID = RX._ids(mjm)
        bm = float(mjm.body_mass[ID["objb"]]); bI = mjm.body_inertia[ID["objb"]].copy()
        mL = float(np.clip(rhoL*V, 0.005, 5)); mH = float(np.clip(rhoH*V, 0.005, 5))
        a_drops = 0
        for gi, T, _ in items:
            mjL, _ = mj_roll(mjm, ID, bm, bI, ext, T, mL, muL, [0, 0, 0, 1])
            if not mjL:
                a_drops += 1
                if a_drops >= 3: break
                continue
            mjH, _ = mj_roll(mjm, ID, bm, bI, ext, T, mH, muH, [0, 0, 0, 1])
            if not mjH:                      # MuJoCo decisive on this grasp
                pbL, _ = pb_roll(URDF, mh, scale, T, mL, muL, [0, 0, 0, 1])
                pbH, _ = pb_roll(URDF, mh, scale, T, mH, muH, [0, 0, 0, 1])
                if fallback is None:
                    fallback = (mh, scale, V, ext, mjm, ID, bm, bI, gi, T, mL, mH)
                if pbL and not pbH:
                    chosen = (mh, scale, V, ext, mjm, ID, bm, bI, gi, T, mL, mH)
                    print(f"  doubly-decisive: {mh[:8]} grasp {gi}")
                    break
        if chosen: break
    if chosen is None:
        if fallback is None: raise SystemExit("no decisive grasp found")
        print("  no doubly-decisive grasp; using MuJoCo-decisive grasp (PyBullet shown as-is)")
        chosen = fallback
    mh, scale, V, ext, mjm, ID, bm, bI, gi, T, mL, mH = chosen

    ren = mujoco.Renderer(mjm, H, W)
    print("  rendering 4 panels...")
    mjL, fmjL = mj_roll(mjm, ID, bm, bI, ext, T, mL, muL, [0.20, 0.70, 0.35, 1], ren, W, H)
    mjH, fmjH = mj_roll(mjm, ID, bm, bI, ext, T, mH, muH, [0.85, 0.30, 0.30, 1], ren, W, H)
    ren.close()
    pbL, fpbL = pb_roll(URDF, mh, scale, T, mL, muL, [0.20, 0.70, 0.35, 1], capture=True, W=W, H=H)
    pbH, fpbH = pb_roll(URDF, mh, scale, T, mH, muH, [0.85, 0.30, 0.30, 1], capture=True, W=W, H=H)
    p.disconnect()

    N = 220
    fmjL, fmjH, fpbL, fpbH = (resample(x, N) for x in (fmjL, fmjH, fpbL, fpbH))
    lab = 26; gap = 6; topbar = 30
    cellH = H + lab
    GW = 2*W + gap; GH = topbar + 2*cellH + gap
    os.makedirs(os.path.dirname(out), exist_ok=True)
    ff = subprocess.Popen(["ffmpeg", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", f"{GW}x{GH}", "-framerate", "30", "-i", "-", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", "-loglevel", "error", out], stdin=subprocess.PIPE)
    res = lambda h: 'HELD' if h else 'DROPPED'
    cells = [(0, 0, fmjL, f"MuJoCo  {args.light}  ->  {res(mjL)}", (20, 120, 40)),
             (1, 0, fmjH, f"MuJoCo  {args.heavy}  ->  {res(mjH)}", (170, 40, 40)),
             (0, 1, fpbL, f"PyBullet  {args.light}  ->  {res(pbL)}", (20, 120, 40)),
             (1, 1, fpbH, f"PyBullet  {args.heavy}  ->  {res(pbH)}", (170, 40, 40))]
    for i in range(N):
        cv = Image.new("RGB", (GW, GH), (248, 248, 248)); dr = ImageDraw.Draw(cv)
        dr.text((8, 8), f"same object & grasp - rows=engine, cols=material (rho L={rhoL:.0f} vs H={rhoH:.0f})", fill=(20, 20, 20), font=FONT_S)
        for col, row, fr, txt, colr in cells:
            x = col*(W+gap); y = topbar + row*(cellH+gap)
            im = fr[i]
            if im.shape[:2] != (H, W):
                im = np.asarray(Image.fromarray(im).resize((W, H)))
            cv.paste(Image.fromarray(im), (x, y+lab))
            dr.text((x+8, y+5), txt, fill=colr, font=FONT)
        ff.stdin.write(np.asarray(cv, np.uint8).tobytes())
    ff.stdin.close(); ff.wait()
    print(f"\nMuJoCo: {args.light}={res(mjL)} {args.heavy}={res(mjH)} | PyBullet: {args.light}={res(pbL)} {args.heavy}={res(pbH)}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
