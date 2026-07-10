"""Offscreen render (EGL, headless) of ONE grasp rollout in MuJoCo CPU — same
model/protocol as resim_v2_mjx, single world — encoded to mp4 via ffmpeg.
Does NOT use the GPU physics (won't disturb a running build).

  PYTHONPATH=. .venv/bin/python scripts/render_grasp.py --object 104221f8 --material Wood
"""
import os, sys, math, argparse, subprocess
os.environ["MUJOCO_GL"] = "egl"
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
sys.path.insert(0, os.path.abspath("."))
import mujoco
from src.experiments import resim_v2_mjx as R
from src.data import hdf5_loader as loader


def quat_mul(a, b):  # wxyz
    aw, ax, ay, az = a; bw, bx, by, bz = b
    return np.array([aw*bw-ax*bx-ay*by-az*bz, aw*bx+ax*bw+ay*bz-az*by,
                     aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw])


def axis_angle(axis, ang):  # wxyz
    axis = axis/(np.linalg.norm(axis)+1e-12); s = math.sin(ang/2)
    return np.array([math.cos(ang/2), axis[0]*s, axis[1]*s, axis[2]*s])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object", default="104221f8")
    ap.add_argument("--gi", type=int, default=-1, help="grasp index; -1 = first contact grasp")
    ap.add_argument("--material", default="Wood")
    ap.add_argument("--grip", type=float, default=16.0)
    ap.add_argument("--width", type=int, default=720)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--every", type=int, default=6, help="render 1 frame every N steps")
    ap.add_argument("--out", default="outputs/resim_v2_mjx/grasp_render.mp4")
    args = ap.parse_args()

    objs = R.contact_objects(1, 8, seed=0, object_filter=args.object)
    if not objs:
        raise SystemExit(f"no object matching {args.object} with vhacd+contacts")
    mh, scale, V, parts, items = objs[0]
    gi, T, _ = items[0] if args.gi < 0 else next((it for it in items if it[0] == args.gi), items[0])
    P = R.material_table(); mats, raw = P["materials"], P["raw"]
    mi = mats.index(args.material)
    rho, mu = float(raw[mi, 0]), float(raw[mi, 1])
    mass = float(np.clip(rho * V, 0.005, 5.0))
    print(f"render {mh[:8]} grasp {gi} | {args.material} rho={rho} mu={mu} mass={mass:.3f}kg | grip={args.grip}N")

    cfg = R.RolloutCfg()
    xml = R.build_xml(parts, scale, timestep=cfg.timestep)
    xml = xml.replace('<compiler angle="radian"/>',
                      f'<compiler angle="radian"/>\n  <visual><global offwidth="{args.width}" '
                      f'offheight="{args.height}"/></visual>')
    mjm = mujoco.MjModel.from_xml_string(xml)
    ID = R._ids(mjm)
    # per-material model params (single world: edit model arrays directly)
    objb = ID["objb"]
    m0 = mjm.body_mass[objb]
    mjm.body_inertia[objb] *= (mass / m0); mjm.body_mass[objb] = mass
    for g in ID["obj_geoms"]:
        mjm.geom_friction[g, 0] = mu
        mjm.geom_rgba[g] = [0.30, 0.55, 0.95, 1.0]      # object = blue
    mjm.geom_friction[ID["lpad"], 0] = mu; mjm.geom_friction[ID["rpad"], 0] = mu
    mjm.geom_rgba[ID["lpad"]] = mjm.geom_rgba[ID["rpad"]] = [0.95, 0.75, 0.15, 1.0]  # pads = amber

    d = mujoco.MjData(mjm)
    jl, jr, oq = ID["jl_adr"], ID["jr_adr"], ID["obj_qadr"]
    d.qpos[jl] = R.HALF_OPEN; d.qpos[jr] = -R.HALF_OPEN
    d.qpos[oq:oq+3] = 0.0; d.qpos[oq+3] = 1.0
    pos = T[:3, 3].astype(float); Rm = T[:3, :3].astype(float)
    quat = R._rot_to_quat_wxyz(Rm); approach = Rm[:, 2]; closing = Rm[:, 0]
    d.mocap_pos[0] = pos; d.mocap_quat[0] = quat
    if hasattr(d, "eq_active"):
        d.eq_active[ID["pin"]] = 1
    mujoco.mj_forward(mjm, d)

    # camera framing object + gripper
    allv = np.concatenate([p*scale for p in parts], 0)
    center = allv.mean(0); extent = float(np.linalg.norm(allv.max(0)-allv.min(0)))
    cam = mujoco.MjvCamera()
    cam.lookat[:] = 0.5*(center + pos)
    cam.distance = max(extent, 0.25) * 1.9
    cam.azimuth = 130.0; cam.elevation = -18.0

    ren = mujoco.Renderer(mjm, args.height, args.width)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
         "-video_size", f"{args.width}x{args.height}", "-framerate", "30",
         "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-loglevel", "error", args.out],
        stdin=subprocess.PIPE)

    def emit():
        cam.azimuth += 0.15   # slow orbit
        ren.update_scene(d, cam); ff.stdin.write(ren.render().tobytes())

    def ctrl(force):
        d.ctrl[0] = -force; d.ctrl[1] = +force

    f = cfg.shake_freq; dt = cfg.timestep
    # close (pinned)
    ctrl(cfg.close_force)
    for i in range(cfg.close_steps):
        mujoco.mj_step(mjm, d)
        if i % args.every == 0: emit()
    # clamp (pinned) then release
    ctrl(args.grip)
    for i in range(cfg.clamp_steps):
        mujoco.mj_step(mjm, d)
        if i % args.every == 0: emit()
    if hasattr(d, "eq_active"):
        d.eq_active[ID["pin"]] = 0
    for i in range(cfg.settle_steps):
        mujoco.mj_step(mjm, d)
        if i % args.every == 0: emit()
    # linear shake
    for i in range(cfg.shake_steps):
        d.mocap_pos[0] = pos + approach * (cfg.shake_lin * math.sin(2*math.pi*f*i*dt))
        mujoco.mj_step(mjm, d)
        if i % args.every == 0: emit()
    d.mocap_pos[0] = pos
    # angular shake
    for i in range(cfg.shake_steps):
        ang = cfg.shake_ang * math.sin(2*math.pi*f*i*dt)
        d.mocap_quat[0] = quat_mul(axis_angle(closing, ang), quat)
        mujoco.mj_step(mjm, d)
        if i % args.every == 0: emit()
    d.mocap_quat[0] = quat
    for i in range(cfg.final_settle):
        mujoco.mj_step(mjm, d)
        if i % args.every == 0: emit()

    # verdict
    mujoco.mj_forward(mjm, d)
    tl = tr = False
    for c in range(d.ncon):
        g1, g2 = d.contact[c].geom1, d.contact[c].geom2
        pair = {g1, g2}
        if ID["lpad"] in pair and (ID["obj_geoms"] & pair): tl = True
        if ID["rpad"] in pair and (ID["obj_geoms"] & pair): tr = True
    held = tl and tr and np.isfinite(d.qpos[oq+2])
    ff.stdin.close(); ff.wait(); ren.close()
    print(f"RESULT: {'HELD' if held else 'DROPPED'} (obj final z={d.qpos[oq+2]:+.3f})  -> {args.out}")


if __name__ == "__main__":
    main()
