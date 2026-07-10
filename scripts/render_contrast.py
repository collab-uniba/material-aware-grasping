"""Side-by-side render of the SAME grasp under two materials differing in ONE
property, WITH A LIFT so you actually see the object picked up:
  close -> clamp -> release -> LIFT up -> spin-shake at top -> hold.
The held material rises with the gripper; the slippery/heavy one slips out and
falls. Auto-picks a graspable object with a decisive grasp. Also writes a single
clean holding clip. MuJoCo CPU + EGL offscreen -> mp4 (does NOT use GPU physics).

  # friction (same rho=700, mu 0.70 vs 0.20):
  PYTHONPATH=. .venv/bin/python scripts/render_contrast.py --matA Cardboard --matB Paper
  # density (same-ish mu, rho 192 vs 2740):
  PYTHONPATH=. .venv/bin/python scripts/render_contrast.py --matA Foliage --matB Metal
"""
import os, sys, math, argparse, subprocess
os.environ["MUJOCO_GL"] = "egl"; os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
sys.path.insert(0, os.path.abspath("."))
import mujoco
from PIL import Image, ImageDraw, ImageFont
from src.experiments import resim_v2_mjx as R

try:
    FONT = ImageFont.load_default(size=20); FONT_S = ImageFont.load_default(size=16)
except TypeError:
    FONT = FONT_S = ImageFont.load_default()


def quat_mul(a, b):
    aw, ax, ay, az = a; bw, bx, by, bz = b
    return np.array([aw*bw-ax*bx-ay*by-az*bz, aw*bx+ax*bw+ay*bz-az*by,
                     aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw])


def axis_angle(axis, ang):
    axis = axis/(np.linalg.norm(axis)+1e-12); s = math.sin(ang/2)
    return np.array([math.cos(ang/2), axis[0]*s, axis[1]*s, axis[2]*s])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matA", default="Cardboard")  # should HOLD
    ap.add_argument("--matB", default="Paper")       # should DROP
    ap.add_argument("--object", default="auto")
    ap.add_argument("--grip", type=float, default=16.0)
    ap.add_argument("--scan-objects", type=int, default=120)
    ap.add_argument("--scan-grasps", type=int, default=14)
    ap.add_argument("--width", type=int, default=560)
    ap.add_argument("--height", type=int, default=520)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--out", default=None)
    ap.add_argument("--hold-out", default=None)
    args = ap.parse_args()
    out = args.out or f"outputs/resim_v2_mjx/grasp_contrast_{args.matA}_{args.matB}.mp4"
    hold_out = args.hold_out or f"outputs/resim_v2_mjx/grasp_hold_{args.matA}.mp4"

    P = R.material_table(); mats, raw = P["materials"], P["raw"]
    iA, iB = mats.index(args.matA), mats.index(args.matB)
    rhoA, muA = float(raw[iA, 0]), float(raw[iA, 1])
    rhoB, muB = float(raw[iB, 0]), float(raw[iB, 1])
    print(f"contrast: {args.matA}(rho={rhoA:.0f} mu={muA}) HOLD  vs  {args.matB}(rho={rhoB:.0f} mu={muB}) DROP")
    cfg = R.RolloutCfg()

    cands = R.contact_objects(args.scan_objects, args.scan_grasps, seed=1,
                              object_filter=None if args.object == "auto" else args.object)

    def extent_of(parts, scale):
        v = np.concatenate([p*scale for p in parts], 0); return float(np.linalg.norm(v.max(0)-v.min(0)))
    cands = sorted(cands, key=lambda o: extent_of(o[3], o[1]))

    def build(parts, scale):
        xml = R.build_xml(parts, scale, timestep=cfg.timestep).replace(
            '<compiler angle="radian"/>',
            f'<compiler angle="radian"/>\n  <visual><global offwidth="{args.width}" offheight="{args.height}"/></visual>')
        return mujoco.MjModel.from_xml_string(xml)

    def rollout(mjm, ID, base_m, base_I, center, extent, T, mass, mu, color, ren=None):
        objb = ID["objb"]; lift_h = float(np.clip(extent*0.9, 0.12, 0.25))
        mjm.body_mass[objb] = mass; mjm.body_inertia[objb] = base_I*(mass/base_m)
        for g in ID["obj_geoms"]:
            mjm.geom_friction[g, 0] = mu; mjm.geom_rgba[g] = color
        mjm.geom_friction[ID["lpad"], 0] = mu; mjm.geom_friction[ID["rpad"], 0] = mu
        mjm.geom_rgba[ID["lpad"]] = mjm.geom_rgba[ID["rpad"]] = [0.9, 0.75, 0.15, 1.0]
        d = mujoco.MjData(mjm); mujoco.mj_resetData(mjm, d)
        jl, jr, oq = ID["jl_adr"], ID["jr_adr"], ID["obj_qadr"]
        d.qpos[jl] = R.HALF_OPEN; d.qpos[jr] = -R.HALF_OPEN
        d.qpos[oq:oq+3] = 0.0; d.qpos[oq+3] = 1.0
        pos = T[:3, 3].astype(float); Rm = T[:3, :3].astype(float)
        quat = R._rot_to_quat_wxyz(Rm); clos = Rm[:, 0]
        d.mocap_pos[0] = pos; d.mocap_quat[0] = quat
        if hasattr(d, "eq_active"): d.eq_active[ID["pin"]] = 1
        mujoco.mj_forward(mjm, d)
        frames = []
        cam = mujoco.MjvCamera(); cam.distance = max(extent, 0.16)*2.2
        cam.azimuth = 130.0; cam.elevation = -16.0

        def emit():
            if ren is None: return
            cam.azimuth += 0.1
            cam.lookat[:] = np.array(d.mocap_pos[0]) + np.array([0, 0, -0.04])  # follow gripper
            ren.update_scene(d, cam); frames.append(ren.render().copy())

        def ctrl(fch): d.ctrl[0] = -fch; d.ctrl[1] = +fch
        f = cfg.shake_freq; dt = cfg.timestep
        # close + clamp (pinned)
        ctrl(cfg.close_force)
        for i in range(250):
            mujoco.mj_step(mjm, d); (i % args.every == 0) and emit()
        ctrl(args.grip)
        for i in range(cfg.clamp_steps):
            mujoco.mj_step(mjm, d); (i % args.every == 0) and emit()
        if hasattr(d, "eq_active"): d.eq_active[ID["pin"]] = 0
        for i in range(70):
            mujoco.mj_step(mjm, d); (i % args.every == 0) and emit()
        # LIFT up (smoothstep)
        L = 420
        for i in range(L):
            u = (i+1)/L; sm = u*u*(3-2*u)
            d.mocap_pos[0] = pos + np.array([0.0, 0.0, lift_h*sm])
            mujoco.mj_step(mjm, d); (i % args.every == 0) and emit()
        top = pos + np.array([0.0, 0.0, lift_h])
        # spin-shake at the top
        for i in range(300):
            d.mocap_pos[0] = top
            d.mocap_quat[0] = quat_mul(axis_angle(clos, cfg.shake_ang*math.sin(2*math.pi*f*i*dt)), quat)
            mujoco.mj_step(mjm, d); (i % args.every == 0) and emit()
        d.mocap_quat[0] = quat
        for i in range(140):
            d.mocap_pos[0] = top
            mujoco.mj_step(mjm, d); (i % args.every == 0) and emit()
        mujoco.mj_forward(mjm, d)
        tl = tr = False
        for c in range(d.ncon):
            pair = {d.contact[c].geom1, d.contact[c].geom2}
            if ID["lpad"] in pair and (ID["obj_geoms"] & pair): tl = True
            if ID["rpad"] in pair and (ID["obj_geoms"] & pair): tr = True
        # held = both pads touching AND the object came UP with the gripper
        lifted = d.qpos[oq+2] > pos[2] + 0.35*lift_h
        return (tl and tr and lifted and np.isfinite(d.qpos[oq+2])), frames

    # scan smaller objects first for a decisive grasp (A holds-lift, B drops)
    chosen = None
    for mh, scale, V, parts, items in cands:
        ext = extent_of(parts, scale)
        mjm = build(parts, scale); ID = R._ids(mjm)
        bm = float(mjm.body_mass[ID["objb"]]); bI = mjm.body_inertia[ID["objb"]].copy()
        center = np.concatenate([p*scale for p in parts], 0).mean(0)
        mA = float(np.clip(rhoA*V, 0.005, 5.0)); mB = float(np.clip(rhoB*V, 0.005, 5.0))
        a_drops = 0
        for gi, T, _ in items:
            hA, _ = rollout(mjm, ID, bm, bI, center, ext, T, mA, muA, [0, 0, 0, 1])
            if not hA:                       # grippy can't lift -> not decisive here
                a_drops += 1
                if a_drops >= 3:             # object too big/awkward to lift; skip it
                    break
                continue
            hB, _ = rollout(mjm, ID, bm, bI, center, ext, T, mB, muB, [0, 0, 0, 1])
            if not hB:
                chosen = (mh, scale, V, parts, ext, center, mjm, ID, bm, bI, gi, T, mA, mB)
                print(f"  picked {mh[:8]} ({ext*100:.0f}cm) grasp {gi}: {args.matA}=LIFT&HOLD {args.matB}=drop")
                break
        if chosen: break
        print(f"  {mh[:8]} ({ext*100:.0f}cm): no decisive grasp")
    if chosen is None:
        raise SystemExit("no decisive grasp found; try other materials/objects")

    mh, scale, V, parts, ext, center, mjm, ID, bm, bI, gi, T, mA, mB = chosen
    ren = mujoco.Renderer(mjm, args.height, args.width)
    hA, fA = rollout(mjm, ID, bm, bI, center, ext, T, mA, muA, [0.20, 0.70, 0.35, 1.0], ren)
    hB, fB = rollout(mjm, ID, bm, bI, center, ext, T, mB, muB, [0.85, 0.30, 0.30, 1.0], ren)
    n = min(len(fA), len(fB))
    W, Hh, gap, bar = args.width, args.height, 8, 56
    OW = 2*W+gap
    os.makedirs(os.path.dirname(out), exist_ok=True)
    labA = f"{args.matA}:  rho={rhoA:.0f}  mu={muA:.2f}  ->  {'HELD' if hA else 'DROPPED'}"
    labB = f"{args.matB}:  rho={rhoB:.0f}  mu={muB:.2f}  ->  {'HELD' if hB else 'DROPPED'}"

    def encode(path, frames, width, labels):
        ff = subprocess.Popen(["ffmpeg", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{width}x{Hh+bar}", "-framerate", "30", "-i", "-", "-c:v", "libx264",
            "-pix_fmt", "yuv420p", "-loglevel", "error", path], stdin=subprocess.PIPE)
        for fr in frames:
            ff.stdin.write(fr.tobytes())
        ff.stdin.close(); ff.wait()

    comb = []
    for i in range(n):
        cv = Image.new("RGB", (OW, Hh+bar), (250, 250, 250))
        cv.paste(Image.fromarray(fA[i]), (0, bar)); cv.paste(Image.fromarray(fB[i]), (W+gap, bar))
        dr = ImageDraw.Draw(cv)
        dr.text((10, 6), "same object & grasp - only the material changes  (gripper lifts)", fill=(30, 30, 30), font=FONT_S)
        dr.text((10, 28), labA, fill=(20, 120, 40), font=FONT)
        dr.text((W+gap+10, 28), labB, fill=(170, 40, 40), font=FONT)
        comb.append(np.asarray(cv, np.uint8))
    encode(out, comb, OW, None)

    holdf = []
    for i in range(len(fA)):
        cv = Image.new("RGB", (W, Hh+bar), (250, 250, 250))
        cv.paste(Image.fromarray(fA[i]), (0, bar)); dr = ImageDraw.Draw(cv)
        dr.text((10, 6), f"object {mh[:8]} - grasp lifts the object", fill=(30, 30, 30), font=FONT_S)
        dr.text((10, 28), labA, fill=(20, 120, 40), font=FONT)
        holdf.append(np.asarray(cv, np.uint8))
    encode(hold_out, holdf, W, None)
    ren.close()
    print(f"\n{args.matA}: {'HELD' if hA else 'DROPPED'} | {args.matB}: {'HELD' if hB else 'DROPPED'}")
    print(f"-> {out}")
    print(f"-> {hold_out}")


if __name__ == "__main__":
    main()
