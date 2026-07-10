"""Throughput scan: raw mjw.step env-steps/s vs nworld and solver settings, on a
real grasping model. Isolates GPU step cost (no shake/upload)."""
import os, sys, time
os.environ.setdefault("MUJOCO_GL", "disable"); os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np, warp as wp, mujoco, mujoco_warp as mjw
sys.path.insert(0, os.path.abspath("."))
from src.experiments import resim_v2_mjx as R
from src.data import hdf5_loader as loader
wp.init()

objs = R.contact_objects(1, 32, 0)
mh, scale, V, parts, items = objs[0]
Tg = np.stack([it[1] for it in items])
print(f"object {mh[:8]} parts={len(parts)} grasps={len(items)} V={V:.3g}")


def make_xml(cone, iters, ls):
    x = R.build_xml(parts, scale, timestep=0.002)
    x = x.replace('cone="elliptic"', f'cone="{cone}"')
    x = x.replace('iterations="50"', f'iterations="{iters}"')
    x = x.replace('ls_iterations="20"', f'ls_iterations="{ls}"')
    return x


def time_steps(mjm, W, nsteps=60):
    ID = R._ids(mjm)
    mjd = mujoco.MjData(mjm)
    mjd.qpos[ID["jl_adr"]] = R.HALF_OPEN; mjd.qpos[ID["jr_adr"]] = -R.HALF_OPEN
    mujoco.mj_forward(mjm, mjd)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=W, nconmax=64, njmax=256)
    # pose worlds by repeating grasps
    idx = np.arange(W) % Tg.shape[0]
    pos = Tg[idx, :3, 3].astype(np.float32)
    quat = np.stack([R._rot_to_quat_wxyz(Tg[i, :3, :3]) for i in idx]).astype(np.float32)
    qpos = d.qpos.numpy(); qpos[:] = 0
    qpos[:, ID["jl_adr"]] = R.HALF_OPEN; qpos[:, ID["jr_adr"]] = -R.HALF_OPEN
    oq = ID["obj_qadr"]; qpos[:, oq+3] = 1
    d.qpos = wp.array(qpos, dtype=wp.float32)
    mp = d.mocap_pos.numpy(); mp[:, 0, :] = pos; d.mocap_pos = wp.array(mp, dtype=wp.vec3f)
    mq = d.mocap_quat.numpy(); mq[:, 0, :] = quat; d.mocap_quat = wp.array(mq, dtype=wp.quatf)
    c = np.zeros((W, 2), np.float32); c[:, 0] = -8; c[:, 1] = 8
    d.ctrl = wp.array(c, dtype=wp.float32)
    # warm
    mjw.step(m, d); wp.synchronize()
    t0 = time.time()
    for _ in range(nsteps):
        mjw.step(m, d)
    wp.synchronize()
    dt = time.time() - t0
    return W * nsteps / dt, dt / nsteps * 1000


print(f"\n{'cone':>10} {'iters':>5} {'nworld':>7} {'env-st/s':>11} {'ms/step':>8}")
for cone, iters, ls in [("elliptic", 50, 20), ("pyramidal", 20, 10), ("pyramidal", 10, 8)]:
    mjm = mujoco.MjModel.from_xml_string(make_xml(cone, iters, ls))
    for W in [256, 1024, 4096, 8192]:
        try:
            eps, msps = time_steps(mjm, W)
            print(f"{cone:>10} {iters:>5} {W:>7} {eps:>11.0f} {msps:>8.1f}", flush=True)
        except Exception as e:
            print(f"{cone:>10} {iters:>5} {W:>7}  ERR {repr(e)[:60]}", flush=True)
