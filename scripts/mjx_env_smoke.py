"""GPU env de-risk: Warp init, mujoco_warp API + a trivial batched step.

NOTE: JAX/XLA cannot init on this H200-70C vGPU (no CUDA VMM support). We force
JAX to CPU so any incidental import doesn't abort; the WARP backend uses cudaMalloc
(not VMM) so it should run on the vGPU. This is the whole point of MJX-WARP here.
"""
import os, sys, time
os.environ.setdefault("MUJOCO_GL", "disable")  # headless, no rendering
os.environ.setdefault("JAX_PLATFORMS", "cpu")  # keep jax off the vGPU (VMM unsupported)

print("=== WARP ===", flush=True)
import warp as wp
wp.init()
print("warp", wp.__version__, flush=True)
print("cuda devices:", wp.get_cuda_devices(), flush=True)

print("\n=== mujoco_warp API ===", flush=True)
import mujoco
import mujoco_warp as mjwarp
print("mujoco", mujoco.__version__, flush=True)
pub = [a for a in dir(mjwarp) if not a.startswith("_")]
print("public symbols:", pub, flush=True)

# Trivial model: a free box falling under gravity, batched.
XML = """
<mujoco>
  <option timestep="0.004166667" iterations="50" integrator="Euler" cone="pyramidal"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" pos="0 0 0"/>
    <body name="box" pos="0 0 0.5">
      <freejoint/>
      <geom name="b" type="box" size="0.05 0.05 0.05" mass="0.1" friction="0.6 0.003 0.001"/>
    </body>
  </worldbody>
</mujoco>
"""
mjm = mujoco.MjModel.from_xml_string(XML)
mjd = mujoco.MjData(mjm)
mujoco.mj_forward(mjm, mjd)
print("\nMjModel nq", mjm.nq, "nv", mjm.nv, "ngeom", mjm.ngeom, flush=True)

N = 2048
print(f"\nput_model / put_data nworld={N} ...", flush=True)
t0 = time.time()
m = mjwarp.put_model(mjm)
try:
    d = mjwarp.put_data(mjm, mjd, nworld=N)
except TypeError as e:
    print("put_data nworld kw failed:", e, "-> trying positional", flush=True)
    d = mjwarp.put_data(mjm, mjd, N)
print("put_* done in %.2fs" % (time.time() - t0), flush=True)
print("d.nworld" , getattr(d, "nworld", "?"), flush=True)

print("\nfirst step (JIT warm-up)...", flush=True)
t0 = time.time()
mjwarp.step(m, d)
wp.synchronize()
print("warm step %.2fs" % (time.time() - t0), flush=True)

print("\ntiming 200 steps...", flush=True)
t0 = time.time()
for _ in range(200):
    mjwarp.step(m, d)
wp.synchronize()
dt = time.time() - t0
sps = 200 * N / dt
print("200 steps x %d worlds in %.3fs => %.3e env-steps/s" % (N, dt, sps), flush=True)

# read back qpos z to confirm it fell
qpos = d.qpos.numpy()  # (nworld, nq) expected
print("\nqpos shape", qpos.shape, flush=True)
print("box z (first 5 worlds):", qpos[:5, 2] if qpos.ndim == 2 else qpos, flush=True)
print("\nOK", flush=True)
