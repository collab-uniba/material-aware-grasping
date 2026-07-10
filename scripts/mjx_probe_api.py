"""Probe mujoco_warp 3.9.0.1: put_model/put_data signatures, Model field shapes,
per-world model-param support, contact data layout, mocap, equality (weld)."""
import os, inspect
os.environ.setdefault("MUJOCO_GL", "disable")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import warp as wp
import mujoco
import mujoco_warp as mjwarp
wp.init()

print("=== signatures ===")
for fn in ("put_model", "put_data", "make_data", "step"):
    try:
        print(fn, inspect.signature(getattr(mjwarp, fn)))
    except Exception as e:
        print(fn, "sig err", e)

XML = """
<mujoco>
  <option timestep="0.004166667" iterations="100" integrator="Euler" cone="pyramidal" solver="Newton"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1"/>
    <body name="lo" pos="0 0 0.05">
      <freejoint/>
      <geom name="g_lo" type="box" size="0.05 0.05 0.05" mass="0.2" friction="0.6 0.003 0.001" solref="0.01 1" solimp="0.9 0.95 0.001"/>
    </body>
    <body name="hi" pos="0 0 0.151">
      <freejoint/>
      <geom name="g_hi" type="box" size="0.05 0.05 0.05" mass="0.2" friction="0.6 0.003 0.001"/>
    </body>
    <body name="mocaptgt" mocap="true" pos="0 0 0.5"/>
    <body name="tracked" pos="0.5 0 0.5">
      <freejoint/>
      <geom name="g_tr" type="sphere" size="0.03" mass="0.1"/>
    </body>
  </worldbody>
  <equality>
    <weld name="pin" body1="tracked" body2="mocaptgt" active="true"/>
  </equality>
</mujoco>
"""
mjm = mujoco.MjModel.from_xml_string(XML)
mjd = mujoco.MjData(mjm)
mujoco.mj_forward(mjm, mjd)
print("\n=== mjm sizes === ngeom", mjm.ngeom, "nbody", mjm.nbody, "neq", mjm.neq,
      "nmocap", mjm.nmocap, "nq", mjm.nq, "nv", mjm.nv)
print("geom names:", [mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_GEOM, i) for i in range(mjm.ngeom)])

N = 8
m = mjwarp.put_model(mjm)
d = mjwarp.put_data(mjm, mjd, nworld=N)
print("\n=== Model field shapes (shared) ===")
for f in ("geom_friction", "body_mass", "geom_solref", "geom_solimp", "body_inertia",
          "dof_frictionloss", "geom_rgba", "opt"):
    v = getattr(m, f, None)
    if v is None:
        print(f, "MISSING"); continue
    try:
        print(f, "shape", tuple(v.shape), "dtype", v.dtype, "device", v.device)
    except Exception:
        print(f, "->", type(v))

print("\n=== Data per-world fields ===")
for f in ("nworld", "ncon", "qpos", "qvel", "ctrl", "mocap_pos", "mocap_quat",
          "eq_active", "contact", "xpos"):
    v = getattr(d, f, None)
    if v is None:
        print(f, "MISSING"); continue
    if f == "contact":
        print("contact fields:", [a for a in dir(v) if not a.startswith("_")]); continue
    try:
        print(f, "shape", tuple(v.shape), "dtype", v.dtype)
    except Exception:
        print(f, "->", repr(v)[:80])

# ---- Per-world model param test: can geom_friction / body_mass vary per world? ----
print("\n=== per-world model param probe ===")
gf = m.geom_friction
print("geom_friction ndim", gf.ndim, "shape", tuple(gf.shape))
print("body_mass ndim", m.body_mass.ndim, "shape", tuple(m.body_mass.shape))
# Try: does put_model/put_data expose a way to batch model fields? Check if assigning
# a (N, ngeom, 3) array is accepted, or if there is a documented DR pattern.
try:
    host = gf.numpy()
    print("geom_friction host shape", host.shape, "sample row", host.reshape(-1, host.shape[-1])[0])
except Exception as e:
    print("gf.numpy err", e)

# ---- step a few; read contacts ----
print("\n=== contact read after settle ===")
for _ in range(300):
    mjwarp.step(m, d)
wp.synchronize()
con = d.contact
ncon = d.ncon.numpy()
print("d.ncon ->", ncon, "shape", ncon.shape)
for a in ("geom", "dist", "worldid", "pos", "dim", "efc_address"):
    v = getattr(con, a, None)
    if v is None:
        print("contact.", a, "MISSING"); continue
    try:
        arr = v.numpy()
        print("contact.", a, "shape", arr.shape, "dtype", arr.dtype)
    except Exception as e:
        print("contact.", a, "err", e)
# show first active contacts
try:
    nc = int(ncon.reshape(-1)[0])
    g = con.geom.numpy(); dist = con.dist.numpy()
    wid = con.worldid.numpy() if getattr(con, "worldid", None) is not None else None
    print("first 8 contacts: geom pairs", g[:8].tolist())
    print("                  dist", np.round(dist[:8], 5).tolist())
    if wid is not None:
        print("                  worldid", wid[:8].tolist())
    print("total active contacts (ncon[0])", nc)
except Exception as e:
    print("contact dump err", e)

# ---- mocap + weld test ----
print("\n=== mocap/eq_active ===")
print("eq_active shape", tuple(d.eq_active.shape), "vals", d.eq_active.numpy().reshape(N, -1)[0])
print("mocap_pos shape", tuple(d.mocap_pos.shape))
print("OK")
