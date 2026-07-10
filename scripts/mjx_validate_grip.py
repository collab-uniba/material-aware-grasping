"""Validate CORE grip physics in mujoco_warp on a box object, batched, per-world
mass/friction. Checks: (a) which gripper-base pattern compiles, (b) per-world model
params take effect, (c) hold is monotone vs mass (heavy drops) and vs friction,
(d) contact reading via d.contact. No mesh, no shake yet."""
import os
os.environ.setdefault("MUJOCO_GL", "disable")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import warp as wp
import mujoco
import mujoco_warp as mjw
wp.init()

G = 9.81
HALF_OPEN = 0.04
# pad geometry (gripper frame): pads span approach-z [0.066,0.112], at +/-x, thin in x
PAD = dict(hx=0.002, hy=0.01, hz=0.023, z=0.089)


def gripper_bodies(pattern):
    """Return XML for the gripper subtree under worldbody. Two patterns to test."""
    fingers = f"""
      <body name="lfinger" pos="0 0 {PAD['z']}">
        <joint name="jl" type="slide" axis="1 0 0" range="0 0.05" damping="150"/>
        <geom name="lpad" type="box" size="{PAD['hx']} {PAD['hy']} {PAD['hz']}" pos="0 0 0"
              contype="2" conaffinity="1" friction="0.6 0.003 0.0001" mass="0.05"/>
      </body>
      <body name="rfinger" pos="0 0 {PAD['z']}">
        <joint name="jr" type="slide" axis="1 0 0" range="-0.05 0" damping="150"/>
        <geom name="rpad" type="box" size="{PAD['hx']} {PAD['hy']} {PAD['hz']}" pos="0 0 0"
              contype="2" conaffinity="1" friction="0.6 0.003 0.0001" mass="0.05"/>
      </body>"""
    palm_geom = ('<geom name="palm" type="box" size="0.015 0.015 0.033" pos="0 0 0.033" '
                 'contype="0" conaffinity="0" mass="0.4"/>')
    if pattern == "mocap_child":
        # base is a mocap body; palm is a rigid (jointless) child of it
        return f"""
    <body name="target" mocap="true" pos="0 0 0">
      <body name="palm" pos="0 0 0">
        {palm_geom}
        {fingers}
      </body>
    </body>"""
    elif pattern == "weld_mocap":
        # palm is a free body welded to a mocap target (both coincident at origin)
        return f"""
    <body name="target" mocap="true" pos="0 0 0"/>
    <body name="palm" pos="0 0 0">
      <freejoint name="palm_free"/>
      {palm_geom}
      {fingers}
    </body>"""
    raise ValueError(pattern)


def build_xml(pattern):
    weld_hold = ('<weld name="hold" body1="palm" body2="target" solref="0.02 1" '
                 'solimp="0.95 0.99 0.001"/>') if pattern == "weld_mocap" else ""
    return f"""
<mujoco model="gripbox">
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" solver="Newton"
          iterations="50" ls_iterations="20" gravity="0 0 -{G}"/>
  <compiler angle="radian"/>
  <worldbody>
    {gripper_bodies(pattern)}
    <body name="object" pos="0 0 0">
      <freejoint name="obj_free"/>
      <geom name="obj" type="box" size="0.02 0.02 0.02" contype="1" conaffinity="2"
            friction="0.6 0.003 0.0001" mass="0.1"/>
    </body>
  </worldbody>
  <equality>
    <weld name="pin" body1="object" solref="0.02 1" solimp="0.95 0.99 0.001"/>
    {weld_hold}
  </equality>
  <actuator>
    <motor name="al" joint="jl" gear="1" ctrlrange="-60 60"/>
    <motor name="ar" joint="jr" gear="1" ctrlrange="-60 60"/>
  </actuator>
</mujoco>"""


print("=== compile test both patterns ===")
ok_patterns = []
for pat in ("mocap_child", "weld_mocap"):
    try:
        m = mujoco.MjModel.from_xml_string(build_xml(pat))
        print(f"  {pat}: COMPILES  (nq={m.nq} nv={m.nv} neq={m.neq} nmocap={m.nmocap})")
        ok_patterns.append(pat)
    except Exception as e:
        print(f"  {pat}: FAIL -> {repr(e)[:160]}")

PATTERN = "mocap_child" if "mocap_child" in ok_patterns else ok_patterns[0]
print(f"\n=== using pattern: {PATTERN} ===")
mjm = mujoco.MjModel.from_xml_string(build_xml(PATTERN))
mjd = mujoco.MjData(mjm)

# id lookups
gid = lambda n: mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, n)
bid = lambda n: mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, n)
jid = lambda n: mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, n)
eid = lambda n: mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_EQUALITY, n)
LPAD, RPAD, OBJG = gid("lpad"), gid("rpad"), gid("obj")
OBJB = bid("object")
PIN = eid("pin")
# qpos addresses
jl_adr = mjm.jnt_qposadr[jid("jl")]
jr_adr = mjm.jnt_qposadr[jid("jr")]
obj_qadr = mjm.jnt_qposadr[jid("obj_free")]
print("ids: lpad",LPAD,"rpad",RPAD,"obj",OBJG,"objbody",OBJB,"pin_eq",PIN,
      "| jl_adr",jl_adr,"jr_adr",jr_adr,"obj_qadr",obj_qadr,
      "| palm_free?", "palm_free" in [mujoco.mj_id2name(mjm,mujoco.mjtObj.mjOBJ_JOINT,i) for i in range(mjm.njnt)])

# initial pose: palm base below object, approach +Z up; object box at origin.
# place gripper so pads straddle the box (pads z in world ~ [-0.023,0.023]).
BASE_POS = np.array([0.0, 0.0, -PAD['z']])   # so pad center z=0
mujoco.mj_resetData(mjm, mjd)
# set finger open in mjd default
mjd.qpos[jl_adr] = HALF_OPEN
mjd.qpos[jr_adr] = -HALF_OPEN
mujoco.mj_forward(mjm, mjd)

# ----- per-world setup -----
# sweep A: vary object MASS (kg) at fixed friction; sweep B: vary friction at fixed mass
massesA = np.array([0.02, 0.1, 0.3, 0.6, 1.2, 2.5])
muA = np.full(len(massesA), 0.6)
massesB = np.array([0.3, 0.3, 0.3])
muB = np.array([0.2, 0.5, 0.8])
masses = np.concatenate([massesA, massesB]).astype(np.float32)
mus = np.concatenate([muA, muB]).astype(np.float32)
N = len(masses)
print(f"\nnworld={N}  massesweep={massesA.tolist()}  frictionsweep mu={muB.tolist()} @ mass0.3")

m = mjw.put_model(mjm)
d = mjw.put_data(mjm, mjd, nworld=N, nconmax=N*200, njmax=N*200)

# expand per-world model fields (mass, inertia, friction)
def expand(field, n):
    a = field.numpy()
    return np.repeat(a, n, axis=0)

bm = expand(m.body_mass, N)          # (N, nbody)
bi = expand(m.body_inertia, N)       # (N, nbody, 3)
gf = expand(m.geom_friction, N)      # (N, ngeom, 3)
base_mass = bm[0, OBJB]
base_in = bi[0, OBJB].copy()
for w in range(N):
    bm[w, OBJB] = masses[w]
    bi[w, OBJB] = base_in * (masses[w] / base_mass)   # inertia scales with mass (same shape)
    gf[w, OBJG, 0] = mus[w]
    gf[w, LPAD, 0] = mus[w]
    gf[w, RPAD, 0] = mus[w]
m.body_mass = wp.array(bm, dtype=wp.float32)
m.body_inertia = wp.array(bi, dtype=wp.vec3f)
m.geom_friction = wp.array(gf, dtype=wp.vec3f)

# per-world Data init: gripper base pose, object pose, finger open, mocap, eq_active
qpos = d.qpos.numpy()
qpos[:] = 0.0
qpos[:, jl_adr] = HALF_OPEN
qpos[:, jr_adr] = -HALF_OPEN
qpos[:, obj_qadr:obj_qadr+3] = 0.0           # object at origin
qpos[:, obj_qadr+3] = 1.0                    # object quat w=1
if "palm_free" in [mujoco.mj_id2name(mjm,mujoco.mjtObj.mjOBJ_JOINT,i) for i in range(mjm.njnt)]:
    palm_qadr = mjm.jnt_qposadr[jid("palm_free")]
    qpos[:, palm_qadr:palm_qadr+3] = BASE_POS
    qpos[:, palm_qadr+3] = 1.0
d.qpos = wp.array(qpos, dtype=wp.float32)
d.qvel = wp.array(np.zeros_like(d.qvel.numpy()), dtype=wp.float32)

mp = d.mocap_pos.numpy(); mp[:, 0] = BASE_POS; d.mocap_pos = wp.array(mp, dtype=wp.vec3f)
mq = d.mocap_quat.numpy(); mq[:, 0] = [1,0,0,0]; d.mocap_quat = wp.array(mq, dtype=wp.quatf)

# ctrl: constant inward CLAMP FORCE = grip (decoupled from mass). joint damping
# limits the closing speed. left finger needs -force, right needs +force.
GRIP = 16.0
ctrl = d.ctrl.numpy()
ctrl[:, 0] = -GRIP   # al (left closes toward 0 -> negative force)
ctrl[:, 1] = +GRIP   # ar (right closes toward 0 -> positive force)
d.ctrl = wp.array(ctrl, dtype=wp.float32)

ea = d.eq_active.numpy(); ea[:, PIN] = 1; d.eq_active = wp.array(ea, dtype=bool)


def contacts_touch():
    """Return (padL_touch[N], padR_touch[N]) booleans from current contacts."""
    nacon = int(np.asarray(d.nacon.numpy()).reshape(-1)[0])
    if nacon == 0:
        return np.zeros(N, bool), np.zeros(N, bool)
    g = d.contact.geom.numpy()[:nacon]
    wid = d.contact.worldid.numpy()[:nacon]
    dist = d.contact.dist.numpy()[:nacon]
    tl = np.zeros(N, bool); tr = np.zeros(N, bool)
    for i in range(nacon):
        if dist[i] > 1e-3:
            continue
        a, b = int(g[i, 0]), int(g[i, 1]); w = int(wid[i])
        pair = {a, b}
        if OBJG in pair and LPAD in pair:
            tl[w] = True
        if OBJG in pair and RPAD in pair:
            tr[w] = True
    return tl, tr


print("\n[actuator diag] nu", mjm.nu, "names",
      [mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(mjm.nu)])
print("  gainprm[0]", mjm.actuator_gainprm[0][:3], "biasprm[0]", mjm.actuator_biasprm[0][:3],
      "forcerange[0]", mjm.actuator_forcerange[0], "ctrlrange[0]", mjm.actuator_ctrlrange[0])
print("  d.ctrl readback[0]:", d.ctrl.numpy()[0])


def run(close_steps=600, settle_steps=500):
    for s in range(6):
        mjw.step(m, d); wp.synchronize()
        qv = d.qvel.numpy(); af = d.actuator_force.numpy() if hasattr(d, "actuator_force") else None
        # qvel addr for slide joints = dof addr; jl/jr are first dofs
        print(f"  [step {s}] jl_v={qv[0,0]:+.4f} jr_v={qv[0,1]:+.4f} "
              f"jl_q={d.qpos.numpy()[0,jl_adr]:+.4f} "
              + (f"act_force={af[0]}" if af is not None else "(no actuator_force attr)"))
    z1 = d.qpos.numpy()[:, obj_qadr+2].copy()
    print(f"  [diag] after few steps: obj_z[0]={z1[0]:+.4f} (should be ~0 if pinned)")
    for _ in range(close_steps):
        mjw.step(m, d)
    wp.synchronize()
    q = d.qpos.numpy()
    nacon = int(np.asarray(d.nacon.numpy()).reshape(-1)[0])
    print(f"  [diag] after close: jl[0]={q[0,jl_adr]:+.4f} jr[0]={q[0,jr_adr]:+.4f} "
          f"obj_z[0]={q[0,obj_qadr+2]:+.4f} nacon={nacon}")
    tlc, trc = contacts_touch()
    grip_est = tlc & trc
    # release pin
    ea = d.eq_active.numpy(); ea[:, PIN] = 0; d.eq_active = wp.array(ea, dtype=bool)
    for _ in range(settle_steps):
        mjw.step(m, d)
    wp.synchronize()
    tl, tr = contacts_touch()
    z = d.qpos.numpy()[:, obj_qadr+2]
    held = tl & tr & np.isfinite(z)
    return grip_est, held, z


print("\n=== running (close pinned -> release -> settle) ===")
grip_est, held, z = run()
print("\nMASS sweep (mu=0.6, grip=16N):")
for i in range(len(massesA)):
    print(f"  mass={massesA[i]:.2f}kg  grip_est={bool(grip_est[i])}  HELD={bool(held[i])}  obj_z={z[i]:+.3f}")
print("FRICTION sweep (mass=0.3kg, grip=16N):")
for k in range(len(massesB)):
    i = len(massesA) + k
    print(f"  mu={muB[k]:.1f}  grip_est={bool(grip_est[i])}  HELD={bool(held[i])}  obj_z={z[i]:+.3f}")
print(f"\ngrip-established rate: {grip_est.mean():.2f}")
print("EXPECT: light held / heavy dropped (mass monotone); more friction -> more hold.")
print("OK")
