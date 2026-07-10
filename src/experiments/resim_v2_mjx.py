"""Re-sim v2 on GPU (MuJoCo MJX-Warp) — material-causal grasp-HOLD, batched.

GPU port of src/experiments/resim_v2.py (PyBullet). Same protocol, same label:
re-simulate ACRONYM grasp POSES under REAL gravity + per-material physics, the
hold label = emergent contact-dynamics outcome. The SAME (object,pose) is run
under every material (built-in counterfactual). See docs/HANDOFF_MJX_GPU_PORT.md.

Why MJX-WARP (not MJX-JAX): JAX/XLA cannot allocate on the H200-70C vGPU (no CUDA
VMM); mujoco_warp uses cudaMalloc and runs fine. Also Warp has no 32-vert
convex-convex mesh limit. We drive mujoco_warp directly (import mujoco_warp).

Batch design (the key to throughput): ONE rollout per object with
nworld = (n_grasps x n_materials). The object mesh is shared across worlds; per
world we vary (a) the gripper pose T  -> Data (mocap + finger init), and (b) the
material -> per-world MODEL fields body_mass/body_inertia/geom_friction (kernels
index `field[worldid % field.shape[0], id]`, so expanding the leading dim to
nworld gives per-world params). grip force is a per-world constant motor ctrl
(decoupled from object mass -> THE density lever).

Protocol per world (all worlds lockstep, identical control timeline):
  close (object PINNED, fixed close force)  -> switch ctrl to per-world grip clamp
  -> RELEASE pin -> settle under gravity -> linear shake along approach
  -> angular shake about closing axis -> settle -> success = both pads still
  touching the object.

Modes:
  python -m src.experiments.resim_v2_mjx validate --object <hash|substr>
  python -m src.experiments.resim_v2_mjx smoke   --nworld 2048
  python -m src.experiments.resim_v2_mjx calibrate --n-objects 8 --grasps 64
  python -m src.experiments.resim_v2_mjx build   --n-objects 7870 --grasps 25
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

os.environ.setdefault("MUJOCO_GL", "disable")
os.environ.setdefault("JAX_PLATFORMS", "cpu")  # JAX is dead on this vGPU; keep it off

import numpy as np

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import warp as wp          # noqa: E402
import mujoco              # noqa: E402
import mujoco_warp as mjw  # noqa: E402

from src.data import hdf5_loader as loader  # noqa: E402

# ---- paths ----
GRASPS_DIR = "dataset/ShapeNetSem_dato/grasps"
OBJ_DIR = "dataset/ShapeNetSem_dato/ShapeNetSem-backup/models-OBJ/models"
VHACD_DIR = "cache/vhacd"
PARTS_DIR = "cache/resim_v2_mjx/parts"
CONTACT_CSV = "cache/contact_full/grasp_contact_full.csv"
MESHVOL_CSV = "cache/counterfactual/mesh_volume.csv"
ACRONYM_DENSITY = 150.0

# ---- gripper geometry (gripper frame, metres) — matches resim_spike Panda marker ----
FINGER_Z0, FINGER_Z1 = 0.066, 0.112
PAD_Z = 0.5 * (FINGER_Z0 + FINGER_Z1)     # 0.089
PAD_HZ = 0.5 * (FINGER_Z1 - FINGER_Z0)    # 0.023
PAD_HX, PAD_HY = 0.002, 0.01              # pad half-thickness (close axis), half-width
HALF_OPEN = 0.04

GEOM_COLS = ["antipodal_min", "antipodal_left", "antipodal_right", "grasp_width_mesh",
             "width_slack", "normal_disagreement", "moment_arm"]

G = 9.81

# friction product-law coefficient: effective contact mu = A_MU_REMAP * mu^2 (mimics
# PyBullet mu_obj*mu_pad). 2.0 keeps mu=0.5 -> 0.5 (preserves density discrimination)
# while spreading mu=0.2 -> 0.08 and mu=0.8 -> 1.28 (16x range -> strong friction signal).
# Settable via --a-mu.
A_MU_REMAP = 2.0


# --------------------------------------------------------------------------- #
# Convex-part extraction (cache the per-hull vertex sets of the VHACD .obj)
# --------------------------------------------------------------------------- #
def convex_parts(mesh_hash, max_parts=24, max_verts=48):
    """Return list of (V_k, 3) float32 vertex arrays (UNSCALED), one per convex
    hull of the cached VHACD decomposition. Cached to PARTS_DIR/<hash>.npz."""
    os.makedirs(PARTS_DIR, exist_ok=True)
    cache = os.path.join(PARTS_DIR, mesh_hash + ".npz")
    if os.path.isfile(cache):
        z = np.load(cache, allow_pickle=True)
        return [z[k] for k in z.files]
    src = os.path.join(VHACD_DIR, mesh_hash + "_vhacd.obj")
    if not os.path.isfile(src):
        return None
    # parse OBJ: vertices are global; 'o'/'g' markers split convex pieces; assign
    # each piece the vertices referenced by its faces.
    verts = []
    pieces = []          # list of sets of vertex indices (0-based)
    cur = None
    with open(src) as f:
        for line in f:
            if line.startswith("v "):
                verts.append([float(x) for x in line.split()[1:4]])
            elif line[:2] in ("o ", "g "):
                cur = set(); pieces.append(cur)
            elif line.startswith("f "):
                if cur is None:
                    cur = set(); pieces.append(cur)
                for tok in line.split()[1:]:
                    cur.add(int(tok.split("/")[0]) - 1)
    verts = np.asarray(verts, np.float64)
    out = []
    for idx in pieces:
        if not idx:
            continue
        pv = verts[sorted(idx)]
        # take the convex hull vertices (already ~convex), cap vertex count
        try:
            from scipy.spatial import ConvexHull
            h = ConvexHull(pv)
            pv = pv[np.unique(h.vertices)]
        except Exception:
            pass
        if pv.shape[0] < 4:
            continue
        if pv.shape[0] > max_verts:
            sel = np.random.default_rng(0).choice(pv.shape[0], max_verts, replace=False)
            pv = pv[sel]
        out.append(pv.astype(np.float32))
    if not out:
        return None
    out = sorted(out, key=lambda a: -a.shape[0])[:max_parts]
    np.savez(cache, *out)
    return out


# --------------------------------------------------------------------------- #
# MJCF model (object multi-convex-mesh + parallel-jaw gripper via mocap base)
# --------------------------------------------------------------------------- #
def build_xml(parts, scale, timestep=0.002, friction0=0.6):
    """Build the MJCF for ONE object (its convex parts) + the gripper.
    Vertices are PRE-SCALED to metres. Object at world origin; gripper base is a
    mocap body so we can teleport/shake it; finger pads are boxes."""
    asset, geoms = [], []
    for k, pv in enumerate(parts):
        v = (pv * scale).reshape(-1)
        vtxt = " ".join(f"{x:.6g}" for x in v)
        asset.append(f'<mesh name="p{k}" vertex="{vtxt}"/>')
        # object geoms: contype=1 conaffinity=2 -> collide with pads, not each other.
        # condim=4 adds TORSIONAL friction (resists spin about the contact normal =
        # the closing axis = the angular-shake axis), like PyBullet spinningFriction.
        # LOW friction anchor on the object: if geom_priority is honored the pad's
        # per-world mu^2 wins; if not, max-combine gives max(mu^2, 0.03) ~= mu^2 (every
        # material's mu^2 >= 0.059). Robust to whether the vGPU honors priority.
        geoms.append(f'<geom type="mesh" mesh="p{k}" contype="1" conaffinity="2" '
                     f'condim="4" friction="0.03 0.005 0.0001" '
                     f'solref="0.03 1" solimp="0.97 0.999 0.001" density="500"/>')
    asset_s = "\n    ".join(asset)
    geoms_s = "\n      ".join(geoms)
    # pad has priority=1 -> its friction is authoritative on every pad<->object contact,
    # so simulate() can set an effective mu^2 (product-law) per world (MuJoCo otherwise
    # max-combines, compressing the friction range). Softer solref/solimp = pad cradles
    # the mesh (more hold). condim=4 + torsion carry the angular-shake (friction) signal.
    pad = (f'size="{PAD_HX} {PAD_HY} {PAD_HZ}" pos="0 0 0" contype="2" conaffinity="1" '
           f'condim="4" priority="1" friction="{friction0} 0.05 0.0001" solref="0.03 1" '
           f'solimp="0.97 0.999 0.001" mass="0.05"')
    return f"""
<mujoco model="resim">
  <option timestep="{timestep}" integrator="implicitfast" cone="elliptic" solver="Newton"
          iterations="50" ls_iterations="20" gravity="0 0 -{G}"/>
  <compiler angle="radian"/>
  <asset>
    {asset_s}
  </asset>
  <worldbody>
    <body name="target" mocap="true" pos="0 0 0">
      <body name="palm" pos="0 0 0">
        <geom name="palm" type="box" size="0.015 0.015 0.033" pos="0 0 0.033"
              contype="0" conaffinity="0" mass="0.4"/>
        <body name="lfinger" pos="0 0 {PAD_Z}">
          <joint name="jl" type="slide" axis="1 0 0" range="0 0.05" damping="80"/>
          <geom name="lpad" type="box" {pad}/>
        </body>
        <body name="rfinger" pos="0 0 {PAD_Z}">
          <joint name="jr" type="slide" axis="1 0 0" range="-0.05 0" damping="80"/>
          <geom name="rpad" type="box" {pad}/>
        </body>
      </body>
    </body>
    <body name="object" pos="0 0 0">
      <freejoint name="obj_free"/>
      {geoms_s}
    </body>
  </worldbody>
  <equality>
    <weld name="pin" body1="object" solref="0.02 1" solimp="0.95 0.99 0.001"/>
  </equality>
  <actuator>
    <motor name="al" joint="jl" gear="1" ctrlrange="-80 80"/>
    <motor name="ar" joint="jr" gear="1" ctrlrange="-80 80"/>
  </actuator>
</mujoco>"""


def _rot_to_quat_wxyz(R):
    """3x3 -> (w,x,y,z) (MuJoCo order)."""
    R = np.asarray(R, float); t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2; w = 0.25*s
        x = (R[2,1]-R[1,2])/s; y = (R[0,2]-R[2,0])/s; z = (R[1,0]-R[0,1])/s
    elif R[0,0] > R[1,1] and R[0,0] > R[2,2]:
        s = math.sqrt(1.0+R[0,0]-R[1,1]-R[2,2])*2; w=(R[2,1]-R[1,2])/s
        x=0.25*s; y=(R[0,1]+R[1,0])/s; z=(R[0,2]+R[2,0])/s
    elif R[1,1] > R[2,2]:
        s = math.sqrt(1.0+R[1,1]-R[0,0]-R[2,2])*2; w=(R[0,2]-R[2,0])/s
        x=(R[0,1]+R[1,0])/s; y=0.25*s; z=(R[1,2]+R[2,1])/s
    else:
        s = math.sqrt(1.0+R[2,2]-R[0,0]-R[1,1])*2; w=(R[1,0]-R[0,1])/s
        x=(R[0,2]+R[2,0])/s; y=(R[1,2]+R[2,1])/s; z=0.25*s
    q = np.array([w, x, y, z]); return q/(np.linalg.norm(q)+1e-12)


def _quat_mul(a, b):
    """Hamilton product (w,x,y,z), a∘b, vectorized over leading dim."""
    aw,ax,ay,az = a[...,0],a[...,1],a[...,2],a[...,3]
    bw,bx,by,bz = b[...,0],b[...,1],b[...,2],b[...,3]
    return np.stack([aw*bw-ax*bx-ay*by-az*bz,
                     aw*bx+ax*bw+ay*bz-az*by,
                     aw*by-ax*bz+ay*bw+az*bx,
                     aw*bz+ax*by-ay*bx+az*bw], -1)


def _axis_angle_quat(axis, angle):
    """axis (W,3), angle (W,) -> quat (W,4) wxyz."""
    axis = axis/(np.linalg.norm(axis, axis=-1, keepdims=True)+1e-12)
    s = np.sin(angle/2)
    return np.stack([np.cos(angle/2), axis[:,0]*s, axis[:,1]*s, axis[:,2]*s], -1)


# Warp kernels: update mocap ON-GPU each shake step (no per-step host download/sync).
# NOTE quat layout: mujoco_warp stores mocap_quat as 4 contiguous floats in MuJoCo
# (w,x,y,z) order; warp's wp.quat indexes those positions 0..3, and wp.quatf(a,b,c,d)
# writes a..d to positions 0..3. So we read/write POSITIONALLY as (w,x,y,z).
@wp.kernel
def _k_shake_lin(base_pos: wp.array(dtype=wp.vec3f), approach: wp.array(dtype=wp.vec3f),
                 amp: float, mocap_pos: wp.array2d(dtype=wp.vec3f)):
    w = wp.tid()
    mocap_pos[w, 0] = base_pos[w] + approach[w] * amp


@wp.kernel
def _k_shake_ang(base_quat: wp.array(dtype=wp.quatf), closing: wp.array(dtype=wp.vec3f),
                 ang: float, mocap_quat: wp.array2d(dtype=wp.quatf)):
    w = wp.tid()
    ax = wp.normalize(closing[w])
    s = wp.sin(ang * 0.5)
    dw = wp.cos(ang * 0.5); dx = ax[0]*s; dy = ax[1]*s; dz = ax[2]*s   # dq = axis-angle (wxyz)
    bq = base_quat[w]
    bw = bq[0]; bx = bq[1]; by = bq[2]; bz = bq[3]                     # base (wxyz, positional)
    rw = dw*bw - dx*bx - dy*by - dz*bz                                 # dq ∘ base (Hamilton)
    rx = dw*bx + dx*bw + dy*bz - dz*by
    ry = dw*by - dx*bz + dy*bw + dz*bx
    rz = dw*bz + dx*by - dy*bx + dz*bw
    mocap_quat[w, 0] = wp.quatf(rw, rx, ry, rz)                        # positional (w,x,y,z)


# --------------------------------------------------------------------------- #
# Batched rollout engine
# --------------------------------------------------------------------------- #
class RolloutCfg:
    """Shake is parametrized by FREQUENCY (Hz) so peak acceleration (= amp*(2*pi*f)^2)
    matches PyBullet's 1 Hz shake regardless of the step budget. shake_steps is
    derived: cycles / freq / timestep."""
    def __init__(self, close_steps=300, settle_steps=400, shake_cycles=1,
                 shake_freq=1.0, shake_lin=0.005, shake_ang=0.05, close_force=8.0,
                 final_settle=120, timestep=0.002, nconmax=96, njmax=512, clamp_steps=80):
        self.close_steps = close_steps; self.settle_steps = settle_steps
        self.clamp_steps = clamp_steps
        self.shake_cycles = shake_cycles; self.shake_freq = shake_freq
        self.shake_lin = shake_lin; self.shake_ang = shake_ang
        self.close_force = close_force; self.final_settle = final_settle
        self.timestep = timestep
        self.nconmax = nconmax; self.njmax = njmax   # PER-WORLD (naconmax = nconmax*nworld)
        self.shake_steps = int(round(shake_cycles / shake_freq / timestep))


def _ids(mjm):
    gid = lambda n: mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, n)
    bid = lambda n: mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, n)
    jid = lambda n: mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, n)
    objb = bid("object")
    obj_geoms = set(i for i in range(mjm.ngeom) if mjm.geom_bodyid[i] == objb)
    return dict(lpad=gid("lpad"), rpad=gid("rpad"), obj_geoms=obj_geoms,
                objb=bid("object"), pin=mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_EQUALITY, "pin"),
                jl_adr=mjm.jnt_qposadr[jid("jl")], jr_adr=mjm.jnt_qposadr[jid("jr")],
                obj_qadr=mjm.jnt_qposadr[jid("obj_free")])


def simulate(mjm, T, mass, mu, grip, cfg, diag=False, e=None, H=None):
    """Batched rollout. T (W,4,4), mass (W,), mu (W,), grip (W,) — one world each.
    Optional per-world e (restitution -> contact dampratio) and H (hardness ->
    contact timeconst/stiffness): the 3rd & 4th material axes.
    Returns dict(success (W,) bool, grip_est (W,) bool)."""
    W = T.shape[0]
    ID = _ids(mjm)
    mjd = mujoco.MjData(mjm)
    mujoco.mj_resetData(mjm, mjd)
    mjd.qpos[ID["jl_adr"]] = HALF_OPEN; mjd.qpos[ID["jr_adr"]] = -HALF_OPEN
    mujoco.mj_forward(mjm, mjd)

    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=W, nconmax=cfg.nconmax, njmax=cfg.njmax)

    # ---- per-world model fields (mass / inertia / friction) ----
    bm = np.repeat(m.body_mass.numpy(), W, axis=0)        # (W, nbody)
    bi = np.repeat(m.body_inertia.numpy(), W, axis=0)     # (W, nbody, 3)
    gf = np.repeat(m.geom_friction.numpy(), W, axis=0)    # (W, ngeom, 3)
    objb = ID["objb"]
    M0 = bm[0, objb]; I0 = bi[0, objb].copy()
    masses = np.clip(mass, 0.005, 5.0).astype(np.float32)
    bm[:, objb] = masses
    bi[:, objb] = I0[None, :] * (masses[:, None] / M0)
    # PRODUCT-LAW friction remap: pad has priority=1 (build_xml) so ITS mu is the
    # effective contact friction. mu_eff = A_MU*mu^2 mimics PyBullet's mu_obj*mu_pad=mu^2
    # -> ~16x dynamic range (vs MuJoCo max-combine's 4x) -> recovers the friction signal.
    A_MU = A_MU_REMAP                         # default 2.0: mu 0.5->0.5, 0.2->0.08, 0.8->1.28
    mu_eff = (A_MU * np.asarray(mu, float) ** 2).astype(np.float32)
    gf[:, ID["lpad"], 0] = mu_eff
    gf[:, ID["rpad"], 0] = mu_eff
    gf[:, ID["lpad"], 1] = (0.05 * mu_eff / 0.5).astype(np.float32)   # torsion tracks mu
    gf[:, ID["rpad"], 1] = (0.05 * mu_eff / 0.5).astype(np.float32)
    m.body_mass = wp.array(bm, dtype=wp.float32)
    m.body_inertia = wp.array(bi, dtype=wp.vec3f)
    m.geom_friction = wp.array(gf, dtype=wp.vec3f)

    # restitution e -> contact dampratio (solref col1); hardness H -> timeconst/stiffness
    # (solref col0). The per-material 3rd & 4th physical axes (PyBullet had e; H is new).
    if e is not None or H is not None:
        gs = np.repeat(m.geom_solref.numpy(), W, axis=0)    # (W, ngeom, 2): [timeconst, dampratio]
        allg = list(ID["obj_geoms"]) + [ID["lpad"], ID["rpad"]]
        if e is not None:
            dampr = np.clip(1.0 - 0.5 * np.asarray(e, float), 0.5, 1.0).astype(np.float32)
            for g in allg:
                gs[np.arange(W), g, 1] = dampr               # bouncier (high e) -> lower dampratio
        if H is not None:
            tc = np.clip(0.04 - 0.025 * np.asarray(H, float), 0.015, 0.04).astype(np.float32)
            for g in allg:
                gs[np.arange(W), g, 0] = tc                  # harder (high H) -> smaller tc -> stiffer
        m.geom_solref = wp.array(gs, dtype=wp.vec2f)

    # ---- per-world Data init: poses, finger open, mocap, pin ----
    pos = T[:, :3, 3].astype(np.float32)                 # (W,3)
    R = T[:, :3, :3].astype(np.float64)
    quat = np.stack([_rot_to_quat_wxyz(R[w]) for w in range(W)]).astype(np.float32)  # (W,4) wxyz
    approach = R[:, :, 2].astype(np.float32)             # (W,3)
    closing = R[:, :, 0].astype(np.float32)

    qpos = d.qpos.numpy(); qpos[:] = 0.0
    qpos[:, ID["jl_adr"]] = HALF_OPEN; qpos[:, ID["jr_adr"]] = -HALF_OPEN
    oq = ID["obj_qadr"]
    qpos[:, oq:oq+3] = 0.0; qpos[:, oq+3] = 1.0          # object at origin, identity
    d.qpos = wp.array(qpos, dtype=wp.float32)
    d.qvel = wp.array(np.zeros_like(d.qvel.numpy()), dtype=wp.float32)
    mp = d.mocap_pos.numpy(); mp[:, 0, :] = pos; d.mocap_pos = wp.array(mp, dtype=wp.vec3f)
    mq = d.mocap_quat.numpy(); mq[:, 0, :] = quat; d.mocap_quat = wp.array(mq, dtype=wp.quatf)
    ea = d.eq_active.numpy(); ea[:, ID["pin"]] = 1; d.eq_active = wp.array(ea, dtype=bool)

    grip = grip.astype(np.float32)

    def set_ctrl(force):  # force (W,) ; left negative, right positive
        c = np.empty((W, 2), np.float32); c[:, 0] = -force; c[:, 1] = +force
        d.ctrl = wp.array(c, dtype=wp.float32)

    def touch():
        nacon = int(np.asarray(d.nacon.numpy()).reshape(-1)[0])
        tl = np.zeros(W, bool); tr = np.zeros(W, bool)
        if nacon == 0:
            return tl, tr
        g = d.contact.geom.numpy()[:nacon]; wid = d.contact.worldid.numpy()[:nacon]
        dist = d.contact.dist.numpy()[:nacon]
        ogs = ID["obj_geoms"]; LP, RP = ID["lpad"], ID["rpad"]
        for i in range(nacon):
            if dist[i] > 1e-3:
                continue
            a, b = int(g[i, 0]), int(g[i, 1]); w = int(wid[i])
            if 0 <= w < W:
                if (a == LP and b in ogs) or (b == LP and a in ogs):
                    tl[w] = True
                if (a == RP and b in ogs) or (b == RP and a in ogs):
                    tr[w] = True
        return tl, tr

    tmr = {}

    def _t(name, t0):
        wp.synchronize(); tmr[name] = time.time() - t0

    # ===== close (pinned) =====
    t0 = time.time()
    set_ctrl(np.full(W, cfg.close_force, np.float32))
    for _ in range(cfg.close_steps):
        mjw.step(m, d)
    wp.synchronize()
    tl, tr = touch(); grip_est = tl & tr
    _t("close", t0)

    # ===== clamp to per-world grip while STILL pinned (let grip equilibrate) =====
    t0 = time.time()
    set_ctrl(grip)
    for _ in range(cfg.clamp_steps):
        mjw.step(m, d)
    # ===== RELEASE pin, settle under gravity =====
    ea = d.eq_active.numpy(); ea[:, ID["pin"]] = 0; d.eq_active = wp.array(ea, dtype=bool)
    for _ in range(cfg.settle_steps):
        mjw.step(m, d)
    _t("settle", t0)

    # upload shake base arrays ONCE; the per-step mocap update runs in a Warp
    # kernel (no host download/sync) -> GPU stays busy. Physics identical.
    base_pos_wp = wp.array(pos, dtype=wp.vec3f)
    approach_wp = wp.array(approach, dtype=wp.vec3f)
    closing_wp = wp.array(closing, dtype=wp.vec3f)
    base_quat_wp = wp.array(quat, dtype=wp.quatf)

    # ===== linear shake along approach (frequency-controlled) =====
    t0 = time.time()
    ns = cfg.shake_steps; dt = cfg.timestep; f = cfg.shake_freq
    for i in range(ns):
        amp = cfg.shake_lin * math.sin(2*math.pi*f*i*dt)
        wp.launch(_k_shake_lin, dim=W, inputs=[base_pos_wp, approach_wp, float(amp), d.mocap_pos])
        mjw.step(m, d)
    wp.launch(_k_shake_lin, dim=W, inputs=[base_pos_wp, approach_wp, 0.0, d.mocap_pos])  # reset
    _t("shake_lin", t0)

    # ===== angular shake about closing axis =====
    t0 = time.time()
    for i in range(ns):
        ang = cfg.shake_ang * math.sin(2*math.pi*f*i*dt)
        wp.launch(_k_shake_ang, dim=W, inputs=[base_quat_wp, closing_wp, float(ang), d.mocap_quat])
        mjw.step(m, d)
    wp.launch(_k_shake_ang, dim=W, inputs=[base_quat_wp, closing_wp, 0.0, d.mocap_quat])  # reset
    _t("shake_ang", t0)

    t0 = time.time()
    for _ in range(cfg.final_settle):
        mjw.step(m, d)
    wp.synchronize()
    _t("final", t0)

    tl, tr = touch()
    z = d.qpos.numpy()[:, oq+2]
    success = tl & tr & np.isfinite(z)
    if diag:
        sps = {k: (cfg.close_steps if k == "close" else cfg.settle_steps if k == "settle"
                   else cfg.shake_steps if k.startswith("shake") else cfg.final_settle) / max(v, 1e-6)
               for k, v in tmr.items()}
        print(f"    [sim] W={W} grip_est={grip_est.mean():.2f} success={success.mean():.2f} "
              f"obj_z med={np.nanmedian(z):+.3f}")
        print(f"    [time] " + " ".join(f"{k}={tmr[k]:.1f}s({sps[k]*W:.0f}env-st/s)" for k in tmr))
    return dict(success=success, grip_est=grip_est, obj_z=z)


# --------------------------------------------------------------------------- #
# data helpers
# --------------------------------------------------------------------------- #
_H5_INDEX = {}


def _find_h5(mesh_hash):
    if not _H5_INDEX:
        for f in os.listdir(GRASPS_DIR):
            if f.endswith(".h5"):
                parts = f[:-3].rsplit("_", 2)
                if len(parts) == 3:
                    _H5_INDEX[parts[1]] = f
    return _H5_INDEX.get(mesh_hash)


def material_table():
    from src.data.material_attributes import build_physics_table, describable_materials
    P = build_physics_table(describable_materials())
    return P


def contact_objects(n_objects, grasps, seed, need_features=False, object_filter=None):
    """Load objects from the contact cache (antipodal, n_contacts==2 grasps), each
    with a cached VHACD decomposition. Returns list of
    (mesh_hash, scale, V, parts, items) where items=[(grasp_index, T, geom|None)]."""
    import pandas as pd
    cc = pd.read_csv(os.path.join(_REPO, CONTACT_CSV))
    cc = cc[(cc["contact_found"] == True) & (cc["n_contacts"] == 2)]  # noqa: E712
    cc = cc.dropna(subset=GEOM_COLS).copy()
    rng = np.random.default_rng(seed)
    groups = list(cc.groupby("mesh_hash"))
    rng.shuffle(groups)
    out = []
    for mesh_hash, g in groups:
        if len(out) >= n_objects:
            break
        if object_filter and object_filter.lower() not in mesh_hash.lower():
            continue
        if not os.path.isfile(os.path.join(VHACD_DIR, mesh_hash + "_vhacd.obj")):
            continue
        h5 = _find_h5(mesh_hash)
        if h5 is None:
            continue
        try:
            rec = loader.load_grasp_file(os.path.join(GRASPS_DIR, h5))
            parts = convex_parts(mesh_hash)
            if parts is None:
                continue
        except Exception:
            continue
        scale = float(rec.object_meta["scale"]); V = float(rec.object_meta["volume"])
        gg = g.sample(min(grasps, len(g)), random_state=seed)
        items = []
        for r in gg.itertuples():
            gi = int(r.grasp_index)
            if gi >= rec.transforms.shape[0]:
                continue
            geom = None
            if need_features:
                geom = {c: float(getattr(r, c)) for c in GEOM_COLS}
                geom["category"] = str(r.category)
            items.append((gi, rec.transforms[gi], geom))
        if items:
            out.append((mesh_hash, scale, V, parts, items))
    return out


def grasplist_objects(grasp_list_csv, n_objects=None):
    """Load the EXACT grasps listed in grasp_list_csv (mesh_hash, scale,
    grasp_index) — same set the CPU build simulated — preserving file order so
    outputs align row-for-row. Geometry features joined from the contact cache,
    V from mesh_volume.csv (matching the CPU build's V source)."""
    import pandas as pd
    gl = pd.read_csv(os.path.join(_REPO, grasp_list_csv))
    cc = pd.read_csv(os.path.join(_REPO, CONTACT_CSV)).dropna(subset=GEOM_COLS)
    geom_map = {(r.mesh_hash, int(r.grasp_index)):
                ({c: float(getattr(r, c)) for c in GEOM_COLS}, str(r.category))
                for r in cc.itertuples()}
    vm = pd.read_csv(os.path.join(_REPO, MESHVOL_CSV))
    vm = vm[vm["volume"] > 0]
    vmap = {(r.mesh_hash, round(r.scale, 6)): r.volume for r in vm.itertuples()}
    out = []
    for mesh_hash, g in gl.groupby("mesh_hash", sort=False):   # preserve order
        if n_objects and len(out) >= n_objects:
            break
        if not os.path.isfile(os.path.join(VHACD_DIR, mesh_hash + "_vhacd.obj")):
            print(f"  [skip] {mesh_hash[:8]} no vhacd"); continue
        h5 = _find_h5(mesh_hash)
        if h5 is None:
            print(f"  [skip] {mesh_hash[:8]} no h5"); continue
        try:
            rec = loader.load_grasp_file(os.path.join(GRASPS_DIR, h5))
            parts = convex_parts(mesh_hash)
            if parts is None:
                print(f"  [skip] {mesh_hash[:8]} no parts"); continue
        except Exception as e:
            print(f"  [skip] {mesh_hash[:8]} {repr(e)[:50]}"); continue
        scale = float(g["scale"].iloc[0])
        V = vmap.get((mesh_hash, round(scale, 6)))
        if V is None:
            V = float(rec.object_meta["volume"])
        items = []
        for r in g.itertuples():
            gi = int(r.grasp_index)
            if gi >= rec.transforms.shape[0]:
                continue
            gm = geom_map.get((mesh_hash, gi))
            if gm is None:
                continue
            geom = dict(gm[0]); geom["category"] = gm[1]
            items.append((gi, rec.transforms[gi], geom))
        if items:
            out.append((mesh_hash, scale, float(V), parts, items))
    return out


# --------------------------------------------------------------------------- #
# Modes
# --------------------------------------------------------------------------- #
def mode_validate(args):
    """One real object, full protocol incl shake, contact-cache grasps x 19 materials."""
    objs = contact_objects(1, args.grasps, args.seed, object_filter=args.object)
    if not objs:
        raise SystemExit("no object with a VHACD decomposition + contact grasps found")
    mh, scale, V, parts, items = objs[0]
    Tg = np.stack([it[1] for it in items])
    print(f"[validate] hash={mh} scale={scale:.5g} V={V:.4g} parts={len(parts)} "
          f"verts={[p.shape[0] for p in parts]} grasps={len(items)}")
    mjm = mujoco.MjModel.from_xml_string(build_xml(parts, scale, timestep=args.timestep))
    print(f"  model: nq={mjm.nq} nv={mjm.nv} ngeom={mjm.ngeom} nbody={mjm.nbody}")
    P = material_table(); mats, raw = P["materials"], P["raw"]
    nP = len(items); W = nP * len(mats)
    T = np.repeat(Tg, len(mats), axis=0)
    rho = np.tile(raw[:, 0], nP); mu = np.tile(raw[:, 1], nP)
    ev = np.tile(raw[:, 2], nP); Hv = np.tile(raw[:, 3], nP)
    mass = np.clip(rho * V, 0.005, 5.0)
    grip = np.full(W, args.grip)
    cfg = RolloutCfg(timestep=args.timestep, shake_cycles=args.shake_cycles, shake_freq=args.shake_freq, shake_lin=args.shake_lin, shake_ang=args.shake_ang)
    print(f"  nworld={W} ({nP} grasps x {len(mats)} materials) grip={args.grip}N")
    t0 = time.time()
    r = simulate(mjm, T, mass, mu, grip, cfg, diag=True, e=ev, H=Hv)
    dt = time.time() - t0
    succ = r["success"].reshape(nP, len(mats))
    permat = succ.mean(0)
    print(f"  elapsed {dt:.1f}s  grip-est {r['grip_est'].mean():.2f}  hold {r['success'].mean():.2f}")
    print(f"  decisive fraction {(((succ.min(1)==0)&(succ.max(1)==1)).mean()):.2f}")
    order = np.argsort(-permat)
    print("  per-material hold:", {mats[i]: round(float(permat[i]), 2) for i in order})


def mode_smoke(args):
    """Throughput: 1 object, many duplicated worlds. Measure env-steps/s."""
    for f in sorted(os.listdir(GRASPS_DIR)):
        if not f.endswith(".h5"):
            continue
        hh = f[:-3].rsplit("_", 2)[1]
        if os.path.isfile(os.path.join(VHACD_DIR, hh + "_vhacd.obj")):
            h5 = f; break
    rec = loader.load_grasp_file(os.path.join(GRASPS_DIR, h5))
    scale = float(rec.object_meta["scale"]); V = float(rec.object_meta["volume"])
    parts = convex_parts(rec.mesh_hash)
    mjm = mujoco.MjModel.from_xml_string(build_xml(parts, scale, timestep=args.timestep))
    W = args.nworld
    g0 = rec.transforms[rng_choice(rec.transforms.shape[0], W)]
    T = g0
    P = material_table()
    mass = np.clip(np.full(W, P["raw"][0, 0]) * V, 0.005, 5.0)
    mu = np.full(W, 0.5); grip = np.full(W, args.grip)
    cfg = RolloutCfg(timestep=args.timestep, shake_cycles=args.shake_cycles, shake_freq=args.shake_freq, shake_lin=args.shake_lin, shake_ang=args.shake_ang)
    total_steps = cfg.close_steps + cfg.settle_steps + 2*cfg.shake_steps + cfg.final_settle
    print(f"[smoke] object={rec.mesh_hash[:8]} parts={len(parts)} ngeom={mjm.ngeom} "
          f"nworld={W} steps/rollout={total_steps}")
    # warm-up (JIT) on a tiny run already cached; time the full rollout
    t0 = time.time()
    r = simulate(mjm, T, mass, mu, grip, cfg, diag=True)
    dt = time.time() - t0
    envsteps = W * total_steps
    print(f"[smoke] rollout {dt:.2f}s  -> {envsteps/dt:.3e} env-steps/s  "
          f"| {W/dt:.1f} grasp-sims/s  | per-1M-sims {1e6/ (W/dt) /3600:.2f} h")


def rng_choice(n, k):
    rng = np.random.default_rng(0)
    return rng.choice(n, k, replace=(k > n))


def mode_calibrate(args):
    """Grid of grip forces; friction sweep (mu) and density sweep (rho) — find the
    grip where BOTH move. Batches (grip x sweep) per object into one rollout."""
    grid = [float(x) for x in args.grip_grid.split(",")]
    mus = [0.2, 0.5, 0.8]
    rhos = [300.0, 1000.0, 2000.0, 2740.0]
    cfg = RolloutCfg(timestep=args.timestep, shake_cycles=args.shake_cycles, shake_freq=args.shake_freq, shake_lin=args.shake_lin, shake_ang=args.shake_ang)

    # build object/pose set from the contact cache (antipodal grasps)
    objs = contact_objects(args.n_objects, args.grasps, args.seed)
    print(f"[calib] {len(objs)} objects, {sum(len(o[4]) for o in objs)} poses, grip grid {grid}")

    # friction grid: (grip x mu), density grid: (grip x rho). aggregate over objects.
    fric_hold = np.zeros((len(grid), len(mus)))
    dens_hold = np.zeros((len(grid), len(rhos)))
    fric_n = np.zeros((len(grid), len(mus)))
    dens_n = np.zeros((len(grid), len(rhos)))
    grip_est_acc = []
    t0 = time.time()
    for oi, (hh, scale, V, parts, items) in enumerate(objs):
        Tg = np.stack([it[1] for it in items])
        mjm = mujoco.MjModel.from_xml_string(build_xml(parts, scale, timestep=args.timestep))
        P = Tg.shape[0]
        # ---- friction sweep at mid density rho=1200 ----
        combos = [(g, mu) for g in grid for mu in mus]
        T = np.repeat(Tg, len(combos), axis=0)
        gg = np.tile([c[0] for c in combos], P)
        mm = np.tile([c[1] for c in combos], P)
        mass = np.full(T.shape[0], np.clip(1200.0 * V, 0.005, 5.0))
        # fixed mid e/H so the friction sweep isolates mu (e,H vary only in build)
        r = simulate(mjm, T, mass, mm, gg, cfg,
                     e=np.full(T.shape[0], 0.4), H=np.full(T.shape[0], 0.5))
        grip_est_acc.append(r["grip_est"].mean())
        s = r["success"].reshape(P, len(grid), len(mus))
        fric_hold += s.sum(0); fric_n += P
        # ---- density sweep at mid friction mu=0.5 ----
        combos = [(g, rho) for g in grid for rho in rhos]
        T = np.repeat(Tg, len(combos), axis=0)
        gg = np.tile([c[0] for c in combos], P)
        rr = np.tile([c[1] for c in combos], P)
        mass = np.clip(rr * V, 0.005, 5.0)
        mu = np.full(T.shape[0], 0.5)
        # fixed mid e/H so the density sweep isolates rho
        r = simulate(mjm, T, mass, mu, gg, cfg,
                     e=np.full(T.shape[0], 0.4), H=np.full(T.shape[0], 0.5))
        s = r["success"].reshape(P, len(grid), len(rhos))
        dens_hold += s.sum(0); dens_n += P
        if (oi + 1) % 2 == 0:
            print(f"  {oi+1}/{len(objs)} objects, {time.time()-t0:.0f}s", flush=True)

    fr = fric_hold / np.maximum(fric_n, 1)
    dn = dens_hold / np.maximum(dens_n, 1)
    print(f"\n[calib] elapsed {time.time()-t0:.0f}s  grip-established~{np.mean(grip_est_acc):.2f}"
          f"   (mu {mus} | rho {rhos})")
    print(f"{'grip':>6} {'holdmean':>9} | friction(mu) d | density(rho) d")
    for i, g in enumerate(grid):
        d_fric = fr[i, -1] - fr[i, 0]
        d_dens = dn[i, 0] - dn[i, -1]
        mid = np.mean(list(fr[i]) + list(dn[i]))
        flag = "  <== both move" if (d_fric > 0.15 and d_dens > 0.10) else ""
        print(f"{g:6.1f} {mid:9.2f} | {[round(float(x),2) for x in fr[i]]} d={d_fric:+.2f} "
              f"| {[round(float(x),2) for x in dn[i]]} d={d_dens:+.2f}{flag}")


def load_material_table(path):
    """Load a material table (40-mat extended etc.) from a JSON with keys
    materials, cols, raw[, z]. Returns the same dict shape as material_table()."""
    import json
    d = json.load(open(os.path.join(_REPO, path)))
    raw = np.asarray(d["raw"], float)
    if "z" in d:
        z = np.asarray(d["z"], float)
    else:
        mean = raw.mean(0); std = raw.std(0); std[std == 0] = 1.0
        z = (raw - mean) / std
    return {"materials": list(d["materials"]), "raw": raw, "z": z,
            "cols": d.get("cols", ["rho", "mu", "e", "H"])}


def mode_build(args):
    import json
    import pandas as pd
    P = load_material_table(args.materials) if args.materials else material_table()
    mats, raw = P["materials"], P["raw"]
    M = len(mats)
    cfg = RolloutCfg(timestep=args.timestep, shake_cycles=args.shake_cycles, shake_freq=args.shake_freq, shake_lin=args.shake_lin, shake_ang=args.shake_ang)
    use_list = args.grasp_list and os.path.isfile(os.path.join(_REPO, args.grasp_list))
    if use_list:
        objs = grasplist_objects(args.grasp_list, args.n_objects if args.n_objects < 100000 else None)
        print(f"[build] grasp_list={args.grasp_list} (matching CPU build)")
    else:
        objs = contact_objects(args.n_objects, args.grasps, args.seed, need_features=True)
        print(f"[build] sampled from contact cache (no grasp_list found)")
    print(f"[build] {len(objs)} objects, {sum(len(o[4]) for o in objs)} grasps x {M} materials "
          f"= {sum(len(o[4]) for o in objs)*M:,} sims; grip={args.grip_force}N")
    out_rows = []; holds_all = []
    kept_obj = 0; t0 = time.time()
    for mesh_hash, scale, V, parts, items in objs:
        Pn = len(items)
        T = np.repeat(np.stack([it[1] for it in items]), M, axis=0)
        rho = np.tile(raw[:, 0], Pn); mu = np.tile(raw[:, 1], Pn)
        ev = np.tile(raw[:, 2], Pn); Hv = np.tile(raw[:, 3], Pn)   # restitution, hardness
        mass = np.clip(rho * V, 0.005, 5.0)
        grip = np.full(T.shape[0], args.grip_force)
        mjm = mujoco.MjModel.from_xml_string(build_xml(parts, scale, timestep=args.timestep))
        r = simulate(mjm, T, mass, mu, grip, cfg, e=ev, H=Hv)
        holds = r["success"].reshape(Pn, M).astype(np.int64)
        for k, (gi, _, geom) in enumerate(items):
            row = {"mesh_hash": mesh_hash, "scale": scale, "grasp_index": gi,
                   "V": V, "logV": math.log(max(V, 1e-12)), "category": geom["category"],
                   "group_key": mesh_hash, **{c: geom[c] for c in GEOM_COLS}}
            out_rows.append(row); holds_all.append(holds[k])
        kept_obj += 1
        if kept_obj % 5 == 0:
            hh = np.array(holds_all)
            _el = time.time() - t0; _spo = _el / max(kept_obj, 1)
            _eta = (len(objs) - kept_obj) * _spo
            print(f"  {kept_obj}/{len(objs)} objs, {len(out_rows)} grasps, pos={hh.mean():.3f} | "
                  f"{_el:.0f}s ({_spo:.1f}s/obj) | ETA ~{_eta/3600:.1f}h "
                  f"(fine ~{time.strftime('%H:%M', time.localtime(time.time()+_eta))})", flush=True)

    if not out_rows:
        raise SystemExit("[build] no grasps produced")
    holds = np.array(holds_all, dtype=np.int64)
    df = pd.DataFrame(out_rows)
    outdir = os.path.join(_REPO, args.out); os.makedirs(outdir, exist_ok=True)
    df.to_csv(os.path.join(outdir, "base_grasps_sim.csv"), index=False)
    np.save(os.path.join(outdir, "sim_labels.npy"), holds)
    meta = {"materials": mats, "cols": P["cols"], "raw": raw.tolist(), "z": P["z"].tolist(),
            "engine": "mujoco_warp", "grip_force": args.grip_force, "impact_g": 0.0,
            "shake_lin": cfg.shake_lin, "shake_ang": cfg.shake_ang,
            "shake_cycles": cfg.shake_cycles, "timestep": cfg.timestep, "condim": 4,
            "grasp_list": args.grasp_list if use_list else None,
            "n_grasps": len(df), "pos_rate": float(holds.mean()),
            "decisive_fraction": float(((holds.min(1) == 0) & (holds.max(1) == 1)).mean()),
            "per_material_pos": {mats[i]: float(holds[:, i].mean()) for i in range(M)}}
    with open(os.path.join(outdir, "physics_table.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[build] kept {len(df)} grasps from {kept_obj} objects, pos={holds.mean():.3f}, "
          f"decisive={meta['decisive_fraction']:.3f}, {time.time()-t0:.0f}s -> {outdir}/")
    print(f"[build] per-material: { {m: round(v,2) for m,v in meta['per_material_pos'].items()} }")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["validate", "smoke", "calibrate", "build"])
    ap.add_argument("--object", default=None)
    ap.add_argument("--n-objects", type=int, default=8)
    ap.add_argument("--grasps", type=int, default=64)
    ap.add_argument("--nworld", type=int, default=2048)
    ap.add_argument("--grip", type=float, default=16.0)
    ap.add_argument("--grip-force", type=float, default=16.0)
    ap.add_argument("--grip-grid", default="4,8,12,16,24,32")
    ap.add_argument("--shake-cycles", type=float, default=1.0)   # calibrated
    ap.add_argument("--shake-freq", type=float, default=1.0)
    ap.add_argument("--shake-lin", type=float, default=0.005)    # calibrated
    ap.add_argument("--shake-ang", type=float, default=0.05)     # recalibrated (gentler)
    ap.add_argument("--a-mu", type=float, default=2.0, help="friction product-law coeff: mu_eff=a_mu*mu^2")
    ap.add_argument("--timestep", type=float, default=0.002)
    ap.add_argument("--out", default="cache/resim_v2_mjx")
    ap.add_argument("--grasp-list", default="cache/resim_v2/grasp_list.csv",
                    help="build: simulate EXACTLY these (mesh_hash,grasp_index); matches CPU build")
    ap.add_argument("--materials", default=None,
                    help="build: JSON material table to use instead of the default 19 (e.g. the 21 synth)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--contact-csv", default=None,
                    help="override the contact cache CSV used to sample grasps "
                         "(e.g. cache/contact_full_big/grasp_contact_full.csv = pose-scaled set)")
    args = ap.parse_args(argv)
    global A_MU_REMAP, CONTACT_CSV
    A_MU_REMAP = args.a_mu
    if args.contact_csv:
        CONTACT_CSV = args.contact_csv
    wp.init()
    {"validate": mode_validate, "smoke": mode_smoke,
     "calibrate": mode_calibrate, "build": mode_build}[args.mode](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
