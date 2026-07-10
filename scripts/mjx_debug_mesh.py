"""Debug why grip doesn't establish on a real mesh object: geometry bounds, grasp
pose, pad world positions, finger travel + contacts through the close phase."""
import os, sys
os.environ.setdefault("MUJOCO_GL", "disable"); os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np, warp as wp, mujoco, mujoco_warp as mjw
sys.path.insert(0, os.path.abspath("."))
from src.experiments import resim_v2_mjx as R
from src.data import hdf5_loader as loader
wp.init()

# pick the same object, but use CONTACT-CACHE grasps (known antipodal)
import pandas as pd
cc = pd.read_csv(R.CONTACT_CSV)
cc = cc[(cc.contact_found == True) & (cc.n_contacts == 2)]
# choose an object that has a vhacd + grasps + contact rows
for mh, g in cc.groupby("mesh_hash"):
    if os.path.isfile(os.path.join(R.VHACD_DIR, mh + "_vhacd.obj")) and R._find_h5(mh):
        break
print("object", mh, " contact-grasps", len(g))
rec = loader.load_grasp_file(os.path.join(R.GRASPS_DIR, R._find_h5(mh)))
scale = float(rec.object_meta["scale"]); V = float(rec.object_meta["volume"])
parts = R.convex_parts(mh)
allv = np.concatenate([p*scale for p in parts], 0)
print(f"scale={scale:.5g} V={V:.4g} parts={len(parts)}")
print("object AABB (m): min", np.round(allv.min(0), 4), "max", np.round(allv.max(0), 4),
      "center", np.round(allv.mean(0), 4), "extent", np.round(allv.max(0)-allv.min(0), 4))

# take a few contact-cache grasps for this object
gi_list = [int(x) for x in g.grasp_index.head(4).tolist() if int(x) < rec.transforms.shape[0]]
print("grasp indices", gi_list, "widths", [round(float(w),4) for w in g.grasp_width_mesh.head(4)])
Tg = rec.transforms[gi_list]
for k, gi in enumerate(gi_list):
    T = Tg[k]; pos = T[:3, 3]; appr = T[:3, 2]
    # pad world center at finger open: base + R@[+-HALF_OPEN, 0, PAD_Z]
    padL = pos + T[:3,:3] @ np.array([ R.HALF_OPEN, 0, R.PAD_Z])
    padR = pos + T[:3,:3] @ np.array([-R.HALF_OPEN, 0, R.PAD_Z])
    midp = pos + appr * R.PAD_Z
    # distance of pad-midpoint to object center
    print(f"  grasp {gi}: wrist={np.round(pos,4)} pad-midpoint(approach*0.089)={np.round(midp,4)} "
          f"dist_to_objcenter={np.linalg.norm(midp-allv.mean(0)):.4f}")

mjm = mujoco.MjModel.from_xml_string(R.build_xml(parts, scale, timestep=0.002))
ID = R._ids(mjm)
mjd = mujoco.MjData(mjm)
mjd.qpos[ID["jl_adr"]] = R.HALF_OPEN; mjd.qpos[ID["jr_adr"]] = -R.HALF_OPEN
mujoco.mj_forward(mjm, mjd)
W = len(gi_list)
m = mjw.put_model(mjm); d = mjw.put_data(mjm, mjd, nworld=W, nconmax=W*200, njmax=W*200)

# light object, mid friction, grip 16
mass = np.full(W, np.clip(900.0*V, 0.005, 5.0), np.float32)
mu = np.full(W, 0.6, np.float32)
bm = np.repeat(m.body_mass.numpy(), W, 0); bi = np.repeat(m.body_inertia.numpy(), W, 0)
gf = np.repeat(m.geom_friction.numpy(), W, 0)
M0 = bm[0, ID["objb"]]; I0 = bi[0, ID["objb"]].copy()
bm[:, ID["objb"]] = mass; bi[:, ID["objb"]] = I0[None]*(mass[:,None]/M0)
for gg in ID["obj_geoms"]: gf[:, gg, 0] = mu
gf[:, ID["lpad"],0]=mu; gf[:, ID["rpad"],0]=mu
m.body_mass=wp.array(bm,dtype=wp.float32); m.body_inertia=wp.array(bi,dtype=wp.vec3f)
m.geom_friction=wp.array(gf,dtype=wp.vec3f)

pos = Tg[:, :3, 3].astype(np.float32)
quat = np.stack([R._rot_to_quat_wxyz(Tg[w,:3,:3]) for w in range(W)]).astype(np.float32)
qpos = d.qpos.numpy(); qpos[:]=0
qpos[:, ID["jl_adr"]]=R.HALF_OPEN; qpos[:, ID["jr_adr"]]=-R.HALF_OPEN
oq=ID["obj_qadr"]; qpos[:, oq:oq+3]=0; qpos[:, oq+3]=1
d.qpos=wp.array(qpos,dtype=wp.float32); d.qvel=wp.array(np.zeros_like(d.qvel.numpy()),dtype=wp.float32)
mp=d.mocap_pos.numpy(); mp[:,0,:]=pos; d.mocap_pos=wp.array(mp,dtype=wp.vec3f)
mq=d.mocap_quat.numpy(); mq[:,0,:]=quat; d.mocap_quat=wp.array(mq,dtype=wp.quatf)
ea=d.eq_active.numpy(); ea[:,ID["pin"]]=1; d.eq_active=wp.array(ea,dtype=bool)
c=np.zeros((W,2),np.float32); c[:,0]=-8; c[:,1]=8; d.ctrl=wp.array(c,dtype=wp.float32)

def touch_dbg():
    nacon=int(np.asarray(d.nacon.numpy()).reshape(-1)[0])
    if nacon==0: return nacon, np.zeros(W,bool), np.zeros(W,bool)
    geom=d.contact.geom.numpy()[:nacon]; wid=d.contact.worldid.numpy()[:nacon]; dist=d.contact.dist.numpy()[:nacon]
    tl=np.zeros(W,bool); tr=np.zeros(W,bool); ogs=ID["obj_geoms"]; LP,RP=ID["lpad"],ID["rpad"]
    for i in range(nacon):
        if dist[i]>1e-3: continue
        a,b=int(geom[i,0]),int(geom[i,1]); w=int(wid[i])
        if (a==LP and b in ogs) or (b==LP and a in ogs): tl[w]=True
        if (a==RP and b in ogs) or (b==RP and a in ogs): tr[w]=True
    return nacon, tl, tr

print("\n--- close phase (object pinned) ---")
for s in range(420):
    mjw.step(m,d)
    if s in (0,20,60,120,250,419):
        wp.synchronize()
        nacon,tl,tr=touch_dbg()
        q=d.qpos.numpy()
        print(f"  step {s:3d}: jl[0]={q[0,ID['jl_adr']]:+.4f} jr[0]={q[0,ID['jr_adr']]:+.4f} "
              f"nacon={nacon} touchL={tl.tolist()} touchR={tr.tolist()}")
wp.synchronize()
nacon,tl,tr=touch_dbg()
print("after close grip_est:", (tl&tr).tolist())
