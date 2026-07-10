"""Independent reproduction of the design-panel 'Candidate C' go/no-go (checkpoints 1-2).

Question: with COUNTERFACTUAL material augmentation on a gravity-on grasp-hold label,
does a PHYSICS-aware model generalize to a held-out material (LOMO) where an
IDENTITY/BLIND model collapses?  We build the label ourselves, no subagent numbers trusted.

label hold_{i,m} = 1  iff  mu_m * F_g * antipodal_min_i  >=  rho_m * V_i * g
  => equivalently hold iff (mu_m / rho_m) >= V_i*g/(F_g*antipodal_min_i) =: k_i  (per-grasp geom threshold)
"""
import glob, os, sys, json
import numpy as np
import pandas as pd
import h5py
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ROOT = "/path/to/material-aware-grasping"
G = 9.81
F_G = float(sys.argv[1]) if len(sys.argv) > 1 else 70.0

cache = pd.read_csv(os.path.join(ROOT, "cache/contact_strat/grasp_contact_strat.csv"))
cache = cache[(cache["contact_found"] == True) & (cache["n_contacts"] == 2)].copy()
cache = cache[cache["antipodal_min"] > 0].copy()
print(f"valid 2-contact grasps: {len(cache)}  objects: {cache['mesh_hash'].nunique()}")

# --- volume per (mesh_hash, scale) from the .h5 object/volume ---
dens = pd.read_csv(os.path.join(ROOT, "dataset/ShapeNetSem_dato/ShapeNetSem-backup/densities.csv"))
dens_rho = {r.Material: r.Density * 1000.0 for r in dens.itertuples()}   # g/cm^3 -> kg/m^3
dens_mu = {r.Material: r.StaticFrictionCoeff for r in dens.itertuples()}

vol = {}
hashes = cache["mesh_hash"].unique()
gdir = os.path.join(ROOT, "dataset/ShapeNetSem_dato/grasps")
for h in hashes:
    matches = glob.glob(os.path.join(gdir, f"*_{h}_*.h5"))
    if not matches:
        continue
    try:
        with h5py.File(matches[0], "r") as f:
            v = float(np.array(f["object/volume"]))
            sc = float(np.array(f["object/scale"])) if "object/scale" in f else np.nan
        vol[h] = (v, sc)
    except Exception as e:
        pass
print(f"volumes joined: {len(vol)}/{len(hashes)}")
cache["V"] = cache["mesh_hash"].map(lambda h: vol.get(h, (np.nan,))[0])
_feat = ["grasp_width_mesh", "width_slack", "normal_disagreement", "moment_arm", "antipodal_min"]
cache = cache.dropna(subset=["V"] + _feat)
cache = cache[cache["V"] > 0].reset_index(drop=True)   # drop signed-volume artifacts
samp = cache.iloc[0]
print(f"clean grasps: {len(cache)}  objects: {cache['mesh_hash'].nunique()}")
print(f"sample volume V={samp['V']:.3e} m^3 -> weight at rho=Granite(2800): {2800*samp['V']*G:.3f} N")
print(f"weight range over grasps x materials: "
      f"{min(dens_rho.values())*cache['V'].min()*G:.3f} .. {max(dens_rho.values())*cache['V'].max()*G:.1f} N")

# --- material set = the materials actually present in the strat cache ---
materials = sorted(cache["argmax_material"].dropna().unique().tolist())
materials = [m for m in materials if m in dens_rho]
print(f"materials ({len(materials)}): {materials}")
rho = np.array([dens_rho[m] for m in materials])
mu = np.array([dens_mu[m] for m in materials])
# z-scores over the material set (as the embedding ladder does)
rho_z = (rho - rho.mean()) / (rho.std() or 1.0)
mu_z = (mu - mu.mean()) / (mu.std() or 1.0)

# --- counterfactual long table: every grasp under every material ---
n = len(cache)
amin = cache["antipodal_min"].values
V = cache["V"].values
gid = np.arange(n)
geom_extra = cache[["grasp_width_mesh", "width_slack", "normal_disagreement", "moment_arm"]].values
mesh = cache["mesh_hash"].values
logV = np.log(V)

# capacity vs demand, broadcast (n_grasp x n_mat)
cap = (mu[None, :] * F_G * amin[:, None])         # holding capacity
dem = (rho[None, :] * V[:, None] * G)             # gravitational demand
hold = (cap >= dem).astype(int)                   # (n, M)
pos_rate = hold.mean()
print(f"\nF_g={F_G}N  overall pos-rate(hold)={pos_rate:.3f}")
per_mat_pos = hold.mean(axis=0)
print("per-material pos-rate:", {m: round(float(p),3) for m,p in zip(materials, per_mat_pos)})

# decisive grasps: label varies across materials
decisive = (hold.min(axis=1) == 0) & (hold.max(axis=1) == 1)
print(f"decisive fraction (flips under material swap): {decisive.mean():.3f}  (n_decisive={decisive.sum()})")

# --- LOMO: hold out one material entirely, test on its DECISIVE-grasp rows ---
def build_X(kind, mat_idx_arr, gi):
    geom = np.column_stack([amin[gi], logV[gi], geom_extra[gi]])
    if kind == "blind":
        return geom
    if kind == "identity":
        oh = np.zeros((len(gi), len(materials)))
        oh[np.arange(len(gi)), mat_idx_arr] = 1.0
        return np.column_stack([geom, oh])
    if kind == "physics":
        return np.column_stack([geom, rho_z[mat_idx_arr], mu_z[mat_idx_arr]])

rows_g = np.repeat(gid, len(materials))
rows_m = np.tile(np.arange(len(materials)), n)
rows_hold = hold.reshape(-1)
rows_decisive = decisive[rows_g]

res = {k: [] for k in ["blind", "identity", "physics"]}
per_material_gap = {}
for mi, mtest in enumerate(materials):
    test_mask = (rows_m == mi) & rows_decisive
    train_mask = (rows_m != mi)
    if test_mask.sum() < 20:
        continue
    y_tr = rows_hold[train_mask]
    if len(np.unique(y_tr)) < 2:
        continue
    y_te = rows_hold[test_mask]
    accs = {}
    for kind in ["blind", "identity", "physics"]:
        Xtr = build_X(kind, rows_m[train_mask], rows_g[train_mask])
        Xte = build_X(kind, rows_m[test_mask], rows_g[test_mask])
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
        clf.fit(Xtr, y_tr)
        acc = clf.score(Xte, y_te)
        accs[kind] = acc
        res[kind].append(acc)
    per_material_gap[mtest] = round(accs["physics"] - accs["identity"], 3)

def mean(x): return float(np.mean(x)) if x else float("nan")
print("\n=== LOMO held-out-material DECISIVE-grasp accuracy (counterfactual) ===")
print(f"  blind   (geom+logV)        : {mean(res['blind']):.3f}")
print(f"  identity(geom+onehot)      : {mean(res['identity']):.3f}")
print(f"  physics (geom+rho_z,mu_z)  : {mean(res['physics']):.3f}")
print(f"  GAP physics - identity     : {mean(res['physics'])-mean(res['identity']):+.3f}")
print(f"  GAP physics - blind        : {mean(res['physics'])-mean(res['blind']):+.3f}")
print("  per-material (physics-identity):", per_material_gap)
pos = sum(1 for v in per_material_gap.values() if v > 0)
print(f"  materials with positive gap: {pos}/{len(per_material_gap)}")

# --- in-distribution within-geometry matched-pairs sanity (blind must fail) ---
# For decisive grasps, a blind model cannot separate the holding vs dropping material
# because geom is identical; physics can. Quick proxy: train on all, measure acc on decisive rows.
print("\n=== in-distribution (all materials seen) decisive-row accuracy ===")
for kind in ["blind", "identity", "physics"]:
    dec = rows_decisive
    Xtr = build_X(kind, rows_m, rows_g); ytr = rows_hold
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    clf.fit(Xtr, ytr)
    acc = clf.score(build_X(kind, rows_m[dec], rows_g[dec]), rows_hold[dec])
    print(f"  {kind:8s}: {acc:.3f}")
