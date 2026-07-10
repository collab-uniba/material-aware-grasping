"""DECISIVE PROBE — does a learned material MANIFOLD beat raw mean-impute when
attributes are PARTIALLY OBSERVED for an unseen material?

The prior negative ("embedding ties raw") was established with the FULL clean
(rho,mu,e,H) given for every material, including the held-out one. The honest
opening: an embedding/hypernetwork lives on the low-D manifold of REAL materials,
so when k of 4 attrs are HIDDEN for an unseen material, it can INTERPOLATE the
missing attrs from the observed ones along the manifold, whereas raw scalars must
IMPUTE (mean = train-population mean). If real materials are correlated/structured
(they are: dense things are also hard, etc.), manifold-impute should beat
mean-impute, and the gap should OPEN as k grows.

Protocol: LOMO, decisive subset, paired over the 19 materials, k masked in 0..3.
Two imputers for the held-out material's hidden attrs:
  - MEAN  : hidden attr := train-material mean (== 0 in train z-space)  [raw baseline]
  - MANIF : hidden attr := kNN-regression on TRAIN materials from OBSERVED attrs
            (a stand-in for what a learned hypernetwork g(observed)->emb does)
Classifier identical for both arms: LogReg on [geom_z, mat_z, geom x mat products]
so the mu*antipodal / rho*V physics couplings are representable. Same features,
same training rows, ONLY the held-out material's attr vector differs by imputer.

CPU-GENTLE: subsample <=3000 grasps, OMP_NUM_THREADS=2, LogReg (seconds).
"""
import os, json, itertools
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from scipy.stats import wilcoxon

ROOT = "/path/to/material-aware-grasping"
RNG = np.random.default_rng(0)
GEOM = ["antipodal_min", "antipodal_left", "antipodal_right", "grasp_width_mesh",
        "width_slack", "normal_disagreement", "moment_arm", "logV"]
N_SUB = 3000
KNN_K = 5  # neighbours on the train-material manifold

# ---------- load ----------
base = pd.read_csv(f"{ROOT}/cache/resim_v2/base_grasps_sim.csv")
Lab = np.load(f"{ROOT}/cache/resim_v2/sim_labels.npy")          # (7200, 19)
pt = json.load(open(f"{ROOT}/cache/resim_v2/physics_table.json"))
mats = pt["materials"]; attrs = np.array(pt["raw"], float)       # (19, 4) rho,mu,e,H
M = len(mats)
base = base.iloc[:Lab.shape[0]].reset_index(drop=True)
keep = base.dropna(subset=GEOM).index.to_numpy()
# decisive grasps: label flips across materials
decisive = (Lab.min(1) == 0) & (Lab.max(1) == 1)
dec_idx = np.intersect1d(keep, np.where(decisive)[0])
if len(dec_idx) > N_SUB:
    dec_idx = RNG.choice(dec_idx, N_SUB, replace=False)
G = base.loc[dec_idx, GEOM].to_numpy(np.float32)               # (n, 8) geometry
y_all = Lab[dec_idx]                                            # (n, 19) labels
n = len(dec_idx)
print(f"decisive grasps used: {n}  | materials: {M} | geom dims: {len(GEOM)}")

def zfit(X):
    m = X.mean(0); s = X.std(0) + 1e-8; return m, s
# geometry z-stats over the subsample (fixed across arms)
gm, gs = zfit(G)
Gz = (G - gm) / gs

def feat(geomz, matz_row):
    """geom_z, mat_z, and geom x mat interaction products (captures couplings)."""
    nrow = geomz.shape[0]
    mat = np.tile(matz_row, (nrow, 1))                         # (nrow, 4)
    inter = (geomz[:, :, None] * mat[:, None, :]).reshape(nrow, -1)  # (nrow, 8*4)
    return np.hstack([geomz, mat, inter])

def knn_impute(attr_z_train, train_rows, observed_mask, query_obs):
    """Predict hidden attrs of the held-out material from observed ones via kNN
    on TRAIN materials (the 'manifold'). attr_z_train: (M_tr,4) z-scored over train.
    query_obs: the held-out material's z-scored OBSERVED attrs (hidden entries 0)."""
    obs = np.where(observed_mask)[0]
    if len(obs) == 0:                                          # nothing observed -> mean (==0)
        return np.zeros(4)
    d = np.linalg.norm(attr_z_train[:, obs] - query_obs[obs][None, :], axis=1)
    nn = np.argsort(d)[:min(KNN_K, len(d))]
    w = 1.0 / (d[nn] + 1e-6); w /= w.sum()
    pred = (w[:, None] * attr_z_train[nn]).sum(0)              # weighted mean of neighbours
    out = query_obs.copy(); out[~observed_mask] = pred[~observed_mask]
    return out

# ---------- LOMO sweep over k masked ----------
results = {}  # k -> {'mean':[per-mat bacc], 'manif':[per-mat bacc]}
all_masks = {k: list(itertools.combinations(range(4), k)) for k in range(4)}

for k in range(4):
    mean_bacc, manif_bacc = [], []
    for mi in range(M):                                        # hold out material mi
        tr = [j for j in range(M) if j != mi]
        # z-score attrs over TRAIN materials only (zero-shot honesty)
        am = attrs[tr].mean(0); asd = attrs[tr].std(0) + 1e-8
        attr_z_tr = (attrs[tr] - am) / asd                    # (18,4)
        ho_z_full = (attrs[mi] - am) / asd                    # held-out, fully observed (z)

        # build train features+labels once per held-out material (all train mats)
        Xtr, ytr = [], []
        for ti, t in enumerate(tr):
            Xtr.append(feat(Gz, attr_z_tr[ti])); ytr.append(y_all[:, t])
        Xtr = np.vstack(Xtr); ytr = np.concatenate(ytr)
        clf = LogisticRegression(max_iter=200, C=1.0)
        clf.fit(Xtr, ytr)
        yte = y_all[:, mi]
        if len(np.unique(yte)) < 2:                            # held-out mat not decisive here
            continue

        # average over all mask placements of size k (fair, not cherry-picked)
        mb, cb = [], []
        for combo in all_masks[k]:
            observed_mask = np.ones(4, bool); observed_mask[list(combo)] = False
            # MEAN impute: hidden -> 0 (train mean in z-space)
            v_mean = ho_z_full.copy(); v_mean[~observed_mask] = 0.0
            # MANIFOLD impute: hidden -> kNN on train materials from observed
            v_manif = knn_impute(attr_z_tr, tr, observed_mask, ho_z_full.copy())
            for vrow, store in ((v_mean, mb), (v_manif, cb)):
                Xte = feat(Gz, vrow)
                pred = clf.predict(Xte)
                store.append(balanced_accuracy_score(yte, pred))
        mean_bacc.append(np.mean(mb)); manif_bacc.append(np.mean(cb))
    results[k] = {"mean": np.array(mean_bacc), "manif": np.array(manif_bacc)}

# ---------- report ----------
print("\n=== LOMO partial-attribute probe (decisive-subset balanced acc) ===")
print(f"{'k masked':>9} | {'MEAN-impute':>11} | {'MANIF-impute':>12} | {'gap(manif-mean)':>15} | {'wilcoxon p':>10} | n_mat")
for k in range(4):
    m = results[k]["mean"]; c = results[k]["manif"]
    gap = c - m
    try:
        p = wilcoxon(c, m).pvalue if np.any(gap != 0) else 1.0
    except Exception:
        p = float("nan")
    print(f"{k:>9} | {m.mean():>11.4f} | {c.mean():>12.4f} | {gap.mean():>+15.4f} | {p:>10.4g} | {len(m)}")

# k=0 sanity: both arms identical (full obs) -> gap must be ~0
print("\nk=0 must show ~0 gap (full observation, no imputation) -> sanity check.")
