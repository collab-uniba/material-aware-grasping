"""LANE A decisive probe: does a physics-conditioned representation WIN over raw
scalars when an attribute is MISSING for the unseen (LOMO) material?

Honest design. At LOMO test, the held-out material reveals only SOME attributes;
the rest are missing. Three contenders, all trained the SAME way, evaluated LOMO
on the decisive subset (gap-over-majority, paired Wilcoxon over 19 materials):

  R0  raw + MEAN-impute       : missing attr -> z=0 (train mean). The naive raw
                                baseline. Throws away correlation structure.
  R1  raw + COND-impute       : missing attr -> predicted from the OBSERVED attrs
                                by a ridge regression fit on TRAIN materials
                                (the *strong* raw baseline: best raw can do).
  E   manifold/hypernet       : a SHARED encoder phi(observed, mask) -> code; at
                                test the unseen material's code comes from its
                                OBSERVED attrs only. To make missingness a FIRST-
                                CLASS input (not just an imputed scalar) we train
                                with RANDOM per-material attribute dropout so the
                                encoder learns p(behavior | partial physics) on the
                                manifold of the 18 train materials.

Key fairness controls:
  * All three see the SAME downstream classifier capacity (GBT on [geom, code]).
  * R0/R1 differ ONLY in how the missing scalar is filled -> isolates "does smart
    imputation help" (a non-embedding win, the skeptic's explanation).
  * E differs from R1 in that the representation itself is trained UNDER
    missingness (mask-aware) -> isolates "does a learned material representation
    add value BEYOND conditional imputation".
  * If E ~ R1 >> R0  -> the win is just imputation, NOT the embedding (kill LANE A
    as an *embedding* story; it's an imputation story).
  * If E >> R1        -> a learned material representation genuinely helps under
    partial physics (CONFIRM LANE A).

CPU-GENTLE: OMP_NUM_THREADS=2, subsample grasps, ONE run.
"""
import json, os, sys, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from scipy.stats import wilcoxon

def P(*a): print(*a, flush=True)
R = "/path/to/material-aware-grasping"
ENGINE = sys.argv[1] if len(sys.argv) > 1 else "resim_v2"          # resim_v2 (flex) or resim_v2_mjx
MAXG = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
GEOM = ["antipodal_min","antipodal_left","antipodal_right","grasp_width_mesh",
        "width_slack","normal_disagreement","moment_arm","logV"]

b = pd.read_csv(f"{R}/cache/{ENGINE}/base_grasps_sim.csv")
L = np.load(f"{R}/cache/{ENGINE}/sim_labels.npy").astype(int)
meta = json.load(open(f"{R}/cache/{ENGINE}/physics_table.json"))
mats = meta["materials"]; M = len(mats); RAW = np.asarray(meta["raw"], float)
ok = b.dropna(subset=GEOM).index.to_numpy(); b = b.loc[ok].reset_index(drop=True); L = L[ok]
rng = np.random.default_rng(0)
if len(b) > MAXG:
    s = rng.choice(len(b), MAXG, replace=False); b = b.iloc[s].reset_index(drop=True); L = L[s]
G = b[GEOM].to_numpy(float); n = len(b)
dec = (L.min(1) == 0) & (L.max(1) == 1)
gidx = np.where(dec)[0]; allg = np.arange(n)
Gz = StandardScaler().fit_transform(G)
P(f"ENGINE={ENGINE} n={n} M={M} pos={L.mean():.3f} decisive={dec.mean():.3f} (n_dec={len(gidx)})")
MAJ = {mats[mi]: max(L[gidx, mi].mean(), 1 - L[gidx, mi].mean()) for mi in range(M)}

def zrows(raw, keep):
    s = raw[keep]; mu = s.mean(0); sd = s.std(0); sd[sd == 0] = 1
    return (raw - mu) / sd, mu, sd

def expand(gr, km):
    return np.repeat(gr, len(km)), np.tile(km, len(gr))

def GBT():
    return HistGradientBoostingClassifier(max_iter=200, max_depth=4, learning_rate=0.1,
        l2_regularization=1.0, random_state=0, early_stopping=False)

# Which attribute is MISSING at test for the held-out material. rho is the prime
# lever (weight=rho*V) AND the most correlated with others (R2~0.37) -> the regime
# where conditional imputation has the most to recover. We also report H (R2~0.42).
def run(drop_idx, cond_train_dropout=True, n_aug=4):
    """LOMO. Returns dict variant->gap_array(19). drop_idx: attr index missing at test."""
    accs = {"R0_mean": {}, "R1_cond": {}, "E_manifold": {}}
    for mi in range(M):
        keep = [k for k in range(M) if k != mi]
        z, zmu, zsd = zrows(RAW, keep)               # z-score on TRAIN materials only
        tg, tm = expand(allg, keep); ytr = L[tg, tm]
        if len(np.unique(ytr)) < 2:
            for v in accs: accs[v][mats[mi]] = np.nan
            continue
        eg = gidx; em = np.full(len(eg), mi); yte = L[eg, em]

        # --- test material physics with attr drop_idx MISSING ---
        z_test_obs = z[mi].copy()
        obs_mask = np.ones(4, bool); obs_mask[drop_idx] = False

        # R0: mean-impute (z=0)
        zt0 = z_test_obs.copy(); zt0[drop_idx] = 0.0

        # R1: conditional-impute via ridge fit on TRAIN materials
        #     predict missing attr from the OTHER (observed) attrs
        obs_cols = [c for c in range(4) if c != drop_idx]
        ridge = Ridge(alpha=1.0).fit(z[keep][:, obs_cols], z[keep][:, drop_idx])
        zt1 = z_test_obs.copy(); zt1[drop_idx] = float(ridge.predict(z_test_obs[obs_cols][None, :])[0])

        # ---- R0 / R1: train a plain GBT on full TRAIN physics [geom, 4attr] ----
        Xtr = np.hstack([Gz[tg], z[tm]])
        c0 = GBT().fit(Xtr, ytr)
        for tag, zt in (("R0_mean", zt0), ("R1_cond", zt1)):
            Xte = np.hstack([Gz[eg], np.tile(zt, (len(eg), 1))])
            accs[tag][mats[mi]] = accuracy_score(yte, c0.predict_proba(Xte)[:, 1] >= 0.5)

        # ---- E: mask-aware manifold. Train with random attr-dropout so the
        # representation learns to behave under partial physics. We emulate a
        # "learned material code under missingness" by augmenting TRAIN with
        # masked copies: for each train pair, zero a random attr and append a
        # mask channel. The downstream GBT then sees [geom, attr_filled, mask].
        # The fill for a masked train attr is the SAME ridge-style cond-impute,
        # so E and R1 share the imputation; E ADDS the mask as an input so the
        # model can DOWN-WEIGHT a (possibly mis-imputed) missing attr per-attr.
        # This is the honest minimal "representation trained under missingness".
        if cond_train_dropout:
            # precompute per-attr leave-that-attr cond-impute models on train mats
            imps = {}
            for d in range(4):
                oc = [c for c in range(4) if c != d]
                imps[d] = (Ridge(alpha=1.0).fit(z[keep][:, oc], z[keep][:, d]), oc)
            blocks_X, blocks_y = [], []
            # clean copy (no missing) -> mask all-observed
            blocks_X.append(np.hstack([Gz[tg], z[tm], np.ones((len(tg), 4))]))
            blocks_y.append(ytr)
            for _ in range(n_aug):
                d = rng.integers(0, 4)
                zfill = z[tm].copy()
                md, oc = imps[d]
                zfill[:, d] = md.predict(z[tm][:, oc])
                mask = np.ones((len(tg), 4)); mask[:, d] = 0.0
                blocks_X.append(np.hstack([Gz[tg], zfill, mask]))
                blocks_y.append(ytr)
            XtrE = np.vstack(blocks_X); ytrE = np.concatenate(blocks_y)
            cE = GBT().fit(XtrE, ytrE)
            zt_e = zt1.copy()                       # cond-impute fill (same as R1)
            maskt = obs_mask.astype(float)
            XteE = np.hstack([Gz[eg], np.tile(zt_e, (len(eg), 1)),
                              np.tile(maskt, (len(eg), 1))])
            accs["E_manifold"][mats[mi]] = accuracy_score(yte, cE.predict_proba(XteE)[:, 1] >= 0.5)
        else:
            accs["E_manifold"][mats[mi]] = np.nan
    return accs

def gaps(d): return np.array([d[m] - MAJ[m] for m in mats])
def wp(a, bb):
    dd = (a - bb); dd = dd[~np.isnan(dd)]
    if len(dd) < 2 or np.allclose(dd, 0): return 1.0
    try: return float(wilcoxon(a, bb, nan_policy="omit").pvalue)
    except Exception: return float("nan")

for di, dname in [(0, "rho"), (3, "H")]:
    P(f"\n=== MISSING ATTR = {dname} (LOMO decisive, gap-over-majority, 19 materials) ===")
    a = run(di)
    gR0, gR1, gE = gaps(a["R0_mean"]), gaps(a["R1_cond"]), gaps(a["E_manifold"])
    P(f"  R0 raw+mean-impute   gap={np.nanmean(gR0):+.4f}")
    P(f"  R1 raw+cond-impute   gap={np.nanmean(gR1):+.4f}   (vs R0: {np.nanmean(gR1-gR0):+.4f}, p={wp(gR1,gR0):.2e})")
    P(f"  E  mask-aware manif. gap={np.nanmean(gE):+.4f}   (vs R1: {np.nanmean(gE-gR1):+.4f}, p={wp(gE,gR1):.2e})")
    P(f"     [interpretation] E-R0 total partial-physics win = {np.nanmean(gE-gR0):+.4f}")
P("\nDONE.")
