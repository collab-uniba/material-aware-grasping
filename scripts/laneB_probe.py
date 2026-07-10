"""LANE B decisive probe: does a learned material EMBEDDING beat RAW when the
material is delivered as a NOISY, HIGH-DIM sensory descriptor (no clean constants)?

One probe, capped hard. LOMO protocol (unseen material, zero-shot). GPU, tiny CPU.

Setup (honest, realistic): in deployment you do NOT measure rho,mu,e,H exactly.
You get a noisy proxy s = [z_attrs + eps , distractors] of dimension 4+D, with
eps ~ N(0, sigma) drawn PER GRASP-MATERIAL SAMPLE (sensor noise, not a fixed
per-material constant). Distractors are pure noise dims (irrelevant sensor
channels). This is the input EVERY model sees -- no model gets the clean table.

Models (all LOMO zero-shot, identical data, matched head):
  RAW_noisy   : feed the (4+D) noisy descriptor straight to the shared head.
  HYPER_noisy : g_theta(4+D)->emb(8)->head. A learned material code; the
                bottleneck + (for the physics-prior variant) a denoising loss
                averages noise across the material's many grasps.
  HYPER_phys  : same hypernet, but trained with a contrastive/center loss that
                pulls all samples of one material to a shared code (denoise prior).

Headline comparison: HYPER vs RAW on decisive-subset balanced accuracy, paired
over held-out materials (Wilcoxon). If the embedding's bottleneck genuinely
denoises better than letting the head see raw noise, HYPER > RAW.

We ALSO report the sigma=0, D=0 control (clean constants) -> must reproduce the
known tie/loss, proving we did not rig the comparison.
"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import torch
import torch.nn as nn
torch.set_num_threads(2)
from sklearn.metrics import balanced_accuracy_score
from scipy.stats import wilcoxon

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
GEOM = ["antipodal_min","antipodal_left","antipodal_right","grasp_width_mesh",
        "width_slack","normal_disagreement","moment_arm","logV"]

def load(max_grasps=3000, seed=0):
    import pandas as pd
    base = pd.read_csv(os.path.join(REPO,"cache/resim_v2/base_grasps_sim.csv"))
    Lab = np.load(os.path.join(REPO,"cache/resim_v2/sim_labels.npy")).astype(np.int64)
    meta = json.load(open(os.path.join(REPO,"cache/resim_v2/physics_table.json")))
    keep = base.dropna(subset=GEOM+["V"]).index.to_numpy()
    base = base.loc[keep].reset_index(drop=True); Lab = Lab[keep]
    if len(base) > max_grasps:
        idx = np.random.default_rng(seed).choice(len(base), max_grasps, replace=False)
        base = base.iloc[idx].reset_index(drop=True); Lab = Lab[idx]
    geom = base[GEOM].to_numpy(np.float32)
    raw = np.asarray(meta["raw"], float)            # (M,4)
    return geom, Lab, raw, meta["materials"]

class HeadNet(nn.Module):
    """Shared head over [geom_z, mat_repr]. mat_repr is either the raw descriptor
    or a hypernet-produced embedding."""
    def __init__(self, geom_dim, mat_in, emb_dim, mode, hidden=64, hyp_hidden=32):
        super().__init__()
        self.mode = mode
        if mode == "hyper":
            self.g = nn.Sequential(nn.Linear(mat_in, hyp_hidden), nn.ReLU(),
                                   nn.Linear(hyp_hidden, emb_dim))
            head_in = geom_dim + emb_dim
        else:  # raw
            self.g = None
            head_in = geom_dim + mat_in
        self.head = nn.Sequential(nn.Linear(head_in, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU(),
                                  nn.Linear(hidden, 1))
    def mat_code(self, desc):
        return self.g(desc) if self.g is not None else desc
    def forward(self, geom, desc):
        return self.head(torch.cat([geom, self.mat_code(desc)], 1)).view(-1)

def run_lomo(mode, geom, Lab, raw, sigma, D, seed, epochs=8, center_lambda=0.0,
             emb_dim=8):
    """LOMO over all materials. Returns per-material balanced-acc on decisive subset."""
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    n, M = geom.shape[0], raw.shape[0]
    decisive = (Lab.min(1)==0)&(Lab.max(1)==1)
    dec_idx = np.where(decisive)[0]
    geom_t = torch.tensor(geom, device=DEV)
    Kdesc = 4 + D
    baccs = {}
    for mi in range(M):
        keep = [k for k in range(M) if k != mi]
        # z-score physics from TRAIN materials only (genuine zero-shot)
        sub = raw[keep]; mean = sub.mean(0); std = sub.std(0); std[std==0]=1
        z = (raw - mean) / std                       # (M,4) clean z-attrs
        # geom z-score over all train grasps (geometry is shared)
        gm = geom.mean(0); gs = geom.std(0); gs[gs==0]=1
        geomz = torch.tensor((geom-gm)/gs, device=DEV)
        # build training pairs (grasp x train-material), descriptors corrupted per sample
        tr_g = np.repeat(np.arange(n), len(keep))
        tr_m = np.tile(keep, n)
        ytr = torch.tensor(Lab[tr_g, tr_m], dtype=torch.float32, device=DEV)
        # NOISY descriptor: clean z-attr + per-sample gauss noise, + D distractor dims
        def make_desc(gi, mj, rg):
            base4 = z[mj]                              # (B,4)
            noise = rg.normal(0, sigma, size=base4.shape).astype(np.float32)
            dist  = rg.normal(0, 1.0, size=(len(mj), D)).astype(np.float32) if D>0 else np.zeros((len(mj),0),np.float32)
            return np.concatenate([base4.astype(np.float32)+noise, dist], 1)
        net = HeadNet(geom.shape[1], Kdesc, emb_dim, mode).to(DEV)
        pos = float(ytr.mean()); pw = torch.tensor([(1-pos)/max(pos,1e-6)], device=DEV) if 0<pos<1 else torch.tensor([1.0],device=DEV)
        bce = nn.BCEWithLogitsLoss(pos_weight=pw)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
        N = len(tr_g); bs = 8192
        tr_m_t = torch.tensor(tr_m, device=DEV)
        net.train()
        for ep in range(epochs):
            perm = rng.permutation(N)
            for i in range(0, N, bs):
                b = perm[i:i+bs]
                gi, mj = tr_g[b], tr_m[b]
                desc = torch.tensor(make_desc(gi, mj, rng), device=DEV)
                gz = geomz[gi]
                opt.zero_grad()
                logit = net(gz, desc)
                loss = bce(logit, ytr[b])
                # center/denoise loss: pull samples of same material to shared code
                if center_lambda>0 and mode=="hyper":
                    code = net.mat_code(desc)
                    # per-material mean code in this batch
                    cl = code.new_zeros(loss.shape)
                    mm = torch.tensor(mj, device=DEV)
                    uniq = torch.unique(mm)
                    reg = 0.0
                    for u in uniq:
                        sel = mm==u
                        if sel.sum()>1:
                            c = code[sel]; reg = reg + ((c - c.mean(0,keepdim=True))**2).mean()
                    loss = loss + center_lambda*reg/len(uniq)
                loss.backward(); opt.step()
        # EVAL on held-out material: descriptor corrupted SAME way (test sensor noise)
        net.eval()
        eg = dec_idx; em = np.full(len(eg), mi)
        rg_eval = np.random.default_rng(1000+seed)   # fixed eval noise
        with torch.no_grad():
            desc = torch.tensor(make_desc(eg, em, rg_eval), device=DEV)
            p = torch.sigmoid(net(geomz[eg], desc)).cpu().numpy()
        y = Lab[eg, mi]; pred=(p>=0.5).astype(int)
        baccs[mi] = balanced_accuracy_score(y, pred) if len(np.unique(y))>1 else np.nan
    return np.array([baccs[i] for i in range(M)])

def main():
    t0=time.time()
    geom, Lab, raw, mats = load(max_grasps=3000, seed=0)
    print(f"[B] grasps={len(geom)} M={len(mats)} dev={DEV} decisive={((Lab.min(1)==0)&(Lab.max(1)==1)).mean():.3f}")
    configs = [
        ("CLEAN control sigma=0 D=0", 0.0, 0, 0.0),
        ("NOISY sigma=0.7 D=16",      0.7, 16, 0.0),
        ("NOISY sigma=1.0 D=32",      1.0, 32, 0.0),
    ]
    out={}
    for name, sigma, D, _ in configs:
        raw_b  = run_lomo("raw",   geom, Lab, raw, sigma, D, seed=0)
        hyp_b  = run_lomo("hyper", geom, Lab, raw, sigma, D, seed=0, center_lambda=0.0)
        hypc_b = run_lomo("hyper", geom, Lab, raw, sigma, D, seed=0, center_lambda=0.5)
        def cmp(a,b):
            d=a-b; m=np.nanmean(d)
            try: p=wilcoxon(a,b).pvalue
            except Exception: p=np.nan
            return m,p
        m1,p1 = cmp(hyp_b, raw_b); m2,p2 = cmp(hypc_b, raw_b)
        out[name]=dict(raw=float(np.nanmean(raw_b)), hyper=float(np.nanmean(hyp_b)),
                       hyper_center=float(np.nanmean(hypc_b)),
                       hyper_vs_raw=float(m1), p_hyper=float(p1),
                       hyperC_vs_raw=float(m2), p_hyperC=float(p2))
        print(f"\n=== {name} ===")
        print(f"  RAW_noisy     bacc={np.nanmean(raw_b):.4f}")
        print(f"  HYPER         bacc={np.nanmean(hyp_b):.4f}  (vs raw {m1:+.4f}, p={p1:.3f})")
        print(f"  HYPER+center  bacc={np.nanmean(hypc_b):.4f}  (vs raw {m2:+.4f}, p={p2:.3f})")
    out["elapsed_s"]=time.time()-t0
    json.dump(out, open(os.path.join(REPO,"outputs/laneB_probe.json"),"w"), indent=2)
    print(f"\n[B] elapsed {time.time()-t0:.0f}s")

if __name__=="__main__":
    sys.exit(main())
