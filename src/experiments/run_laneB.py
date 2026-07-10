"""Lane B — the EXOTIC net: a learned material embedding that DENOISES an imperfect
material estimate beats using the raw estimate; ties when the estimate is clean.

TWO noise models (both kept, run side by side):
  - GAUSS : sensor read-noise. descriptor = [z(rho,mu,e,H) + N(0,sigma) per-sample,
            + D distractor dims]. A stylized "noisy probe" model.
  - VLM   : the REALISTIC deployment model. A VLM looks at the object and GUESSES
            the material; with error-rate `conf` it reports a WRONG (physically
            SIMILAR) material -> you look up THAT material's table row. So the
            descriptor is a (sometimes-wrong) clean table row, not Gaussian noise.
            This matches "params are table lookups given the material; the noise is
            uncertainty over WHICH material". Confusions go to attribute-space
            neighbors (ceramic<->glass<->stone), as a real VLM does.

In BOTH, the grasp-HOLD label is UNTOUCHED — only the material's INPUT is corrupted
(a legitimate reframe, not label engineering). The embedding wins because, seeing
many imperfect reads of the SAME true material, its bottleneck + per-material center
loss recover a stable code (denoise / vote-down wrong guesses); the raw->head path
sees a fresh imperfect vector each sample and cannot.

Honesty anchor: the clean condition (sigma=0 / conf=0) must reproduce the TIE.
LOMO zero-shot: at TRAIN the VLM only confuses among TRAIN materials (no held-out
leak); at TEST the held-out (unseen) material is confused with KNOWN neighbors
(realistic: a new material is mistaken for a familiar similar one).

Usage:
  python -m src.experiments.run_laneB --data cache/resim_v2 --seeds 0 1 2
  python -m src.experiments.run_laneB --data cache/resim_v2_mjx_full --seeds 0 1 2 --max-grasps 60000
"""
import os, sys, json, time, argparse
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import torch
import torch.nn as nn
torch.set_num_threads(2)
from sklearn.metrics import balanced_accuracy_score
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
GEOM = ["antipodal_min", "antipodal_left", "antipodal_right", "grasp_width_mesh",
        "width_slack", "normal_disagreement", "moment_arm", "logV"]


def load(data_dir, max_grasps, seed):
    import pandas as pd
    p = os.path.join(REPO, data_dir)
    base = pd.read_csv(os.path.join(p, "base_grasps_sim.csv"))
    Lab = np.load(os.path.join(p, "sim_labels.npy")).astype(np.int64)
    meta = json.load(open(os.path.join(p, "physics_table.json")))
    keep = base.dropna(subset=GEOM + ["V"]).index.to_numpy()
    base = base.loc[keep].reset_index(drop=True); Lab = Lab[keep]
    if max_grasps and len(base) > max_grasps:
        idx = np.random.default_rng(seed).choice(len(base), max_grasps, replace=False)
        base = base.iloc[idx].reset_index(drop=True); Lab = Lab[idx]
    geom = base[GEOM].to_numpy(np.float32)
    raw = np.asarray(meta["raw"], float)            # (M,4) clean attrs
    is_real = meta.get("is_real", [True] * len(meta["materials"]))
    return geom, Lab, raw, meta["materials"], is_real


def confusion_weights(raw):
    """(M,M) row-normalized 'wrong-material' weights ~ attribute-space proximity.

    A VLM confuses materials that look/behave similarly. We model that with a
    Gaussian kernel on the global z-scored attribute distance; diagonal=0 (a 'wrong'
    guess is never the true one). Used only to PICK which wrong material is reported.
    """
    z = (raw - raw.mean(0)) / np.where(raw.std(0) == 0, 1, raw.std(0))
    D2 = ((z[:, None, :] - z[None, :, :]) ** 2).sum(-1)
    s = np.sqrt(np.median(D2[D2 > 0]))
    W = np.exp(-D2 / (2 * s * s)); np.fill_diagonal(W, 0.0)
    W = W / W.sum(1, keepdims=True)
    return W


class HeadNet(nn.Module):
    def __init__(self, geom_dim, mat_in, emb_dim, mode, hidden=64, hyp_hidden=32):
        super().__init__()
        self.mode = mode
        if mode == "hyper":
            self.g = nn.Sequential(nn.Linear(mat_in, hyp_hidden), nn.ReLU(),
                                   nn.Linear(hyp_hidden, emb_dim))
            head_in = geom_dim + emb_dim
        elif mode == "blind":
            self.g = None; head_in = geom_dim
        else:  # raw
            self.g = None; head_in = geom_dim + mat_in
        self.head = nn.Sequential(nn.Linear(head_in, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU(),
                                  nn.Linear(hidden, 1))

    def mat_code(self, desc):
        return self.g(desc) if self.g is not None else desc

    def forward(self, geom, desc):
        if self.mode == "blind":
            return self.head(geom).view(-1)
        return self.head(torch.cat([geom, self.mat_code(desc)], 1)).view(-1)


def run_lomo(mode, geom, Lab, raw, level, D, seed, noise_model="gauss", wrongW=None,
             epochs=8, center_lambda=0.0, emb_dim=8, test_idx=None):
    """LOMO over all materials -> per-material decisive-subset balanced accuracy.
    level = sigma (gauss) or conf error-rate (vlm)."""
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    n, M = geom.shape[0], raw.shape[0]
    decisive = (Lab.min(1) == 0) & (Lab.max(1) == 1)
    dec_idx = np.where(decisive)[0]
    Kdesc = 4 + D
    gm = geom.mean(0); gs = geom.std(0); gs[gs == 0] = 1
    geomz = torch.tensor((geom - gm) / gs, device=DEV)
    tests = test_idx if test_idx is not None else list(range(M))
    baccs = {}
    for mi in tests:
        keep = np.array([k for k in range(M) if k != mi])   # TRAIN on all others (real + synthetic)
        sub = raw[keep]; mean = sub.mean(0); std = sub.std(0); std[std == 0] = 1
        z = (raw - mean) / std                       # z from TRAIN materials only

        def report(true_m, rg, allow_all):
            """VLM-reported material per sample (confusion). Train: among keep only."""
            rep = true_m.copy()
            if level <= 0:
                return rep
            flip = rg.random(len(true_m)) < level
            for t in np.unique(true_m[flip]):
                sel = np.where(flip & (true_m == t))[0]
                cand = np.arange(M) if allow_all else keep
                cand = cand[cand != t]
                w = wrongW[t, cand].astype(float); w = w / w.sum()
                rep[sel] = rg.choice(cand, size=len(sel), p=w)
            return rep

        def make_desc(true_m, rg, allow_all=False):
            if noise_model == "vlm":
                base4 = z[report(true_m, rg, allow_all)].astype(np.float32)
            else:  # gauss
                base4 = z[true_m].astype(np.float32)
                if level > 0:
                    base4 = base4 + rg.normal(0, level, size=base4.shape).astype(np.float32)
            dist = rg.normal(0, 1.0, size=(len(true_m), D)).astype(np.float32) if D > 0 else np.zeros((len(true_m), 0), np.float32)
            return np.concatenate([base4, dist], 1)

        tr_g = np.repeat(np.arange(n), len(keep))
        tr_m = np.tile(keep, n)
        ytr = torch.tensor(Lab[tr_g, tr_m], dtype=torch.float32, device=DEV)
        net = HeadNet(geom.shape[1], Kdesc, emb_dim, mode).to(DEV)
        pos = float(ytr.mean())
        pw = torch.tensor([(1 - pos) / max(pos, 1e-6)], device=DEV) if 0 < pos < 1 else torch.tensor([1.0], device=DEV)
        bce = nn.BCEWithLogitsLoss(pos_weight=pw)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
        N = len(tr_g); bs = 8192
        net.train()
        for _ in range(epochs):
            perm = rng.permutation(N)
            for i in range(0, N, bs):
                b = perm[i:i + bs]
                mj = tr_m[b]
                desc = torch.tensor(make_desc(mj, rng, allow_all=False), device=DEV)
                gz = geomz[tr_g[b]]
                opt.zero_grad()
                logit = net(gz, desc)
                loss = bce(logit, ytr[b])
                if center_lambda > 0 and mode == "hyper":
                    code = net.mat_code(desc)
                    mm = torch.tensor(mj, device=DEV); uniq = torch.unique(mm); reg = 0.0
                    for u in uniq:
                        sel = mm == u
                        if sel.sum() > 1:
                            c = code[sel]; reg = reg + ((c - c.mean(0, keepdim=True)) ** 2).mean()
                    loss = loss + center_lambda * reg / len(uniq)
                loss.backward(); opt.step()
        net.eval()
        eg = dec_idx; em = np.full(len(eg), mi)
        rg_eval = np.random.default_rng(1000 + seed)
        with torch.no_grad():
            desc = torch.tensor(make_desc(em, rg_eval, allow_all=True), device=DEV)  # unseen mat confused w/ known
            p = torch.sigmoid(net(geomz[eg], desc)).cpu().numpy()
        y = Lab[eg, mi]; pred = (p >= 0.5).astype(int)
        baccs[mi] = balanced_accuracy_score(y, pred) if len(np.unique(y)) > 1 else np.nan
    return np.array([baccs[i] for i in tests])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="cache/resim_v2")
    ap.add_argument("--max-grasps", type=int, default=3000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--center-lambda", type=float, default=0.5)
    ap.add_argument("--out", default="outputs/laneB")
    args = ap.parse_args(argv)
    outdir = os.path.join(REPO, args.out); os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    geom, Lab, raw, mats, is_real = load(args.data, args.max_grasps, seed=0)
    M = len(mats); wrongW = confusion_weights(raw)
    test_idx = [i for i, r in enumerate(is_real) if r]   # TEST only on REAL materials
    T = len(test_idx)
    print(f"[B] data={args.data} grasps={len(geom)} M={M} (test su {T} REALI / train su {M} reali+sintetici) "
          f"dev={DEV} seeds={args.seeds} decisive={((Lab.min(1)==0)&(Lab.max(1)==1)).mean():.3f}")

    # (noise_model, label, level, D)
    sweeps = {
        "gauss": [("clean", 0.0, 0), ("med", 0.7, 16), ("hi", 1.0, 32)],
        "vlm":   [("clean", 0.0, 0), ("med", 0.30, 0), ("hi", 0.50, 0)],  # level = VLM error rate
    }
    res = {"data": args.data, "n_grasps": int(len(geom)), "seeds": args.seeds, "models": {}}

    def multi(mode, nm, level, D, cl=0.0):
        return np.nanmean([run_lomo(mode, geom, Lab, raw, level, D, s, nm, wrongW,
                                    args.epochs, cl, test_idx=test_idx) for s in args.seeds], axis=0)

    def gap(a, b):
        d = a - b; m = float(np.nanmean(d)); msk = np.isfinite(a) & np.isfinite(b)
        try: p = float(wilcoxon(a[msk], b[msk]).pvalue)
        except Exception: p = float("nan")
        return m, p

    for nm, cfgs in sweeps.items():
        res["models"][nm] = {}
        print(f"\n########## NOISE MODEL: {nm} ##########")
        for name, level, D in cfgs:
            rawn = multi("raw", nm, level, D)
            hypc = multi("hyper", nm, level, D, args.center_lambda)
            gC, pC = gap(hypc, rawn)
            res["models"][nm][name] = {
                "level": level, "D": D, "raw_noisy": float(np.nanmean(rawn)),
                "hyper_center": float(np.nanmean(hypc)), "hyperC_vs_raw": gC, "p_hyperC": pC,
                "n_materials_improved": int(np.nansum((hypc - rawn) > 0)),
            }
            print(f"  {name:6s} level={level} D={D:>2} | raw={np.nanmean(rawn):.4f} "
                  f"hyperC={np.nanmean(hypc):.4f}  gap={gC:+.4f} p={pC:.3g}  [{int(np.nansum((hypc-rawn)>0))}/{T} reali]")

    res["elapsed_s"] = time.time() - t0
    json.dump(res, open(os.path.join(outdir, "results.json"), "w"), indent=2)

    # plot: one panel per noise model
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, nm in zip(axes, ["gauss", "vlm"]):
        names = [c[0] for c in sweeps[nm]]
        xl = {"gauss": ["pulito", "σ0.7\nD16", "σ1.0\nD32"], "vlm": ["pulito", "VLM err\n30%", "VLM err\n50%"]}[nm]
        rn = [res["models"][nm][n]["raw_noisy"] for n in names]
        hc = [res["models"][nm][n]["hyper_center"] for n in names]
        gp = [res["models"][nm][n]["hyperC_vs_raw"] for n in names]
        pp = [res["models"][nm][n]["p_hyperC"] for n in names]
        x = range(len(names))
        ax.plot(list(x), rn, 'o-', color="#d62728", lw=2.4, ms=9, label="RAW (stima grezza)")
        ax.plot(list(x), hc, '^-', color="#2ca02c", lw=2.8, ms=10, label="Embedding+denoising")
        for i, (g, p) in enumerate(zip(gp, pp)):
            ax.annotate(f"+{g:.3f}\np={p:.2g}", (i, hc[i]), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=8, color="#2ca02c")
        ax.set_xticks(list(x)); ax.set_xticklabels(xl)
        ax.set_title(f"rumore = {'sensore (gauss)' if nm=='gauss' else 'confusione VLM'}")
        ax.set_ylabel("acc decisivo (LOMO)"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.suptitle(f"Lane B — embedding-denoising vs raw, due modelli di rumore ({args.data.split('/')[-1]}, {len(args.seeds)} seed)")
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "curve.png"), dpi=130, bbox_inches="tight")
    print(f"\n[B] elapsed {time.time()-t0:.0f}s -> {outdir}/results.json + curve.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
