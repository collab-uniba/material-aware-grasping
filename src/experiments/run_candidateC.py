"""Candidate C — counterfactual material-causal grasp-HOLD experiment.

Reads the base grasps + multi-attribute physics table produced by
`build_counterfactual_labels.py`, expands each grasp COUNTERFACTUALLY over every
material in-memory (same geometry, different (rho,mu,e,H) -> the analytic hold
label flips), and trains the material-representation ladder:

  blind          : NONE (no material channel)                  — the floor
  identity-based : V0 one-hot, V1 random-emb, Vcat category-emb — CANNOT transfer
                   to an unseen material (no trained row) -> SANITY CHECK only
  physics-based  : Vraw raw 4 scalars, V2 physics-init emb, V3 V2+DensityAwareLoss,
                   V4 hypernet g(rho,mu,e,H)                    — can transfer zero-shot

Two protocols:
  KFOLD : StratifiedGroupKFold on objects (group=mesh_hash) -> unseen OBJECT,
          material SEEN (in-distribution).
  LOMO  : leave-one-material-out -> unseen MATERIAL (the headline novelty test).
          Physics z-scoring is recomputed from the TRAIN materials only (genuine
          zero-shot); the held-out material is transformed with the train stats.

METRICS (all on the DECISIVE subset = grasps whose label flips with material):
  * acc, and GAP-OVER-MAJORITY (acc - best-constant) — neutralizes the extreme
    per-material class skew (e.g. Metal P(hold)=0.07) that contaminates raw acc.
  * balanced accuracy (chance = 0.5 regardless of skew) and ROC-AUC (threshold-free).
Pooled (non-decisive) AUROC is NOT a headline (saturated by the trivial majority).

HONESTY (state in the report): the label is an analytic oracle WE define (a
phenomenological, gravity-grounded quasi-static capacity model — NOT the standard
force-closure criterion, NOT the FleX outcome). The scientific claim is a
CONDITIONAL IDENTIFIABILITY result: IF material is causal as our model assumes,
THEN a material-aware representation is necessary/sufficient to recover the
decision boundary under a counterfactual material intervention. Gaps are upper
bounds (the label is a closed-form function of the attributes). 'physics beats
identity' is structurally guaranteed (identity has no unseen-material row) -> it
is a sanity check; the real comparison is physics vs BLIND (does material help)
and EMBEDDING vs RAW (does a learned code beat the raw scalars).

Usage (CPU smoke):
  python -m src.experiments.run_candidateC --max-grasps 3000 --epochs 4 --seeds 0 --kfolds 2 --device cpu
Heavy GPU run (tmux):
  python -m src.experiments.run_candidateC --max-grasps 60000 --epochs 25 --seeds 0 1 2 --device cuda --protocol both
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
import zlib

import numpy as np
import pandas as pd

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.checkpoint import checkpoint as _ckpt  # noqa: E402
from sklearn.metrics import (roc_auc_score, balanced_accuracy_score,  # noqa: E402
                             average_precision_score, f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

from src.data.grasp_physics import hold_label, DEFAULTS  # noqa: E402
from src.models.novel.material_embedding import (  # noqa: E402
    OneHotMaterial, LearnableMaterialEmbedding, PhysicsConditionedEmbedding, DensityAwareLoss,
)
from src.models.foundation.pointnet import PointNetEncoder  # noqa: E402  (Antonio's exact encoder)
from src.experiments.run_a2_pointnet import (  # noqa: E402  (reuse VERIFIED pose + 6-DoF-GraspNet builder)
    POSE_COLS as A2_POSE_COLS, build_strong_input, build_canon_input, build_canon_local_input,
)
from src.models.novel.conditioning import FiLMConditioner  # noqa: E402  (MatFiLM)
from src.models.novel.wrench_fusion_net import WrenchFusionNet  # noqa: E402  (the novel net)
from src.eval.metrics import paired_wilcoxon, corrected_resampled_ttest  # noqa: E402
from src.eval.timing import append_ledger, save_timings, now_iso, host  # noqa: E402

GEOM_MODEL = ["antipodal_min", "antipodal_left", "antipodal_right", "grasp_width_mesh",
              "width_slack", "normal_disagreement", "moment_arm", "logV"]
VARIANTS = ["NONE", "V0_onehot", "V1_randemb", "Vcat_category",
            "Vraw_scalars", "V2_physemb", "V3_densityaware", "V4_hypernet"]
IDENTITY = ["V0_onehot", "V1_randemb", "Vcat_category"]
PHYSICS = ["Vraw_scalars", "V2_physemb", "V3_densityaware", "V4_hypernet"]
EMB_DIM = 8


class CandidateCNet(nn.Module):
    """Material-channel grasp-hold net. cond_mode:
      'concat' = material vector concatenated to geometry, shared MLP (baseline).
      'film'   = MatFiLM: material MODULATES geometry via FiLM (out=(1+gamma)*g+beta);
                 material is NOT concatenated (the conditioner's quality is the lever).
    log_lift = signed-log1p on geometry so the multiplicative physics is additive.
    """
    def __init__(self, variant, geom_dim, n_mat, n_cat, phys_z, hidden=64,
                 use_pointnet=False, point_emb_dim=256, cond_mode="concat",
                 log_lift=False, film_hidden=16, point_in_channels=3,
                 noisy_desc_dim=0, hyp_hidden=32, encoder="pointnet",
                 dual_stream=False, xattn_readout=False, aux=False):
        super().__init__()
        self.variant = variant
        self.cond_mode = cond_mode
        self.log_lift = log_lift
        self.noisy = noisy_desc_dim > 0
        # point_in_channels=4 for the grasp-CONDITIONED 6-DoF-GraspNet strong input
        # (object points + transformed gripper points + binary indicator channel);
        # 3 for the (legacy, per-object) xyz-only cloud.
        # encoder: 'pointnet' (vanilla, cheap) or 'dgcnn' (EdgeConv, stronger local geometry).
        # CGCN add-ons (all default off): dual_stream (local-contact + global encoders),
        # xattn_readout (attention-pooling readout, dgcnn only), aux (geometry deep-supervision head).
        self.dual_stream = bool(dual_stream) and use_pointnet
        _ro = "attn" if xattn_readout else "max"

        def _mk_encoder():
            if encoder == "dgcnn":
                from src.models.novel.dgcnn import DGCNNEncoder
                return DGCNNEncoder(in_channels=point_in_channels, emb_dim=point_emb_dim, readout=_ro)
            return PointNetEncoder(in_channels=point_in_channels, emb_dim=point_emb_dim)

        if not use_pointnet:
            self.pnet = None; self.pnet_local = None
        else:
            self.pnet = _mk_encoder()                                 # GLOBAL stream
            self.pnet_local = _mk_encoder() if self.dual_stream else None  # LOCAL (contact) stream
        pt_dim = (point_emb_dim * (2 if self.dual_stream else 1)) if use_pointnet else 0
        K = phys_z.shape[1]
        if self.noisy:
            # NOISY material perception: material arrives as a per-sample descriptor
            # (z(rho,mu,e,H)+noise / wrong-table-row). Supports NONE / Vraw / V4 only.
            self.matg = None
            if variant == "NONE":
                self.mat = None; mat_dim = 0
            elif variant == "Vraw_scalars":
                self.mat = "rawdesc"; mat_dim = noisy_desc_dim       # raw sees the noisy vector
            elif variant == "V4_hypernet":
                self.matg = nn.Sequential(nn.Linear(noisy_desc_dim, hyp_hidden), nn.ReLU(inplace=True),
                                          nn.Linear(hyp_hidden, EMB_DIM))
                self.mat = "hyperdesc"; mat_dim = EMB_DIM            # hypernetwork denoises
            else:
                raise ValueError(f"--mat-noise supports NONE/Vraw_scalars/V4_hypernet, not {variant}")
        elif variant == "NONE":
            self.mat = None; mat_dim = 0
        elif variant == "V0_onehot":
            self.mat = OneHotMaterial(n_mat); mat_dim = self.mat.out_dim
        elif variant == "V1_randemb":
            self.mat = LearnableMaterialEmbedding(n_mat, EMB_DIM); mat_dim = EMB_DIM
        elif variant in ("V2_physemb", "V3_densityaware"):
            self.mat = LearnableMaterialEmbedding(n_mat, EMB_DIM, init_from_physics=True, phys_z=phys_z)
            mat_dim = EMB_DIM
        elif variant == "Vcat_category":
            self.mat = nn.Embedding(n_cat, EMB_DIM); mat_dim = EMB_DIM
        elif variant == "Vraw_scalars":
            self.mat = "raw"; mat_dim = K
        elif variant == "V4_hypernet":
            self.mat = PhysicsConditionedEmbedding(n_mat, embed_dim=EMB_DIM, hidden_dim=16, phys_z=phys_z)
            mat_dim = EMB_DIM
        else:
            raise ValueError(variant)
        # FiLM conditioning: material -> (gamma,beta) modulating geometry; no concat.
        if cond_mode == "film" and mat_dim > 0 and not self.noisy:
            self.film = FiLMConditioner(cond_dim=mat_dim, geom_dim=geom_dim, hidden=film_hidden)
            head_in = geom_dim + pt_dim
        else:
            self.film = None
            head_in = geom_dim + mat_dim + pt_dim
        self.head = nn.Sequential(
            nn.Linear(head_in, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
        )
        # AUX head (deep supervision): predict hold/fail from the GEOMETRY embedding
        # alone -> regularizes the encoder toward graspability. Leak-free (same label),
        # added as λ·BCE in _fit; not used at eval. Only with a point branch.
        self.aux_head = nn.Linear(pt_dim, 1) if (aux and use_pointnet and pt_dim > 0) else None

    def aux_logit(self, point_emb):
        """Auxiliary geometry-only logit for deep supervision (training only)."""
        if self.aux_head is None or point_emb is None:
            return None
        return self.aux_head(point_emb).view(-1)

    def material_rows(self):
        if hasattr(self.mat, "material_embedding_rows"):
            return self.mat.material_embedding_rows()
        return None

    def mat_from_desc(self, desc):
        """Material code from a per-sample NOISY descriptor (noisy mode only).
        rawdesc → the descriptor itself; hyperdesc → g(descriptor) (denoising)."""
        if self.mat == "hyperdesc":
            return self.matg(desc)
        if self.mat == "rawdesc":
            return desc
        return None

    def _mat_repr(self, mat_idx, cat_idx, phys_vec):
        if self.variant == "NONE":
            return None
        if self.variant == "Vraw_scalars":
            return phys_vec
        if self.variant == "Vcat_category":
            return self.mat(cat_idx)
        return self.mat(mat_idx)

    def forward(self, geom, mat_idx, cat_idx, phys_vec, point_emb=None, mat_desc=None):
        g = torch.sign(geom) * torch.log1p(torch.abs(geom)) if self.log_lift else geom
        if getattr(self, "noisy", False) and mat_desc is not None:
            mat = self.mat_from_desc(mat_desc)           # noisy per-sample material
            x = g if mat is None else torch.cat([g, mat], dim=1)
        else:
            mat = self._mat_repr(mat_idx, cat_idx, phys_vec)
            if self.film is not None and mat is not None:
                x = self.film(g, mat)                       # FiLM: material modulates geometry
            elif mat is None:
                x = g
            else:
                x = torch.cat([g, mat], dim=1)              # concat baseline
        if point_emb is not None:
            x = torch.cat([x, point_emb], dim=1)
        return self.head(x).view(-1)


def _wrap_mgpu(net, ctx):
    """DataParallel the point encoder(s) across visible GPUs — quick multi-GPU
    feasibility test (--multi-gpu). Only the heavy encoder is parallelized; the
    tabular/fusion head stays on the primary GPU."""
    if ctx.get("multi_gpu") and torch.cuda.device_count() > 1:
        if getattr(net, "pnet", None) is not None:
            net.pnet = nn.DataParallel(net.pnet)
        if getattr(net, "pnet_local", None) is not None:
            net.pnet_local = nn.DataParallel(net.pnet_local)
    return net


def _build_net(variant, ctx, device):
    if ctx.get("wfn"):
        return _wrap_mgpu(WrenchFusionNet(
            variant, ctx["geom_dim"], ctx["n_mat"], ctx["n_cat"], ctx["phys_z"],
            use_pointnet=ctx.get("use_pointnet", True), point_emb_dim=ctx.get("point_emb_dim", 256),
            point_in_channels=ctx.get("point_in_channels", 4), encoder=ctx.get("encoder", "pointnet"),
            dual_stream=ctx.get("dual_stream", False), xattn_readout=ctx.get("xattn_readout", False),
            aux=ctx.get("aux", False), plr_dim=ctx.get("plr_dim", 16),
            tab_hidden=ctx.get("tab_hidden", 256), tab_depth=ctx.get("tab_depth", 3),
            dropout=ctx.get("dropout", 0.1), fusion_dim=ctx.get("fusion_dim", 256),
            geom_gate_bias=ctx.get("geom_gate_bias", -2.0),
            no_plr=ctx.get("no_plr", False), no_geom=ctx.get("no_geom", False),
        ).to(device), ctx)
    return _wrap_mgpu(CandidateCNet(
        variant, ctx["geom_dim"], ctx["n_mat"], ctx["n_cat"], ctx["phys_z"],
        use_pointnet=ctx.get("use_pointnet", False), point_emb_dim=ctx.get("point_emb_dim", 256),
        point_in_channels=ctx.get("point_in_channels", 3),
        cond_mode=ctx.get("cond_mode", "concat"), log_lift=ctx.get("log_lift", False),
        noisy_desc_dim=ctx.get("noisy_desc_dim", 0), encoder=ctx.get("encoder", "pointnet"),
        dual_stream=ctx.get("dual_stream", False), xattn_readout=ctx.get("xattn_readout", False),
        aux=ctx.get("aux", False),
    ).to(device), ctx)


def _make_encode(net, ctx):
    """PointNet embedding per grasp. STRONG (grasp-conditioned 6-DoF-GraspNet):
    encode each UNIQUE grasp's (N+K,4) input once. LEGACY (per-object xyz): encode
    each UNIQUE object cloud once (a per-object CONSTANT — cannot see the grasp)."""
    if not ctx.get("use_pointnet", False):
        return lambda gidx: None
    strong_t = ctx.get("strong_t")
    strong_local_t = ctx.get("strong_local_t")   # dual-stream LOCAL (contact-crop) tensor
    chunk = int(ctx.get("enc_chunk", 0))   # >0: encode unique grasps in chunks (DGCNN memory)
    gc = bool(ctx.get("grad_checkpoint", False))   # recompute activations in backward (frees memory → bigger batch)
    if strong_t is not None:
        def _run(pnet, tens_chunk):
            # checkpoint ONLY in training (grad enabled): recompute this chunk's
            # activations in backward so only ONE chunk's graph is live at a time
            # -> memory bounded by chunk size, NOT by the per-minibatch unique count.
            # Bit-identical forward; eval (no_grad) skips it (nothing to save).
            if gc and torch.is_grad_enabled():
                return _ckpt(pnet, tens_chunk, use_reentrant=False)
            return pnet(tens_chunk)

        def _encode_one(pnet, tens, uniq):
            if chunk and uniq.numel() > chunk:
                return torch.cat([_run(pnet, tens[uniq[i:i + chunk]])
                                  for i in range(0, uniq.numel(), chunk)], dim=0)
            return _run(pnet, tens[uniq])

        def enc(gidx):
            uniq, inv = torch.unique(gidx, return_inverse=True)
            emb = _encode_one(net.pnet, strong_t, uniq)               # GLOBAL stream
            if net.pnet_local is not None and strong_local_t is not None:
                loc = _encode_one(net.pnet_local, strong_local_t, uniq)  # LOCAL stream
                emb = torch.cat([emb, loc], dim=1)
            return emb[inv]
        return enc
    clouds_t = ctx.get("clouds_t"); obj_idx_t = ctx.get("obj_idx_t")

    def enc(gidx):
        obj = obj_idx_t[gidx]
        uniq, inv = torch.unique(obj, return_inverse=True)
        return net.pnet(clouds_t[uniq])[inv]
    return enc


def _fit(net, variant, tr_g, tr_m, ytr, ctx, epochs, lr, lambda_reg, device, seed=0, tag=""):
    if ctx.get("wfn"):
        return _fit_modern(net, tr_g, tr_m, ytr, ctx, epochs, lr, device, seed=seed, tag=tag)
    geom_t, z_t, cat_t = ctx["geom_t"], ctx["z_t"], ctx["cat_t"]
    gm, gs = ctx["geom_m"], ctx["geom_s"]
    pos = float(ytr.mean())
    pw = torch.tensor([(1 - pos) / pos], device=device) if 0 < pos < 1 else torch.tensor([1.0], device=device)
    use_daw = (variant == "V3_densityaware")
    if use_daw:
        lossf = DensityAwareLoss(lambda_reg=lambda_reg, pos_weight=pw).to(device)
        d_phys = ctx["d_phys_t"]
    else:
        lossf = nn.BCEWithLogitsLoss(pos_weight=pw); d_phys = None
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
    encode_pe = _make_encode(net, ctx)
    make_desc = ctx.get("make_desc")            # noisy material perception (Lane B on full net)
    center_lambda = ctx.get("center_lambda", 0.0)
    rng = np.random.default_rng(seed)
    # DGCNN minibatch cap. Without checkpointing the chunk loop retains every chunk's
    # autograd graph until backward, so memory scales with the per-step unique count ->
    # cap 384 (~29GB at N=1024). WITH --grad-checkpoint each chunk's activations are
    # recomputed in backward -> memory bounded by chunk size -> full batch 2048 (~4x faster).
    if ctx.get("encoder") == "dgcnn":
        _bscap = 2048 if ctx.get("grad_checkpoint") else 384
    else:
        _bscap = 2048 if ctx.get("use_pointnet") else 8192
    aux_lambda = float(ctx.get("aux_lambda", 0.3))   # geometry deep-supervision weight
    n = tr_g.numel(); bs = min(_bscap, max(1, n))
    amp = bool(ctx.get("amp", False)); _dt = "cuda" if "cuda" in str(device) else "cpu"
    _nmb = (n + bs - 1) // bs; _t0 = time.time()   # intra-fold progress bar
    net.train()
    for ep in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            b = perm[i:i + bs]; g, m = tr_g[b], tr_m[b]
            geom = (geom_t[g] - gm) / gs
            opt.zero_grad()
            # bf16 autocast on the FORWARD (matmul-heavy: kNN/EdgeConv/MLP run on the
            # H200 tensor cores); backward stays in fp32. bf16 keeps fp32's exponent
            # range -> quality-safe (BCEWithLogits autocasts back to fp32 internally).
            with torch.autocast(device_type=_dt, dtype=torch.bfloat16, enabled=amp):
                pe = encode_pe(g)                            # point embedding (reused for aux)
                if make_desc is not None:
                    m_np = m.detach().cpu().numpy()
                    desc = torch.tensor(make_desc(m_np, rng, False), device=device)
                    logit = net(geom, m, cat_t[g], z_t[m], point_emb=pe, mat_desc=desc)
                    loss = lossf(logit, ytr[b])
                    if center_lambda > 0 and getattr(net, "mat", None) == "hyperdesc":
                        code = net.mat_from_desc(desc)
                        reg = 0.0; cnt = 0
                        for u in np.unique(m_np):
                            sel = torch.tensor(m_np == u, device=device)
                            if int(sel.sum()) > 1:
                                c = code[sel]; reg = reg + ((c - c.mean(0, keepdim=True)) ** 2).mean(); cnt += 1
                        if cnt:
                            loss = loss + center_lambda * reg / cnt
                else:
                    logit = net(geom, m, cat_t[g], z_t[m], point_emb=pe)
                    loss = lossf(logit, ytr[b], net.material_rows(), d_phys) if use_daw else lossf(logit, ytr[b])
                aux_l = net.aux_logit(pe)
                if aux_l is not None:
                    loss = loss + aux_lambda * torch.nn.functional.binary_cross_entropy_with_logits(
                        aux_l, ytr[b], pos_weight=pw)
            loss.backward(); opt.step()
        if tag:
            el = time.time() - _t0
            eta = el / (ep + 1) * (epochs - ep - 1)
            print(f"      └ {tag} | epoca {ep+1}/{epochs} | {_nmb} mb/epoca · "
                  f"{(ep+1)*n:,} campioni letti | {el:.0f}s | ~ETA fine fold {eta:.0f}s",
                  flush=True)
    return net


def _fit_modern(net, tr_g, tr_m, ytr, ctx, epochs, lr, device, seed=0, tag=""):
    """Modern training recipe for WrenchFusionNet (the novel net).

    Fixes the verified thin-recipe root cause: AdamW (weight-decay split: 0 on
    norms/biases/PLR-frequencies/FiLM), linear-warmup + cosine LR, EMA of weights,
    and BEST-on-inner-validation early stopping with the inner split GROUPED BY
    OBJECT (mesh_hash) — not by grasp — so it is leakage-safe. Returns the net with
    the best (EMA) weights loaded. Bit-compatible with _predict (same forward)."""
    import math
    geom_t, z_t, cat_t = ctx["geom_t"], ctx["z_t"], ctx["cat_t"]
    gm, gs = ctx["geom_m"], ctx["geom_s"]
    lab_t = ctx["lab_t"]; groups = ctx.get("groups")
    pos = float(ytr.mean())
    pw = (torch.tensor([(1 - pos) / pos], device=device) if 0 < pos < 1
          else torch.tensor([1.0], device=device))
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    encode_pe = _make_encode(net, ctx)
    amp = bool(ctx.get("amp", False)); _dt = "cuda" if "cuda" in str(device) else "cpu"
    aux_lambda = float(ctx.get("aux_lambda", 0.3))

    # ---- object-grouped inner-validation split (leakage-safe early stopping) ----
    n_all = tr_g.numel()
    val_g = val_m = yval = None; train_pos = torch.arange(n_all, device=device)
    if groups is not None and ctx.get("early_stop", True):
        tr_g_np = tr_g.detach().cpu().numpy()
        obj = np.asarray(groups)[tr_g_np]
        uniq = np.unique(obj)
        if len(uniq) >= 8:
            rng = np.random.default_rng(seed + 12345)
            perm = rng.permutation(len(uniq))
            nval = max(1, int(0.15 * len(uniq)))
            val_objs = set(uniq[perm[:nval]].tolist())
            vm = np.fromiter((o in val_objs for o in obj), dtype=bool, count=len(obj))
            if vm.any() and (~vm).any():
                vmask = torch.tensor(vm, device=device)
                train_pos = torch.nonzero(~vmask, as_tuple=True)[0]
                vidx = torch.nonzero(vmask, as_tuple=True)[0]
                val_g, val_m = tr_g[vidx], tr_m[vidx]
                yval = lab_t[val_g, val_m].float().cpu().numpy()

    # ---- AdamW with weight-decay split (no decay on norms/biases/PLR/FiLM) ----
    decay, no_decay = [], []
    for nme, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if (p.ndim <= 1 or "coefficient" in nme or "bias" in nme
                or "norm" in nme.lower() or "film" in nme.lower()):
            no_decay.append(p)
        else:
            decay.append(p)
    wd = float(ctx.get("weight_decay", 0.05))
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": wd},
         {"params": no_decay, "weight_decay": 0.0}], lr=lr)

    nt = int(train_pos.numel())
    bs = min(2048, max(1, nt))
    steps_per_epoch = (nt + bs - 1) // bs
    total_steps = max(1, steps_per_epoch * epochs)
    warmup = max(1, int(float(ctx.get("warmup_frac", 0.05)) * total_steps))

    def lr_mult(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_mult)

    # ---- EMA shadow of all (floating) tensors ----
    ema_decay = float(ctx.get("ema_decay", 0.999))
    ema = {k: v.detach().clone() for k, v in net.state_dict().items()}

    def ema_update():
        sd = net.state_dict()
        for k in ema:
            if ema[k].dtype.is_floating_point:
                ema[k].mul_(ema_decay).add_(sd[k].detach(), alpha=1.0 - ema_decay)
            else:
                ema[k].copy_(sd[k])

    def val_auroc():
        if val_g is None:
            return None
        live = {k: v.detach().clone() for k, v in net.state_dict().items()}
        net.load_state_dict(ema); net.eval(); preds = []
        with torch.no_grad():
            vbs = min(4096, val_g.numel())
            for i in range(0, val_g.numel(), vbs):
                g, m = val_g[i:i + vbs], val_m[i:i + vbs]
                geom = (geom_t[g] - gm) / gs
                with torch.autocast(device_type=_dt, dtype=torch.bfloat16, enabled=amp):
                    lo = net(geom, m, cat_t[g], z_t[m], point_emb=encode_pe(g))
                preds.append(torch.sigmoid(lo.float()).cpu().numpy())
        net.load_state_dict(live); net.train()
        p = np.concatenate(preds)
        try:
            return float(roc_auc_score(yval, p)) if len(np.unique(yval)) > 1 else float("nan")
        except Exception:
            return float("nan")

    best_auroc, best_ema = -1.0, None
    _t0 = time.time(); net.train()
    for ep in range(epochs):
        perm = train_pos[torch.randperm(nt, device=device)]
        for i in range(0, nt, bs):
            b = perm[i:i + bs]; g, m = tr_g[b], tr_m[b]
            geom = (geom_t[g] - gm) / gs
            opt.zero_grad()
            with torch.autocast(device_type=_dt, dtype=torch.bfloat16, enabled=amp):
                pe = encode_pe(g)
                logit = net(geom, m, cat_t[g], z_t[m], point_emb=pe)
                loss = lossf(logit, ytr[b])
                aux_l = net.aux_logit(pe)
                if aux_l is not None:
                    loss = loss + aux_lambda * torch.nn.functional.binary_cross_entropy_with_logits(
                        aux_l, ytr[b], pos_weight=pw)
            loss.backward(); opt.step(); sched.step(); ema_update()
        va = val_auroc()
        if va is not None and np.isfinite(va) and va > best_auroc:
            best_auroc = va
            best_ema = {k: v.detach().clone() for k, v in ema.items()}
        if tag:
            el = time.time() - _t0
            gate = net.last_gate
            gtxt = (f" gate[tab={gate[:,0].mean():.2f},geom={gate[:,1].mean():.2f}]"
                    if gate is not None and gate.shape[1] > 1 else "")
            vtxt = "n/a" if va is None else f"{va:.4f}"
            print(f"      └ {tag} | epoca {ep+1}/{epochs} | lr={opt.param_groups[0]['lr']:.1e} | "
                  f"val_auroc={vtxt} best={best_auroc:.4f}{gtxt} | {el:.0f}s", flush=True)
    net.load_state_dict(best_ema if best_ema is not None else ema)
    return net


def _predict(net, te_g, te_m, ctx, device, seed=0, const_mat=False):
    geom_t, z_t, cat_t = ctx["geom_t"], ctx["z_t"], ctx["cat_t"]
    gm, gs = ctx["geom_m"], ctx["geom_s"]
    encode_pe = _make_encode(net, ctx)
    make_desc = ctx.get("make_desc")
    rng = np.random.default_rng(1000 + seed)
    _bscap = 384 if ctx.get("encoder") == "dgcnn" else (2048 if ctx.get("use_pointnet") else 8192)
    bs = min(_bscap, max(1, te_g.numel()))
    amp = bool(ctx.get("amp", False)); _dt = "cuda" if "cuda" in str(device) else "cpu"
    net.eval(); preds = []
    with torch.no_grad():
        for i in range(0, te_g.numel(), bs):
            g, m = te_g[i:i + bs], te_m[i:i + bs]
            geom = (geom_t[g] - gm) / gs
            phys = z_t[m]
            if const_mat:
                phys = torch.zeros_like(phys)         # materiale COSTANTE (z=media, nessun segnale) = test tipo-ACRONYM
            with torch.autocast(device_type=_dt, dtype=torch.bfloat16, enabled=amp):
                if make_desc is not None:
                    desc = torch.tensor(make_desc(m.detach().cpu().numpy(), rng, True), device=device)
                    logit = net(geom, m, cat_t[g], phys, point_emb=encode_pe(g), mat_desc=desc)
                else:
                    logit = net(geom, m, cat_t[g], phys, point_emb=encode_pe(g))
            preds.append(torch.sigmoid(logit.float()).cpu().numpy())
    return np.concatenate(preds) if preds else np.array([])


def _select_lambda(tr_g, tr_m, ytr, ctx, epochs, lr, seed, device, grid):
    """Per-fold DensityAwareLoss lambda selection on a leakage-safe inner split
    (85/15 by unique GRASP). Picks lambda with best validation balanced-acc."""
    nall = ctx["geom_t"].shape[0]
    uniq = torch.unique(tr_g)
    torch.manual_seed(seed + 9973)
    perm = uniq[torch.randperm(uniq.numel(), device=device)]
    ncut = max(1, int(0.85 * uniq.numel()))
    is_val = torch.zeros(nall, dtype=torch.bool, device=device)
    is_val[perm[ncut:]] = True
    vmask = is_val[tr_g]
    tmask = ~vmask
    if int(vmask.sum()) == 0 or int(tmask.sum()) == 0:
        return grid[len(grid) // 2]
    tr2_g, tr2_m, ytr2 = tr_g[tmask], tr_m[tmask], ytr[tmask]
    val_g, val_m = tr_g[vmask], tr_m[vmask]
    yval = ctx["lab_t"][val_g, val_m].cpu().numpy()
    sweep_ep = max(2, epochs // 2)
    best_l, best_b = grid[0], -1.0
    for lam in grid:
        net = _build_net("V3_densityaware", ctx, device)
        net = _fit(net, "V3_densityaware", tr2_g, tr2_m, ytr2, ctx, sweep_ep, lr, lam, device)
        pv = _predict(net, val_g, val_m, ctx, device)
        pred = (pv >= 0.5).astype(int)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                b = balanced_accuracy_score(yval, pred) if len(np.unique(yval)) > 1 else float((pred == yval).mean())
        except ValueError:
            b = -1.0
        if b > best_b:
            best_b, best_l = b, lam
    return best_l


def _rich_metrics(y, p):
    """TUTTE le metriche possibili da (label y, prob p). Robusto a classe singola."""
    y = np.asarray(y, float); p = np.asarray(p, float); pred = (p >= 0.5).astype(int)
    one = len(np.unique(y)) > 1

    def _s(f):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return float(f())
        except Exception:
            return float("nan")
    n = int(len(y))
    return {
        "auroc": _s(lambda: roc_auc_score(y, p)) if one else float("nan"),
        "pr_auc": _s(lambda: average_precision_score(y, p)) if one else float("nan"),
        "bacc": _s(lambda: balanced_accuracy_score(y, pred)) if one else float("nan"),
        "acc": float((pred == y).mean()) if n else float("nan"),
        "f1": _s(lambda: f1_score(y, pred, zero_division=0)),
        "precision": _s(lambda: precision_score(y, pred, zero_division=0)),
        "recall": _s(lambda: recall_score(y, pred, zero_division=0)),
        "brier": float(np.mean((p - y) ** 2)) if n else float("nan"),
        "maj": float(max(y.mean(), 1 - y.mean())) if n else float("nan"),
        "n": n, "n_pos": int(np.sum(y)),
    }


def _train_eval(variant, tr_g, tr_m, te_g, te_m, ctx, epochs, lr, seed, device,
                lambda_reg, lambda_grid=None, tag="", te_g_pool=None, te_m_pool=None):
    """Train on (grasp,material) train pairs; eval on test pairs.

    Returns dict(acc, bacc, auroc, maj, emb, lambda). Train labels come from
    ytrain_t (== true label unless --tau>0); eval is always vs the TRUE label.
    For V3 with a multi-value lambda_grid, lambda is selected per-fold on an
    inner validation split (fair tuning, Mod 9 s42) before the final fit.
    """
    torch.manual_seed(seed)
    lab_t, ytrain_t = ctx["lab_t"], ctx["ytrain_t"]
    ytr = ytrain_t[tr_g, tr_m].float()
    yte = lab_t[te_g, te_m].float()
    if te_g.numel() == 0:
        return {"acc": float("nan"), "bacc": float("nan"), "auroc": float("nan"),
                "maj": float("nan"), "emb": None, "lambda": float("nan")}

    chosen_lambda = lambda_reg
    if variant == "V3_densityaware" and lambda_grid and len(lambda_grid) > 1:
        chosen_lambda = _select_lambda(tr_g, tr_m, ytr, ctx, epochs, lr, seed, device, lambda_grid)

    net = _build_net(variant, ctx, device)
    net = _fit(net, variant, tr_g, tr_m, ytr, ctx, epochs, lr, chosen_lambda, device, seed=seed, tag=tag)
    p = _predict(net, te_g, te_m, ctx, device, seed=seed, const_mat=ctx.get("eval_const_mat", False))
    y = yte.cpu().numpy()
    md = _rich_metrics(y, p)                           # DECISIVE: tutte le metriche
    out = {"acc": md["acc"], "bacc": md["bacc"], "auroc": md["auroc"], "maj": md["maj"],
           "emb": None, "lambda": float(chosen_lambda), "dec": md}
    # POOLED: STESSO modello, valuta su TUTTE le prese del test fold (incluse le non-decisive)
    if te_g_pool is not None and te_g_pool.numel() > 0:
        pp = _predict(net, te_g_pool, te_m_pool, ctx, device, seed=seed,
                      const_mat=ctx.get("eval_const_mat", False))
        yp = lab_t[te_g_pool, te_m_pool].float().cpu().numpy()
        out["pool"] = _rich_metrics(yp, pp)
    if variant in ("V2_physemb", "V3_densityaware", "V4_hypernet"):
        with torch.no_grad():
            rows = net.material_rows()                # None in noisy mode (hyperdesc) — skip alignment
            out["emb"] = rows.detach().cpu().numpy() if rows is not None else None
    return out


def _expand(grasp_idx, mat_indices):
    g = np.repeat(grasp_idx, len(mat_indices))
    m = np.tile(np.asarray(mat_indices), len(grasp_idx))
    return g, m


# ===================== NOISY MATERIAL PERCEPTION (Lane B on the FULL net) =====
# The embedding wins (legitimately) when the material is perceived IMPERFECTLY:
# raw sees a fresh noisy vector each sample; a hypernetwork code + per-material
# center loss DENOISES (pools many noisy reads of the same material). Ported from
# run_laneB so it runs on the REAL exotic net (PointNet + pose), not a stripped MLP.
def confusion_weights(raw):
    """(M,M) row-normalized 'wrong-material' weights ~ attribute-space proximity
    (a VLM confuses physically-similar materials). diag=0."""
    z = (raw - raw.mean(0)) / np.where(raw.std(0) == 0, 1, raw.std(0))
    D2 = ((z[:, None, :] - z[None, :, :]) ** 2).sum(-1)
    s = np.sqrt(np.median(D2[D2 > 0])) if np.any(D2 > 0) else 1.0
    W = np.exp(-D2 / (2 * s * s)); np.fill_diagonal(W, 0.0)
    rs = W.sum(1, keepdims=True); rs[rs == 0] = 1.0
    return W / rs


def _make_desc_fn(z, keep, wrongW, level, D, noise_model):
    """Return fn(m_np, rng, allow_all) -> per-sample material descriptor.
    gauss: z[true] + N(0,level) + D distractors. vlm: z[reported] (wrong w/ prob level,
    confused toward similar materials; train=among `keep`, test=allow_all)."""
    M = z.shape[0]
    keep = np.asarray(keep)

    def fn(m_np, rng, allow_all):
        if noise_model == "vlm":
            rep = m_np.copy()
            if level > 0:
                flip = rng.random(len(m_np)) < level
                for t in np.unique(m_np[flip]):
                    sel = np.where(flip & (m_np == t))[0]
                    cand = np.arange(M) if allow_all else keep
                    cand = cand[cand != t]
                    if len(cand) == 0:
                        continue
                    w = wrongW[t, cand].astype(float); sw = w.sum()
                    w = (w / sw) if sw > 0 else None
                    rep[sel] = rng.choice(cand, size=len(sel), p=w)
            base = z[rep].astype(np.float32)
        else:  # gauss
            base = z[m_np].astype(np.float32)
            if level > 0:
                base = base + rng.normal(0, level, size=base.shape).astype(np.float32)
        if D > 0:
            dist = rng.normal(0, 1.0, size=(len(m_np), D)).astype(np.float32)
            return np.concatenate([base, dist], 1)
        return base
    return fn


def _zscore_over(raw, keep):
    """z-score the (M,K) raw physics using stats from rows `keep` only."""
    sub = raw[keep]
    mean = sub.mean(0); std = sub.std(0); std[std == 0] = 1.0
    return (raw - mean) / std


def _align(emb, d_phys, keep_rows):
    from src.eval.metrics import embedding_physics_alignment
    e = emb[keep_rows]; d = d_phys[np.ix_(keep_rows, keep_rows)]
    r, _ = embedding_physics_alignment(e, d, n_perm=1000, seed=0)
    return r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="cache/counterfactual/base_grasps.csv")
    ap.add_argument("--physics", default="cache/counterfactual/physics_table.json")
    ap.add_argument("--out", default="outputs/candidateC")
    ap.add_argument("--max-grasps", type=int, default=60000)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--kfolds", type=int, default=5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--lambda-reg", type=float, default=1.0)
    ap.add_argument("--tau", type=float, default=0.0,
                    help="label-noise temperature: 0=deterministic; >0 realistic stochastic "
                         "P(hold)=sigmoid(margin/tau), sampled PER SEED for training (eval is always true label).")
    ap.add_argument("--protocol", choices=["kfold", "lomo", "both"], default="both")
    ap.add_argument("--sim-labels", default=None,
                    help="path to a (n_grasps, M) .npy of SIMULATED hold labels (resim_v2 build). "
                         "If set, use these as the label instead of the analytic closed-form one "
                         "(NON-circular). Row order must match --base; --tau is ignored.")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--pointnet", action="store_true",
                    help="add Antonio's PointNet geometry branch (A3-style deep model). "
                         "NONE+pointnet = A2-style blind deep baseline.")
    ap.add_argument("--n-points", type=int, default=1024)
    ap.add_argument("--point-emb-dim", type=int, default=256)
    ap.add_argument("--clouds-root", default="cache/clouds")
    # --- CanonGrasp: the high-confidence geometry fix ---
    ap.add_argument("--canon", action="store_true",
                    help="CANONICALIZE the grasp cloud into the gripper frame (p'=Rᵀ(p−t)) → "
                         "pose-invariant geometry (un-breaks the deep net). Requires --strong.")
    ap.add_argument("--encoder", choices=["pointnet", "dgcnn"], default="pointnet",
                    help="point encoder: pointnet (vanilla, cheap) or dgcnn (EdgeConv, stronger "
                         "local geometry; O(N^2) memory → use --enc-chunk + small --n-points).")
    ap.add_argument("--enc-chunk", type=int, default=0,
                    help="encode unique grasps in chunks of this size (DGCNN memory; 0=off). ~128 for dgcnn.")
    ap.add_argument("--grad-checkpoint", action="store_true",
                    help="gradient-checkpoint the point encode (recompute activations in backward): "
                         "frees memory so DGCNN runs at full batch 2048 (~4x faster), bit-identical result. "
                         "Use with --encoder dgcnn --enc-chunk 128.")
    ap.add_argument("--amp", action="store_true",
                    help="bf16 mixed precision on the forward (exploits H200 tensor cores, ~1.5-2x faster). "
                         "Quality-safe (bf16 keeps fp32 exponent range); loss/sigmoid stay fp32.")
    # --- CanonGrasp v2 add-ons (all opt-in, default off) ---
    ap.add_argument("--dual-stream", action="store_true",
                    help="dual-stream: a LOCAL contact-crop encoder + the GLOBAL encoder (concat). Requires --strong --canon.")
    ap.add_argument("--n-local", type=int, default=256,
                    help="points in the LOCAL contact-crop stream (dual-stream).")
    ap.add_argument("--xattn-readout", action="store_true",
                    help="attention-pooling readout (learned-query cross-attention over points) instead of maxpool. DGCNN only.")
    ap.add_argument("--aux-margin", action="store_true",
                    help="auxiliary geometry-only deep-supervision head (lambda*BCE on the point embedding). Requires --pointnet.")
    ap.add_argument("--aux-lambda", type=float, default=0.3,
                    help="weight of the auxiliary deep-supervision loss.")
    ap.add_argument("--cond", choices=["concat", "film"], default="concat",
                    help="material conditioning: concat (baseline) or film (MatFiLM: material modulates geometry)")
    ap.add_argument("--log-lift", action="store_true",
                    help="signed-log1p lift on geometry (makes the multiplicative physics additive)")
    ap.add_argument("--strong", action="store_true",
                    help="GRASP-CONDITIONED geometry (6-DoF-GraspNet): per-grasp (N+K,4) input = "
                         "object cloud + transformed gripper points + indicator channel, encoded by "
                         "PointNet. Requires --pointnet + raw clouds at cache/clouds/<n>_raw + --pose-csv. "
                         "This REPLACES the vacuous per-object cloud broadcast so geometry is grasp-specific.")
    ap.add_argument("--pose", action="store_true",
                    help="add the 6-DoF pose vector (POSE_COLS) to the tabular features (late fusion), "
                         "z-scored per fold. Source = --pose-csv.")
    ap.add_argument("--pose-csv", default="data/processed/resim_ext/grasp_pose.csv",
                    help="per-grasp pose table (mesh_hash,scale,grasp_index + pose_features cols)")
    ap.add_argument("--lambda-grid", default="",
                    help="comma-separated DensityAwareLoss lambda grid for per-fold validation selection "
                         "of V3 (e.g. '0,0.1,0.3,1,3'). Empty -> use the fixed --lambda-reg.")
    ap.add_argument("--materials-json", default="data/processed/resim_ext/materials.json",
                    help="materials table with an is_real flag; when present and any material is "
                         "synthetic, LOMO holds out ONLY the REAL materials (synth stay train-only).")
    ap.add_argument("--variants", nargs="+", default=None,
                    help="subset of the material-channel ladder to run (default = all 8). "
                         "Core set for budget: NONE Vraw_scalars V4_hypernet V3_densityaware. "
                         "Significance for any absent variant is reported as NaN.")
    ap.add_argument("--ignore-frozen-folds", action="store_true",
                    help="ignore the frozen `fold_kfold` column in --base and recompute the "
                         "KFOLD split internally with --kfolds (default: USE the frozen contract "
                         "so the exotic net and A1/A2/A3 share identical folds).")
    # --- NOISY MATERIAL PERCEPTION (Lane B on the FULL exotic net) ---
    ap.add_argument("--mat-noise", choices=["none", "gauss", "vlm"], default="none",
                    help="corrupt the material INPUT (label untouched): gauss=sensor noise "
                         "(z+N(0,sigma)+distractors); vlm=mis-classified to a similar material. "
                         "Use NONE/Vraw_scalars/V4_hypernet variants; the embedding DENOISES and "
                         "wins under noise (ties clean). Best on a SPARSE material set (19-mat).")
    ap.add_argument("--mat-sigma", type=float, default=1.0, help="gauss noise std (z-units)")
    ap.add_argument("--mat-distractors", type=int, default=16, help="gauss: # distractor dims")
    ap.add_argument("--vlm-conf", type=float, default=0.5, help="vlm: material mis-classification rate")
    ap.add_argument("--center-lambda", type=float, default=0.5,
                    help="per-material consistency (center) loss weight for V4 under noise (denoising)")
    ap.add_argument("--real-only-train", action="store_true",
                    help="drop synthetic materials entirely (train + test on the 19 REAL only) → the "
                         "SPARSE-material regime where, under noise, the denoising embedding can beat raw.")
    # --- WrenchFusionNet (the novel net) + modern recipe ---
    ap.add_argument("--wfn", action="store_true",
                    help="use WrenchFusionNet: PLR deep-tabular trunk + material-FiLM + "
                         "identity-init GATED fusion, trained with the modern recipe "
                         "(AdamW+warmup-cosine+EMA+best-on-inner-val, object-grouped). "
                         "Requires --pointnet --strong (--canon recommended).")
    ap.add_argument("--plr-dim", type=int, default=16, help="WFN: PLR per-feature embedding dim")
    ap.add_argument("--tab-hidden", type=int, default=256, help="WFN: deep-tabular trunk width")
    ap.add_argument("--tab-depth", type=int, default=3, help="WFN: deep-tabular residual blocks")
    ap.add_argument("--dropout", type=float, default=0.1, help="WFN: dropout in trunk+head")
    ap.add_argument("--fusion-dim", type=int, default=256, help="WFN: gated-fusion width")
    ap.add_argument("--geom-gate-bias", type=float, default=-2.0,
                    help="WFN: identity-init gate bias for non-tabular branches (more negative = "
                         "start more tabular-only; the net EARNS geometry). 0 = neutral.")
    ap.add_argument("--weight-decay", type=float, default=0.05, help="WFN: AdamW weight decay (weights only)")
    ap.add_argument("--warmup-frac", type=float, default=0.05, help="WFN: LR warmup fraction of total steps")
    ap.add_argument("--ema-decay", type=float, default=0.999, help="WFN: EMA decay of weights")
    ap.add_argument("--no-early-stop", action="store_true",
                    help="WFN: disable best-on-inner-val early stop (use final EMA weights)")
    ap.add_argument("--wfn-no-plr", action="store_true",
                    help="ABLATION: tabular trunk uses plain MLP on raw scalars (no PLR embed)")
    ap.add_argument("--wfn-no-geom", action="store_true",
                    help="ABLATION: drop the geometry token from fusion (tabular-only WFN)")
    ap.add_argument("--eval-const-mat", action="store_true",
                    help="TEST controfattuale: a EVAL feed materiale COSTANTE (z=media, nessuna "
                         "variazione) come nel dato ACRONYM originale. Train normale; mostra quanto "
                         "il modello USA il materiale (crolla verso il pavimento se lo usa davvero).")
    ap.add_argument("--multi-gpu", action="store_true",
                    help="DataParallel the point encoder across ALL visible GPUs "
                         "(quick multi-GPU feasibility test; set CUDA_VISIBLE_DEVICES=0,1)")
    args = ap.parse_args(argv)
    lambda_grid = [float(x) for x in args.lambda_grid.split(",") if x.strip()] or None
    if args.canon and not (args.pointnet and args.strong):
        ap.error("--canon requires --pointnet --strong (it canonicalizes the grasp-conditioned cloud)")
    if args.encoder == "dgcnn" and not args.pointnet:
        ap.error("--encoder dgcnn requires --pointnet (use with --strong --canon)")
    if args.dual_stream and not (args.pointnet and args.strong and args.canon):
        ap.error("--dual-stream requires --pointnet --strong --canon")
    if args.xattn_readout and args.encoder != "dgcnn":
        ap.error("--xattn-readout requires --encoder dgcnn")
    if args.aux_margin and not args.pointnet:
        ap.error("--aux-margin requires --pointnet")
    if args.wfn and not (args.pointnet and args.strong):
        ap.error("--wfn requires --pointnet --strong (grasp-conditioned geometry token)")
    os.makedirs(os.path.join(_REPO, args.out), exist_ok=True)
    device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    t0 = time.time()

    meta = json.load(open(os.path.join(_REPO, args.physics)))
    materials = meta["materials"]; M = len(materials)
    raw = np.asarray(meta["raw"], float)
    # is_real mask: LOMO must hold out ONLY real materials (synth = train-only).
    is_real = meta.get("is_real")
    if is_real is None and args.materials_json and os.path.isfile(os.path.join(_REPO, args.materials_json)):
        mj = json.load(open(os.path.join(_REPO, args.materials_json)))
        if mj.get("materials") == materials:
            is_real = mj.get("is_real")
    test_mat_idx = [i for i in range(M) if (bool(is_real[i]) if is_real is not None else True)]
    if len(test_mat_idx) < M:
        print(f"[C] LOMO test restricted to {len(test_mat_idx)}/{M} REAL materials (synth train-only)")
    real_idx = np.array([i for i in range(M) if (bool(is_real[i]) if is_real is not None else True)])
    F_g, alpha, beta = meta.get("F_g"), meta.get("alpha"), meta.get("beta")  # only used for the analytic label
    # REPRODUCIBILITY: the analytic label config must match the code's single source of truth
    if not args.sim_labels:
        for k, vexp in (("F_g", DEFAULTS["F_g"]), ("alpha", DEFAULTS["alpha"]), ("beta", DEFAULTS["beta"])):
            if abs(meta[k] - vexp) > 1e-9:
                raise SystemExit(f"[C] physics_table.json {k}={meta[k]} != grasp_physics.DEFAULTS {k}={vexp}. "
                                 f"Rebuild artifacts with the default config so results are reproducible.")

    base = pd.read_csv(os.path.join(_REPO, args.base))
    base = base.reset_index(drop=True)
    # --- merge per-grasp 6-DoF pose (late-fusion vector and/or strong geometry) ---
    if args.pose or args.strong:
        need = list(dict.fromkeys(list(A2_POSE_COLS) + ["quat_w", "quat_x", "quat_y", "quat_z"]))
        pose_df = pd.read_csv(os.path.join(_REPO, args.pose_csv))
        pcols = [c for c in need if c in pose_df.columns]
        base = base.merge(pose_df[["mesh_hash", "scale", "grasp_index"] + pcols],
                          on=["mesh_hash", "scale", "grasp_index"], how="left")
        nmiss = int(base[pcols].isna().any(axis=1).sum())
        if nmiss:
            print(f"[C] WARN pose merge: {nmiss}/{len(base)} rows missing pose (filled 0)")
        base[pcols] = base[pcols].fillna(0.0)
    keep = base.dropna(subset=GEOM_MODEL + ["V", "moment_arm", "grasp_width_mesh", "antipodal_min"]).index.to_numpy()
    if args.sim_labels:
        Lab_full = np.load(os.path.join(_REPO, args.sim_labels)).astype(np.int64)
        if Lab_full.shape[0] != len(base):
            raise SystemExit(f"[C] --sim-labels rows {Lab_full.shape[0]} != base rows {len(base)} (must align).")
        if Lab_full.shape[1] != M:
            raise SystemExit(f"[C] --sim-labels has {Lab_full.shape[1]} materials != physics {M}.")
        Lab_full = Lab_full[keep]
    base = base.loc[keep].reset_index(drop=True)
    if args.max_grasps and len(base) > args.max_grasps:
        sidx = np.random.default_rng(0).choice(len(base), size=args.max_grasps, replace=False)
        base = base.iloc[sidx].reset_index(drop=True)
        if args.sim_labels:
            Lab_full = Lab_full[sidx]
    n = len(base)

    if args.sim_labels:
        Lab = Lab_full                                  # NON-CIRCULAR simulated label
        Marg = None
        print(f"[C] using SIMULATED hold labels (non-circular) from {args.sim_labels}")
    else:
        amin = base["antipodal_min"].to_numpy(float)[:, None]
        Vc = base["V"].to_numpy(float)[:, None]
        ma = base["moment_arm"].to_numpy(float)[:, None]
        gw = base["grasp_width_mesh"].to_numpy(float)[:, None]
        Marg = hold_label(amin, Vc, ma, gw,
                          raw[:, 0][None, :], raw[:, 1][None, :], raw[:, 2][None, :], raw[:, 3][None, :],
                          F_g=F_g, alpha=alpha, beta=beta, return_margin=True)
        Lab = (Marg >= 0).astype(np.int64)
    if args.real_only_train and len(real_idx) < M:
        Lab = Lab[:, real_idx]
        raw = raw[real_idx]
        materials = [materials[i] for i in real_idx]
        is_real = [True] * len(real_idx)
        M = len(real_idx)
        test_mat_idx = list(range(M))
        print(f"[C] --real-only-train: dropped synth → {M} REAL materials only (sparse regime)")
    decisive = (Lab.min(1) == 0) & (Lab.max(1) == 1)
    print(f"[C] grasps={n:,} objects={base['mesh_hash'].nunique()} materials={M} "
          f"pos={Lab.mean():.3f} decisive={decisive.mean():.3f} device={device} tau={args.tau}")

    # noisy TRAINING labels per seed (eval always vs true Lab)
    ytrain_by_seed = {}
    for seed in args.seeds:
        if args.tau and args.tau > 0 and Marg is not None:
            rng = np.random.default_rng(seed)
            p_hold = 1.0 / (1.0 + np.exp(-Marg / args.tau))
            ytrain_by_seed[seed] = torch.tensor((rng.random(p_hold.shape) < p_hold).astype(np.int64), device=device)
        else:
            ytrain_by_seed[seed] = None  # use Lab tensor

    # Tabular features = 8 GEOM (+ 20 POSE_COLS late-fusion when --pose). The
    # strong cloud already encodes the pose geometrically; the pose vector is a
    # cheap redundant late-fusion stabilizer.
    TAB_COLS = list(GEOM_MODEL) + (list(A2_POSE_COLS) if args.pose else [])
    geom_np = base[TAB_COLS].to_numpy(np.float32)
    cats = sorted(base["category"].astype(str).unique())
    cat2i = {c: i for i, c in enumerate(cats)}
    cat_np = base["category"].astype(str).map(cat2i).to_numpy(np.int64)
    geom_t = torch.tensor(geom_np, device=device)
    lab_t = torch.tensor(Lab, device=device)
    cat_t = torch.tensor(cat_np, device=device)
    groups = base["mesh_hash"].to_numpy()

    # PointNet geometry branch. STRONG = grasp-conditioned per-grasp (N+K,4) input
    # (the fix: the legacy per-object cloud is a CONSTANT across an object's grasps
    # and cannot see the grasp). LEGACY = per-object xyz cloud broadcast.
    clouds_t = obj_idx_t = strong_t = strong_local_t = None
    point_in_channels = 3
    if args.pointnet and args.strong:
        npts = args.n_points
        rawroot = os.path.join(_REPO, args.clouds_root, f"{npts}_raw")
        quats = base[["quat_w", "quat_x", "quat_y", "quat_z"]].to_numpy(np.float32)
        trans = base[["tx", "ty", "tz"]].to_numpy(np.float32)
        widths = base["gripper_width"].to_numpy(np.float32)
        scales = base["scale"].to_numpy(np.float32)
        hashes_arr = base["mesh_hash"].to_numpy()
        raw_cache: dict = {}
        strong_arr = None
        strong_local_arr = None    # dual-stream LOCAL (contact-crop) tensor
        miss = 0
        for i in range(n):
            h = hashes_arr[i]
            rc = raw_cache.get(h)
            if rc is None:
                fp = os.path.join(rawroot, h + ".npy")
                if not os.path.isfile(fp):
                    miss += 1
                    continue
                rc = np.load(fp).astype(np.float32); raw_cache[h] = rc
            _builder = build_canon_input if args.canon else build_strong_input
            comb = _builder(rc, scales[i], quats[i], trans[i], widths[i])  # (N+K,4)
            if strong_arr is None:
                strong_arr = np.zeros((n, comb.shape[0], 4), np.float32)
            strong_arr[i, :comb.shape[0]] = comb[:strong_arr.shape[1]]
            if args.dual_stream:
                # STABLE per-grasp seed (mesh_hash + pose) so the local subsample is
                # reproducible across runs regardless of --max-grasps row order.
                gseed = zlib.crc32(
                    f"{hashes_arr[i]}|{trans[i,0]:.5f}|{trans[i,1]:.5f}|{trans[i,2]:.5f}".encode()
                ) & 0x7fffffff
                cl = build_canon_local_input(rc, scales[i], quats[i], trans[i], widths[i],
                                             n_local=args.n_local, seed=gseed)
                if strong_local_arr is None:
                    strong_local_arr = np.zeros((n, cl.shape[0], 4), np.float32)
                strong_local_arr[i, :cl.shape[0]] = cl[:strong_local_arr.shape[1]]
        if strong_arr is None:
            raise SystemExit(f"[C] --strong: no raw clouds found under {rawroot} "
                             f"(backfill with preload_clouds(..., normalize=False)).")
        strong_t = torch.tensor(strong_arr, device=device)
        point_in_channels = 4
        if strong_local_arr is not None:
            strong_local_t = torch.tensor(strong_local_arr, device=device)
        print(f"[C] {'CANONICALIZED' if args.canon else 'STRONG'} grasp geometry "
              f"(encoder={args.encoder}{' +dual' if args.dual_stream else ''}"
              f"{' +xattn' if args.xattn_readout else ''}{' +aux' if args.aux_margin else ''}): "
              f"{n} grasps @ {strong_arr.shape[1]} pts (4ch); missing raw clouds={miss}; "
              f"tensor {strong_t.shape}" + (f" + local {strong_local_t.shape}" if strong_local_t is not None else ""))
    elif args.pointnet:
        uniq = base["mesh_hash"].unique().tolist()
        h2o = {h: i for i, h in enumerate(uniq)}
        arr = np.zeros((len(uniq), args.n_points, 3), np.float32)
        miss = 0
        for h, i in h2o.items():
            fp = os.path.join(_REPO, args.clouds_root, str(args.n_points), h + ".npy")
            if os.path.isfile(fp):
                c = np.load(fp).astype(np.float32)
                k = min(c.shape[0], args.n_points)
                arr[i, :k] = c[:k]
            else:
                miss += 1
        clouds_t = torch.tensor(arr, device=device)
        obj_idx_t = torch.tensor(base["mesh_hash"].map(h2o).to_numpy(np.int64), device=device)
        print(f"[C] pointnet ON (per-object, legacy): {len(uniq)-miss}/{len(uniq)} clouds "
              f"@ {args.n_points} pts (missing={miss})")

    def lab_train_tensor(seed):
        return ytrain_by_seed[seed] if ytrain_by_seed[seed] is not None else lab_t

    def geom_stats(rows):
        sub = geom_np[rows]
        m = torch.tensor(sub.mean(0), device=device)
        s = torch.tensor(np.where(sub.std(0) == 0, 1.0, sub.std(0)), device=device).float()
        return m, s.clamp(min=1e-6)

    def make_ctx(z, seed, keep=None):
        z_t = torch.tensor(z, dtype=torch.float32, device=device)
        d_phys = np.sqrt(((z[:, None, :] - z[None, :, :]) ** 2).sum(-1))
        ctx = dict(geom_t=geom_t, lab_t=lab_t, ytrain_t=lab_train_tensor(seed),
                   z_t=z_t, cat_t=cat_t, d_phys_t=torch.tensor(d_phys, dtype=torch.float32, device=device),
                   geom_dim=len(TAB_COLS), n_mat=M, n_cat=len(cats), phys_z=z_t,
                   clouds_t=clouds_t, obj_idx_t=obj_idx_t, strong_t=strong_t,
                   strong_local_t=strong_local_t,
                   point_in_channels=point_in_channels,
                   use_pointnet=args.pointnet, point_emb_dim=args.point_emb_dim,
                   cond_mode=args.cond, log_lift=args.log_lift,
                   encoder=args.encoder, enc_chunk=args.enc_chunk,
                   grad_checkpoint=args.grad_checkpoint, amp=args.amp,
                   dual_stream=args.dual_stream, xattn_readout=args.xattn_readout,
                   aux=args.aux_margin, aux_lambda=args.aux_lambda,
                   wfn=args.wfn, groups=groups,
                   plr_dim=args.plr_dim, tab_hidden=args.tab_hidden, tab_depth=args.tab_depth,
                   dropout=args.dropout, fusion_dim=args.fusion_dim,
                   geom_gate_bias=args.geom_gate_bias, weight_decay=args.weight_decay,
                   warmup_frac=args.warmup_frac, ema_decay=args.ema_decay,
                   early_stop=(not args.no_early_stop), multi_gpu=args.multi_gpu,
                   no_plr=args.wfn_no_plr, no_geom=args.wfn_no_geom,
                   eval_const_mat=args.eval_const_mat)
        if args.mat_noise != "none" and keep is not None:
            D = args.mat_distractors if args.mat_noise == "gauss" else 0
            lvl = args.mat_sigma if args.mat_noise == "gauss" else args.vlm_conf
            ctx["make_desc"] = _make_desc_fn(z, keep, wrongW, lvl, D, args.mat_noise)
            ctx["noisy_desc_dim"] = 4 + D
            ctx["center_lambda"] = args.center_lambda
        return ctx, d_phys

    variants = [v for v in VARIANTS if (not args.variants or v in args.variants)]
    if not variants:
        raise SystemExit(f"[C] --variants {args.variants} matched none of {VARIANTS}")
    if args.variants:
        print(f"[C] running variants subset: {variants}")
    # NOISY material perception: only NONE/Vraw/V4 are noise-compatible.
    wrongW = None
    if args.mat_noise != "none":
        allowed = {"NONE", "Vraw_scalars", "V4_hypernet"}
        variants = [v for v in variants if v in allowed] or ["NONE", "Vraw_scalars", "V4_hypernet"]
        wrongW = confusion_weights(raw)
        D = args.mat_distractors if args.mat_noise == "gauss" else 0
        lvl = args.mat_sigma if args.mat_noise == "gauss" else args.vlm_conf
        print(f"[C] NOISY material perception: model={args.mat_noise} level={lvl} D={D} "
              f"center_lambda={args.center_lambda} | variants={variants} | "
              f"embedding (V4) should DENOISE & beat raw under noise, tie when clean")
    all_mat = np.arange(M)
    z_global = _zscore_over(raw, np.arange(M))
    results = {"config": vars(args), "materials": materials, "n_grasps": n,
               "label_config": {"F_g": F_g, "alpha": alpha, "beta": beta},
               "decisive_fraction": float(decisive.mean()), "kfold": {}, "lomo": {}}
    kf_time, lomo_time, n_folds = {}, {}, ""   # per-variant wall-clock (saved for the report)
    started = now_iso()
    # CHECKPOINT: write results.json after EACH variant so a crash in a long run
    # keeps the already-finished variants (the final write adds significance+timings).
    seedtag = "".join(str(x) for x in args.seeds)
    outpath = os.path.join(_REPO, args.out, f"results_seeds{seedtag}.json")

    def _save():
        with open(outpath, "w") as f:
            json.dump(results, f, indent=2)

    def macro(d):  # mean over materials of a {material: value} dict
        return float(np.nanmean([d[m] for m in materials]))

    # ===================== KFOLD (unseen object) ==========================
    if args.protocol in ("kfold", "both"):
        print("\n===== PROTOCOL KFOLD (unseen object, material seen) =====")
        if ("fold_kfold" in base.columns) and not args.ignore_frozen_folds:
            fk = base["fold_kfold"].to_numpy()
            uniqf = sorted(set(int(x) for x in fk))
            folds = [(np.where(fk != f)[0], np.where(fk == f)[0]) for f in uniqf]
            print(f"[C] KFOLD using FROZEN {len(uniqf)}-fold contract (base.fold_kfold, "
                  f"StratifiedGroupKFold group=mesh_hash) — shared with A1/A2/A3")
        else:
            sgkf = StratifiedGroupKFold(n_splits=args.kfolds, shuffle=True, random_state=0)
            folds = list(sgkf.split(np.zeros(n), decisive.astype(int), groups))
            print(f"[C] KFOLD internal {args.kfolds}-fold (no frozen folds in base)")
        kf_acc = {v: [] for v in variants}   # per (seed,fold) acc-over-majority
        kf_metrics = {v: {"acc": [], "bacc": [], "auroc": [], "gap_maj": []} for v in variants}
        n_folds = len(folds)
        # --- per-fold checkpoint/resume (restart-safety): reload completed folds ---
        _ckpt_path = os.path.join(_REPO, args.out, "kfold_ckpt.json")
        _ckpt = {}
        if os.path.isfile(_ckpt_path):
            try:
                _ckpt = json.load(open(_ckpt_path))
                print(f"[C] KFOLD resume da checkpoint: {_ckpt_path}", flush=True)
            except Exception:
                _ckpt = {}
        _done_sf = {v: set() for v in variants}
        for v in variants:
            for rec in _ckpt.get(v, []):
                kf_metrics[v]["acc"].append(rec["acc"]); kf_metrics[v]["bacc"].append(rec["bacc"])
                kf_metrics[v]["auroc"].append(rec["auroc"]); kf_metrics[v]["gap_maj"].append(rec["gap_maj"])
                kf_acc[v].append(rec["acc"]); _done_sf[v].add((int(rec["seed"]), int(rec["fold"])))

        def _save_ckpt():
            with open(_ckpt_path, "w") as fh:
                json.dump(_ckpt, fh)

        for v in variants:
            _vt = time.time()
            n_seeds = len(args.seeds); _done = 0; _tot = n_seeds * n_folds
            for si, seed in enumerate(args.seeds):
                ctx, _ = make_ctx(z_global, seed, keep=all_mat)
                for fi, (tr_idx, te_idx) in enumerate(folds):
                    if (int(seed), int(fi)) in _done_sf[v]:
                        _done += 1; continue                          # gia fatto (checkpoint) -> salta
                    ctx["geom_m"], ctx["geom_s"] = geom_stats(tr_idx)
                    tg, tm = _expand(tr_idx, all_mat)                  # train on all 40 (synth help density)
                    te_dec = te_idx[decisive[te_idx]]
                    eg, em = _expand(te_dec, np.array(test_mat_idx))          # DECISIVE (real materials)
                    eg_all, em_all = _expand(te_idx, np.array(test_mat_idx))  # POOLED = full test fold
                    r = _train_eval(v, torch.tensor(tg, device=device), torch.tensor(tm, device=device),
                                    torch.tensor(eg, device=device), torch.tensor(em, device=device),
                                    ctx, args.epochs, args.lr, seed, device, args.lambda_reg, lambda_grid,
                                    tag=f"{v} s{seed} fold{fi+1}/{n_folds}",
                                    te_g_pool=torch.tensor(eg_all, device=device),
                                    te_m_pool=torch.tensor(em_all, device=device))
                    kf_metrics[v]["acc"].append(r["acc"]); kf_metrics[v]["bacc"].append(r["bacc"])
                    kf_metrics[v]["auroc"].append(r["auroc"]); kf_metrics[v]["gap_maj"].append(r["acc"] - r["maj"])
                    kf_acc[v].append(r["acc"])
                    _ckpt.setdefault(v, []).append({"seed": int(seed), "fold": int(fi), "acc": r["acc"],
                        "bacc": r["bacc"], "auroc": r["auroc"], "gap_maj": r["acc"] - r["maj"],
                        "dec": r.get("dec", {}), "pool": r.get("pool", {})})
                    _save_ckpt()
                    _done += 1
                    print(f"    [{v}] seed {seed} ({si+1}/{n_seeds}) fold {fi+1}/{n_folds} "
                          f"[{_done}/{_tot} done] acc={r['acc']:.3f} bacc={r['bacc']:.3f} auroc={r['auroc']:.3f} "
                          f"| {time.time() - _vt:.0f}s in variant", flush=True)
            results["kfold"][v] = {k: float(np.nanmean(x)) for k, x in kf_metrics[v].items()}
            results["kfold"][v]["bacc_std"] = float(np.nanstd(kf_metrics[v]["bacc"]))
            rr = results["kfold"][v]
            kf_time[v] = round(time.time() - _vt, 2)
            print(f"  {v:16s} bacc={rr['bacc']:.4f} acc={rr['acc']:.4f} gap_maj={rr['gap_maj']:+.4f} "
                  f"AUROC={rr['auroc']:.4f} [{kf_time[v]:.0f}s]", flush=True)
            _save()   # checkpoint after each variant
        # kfold significance (corrected resampled t-test on per-(seed,fold) diffs).
        # PRIMARY metric = balanced-acc + AUROC (imbalance-robust, Mod 2.1 s58); raw
        # acc kept for context only (base-rate-inflated under per-material skew).
        rho = 1.0 / len(folds)   # Nadeau-Bengio correction must match the ACTUAL #folds

        def kfd(metric, a, b):
            if a not in kf_metrics or b not in kf_metrics:
                return {"t": float("nan"), "p": float("nan"), "df": 0, "mean": float("nan")}
            return corrected_resampled_ttest(
                np.array(kf_metrics[a][metric]) - np.array(kf_metrics[b][metric]), rho)

        results["kfold_significance"] = {
            "Vraw_vs_NONE": kfd("acc", "Vraw_scalars", "NONE"),            # acc (context)
            "V4_vs_Vraw": kfd("acc", "V4_hypernet", "Vraw_scalars"),
            "Vraw_vs_NONE__bacc": kfd("bacc", "Vraw_scalars", "NONE"),     # PRIMARY
            "Vraw_vs_NONE__auroc": kfd("auroc", "Vraw_scalars", "NONE"),
            "V4_vs_Vraw__bacc": kfd("bacc", "V4_hypernet", "Vraw_scalars"),
            "V4_vs_Vraw__auroc": kfd("auroc", "V4_hypernet", "Vraw_scalars"),
            "V2_vs_Vraw__bacc": kfd("bacc", "V2_physemb", "Vraw_scalars"),
            "V3_vs_Vraw__bacc": kfd("bacc", "V3_densityaware", "Vraw_scalars"),
        }

    # ===================== LOMO (unseen material) — headline ==============
    if args.protocol in ("lomo", "both"):
        print("\n===== PROTOCOL LOMO (unseen material, zero-shot) =====")
        acc_pm = {v: {m: [] for m in materials} for v in variants}   # per material, per seed
        maj_pm = {m: None for m in materials}
        bacc_pm = {v: {m: [] for m in materials} for v in variants}
        auc_pm = {v: {m: [] for m in materials} for v in variants}
        align = {v: [] for v in ("V2_physemb", "V3_densityaware", "V4_hypernet") if v in variants}
        te_dec = np.where(decisive)[0]
        test_names = [materials[i] for i in test_mat_idx]
        _nm = lambda x: float(np.nanmean(x)) if len(x) else float("nan")
        n_seeds = len(args.seeds); _nmat = len(test_mat_idx); _tot = n_seeds * _nmat
        # --- per-material checkpoint/resume (restart-safety) per LOMO ---
        _lck_path = os.path.join(_REPO, args.out, "lomo_ckpt.json")
        _lck = {}
        if os.path.isfile(_lck_path):
            try:
                _lck = json.load(open(_lck_path))
                print(f"[C] LOMO resume da checkpoint: {_lck_path}", flush=True)
            except Exception:
                _lck = {}
        _ldone = set()
        for v in variants:
            for rec in _lck.get(v, []):
                mt = rec["mt"]
                if mt in acc_pm.get(v, {}):
                    acc_pm[v][mt].append(rec["acc"]); bacc_pm[v][mt].append(rec["bacc"])
                    auc_pm[v][mt].append(rec["auroc"]); maj_pm[mt] = rec["maj"]
                    _ldone.add((v, int(rec["seed"]), int(rec["mi"])))

        def _lsave():
            with open(_lck_path, "w") as fh:
                json.dump(_lck, fh)

        for v in variants:
            _vt = time.time(); _done = 0
            for si, seed in enumerate(args.seeds):
                for mj, mi in enumerate(test_mat_idx):           # hold out REAL materials only
                    mt = materials[mi]
                    if (v, int(seed), int(mi)) in _ldone:
                        _done += 1; continue                     # gia fatto (checkpoint) -> salta
                    keep = [k for k in range(M) if k != mi]      # train: all OTHER (incl. synth)
                    z_lomo = _zscore_over(raw, keep)              # zero-shot: train-materials stats only
                    ctx, d_phys = make_ctx(z_lomo, seed, keep=keep)
                    ctx["geom_m"], ctx["geom_s"] = geom_stats(np.arange(n))
                    tr_g, tr_m = _expand(np.arange(n), keep)
                    eg = te_dec; em = np.full(len(te_dec), mi)              # DECISIVE
                    eg_all = np.arange(n); em_all = np.full(n, mi)          # POOLED (tutte le prese)
                    r = _train_eval(v, torch.tensor(tr_g, device=device), torch.tensor(tr_m, device=device),
                                    torch.tensor(eg, device=device), torch.tensor(em, device=device),
                                    ctx, args.epochs, args.lr, seed, device, args.lambda_reg, lambda_grid,
                                    tag=f"{v} s{seed} mat{mj+1}/{_nmat}",
                                    te_g_pool=torch.tensor(eg_all, device=device),
                                    te_m_pool=torch.tensor(em_all, device=device))
                    acc_pm[v][mt].append(r["acc"]); bacc_pm[v][mt].append(r["bacc"]); auc_pm[v][mt].append(r["auroc"])
                    maj_pm[mt] = r["maj"]
                    _lck.setdefault(v, []).append({"seed": int(seed), "mi": int(mi), "mt": mt,
                        "acc": r["acc"], "bacc": r["bacc"], "auroc": r["auroc"], "maj": r["maj"],
                        "dec": r.get("dec", {}), "pool": r.get("pool", {})})
                    _lsave()
                    _done += 1
                    print(f"    [{v}] seed {seed} ({si+1}/{n_seeds}) material {mj+1}/{_nmat} ({mt}) "
                          f"[{_done}/{_tot} done] acc={r['acc']:.3f} bacc={r['bacc']:.3f} auroc={r['auroc']:.3f} "
                          f"| {time.time() - _vt:.0f}s in variant", flush=True)
                    if v in align and r["emb"] is not None and seed == args.seeds[0]:
                        align[v].append(_align(r["emb"], d_phys, keep))
            acc_m = {m: _nm(acc_pm[v][m]) for m in test_names}
            bacc_m = {m: _nm(bacc_pm[v][m]) for m in test_names}
            auc_m = {m: _nm(auc_pm[v][m]) for m in test_names}
            results["lomo"][v] = {
                "acc_macro": float(np.nanmean(list(acc_m.values()))),
                "gap_over_majority": float(np.nanmean([acc_m[m] - maj_pm[m] for m in test_names])),
                "bacc_macro": float(np.nanmean(list(bacc_m.values()))),
                "auroc_macro": float(np.nanmean(list(auc_m.values()))),
                "per_material_acc": acc_m,
                "per_material_bacc": bacc_m,
                "per_material_auroc": auc_m,
            }
            rr = results["lomo"][v]
            lomo_time[v] = round(time.time() - _vt, 2)
            extra = f" align_r={np.nanmean(align[v]):.3f}" if v in align and align[v] else ""
            print(f"  {v:16s} bacc={rr['bacc_macro']:.4f} AUROC={rr['auroc_macro']:.4f} "
                  f"acc={rr['acc_macro']:.4f} gap_maj={rr['gap_over_majority']:+.4f}{extra} [{lomo_time[v]:.0f}s]",
                  flush=True)
            _save()   # checkpoint after each variant

        # --- significance: paired Wilcoxon over the REAL test materials, on EACH of
        #     acc (context only), balanced-acc (PRIMARY) and AUROC. nan-safe. ---
        pm_by_metric = {"acc": acc_pm, "bacc": bacc_pm, "auroc": auc_pm}

        def _vec(pm, v):
            if v not in pm:
                return np.full(len(test_names), np.nan)
            return np.array([_nm(pm[v][m]) for m in test_names], dtype=float)

        def _sig(a, b):
            mask = np.isfinite(a) & np.isfinite(b)
            w = (paired_wilcoxon(a[mask], b[mask]) if int(mask.sum()) >= 1
                 else {"stat": float("nan"), "p": float("nan"), "n": 0})
            return {"gap": float(np.nanmean(a - b)), "wilcoxon": w, "n_used": int(mask.sum())}

        sig = {"alignment_r": {v: float(np.nanmean(a)) for v, a in align.items() if a}}
        for met, pm in pm_by_metric.items():
            sfx = "" if met == "acc" else f"__{met}"   # acc keeps legacy key names
            nA, rA = _vec(pm, "NONE"), _vec(pm, "Vraw_scalars")
            v4A, v2A, v3A = _vec(pm, "V4_hypernet"), _vec(pm, "V2_physemb"), _vec(pm, "V3_densityaware")
            idA = np.nanmean([_vec(pm, x) for x in IDENTITY], axis=0)
            sig[f"material_helps__Vraw_vs_NONE{sfx}"] = _sig(rA, nA)
            sig[f"sanity__identity_vs_NONE{sfx}"] = _sig(idA, nA)
            sig[f"embedding_vs_raw__V4_vs_Vraw{sfx}"] = _sig(v4A, rA)
            sig[f"embedding_vs_raw__V2_vs_Vraw{sfx}"] = _sig(v2A, rA)
            sig[f"embedding_vs_raw__V3_vs_Vraw{sfx}"] = _sig(v3A, rA)
        results["lomo_significance"] = sig
        print("\n  --- LOMO significance (decisive subset, paired over REAL materials) ---")
        for met in ("bacc", "auroc", "acc"):
            sfx = "" if met == "acc" else f"__{met}"
            mh = sig[f"material_helps__Vraw_vs_NONE{sfx}"]; ev = sig[f"embedding_vs_raw__V4_vs_Vraw{sfx}"]
            print(f"  [{met:5s}] MATERIAL-HELPS Vraw-NONE gap={mh['gap']:+.4f} p={mh['wilcoxon']['p']}"
                  f"  |  EMBED>RAW V4-Vraw gap={ev['gap']:+.4f} p={ev['wilcoxon']['p']} (n={ev['n_used']})")
        print(f"  alignment_r={sig['alignment_r']}")

    results["elapsed_s"] = time.time() - t0
    # --- training-time logging (per-variant + per-protocol + central ledger) ---
    out_abs = os.path.join(_REPO, args.out)
    cfg_extra = f"strong={args.strong},pose={args.pose},lambda={args.lambda_grid or args.lambda_reg}"
    results["timings"] = {
        "total_s": round(results["elapsed_s"], 2),
        "kfold_s": round(sum(kf_time.values()), 2),
        "lomo_s": round(sum(lomo_time.values()), 2),
        "per_variant_kfold_s": kf_time, "per_variant_lomo_s": lomo_time,
        "started": started, "finished": now_iso(), "device": str(device), "host": host(),
        "config": {"n_grasps": n, "epochs": args.epochs, "folds": n_folds,
                   "seeds": len(args.seeds), "n_points": args.n_points, "extra": cfg_extra},
    }
    save_timings(out_abs, results["timings"])
    _base = dict(timestamp=results["timings"]["finished"], model="exotic",
                 run=os.path.basename(args.out.rstrip("/")), n_grasps=n,
                 epochs=args.epochs, seeds=len(args.seeds), n_points=args.n_points,
                 extra=cfg_extra, device=str(device), host=host())
    _rows = [{**_base, "protocol": "kfold", "variant": v, "folds": n_folds, "elapsed_s": s}
             for v, s in kf_time.items()]
    _rows += [{**_base, "protocol": "lomo", "variant": v, "folds": len(test_mat_idx), "elapsed_s": s}
              for v, s in lomo_time.items()]
    _rows.append({**_base, "protocol": args.protocol, "variant": "TOTAL", "folds": n_folds,
                  "elapsed_s": round(results["elapsed_s"], 2)})
    append_ledger(_rows)
    _save()   # final write (now also includes significance + timings)
    print(f"\n[C] elapsed {results['elapsed_s']:.0f}s -> wrote {outpath}")
    print(f"[C] timings -> {out_abs}/timings.json + appended {len(_rows)} rows to outputs/train_timings.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
