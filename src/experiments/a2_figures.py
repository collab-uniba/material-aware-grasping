"""Figures for A2 (PointNet) + the headline A1-vs-A2-vs-oracles comparison.

Owner: Antonio. Produces three PNGs under ``outputs/figures_a2/``:
  1. comparison_roc.png  — ROC-AUC bar chart A2 vs A1 vs oracles (FULL numbers,
     read from the existing results.json -> no training needed).
  2. a2_roc_curve.png    — ROC curve of A2 strong.
  3. a2_reliability.png  — reliability diagram of A2 strong.
(2)+(3) need raw predictions, so a quick A2-strong run is done on the SAMPLE
(1 held-out fold, GPU if available, ~1-2 min) via ``train_eval_fold(return_preds=True)``.
The shape of the curves is representative; the headline numbers are the full ones
in (1) and in docs/10.
"""

from __future__ import annotations

import json
import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import roc_curve, roc_auc_score

from src.experiments.run_a2_pointnet import load_rows, preload_clouds, train_eval_fold
from src.eval.metrics import reliability_curve

OUT = os.path.join("outputs", "figures_a2")
os.makedirs(OUT, exist_ok=True)


def comparison_chart():
    """ROC-AUC bar chart on the FULL data (from the saved results.json)."""
    a1 = json.load(open("outputs/a1_dataprep_full/results.json"))
    a2 = json.load(open("outputs/a2_strong_full_gpu/results.json"))
    rows = [("A2 strong\n(PointNet, GPU)", a2["agg"]["roc_auc_mean"],
             a2["agg"]["roc_auc_std"], "tab:green")]
    for m in ("lightgbm", "xgboost"):
        agg = a1["results"][f"A1[{m}]"]["agg"]
        rows.append((f"A1\n{m}", agg["roc_auc_mean"], agg["roc_auc_std"], "tab:blue"))
    for o in ("pose_blind", "shape_only", "majority"):
        agg = a1["results"][o]["agg"]
        rows.append((o, agg["roc_auc_mean"], agg.get("roc_auc_std", 0.0), "tab:gray"))

    names = [r[0] for r in rows]; vals = [r[1] for r in rows]
    errs = [r[2] for r in rows]; cols = [r[3] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.bar(range(len(rows)), vals, yerr=errs, color=cols, capsize=3)
    ax.axhline(0.5, ls="--", c="k", lw=0.8, label="caso (0.5)")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.014, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(rows))); ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("ROC-AUC (full, 10 fold, media ± std)")
    ax.set_ylim(0.45, 0.86)
    ax.set_title("Grasp-success: A2 vs A1 vs oracoli (full data)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    path = os.path.join(OUT, "comparison_roc.png")
    fig.savefig(path, dpi=130); plt.close(fig)
    print(f"saved {path}")


def a2_pred_figures():
    """Train A2 strong on the sample (1 fold), then ROC + reliability."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[fig] device={dev}; A2 strong sample, fold 0 held out ...", flush=True)
    df = load_rows("cache/dataprep", max_objects=None, max_per_object=80, seed=0,
                   variant="strong")
    clouds = preload_clouds(df["mesh_hash"].tolist(), 1024, normalize=False)
    m = train_eval_fold(df, clouds, test_fold=0, emb_dim=128, epochs=15, batch=64,
                        lr=1e-3, seed=0, variant="strong", lr_schedule="cosine",
                        eval_every=0, device=dev, workers=8, return_preds=True)
    y = np.asarray(m["_y_true"]); p = np.asarray(m["_y_score"])
    auc = roc_auc_score(y, p)

    # ROC curve
    fpr, tpr, _ = roc_curve(y, p)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, lw=2, color="tab:green", label=f"A2 strong (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="caso")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("Curva ROC — A2 strong (sample, fold 0)")
    ax.legend(loc="lower right"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.tight_layout()
    p1 = os.path.join(OUT, "a2_roc_curve.png"); fig.savefig(p1, dpi=130); plt.close(fig)

    # reliability diagram
    cb, ab, _ = reliability_curve(y, p, n_bins=10)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfetta")
    ax.plot(cb, ab, "o-", color="tab:green", label="A2 strong")
    ax.set_xlabel("confidenza media predetta")
    ax.set_ylabel("frazione di positivi osservata")
    ax.set_title("Reliability diagram — A2 strong")
    ax.legend(loc="upper left"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.tight_layout()
    p2 = os.path.join(OUT, "a2_reliability.png"); fig.savefig(p2, dpi=130); plt.close(fig)
    print(f"saved {p1} + {p2}  (sample fold0 AUC={auc:.3f})")


if __name__ == "__main__":
    comparison_chart()
    a2_pred_figures()
    print(f"[fig] done -> {OUT}/")
