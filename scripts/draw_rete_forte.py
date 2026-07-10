"""Diagramma della rete FORTE proposta (CanonGrasp / CGCN):
canonicalizzazione in frame-gripper + dual-stream DGCNN + cross-attention posa
+ FiLM materiale + testa principale + testa ausiliaria di margine.
Output: outputs/figures/rete_forte_architettura.png
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "figures")
os.makedirs(OUT, exist_ok=True)
EDGE = "#2f3b47"
C_IN = "#eef1f4"; C_CANON = "#ffe2c2"; C_GEO = "#bcd8f7"; C_POSE = "#c8efcf"
C_MAT = "#ffd9b0"; C_FUSE = "#e2cffb"; C_OUT = "#ffc9c9"; C_AUX = "#fff2bf"; C_TR = "#f1f1f1"


def box(ax, x, y, w, h, t, fc, fs=9.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.014",
                 lw=1.3, edgecolor=EDGE, facecolor=fc))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs,
            fontweight=("bold" if bold else "normal"))


def arr(ax, x1, y1, x2, y2, t="", fs=8, color=EDGE, lw=1.6):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13, lw=lw, color=color))
    if t:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.008, t, ha="center", va="bottom", fontsize=fs, color="#1c3b6e", style="italic")


fig, ax = plt.subplots(figsize=(13.5, 9.2))
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
ax.text(0.5, 0.975, "Rete FORTE: CanonGrasp / CGCN  —  predizione tiene/cade", ha="center", fontsize=15, fontweight="bold")
ax.text(0.5, 0.945, "il fix chiave: canonicalizzazione in frame-gripper (la rete attuale e' ROTTA perche' la posa e' in un frame agnostico)",
        ha="center", fontsize=9.4, color="#a23")

# --- INPUTS ---
box(ax, 0.04, 0.85, 0.24, 0.075, "① OGGETTO\npoint cloud (N,3)", C_IN, 9.2)
box(ax, 0.38, 0.85, 0.24, 0.075, "② POSA 6-DoF\nR, t, larghezza gripper", C_IN, 9.2)
box(ax, 0.72, 0.85, 0.24, 0.075, "③ MATERIALE\nρ, μ, e, H", C_IN, 9.2)

# --- CANONICALIZATION ---
box(ax, 0.06, 0.715, 0.56, 0.08,
    "CANONICALIZZAZIONE in frame-gripper:  p' = Rᵀ(p − t)\n→ gripper sempre all'origine, assi allineati (posa IMPLICITA, rete pose-invariante)", C_CANON, 9.0, bold=True)
arr(ax, 0.16, 0.85, 0.20, 0.795)            # cloud -> canon
arr(ax, 0.50, 0.85, 0.45, 0.795, "R,t")     # pose -> canon

# --- DUAL STREAM ENCODERS ---
box(ax, 0.04, 0.55, 0.27, 0.105,
    "STREAM LOCALE\ncrop regione di contatto\n→ DGCNN / PointNet++\n→ emb locale (micro-geometria)", C_GEO, 8.6)
box(ax, 0.35, 0.55, 0.27, 0.105,
    "STREAM GLOBALE\noggetto intero (downsampled)\n→ DGCNN\n→ emb globale (forma/massa→peso)", C_GEO, 8.6)
arr(ax, 0.25, 0.715, 0.17, 0.655)
arr(ax, 0.42, 0.715, 0.48, 0.655)

# --- POSE cross-attention + MATERIAL FiLM ---
box(ax, 0.66, 0.55, 0.30, 0.105,
    "POSA → token\nCROSS-ATTENTION posa→punti\n(query: approach/larghezza\n→ quali punti contano)", C_POSE, 8.4)
arr(ax, 0.62, 0.887, 0.81, 0.655, "")       # pose -> cross-attn
box(ax, 0.72, 0.40, 0.24, 0.085,
    "MATERIALE → FiLM\n(1+γ)·geom + β\n(modula la geometria)", C_MAT, 8.6, bold=True)
arr(ax, 0.84, 0.85, 0.84, 0.485, "")        # material -> FiLM

# --- FUSION ---
box(ax, 0.20, 0.40, 0.42, 0.085,
    "FUSIONE (concat):  [emb locale · emb globale · posa-attn · materiale-FiLM]", C_FUSE, 9.2, bold=True)
arr(ax, 0.17, 0.55, 0.30, 0.485)            # local -> fusion
arr(ax, 0.48, 0.55, 0.45, 0.485)            # global -> fusion
arr(ax, 0.78, 0.55, 0.60, 0.485)            # cross-attn -> fusion
arr(ax, 0.78, 0.40, 0.62, 0.43)             # FiLM -> fusion

# --- HEADS ---
box(ax, 0.16, 0.255, 0.30, 0.08, "TESTA principale\nMLP → σ", C_OUT, 9.2, bold=True)
box(ax, 0.55, 0.255, 0.33, 0.08, "TESTA ausiliaria (multi-task)\nmargine di stabilità / forza", C_AUX, 8.6)
arr(ax, 0.36, 0.40, 0.31, 0.335)
arr(ax, 0.47, 0.40, 0.70, 0.335)
box(ax, 0.235, 0.135, 0.16, 0.07, "P(la presa TIENE)", C_OUT, 9.4, bold=True)
arr(ax, 0.31, 0.255, 0.315, 0.205)

# --- TRAINING TRICKS ---
box(ax, 0.50, 0.04, 0.46, 0.075,
    "TRAINING (dati medi): augmentation (jitter posa, dropout punti)\n+ ensemble 3-seed  +  stack OOF → XGBoost (geometria deep + alberi)", C_TR, 8.4)
arr(ax, 0.73, 0.255, 0.73, 0.115, "", "#999")

# note
ax.text(0.04, 0.05,
        "Atteso (onesto): da 0.667 (deep ROTTO) → KFOLD ~0.84-0.87,\nLOMO ~0.82-0.85 AUROC. Soffitto reale misurato ~0.86-0.88.",
        fontsize=8.6, color="#444", va="bottom",
        bbox=dict(boxstyle="round,pad=0.4", fc="#f6fff0", ec="#9c9"))

fig.savefig(os.path.join(OUT, "rete_forte_architettura.png"), dpi=160, bbox_inches="tight")
plt.close(fig)
print("wrote:", os.path.join(OUT, "rete_forte_architettura.png"))
