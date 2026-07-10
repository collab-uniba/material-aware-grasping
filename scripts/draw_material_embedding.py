"""How the MATERIAL EMBEDDING is learned — explanatory figure.

Panel A (data-driven): PCA of the 40 materials in physical-attribute space
  (z of rho,mu,e,H from materials.json) — the structure the embedding must mirror.
Panel B (schematic): the two forces that shape it — BCE task loss + DensityAwareLoss
  (align embedding distances to physical distances).
Panel C (schematic): V4 hypernetwork g(rho,mu,e,H) generates the embedding -> zero-shot
  for an unseen material.

Output: outputs/figures/material_embedding_learning.png
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.gridspec import GridSpec

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "outputs", "figures")
os.makedirs(OUT, exist_ok=True)
EDGE = "#2f3b47"

mat = json.load(open(os.path.join(REPO, "data", "processed", "resim_ext", "materials.json")))
names = mat["materials"]
Z = np.asarray(mat["z"], float)            # (40,4) z-scored rho,mu,e,H
is_real = np.asarray(mat["is_real"], bool)

# PCA via SVD on centered z (deterministic).
Zc = Z - Z.mean(0)
U, S, Vt = np.linalg.svd(Zc, full_matrices=False)
P = Zc @ Vt[:2].T                          # (40,2) coords
var = (S[:2] ** 2) / (S ** 2).sum()


def box(ax, x, y, w, h, text, fc, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.02",
                 linewidth=1.3, edgecolor=EDGE, facecolor=fc, transform=ax.transAxes))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight=("bold" if bold else "normal"), transform=ax.transAxes)


def arrow(ax, x1, y1, x2, y2, color=EDGE, lw=1.5):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13,
                 linewidth=lw, color=color, transform=ax.transAxes))


fig = plt.figure(figsize=(15.5, 8.2))
gs = GridSpec(2, 2, width_ratios=[1.35, 1.0], height_ratios=[1, 1], wspace=0.16, hspace=0.28)
fig.suptitle("Come apprende l'embedding del materiale", fontsize=15.5, fontweight="bold", y=0.98)

# ---------------- Panel A: physics-space map (REAL data) ------------------
axA = fig.add_subplot(gs[:, 0])
axA.scatter(P[~is_real, 0], P[~is_real, 1], s=55, facecolors="none",
            edgecolors="#b0883a", linewidths=1.3, label="21 sintetici (solo training)")
axA.scatter(P[is_real, 0], P[is_real, 1], s=95, c="#1f6fb2",
            edgecolors="white", linewidths=0.8, zorder=3, label="19 reali (test LOMO)")
for i, nm in enumerate(names):
    if is_real[i]:
        axA.annotate(nm, (P[i, 0], P[i, 1]), fontsize=7.6, xytext=(4, 3),
                     textcoords="offset points", color="#10324f")
axA.set_title("① Spazio FISICO dei materiali  (PCA di ρ, μ, e, H — dati reali)\n"
              "è la STRUTTURA che l'embedding deve riprodurre: materiali fisicamente simili → vicini",
              fontsize=10.5)
axA.set_xlabel(f"PC1 ({var[0]*100:.0f}% varianza)  →  densità / durezza crescenti", fontsize=9)
axA.set_ylabel(f"PC2 ({var[1]*100:.0f}% varianza)", fontsize=9)
axA.axhline(0, color="#ddd", lw=0.8); axA.axvline(0, color="#ddd", lw=0.8)
axA.legend(loc="upper right", fontsize=8.5, framealpha=0.9)
axA.grid(alpha=0.15)

# ---------------- Panel B: the two learning forces -----------------------
axB = fig.add_subplot(gs[0, 1]); axB.axis("off")
axB.set_title("② Le due 'forze' che plasmano l'embedding", fontsize=10.5, loc="left")
box(axB, 0.02, 0.62, 0.45, 0.30,
    "FORZA 1 — TASK (BCE)\nl'embedding deve rendere\nben predicibile tiene/cade\n→ utile per la presa", "#dDEafc", 8.6)
box(axB, 0.53, 0.62, 0.45, 0.30,
    "FORZA 2 — DensityAwareLoss (V3)\nλ·‖ D_emb − D_phys ‖\nle distanze nell'embedding\n= distanze fisiche", "#e7d8fb", 8.6)
# two small distance matrices
box(axB, 0.10, 0.10, 0.26, 0.34, "D_emb\n(distanze tra\nvettori appresi)", "#f3eefb", 8.2)
box(axB, 0.64, 0.10, 0.26, 0.34, "D_phys\n(distanze tra\nρ,μ,e,H)", "#eef6e9", 8.2)
arrow(axB, 0.36, 0.27, 0.64, 0.27)
axB.text(0.50, 0.30, "allinea\n(minimizza)", ha="center", va="bottom", fontsize=8, style="italic",
         transform=axB.transAxes, color="#5a2b9e")
axB.text(0.02, 0.015, "Risultato: V3 raggiunge alignment_r ≈ 0.9 (l'embedding IMPARA la fisica) — interpretabile.",
         fontsize=7.8, color="#555", transform=axB.transAxes)

# ---------------- Panel C: V4 hypernetwork (zero-shot) -------------------
axC = fig.add_subplot(gs[1, 1]); axC.axis("off")
axC.set_title("③ V4 — l'embedding è GENERATO dalla fisica (zero-shot)", fontsize=10.5, loc="left")
box(axC, 0.02, 0.55, 0.20, 0.34, "ρ, μ, e, H\n(materiale)", "#ffe2c2", 8.6)
box(axC, 0.30, 0.55, 0.26, 0.34, "g(·)  hypernetwork\nLin 4→16→8", "#ffd9b0", 8.6, bold=True)
box(axC, 0.66, 0.55, 0.30, 0.34, "embedding\ndel materiale (8-d)", "#e7d8fb", 8.6)
arrow(axC, 0.22, 0.72, 0.30, 0.72); arrow(axC, 0.56, 0.72, 0.66, 0.72)
box(axC, 0.02, 0.08, 0.34, 0.32, "MATERIALE NUOVO\n(mai visto)\nleggi i suoi ρ,μ,e,H", "#ffd0d0", 8.4)
box(axC, 0.52, 0.08, 0.44, 0.32, "g GENERA il suo vettore\n→ predizione possibile\nsenza nessun ri-addestramento", "#d6f0de", 8.4, bold=True)
arrow(axC, 0.36, 0.24, 0.52, 0.24)
axC.text(0.02, 0.005, "Le varianti a IDENTITÀ (V0/Vcat) non hanno una riga per il materiale nuovo → non possono.",
         fontsize=7.6, color="#a33", transform=axC.transAxes)

fig.savefig(os.path.join(OUT, "material_embedding_learning.png"), dpi=160, bbox_inches="tight")
plt.close(fig)
print("wrote:", os.path.join(OUT, "material_embedding_learning.png"))
