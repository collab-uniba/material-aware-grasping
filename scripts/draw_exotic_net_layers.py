"""Detailed LAYER-LEVEL diagram of the exotic net (run_candidateC --strong --pose,
variant V4 = the deepest). Shows every weight layer + tensor shapes.
Output: outputs/figures/exotic_net_layers.png
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "figures")
os.makedirs(OUT, exist_ok=True)

C_GEOM = "#bcd8f7"; C_POSE = "#c8efcf"; C_MAT = "#ffd9b0"; C_FUSE = "#e2cffb"; C_OUT = "#ffc9c9"
C_IN = "#f0f0f0"; EDGE = "#2f3b47"


def box(ax, x, y, w, h, text, fc, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.014",
                 linewidth=1.3, edgecolor=EDGE, facecolor=fc))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight=("bold" if bold else "normal"))


def arr(ax, x1, y1, x2, y2, text="", fs=7.6, color=EDGE):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                 mutation_scale=12, linewidth=1.4, color=color))
    if text:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx, my + 0.009, text, ha="center", va="bottom", fontsize=fs, color="#1c3b6e")


fig, ax = plt.subplots(figsize=(15, 8.2))
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
ax.text(0.5, 0.975, "Rete esotica — diagramma a livello di layer (variante V4, la più profonda)",
        ha="center", fontsize=14.5, fontweight="bold")
ax.text(0.5, 0.94, "input per (presa, materiale)  →  P(la presa tiene)   ·   8 layer con pesi: 3 conv + 2 hypernet + 3 testa  (+3 BatchNorm)",
        ha="center", fontsize=9.8, color="#444")

# ---------------- BRANCH 1: GEOMETRY (PointNet), top row -------------------
yg = 0.74; hg = 0.085; wg = 0.108
ax.text(0.005, yg + hg + 0.028, "① GEOMETRIA condizionata sulla presa  (PointNet, pesi condivisi sui punti)",
        fontsize=10, fontweight="bold", color="#16538c")
box(ax, 0.005, yg, 0.105, hg, "input\n(N+K, 4)\nN=2048 +7 gripper\n+ canale indicatore", C_IN, 8.0)
box(ax, 0.135, yg, wg, hg, "Conv1d 4→64\nBatchNorm·ReLU", C_GEOM, 8.4)
box(ax, 0.265, yg, wg, hg, "Conv1d 64→128\nBatchNorm·ReLU", C_GEOM, 8.4)
box(ax, 0.395, yg, wg, hg, "Conv1d 128→256\nBatchNorm", C_GEOM, 8.4)
box(ax, 0.525, yg, wg, hg, "MaxPool\nsui punti\n→ 256-d", C_GEOM, 8.4, bold=True)
for x1, x2, t in [(0.110, 0.135, "(B,N+K,4)"), (0.243, 0.265, "64"),
                  (0.373, 0.395, "128"), (0.503, 0.525, "256")]:
    arr(ax, x1, yg + hg / 2, x2, yg + hg / 2, t)

# ---------------- BRANCH 2: TABULAR, middle row ---------------------------
yt = 0.50; ht = 0.10
ax.text(0.005, yt + ht + 0.022, "② FEATURE TABELLARI  (nessun layer: z-score per fold → concat)",
        fontsize=10, fontweight="bold", color="#1d7a33")
box(ax, 0.005, yt, 0.40, ht,
    "8 geom (antipodal·width·moment_arm·logV…)  +  20 posa (quaternione·approach·trans…)\n→  vettore 28-d  (standardizzato per fold)", C_POSE, 8.8)

# ---------------- BRANCH 3: MATERIAL (V4 hypernetwork), bottom row --------
ym = 0.20; hm = 0.10; wm = 0.13
ax.text(0.005, ym + hm + 0.022, "③ MATERIALE  (V4 = hypernetwork: genera l'embedding dalla fisica → zero-shot)",
        fontsize=10, fontweight="bold", color="#b25a00")
box(ax, 0.005, ym, 0.12, hm, "ρ, μ, e, H\n(4 attributi)", C_IN, 8.4)
box(ax, 0.155, ym, wm, hm, "Linear 4→16\nReLU", C_MAT, 8.6)
box(ax, 0.315, ym, wm, hm, "Linear 16→8\n→ embedding 8-d", C_MAT, 8.6, bold=True)
arr(ax, 0.125, ym + hm / 2, 0.155, ym + hm / 2, "4")
arr(ax, 0.285, ym + hm / 2, 0.315, ym + hm / 2, "16")
ax.text(0.45, ym + hm / 2, "Vraw = i 4 scalari diretti (0 layer)\nV2/V3 = tabella di embedding (1)",
        fontsize=7.6, va="center", color="#7a4a10", style="italic")

# ---------------- CONCAT ---------------------------------------------------
xc = 0.635
box(ax, xc, 0.42, 0.10, 0.24, "CONCAT\n256 + 28 + 8\n= 292", C_FUSE, 9.5, bold=True)
arr(ax, 0.633, yg + hg / 2, xc, 0.60, "256")
arr(ax, 0.405, yt + ht / 2, xc, 0.54, "28")
arr(ax, 0.445, ym + hm / 2, xc, 0.46, "8")

# ---------------- HEAD (3 linear) + output -------------------------------
xh = 0.79; wh = 0.185
ax.text(xh + wh / 2, 0.685, "TESTA MLP (3 layer)", ha="center", fontsize=10, fontweight="bold", color="#5a2b9e")
box(ax, xh, 0.565, wh, 0.075, "Linear 292→64 · ReLU", C_FUSE, 8.8)
box(ax, xh, 0.465, wh, 0.075, "Linear 64→64 · ReLU", C_FUSE, 8.8)
box(ax, xh, 0.365, wh, 0.075, "Linear 64→1  (logit)", C_FUSE, 8.8)
box(ax, xh + 0.035, 0.25, wh - 0.07, 0.075, "σ (sigmoid)\nP(tiene)", C_OUT, 9.4, bold=True)
arr(ax, xc + 0.10, 0.54, xh, 0.60, "292")
arr(ax, xh + wh / 2, 0.565, xh + wh / 2, 0.540)
arr(ax, xh + wh / 2, 0.465, xh + wh / 2, 0.440)
arr(ax, xh + wh / 2, 0.365, xh + wh / 2, 0.325)

# ---------------- LOSS ----------------------------------------------------
box(ax, 0.30, 0.025, 0.66, 0.075,
    "LOSS = BCEWithLogits (pos_weight per lo sbilanciamento ~15% positivi)   +   λ · DensityAwareLoss  (solo V3)",
    "#f4f4f4", 8.8)
arr(ax, xh + wh / 2 - 0.06, 0.25, 0.63, 0.10, color="#aaa")

ax.text(0.005, 0.06,
        "Rete volutamente PICCOLA (PointNet 'vanilla' senza T-Net, teste da 64): isola la domanda\n"
        "sul materiale — fissando geometria+testa, la differenza tra NONE/Vraw/V4 è dovuta al canale materiale.",
        fontsize=8.0, color="#555", va="bottom")

fig.savefig(os.path.join(OUT, "exotic_net_layers.png"), dpi=160, bbox_inches="tight")
plt.close(fig)
print("wrote:", os.path.join(OUT, "exotic_net_layers.png"))
