"""Generate explanatory diagrams of the exotic material-aware grasp net
(run_candidateC --strong --pose). Two PNGs for the relazione/slides:
  1) exotic_net_architecture.png  — the forward pass (inputs -> fusion -> P(hold))
  2) exotic_net_material_ladder.png — the material-channel ladder + why V4 is zero-shot
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "figures")
os.makedirs(OUT, exist_ok=True)

C_GEOM = "#cfe8ff"; C_POSE = "#d7f5dd"; C_MAT = "#ffe2c2"; C_FUSE = "#eee0ff"; C_OUT = "#ffd6d6"
EDGE = "#33414f"


def box(ax, x, y, w, h, text, fc, fs=10, bold=False):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                       linewidth=1.4, edgecolor=EDGE, facecolor=fc)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight=("bold" if bold else "normal"), wrap=True)


def arrow(ax, x1, y1, x2, y2, text="", style="-|>", color=EDGE, lw=1.6, fs=8.5):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                 mutation_scale=14, linewidth=lw, color=color))
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.012, text, ha="center", va="bottom",
                fontsize=fs, color="#222", style="italic")


# ============================== FIGURE 1: ARCHITECTURE =====================
fig, ax = plt.subplots(figsize=(13.5, 7.6))
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
ax.text(0.5, 0.965, "Rete esotica — predizione tiene/cade da geometria della presa + materiale",
        ha="center", fontsize=14, fontweight="bold")
ax.text(0.5, 0.925, "input per (presa, materiale)  →  P(la presa tiene)", ha="center",
        fontsize=10.5, color="#444")

# --- INPUT branches (left) ---
box(ax, 0.02, 0.70, 0.30, 0.15,
    "①  GEOMETRIA condizionata sulla presa\n(point cloud oggetto  +  punti del gripper\nposizionati dalla posa)  →  (N+K, 4)", C_GEOM, 9.2)
box(ax, 0.02, 0.45, 0.30, 0.14,
    "②  Feature TABELLARI (z per fold)\n8 geom: antipodal, width, moment_arm, logV…\n+ 20 posa: quaternione, approach, trans…", C_POSE, 9.2)
box(ax, 0.02, 0.18, 0.30, 0.14,
    "③  MATERIALE — attributi fisici\nρ densità · μ attrito · e restituzione · H durezza", C_MAT, 9.2)

# --- encoders (middle-left) ---
box(ax, 0.40, 0.715, 0.16, 0.12, "PointNet\n(condivisa, max-pool)\n→ vettore 256-d", C_GEOM, 9.2)
box(ax, 0.40, 0.455, 0.16, 0.12, "(usate dirette,\nz-score per fold)\n→ vettore 28-d", C_POSE, 9.2)
box(ax, 0.40, 0.155, 0.16, 0.155,
    "CANALE MATERIALE\n(scala di varianti)\nNONE · V0/V1/Vcat\nVraw · V2 · V3 · V4\n→ vettore K-d", C_MAT, 9.0, bold=True)

arrow(ax, 0.32, 0.775, 0.40, 0.775)
arrow(ax, 0.32, 0.515, 0.40, 0.515)
arrow(ax, 0.32, 0.245, 0.40, 0.235)

# --- fusion (middle-right) ---
box(ax, 0.635, 0.44, 0.135, 0.18, "CONCAT\n[ 256 + 28 + K ]", C_FUSE, 10, bold=True)
arrow(ax, 0.56, 0.775, 0.635, 0.59)
arrow(ax, 0.56, 0.515, 0.635, 0.53)
arrow(ax, 0.56, 0.232, 0.635, 0.47)

# --- head + output (right) ---
box(ax, 0.80, 0.46, 0.165, 0.145, "MLP testa\nLin→ReLU→Lin→ReLU→Lin\n→ 1 logit", C_FUSE, 9.4)
arrow(ax, 0.77, 0.53, 0.80, 0.53)
box(ax, 0.83, 0.25, 0.11, 0.10, "σ (sigmoid)\nP(tiene)", C_OUT, 10, bold=True)
arrow(ax, 0.8825, 0.46, 0.8825, 0.35)

# --- loss ---
box(ax, 0.62, 0.06, 0.34, 0.10,
    "LOSS = BCE (con pos_weight per lo sbilanciamento)\n+ λ · DensityAwareLoss   (solo V3: allinea le distanze\nnell'embedding alle distanze fisiche dei materiali)", "#f3f3f3", 8.8)
arrow(ax, 0.885, 0.25, 0.885, 0.16, style="-|>", color="#999")

ax.text(0.02, 0.06, "Nota: la GEOMETRIA è condizionata sulla presa (vede il gripper\nsull'oggetto) → distingue prese buone/cattive sullo STESSO oggetto.\nIl per-oggetto vecchio era una costante: non vedeva la presa.",
        fontsize=8.2, color="#555", va="bottom")

fig.savefig(os.path.join(OUT, "exotic_net_architecture.png"), dpi=150, bbox_inches="tight")
plt.close(fig)


# ============================== FIGURE 2: LADDER + ZERO-SHOT ================
fig, ax = plt.subplots(figsize=(13.5, 7.2))
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
ax.text(0.5, 0.965, "Il canale materiale: scala di varianti  e  perché V4 generalizza a materiali nuovi",
        ha="center", fontsize=14, fontweight="bold")

# ladder column
ax.text(0.21, 0.90, "SCALA DEL CANALE MATERIALE", ha="center", fontsize=11, fontweight="bold")
box(ax, 0.02, 0.79, 0.38, 0.065, "NONE  —  nessun materiale  (baseline cieco = A2)", "#eeeeee", 9.3)
ax.text(0.21, 0.755, "IDENTITÀ  (non generalizzano: nessuna riga per un materiale nuovo)",
        ha="center", fontsize=9, color="#a23")
box(ax, 0.02, 0.665, 0.38, 0.075, "V0 one-hot · V1 emb random · Vcat emb di categoria", "#ffe0e0", 9.3)
ax.text(0.21, 0.625, "FISICA  (generalizzano zero-shot da ρ,μ,e,H)", ha="center",
        fontsize=9, color="#176")
box(ax, 0.02, 0.50, 0.38, 0.105,
    "Vraw  4 scalari grezzi (= A3 concat)\nV2  embedding inizializzato dalla fisica\nV3  V2 + DensityAwareLoss\nV4  hypernetwork  g(ρ,μ,e,H) → embedding", "#dff0e6", 9.2)
box(ax, 0.02, 0.40, 0.38, 0.065,
    "↑ la DOMANDA scientifica: l'embedding appreso (V2/V3/V4)\nbatte i raw scalari (Vraw)?", "#fff7cc", 8.8, bold=True)

# zero-shot panels (right)
ax.text(0.74, 0.90, "MATERIALE NUOVO (zero-shot, test LOMO)", ha="center", fontsize=11, fontweight="bold")

# identity case
box(ax, 0.52, 0.70, 0.20, 0.13, "IDENTITÀ (V0/Vcat)\ntabella di lookup\n[ Metallo ][ Legno ]…", "#ffe0e0", 9)
box(ax, 0.78, 0.70, 0.18, 0.13, "Materiale NUOVO\n→ nessuna riga\n→ vettore non addestrato", "#ffd0d0", 9)
arrow(ax, 0.72, 0.765, 0.78, 0.765, text="✗")
ax.text(0.86, 0.665, "✗  crolla (≈ cieco)", ha="center", fontsize=9.5, color="#a00", fontweight="bold")

# physics case
box(ax, 0.52, 0.45, 0.20, 0.13, "FISICA (Vraw/V4)\nlegge ρ,μ,e,H\ndel materiale nuovo", "#dff0e6", 9)
box(ax, 0.78, 0.45, 0.18, 0.13, "g(ρ,μ,e,H)\nGENERA il vettore\nanche se mai visto", "#cfeED9", 9)
arrow(ax, 0.72, 0.515, 0.78, 0.515, text="✓")
ax.text(0.86, 0.415, "✓  generalizza", ha="center", fontsize=9.5, color="#070", fontweight="bold")

# KFOLD vs LOMO
ax.text(0.5, 0.34, "DUE PROVE (stessi folds congelati, sottoinsieme 'decisive', metrica balanced-acc + AUROC)",
        ha="center", fontsize=10.5, fontweight="bold")
box(ax, 0.06, 0.14, 0.40, 0.15,
    "KFOLD  —  10-fold stratificato per OGGETTO\nTieni fuori OGGETTI nuovi, materiale VISTO.\n→ performance in-distribution\n(\"il materiale aiuta?\" con materiale noto)", C_GEOM, 9.3)
box(ax, 0.54, 0.14, 0.40, 0.15,
    "LOMO  —  Leave-One-Material-Out (19 reali)\nTieni fuori un MATERIALE mai visto.\n→ generalizzazione cross-material (l'HEADLINE)\n(i 21 sintetici restano solo in training)", C_MAT, 9.3)

ax.text(0.5, 0.045, "Identità = sanity check (non può trasferire).  Il confronto vero: FISICA vs CIECO (il materiale serve?) "
        "e EMBEDDING vs RAW (l'embedding aggiunge qualcosa?).",
        ha="center", fontsize=8.6, color="#444")

fig.savefig(os.path.join(OUT, "exotic_net_material_ladder.png"), dpi=150, bbox_inches="tight")
plt.close(fig)
print("wrote:", os.path.join(OUT, "exotic_net_architecture.png"))
print("wrote:", os.path.join(OUT, "exotic_net_material_ladder.png"))
