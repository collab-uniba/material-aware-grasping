"""Figura confronto: materiale PULITO vs INCERTO (LOMO, AUROC).
Tesi: col materiale pulito alberi (A1) ~ embedding (esotica V4); sotto incertezza
gli alberi crollano, l'embedding (denoising) dovrebbe reggere.

Legge i risultati dai JSON -> RI-ESEGUIBILE: appena V4 (B + 30h) finiscono, rilancia
e i punti 'in arrivo' si riempiono da soli.
  PYTHONPATH=. .venv/bin/python scripts/fig_confronto_incertezza.py
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "outputs", "figures"); os.makedirs(OUT, exist_ok=True)


def jget(path, *keys, default=None):
    """Safe nested get from a JSON file; returns default if anything missing."""
    try:
        d = json.load(open(os.path.join(REPO, path)))
    except Exception:
        return default
    for k in keys:
        if isinstance(d, dict) and k in d:
            d = d[k]
        else:
            return default
    return d


def a1(path, model, metric="roc_auc_mean"):
    return jget(path, "results", model, "agg", metric)


# ---- estrai i numeri (None se non ancora pronti) ----
A1_MODEL = "A1-material[xgboost]"   # stesso modello pulito/incerto per un confronto coerente
a1_clean = a1("outputs/a1_resim_lomo/results.json", A1_MODEL)
a1_blind = a1("outputs/a1_resim_lomo/results.json", "A1-blind[xgboost]")
a1_noisy_g = a1("outputs/a1_resim_lomo_noisy_gauss/results.json", "A1-noisy[xgboost]")
a1_noisy_v = a1("outputs/a1_resim_lomo_noisy_vlm/results.json", "A1-noisy[xgboost]")
a1_noisy = a1_noisy_g if a1_noisy_g is not None else a1_noisy_v

# esotica V4: pulito (30h, outputs/exotic_lomo) e incerto (B, outputs/exotic_noisy_gauss)
v4_clean = jget("outputs/exotic_lomo/results_seeds012.json", "lomo", "V4_hypernet", "auroc_macro")
v4_noisy = jget("outputs/exotic_noisy_gauss/results_seeds012.json", "lomo", "V4_hypernet", "auroc_macro")
# raw deep sotto rumore (riferimento) = Vraw nel run B
vraw_noisy = jget("outputs/exotic_noisy_gauss/results_seeds012.json", "lomo", "Vraw_scalars", "auroc_macro")

print("A1 clean=", a1_clean, "A1 noisy=", a1_noisy, "blind=", a1_blind,
      "| V4 clean=", v4_clean, "V4 noisy=", v4_noisy, "Vraw noisy=", vraw_noisy)

fig, ax = plt.subplots(figsize=(9.2, 6.6))
X = [0, 1]
PEND = "in arrivo"


def slope(ax, y0, y1, color, label, marker, ph0=0.5, ph1=0.5):
    pend0, pend1 = (y0 is None), (y1 is None)
    yy0 = y0 if not pend0 else ph0
    yy1 = y1 if not pend1 else ph1
    style = '-' if not (pend0 or pend1) else '--'
    ax.plot(X, [yy0, yy1], style, color=color, lw=2.6, marker=marker, ms=12,
            mfc=('white' if (pend0 or pend1) else color), mec=color, mew=2.2,
            label=label, zorder=3, alpha=(1.0 if not (pend0 or pend1) else 0.65))
    for x, y, pend in [(0, yy0, pend0), (1, yy1, pend1)]:
        if pend:
            ax.annotate("?\n(" + PEND + ")", (x, y), ha="center", va="center",
                        fontsize=8.5, color=color, fontweight="bold")
        else:
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                        xytext=(0, 11 if x == 1 else 11), ha="center",
                        fontsize=10, color=color, fontweight="bold")


# A1 alberi (standard)
slope(ax, a1_clean, a1_noisy, "#d62728", "A1 alberi (standard)", "o")
# Esotica V4 (embedding) — segnaposto visibili finche' i run non finiscono
slope(ax, v4_clean, v4_noisy, "#2ca02c", "Esotica V4 (embedding, denoising)", "^",
      ph0=0.804, ph1=0.762)
# raw deep sotto rumore (riferimento debole)
if vraw_noisy is not None:
    ax.plot([1], [vraw_noisy], 'x', color="#7f4fbf", ms=11, mew=2.5, zorder=3)
    ax.annotate(f"Vraw deep\n(raw) {vraw_noisy:.3f}", (1, vraw_noisy),
                textcoords="offset points", xytext=(38, -2), fontsize=8, color="#7f4fbf")
# cieco (no materiale) — riferimento orizzontale
if a1_blind is not None:
    ax.axhline(a1_blind, ls=":", color="#888", lw=1.6)
    ax.annotate(f"cieco (no materiale) {a1_blind:.3f}", (0.02, a1_blind),
                textcoords="offset points", xytext=(0, 5), fontsize=8.5, color="#666")

# freccia "crollo" su A1
if a1_clean is not None and a1_noisy is not None:
    ax.annotate(f"crollo {a1_noisy-a1_clean:+.3f}", (1, (a1_clean + a1_noisy) / 2),
                textcoords="offset points", xytext=(12, 0), fontsize=9.5,
                color="#d62728", fontweight="bold")

ax.set_xticks(X); ax.set_xticklabels(["materiale\nPULITO", "materiale\nINCERTO"], fontsize=11)
ax.set_ylabel("AUROC (LOMO — materiale mai visto)", fontsize=11)
ax.set_xlim(-0.25, 1.45); ax.set_ylim(0.55, 0.86)
ax.set_title("Materiale INCERTO (full-net, 3 seed): l'embedding NON regge meglio\nV4 ≈ Vraw ≈ alberi, tutti scendono ~al cieco → il denoising non aiuta",
             fontsize=12.5, fontweight="bold")
ax.grid(alpha=0.25); ax.legend(loc="lower left", fontsize=9.5, framealpha=0.95)
ax.text(0.5, 0.012, "LOMO = leave-one-(real)-material-out · 19 reali · synth train-only · metrica AUROC (su bacc l'effetto e' minore).  "
        "Punti V4 = run B (incerto) + 30h (pulito), in arrivo.",
        transform=ax.transAxes, ha="center", fontsize=7.6, color="#555")

fig.tight_layout()
p = os.path.join(OUT, "confronto_incertezza.png")
fig.savefig(p, dpi=160, bbox_inches="tight"); plt.close(fig)
print("wrote:", p)
