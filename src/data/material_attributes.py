"""Per-material physical attributes for the MULTI-ATTRIBUTE material vector.

Density and static friction come from the real ShapeNetSem table
(`densities.csv`). Restitution and hardness are literature / engineering priors
(refined with citations in docs/CAMBIO_APPROCCIO_MATERIALE.md) added so the
material is described by K=4 attributes instead of 2 — giving the density-aware
EMBEDDING (V2/V3/V4) structure that two raw scalars cannot represent without
interaction terms.

EXTRA_ATTRS[material] = (restitution_e, hardness_norm)
  restitution_e : coefficient of restitution vs a hard surface, 0..1 (bouncy)
  hardness_norm : 0 (very soft, e.g. fur/fabric) .. 1 (very hard, e.g. granite)

NOTE: these are representative priors, NOT per-object measurements. They are used
only to give the embedding a richer descriptor; the scientific claim is the
physics-vs-identity generalization gap, not the exact attribute values.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

# Values from a literature-research pass (citations below). Restitution e is the
# coefficient of restitution vs a hard surface; hardness_norm is Young's modulus E
# normalized on a LOG10 scale over this material set (E in [0.003, 200] GPa ->
# norm in [0, 1]): norm = (log10(E) - log10(0.003)) / (log10(200) - log10(0.003)).
# Young's modulus is the only stiffness axis populatable for ALL 19 materials
# (Mohs undefined for soft fibres, Shore undefined for rigid minerals); plotted on
# a log axis as in Ashby material-property charts.
#
# Sources (see docs/CAMBIO_APPROCCIO_MATERIALE.md for the full list):
#   - Restitution (measured): The Physics Factbook drop tests (steel 0.597, wood
#     0.603, hard plastic 0.688, rubber 0.828, glass marble 0.658); ISO 10545-5
#     glazed tile 0.85-0.88; apple-on-steel 0.2-0.6 (Li 2023); rockfall Rn for
#     granite/stone/concrete (RocScience). Soft fibrous materials (paper, fabric,
#     carpet, foliage, fur, cardboard, leather, wallpaper) are engineering
#     estimates (e~0.1-0.3) anchored to damping/skin data.
#   - Young's modulus (GPa, handbook): steel 200, glass/ceramic 70, granite/stone
#     55, concrete 25, brick 14, wood 11, paper 4, plastic/wallpaper 3, cardboard
#     1.5, fur 0.5, leather 0.1, rubber 0.05, foliage 0.01, carpet/fabric 0.005,
#     food(apple) 0.003.  (Xometry / Matmake / Engineering Toolbox.)
# Assumptions: Food=firm fruit(apple); Wallpaper=paper/vinyl facing; Ceramic=
# household porcelain (~70 GPa, not technical alumina); Stone=generic rock (~55).
EXTRA_ATTRS = {
    # material:    (restitution_e, hardness_norm[log10 E])
    "Metal":     (0.60, 1.000),
    "Ceramic":   (0.86, 0.905),
    "Glass":     (0.85, 0.905),
    "Granite":   (0.45, 0.884),
    "Stone":     (0.40, 0.884),
    "Concrete":  (0.45, 0.813),
    "Brick":     (0.35, 0.761),
    "Wood":      (0.55, 0.739),
    "Paper":     (0.15, 0.648),
    "Plastic":   (0.68, 0.622),
    "Wallpaper": (0.15, 0.622),
    "Cardboard": (0.15, 0.559),
    "Fur":       (0.20, 0.461),
    "Leather":   (0.30, 0.316),
    "Rubber":    (0.85, 0.253),
    "Foliage":   (0.15, 0.108),
    "Carpet":    (0.15, 0.046),
    "Fabric":    (0.15, 0.046),
    "Food":      (0.40, 0.000),
}

# Young's modulus in GPa (kept for documentation / reproducibility of hardness_norm).
HARDNESS_E_GPA = {
    "Metal": 200, "Ceramic": 70, "Glass": 70, "Granite": 55, "Stone": 55,
    "Concrete": 25, "Brick": 14, "Wood": 11, "Paper": 4, "Plastic": 3,
    "Wallpaper": 3, "Cardboard": 1.5, "Fur": 0.5, "Leather": 0.1, "Rubber": 0.05,
    "Foliage": 0.01, "Carpet": 0.005, "Fabric": 0.005, "Food": 0.003,
}

_DEFAULT_DENS = ("dataset/ShapeNetSem_dato/ShapeNetSem-backup/densities.csv")


def build_physics_table(materials, densities_csv=_DEFAULT_DENS, repo_root=None):
    """Assemble the (M, 4) RAW physics table + its z-scored version.

    Columns: [rho (kg/m^3), mu, restitution e, hardness_norm].

    Returns dict with:
      materials : list[str] (length M, the requested order)
      raw       : (M, 4) float — RAW physical values (for the analytic label)
      z         : (M, 4) float — column z-scored (for model inputs / embeddings)
      cols      : ["rho","mu","e","H"]
      by_name   : {material: (rho, mu, e, H)}
    """
    if repo_root is None:
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    path = densities_csv if os.path.isabs(densities_csv) else os.path.join(repo_root, densities_csv)
    dens = pd.read_csv(path)
    rho_g = {r.Material: float(r.Density) for r in dens.itertuples()}        # g/cm^3
    mu_d = {r.Material: float(r.StaticFrictionCoeff) for r in dens.itertuples()}

    rows, kept = [], []
    for m in materials:
        if m not in rho_g or m not in EXTRA_ATTRS:
            continue  # skip materials we cannot fully describe (e.g. "Unknown")
        e, H = EXTRA_ATTRS[m]
        rows.append([rho_g[m] * 1000.0, mu_d[m], e, H])   # g/cm^3 -> kg/m^3
        kept.append(m)
    raw = np.asarray(rows, float)
    mean = raw.mean(axis=0)
    std = raw.std(axis=0)
    std[std == 0] = 1.0
    z = (raw - mean) / std
    return {
        "materials": kept,
        "raw": raw,
        "z": z,
        "cols": ["rho", "mu", "e", "H"],
        "by_name": {m: tuple(raw[i]) for i, m in enumerate(kept)},
    }


def describable_materials():
    """Materials for which we have BOTH density/friction and extra attrs."""
    return [m for m in EXTRA_ATTRS]
