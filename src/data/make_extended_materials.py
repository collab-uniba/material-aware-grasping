"""Generate an EXTENDED material table (~40 materials) for a denser cross-material
benchmark, by sampling physically-plausible materials in the (rho, mu, e, H) space.

Why: LOMO cross-material generalization is bottlenecked by having only 19 named
materials. Since WE re-simulate, a "material" is just a parameter tuple, so we can
densify the property space. The 19 REAL materials (from densities.csv + literature
restitution/hardness) are kept and flagged; the synthetic ones are CONVEX BLENDS of
two real materials + small jitter, clipped to the real physical ranges -> they lie
ON the realistic material manifold ("intermediate materials between known ones"),
not arbitrary unphysical combos. Labels remain the sim physics (non-circular).

Output: cache/counterfactual/materials_extended.json with materials, cols, raw
(N,4), z (N,4), is_real flags. The MJX build consumes this instead of the 19-row
table -> records = grasps x N materials.

Honest framing for the report: "cross-material generalization is evaluated over a
continuum of physically-plausible materials (real + interpolated); LOMO holds out
real named materials, trained on the rest of the continuum."
"""
from __future__ import annotations
import os, sys, json
import numpy as np

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
from src.data.material_attributes import build_physics_table, describable_materials  # noqa: E402

N_SYNTH = 21          # 19 real + 21 synth = 40
SEED = 0


def main(argv=None):
    out = os.path.join(_REPO, "cache/counterfactual/materials_extended.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    P = build_physics_table(describable_materials())
    real_names, real_raw = P["materials"], P["raw"]          # (19,4) rho,mu,e,H
    Mr = len(real_names)
    lo, hi = real_raw.min(0), real_raw.max(0)                # physical ranges (per attr)
    rng = np.random.default_rng(SEED)

    names = list(real_names)
    raw = [real_raw[i].tolist() for i in range(Mr)]
    is_real = [True] * Mr
    for k in range(N_SYNTH):
        i, j = rng.choice(Mr, size=2, replace=False)
        w = rng.uniform(0.2, 0.8)
        blend = w * real_raw[i] + (1 - w) * real_raw[j]
        jitter = rng.normal(0, 0.06, size=4) * (hi - lo)     # 6% of range per attr
        m = np.clip(blend + jitter, lo, hi)
        names.append(f"synth_{k:02d}")
        raw.append(m.tolist())
        is_real.append(False)

    raw = np.asarray(raw, float)
    z = (raw - raw.mean(0)) / np.where(raw.std(0) == 0, 1, raw.std(0))
    meta = {"materials": names, "cols": ["rho", "mu", "e", "H"],
            "raw": raw.tolist(), "z": z.tolist(), "is_real": is_real,
            "n_real": Mr, "n_synth": N_SYNTH, "seed": SEED,
            "ranges": {"rho": [float(lo[0]), float(hi[0])], "mu": [float(lo[1]), float(hi[1])],
                       "e": [float(lo[2]), float(hi[2])], "H": [float(lo[3]), float(hi[3])]}}
    json.dump(meta, open(out, "w"), indent=2)

    print(f"[ext] wrote {out}: {len(names)} materials ({Mr} real + {N_SYNTH} synth)")
    print(f"[ext] ranges rho[{lo[0]:.0f},{hi[0]:.0f}] mu[{lo[1]:.2f},{hi[1]:.2f}] "
          f"e[{lo[2]:.2f},{hi[2]:.2f}] H[{lo[3]:.2f},{hi[3]:.2f}]")
    # coverage sanity: synth should fill gaps, not duplicate reals
    from scipy.spatial.distance import cdist
    zr = z[:Mr]; zs = z[Mr:]
    dmin = cdist(zs, zr).min(1)
    print(f"[ext] synth->nearest-real z-dist: min={dmin.min():.2f} med={np.median(dmin):.2f} max={dmin.max():.2f} "
          f"(should be >0: not duplicates, not too far: plausible)")
    print(f"[ext] sample synth: " + ", ".join(
        f"{names[Mr+k]}(ρ{raw[Mr+k,0]:.0f},μ{raw[Mr+k,1]:.2f},e{raw[Mr+k,2]:.2f},H{raw[Mr+k,3]:.2f})" for k in range(4)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
