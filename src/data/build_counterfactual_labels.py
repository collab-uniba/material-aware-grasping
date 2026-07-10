"""Build the COUNTERFACTUAL material-causal grasp-hold dataset (Candidate C).

Produces, from the contact cache + per-object volume + the multi-attribute
material table:
  * cache/counterfactual/base_grasps.csv  — one row per VALID 2-contact grasp:
        geometry features + volume + group_key + acronym label. The
        counterfactual expansion (one row per grasp x material) is done in-memory
        by the driver (run_candidateC.py) — we do NOT materialize ~13M rows.
  * cache/counterfactual/physics_table.json — the (M,4) material physics table
        (rho, mu, restitution, hardness) raw + z-scored, with the material order.

Also runs the GO/NO-GO it is cheap to compute here:
  * decisive fraction (grasps whose hold label flips under a material swap),
  * per-attribute influence (how often each of rho/mu/e/H changes the label),
  * a LogReg LOMO gap (blind vs identity vs physics-2attr vs physics-4attr) on a
    subsample, to confirm the +gap holds at scale AND that 4 attributes are >= 2.

Usage:
  python -m src.data.build_counterfactual_labels --fg 70
  python -m src.data.build_counterfactual_labels --fg 70 --probe-grasps 40000
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from src.data.grasp_physics import hold_label, DEFAULTS  # noqa: E402
from src.data.material_attributes import build_physics_table, describable_materials  # noqa: E402

GEOM_COLS = ["antipodal_min", "antipodal_left", "antipodal_right", "grasp_width_mesh",
             "width_slack", "normal_disagreement", "moment_arm", "n_contacts"]


def _load_volume_map(repo, path="cache/counterfactual/mesh_volume.csv"):
    vm = pd.read_csv(os.path.join(repo, path))
    vm = vm[vm["volume"] > 0].copy()
    vm["key"] = vm["mesh_hash"].astype(str) + "@" + vm["scale"].round(6).astype(str)
    return dict(zip(vm["key"], vm["volume"]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="cache/contact_full/grasp_contact_full.csv")
    ap.add_argument("--out", default="cache/counterfactual")
    ap.add_argument("--fg", type=float, default=DEFAULTS["F_g"])
    ap.add_argument("--alpha", type=float, default=DEFAULTS["alpha"])
    ap.add_argument("--beta", type=float, default=DEFAULTS["beta"])
    ap.add_argument("--probe-grasps", type=int, default=40000,
                    help="subsample size for the LogReg go/no-go probe (0 = skip)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    repo = _REPO
    out = os.path.join(repo, args.out)
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # --- load + filter the contact cache ----------------------------------
    df = pd.read_csv(os.path.join(repo, args.data))
    df = df[(df["contact_found"] == True) & (df["n_contacts"] == 2)].copy()  # noqa: E712
    df = df.dropna(subset=GEOM_COLS)
    df = df[df["antipodal_min"] > 0].reset_index(drop=True)

    # --- join per-object volume -------------------------------------------
    volmap = _load_volume_map(repo)
    key = df["mesh_hash"].astype(str) + "@" + df["scale"].round(6).astype(str)
    df["V"] = key.map(volmap)
    n_before = len(df)
    df = df[df["V"].notna() & (df["V"] > 0)].reset_index(drop=True)
    print(f"[build] valid 2-contact grasps: {n_before:,} -> with volume: {len(df):,} "
          f"({df['mesh_hash'].nunique()} objects)")

    # --- multi-attribute material physics table ---------------------------
    materials = describable_materials()
    P = build_physics_table(materials)
    materials = P["materials"]
    raw = P["raw"]            # (M,4) rho[kg/m3], mu, e, H
    M = len(materials)
    rho, mu, e, H = raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3]
    print(f"[build] materials (M={M}): {materials}")
    print(f"[build] rho range {rho.min():.0f}-{rho.max():.0f} kg/m3 ({rho.max()/rho.min():.1f}x), "
          f"mu {mu.min():.2f}-{mu.max():.2f}, e {e.min():.2f}-{e.max():.2f}, H {H.min():.2f}-{H.max():.2f}")

    # --- counterfactual label matrix (n, M) -------------------------------
    g = {c: df[c].to_numpy(float)[:, None] for c in ["antipodal_min", "moment_arm", "grasp_width_mesh"]}
    Vc = df["V"].to_numpy(float)[:, None]
    rr, mm, ee, hh = rho[None, :], mu[None, :], e[None, :], H[None, :]
    lab = hold_label(g["antipodal_min"], Vc, g["moment_arm"], g["grasp_width_mesh"],
                     rr, mm, ee, hh, F_g=args.fg, alpha=args.alpha, beta=args.beta).astype(int)
    pos = lab.mean()
    decisive = (lab.min(1) == 0) & (lab.max(1) == 1)
    print(f"\n[label] F_g={args.fg}N alpha={args.alpha} beta={args.beta}  "
          f"pos-rate={pos:.3f}  decisive-fraction={decisive.mean():.3f} (n_dec={int(decisive.sum()):,})")

    # --- per-attribute influence: replace one attr by its mean, count flips
    def ablate(attr_idx):
        a = raw.copy(); a[:, attr_idx] = raw[:, attr_idx].mean()
        l2 = hold_label(g["antipodal_min"], Vc, g["moment_arm"], g["grasp_width_mesh"],
                        a[:, 0][None, :], a[:, 1][None, :], a[:, 2][None, :], a[:, 3][None, :],
                        F_g=args.fg, alpha=args.alpha, beta=args.beta).astype(int)
        return float((l2 != lab).mean())
    infl = {c: ablate(i) for i, c in enumerate(["rho", "mu", "e", "H"])}
    print(f"[label] per-attribute influence (fraction of cells flipped when attr held constant): {infl}")

    # --- write artifacts --------------------------------------------------
    base = df[["mesh_hash", "scale", "category"] + GEOM_COLS].copy()
    base["V"] = df["V"]; base["logV"] = np.log(df["V"])
    base["acronym_label"] = df["label"] if "label" in df else df.get("acronym_label")
    base["group_key"] = df["mesh_hash"]
    base.to_csv(os.path.join(out, "base_grasps.csv"), index=False)
    meta = {"materials": materials, "cols": P["cols"], "raw": raw.tolist(), "z": P["z"].tolist(),
            "F_g": args.fg, "alpha": args.alpha, "beta": args.beta,
            "pos_rate": float(pos), "decisive_fraction": float(decisive.mean()),
            "attribute_influence": infl, "n_grasps": int(len(df))}
    with open(os.path.join(out, "physics_table.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[build] wrote {out}/base_grasps.csv ({len(base):,} rows) + physics_table.json")

    # --- GO/NO-GO LogReg probe (subsample) --------------------------------
    if args.probe_grasps and args.probe_grasps > 0:
        _probe(df, lab, decisive, raw, materials, args.probe_grasps, rng)
    return 0


def _probe(df, lab, decisive, raw, materials, n_probe, rng):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    M = len(materials)
    n = len(df)
    sel = rng.choice(n, size=min(n_probe, n), replace=False)
    amin = df["antipodal_min"].to_numpy(float)[sel]
    logV = np.log(df["V"].to_numpy(float))[sel]
    extra = df[["grasp_width_mesh", "width_slack", "normal_disagreement", "moment_arm"]].to_numpy(float)[sel]
    L = lab[sel]                                  # (ns, M)
    dec = (L.min(1) == 0) & (L.max(1) == 1)
    z = (raw - raw.mean(0)) / np.where(raw.std(0) == 0, 1, raw.std(0))  # (M,4) z
    ns = len(sel)
    rows_g = np.repeat(np.arange(ns), M)
    rows_m = np.tile(np.arange(M), ns)
    y = L.reshape(-1)
    geom = np.column_stack([amin[rows_g], logV[rows_g], extra[rows_g]])

    def feat(kind):
        if kind == "blind":
            return geom
        if kind == "identity":
            oh = np.zeros((len(rows_m), M)); oh[np.arange(len(rows_m)), rows_m] = 1
            return np.column_stack([geom, oh])
        if kind == "phys2":
            return np.column_stack([geom, z[rows_m][:, :2]])
        if kind == "phys4":
            return np.column_stack([geom, z[rows_m]])

    print(f"\n[probe] LogReg LOMO on {ns:,} grasps x {M} materials (decisive metric)")
    accs = {k: [] for k in ["blind", "identity", "phys2", "phys4"]}
    for mi, mt in enumerate(materials):
        test = (rows_m == mi) & dec[rows_g]
        train = rows_m != mi
        if test.sum() < 20 or len(np.unique(y[train])) < 2:
            continue
        for k in accs:
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
            clf.fit(feat(k)[train], y[train])
            accs[k].append(clf.score(feat(k)[test], y[test]))
    mean = {k: float(np.mean(v)) if v else float("nan") for k, v in accs.items()}
    print(f"  blind={mean['blind']:.3f}  identity={mean['identity']:.3f}  "
          f"phys2={mean['phys2']:.3f}  phys4={mean['phys4']:.3f}")
    print(f"  GAP phys4-identity = {mean['phys4']-mean['identity']:+.3f}   "
          f"phys4-phys2 = {mean['phys4']-mean['phys2']:+.3f}")
    verdict = "GO" if (mean['phys4'] - mean['identity']) > 0.03 else "WEAK"
    print(f"  -> {verdict} (need phys-identity > +0.03)")


if __name__ == "__main__":
    raise SystemExit(main())
