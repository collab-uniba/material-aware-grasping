"""Structural data-cleaning + traceable report for a RE-SIMULATED grasp dataset.

Adapts the canonical methodology (docs/07 + src/data/cleaning.py) to the re-sim
structure (label = grasps x materials matrix; geometry already extracted; material
applied counterfactually). See docs/DATA_CLEANING_RESIM.md for the reasoning.

PRINCIPLE (from doc 07): only STRUCTURAL, label-free cleaning + REPORTS here; the
LEARNED transforms (scaler/winsor/imputer/material-z) stay per-fold in the eval
(run_laneB/run_candidateC) so there is no leakage. We FLAG real rows, we do not
drop them (decisive-subset metric handles non-decisive grasps).

Usage:
  python -m src.data.clean_resim --data cache/resim_v2_mjx_ext
  python -m src.data.clean_resim --data cache/resim_v2_mjx_full   # dry-run on the 1M
"""
from __future__ import annotations
import os, sys, json, argparse
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import pandas as pd

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
from src.data import cleaning  # noqa: E402  reuse drop_constant_columns

GEOM = ["antipodal_min", "antipodal_left", "antipodal_right", "grasp_width_mesh",
        "width_slack", "normal_disagreement", "moment_arm", "logV"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="cache/resim_v2_mjx_full")
    ap.add_argument("--extreme", type=float, default=0.05, help="material flagged if hold<extreme or >1-extreme")
    args = ap.parse_args(argv)
    D = os.path.join(_REPO, args.data)
    base = pd.read_csv(os.path.join(D, "base_grasps_sim.csv"))
    Lab = np.load(os.path.join(D, "sim_labels.npy"))
    meta = json.load(open(os.path.join(D, "physics_table.json")))
    mats = meta["materials"]; M = len(mats)
    rep = {"data": args.data, "n_grasps_in": int(len(base)), "n_materials": M, "steps": {}}
    print("=" * 64); print(f"CLEAN-RESIM  {args.data}"); print("=" * 64)

    # ---- STEP 1: integrity (label-free) ----
    s1 = {}
    s1["base_rows==label_rows"] = bool(len(base) == Lab.shape[0])
    s1["label_cols==materials"] = bool(Lab.shape[1] == M)
    s1["label_binary"] = bool(set(np.unique(Lab)).issubset({0, 1}))
    s1["label_nan"] = int(np.isnan(Lab).sum()) if Lab.dtype.kind == "f" else 0
    s1["nan_in_GEOM_V"] = {c: int(base[c].isna().sum()) for c in GEOM + ["V"] if c in base and base[c].isna().any()}
    s1["V_gt_0"] = bool((base["V"] > 0).all())
    s1["dup_mesh_graspidx"] = int(base.duplicated(subset=["mesh_hash", "grasp_index"]).sum())
    s1["has_group_key"] = "group_key" in base.columns
    rep["steps"]["1_integrity"] = s1
    ok = s1["base_rows==label_rows"] and s1["label_binary"] and not s1["nan_in_GEOM_V"] and s1["V_gt_0"] and s1["dup_mesh_graspidx"] == 0
    print(f"\n[1] INTEGRITY: align={s1['base_rows==label_rows']} binary={s1['label_binary']} "
          f"NaN(GEOM/V)={s1['nan_in_GEOM_V'] or 0} V>0={s1['V_gt_0']} dup={s1['dup_mesh_graspidx']} "
          f"group_key={s1['has_group_key']}  -> {'OK' if ok else 'FIX NEEDED'}")

    # ---- STEP 2: drop constant geometry columns (reuse cleaning.py) ----
    geom_present = [c for c in GEOM if c in base.columns]
    gdf = base[geom_present].copy()
    _, rdrop = cleaning.drop_constant_columns(gdf)
    rep["steps"]["2_drop_constant"] = {"dropped": list(rdrop.dropped_columns)}
    # near-constant (very low variance) warning
    nzv = [c for c in geom_present if base[c].std() < 1e-9 * (abs(base[c].mean()) + 1e-9) and c not in rdrop.dropped_columns]
    print(f"[2] DROP-CONSTANT: dropped {list(rdrop.dropped_columns) or 'none'}  | near-zero-var: {nzv or 'none'}")

    # ---- STEP 3: structural label flags (from the matrix) ----
    rowmin, rowmax = Lab.min(1), Lab.max(1)
    always_fail = (rowmax == 0); always_hold = (rowmin == 1)
    decisive = (rowmin == 0) & (rowmax == 1)
    s3 = {"always_fail_frac": float(always_fail.mean()), "always_hold_frac": float(always_hold.mean()),
          "decisive_frac": float(decisive.mean()), "n_decisive": int(decisive.sum())}
    rep["steps"]["3_structural_label"] = s3
    print(f"[3] LABEL STRUCTURE: always-fail={s3['always_fail_frac']:.3f} always-hold={s3['always_hold_frac']:.3f} "
          f"decisive={s3['decisive_frac']:.3f} (n={s3['n_decisive']:,})  [non-decisive = no material signal]")

    # ---- STEP 4: degenerate objects (per-object decisive fraction / hold) ----
    base = base.copy()
    base["_decisive"] = decisive; base["_hold_mean"] = Lab.mean(1)
    obj = base.groupby("mesh_hash").agg(n=("_decisive", "size"), dec=("_decisive", "mean"), hold=("_hold_mean", "mean"))
    deg_nodec = obj[obj["dec"] == 0]            # objects with NO decisive grasp -> no cross-material signal
    deg_ungras = obj[obj["hold"] < 0.01]        # ~ungraspable under any material
    s4 = {"n_objects": int(len(obj)), "objects_no_decisive": int(len(deg_nodec)),
          "objects_ungraspable(hold<1%)": int(len(deg_ungras)),
          "per_object_decisive_frac": {"min": float(obj["dec"].min()), "median": float(obj["dec"].median()), "max": float(obj["dec"].max())}}
    rep["steps"]["4_degenerate_objects"] = s4
    print(f"[4] OBJECTS: {len(obj)} | no-decisive={len(deg_nodec)} | ungraspable(hold<1%)={len(deg_ungras)} | "
          f"decisive/obj med={obj['dec'].median():.2f}  (FLAG, not drop)")

    # ---- STEP 5: per-material class balance (the 40) ----
    hold_m = Lab.mean(0)
    extreme = [(mats[i], float(hold_m[i])) for i in range(M) if hold_m[i] < args.extreme or hold_m[i] > 1 - args.extreme]
    s5 = {"hold_rate_per_material": {mats[i]: float(hold_m[i]) for i in range(M)},
          "spread": float(hold_m.max() - hold_m.min()),
          "extreme_materials(<%.2f or >%.2f)" % (args.extreme, 1 - args.extreme): extreme,
          "n_real": meta.get("n_real"), "n_synth": meta.get("n_synth")}
    rep["steps"]["5_material_balance"] = s5
    print(f"[5] MATERIAL BALANCE: hold-rate spread={s5['spread']:.3f} | "
          f"estremi (<{args.extreme} o >{1-args.extreme}): {[m for m,_ in extreme] or 'none'} "
          f"-> usare balanced-acc/decisive-subset, non accuracy nuda")

    # ---- STEP 6: near-duplicate object check (light; matters only for k-fold) ----
    # crude fingerprint on (volume, geom means) — full mesh near-dup is inherited upstream (group_key)
    fp = base.groupby("mesh_hash")["V"].first().round(9)
    ndup = int(fp.duplicated(keep=False).sum())
    s6 = {"objects_sharing_identical_V": ndup,
          "note": "LOMO non richiede near-dup grouping (stessi oggetti in train+test); rileva solo per il k-fold per-oggetto. group_key=mesh_hash presente."}
    rep["steps"]["6_near_duplicate"] = s6
    print(f"[6] NEAR-DUP (per k-fold): oggetti con V identico={ndup}  (per LOMO irrilevante; group_key={s1['has_group_key']})")

    # ---- write report + flagged manifest ----
    outrep = os.path.join(D, "cleaning_report.json")
    json.dump(rep, open(outrep, "w"), indent=2)
    flagcols = base[["mesh_hash", "grasp_index"]].copy()
    flagcols["always_fail"] = always_fail; flagcols["always_hold"] = always_hold; flagcols["decisive"] = decisive
    flagcols.to_csv(os.path.join(D, "grasp_flags.csv"), index=False)
    print(f"\n[clean] wrote {outrep} + grasp_flags.csv")
    print(f"[clean] VERDICT: {'PASS (ready for run_laneB)' if ok else 'integrity FIX needed before training'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
