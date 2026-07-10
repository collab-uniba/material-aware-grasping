"""A1 experiment driver: tabular grasp-success classifier + sanity oracles.

Owner: Antonio Bottalico ("modelli foundation", src/models/foundation/*).
This is the RUNNABLE entry point that turns the written A1 module
(``src/models/foundation/tabular.py``) into the rung-3 deliverable of the
roadmap: train A1 over the FROZEN GroupKFold folds, score it through the shared
``compute_metrics`` contract, and show it BEATS the sanity oracles.

What it does
------------
1. Loads the frozen data contract from a dataprep dir (default
   ``data/processed/dataprep_full``, the real 1.76M build; the split contract is
   the ``fold`` column in manifest_folds.csv, mirrored in ``data/splits/folds.csv``):
       manifest_folds.csv  -> label, fold, group_key, category, argmax_material,
                              rho_bar, mu_bar  (the Antonio<->Michele contract)
       grasp_features.csv  -> per-grasp POSE + CONTACT features
       shape_features.csv  -> per-mesh SHAPE features (binvox descriptors)
   and joins them into one flat frame on (mesh_hash, scale, grasp_index) / mesh_hash.

2. Runs leave-one-fold-out CV over the *precomputed* ``fold`` column (the frozen
   StratifiedGroupKFold split -> identical folds for A1/A2/A3, apple-to-apple).
   Preprocessing is the shared leakage-safe ColumnTransformer from
   ``src/eval/cv.build_preprocess_pipeline`` (impute + missingness indicator +
   one-hot), FIT ON TRAIN FOLDS ONLY. Scoring goes through
   ``src/eval/metrics.compute_metrics`` so A1's numbers match every other table.

3. Evaluates the SANITY ORACLES on the same folds (roadmap task 3.2 / rung-3 DoD):
       majority    : predict the train-fold prior (constant) -> the no-skill floor.
       shape_only  : a real model using ONLY object shape features.
       pose_blind  : a real model using everything EXCEPT the grasp pose geometry
                     (keeps shape + material + contact) -> isolates pose value.
   Plus an explicitly-labelled LEAKAGE PROBE (object_rate): predict each test
   object's own success rate. It CHEATS (peeks at the held-out object) and is a
   ceiling/diagnostic, NOT a fair baseline -- it exists to surface residual
   group leakage (risk R4): A1 trained without object identity should not be able
   to match it.

4. Writes outputs/<run>/results.json + summary.txt and prints a comparison table
   with a PASS/FAIL verdict for the rung-3 criterion (A1 beats every fair oracle).

Honest framing (do not contradict): ACRONYM labels were simulated with CONSTANT
density (150) and friction (1.0); the real (rho, mu) never influenced any label.
A1 is the safe CPU baseline; "material helps" is Michele's separate question.

Usage
-----
    python -m src.experiments.run_a1_tabular                      # sample, xgb+rf
    python -m src.experiments.run_a1_tabular --dataprep data/processed/dataprep_full \
        --models xgboost lightgbm rf --seeds 0 1 2
    python -m src.experiments.run_a1_tabular --max-rows 5000 --folds 3   # quick
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

# --- Make `import src.*` work whether run as a module or a bare script. ------ #
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# Thread count is controlled PER-ESTIMATOR via n_jobs (adaptive logic in main /
# --n-jobs), NOT a global OMP cap. On SMALL data n_jobs=-1 oversubscribes this
# MIG/container host (a 4k-row fit took 70s vs ~1s capped), but the FULL 1.58M-row
# fits are MUCH faster using all the host cores (this box has more than `nproc`
# reports). So we pick the thread count by data size at runtime.

import numpy as np
import pandas as pd
import warnings

# Cosmetic: lightgbm warns when predicting on the ColumnTransformer's (nameless)
# array output after being fit with feature names. Harmless; silence for a clean log.
warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")

from src.eval.cv import build_preprocess_pipeline
from src.eval.metrics import (
    compute_metrics, corrected_resampled_ttest, paired_wilcoxon,
)

try:
    from sklearn.pipeline import Pipeline
except Exception as exc:  # pragma: no cover - sklearn is a hard dep of this runner
    raise SystemExit(
        f"scikit-learn is required to run A1 experiments ({exc}); install it in the venv."
    )


# --------------------------------------------------------------------------- #
# Column bookkeeping: which columns are keys / metadata (never features), and
# the PROVENANCE groups used to build the shape-only / pose-blind oracles.
# --------------------------------------------------------------------------- #
KEY_COLS = ("mesh_hash", "scale", "grasp_index")
# Columns that are the target, CV bookkeeping, provenance or target-derived
# metadata -- never fed to a model.
META_COLS = frozenset(
    {
        "label", "fold", "group_key", "source",
        "object_success_rate",          # target-derived (per-object mean label)
        "degenerate_object", "empty_binvox",
        # shape-file bookkeeping
        "binvox_source", "binvox_empty", "binvox_error", "grid_dim",
        # grasp-file bookkeeping (kept out of features)
        "contact_found", "contact_reason", "contact_error", "pose_error",
    }
)
CATEGORICAL_COLS = ("category", "argmax_material")
MATERIAL_NUMERIC = ("rho_bar", "mu_bar")

# Grasp-file columns that describe the GRASP POSE geometry (dropped by pose_blind).
POSE_COLS = frozenset(
    {
        "approach_x", "approach_y", "approach_z",
        "closing_x", "closing_y", "closing_z",
        "quat_w", "quat_x", "quat_y", "quat_z",
        "rot6d_0", "rot6d_1", "rot6d_2", "rot6d_3", "rot6d_4", "rot6d_5",
        "tx", "ty", "tz",
        "dist_origin", "dist_to_com",
        "approach_dot_to_com", "approach_dot_up",
        "gripper_width",
    }
)
# Grasp-file columns describing CONTACT quality (kept by pose_blind; they are not
# the raw pose vector, though they are grasp-specific).
CONTACT_COLS = frozenset(
    {
        "antipodal_left", "antipodal_min", "antipodal_right",
        "grasp_width_mesh", "moment_arm", "n_contacts",
        "normal_disagreement", "width_slack",
    }
)


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def load_joined_frame(
    dataprep_dir: str, *, max_rows: Optional[int] = None, seed: int = 0
) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """Join manifest + grasp + shape CSVs into one flat frame.

    Returns the frame and a dict of feature-column GROUPS:
    ``{"shape": [...], "pose": [...], "contact": [...], "material_num": [...],
       "categorical": [...]}`` (only columns actually present are listed).
    """
    man_path = os.path.join(dataprep_dir, "manifest_folds.csv")
    grasp_path = os.path.join(dataprep_dir, "grasp_features.csv")
    shape_path = os.path.join(dataprep_dir, "shape_features.csv")
    for p in (man_path, grasp_path, shape_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"missing dataprep artifact: {p}")

    manifest = pd.read_csv(man_path)
    grasp = pd.read_csv(grasp_path, low_memory=False)
    shape = pd.read_csv(shape_path)

    # Drop duplicate / bookkeeping columns from the side tables before merging so
    # we don't get label_x/label_y or stray binvox flags in the feature block.
    grasp = grasp.drop(columns=[c for c in ("label",) if c in grasp.columns])
    shape_drop = [
        c for c in ("scale", "binvox_source", "binvox_empty", "binvox_error",
                    "grid_dim")
        if c in shape.columns
    ]
    shape = shape.drop(columns=shape_drop)

    df = manifest.merge(grasp, on=list(KEY_COLS), how="inner")
    df = df.merge(shape, on="mesh_hash", how="left")

    if max_rows is not None and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=seed).reset_index(drop=True)

    # Identify feature columns by provenance, intersected with what's present.
    present = set(df.columns)
    shape_cols = sorted(
        present
        - set(KEY_COLS) - META_COLS - set(CATEGORICAL_COLS)
        - set(MATERIAL_NUMERIC) - POSE_COLS - CONTACT_COLS
        - set(manifest.columns) - set(grasp.columns)
    )
    # Fallback: anything from the shape table not already grouped.
    shape_from_table = [c for c in shape.columns if c != "mesh_hash" and c in present]
    shape_cols = sorted(set(shape_cols) | set(shape_from_table))

    groups = {
        "shape": shape_cols,
        "pose": sorted(c for c in POSE_COLS if c in present),
        "contact": sorted(c for c in CONTACT_COLS if c in present),
        "material_num": [c for c in MATERIAL_NUMERIC if c in present],
        "categorical": [c for c in CATEGORICAL_COLS if c in present],
    }

    # Coerce every NUMERIC feature column to float32 (blanks -> NaN, handled by
    # the imputer); leave categoricals as strings for the one-hot encoder.
    numeric_all = (
        groups["shape"] + groups["pose"] + groups["contact"] + groups["material_num"]
    )
    for c in numeric_all:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    for c in groups["categorical"]:
        df[c] = df[c].astype("string").fillna("UNK")

    return df, groups


# --------------------------------------------------------------------------- #
# Estimator factories (mirroring tabular.py; xgboost can use the GPU).
# --------------------------------------------------------------------------- #
def _has_cuda() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


# Cap worker threads: n_jobs=N_JOBS OVERSUBSCRIBES OpenMP on this MIG/container host
# (libgomp sees the host's physical core count, not the 16-core cgroup limit) ->
# a single 4k-row, 300-tree xgboost fit took 70s at n_jobs=N_JOBS vs ~1s at n_jobs=8.
# Diagnosed empirically; cap it.
N_JOBS = min(8, os.cpu_count() or 4)


def make_estimator(model: str, seed: int, device: str = "cpu"):
    m = model.lower()
    use_cuda = device == "cuda"
    if m in ("xgboost", "xgb"):
        from xgboost import XGBClassifier
        return XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            tree_method="hist", n_jobs=N_JOBS, eval_metric="logloss",
            random_state=seed, device=("cuda" if use_cuda else "cpu"),
        )
    if m in ("lightgbm", "lgbm", "lgb"):
        from lightgbm import LGBMClassifier
        return LGBMClassifier(
            n_estimators=400, num_leaves=31, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            n_jobs=N_JOBS, random_state=seed, verbose=-1,
        )
    if m in ("rf", "randomforest", "random_forest"):
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, n_jobs=N_JOBS,
            class_weight="balanced", random_state=seed,
        )
    raise ValueError(f"unknown model {model!r}; use xgboost | lightgbm | rf")


# Hyperparameter grids for the nested-CV (--cv nested) model-selection demo (Mod 2.1);
# kept modest so the inner search stays tractable on the sample.
NESTED_PARAM_GRID = {
    "xgboost": {"max_depth": [4, 6, 8], "learning_rate": [0.03, 0.05, 0.1]},
    "lightgbm": {"num_leaves": [15, 31, 63], "learning_rate": [0.03, 0.05, 0.1]},
    "rf": {"max_depth": [None, 12, 24], "min_samples_leaf": [1, 2, 5]},
}


# --------------------------------------------------------------------------- #
# Cross-validation over the FROZEN fold column.
# --------------------------------------------------------------------------- #
def _fold_ids(df: pd.DataFrame, max_folds: Optional[int]) -> List[int]:
    folds = sorted(int(f) for f in df["fold"].unique())
    if max_folds is not None:
        folds = folds[:max_folds]
    return folds


def run_model_cv(
    df: pd.DataFrame,
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    *,
    model: str,
    seed: int,
    max_folds: Optional[int] = None,
    device: str = "cpu",
    test_filter: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Leave-one-fold-out CV for a tree model; returns per-fold + aggregate metrics.

    test_filter: optional boolean mask; TEST rows must also satisfy it. The resim
    KFOLD uses it to evaluate on REAL materials only (synthetics stay train-only),
    per the common contract."""
    y = df["label"].astype(int).to_numpy()
    fold_col = df["fold"].astype(int).to_numpy()
    per_fold: List[Dict[str, float]] = []

    for f in _fold_ids(df, max_folds):
        tr = fold_col != f
        te = fold_col == f
        if test_filter is not None:
            te = te & test_filter
        if te.sum() == 0 or tr.sum() == 0:
            continue
        pre = build_preprocess_pipeline(
            list(numeric_cols), list(categorical_cols), model_kind="tree"
        )
        pipe = Pipeline([("pre", pre), ("clf", make_estimator(model, seed, device))])
        pipe.fit(df.loc[tr], y[tr])
        p = pipe.predict_proba(df.loc[te])[:, 1]
        yte = y[te]
        m = compute_metrics(yte, p)                            # POOLED se il manifest e' --all-rows
        m["fold"] = int(f)
        # subset DECISIVE del test fold (se la colonna c'e', cioe' manifest --all-rows)
        if "decisive" in df.columns:
            dmask = df["decisive"].to_numpy().astype(bool)[te]
            if dmask.any():
                for k, v in compute_metrics(yte[dmask], p[dmask]).items():
                    m["dec_" + k] = v
        per_fold.append(m)
        _dx = f"  dec_roc_auc={m['dec_roc_auc']:.3f}" if "dec_roc_auc" in m else ""
        print(f"    [{model}] fold {f} done  roc_auc={m['roc_auc']:.3f}{_dx}", flush=True)

    return {"per_fold": per_fold, "agg": _aggregate(per_fold)}


def run_nested_cv(
    df: pd.DataFrame,
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    *,
    model: str,
    seed: int,
    device: str = "cpu",
    outer: int = 10,
    inner: int = 5,
) -> Dict[str, object]:
    """Mod 2.1 NESTED group CV: an inner k-fold tunes hyperparameters on each
    outer-train set, the outer test fold is scored ONCE (no selection bias).
    Returns per-fold metrics + the params selected on each fold + aggregate.
    """
    from src.eval.cv import nested_group_cv
    y = df["label"].astype(int).to_numpy()
    groups = (df["group_key"] if "group_key" in df.columns else df["mesh_hash"]).to_numpy()
    pre = build_preprocess_pipeline(list(numeric_cols), list(categorical_cols),
                                    model_kind="tree")
    grid = NESTED_PARAM_GRID.get(model.lower())
    res = nested_group_cv(
        estimator_factory=lambda: make_estimator(model, seed, device),
        param_grid=grid, X=df, y=y, groups=groups, preprocess=pre,
        outer_splits=outer, inner_splits=inner, seed=seed, metric="roc_auc",
        verbose=True,
    )
    per_fold = [{**f["metrics"], "fold": f["fold"], "best_params": f["best_params"]}
                for f in res["per_fold"]]
    return {"per_fold": per_fold, "agg": _aggregate(per_fold),
            "best_params_per_fold": res["best_params_per_fold"], "param_grid": grid}


# --------------------------------------------------------------------------- #
# Oracles
# --------------------------------------------------------------------------- #
def run_majority_oracle(df: pd.DataFrame, max_folds: Optional[int],
                        test_filter: Optional[np.ndarray] = None) -> Dict[str, object]:
    """Predict the TRAIN-fold prior (a constant) for every test row -> no-skill floor."""
    y = df["label"].astype(int).to_numpy()
    fold_col = df["fold"].astype(int).to_numpy()
    per_fold: List[Dict[str, float]] = []
    for f in _fold_ids(df, max_folds):
        tr, te = fold_col != f, fold_col == f
        if test_filter is not None:
            te = te & test_filter
        if te.sum() == 0 or tr.sum() == 0:
            continue
        prior = float(y[tr].mean())
        p = np.full(int(te.sum()), prior, dtype=float)
        m = compute_metrics(y[te], p)
        m["fold"] = int(f)
        per_fold.append(m)
    return {"per_fold": per_fold, "agg": _aggregate(per_fold)}


def run_object_rate_probe(df: pd.DataFrame, max_folds: Optional[int]) -> Dict[str, object]:
    """LEAKAGE PROBE (cheats): predict each test object's own success rate.

    Uses object_success_rate (a per-object mean of the label computed over the
    whole object, which lives entirely inside one fold). This PEEKS at the
    held-out object and is therefore an oracle/ceiling, not a fair baseline. It
    exists only to surface residual group leakage (R4): A1 (which never sees
    object identity) should not be able to match it.
    """
    if "object_success_rate" not in df.columns:
        return {"per_fold": [], "agg": {}, "note": "object_success_rate absent"}
    y = df["label"].astype(int).to_numpy()
    fold_col = df["fold"].astype(int).to_numpy()
    rate = pd.to_numeric(df["object_success_rate"], errors="coerce").to_numpy()
    per_fold: List[Dict[str, float]] = []
    for f in _fold_ids(df, max_folds):
        te = fold_col == f
        if te.sum() == 0:
            continue
        p = np.clip(np.nan_to_num(rate[te], nan=float(y.mean())), 0.0, 1.0)
        m = compute_metrics(y[te], p)
        m["fold"] = int(f)
        per_fold.append(m)
    return {"per_fold": per_fold, "agg": _aggregate(per_fold)}


# --------------------------------------------------------------------------- #
# Aggregation + reporting
# --------------------------------------------------------------------------- #
_METRIC_KEYS = ("acc", "balanced_acc", "roc_auc", "pr_auc", "f1", "precision",
                "recall", "kappa", "ece", "brier")


def _aggregate(per_fold: List[Dict[str, float]]) -> Dict[str, float]:
    if not per_fold:
        return {}
    agg: Dict[str, float] = {}
    for k in _METRIC_KEYS:
        vals = np.array([d[k] for d in per_fold if k in d], dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size:
            agg[f"{k}_mean"] = float(vals.mean())
            agg[f"{k}_std"] = float(vals.std())
    agg["n_folds"] = len(per_fold)
    return agg


def _fmt(agg: Dict[str, float], key: str) -> str:
    if f"{key}_mean" not in agg:
        return "   n/a   "
    return f"{agg[f'{key}_mean']:.3f}±{agg[f'{key}_std']:.3f}"


def print_table(results: Dict[str, Dict[str, object]]) -> None:
    print("\n" + "=" * 104)
    print(f"{'model / oracle':28s} {'acc':^11s} {'roc_auc':^11s} "
          f"{'pr_auc':^11s} {'f1':^11s} {'ece':^11s} {'brier':^11s}")
    print("-" * 104)
    for name, res in results.items():
        agg = res.get("agg", {}) if isinstance(res, dict) else {}
        print(f"{name:28s} {_fmt(agg,'acc'):^11s} {_fmt(agg,'roc_auc'):^11s} "
              f"{_fmt(agg,'pr_auc'):^11s} {_fmt(agg,'f1'):^11s} "
              f"{_fmt(agg,'ece'):^11s} {_fmt(agg,'brier'):^11s}")
    print("=" * 104)


def rung3_verdict(results: Dict[str, Dict[str, object]], a1_key: str) -> Tuple[bool, str]:
    """A1 passes rung 3 if its mean ROC-AUC beats every FAIR oracle and > 0.5."""
    a1 = results.get(a1_key, {}).get("agg", {})
    a1_roc = a1.get("roc_auc_mean")
    if a1_roc is None:
        return False, "A1 produced no ROC-AUC."
    fair = ("majority", "shape_only", "pose_blind")
    lines = [f"A1 ({a1_key}) ROC-AUC = {a1_roc:.3f}"]
    ok = a1_roc > 0.5
    for o in fair:
        oa = results.get(o, {}).get("agg", {}).get("roc_auc_mean")
        if oa is None:
            continue
        beat = a1_roc > oa
        ok = ok and beat
        lines.append(f"  {'PASS' if beat else 'FAIL'}  vs {o:11s} ({oa:.3f})  "
                     f"-> +{a1_roc - oa:+.3f}")
    probe = results.get("object_rate(probe)", {}).get("agg", {}).get("roc_auc_mean")
    if probe is not None:
        lines.append(f"  [probe] object_rate leakage ceiling ROC-AUC = {probe:.3f} "
                     f"(A1 below this is EXPECTED; A1 matching it ⇒ leakage)")
    verdict = "RUNG 3 PASS ✅" if ok else "RUNG 3 FAIL ❌"
    return ok, verdict + "\n" + "\n".join(lines)


def print_significance(results, a1_key, comparators, n_folds, sig: float = 0.05):
    """Paired statistical comparison A1 vs each comparator (Mod 2.1 / Mod 2.2).

    Pairs the per-(seed, fold) ROC-AUC of A1 against each comparator and runs the
    **corrected resampled t-test** (the slide method for repeated CV) plus a
    paired **Wilcoxon** (the choice in docs/04_valutazione.md). Marks: ``v`` = A1
    significantly better, ``*`` = significantly worse, ``=`` = not significant.
    """
    rho = 1.0 / max(int(n_folds), 1)
    a1 = {(r["seed"], r["fold"]): r["roc_auc"] for r in results[a1_key]["per_fold"]}
    print("\n" + "=" * 104)
    print(f"SIGNIFICANCE — {a1_key} vs comparators "
          f"(paired per seed×fold on ROC-AUC, α={sig})")
    print("  corrected resampled t-test (Mod 2.1/2.2) + Wilcoxon · "
          "v = A1 sig. better, * = sig. worse, = n.s.")
    print("-" * 104)
    out: Dict[str, object] = {}
    for name in comparators:
        if name not in results or not results[name]["per_fold"]:
            continue
        b = {(r["seed"], r["fold"]): r["roc_auc"] for r in results[name]["per_fold"]}
        keys = sorted(set(a1) & set(b))
        if not keys:
            continue
        diffs = [a1[k] - b[k] for k in keys]
        tt = corrected_resampled_ttest(diffs, test_fraction=rho)
        wx = paired_wilcoxon([a1[k] for k in keys], [b[k] for k in keys])
        sig_t = np.isfinite(tt["p"]) and tt["p"] < sig
        mark = "=" if not sig_t else ("v" if tt["mean"] > 0 else "*")
        print(f"  {mark}  vs {name:18s}  Δroc={tt['mean']:+.3f}  "
              f"t={tt['t']:+.2f} p={tt['p']:.4g} (df={tt['df']})  "
              f"Wilcoxon p={wx['p']:.4g}  [J={tt['J']}]")
        out[name] = {"delta_roc": tt["mean"], "ttest": tt, "wilcoxon": wx, "mark": mark}
    print("=" * 104)
    return out


# --------------------------------------------------------------------------- #
# Nested-CV entry (Mod 2.1 model selection)
# --------------------------------------------------------------------------- #
def _run_nested(df, numeric_all, cat, args, dev_str, out_dir) -> int:
    outer = args.folds or int(df["fold"].nunique())
    print(f"\n[A1] NESTED CV (Mod 2.1 model selection): outer={outer}-fold × "
          f"inner={args.inner}-fold hyperparameter search; outer test fold scored ONCE.")
    results: Dict[str, Dict[str, object]] = {}
    for model in args.models:
        print(f"\n[A1] nested {model}  grid={NESTED_PARAM_GRID.get(model.lower())}", flush=True)
        r = run_nested_cv(df, numeric_all, cat, model=model, seed=args.seeds[0],
                          device=dev_str, outer=outer, inner=args.inner)
        results[f"A1[{model}]-nested"] = r
        a = r["agg"]
        print(f"  -> roc_auc={a.get('roc_auc_mean', float('nan')):.3f}"
              f"±{a.get('roc_auc_std', 0):.3f}  f1={a.get('f1_mean', float('nan')):.3f}  "
              f"acc={a.get('acc_mean', float('nan')):.3f}")
        print("  best params per outer fold (may differ — CV evaluates the LEARNING "
              "PROCESS, not one model; Mod 2.1 p.27):")
        for i, bp in enumerate(r["best_params_per_fold"]):
            print(f"    fold {i}: {bp}")
    payload = {"dataprep": args.dataprep, "cv": "nested", "inner": args.inner,
               "outer": outer, "models": args.models, "results": results}
    with open(os.path.join(out_dir, "results_nested.json"), "w") as fh:
        json.dump(payload, fh, indent=2, default=float)
    print(f"\n[A1] wrote {out_dir}/results_nested.json")
    return 0


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def load_resim_frame(pkg: str, *, max_rows: Optional[int] = None, seed: int = 0):
    """Load the RESIM long-form package into A1's (df, groups) shape.

    manifest_folds.csv is one row per (decisive grasp, material) with the 8 GEOM
    cols, material physics (rho,mu,e,H), label, and `fold_kfold` (the frozen
    10-fold shared with the exotic net). grasp_features.csv adds the 6-DoF pose.
    Material is fed as PHYSICS (rho,mu,e,H), NOT the material name (identity), so
    A1-material is the trees analogue of the exotic net's Vraw.
    """
    man = pd.read_csv(os.path.join(pkg, "manifest_folds.csv"))
    gpath = os.path.join(pkg, "grasp_features.csv")
    if os.path.exists(gpath):
        gf = pd.read_csv(gpath, low_memory=False)
        pose_present = [c for c in POSE_COLS if c in gf.columns]
        gf = gf[list(KEY_COLS) + pose_present].drop_duplicates(list(KEY_COLS))
        df = man.merge(gf, on=list(KEY_COLS), how="left")
    else:
        df = man
    if "fold_kfold" in df.columns and "fold" not in df.columns:
        df = df.rename(columns={"fold_kfold": "fold"})
    if max_rows is not None and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=seed).reset_index(drop=True)
    geom = sorted(c for c in CONTACT_COLS if c in df.columns) + (["logV"] if "logV" in df.columns else [])
    pose = sorted(c for c in POSE_COLS if c in df.columns)
    material = [c for c in ("rho", "mu", "e", "H") if c in df.columns]
    cats = ["category"] if "category" in df.columns else []
    for c in geom + pose + material:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    for c in cats:
        df[c] = df[c].astype("string").fillna("UNK")
    return df, {"geom": geom, "pose": pose, "material": material, "categorical": cats}


def _run_resim(args, dev_str: str) -> int:
    """Focused A1 path on the resim package: A1-material vs A1-blind vs majority,
    same frozen folds + decisive subset + balanced-acc/AUROC as the exotic net.

    Slide-compliance (Mod 2.1/2.2/4): full Mod-4 metrics per fold (via
    compute_metrics), corrected resampled t-test (Nadeau-Bengio) + paired
    Wilcoxon on the paired folds, and post-hoc calibration (reliability diagram +
    temperature scaling) on A1-material's pooled out-of-fold predictions.
    Declared deviations (1 seed / nested-on-sample / reduced oracle set) are
    recorded in the payload."""
    from src.eval.metrics import corrected_resampled_ttest, paired_wilcoxon
    t0 = time.time()
    out_dir = args.out or "outputs/a1_resim"
    os.makedirs(out_dir, exist_ok=True)
    print(f"[A1-resim] loading {args.resim_pkg} ...")
    df, grp = load_resim_frame(args.resim_pkg, max_rows=args.max_rows, seed=args.seeds[0])
    geom, pose, material, cats = grp["geom"], grp["pose"], grp["material"], grp["categorical"]
    print(f"[A1-resim] rows={len(df):,} objects={df['mesh_hash'].nunique():,} "
          f"folds={df['fold'].nunique()} pos_frac={df['label'].mean():.3f}")
    print(f"[A1-resim] geom={len(geom)} pose={len(pose)} material={material} cat={cats}")
    nj = args.n_jobs if args.n_jobs is not None else (-1 if len(df) > 200_000 else N_JOBS)
    globals()["N_JOBS"] = nj
    aware_num = geom + pose + material
    blind_num = geom + pose
    results: Dict[str, Dict[str, object]] = {}

    def _collect(name, per_fold, seed):
        for m in per_fold:
            m["seed"] = int(seed)
        results.setdefault(name, {"per_fold": []})["per_fold"].extend(per_fold)

    # KFOLD evaluated on REAL materials only (synth train-only) — common contract.
    real_arr = (df["is_real"].astype(str).str.lower().isin(["true", "1"]).to_numpy()
                if "is_real" in df.columns else None)
    if real_arr is not None:
        print(f"[A1-resim] KFOLD test restricted to {int(real_arr.sum()):,}/{len(df):,} "
              f"REAL-material rows (synth train-only)")
    for seed in args.seeds:
        for model in args.models:
            _collect(f"A1-material[{model}]",
                     run_model_cv(df, aware_num, cats, model=model, seed=seed,
                                  max_folds=args.folds, device=dev_str,
                                  test_filter=real_arr)["per_fold"], seed)
            _collect(f"A1-blind[{model}]",
                     run_model_cv(df, blind_num, cats, model=model, seed=seed,
                                  max_folds=args.folds, device=dev_str,
                                  test_filter=real_arr)["per_fold"], seed)
        _collect("majority",
                 run_majority_oracle(df, args.folds, test_filter=real_arr)["per_fold"], seed)
        print(f"[A1-resim] seed {seed} done", flush=True)
    for name in results:
        results[name]["agg"] = _aggregate(results[name]["per_fold"])

    primary = args.models[0]
    n_folds = df["fold"].nunique() if args.folds is None else args.folds
    rho = 1.0 / n_folds

    def paired(a_key, b_key, metric):
        A = {(r["seed"], r["fold"]): r.get(metric, float("nan")) for r in results[a_key]["per_fold"]}
        B = {(r["seed"], r["fold"]): r.get(metric, float("nan")) for r in results[b_key]["per_fold"]}
        keys = sorted(set(A) & set(B))
        a_vals = np.array([A[k] for k in keys], float)
        b_vals = np.array([B[k] for k in keys], float)
        finite = np.isfinite(a_vals - b_vals)
        a_vals, b_vals = a_vals[finite], b_vals[finite]
        if not len(a_vals):
            return {"t": float("nan"), "p": float("nan"), "mean": float("nan"),
                    "wilcoxon": {"stat": float("nan"), "p": float("nan"), "n": 0}}
        # corrected resampled t-test (Nadeau-Bengio, the slide method for repeated CV)
        tt = corrected_resampled_ttest(a_vals - b_vals, rho)
        # + paired Wilcoxon signed-rank (the choice in docs/04_valutazione.md)
        tt["wilcoxon"] = paired_wilcoxon(list(a_vals), list(b_vals))
        return tt

    sig = {}
    for metric in ("roc_auc", "balanced_acc"):
        sig[f"material_vs_blind__{metric}"] = paired(f"A1-material[{primary}]", f"A1-blind[{primary}]", metric)
        sig[f"material_vs_majority__{metric}"] = paired(f"A1-material[{primary}]", "majority", metric)

    print("\n[A1-resim] AGGREGATE (mean over folds x seeds):")
    for name in results:
        a = results[name]["agg"]
        print(f"  {name:24s} bacc={a.get('balanced_acc_mean', float('nan')):.4f} "
              f"AUROC={a.get('roc_auc_mean', float('nan')):.4f} acc={a.get('acc_mean', float('nan')):.4f}")
    print("\n[A1-resim] significance (corrected resampled t-test + Wilcoxon, paired per fold):")
    for k, v in sig.items():
        wx = v.get("wilcoxon", {})
        print(f"  {k}: Δ={v.get('mean', float('nan')):+.4f}  t={v.get('t', float('nan')):.3f} "
              f"p={v.get('p', float('nan')):.3g}  |  Wilcoxon p={wx.get('p', float('nan')):.3g}")

    # ---- Calibration (Mod 2.1): reliability diagram + temperature scaling ---- #
    # Reuse the shared calibration tooling on A1-material[primary]'s pooled
    # out-of-fold predictions. Lazy import avoids the calib<->a1 module cycle.
    cal_payload = None
    try:
        from src.experiments.calibration_analysis import (
            collect_oof, _stratified_halves, _save_figure, _logit, _sigmoid, _brier,
        )
        from src.eval.metrics import (
            reliability_curve, temperature_scale, expected_calibration_error,
        )
        print(f"\n[A1-resim] calibration: A1-material[{primary}] out-of-fold preds "
              f"(REAL-material test only) ...")
        yc, pc = collect_oof(df, aware_num, cats, model=primary,
                             seed=args.seeds[0], max_folds=args.folds,
                             test_filter=real_arr)
        ece_raw, brier_raw = float(expected_calibration_error(yc, pc)), _brier(yc, pc)
        val, test = _stratified_halves(yc, seed=args.seeds[0])
        T = float(temperature_scale(_logit(pc[val]), yc[val]))
        p_te = pc[test]; p_te_s = _sigmoid(_logit(p_te) / T)
        ece_before = float(expected_calibration_error(yc[test], p_te))
        ece_after = float(expected_calibration_error(yc[test], p_te_s))
        rc_before = reliability_curve(yc[test], p_te, n_bins=10)
        rc_after = reliability_curve(yc[test], p_te_s, n_bins=10)
        has_fig = _save_figure(os.path.join(out_dir, "reliability.png"),
                               rc_before, rc_after, T)
        cal_payload = {
            "model": primary, "n_oof": int(len(yc)), "temperature_T": T,
            "pooled": {"ece": ece_raw, "brier": brier_raw},
            "test_half": {"n": int(len(test)),
                          "ece_before": ece_before, "ece_after": ece_after,
                          "brier_before": _brier(yc[test], p_te),
                          "brier_after": _brier(yc[test], p_te_s),
                          "roc_before": float(compute_metrics(yc[test], p_te)["roc_auc"]),
                          "roc_after": float(compute_metrics(yc[test], p_te_s)["roc_auc"])},
        }
        with open(os.path.join(out_dir, "calibration.json"), "w") as fh:
            json.dump(cal_payload, fh, indent=2, default=float)
        th = cal_payload["test_half"]
        print(f"[A1-resim] calibration: T={T:.3f}  ECE {ece_before:.4f} -> {ece_after:.4f}  "
              f"Brier {th['brier_before']:.4f} -> {th['brier_after']:.4f}  "
              f"(ROC unchanged {th['roc_before']:.4f} -> {th['roc_after']:.4f}; "
              f"reliability.png {'saved' if has_fig else 'skipped: no matplotlib'})")
    except Exception as exc:
        print(f"[A1-resim] WARNING: calibration skipped ({exc})")

    declared_deviations = {
        "protocol": "KFOLD (StratifiedGroupKFold by mesh_hash, stratify=decisive) on the DECISIVE "
                    "subset; headline metric = balanced-acc / ROC-AUC. KFOLD = unseen object, "
                    "material seen (in-distribution); zero-shot cross-material (LOMO) is the "
                    "separate headline carried by the material-embedding track.",
        "seeds": "1 seed on the full re-sim: per-fold std already ~0.009 (ROC-AUC); the corrected "
                 "resampled t-test on 10 paired folds (df=9) is slide-compliant (Mod 2.1).",
        "nested_cv": "model selection (nested CV) not run on the full re-sim (~hours CPU on 827k "
                     "rows); demonstrated separately on the sample.",
        "oracles": "sanity set = majority (no-skill floor) + A1-blind (the material ablation, the "
                   "decisive oracle for the material question). shape_only / pose_blind / "
                   "object-rate leakage-probe are N/A on the re-sim package (no binvox "
                   "shape_features, no object_success_rate).",
    }
    print("\n[A1-resim] declared deviations (Mod 2.1): 1 seed (std~0.009) · "
          "nested-CV on sample · oracles = majority+blind.")

    elapsed = time.time() - t0
    payload = {"resim_pkg": args.resim_pkg, "n_rows": int(len(df)),
               "n_objects": int(df["mesh_hash"].nunique()), "models": args.models,
               "seeds": args.seeds, "feature_groups": grp, "results": results,
               "significance": sig, "calibration": cal_payload,
               "declared_deviations": declared_deviations, "elapsed_sec": elapsed}
    with open(os.path.join(out_dir, "results.json"), "w") as fh:
        json.dump(payload, fh, indent=2, default=float)
    print(f"\n[A1-resim] wrote {out_dir}/results.json  (elapsed {elapsed:.1f}s)")
    from src.eval.timing import log_training_run
    log_training_run(out_dir, model="A1_tabular_resim", run=os.path.basename(out_dir.rstrip("/")),
                     protocol="kfold", elapsed_s=elapsed, device=dev_str, n_grasps=len(df),
                     folds=n_folds, seeds=len(args.seeds), extra=",".join(args.models))
    return 0


def run_model_lomo(df, numeric_cols, categorical_cols, *, model, seed,
                   real_materials, device="cpu", return_preds=False):
    """Leave-one-MATERIAL-out (LOMO) for a tree model: hold out one REAL material
    (test only on it), train on ALL other materials (incl. the synthetic ones).
    Genuinely zero-shot cross-material. Trees are scale-invariant, so material
    physics (rho,mu,e,H) is fed RAW -> no per-fold material re-z-scoring needed
    (the leakage caveat the neural net must handle does not apply here)."""
    y = df["label"].astype(int).to_numpy()
    mat = df["material"].astype(str).to_numpy()
    per_fold: List[Dict[str, float]] = []
    oof_y, oof_p, oof_m = [], [], []
    for i, mname in enumerate(real_materials):
        te = mat == mname
        tr = ~te
        if te.sum() == 0 or tr.sum() == 0:
            continue
        pre = build_preprocess_pipeline(list(numeric_cols), list(categorical_cols),
                                        model_kind="tree")
        pipe = Pipeline([("pre", pre), ("clf", make_estimator(model, seed, device))])
        pipe.fit(df.loc[tr], y[tr])
        p = pipe.predict_proba(df.loc[te])[:, 1]
        m = compute_metrics(y[te], p)
        m["fold"] = int(i); m["material"] = mname
        per_fold.append(m)
        if return_preds:
            oof_y.append(y[te]); oof_p.append(p)
            oof_m.append(np.full(int(te.sum()), i, dtype=int))
        print(f"    [{model}] LOMO {mname:>12s}: roc_auc={m['roc_auc']:.3f} "
              f"bacc={m['balanced_acc']:.3f}", flush=True)
    out = {"per_fold": per_fold, "agg": _aggregate(per_fold)}
    if return_preds and oof_y:
        out["_oof"] = (np.concatenate(oof_y), np.concatenate(oof_p), np.concatenate(oof_m))
    return out


def _confusion_weights(raw: np.ndarray) -> np.ndarray:
    """(M,M) row-normalized 'wrong-material' weights ~ attribute-space proximity
    (Gaussian kernel on z-scored (rho,mu,e,H) distance; diag=0). Mirrors Lane B:
    a VLM confuses materials that look/behave similarly."""
    z = (raw - raw.mean(0)) / np.where(raw.std(0) == 0, 1, raw.std(0))
    D2 = ((z[:, None, :] - z[None, :, :]) ** 2).sum(-1)
    s = np.sqrt(np.median(D2[D2 > 0]))
    W = np.exp(-D2 / (2 * s * s + 1e-12)); np.fill_diagonal(W, 0.0)
    W = W / np.clip(W.sum(1, keepdims=True), 1e-12, None)
    return W


def _make_noisy_desc(mat_idx, z, *, noise_model, sigma, D, conf, wrongW,
                     train_ids, rng, allow_all, M):
    """Per-row noisy material descriptor (k, 4+D). gauss = z(attrs)+N(0,sigma)+D
    distractors; vlm = z(attrs of a confused similar material)+D distractors.
    The LABEL is untouched -> only the material INPUT is corrupted (legit reframe)."""
    mat_idx = np.asarray(mat_idx)
    if noise_model == "vlm":
        rep = mat_idx.copy()
        if conf > 0:
            flip = rng.random(len(mat_idx)) < conf
            for t in np.unique(mat_idx[flip]):
                sel = np.where(flip & (mat_idx == t))[0]
                cand = np.arange(M) if allow_all else np.asarray(sorted(train_ids))
                cand = cand[cand != t]
                if len(cand) == 0:
                    continue
                w = wrongW[t, cand].astype(float); sm = w.sum()
                rep[sel] = rng.choice(cand, size=len(sel), p=(w / sm) if sm > 0 else None)
        base = z[rep].astype(np.float32)
    else:  # gauss
        base = z[mat_idx].astype(np.float32)
        if sigma > 0:
            base = base + rng.normal(0, sigma, size=base.shape).astype(np.float32)
    if D > 0:
        dist = rng.normal(0, 1.0, size=(len(mat_idx), D)).astype(np.float32)
        return np.concatenate([base, dist], axis=1)
    return base


def run_model_lomo_noisy(df, base_cols, categorical_cols, raw_phys, real_materials, *,
                         model, seed, noise_model, sigma, D, conf, device="cpu",
                         return_preds=False):
    """A1 with a NOISY material descriptor, LOMO. The trees see ONE corrupted
    reading per row (no averaging mechanism) -> the foil for Michele's embedding,
    which denoises. base_cols = geom+pose (geometry); the noisy descriptor REPLACES
    the clean (rho,mu,e,H)."""
    M = raw_phys.shape[0]
    wrongW = _confusion_weights(raw_phys) if noise_model == "vlm" else None
    y = df["label"].astype(int).to_numpy()
    mat = df["material_idx"].to_numpy()
    name_to_mid = (df.drop_duplicates("material").set_index("material")["material_idx"]
                   .astype(int).to_dict())
    desc_cols = [f"matn_{j}" for j in range(4 + D)]
    per_fold, oof_y, oof_p = [], [], []
    for i, mname in enumerate(real_materials):
        mid = name_to_mid[mname]
        te = mat == mid; tr = ~te
        if te.sum() == 0 or tr.sum() == 0:
            continue
        train_ids = [k for k in range(M) if k != mid]
        sub = raw_phys[np.asarray(train_ids)]
        mean = sub.mean(0); std = sub.std(0); std[std == 0] = 1.0
        z = ((raw_phys - mean) / std).astype(np.float32)        # z from TRAIN materials only
        rng = np.random.default_rng(seed)
        desc = np.zeros((len(df), 4 + D), dtype=np.float32)
        desc[tr] = _make_noisy_desc(mat[tr], z, noise_model=noise_model, sigma=sigma, D=D,
                                    conf=conf, wrongW=wrongW, train_ids=train_ids, rng=rng,
                                    allow_all=False, M=M)
        rng_eval = np.random.default_rng(1000 + seed)
        desc[te] = _make_noisy_desc(mat[te], z, noise_model=noise_model, sigma=sigma, D=D,
                                    conf=conf, wrongW=wrongW, train_ids=train_ids, rng=rng_eval,
                                    allow_all=True, M=M)            # unseen mat confused w/ known
        dft = df[list(base_cols) + list(categorical_cols)].copy()
        for j, c in enumerate(desc_cols):
            dft[c] = desc[:, j]
        pre = build_preprocess_pipeline(list(base_cols) + desc_cols,
                                        list(categorical_cols), model_kind="tree")
        pipe = Pipeline([("pre", pre), ("clf", make_estimator(model, seed, device))])
        pipe.fit(dft.loc[tr], y[tr])
        p = pipe.predict_proba(dft.loc[te])[:, 1]
        m = compute_metrics(y[te], p); m["fold"] = int(i); m["material"] = mname
        per_fold.append(m)
        if return_preds:
            oof_y.append(y[te]); oof_p.append(p)
        print(f"    [{model}|noisy-{noise_model}] LOMO {mname:>12s}: "
              f"roc_auc={m['roc_auc']:.3f} bacc={m['balanced_acc']:.3f}", flush=True)
    out = {"per_fold": per_fold, "agg": _aggregate(per_fold)}
    if return_preds and oof_y:
        out["_oof"] = (np.concatenate(oof_y), np.concatenate(oof_p))
    return out


def _run_resim_lomo(args, dev_str: str) -> int:
    """A1 LOMO on the resim package: leave-one-real-material-out (zero-shot
    cross-material). A1-material vs A1-blind vs majority over the 19 real
    materials; corrected resampled t-test + Wilcoxon paired over materials;
    calibration on the pooled zero-shot OOF preds; declared deviations."""
    from src.eval.metrics import corrected_resampled_ttest, paired_wilcoxon
    t0 = time.time()
    out_dir = args.out or "outputs/a1_resim_lomo"
    os.makedirs(out_dir, exist_ok=True)
    print(f"[A1-LOMO] loading {args.resim_pkg} ...")
    df, grp = load_resim_frame(args.resim_pkg, max_rows=args.max_rows, seed=args.seeds[0])
    geom, pose, material, cats = grp["geom"], grp["pose"], grp["material"], grp["categorical"]
    if "material" not in df.columns or "is_real" not in df.columns:
        print("[A1-LOMO] ERROR: resim package lacks 'material'/'is_real' columns."); return 1
    if not material:
        print("[A1-LOMO] ERROR: no material physics columns (rho,mu,e,H) present."); return 1
    real_mask = df["is_real"].astype(str).str.lower().isin(["true", "1"])
    real_materials = sorted(df.loc[real_mask, "material"].astype(str).unique())
    # (M,4) raw physics per material_idx — only needed for the noisy-material arm.
    raw_phys = None
    if getattr(args, "mat_noise", "none") != "none":
        Mtot = int(df["material_idx"].max()) + 1
        raw_phys = np.zeros((Mtot, 4), dtype=np.float64)
        for _, rr in df.drop_duplicates("material_idx").iterrows():
            raw_phys[int(rr["material_idx"])] = [float(rr["rho"]), float(rr["mu"]),
                                                 float(rr["e"]), float(rr["H"])]
    print(f"[A1-LOMO] rows={len(df):,} objects={df['mesh_hash'].nunique():,} "
          f"real_materials={len(real_materials)} (held out 1 at a time) "
          f"pos_frac={df['label'].mean():.3f}")
    print(f"[A1-LOMO] geom={len(geom)} pose={len(pose)} material={material} cat={cats}")
    nj = args.n_jobs if args.n_jobs is not None else (-1 if len(df) > 200_000 else N_JOBS)
    globals()["N_JOBS"] = nj
    aware_num = geom + pose + material
    blind_num = geom + pose
    primary = args.models[0]
    results: Dict[str, Dict[str, object]] = {}

    for model in args.models:
        print(f"\n[A1-LOMO] A1-material[{model}] (geom+pose+physics rho,mu,e,H) ...")
        results[f"A1-material[{model}]"] = run_model_lomo(
            df, aware_num, cats, model=model, seed=args.seeds[0],
            real_materials=real_materials, device=dev_str, return_preds=(model == primary))
        print(f"[A1-LOMO] A1-blind[{model}] (geom+pose, NO material) ...")
        results[f"A1-blind[{model}]"] = run_model_lomo(
            df, blind_num, cats, model=model, seed=args.seeds[0],
            real_materials=real_materials, device=dev_str)
        # A1-identity: material as ONE-HOT of its NAME (no physics). In LOMO the
        # held-out material is unseen -> all-zero one-hot (handle_unknown=ignore)
        # -> identity cannot encode it and collapses toward blind. This is the
        # physics-vs-identity axis of CAMBIO_APPROCCIO_MATERIALE.md.
        print(f"[A1-LOMO] A1-identity[{model}] (geom+pose + ONE-HOT material name) ...")
        results[f"A1-identity[{model}]"] = run_model_lomo(
            df, blind_num, cats + ["material"], model=model, seed=args.seeds[0],
            real_materials=real_materials, device=dev_str)

    # A1-noisy: material descriptor corrupted (gauss/vlm) -> the denoising foil for
    # Michele's embedding (same noise model as Lane B). Primary model only.
    if raw_phys is not None:
        print(f"\n[A1-LOMO] A1-noisy[{primary}] (material '{args.mat_noise}'-corrupted) ...")
        results[f"A1-noisy[{primary}]"] = run_model_lomo_noisy(
            df, blind_num, cats, raw_phys, real_materials, model=primary,
            seed=args.seeds[0], noise_model=args.mat_noise, sigma=args.mat_sigma,
            D=args.mat_distractors, conf=args.vlm_conf, device=dev_str)

    # majority oracle, LOMO
    y_all = df["label"].astype(int).to_numpy(); mat_all = df["material"].astype(str).to_numpy()
    maj_per_fold: List[Dict[str, float]] = []
    for i, mname in enumerate(real_materials):
        te = mat_all == mname; tr = ~te
        if te.sum() == 0 or tr.sum() == 0:
            continue
        p = np.full(int(te.sum()), float(y_all[tr].mean()), dtype=float)
        mm = compute_metrics(y_all[te], p); mm["fold"] = int(i); mm["material"] = mname
        maj_per_fold.append(mm)
    results["majority"] = {"per_fold": maj_per_fold, "agg": _aggregate(maj_per_fold)}

    oof = results[f"A1-material[{primary}]"].pop("_oof", None)  # strip numpy before serialise

    n_mat = len(real_materials)
    rho = 1.0 / max(n_mat, 1)

    def paired(a_key, b_key, metric):
        A = {r["fold"]: r.get(metric, float("nan")) for r in results[a_key]["per_fold"]}
        B = {r["fold"]: r.get(metric, float("nan")) for r in results[b_key]["per_fold"]}
        keys = sorted(set(A) & set(B))
        a_vals = np.array([A[k] for k in keys], float)
        b_vals = np.array([B[k] for k in keys], float)
        ok = np.isfinite(a_vals - b_vals)
        a_vals, b_vals = a_vals[ok], b_vals[ok]
        if not len(a_vals):
            return {"t": float("nan"), "p": float("nan"), "mean": float("nan"),
                    "wilcoxon": {"stat": float("nan"), "p": float("nan"), "n": 0}}
        tt = corrected_resampled_ttest(a_vals - b_vals, rho)
        tt["wilcoxon"] = paired_wilcoxon(list(a_vals), list(b_vals))
        return tt

    sig = {}
    for metric in ("roc_auc", "balanced_acc"):
        sig[f"material_vs_blind__{metric}"] = paired(f"A1-material[{primary}]", f"A1-blind[{primary}]", metric)
        sig[f"material_vs_identity__{metric}"] = paired(f"A1-material[{primary}]", f"A1-identity[{primary}]", metric)
        sig[f"identity_vs_blind__{metric}"] = paired(f"A1-identity[{primary}]", f"A1-blind[{primary}]", metric)
        sig[f"material_vs_majority__{metric}"] = paired(f"A1-material[{primary}]", "majority", metric)
        if f"A1-noisy[{primary}]" in results:
            sig[f"noisy_vs_blind__{metric}"] = paired(f"A1-noisy[{primary}]", f"A1-blind[{primary}]", metric)
            sig[f"material_vs_noisy__{metric}"] = paired(f"A1-material[{primary}]", f"A1-noisy[{primary}]", metric)

    print("\n[A1-LOMO] AGGREGATE (mean over the held-out real materials):")
    for name in results:
        a = results[name]["agg"]
        print(f"  {name:24s} bacc={a.get('balanced_acc_mean', float('nan')):.4f} "
              f"AUROC={a.get('roc_auc_mean', float('nan')):.4f} acc={a.get('acc_mean', float('nan')):.4f}")
    print("\n[A1-LOMO] significance (corrected resampled t-test + Wilcoxon, paired over materials):")
    for k, v in sig.items():
        wx = v.get("wilcoxon", {})
        print(f"  {k}: Δ={v.get('mean', float('nan')):+.4f}  t={v.get('t', float('nan')):.3f} "
              f"p={v.get('p', float('nan')):.3g}  |  Wilcoxon p={wx.get('p', float('nan')):.3g}")

    # calibration on the pooled ZERO-SHOT OOF preds of A1-material[primary]
    cal_payload = None
    if oof is not None:
        try:
            from src.experiments.calibration_analysis import (
                _stratified_halves, _save_figure, _logit, _sigmoid, _brier,
            )
            from src.eval.metrics import (
                reliability_curve, temperature_scale, expected_calibration_error,
            )
            yc, pc, mc = oof
            np.savez_compressed(os.path.join(out_dir, "oof_preds.npz"), y=yc, p=pc, material_idx=mc)
            val, test = _stratified_halves(yc, seed=args.seeds[0])
            T = float(temperature_scale(_logit(pc[val]), yc[val]))
            p_te = pc[test]; p_te_s = _sigmoid(_logit(p_te) / T)
            ece_b = float(expected_calibration_error(yc[test], p_te))
            ece_a = float(expected_calibration_error(yc[test], p_te_s))
            rc_b = reliability_curve(yc[test], p_te, n_bins=10)
            rc_a = reliability_curve(yc[test], p_te_s, n_bins=10)
            has_fig = _save_figure(os.path.join(out_dir, "reliability.png"), rc_b, rc_a, T)
            cal_payload = {
                "model": primary, "n_oof": int(len(yc)), "temperature_T": T,
                "pooled": {"ece": float(expected_calibration_error(yc, pc)), "brier": _brier(yc, pc)},
                "test_half": {"n": int(len(test)), "ece_before": ece_b, "ece_after": ece_a,
                              "brier_before": _brier(yc[test], p_te),
                              "brier_after": _brier(yc[test], p_te_s),
                              "roc_before": float(compute_metrics(yc[test], p_te)["roc_auc"]),
                              "roc_after": float(compute_metrics(yc[test], p_te_s)["roc_auc"])},
            }
            with open(os.path.join(out_dir, "calibration.json"), "w") as fh:
                json.dump(cal_payload, fh, indent=2, default=float)
            th = cal_payload["test_half"]
            print(f"[A1-LOMO] calibration: T={T:.3f}  ECE {ece_b:.4f} -> {ece_a:.4f}  "
                  f"(ROC unchanged {th['roc_before']:.4f} -> {th['roc_after']:.4f}; "
                  f"reliability.png {'saved' if has_fig else 'skipped: no matplotlib'})")
        except Exception as exc:
            print(f"[A1-LOMO] WARNING: calibration skipped ({exc})")

    declared_deviations = {
        "protocol": "LOMO = leave-one-of-the-19-REAL-materials-out (the 21 synthetic materials are "
                    "TRAIN-ONLY, never held out); test = the held-out real material's decisive grasps. "
                    "Zero-shot cross-material. Headline metric = balanced-acc / ROC-AUC.",
        "design_not_leakage": "the SAME grasp geometry appears in train (under other materials) and "
                              "test (under the held-out material) BY DESIGN -- it is the counterfactual "
                              "causal probe (fix geometry, vary only material), not leakage.",
        "material_zscore": "trees are scale-invariant, so material physics (rho,mu,e,H) is fed RAW; no "
                           "per-fold material re-z-scoring needed (the leakage caveat the neural exotic "
                           "net must handle does not apply to A1).",
        "seeds": "1 seed; per-material variance reported as std over the held-out materials.",
        "oracles": "majority (no-skill floor) + A1-blind (geom+pose, NO material) + A1-identity "
                   "(geom+pose + one-hot material NAME). In LOMO the held-out material is unseen so its "
                   "one-hot is all-zeros (handle_unknown=ignore) -> identity CANNOT encode it and "
                   "collapses toward blind; physics (rho,mu,e,H) is the only representation that could "
                   "generalize zero-shot. This is the physics-vs-identity-vs-blind axis of "
                   "CAMBIO_APPROCCIO_MATERIALE.md.",
    }
    print("[A1-LOMO] declared deviations: synth=train-only · same-geom-in-train/test is the causal "
          "probe (not leakage) · trees scale-invariant (raw physics) · 1 seed.")

    elapsed = time.time() - t0
    payload = {"resim_pkg": args.resim_pkg, "protocol": "lomo", "n_rows": int(len(df)),
               "n_objects": int(df["mesh_hash"].nunique()), "n_real_materials": n_mat,
               "real_materials": real_materials, "models": args.models, "seeds": args.seeds,
               "feature_groups": grp, "results": results, "significance": sig,
               "calibration": cal_payload, "declared_deviations": declared_deviations,
               "elapsed_sec": elapsed}
    with open(os.path.join(out_dir, "results.json"), "w") as fh:
        json.dump(payload, fh, indent=2, default=float)
    print(f"\n[A1-LOMO] wrote {out_dir}/results.json  (elapsed {elapsed:.1f}s)")
    from src.eval.timing import log_training_run
    log_training_run(out_dir, model="A1_tabular_resim_lomo", run=os.path.basename(out_dir.rstrip("/")),
                     protocol="lomo", elapsed_s=elapsed, device=dev_str, n_grasps=len(df),
                     folds=n_mat, seeds=len(args.seeds), extra=",".join(args.models))
    return 0


def _force_sparse_onehot() -> None:
    """Make A1's preprocessing SPARSE end-to-end, FOR THIS PROCESS ONLY (the file
    ``src/eval/cv.py`` on disk is NOT modified).

    Why: on the re-sim long-form the ``category`` column has 260 levels. The shared
    pipeline one-hots it DENSE; on ``data/processed/resim_combined`` (12M train rows
    x 260) that block is ~25 GB and the ColumnTransformer hstack OOM-killed the run
    TWICE. **Two patches are needed (the first ALONE is not enough):**
      1. ``cv._make_onehot`` -> ``OneHotEncoder(sparse_output=True)``.
      2. ``build_preprocess_pipeline`` -> wrapper that ALSO sets the ColumnTransformer
         ``sparse_threshold=1.0``. With the default 0.3 the combined (dense numeric +
         missingness indicators + sparse OHE) tips back to DENSE once the numeric block
         is wide enough (~0.24-0.3 density) -> that re-densification was the 2nd OOM.
         ``1.0`` == "always keep sparse when any block is sparse".

    Coverage: (1) is a cv module global -> every ``build_preprocess_pipeline`` call
    hits it. (2) is rebound in THIS module (run_a1_tabular already imported the name)
    AND on the cv module, so ``calibration_analysis`` — imported LAZILY *after* this
    runs — also picks up the wrapper.

    Numerics: trees read sparse natively. **LightGBM IDENTICAL** (a sparse implicit
    zero IS a zero); **XGBoost may differ ~4th decimal** (implicit zeros -> learned
    'missing' direction). Headline model is LightGBM -> reported decisive AUROC unaffected.
    """
    import sys
    import src.eval.cv as _cv
    if getattr(_cv, "_a1_sparse_onehot", False):
        return

    # (1) sparse one-hot
    _orig_oh = _cv._make_onehot

    def _sparse_make_onehot():
        enc = _orig_oh()
        try:
            enc.set_params(sparse_output=True)
        except (ValueError, TypeError):           # sklearn < 1.2 used `sparse=`
            try:
                enc.set_params(sparse=True)
            except Exception:
                pass
        return enc

    _cv._make_onehot = _sparse_make_onehot

    # (2) keep the ColumnTransformer SPARSE (never re-densify the 260-cat OHE)
    _orig_build = _cv.build_preprocess_pipeline

    def _sparse_build(*a, **k):
        ct = _orig_build(*a, **k)
        try:
            ct.set_params(sparse_threshold=1.0)
        except Exception:
            pass
        return ct

    _cv.build_preprocess_pipeline = _sparse_build           # future importers (calibration)
    globals()["build_preprocess_pipeline"] = _sparse_build  # this module (already imported)
    _cal = sys.modules.get("src.experiments.calibration_analysis")
    if _cal is not None and hasattr(_cal, "build_preprocess_pipeline"):
        _cal.build_preprocess_pipeline = _sparse_build

    _cv._a1_sparse_onehot = True
    print("[A1] preprocessing -> SPARSE (one-hot sparse + ColumnTransformer "
          "sparse_threshold=1.0): niente blocco one-hot denso ~25GB sulle 13.3M righe. "
          "LightGBM identico al denso, XGBoost ~4a cifra.")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="A1 tabular experiment + sanity oracles")
    ap.add_argument("--dataprep", default="data/processed/dataprep_full",
                    help="dataprep dir (default: data/processed/dataprep_full, the full 1.76M build)")
    ap.add_argument("--resim-pkg", default=None,
                    help="run on the RESIM package (e.g. data/processed/resim_ext): long-form "
                         "(grasp x material) decisive rows + frozen 10-fold (SAME folds as the exotic net). "
                         "Compares A1-material (geom+pose+rho,mu,e,H) vs A1-blind (geom+pose) vs majority. "
                         "This is the trees baseline for 'does the exotic net beat a simple model?'.")
    ap.add_argument("--protocol", choices=["kfold", "lomo"], default="kfold",
                    help="--resim-pkg only: kfold (unseen OBJECT, material seen, in-distribution) | "
                         "lomo (leave-one-of-19-real-materials-out, zero-shot cross-material)")
    ap.add_argument("--mat-noise", choices=["none", "gauss", "vlm"], default="none",
                    help="--resim-pkg lomo: add an A1-noisy arm with a CORRUPTED material "
                         "descriptor (gauss=sensor noise, vlm=confusion) — the denoising foil "
                         "for the embedding. Label untouched; same noise model as Lane B.")
    ap.add_argument("--mat-sigma", type=float, default=1.0, help="gauss noise std (z-units)")
    ap.add_argument("--mat-distractors", type=int, default=16, help="gauss distractor dims D")
    ap.add_argument("--vlm-conf", type=float, default=0.5, help="vlm confusion error-rate")
    ap.add_argument("--models", nargs="+", default=["xgboost", "rf"],
                    help="A1 backends: xgboost lightgbm rf")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--folds", type=int, default=None, help="limit number of folds")
    ap.add_argument("--max-rows", type=int, default=None, help="subsample rows (debug)")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                    help="xgboost device (auto→cuda if available); rf/lightgbm stay CPU")
    ap.add_argument("--n-jobs", type=int, default=None,
                    help="threads per fit; default adapts by data size "
                         "(-1=all host cores on the full, capped on small data)")
    ap.add_argument("--cv", choices=["simple", "nested"], default="simple",
                    help="simple per-frozen-fold CV (default) | nested CV for "
                         "Mod 2.1 hyperparameter model-selection")
    ap.add_argument("--inner", type=int, default=5, help="inner folds for nested CV")
    ap.add_argument("--out", default=None, help="output dir (default outputs/a1_<name>)")
    args = ap.parse_args(argv)

    # NOTE: xgboost's GPU path uses the CUDA virtual-memory allocator, which is
    # NOT supported on MIG / vGPU slices (this host exposes an "H200-70C" MIG
    # instance) -> it raises CUDA_ERROR_NOT_SUPPORTED. So "auto" stays on CPU
    # (xgboost is already fast; A1 was never the bottleneck). Pass --device cuda
    # to force it on a full, non-MIG GPU. torch/PointNet (A2) is unaffected.
    dev_str = "cuda" if args.device == "cuda" else "cpu"
    if dev_str == "cuda" and not _has_cuda():
        dev_str = "cpu"
    print(f"[A1] xgboost device = {dev_str}")
    if args.resim_pkg:
        _force_sparse_onehot()          # avoid the dense 260-cat OHE OOM (all 13.3M rows)
        if args.protocol == "lomo":
            return _run_resim_lomo(args, dev_str)
        return _run_resim(args, dev_str)
    t0 = time.time()
    name = os.path.basename(os.path.normpath(args.dataprep))
    out_dir = args.out or os.path.join("outputs", f"a1_{name}")
    os.makedirs(out_dir, exist_ok=True)

    print(f"[A1] loading {args.dataprep} ...")
    df, grp = load_joined_frame(args.dataprep, max_rows=args.max_rows, seed=args.seeds[0])
    numeric_all = grp["shape"] + grp["pose"] + grp["contact"] + grp["material_num"]
    cat = grp["categorical"]
    print(f"[A1] rows={len(df):,}  objects={df['mesh_hash'].nunique():,}  "
          f"folds={df['fold'].nunique()}  pos_frac={df['label'].mean():.3f}")
    # Adaptive thread count: small data oversubscribes at n_jobs=-1 (70s vs ~1s
    # capped), but the full 1.58M-row fits are far faster using ALL host cores.
    nj = args.n_jobs if args.n_jobs is not None else (-1 if len(df) > 200_000 else N_JOBS)
    globals()["N_JOBS"] = nj
    print(f"[A1] n_jobs = {nj}")
    print(f"[A1] features: {len(numeric_all)} numeric "
          f"(shape={len(grp['shape'])}, pose={len(grp['pose'])}, "
          f"contact={len(grp['contact'])}, material={len(grp['material_num'])}) "
          f"+ categorical={cat}")

    if args.cv == "nested":
        return _run_nested(df, numeric_all, cat, args, dev_str, out_dir)

    results: Dict[str, Dict[str, object]] = {}
    primary_model = args.models[0]
    a1_key = f"A1[{primary_model}]"
    pose_blind_numeric = grp["shape"] + grp["contact"] + grp["material_num"]

    def _collect(name, per_fold, seed):
        for m in per_fold:
            m["seed"] = int(seed)
        results.setdefault(name, {"per_fold": []})["per_fold"].extend(per_fold)

    # Every method (A1 backends + oracles) is evaluated on the SAME seeds × folds
    # so the per-fold estimates are PAIRED by (seed, fold) for the significance
    # test (Mod 2.1). ≥3 seeds give the repeated-CV stability the slides ask for.
    for seed in args.seeds:
        for model in args.models:
            _collect(f"A1[{model}]",
                     run_model_cv(df, numeric_all, cat, model=model, seed=seed,
                                  max_folds=args.folds, device=dev_str)["per_fold"], seed)
        _collect("majority", run_majority_oracle(df, args.folds)["per_fold"], seed)
        _collect("shape_only",
                 run_model_cv(df, grp["shape"], [], model=primary_model, seed=seed,
                              max_folds=args.folds, device=dev_str)["per_fold"], seed)
        _collect("pose_blind",
                 run_model_cv(df, pose_blind_numeric, cat, model=primary_model,
                              seed=seed, max_folds=args.folds, device=dev_str)["per_fold"], seed)
        _collect("object_rate(probe)",
                 run_object_rate_probe(df, args.folds)["per_fold"], seed)
        seed_roc = _aggregate([r for r in results[a1_key]["per_fold"]
                               if r["seed"] == seed]).get("roc_auc_mean", float("nan"))
        print(f"[A1] seed {seed} done ({a1_key} roc_auc={seed_roc:.3f})")

    for name in results:
        results[name]["agg"] = _aggregate(results[name]["per_fold"])

    # ---- Report ------------------------------------------------------------- #
    print_table(results)
    ok, verdict = rung3_verdict(results, a1_key)
    print("\n" + verdict)

    n_folds = df["fold"].nunique() if args.folds is None else args.folds
    sig = print_significance(
        results, a1_key,
        comparators=["majority", "shape_only", "pose_blind", "object_rate(probe)"]
        + [f"A1[{m}]" for m in args.models if m != primary_model],
        n_folds=n_folds,
    )

    elapsed = time.time() - t0
    payload = {
        "dataprep": args.dataprep,
        "n_rows": int(len(df)),
        "n_objects": int(df["mesh_hash"].nunique()),
        "models": args.models,
        "seeds": args.seeds,
        "feature_groups": grp,
        "results": results,
        "significance": sig,
        "rung3_pass": bool(ok),
        "elapsed_sec": elapsed,
    }
    with open(os.path.join(out_dir, "results.json"), "w") as fh:
        json.dump(payload, fh, indent=2, default=float)
    with open(os.path.join(out_dir, "summary.txt"), "w") as fh:
        fh.write(verdict + f"\n\nelapsed={elapsed:.1f}s  rows={len(df)}\n")
    print(f"\n[A1] wrote {out_dir}/results.json  (elapsed {elapsed:.1f}s)")
    from src.eval.timing import log_training_run
    _models = getattr(args, "models", "")
    log_training_run(out_dir, model="A1_tabular", run=os.path.basename(out_dir.rstrip("/")),
                     protocol="kfold", elapsed_s=elapsed, device=str(getattr(args, "device", "cpu")),
                     n_grasps=len(df), seeds=len(getattr(args, "seeds", []) or []),
                     extra=",".join(_models) if isinstance(_models, (list, tuple)) else str(_models))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
