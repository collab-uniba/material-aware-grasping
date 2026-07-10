"""A1 calibration diagnostics: reliability diagram + temperature scaling.

Owner: Antonio Bottalico (foundation models). This wires the calibration tools
ALREADY in the shared eval layer (``src/eval/metrics.py``: ``reliability_curve``,
``temperature_scale``, ``expected_calibration_error``) into a report, as
committed in [`04_valutazione.md`](../../docs/04_valutazione.md) §5.1 and aligned
with the probability-calibration content of Mod 2.1 (quadratic / informational
loss). It does NOT change any model — calibration is orthogonal to ranking
(ROC-AUC is unchanged by temperature scaling).

What it does
------------
1. Collects A1's OUT-OF-FOLD predictions from the frozen-fold CV (each test fold
   scored by a model that never saw it).
2. Reports the raw ECE + Brier and the reliability-diagram data on the pooled OOF
   predictions.
3. TEMPERATURE SCALING (post-hoc, Mod 2.1): splits the pooled OOF 50/50
   (stratified), fits a single temperature T on the validation half's logits
   (``temperature_scale``), applies it to the test half, and reports ECE / Brier
   BEFORE vs AFTER on that held-out half (no double-dipping).
4. Saves ``outputs/calibration_<name>/`` : ``calibration.json`` (bins + numbers),
   ``summary.txt``, and ``reliability.png`` (if matplotlib is installed).

Usage
-----
    python -m src.experiments.calibration_analysis --dataprep cache/dataprep --model xgboost
    python -m src.experiments.calibration_analysis --dataprep data/processed/dataprep_full \
        --model lightgbm        # heavy (full); A1 is CPU
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Optional, Sequence

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
from sklearn.pipeline import Pipeline

from src.experiments.run_a1_tabular import load_joined_frame, make_estimator
from src.eval.cv import build_preprocess_pipeline
from src.eval.metrics import (
    reliability_curve, temperature_scale, expected_calibration_error,
    compute_metrics,
)


def _logit(p, eps: float = 1e-6):
    p = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _brier(y, p):
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def collect_oof(df, numeric_cols, categorical_cols, *, model, seed, max_folds=None,
                test_filter=None):
    """Leave-one-fold-out over the frozen `fold` column; pool (y, p) across folds.

    test_filter: optional boolean mask; TEST rows must also satisfy it (resim uses
    it to calibrate on REAL materials only — synth stay train-only). Training is
    unchanged (all-but-fold), so this adds NO extra retrain."""
    y = df["label"].astype(int).to_numpy()
    fold_col = df["fold"].astype(int).to_numpy()
    folds = sorted(int(f) for f in np.unique(fold_col))
    if max_folds:
        folds = folds[:max_folds]
    ys, ps = [], []
    for f in folds:
        tr, te = fold_col != f, fold_col == f
        if test_filter is not None:
            te = te & test_filter
        if tr.sum() == 0 or te.sum() == 0:
            continue
        pre = build_preprocess_pipeline(list(numeric_cols), list(categorical_cols),
                                        model_kind="tree")
        pipe = Pipeline([("pre", pre), ("clf", make_estimator(model, seed, "cpu"))])
        pipe.fit(df.loc[tr], y[tr])
        ps.append(pipe.predict_proba(df.loc[te])[:, 1])
        ys.append(y[te])
        print(f"  fold {f} done (n_test={int(te.sum())})", flush=True)
    return np.concatenate(ys), np.concatenate(ps)


def _stratified_halves(y, seed=0):
    """Split indices 50/50 keeping the class balance (val / test halves)."""
    rng = np.random.RandomState(seed)
    val, test = [], []
    for cls in (0, 1):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        h = len(idx) // 2
        val.extend(idx[:h]); test.extend(idx[h:])
    return np.array(sorted(val)), np.array(sorted(test))


def _save_figure(path, before, after, T):
    """Reliability diagram (before vs after temp scaling). Needs matplotlib."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    (cb, ab, _), (ca, aa, _) = before, after
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfetta")
    ax.plot(cb, ab, "o-", label="A1 (raw)")
    ax.plot(ca, aa, "s-", label=f"A1 + temp scaling (T={T:.2f})")
    ax.set_xlabel("confidenza media predetta")
    ax.set_ylabel("frazione di positivi osservata")
    ax.set_title("Reliability diagram — A1")
    ax.legend(loc="upper left")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return True


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="A1 calibration diagnostics")
    ap.add_argument("--dataprep", default="cache/dataprep")
    ap.add_argument("--model", default="xgboost", help="xgboost | lightgbm | rf")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--folds", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    name = os.path.basename(os.path.normpath(args.dataprep))
    out_dir = args.out or os.path.join("outputs", f"calibration_{args.model}_{name}")
    os.makedirs(out_dir, exist_ok=True)

    print(f"[cal] loading {args.dataprep} ...")
    df, grp = load_joined_frame(args.dataprep, max_rows=args.max_rows, seed=args.seed)
    numeric = grp["shape"] + grp["pose"] + grp["contact"] + grp["material_num"]
    cat = grp["categorical"]
    print(f"[cal] rows={len(df):,}  collecting A1[{args.model}] out-of-fold predictions ...")
    y, p = collect_oof(df, numeric, cat, model=args.model, seed=args.seed,
                       max_folds=args.folds)

    # ---- raw (pooled OOF) calibration ------------------------------------- #
    ece_raw = expected_calibration_error(y, p)
    brier_raw = _brier(y, p)
    rc_before_all = reliability_curve(y, p, n_bins=10)

    # ---- temperature scaling on a held-out half (no double-dipping) -------- #
    val, test = _stratified_halves(y, seed=args.seed)
    T = float(temperature_scale(_logit(p[val]), y[val]))
    p_test = p[test]
    p_test_scaled = _sigmoid(_logit(p_test) / T)
    ece_before = expected_calibration_error(y[test], p_test)
    ece_after = expected_calibration_error(y[test], p_test_scaled)
    brier_before = _brier(y[test], p_test)
    brier_after = _brier(y[test], p_test_scaled)
    # ROC-AUC must be unchanged (temp scaling is monotonic).
    roc_before = compute_metrics(y[test], p_test)["roc_auc"]
    roc_after = compute_metrics(y[test], p_test_scaled)["roc_auc"]
    rc_before = reliability_curve(y[test], p_test, n_bins=10)
    rc_after = reliability_curve(y[test], p_test_scaled, n_bins=10)

    # ---- report ------------------------------------------------------------ #
    lines = [
        f"A1[{args.model}] calibration on {args.dataprep}  (n_oof={len(y)})",
        f"  pooled OOF:   ECE={ece_raw:.4f}   Brier={brier_raw:.4f}",
        f"  temperature T = {T:.3f}  (fit on a stratified val half, applied to the test half)",
        f"  held-out test half (n={len(test)}):",
        f"    ECE   : {ece_before:.4f}  ->  {ece_after:.4f}   "
        f"({'meglio' if ece_after < ece_before else 'invariato/peggio'})",
        f"    Brier : {brier_before:.4f}  ->  {brier_after:.4f}",
        f"    ROC-AUC: {roc_before:.4f}  ->  {roc_after:.4f}   (atteso INVARIATO: temp scaling è monotono)",
    ]
    report = "\n".join(lines)
    print("\n" + "=" * 78 + "\n" + report + "\n" + "=" * 78)

    fig_path = os.path.join(out_dir, "reliability.png")
    has_fig = _save_figure(fig_path, rc_before, rc_after, T)
    print(f"[cal] reliability diagram: {'saved ' + fig_path if has_fig else 'matplotlib assente -> dati nel JSON (pip install matplotlib per il PNG)'}")

    payload = {
        "dataprep": args.dataprep, "model": args.model, "n_oof": int(len(y)),
        "temperature_T": T,
        "pooled": {"ece": ece_raw, "brier": brier_raw},
        "test_half": {
            "n": int(len(test)),
            "ece_before": ece_before, "ece_after": ece_after,
            "brier_before": brier_before, "brier_after": brier_after,
            "roc_before": roc_before, "roc_after": roc_after,
        },
        "reliability_test_before": {
            "bin_conf": [float(x) for x in rc_before[0]],
            "bin_acc": [float(x) for x in rc_before[1]],
            "bin_count": [int(x) for x in rc_before[2]],
        },
        "reliability_test_after": {
            "bin_conf": [float(x) for x in rc_after[0]],
            "bin_acc": [float(x) for x in rc_after[1]],
            "bin_count": [int(x) for x in rc_after[2]],
        },
        "reliability_pooled": {
            "bin_conf": [float(x) for x in rc_before_all[0]],
            "bin_acc": [float(x) for x in rc_before_all[1]],
            "bin_count": [int(x) for x in rc_before_all[2]],
        },
    }
    with open(os.path.join(out_dir, "calibration.json"), "w") as fh:
        json.dump(payload, fh, indent=2, default=float)
    with open(os.path.join(out_dir, "summary.txt"), "w") as fh:
        fh.write(report + "\n")
    print(f"[cal] wrote {out_dir}/calibration.json + summary.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
