"""Shared training-time logging.

Every training driver (Michele's exotic net `run_candidateC` + Antonio's
foundation A1/A2/A3) records its wall-clock here so the report has ONE table of
times across all runs:
  * per-run  ->  <out_dir>/timings.json   (detailed: total + per-variant/protocol)
  * central  ->  outputs/train_timings.csv (one row per (run, protocol, variant),
                 appended; survives across runs for the final comparison table)

Pure stdlib, import-safe anywhere. Repo-root relative paths.
"""
from __future__ import annotations

import csv
import json
import os
import socket
import time
from datetime import datetime, timezone

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CENTRAL_LEDGER = os.path.join(_REPO, "outputs", "train_timings.csv")
LEDGER_FIELDS = ["timestamp", "model", "run", "protocol", "variant", "elapsed_s",
                 "n_grasps", "epochs", "folds", "seeds", "n_points", "extra",
                 "device", "host"]


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def host() -> str:
    try:
        return socket.gethostname()
    except Exception:
        return ""


def append_ledger(rows) -> None:
    """Append rows (list of dicts) to the central CSV ledger; write header once."""
    rows = [r for r in (rows or []) if r]
    if not rows:
        return
    os.makedirs(os.path.dirname(CENTRAL_LEDGER), exist_ok=True)
    new = not os.path.exists(CENTRAL_LEDGER)
    with open(CENTRAL_LEDGER, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LEDGER_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in LEDGER_FIELDS})


def save_timings(out_dir: str, timings: dict) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "timings.json"), "w") as f:
        json.dump(timings, f, indent=2, default=float)


def log_training_run(out_dir, *, model, run, protocol, elapsed_s, device,
                     n_grasps="", epochs="", folds="", seeds="", n_points="",
                     extra="", per_variant=None, started="", timings_extra=None):
    """Write <out_dir>/timings.json AND append summary rows to the central ledger.

    per_variant : optional {variant: seconds} -> one ledger row each + a TOTAL row.
    Robust: never raises into the caller (timing must not break a training run).
    """
    try:
        finished = now_iso()
        timings = {
            "model": model, "run": run, "protocol": protocol,
            "elapsed_s": float(elapsed_s), "started": started, "finished": finished,
            "device": str(device), "host": host(),
            "config": {"n_grasps": n_grasps, "epochs": epochs, "folds": folds,
                       "seeds": seeds, "n_points": n_points, "extra": extra},
            "per_variant_s": per_variant or {},
        }
        if timings_extra:
            timings.update(timings_extra)
        save_timings(out_dir, timings)
        base = dict(timestamp=finished, model=model, run=run,
                    n_grasps=n_grasps, epochs=epochs, folds=folds, seeds=seeds,
                    n_points=n_points, extra=extra, device=str(device), host=host())
        rows = []
        for v, s in (per_variant or {}).items():
            rows.append({**base, "protocol": protocol, "variant": v,
                         "elapsed_s": round(float(s), 2)})
        rows.append({**base, "protocol": protocol, "variant": "TOTAL",
                     "elapsed_s": round(float(elapsed_s), 2)})
        append_ledger(rows)
        return timings
    except Exception as exc:  # never let timing break training
        print(f"[timing] WARN could not log run timing: {exc}")
        return None
