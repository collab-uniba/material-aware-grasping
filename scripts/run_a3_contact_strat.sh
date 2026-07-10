#!/usr/bin/env bash
# PRELIMINARE (pronto ORA): A3 baseline vs A3+contatto sul set STRATIFICATO
# (266 oggetti / 12 materiali). Piccolo ma reale: ti dà subito il segnale
# "il contatto alza A3" e collauda la pipeline GPU. Il run HEADLINE e' quello full.
set -e
cd /path/to/material-aware-grasping
export PYTHONPATH="$(pwd)"
PY=.venv/bin/python
C=cache/contact_strat/grasp_contact_strat.csv

echo "=========== A3 BASELINE (stessi grasp, SENZA contatto) ==========="
$PY -m src.experiments.run_a3_hybrid --dataprep data/processed/dataprep_full --with-contact "$C" --no-contact-feats --only-cached --n-points 1024 --max-per-object 80 --epochs 12 --folds 5 --variants V0 V2 --device cuda --out outputs/a3_base_stratset

echo "=========== A3 + CONTATTO (contact-centric) ==========="
$PY -m src.experiments.run_a3_hybrid --dataprep data/processed/dataprep_full --with-contact "$C" --only-cached --n-points 1024 --max-per-object 80 --epochs 12 --folds 5 --variants V0 V2 --device cuda --out outputs/a3_contact_stratset

echo "=========== FATTO: confronta outputs/a3_contact_stratset vs outputs/a3_base_stratset ==========="
