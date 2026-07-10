#!/usr/bin/env bash
# HEADLINE: A3 baseline vs A3+contatto sul set FULL (tutti gli oggetti, cap 80/obj).
# Lancialo SOLO quando la build del contatto e' finita (il csv qui sotto esiste).
set -e
cd /path/to/material-aware-grasping
export PYTHONPATH="$(pwd)"
PY=.venv/bin/python
C=cache/contact_full/grasp_contact_full.csv

if [ ! -f "$C" ]; then
  echo "ERRORE: $C non esiste ancora -> la build del contatto non e' finita."
  echo "Aspetta che il job finisca, poi rilancia questo script."
  exit 1
fi

echo "=========== A3 BASELINE (stessi grasp, SENZA contatto) ==========="
$PY -m src.experiments.run_a3_hybrid --dataprep data/processed/dataprep_full --with-contact "$C" --no-contact-feats --only-cached --n-points 1024 --max-per-object 80 --epochs 12 --folds 5 --variants V0 V2 --device cuda --out outputs/a3_base_contactset

echo "=========== A3 + CONTATTO (contact-centric) ==========="
$PY -m src.experiments.run_a3_hybrid --dataprep data/processed/dataprep_full --with-contact "$C" --only-cached --n-points 1024 --max-per-object 80 --epochs 12 --folds 5 --variants V0 V2 --device cuda --out outputs/a3_contact

echo "=========== FATTO: confronta outputs/a3_contact vs outputs/a3_base_contactset ==========="
