#!/bin/bash
# ===========================================================================
# A1 — alberi tabellari (XGBoost + LightGBM) su resim_combined, TUTTE le 13.3M
# righe, KFOLD 10 fold. CPU (26 core). Preprocessing SPARSE (one-hot sparso +
# ColumnTransformer sparse_threshold=1.0) -> sta in RAM (~30 GB di picco, niente
# OOM). Doppia metrica: pooled (roc_auc) + decisive (dec_roc_auc) per fold.
#
# USO (in tmux):   bash run_a1_combined.sh
#
# Controllo all'avvio:
#   - deve stampare:  [A1] preprocessing -> SPARSE (... sparse_threshold=1.0)
#   - poi:            [A1-resim] rows=13,325,080 ...
# ===========================================================================
set -u
cd /path/to/material-aware-grasping

OMP_NUM_THREADS=26 OPENBLAS_NUM_THREADS=26 MKL_NUM_THREADS=26 \
PYTHONPATH=. .venv/bin/python -u -m src.experiments.run_a1_tabular \
  --resim-pkg data/processed/resim_combined \
  --protocol kfold \
  --models xgboost lightgbm \
  --seeds 42 \
  --n-jobs 26 \
  --out outputs/a1_resim_combined \
  2>&1 | tee outputs/a1_resim_combined.log
