#!/bin/bash
# ===========================================================================
# A2 — PointNet material-blind su resim_combined, TUTTE le 13.3M righe (10 fold)
# GPU0, con checkpoint/resume reboot-safe (kfold_ckpt.json + ckpt/fold*.pt).
#
# USO (dentro tmux):   bash run_a2_combined.sh
# Dopo un REBOOT:      rilancia IDENTICO -> riprende dai fold/epoche salvati.
#
# Controlli all'avvio:
#   - deve stampare:  [A2] device = cuda (NVIDIA H200-70C)
#   - deve stampare:  [A2] rows=13,325,080 ...   (se vedi ~629k, sono i default!)
# ===========================================================================
set -u
cd /path/to/material-aware-grasping

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. .venv/bin/python -u -m src.experiments.run_a2_pointnet \
  --dataprep data/processed/resim_combined \
  --variant strong --n-points 2048 \
  --folds 10 \
  --max-per-object 0 \
  --device cuda \
  --out outputs/a2_resim_combined \
  2>&1 | tee -a outputs/a2_resim_combined.log
