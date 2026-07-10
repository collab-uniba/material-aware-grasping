#!/bin/bash
# LOMO (leave-one-real-material-out) della WFN = asse ZERO-SHOT (materiale mai visto).
# Confronto target: alberi-LOMO AUROC 0.818 / bacc ~0.74.
# Variants: NONE (blind, niente materiale) vs Vraw_scalars (WFN piena) -> il gap = quanto
#   il materiale aiuta a generalizzare a un materiale MAI visto.
#
# Uso:   bash run_lomo_wfn.sh                       # dato combinato (3665 ogg) su GPU0, ~13h
#        DATA=cache/resim_pose_big bash run_lomo_wfn.sh   # 665 ogg, piu' veloce ~5h
#        GPU=1 bash run_lomo_wfn.sh                 # su GPU1
set -u
ML=/path/to/material-aware-grasping
cd "$ML"
DATA=${DATA:-cache/resim_combined}
GPU=${GPU:-0}
OUT=outputs/wfn_lomo_$(basename "$DATA")
mkdir -p "$OUT"
echo "[lomo] dato=$DATA  GPU=$GPU  out=$OUT  $(date)"
CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=. .venv/bin/python -u -m src.experiments.run_candidateC \
  --base "$DATA/base_grasps_sim.csv" --physics "$DATA/physics_table.json" \
  --sim-labels "$DATA/sim_labels.npy" --materials-json "$DATA/materials.json" \
  --pose-csv "$DATA/grasp_pose.csv" \
  --pointnet --strong --canon --pose --n-points 1024 \
  --wfn --variants NONE Vraw_scalars \
  --max-grasps 0 --epochs 20 --seeds 42 --kfolds 10 --ignore-frozen-folds \
  --protocol lomo --device cuda --amp \
  --out "$OUT" 2>&1 | tee -a "$OUT/run.log"
echo "[lomo] FINE $(date) -> $OUT/results_seeds42.json"
