#!/bin/bash
# Ablation EXOTIC su NUVOLE PIENE (1024_raw sistemata) — 4 bracci SEQUENZIALI.
# Va in cartelle *_fixed: NON tocca gli originali, NIENTE rm.
# Uso:  GPU=1 bash run_ablation_fixed.sh      (scegli la GPU libera)
set -u
ML=/path/to/material-aware-grasping
cd "$ML"
GPU=${GPU:-1}
DATA=cache/resim_combined
PY=".venv/bin/python -u -m src.experiments.run_candidateC"
C="--base $DATA/base_grasps_sim.csv --physics $DATA/physics_table.json --sim-labels $DATA/sim_labels.npy --materials-json $DATA/materials.json --pose-csv $DATA/grasp_pose.csv --pointnet --strong --canon --pose --n-points 1024 --wfn --max-grasps 0 --epochs 20 --seeds 42 --kfolds 10 --ignore-frozen-folds --protocol kfold --device cuda --amp"

run () { mkdir -p "$2"; echo "=== $2 (GPU$GPU) $(date) ==="; CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=. $PY $C $1 --out "$2" 2>&1 | tee -a "$2/run.log"; }
run "--variants Vraw_scalars --wfn-no-plr"    outputs/abl_noPLR_fixed
run "--variants Vraw_scalars --wfn-no-geom"   outputs/abl_noGEOM_fixed
run "--variants Vraw_scalars --no-early-stop" outputs/abl_noRECIPE_fixed
run "--variants NONE"                         outputs/abl_noMAT_fixed
echo "=== ABLATION FIXED FINITA $(date) ==="
