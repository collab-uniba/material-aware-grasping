#!/bin/bash
# ABLATION della WFN (kfold): spegne UN componente alla volta per dimostrare PERCHE' vince.
# Reference (FULL WFN, gia' calcolato):
#   665 ogg  -> outputs/p2_wfn_vraw   (AUROC 0.8417 / bacc 0.7622)
#   3665 ogg -> outputs/p3_wfn_combined (AUROC 0.8561 / bacc 0.7652)
# 4 bracci su 2 GPU (2 ciascuna, sequenziali):
#   -PLR       (--wfn-no-plr)      = trunk MLP su scalari grezzi (no embedding periodico)
#   -geometria (--wfn-no-geom)     = WFN solo-tabellare (niente nuvola)
#   -ricetta   (--no-early-stop)   = niente early-stop best-on-val
#   -materiale (--variants NONE)   = blind (niente rho,mu,e,H)
#
# Uso:   bash run_ablation_wfn.sh                         # 665 ogg (veloce ~5.5h/GPU), ref 0.8417
#        DATA=cache/resim_combined bash run_ablation_wfn.sh   # 3665 ogg (~14h/GPU), ref 0.8561
set -u
ML=/path/to/material-aware-grasping
cd "$ML"
DATA=${DATA:-cache/resim_pose_big}
PY=".venv/bin/python -u -m src.experiments.run_candidateC"
C="--base $DATA/base_grasps_sim.csv --physics $DATA/physics_table.json --sim-labels $DATA/sim_labels.npy --materials-json $DATA/materials.json --pose-csv $DATA/grasp_pose.csv --pointnet --strong --canon --pose --n-points 1024 --wfn --max-grasps 0 --epochs 20 --seeds 42 --kfolds 10 --ignore-frozen-folds --protocol kfold --device cuda --amp"
mkdir -p outputs/abl_noPLR outputs/abl_noGEOM outputs/abl_noRECIPE outputs/abl_noMAT

# --- GPU0: -PLR poi -geometria ---
tmux kill-session -t ablA 2>/dev/null; tmux new-session -d -s ablA
tmux send-keys -t ablA "cd $ML && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. $PY $C --variants Vraw_scalars --wfn-no-plr --out outputs/abl_noPLR 2>&1 | tee outputs/abl_noPLR/run.log && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. $PY $C --variants Vraw_scalars --wfn-no-geom --out outputs/abl_noGEOM 2>&1 | tee outputs/abl_noGEOM/run.log && echo ABLA-DONE" Enter

# --- GPU1: -ricetta poi -materiale ---
tmux kill-session -t ablB 2>/dev/null; tmux new-session -d -s ablB
tmux send-keys -t ablB "cd $ML && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. $PY $C --variants Vraw_scalars --no-early-stop --out outputs/abl_noRECIPE 2>&1 | tee outputs/abl_noRECIPE/run.log && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. $PY $C --variants NONE --out outputs/abl_noMAT 2>&1 | tee outputs/abl_noMAT/run.log && echo ABLB-DONE" Enter

echo "=== Ablation lanciata su 2 GPU (dato: $DATA) ==="
echo "  GPU0 (ablA): -PLR -> -geometria     | tmux attach -t ablA"
echo "  GPU1 (ablB): -ricetta -> -materiale | tmux attach -t ablB"
echo "  reference FULL: 665=outputs/p2_wfn_vraw (0.8417) / combined=outputs/p3_wfn_combined (0.8561)"
echo "  a fine, tabella: bash collect_ablation.sh"
