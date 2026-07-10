#!/bin/bash
# Crea 2 sessioni tmux e lancia i 2 run su GPU separate:
#   sim   -> GPU 1: object-scaling 5000 oggetti x 100 pose (8 worker), resumable
#   train -> GPU 0: WFN (aspetta che il VHACD finisca -> GPU0 libera, poi allena), resumable
# Eseguibile da shell normale O da dentro tmux (new-session -d non annida).
# Uso:  bash launch_runs.sh
ML=/path/to/material-aware-grasping
cd "$ML"

tmux kill-session -t sim   2>/dev/null
tmux kill-session -t train 2>/dev/null

# --- SIM su GPU 1 (parte subito; il VHACD e' quasi tutto in cache) ---
tmux new-session -d -s sim
tmux send-keys -t sim "cd $ML && CUDA_VISIBLE_DEVICES=1 bash run_objscale.sh 5000 8" Enter

# --- TRAIN su GPU 0 (aspetta man.csv = VHACD finito -> niente conflitto OpenCL su GPU0) ---
tmux new-session -d -s train
tmux send-keys -t train "cd $ML && echo 'aspetto VHACD (man.csv)...' && while [ ! -f cache/_objscale/man.csv ]; do sleep 10; done && echo 'VHACD ok -> parte la rete' && mkdir -p outputs/p2_wfn_vraw && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. .venv/bin/python -u -m src.experiments.run_candidateC --base cache/resim_pose_big/base_grasps_sim.csv --physics cache/resim_pose_big/physics_table.json --sim-labels cache/resim_pose_big/sim_labels.npy --materials-json cache/resim_pose_big/materials.json --pose-csv cache/resim_pose_big/grasp_pose.csv --pointnet --strong --canon --pose --n-points 1024 --wfn --variants Vraw_scalars --max-grasps 0 --epochs 20 --seeds 42 --kfolds 10 --ignore-frozen-folds --protocol kfold --device cuda --amp --out outputs/p2_wfn_vraw 2>&1 | tee -a outputs/p2_wfn_vraw/run.log" Enter

echo "=== 2 run lanciati in tmux ==="
echo "  SIM   (GPU1):  tmux attach -t sim"
echo "  TRAIN (GPU0):  tmux attach -t train    (parte dopo il VHACD, ~1-2 min)"
echo "  staccarsi da una sessione: Ctrl-b poi d"
echo "  lista sessioni: tmux ls"
