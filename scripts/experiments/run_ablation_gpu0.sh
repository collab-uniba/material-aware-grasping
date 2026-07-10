#!/bin/bash
# Ablation EXOTIC (#9) — 4 bracci SEQUENZIALI su GPU0 (GPU1 occupata dalla LOMO).
# Su resim_combined (stesso dato dell'headline 0.8567) -> Δ confrontabili.
# Ogni braccio: 10 fold, restart-safe (kfold_ckpt), salva dec+pool+11 metriche.
# Uso:  bash run_ablation_gpu0.sh           # combined (7806), ~28h
#       DATA=cache/resim_pose_big bash run_ablation_gpu0.sh   # 665, ~11h (ref 0.8417)
set -u
ML=/path/to/material-aware-grasping
cd "$ML"
DATA=${DATA:-cache/resim_combined}
GPU=${GPU:-0}                                  # GPU=1 per girare su GPU1
PY=".venv/bin/python -u -m src.experiments.run_candidateC"
C="--base $DATA/base_grasps_sim.csv --physics $DATA/physics_table.json --sim-labels $DATA/sim_labels.npy --materials-json $DATA/materials.json --pose-csv $DATA/grasp_pose.csv --pointnet --strong --canon --pose --n-points 1024 --wfn --max-grasps 0 --epochs 20 --seeds 42 --kfolds 10 --ignore-frozen-folds --protocol kfold --device cuda --amp"

# pulisce i checkpoint vecchi (avevano fold senza dec/pool) -> ripartenza pulita
rm -rf outputs/abl_noPLR outputs/abl_noGEOM outputs/abl_noRECIPE outputs/abl_noMAT

run () { mkdir -p "$2"; echo "=== $2 (GPU$GPU) $(date) ==="; CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=. $PY $C $1 --out "$2" 2>&1 | tee -a "$2/run.log"; }
run "--variants Vraw_scalars --wfn-no-plr"    outputs/abl_noPLR     # -PLR  (MLP su scalari grezzi)
run "--variants Vraw_scalars --wfn-no-geom"   outputs/abl_noGEOM    # -geometria (solo tabellare)
run "--variants Vraw_scalars --no-early-stop" outputs/abl_noRECIPE  # -ricetta (no early-stop)
run "--variants NONE"                         outputs/abl_noMAT     # -materiale (floor geometria)
echo "=== ABLATION FINITA $(date) -> bash collect_ablation.sh ==="
