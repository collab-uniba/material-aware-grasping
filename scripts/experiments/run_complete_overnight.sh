#!/bin/bash
# COMPLETE-DATA overnight pipeline: simula le pose NUOVE -> pacchetto -> allena la
# rete novelty (WFN) sul DATO COMPLETO (~150k prese, ~225/oggetto, 19 materiali reali).
# Auto-verifica ogni stadio (smoke-gate); se uno fallisce, si ferma pulito senza
# sprecare le ore. Lancia con:  bash run_complete_overnight.sh
set -u
cd /path/to/material-aware-grasping
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
LOG=outputs/complete_overnight.log
mkdir -p outputs
echo "[chain] START $(date)" | tee -a "$LOG"

# 0) aspetta che P0 liberi la GPU
echo "[chain] aspetto P0..." | tee -a "$LOG"
while [ ! -f outputs/p0_fulldata_confound/results_seeds42.json ]; do sleep 120; done
sleep 120
echo "[chain] P0 finito, GPU libera $(date)" | tee -a "$LOG"

# 1) SMOKE sim (2 oggetti) — verifica il path --contact-csv PRIMA della sim lunga
echo "[chain] sim smoke (2 obj)..." | tee -a "$LOG"
.venv/bin/python -u -m src.experiments.resim_v2_mjx build \
  --n-objects 2 --grasps 200 --grip-force 11 --grasp-list "" \
  --contact-csv cache/contact_full_big/grasp_contact_full.csv \
  --out cache/_sim_smoke >> "$LOG" 2>&1
if [ ! -f cache/_sim_smoke/sim_labels.npy ]; then
  echo "[chain] !!! SIM SMOKE FALLITO — mi fermo (controlla $LOG)" | tee -a "$LOG"; exit 1
fi
echo "[chain] sim smoke OK" | tee -a "$LOG"

# 2) SIM COMPLETA delle pose nuove (~6-10h GPU)
echo "[chain] sim completa pose nuove $(date)..." | tee -a "$LOG"
.venv/bin/python -u -m src.experiments.resim_v2_mjx build \
  --n-objects 1000 --grasps 300 --grip-force 11 --grasp-list "" \
  --contact-csv cache/contact_full_big/grasp_contact_full.csv \
  --out cache/resim_pose_big 2>&1 | tee -a "$LOG"
if [ ! -f cache/resim_pose_big/sim_labels.npy ]; then
  echo "[chain] !!! SIM COMPLETA FALLITA — mi fermo" | tee -a "$LOG"; exit 1
fi
echo "[chain] sim completa fatta $(date)" | tee -a "$LOG"

# 3) PACCHETTO: pose 6-DoF + materials.json (CPU, veloce)
echo "[chain] packaging (pose + materials)..." | tee -a "$LOG"
PYTHONPATH=. .venv/bin/python -u -m src.data.build_complete_package \
  --src cache/resim_pose_big 2>&1 | tee -a "$LOG"
if [ ! -f cache/resim_pose_big/grasp_pose.csv ]; then
  echo "[chain] !!! PACKAGING FALLITO — mi fermo" | tee -a "$LOG"; exit 1
fi

# 4) TRENO: rete novelty WFN sul DATO COMPLETO (fold ricalcolati internamente)
echo "[chain] TRAIN WFN su DATO COMPLETO $(date)..." | tee -a "$LOG"
mkdir -p outputs/p2_wfn_complete
PYTHONPATH=. .venv/bin/python -u -m src.experiments.run_candidateC \
  --base cache/resim_pose_big/base_grasps_sim.csv \
  --physics cache/resim_pose_big/physics_table.json \
  --sim-labels cache/resim_pose_big/sim_labels.npy \
  --materials-json cache/resim_pose_big/materials.json \
  --pose-csv cache/resim_pose_big/grasp_pose.csv \
  --pointnet --strong --canon --pose --n-points 1024 \
  --wfn --variants Vraw_scalars NONE \
  --max-grasps 0 --epochs 20 --seeds 42 --kfolds 10 --ignore-frozen-folds \
  --protocol kfold --device cuda --amp \
  --out outputs/p2_wfn_complete 2>&1 | tee outputs/p2_wfn_complete/run.log
echo "[chain] === TUTTO FATTO $(date) — vedi outputs/p2_wfn_complete/run.log ===" | tee -a "$LOG"
