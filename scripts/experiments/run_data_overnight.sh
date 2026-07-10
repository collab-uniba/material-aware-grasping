#!/bin/bash
# SOLO DATO COMPLETO (niente training): aspetta P0 -> smoke sim -> sim completa
# delle 150k pose nuove x 19 materiali -> pacchetto (pose + materials.json).
# La rete la lanci TU domani (comando stampato alla fine + qui sotto).
# Lancia con:  bash run_data_overnight.sh
set -u
cd /path/to/material-aware-grasping
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
LOG=outputs/data_overnight.log
mkdir -p outputs
echo "[data] START $(date)" | tee -a "$LOG"

# 1) aspetta che P0 liberi la GPU
echo "[data] aspetto P0..." | tee -a "$LOG"
while [ ! -f outputs/p0_fulldata_confound/results_seeds42.json ]; do sleep 120; done
sleep 120
echo "[data] P0 finito, GPU libera $(date)" | tee -a "$LOG"

# 2) SMOKE sim (2 oggetti) — verifica il path --contact-csv PRIMA della sim lunga
echo "[data] sim smoke (2 obj)..." | tee -a "$LOG"
.venv/bin/python -u -m src.experiments.resim_v2_mjx build \
  --n-objects 2 --grasps 200 --grip-force 11 --grasp-list "" \
  --contact-csv cache/contact_full_big/grasp_contact_full.csv \
  --out cache/_sim_smoke >> "$LOG" 2>&1
if [ ! -f cache/_sim_smoke/sim_labels.npy ]; then
  echo "[data] !!! SIM SMOKE FALLITO — mi fermo (controlla $LOG)" | tee -a "$LOG"; exit 1
fi
echo "[data] sim smoke OK" | tee -a "$LOG"

# 3) SIM COMPLETA delle pose nuove (~4-5h GPU)
echo "[data] sim completa pose nuove $(date)..." | tee -a "$LOG"
.venv/bin/python -u -m src.experiments.resim_v2_mjx build \
  --n-objects 1000 --grasps 300 --grip-force 11 --grasp-list "" \
  --contact-csv cache/contact_full_big/grasp_contact_full.csv \
  --out cache/resim_pose_big 2>&1 | tee -a "$LOG"
if [ ! -f cache/resim_pose_big/sim_labels.npy ]; then
  echo "[data] !!! SIM COMPLETA FALLITA — mi fermo" | tee -a "$LOG"; exit 1
fi
echo "[data] sim completa fatta $(date)" | tee -a "$LOG"

# 4) PACCHETTO: pose 6-DoF + materials.json (CPU, veloce)
echo "[data] packaging (pose + materials)..." | tee -a "$LOG"
PYTHONPATH=. .venv/bin/python -u -m src.data.build_complete_package \
  --src cache/resim_pose_big 2>&1 | tee -a "$LOG"
if [ ! -f cache/resim_pose_big/grasp_pose.csv ]; then
  echo "[data] !!! PACKAGING FALLITO — mi fermo" | tee -a "$LOG"; exit 1
fi

echo "" | tee -a "$LOG"
echo "[data] === DATO COMPLETO PRONTO $(date) ===" | tee -a "$LOG"
echo "[data] pacchetto in: cache/resim_pose_big/" | tee -a "$LOG"
echo "[data] DOMANI allena la rete cosi:" | tee -a "$LOG"
cat <<'CMD' | tee -a "$LOG"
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
CMD
