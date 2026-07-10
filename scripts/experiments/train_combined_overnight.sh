#!/bin/bash
# OVERNIGHT: aspetta che le 2 sim (simA GPU0 + simB GPU1) finiscano, poi:
#   1) unisce A + B + 665  -> cache/resim_combined
#   2) costruisce il pacchetto (pose + materiali)
#   3) allena la WFN PER BENE sul dato combinato (10 fold, ricetta vincente)
#   4) stampa il risultato finale
# Logga TUTTO in outputs/combined_overnight.log (cosi' domattina trovi tutto).
# Lancialo in una sessione tmux dedicata (vedi comando che ti do).
set -u
ML=/path/to/material-aware-grasping
cd "$ML"
LOG=outputs/combined_overnight.log
mkdir -p outputs
exec > >(tee -a "$LOG") 2>&1
echo ""
echo "================ OVERNIGHT START $(date) ================"

# --- 1) ASPETTA le due sim ---
echo "[wait] aspetto simA (cache/resim_sim2gpu_A) + simB (cache/resim_sim2gpu_B)..."
while true; do
  A=0; [ -f cache/resim_sim2gpu_A/sim_labels.npy ] && A=1
  B=0; [ -f cache/resim_sim2gpu_B/sim_labels.npy ] && B=1
  R=$(pgrep -fc 'resim_v2_mjx build' 2>/dev/null || echo 0)
  if [ "$A" = 1 ] && [ "$B" = 1 ]; then echo "[wait] ENTRAMBE finite $(date)"; break; fi
  if [ "$R" = 0 ]; then echo "[wait] nessun resim attivo -> procedo con quel che c'e' (A=$A B=$B) $(date)"; break; fi
  sleep 120
done

# --- 2) MERGE A + B + 665 ---
echo ""; echo "[merge] $(date)"
PYTHONPATH=. .venv/bin/python scripts/merge_combined.py || { echo "[merge] FALLITO -> stop"; exit 1; }

# --- 3) PACCHETTO (pose 6-DoF + materials.json) ---
echo ""; echo "[pkg] $(date)"
PYTHONPATH=. .venv/bin/python -m src.data.build_complete_package --src cache/resim_combined \
  || { echo "[pkg] FALLITO -> stop"; exit 1; }

# --- 4) TRAIN WFN per bene sul dato combinato (GPU0; le 2 GPU ora sono libere) ---
echo ""; echo "[train] $(date)  -> outputs/p3_wfn_combined"
mkdir -p outputs/p3_wfn_combined
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. .venv/bin/python -u -m src.experiments.run_candidateC \
  --base cache/resim_combined/base_grasps_sim.csv \
  --physics cache/resim_combined/physics_table.json \
  --sim-labels cache/resim_combined/sim_labels.npy \
  --materials-json cache/resim_combined/materials.json \
  --pose-csv cache/resim_combined/grasp_pose.csv \
  --pointnet --strong --canon --pose --n-points 1024 \
  --wfn --variants Vraw_scalars \
  --max-grasps 0 --epochs 20 --seeds 42 --kfolds 10 --ignore-frozen-folds \
  --protocol kfold --device cuda --amp \
  --out outputs/p3_wfn_combined
TRAIN_RC=$?

echo ""; echo "================ OVERNIGHT FINE $(date) (train rc=$TRAIN_RC) ================"
if [ -f outputs/p3_wfn_combined/results_seeds42.json ]; then
  echo ">>> RISULTATO WFN su dato COMBINATO:"
  .venv/bin/python -c "import json; k=json.load(open('outputs/p3_wfn_combined/results_seeds42.json'))['kfold']['Vraw_scalars']; print(f\"    AUROC={k['auroc']:.4f}  bacc={k['bacc']:.4f}  (vs alberi 0.839/0.739, vs WFN-665 0.8417/0.7622)\")"
else
  echo ">>> train non completato: vedi outputs/p3_wfn_combined/run.log (e' resumable: rilancia lo stesso comando)"
fi
