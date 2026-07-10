#!/bin/bash
# UN COMANDO -> risultato EXOTIC sul dataset COMPLETO (fino a 7874 oggetti).
# Fasi (sequenziali, loggate in outputs/scale_full.log):
#   0) ferma sim/train vecchi
#   1) VHACD dei mancanti (CPU)            -> rende simulabili tutti i 7874
#   2) split restanti C(GPU0)/D(GPU1)
#   3) 2 sim in parallelo su 2 GPU         -> cache/resim_sim2gpu_C/_D
#   4) aspetta che finiscano
#   5) merge 665+A+B+C+D                    -> cache/resim_combined
#   6) pacchetto (pose+materiali)
#   7) train EXOTIC (10 fold)              -> outputs/p4_exotic_full
#   8) stampa il risultato finale
# Salta il VHACD (fermati a 5634, ~10h meno) con:  SKIP_VHACD=1 bash scale_full_overnight.sh
# Lancia in tmux:  tmux new-session -d -s scale "bash scale_full_overnight.sh"
set -u
ML=/path/to/material-aware-grasping
cd "$ML"
LOG=outputs/scale_full.log
mkdir -p outputs
exec > >(tee -a "$LOG") 2>&1
echo "================ SCALE-FULL START $(date) ================"

# --- 0) pulizia ---
pkill -f 'resim_v2_mjx build' 2>/dev/null; pkill -f run_candidateC 2>/dev/null; sleep 4

# --- 1) VHACD mancanti (CPU, ~37min; -> 7874 simulabili) ---
if [ "${SKIP_VHACD:-0}" != "1" ]; then
  echo "[vhacd] $(date)"
  PYTHONPATH=. .venv/bin/python scripts/gen_vhacd_missing.py --workers 16 || echo "[vhacd] warn: continuo coi VHACD esistenti"
fi

# --- 2) split dei restanti VHACD-ready non ancora simulati ---
echo "[split] $(date)"
.venv/bin/python - <<'PY' 2>&1 | grep -v Warning
import os, glob, pandas as pd
cc = pd.read_csv('cache/contact_full/grasp_contact_full.csv'); cc['mesh_hash']=cc['mesh_hash'].astype(str)
cc = cc[(cc.contact_found==True)&(cc.n_contacts==2)]
have = set(f[:-len('_vhacd.obj')] for f in os.listdir('cache/vhacd') if f.endswith('_vhacd.obj'))
cc = cc[cc.mesh_hash.isin(have)]
done=set()
for d in glob.glob('cache/resim_sim2gpu_*')+['cache/resim_pose_big']:
    f=d+'/base_grasps_sim.csv'
    if os.path.isfile(f): done|=set(pd.read_csv(f,usecols=['mesh_hash']).mesh_hash.astype(str).unique())
rem=[h for h in cc.mesh_hash.drop_duplicates() if h not in done]
os.makedirs('cache/_sim2gpu',exist_ok=True)
half=len(rem)//2
cc[cc.mesh_hash.isin(set(rem[:half]))].to_csv('cache/_sim2gpu/ccC.csv',index=False)
cc[cc.mesh_hash.isin(set(rem[half:]))].to_csv('cache/_sim2gpu/ccD.csv',index=False)
print(f'restanti {len(rem)} -> C={half} (GPU0)  D={len(rem)-half} (GPU1)')
PY

# --- 3) 2 sim su 2 GPU (background in tmux) ---
if [ -s cache/_sim2gpu/ccC.csv ] && [ "$(wc -l < cache/_sim2gpu/ccC.csv)" -gt 1 ]; then
  echo "[sim] lancio 2 GPU $(date)"
  tmux kill-session -t simC 2>/dev/null; tmux new-session -d -s simC
  tmux send-keys -t simC "cd $ML && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. .venv/bin/python -u -m src.experiments.resim_v2_mjx build --n-objects 99999 --grasps 80 --grip-force 11 --grasp-list '' --contact-csv cache/_sim2gpu/ccC.csv --out cache/resim_sim2gpu_C 2>&1 | tee outputs/sim2gpu_C.log" Enter
  tmux kill-session -t simD 2>/dev/null; tmux new-session -d -s simD
  tmux send-keys -t simD "cd $ML && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. .venv/bin/python -u -m src.experiments.resim_v2_mjx build --n-objects 99999 --grasps 80 --grip-force 11 --grasp-list '' --contact-csv cache/_sim2gpu/ccD.csv --out cache/resim_sim2gpu_D 2>&1 | tee outputs/sim2gpu_D.log" Enter

  # --- 4) aspetta che finiscano ---
  echo "[wait] aspetto simC + simD..."
  while true; do
    C=0; [ -f cache/resim_sim2gpu_C/sim_labels.npy ] && C=1
    D=0; [ -f cache/resim_sim2gpu_D/sim_labels.npy ] && D=1
    R=$(pgrep -fc 'resim_v2_mjx build' 2>/dev/null || echo 0)
    if [ "$C" = 1 ] && [ "$D" = 1 ]; then echo "[wait] ENTRAMBE finite $(date)"; break; fi
    if [ "$R" = 0 ]; then echo "[wait] nessun resim attivo -> procedo (C=$C D=$D) $(date)"; break; fi
    sleep 120
  done
else
  echo "[sim] niente da simulare (gia' tutto fatto) -> vado al merge"
fi

# --- 5) merge TUTTO (665+A+B+C+D) ---
echo "[merge] $(date)"
PYTHONPATH=. .venv/bin/python scripts/merge_combined.py || { echo "[merge] FALLITO"; exit 1; }

# --- 6) pacchetto pose+materiali ---
echo "[pkg] $(date)"
PYTHONPATH=. .venv/bin/python -m src.data.build_complete_package --src cache/resim_combined || { echo "[pkg] FALLITO"; exit 1; }

# --- 7) train EXOTIC sul dato COMPLETO ---
echo "[train] $(date) -> outputs/p4_exotic_full"
mkdir -p outputs/p4_exotic_full
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. .venv/bin/python -u -m src.experiments.run_candidateC \
  --base cache/resim_combined/base_grasps_sim.csv --physics cache/resim_combined/physics_table.json \
  --sim-labels cache/resim_combined/sim_labels.npy --materials-json cache/resim_combined/materials.json \
  --pose-csv cache/resim_combined/grasp_pose.csv \
  --pointnet --strong --canon --pose --n-points 1024 --wfn --variants Vraw_scalars \
  --max-grasps 0 --epochs 20 --seeds 42 --kfolds 10 --ignore-frozen-folds \
  --protocol kfold --device cuda --amp --out outputs/p4_exotic_full

echo "================ SCALE-FULL FINE $(date) ================"
if [ -f outputs/p4_exotic_full/results_seeds42.json ]; then
  .venv/bin/python -c "import json;k=json.load(open('outputs/p4_exotic_full/results_seeds42.json'))['kfold']['Vraw_scalars'];print(f'>>> EXOTIC su TUTTO: AUROC={k[\"auroc\"]:.4f} bacc={k[\"bacc\"]:.4f}  (665=0.8417, 3405=0.8561, alberi=0.839)')"
else
  echo ">>> train non completato: outputs/p4_exotic_full/run.log (resumable: rilancia)"
fi
