#!/bin/bash
# Come scale_data_overnight ma VELOCE: 3 processi sim per GPU (riempie i buchi CPU/GPU).
# 1 processo/GPU = 34% util; 3/GPU -> ~95% util -> ~2.5-3x throughput.
# Fasi: pulizia -> [VHACD opz.] -> split in 6 shard (3/GPU) -> 6 sim -> wait -> merge -> pacchetto.
# Knob:  NPG=3 (processi per GPU, default 3)   SKIP_VHACD=1 (salta VHACD)
# Lancia:  tmux new-session -d -s scale "bash scale_data_fast.sh"
set -u
ML=/path/to/material-aware-grasping
cd "$ML"
NPG=${NPG:-3}
# core CPU per processo (prep mesh/BLAS). NPG processi/GPU * 2 GPU * OMP = core usati.
export OMP_NUM_THREADS=${OMP:-3} OPENBLAS_NUM_THREADS=${OMP:-3} MKL_NUM_THREADS=${OMP:-3}
LOG=outputs/scale_data.log
mkdir -p outputs
exec > >(tee -a "$LOG") 2>&1
echo "================ SCALE-FAST START $(date)  (NPG=$NPG processi/GPU) ================"

pkill -f 'resim_v2_mjx build' 2>/dev/null; pkill -f run_candidateC 2>/dev/null; sleep 4

if [ "${SKIP_VHACD:-0}" != "1" ]; then
  echo "[vhacd] $(date)"; PYTHONPATH=. .venv/bin/python scripts/gen_vhacd_missing.py --workers 16 || echo "[vhacd] warn"
fi

# --- split dei restanti in 2*NPG shard ---
echo "[split] $(date)"
NPG=$NPG .venv/bin/python - <<'PY' 2>&1 | grep -v Warning
import os, glob, pandas as pd
NPG=int(os.environ.get('NPG','3')); NSH=2*NPG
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
sh={h:i%NSH for i,h in enumerate(rem)}
for i in range(NSH):
    cc[cc.mesh_hash.map(sh)==i].to_csv(f'cache/_sim2gpu/fast{i}.csv',index=False)
print(f'restanti {len(rem)} -> {NSH} shard (~{len(rem)//NSH}/shard), {NPG} per GPU')
PY

# --- lancia NPG sim su GPU0 (shard 0..NPG-1) e NPG su GPU1 (shard NPG..2NPG-1) ---
# --grasp-list __SAMPLE__ = file inesistente -> resim CAMPIONA dalla contact-csv
# (NON usare '' : dentro bash -c '...' collassa e rompe gli argomenti)
B="--n-objects 99999 --grasps 80 --grip-force 11 --grasp-list __SAMPLE__"
tmux kill-session -t simG0 2>/dev/null; tmux new-session -d -s simG0
tmux send-keys -t simG0 "cd $ML && seq 0 $((NPG-1)) | xargs -P $NPG -I {} bash -c 'CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. .venv/bin/python -u -m src.experiments.resim_v2_mjx build $B --contact-csv cache/_sim2gpu/fast{}.csv --out cache/resim_sim2gpu_f{} > outputs/sim_fast{}.log 2>&1' && echo G0-DONE" Enter
tmux kill-session -t simG1 2>/dev/null; tmux new-session -d -s simG1
tmux send-keys -t simG1 "cd $ML && seq $NPG $((2*NPG-1)) | xargs -P $NPG -I {} bash -c 'CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. .venv/bin/python -u -m src.experiments.resim_v2_mjx build $B --contact-csv cache/_sim2gpu/fast{}.csv --out cache/resim_sim2gpu_f{} > outputs/sim_fast{}.log 2>&1' && echo G1-DONE" Enter

# --- aspetta tutti i 2*NPG shard (stampa ETA di ogni shard ogni 2 min) ---
NSH=$((2*NPG))
echo "[wait] aspetto $NSH shard (ETA per-shard ogni 2 min; tmux attach -t scale per vederlo)..."
while true; do
  ok=0; for i in $(seq 0 $((NSH-1))); do [ -f "cache/resim_sim2gpu_f$i/sim_labels.npy" ] && ok=$((ok+1)); done
  R=$(pgrep -fc 'resim_v2_mjx build' 2>/dev/null || echo 0)
  echo "================ $(date '+%H:%M:%S')  |  $ok/$NSH shard FINITI  |  $R sim attive ================"
  for i in $(seq 0 $((NSH-1))); do
    if [ -f "cache/resim_sim2gpu_f$i/sim_labels.npy" ]; then
      printf "  fast%s: ✓ FATTO\n" "$i"
    else
      line=$(grep -E '/.*objs' "outputs/sim_fast$i.log" 2>/dev/null | tail -1)
      printf "  fast%s: %s\n" "$i" "${line:-warmup (nessun ETA ancora)}"
    fi
  done
  if [ "$ok" = "$NSH" ]; then echo "[wait] TUTTI finiti $(date)"; break; fi
  if [ "$R" = 0 ]; then echo "[wait] nessuna sim attiva -> procedo (fatti $ok/$NSH) $(date)"; break; fi
  sleep 120
done

# --- merge + pacchetto ---
echo "[merge] $(date)"; PYTHONPATH=. .venv/bin/python scripts/merge_combined.py || { echo "[merge] FALLITO"; exit 1; }
echo "[pkg] $(date)"; PYTHONPATH=. .venv/bin/python -m src.data.build_complete_package --src cache/resim_combined || { echo "[pkg] FALLITO"; exit 1; }
echo "================ SCALE-FAST FINE $(date) ================"
echo ">>> DATO PRONTO in cache/resim_combined/  -> ora lancia TU il train (vedi comando nel registro)"
