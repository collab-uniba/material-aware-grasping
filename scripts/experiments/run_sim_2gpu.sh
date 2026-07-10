#!/bin/bash
# Simula N oggetti su DUE GPU in parallelo (N/2 ciascuna). Due processi INDIPENDENTI
# (oggetti diversi) -> niente NCCL/comunicazione -> gira sulla vGPU. ~dimezza il tempo.
# Da lanciare quando ENTRAMBE le GPU sono libere (es. a train finito).
# Uso:  bash run_sim_2gpu.sh           # 3000 oggetti (1500+1500)
#       bash run_sim_2gpu.sh 4000      # 4000 (2000+2000)
set -u
ML=/path/to/material-aware-grasping
cd "$ML"
N=${1:-3000}; HALF=$((N/2))

# 1) split degli oggetti VHACD-pronti in 2 liste contatti (A=GPU0, B=GPU1)
N=$N HALF=$HALF .venv/bin/python - <<'PY'
import pandas as pd, os
N = int(os.environ['N']); HALF = int(os.environ['HALF'])
cc = pd.read_csv('cache/contact_full/grasp_contact_full.csv')
cc['mesh_hash'] = cc['mesh_hash'].astype(str)
cc = cc[(cc.contact_found == True) & (cc.n_contacts == 2)]            # noqa: E712
have = set(f[:-len('_vhacd.obj')] for f in os.listdir('cache/vhacd') if f.endswith('_vhacd.obj'))
cc = cc[cc.mesh_hash.isin(have)]
objs = list(cc.mesh_hash.drop_duplicates())[:N]
A, B = set(objs[:HALF]), set(objs[HALF:])
os.makedirs('cache/_sim2gpu', exist_ok=True)
cc[cc.mesh_hash.isin(A)].to_csv('cache/_sim2gpu/ccA.csv', index=False)
cc[cc.mesh_hash.isin(B)].to_csv('cache/_sim2gpu/ccB.csv', index=False)
print(f'split: A={len(A)} oggetti (GPU0) | B={len(B)} oggetti (GPU1)')
PY

# 2) due build, una per GPU, in 2 sessioni tmux (log a schermo + ETA)
tmux kill-session -t simA 2>/dev/null; tmux kill-session -t simB 2>/dev/null
tmux new-session -d -s simA
tmux send-keys -t simA "cd $ML && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. .venv/bin/python -u -m src.experiments.resim_v2_mjx build --n-objects 99999 --grasps 80 --grip-force 11 --grasp-list '' --contact-csv cache/_sim2gpu/ccA.csv --out cache/resim_sim2gpu_A 2>&1 | tee outputs/sim2gpu_A.log" Enter
tmux new-session -d -s simB
tmux send-keys -t simB "cd $ML && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. .venv/bin/python -u -m src.experiments.resim_v2_mjx build --n-objects 99999 --grasps 80 --grip-force 11 --grasp-list '' --contact-csv cache/_sim2gpu/ccB.csv --out cache/resim_sim2gpu_B 2>&1 | tee outputs/sim2gpu_B.log" Enter

echo "=== 2 sim lanciate su 2 GPU ($HALF + $HALF oggetti) ==="
echo "  GPU0:  tmux attach -t simA   (log: outputs/sim2gpu_A.log)"
echo "  GPU1:  tmux attach -t simB   (log: outputs/sim2gpu_B.log)"
echo "  ognuna ~10h con ETA a schermo. A fine, unisci i 2 output (te lo do dopo)."
