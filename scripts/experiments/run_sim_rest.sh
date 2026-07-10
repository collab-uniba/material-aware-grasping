#!/bin/bash
# Simula gli oggetti VHACD-pronti ANCORA NON simulati, su 2 GPU in parallelo.
# Auto-rileva i restanti (VHACD-ready meno quelli gia' in cache/resim_sim2gpu_*/pose_big).
# -> cache/resim_sim2gpu_C (GPU0) + cache/resim_sim2gpu_D (GPU1).
# Per arrivare a 7874: prima  PYTHONPATH=. .venv/bin/python scripts/gen_vhacd_missing.py --workers 16
#   (~37 min CPU, GPU libere), poi rilancia questo (trovera' anche i nuovi VHACD).
# Uso:  bash run_sim_rest.sh
set -u
ML=/path/to/material-aware-grasping
cd "$ML"

# 1) calcola i restanti e splitta in 2 liste contatti (C=GPU0, D=GPU1)
.venv/bin/python - <<'PY' 2>&1 | grep -v Warning
import os, glob, pandas as pd
cc = pd.read_csv('cache/contact_full/grasp_contact_full.csv')
cc['mesh_hash'] = cc['mesh_hash'].astype(str)
cc = cc[(cc.contact_found == True) & (cc.n_contacts == 2)]            # noqa: E712
have = set(f[:-len('_vhacd.obj')] for f in os.listdir('cache/vhacd') if f.endswith('_vhacd.obj'))
cc = cc[cc.mesh_hash.isin(have)]
done = set()
for d in glob.glob('cache/resim_sim2gpu_*') + ['cache/resim_pose_big']:
    f = d + '/base_grasps_sim.csv'
    if os.path.isfile(f):
        done |= set(pd.read_csv(f, usecols=['mesh_hash']).mesh_hash.astype(str).unique())
rem = [h for h in cc.mesh_hash.drop_duplicates() if h not in done]
if not rem:
    print('NIENTE da fare: tutti gli oggetti VHACD-ready sono gia simulati.'); raise SystemExit(0)
half = len(rem) // 2
C, D = set(rem[:half]), set(rem[half:])
os.makedirs('cache/_sim2gpu', exist_ok=True)
cc[cc.mesh_hash.isin(C)].to_csv('cache/_sim2gpu/ccC.csv', index=False)
cc[cc.mesh_hash.isin(D)].to_csv('cache/_sim2gpu/ccD.csv', index=False)
print(f'restanti {len(rem)} -> C={len(C)} (GPU0)  D={len(D)} (GPU1)')
PY
[ -f cache/_sim2gpu/ccC.csv ] || { echo "niente da simulare -> esco"; exit 0; }

# 2) due build, una per GPU
tmux kill-session -t simC 2>/dev/null; tmux new-session -d -s simC
tmux send-keys -t simC "cd $ML && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. .venv/bin/python -u -m src.experiments.resim_v2_mjx build --n-objects 99999 --grasps 80 --grip-force 11 --grasp-list '' --contact-csv cache/_sim2gpu/ccC.csv --out cache/resim_sim2gpu_C 2>&1 | tee outputs/sim2gpu_C.log" Enter
tmux kill-session -t simD 2>/dev/null; tmux new-session -d -s simD
tmux send-keys -t simD "cd $ML && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. .venv/bin/python -u -m src.experiments.resim_v2_mjx build --n-objects 99999 --grasps 80 --grip-force 11 --grasp-list '' --contact-csv cache/_sim2gpu/ccD.csv --out cache/resim_sim2gpu_D 2>&1 | tee outputs/sim2gpu_D.log" Enter

echo "=== sim restanti lanciata su 2 GPU ==="
echo "  GPU0: tmux attach -t simC  (log outputs/sim2gpu_C.log)"
echo "  GPU1: tmux attach -t simD  (log outputs/sim2gpu_D.log)"
echo "  a fine, il merge (scripts/merge_combined.py) includera' anche C+D automaticamente."
