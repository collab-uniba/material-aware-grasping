#!/bin/bash
# Parallelizza la sim dei 3000 oggetti in 3 processi (riempiono i buchi GPU a
# vicenda -> ~2-3x). Ferma la sim singola attuale, sharda i contatti in 3,
# lancia 3 sim, poi merge. Convive con la rete (la rallenta un po', accettato).
# Lancia con:  bash run_obj3000_par3.sh
set -u
cd /path/to/material-aware-grasping
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
LOG=outputs/obj3000_par.log
mkdir -p outputs cache/_obj3000/par
echo "[par3] START $(date)" | tee -a "$LOG"

# 1) ferma la sim singola attuale (lo script non si auto-killa: il suo cmdline e' 'bash run_obj3000_par3.sh')
pkill -f 'resim_v2_mjx build'; sleep 4
echo "[par3] sim singola fermata" | tee -a "$LOG"

# 2) shard contatti in 3 (per oggetto)
.venv/bin/python - <<'PY' 2>&1 | tee -a "$LOG"
import pandas as pd, os
df = pd.read_csv('cache/contact_full_obj3000/grasp_contact_full.csv')
df['mesh_hash'] = df['mesh_hash'].astype(str)
objs = list(df['mesh_hash'].drop_duplicates())
shard = {h: i % 3 for i, h in enumerate(objs)}
for i in range(3):
    sub = df[df['mesh_hash'].map(shard) == i]
    sub.to_csv(f'cache/_obj3000/par/cc{i}.csv', index=False)
    print(f'[shard] cc{i}: {sub.mesh_hash.nunique()} oggetti, {len(sub)} prese')
PY

# 3) 3 sim in parallelo (output separati per chunk)
echo "[par3] 3 sim in parallelo $(date)..." | tee -a "$LOG"
seq 0 2 | xargs -P 3 -I {} .venv/bin/python -u -m src.experiments.resim_v2_mjx build \
  --n-objects 5000 --grasps 100 --grip-force 11 --grasp-list "" \
  --contact-csv cache/_obj3000/par/cc{}.csv --out cache/resim_obj3000_c{} \
  > cache/_obj3000/par/sim.log 2>&1
echo "[par3] tutte e 3 le sim finite $(date)" | tee -a "$LOG"

# 4) merge dei 3 chunk -> cache/resim_obj3000
.venv/bin/python - <<'PY' 2>&1 | tee -a "$LOG"
import pandas as pd, numpy as np, os, shutil
bases, labs = [], []
for i in range(3):
    d = f'cache/resim_obj3000_c{i}'
    b, l = d + '/base_grasps_sim.csv', d + '/sim_labels.npy'
    if os.path.isfile(b) and os.path.isfile(l):
        bases.append(pd.read_csv(b)); labs.append(np.load(l))
        print(f'[merge] chunk {i}: {len(bases[-1])} prese')
if bases:
    base = pd.concat(bases, ignore_index=True); lab = np.vstack(labs)
    assert len(base) == lab.shape[0], (len(base), lab.shape)
    os.makedirs('cache/resim_obj3000', exist_ok=True)
    base.to_csv('cache/resim_obj3000/base_grasps_sim.csv', index=False)
    np.save('cache/resim_obj3000/sim_labels.npy', lab)
    shutil.copy('cache/resim_obj3000_c0/physics_table.json', 'cache/resim_obj3000/physics_table.json')
    print(f'[merge] TOT {len(base):,} prese, {base.mesh_hash.nunique()} oggetti, '
          f'{lab.shape[1]} materiali -> cache/resim_obj3000/')
else:
    print('[merge] !!! nessun chunk prodotto')
PY
echo "[par3] === FATTO $(date) -> cache/resim_obj3000/ ===" | tee -a "$LOG"
