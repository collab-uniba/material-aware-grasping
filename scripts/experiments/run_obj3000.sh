#!/bin/bash
# OBJECT-SCALING: 3000 oggetti NUOVI x 100 pose x 19 materiali.
# select+VHACD (CPU) -> contatti (CPU 20 worker) -> smoke sim -> SIM completa (GPU ~13h).
# Gira accanto al training della rete (VRAM libera). Lancia con:  bash run_obj3000.sh
set -u
cd /path/to/material-aware-grasping
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
LOG=outputs/obj3000.log
mkdir -p outputs cache/_obj3000
echo "[obj3000] START $(date)" | tee -a "$LOG"

# 1) SELECT 3000 nuovi oggetti + VHACD (parallelo CPU, ~5 min)
echo "[obj3000] 1) select + VHACD 3000 oggetti..." | tee -a "$LOG"
PYTHONPATH=. .venv/bin/python -u -m src.data.prep_new_objects \
  --n 3000 --exclude cache/resim_pose_big/base_grasps_sim.csv \
  --out-manifest cache/_obj3000/man.csv --workers 20 2>&1 \
  | grep -viE 'convex|decomp|merge|simplify|hull|%' | tee -a "$LOG"
[ -f cache/_obj3000/man.csv ] || { echo "[obj3000] !!! PREP FALLITO" | tee -a "$LOG"; exit 1; }

# 2) CONTATTI (20 worker, cap 100) + category -> cache/contact_full_obj3000
echo "[obj3000] 2) contatti (20 worker, cap 100)..." | tee -a "$LOG"
rm -rf cache/_obj3000/shards; mkdir -p cache/_obj3000/shards
PYTHONPATH=. .venv/bin/python - <<'PY' 2>&1 | tee -a "$LOG"
import pandas as pd, numpy as np
man=pd.read_csv('cache/_obj3000/man.csv')
objs=man[['mesh_hash','scale']].drop_duplicates().reset_index(drop=True)
objs['shard']=np.arange(len(objs))%20
man=man.merge(objs,on=['mesh_hash','scale'])
for i in range(20):
    man[man['shard']==i][['mesh_hash','scale','grasp_index']].to_csv(f'cache/_obj3000/shards/m{i}.csv',index=False)
print('[shard]',len(objs),'oggetti -> 20 shard')
PY
seq 0 19 | xargs -P 20 -I {} .venv/bin/python -u -m src.experiments.build_contact_full \
  --manifest cache/_obj3000/shards/m{}.csv --cap 100 --out cache/_obj3000/shards/out{} >> "$LOG" 2>&1
PYTHONPATH=. .venv/bin/python - <<'PY' 2>&1 | tee -a "$LOG"
import pandas as pd, glob, os
fs=sorted(glob.glob('cache/_obj3000/shards/out*/grasp_contact_full.csv'))
df=pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
df['mesh_hash']=df['mesh_hash'].astype(str)
cat={}
for f in glob.glob('dataset/ShapeNetSem_dato/grasps/*.h5'):
    b=os.path.basename(f)[:-3]; p=b.rsplit('_',2)
    if len(p)==3: cat[p[1]]=p[0]
df['category']=df['mesh_hash'].map(cat).fillna('Unknown')
os.makedirs('cache/contact_full_obj3000', exist_ok=True)
df.to_csv('cache/contact_full_obj3000/grasp_contact_full.csv', index=False)
print('[contatti]',len(df),'prese,',df.mesh_hash.nunique(),'oggetti, found',round(df.contact_found.mean()*100,1),'%')
PY
[ -f cache/contact_full_obj3000/grasp_contact_full.csv ] || { echo "[obj3000] !!! CONTATTI FALLITO" | tee -a "$LOG"; exit 1; }

# 3) SMOKE sim (2 oggetti nuovi) — verifica path PRIMA delle 13h
echo "[obj3000] 3) smoke sim (2 obj)..." | tee -a "$LOG"
.venv/bin/python -u -m src.experiments.resim_v2_mjx build \
  --n-objects 2 --grasps 100 --grip-force 11 --grasp-list "" \
  --contact-csv cache/contact_full_obj3000/grasp_contact_full.csv \
  --out cache/_obj3000/sim_smoke >> "$LOG" 2>&1
[ -f cache/_obj3000/sim_smoke/sim_labels.npy ] || { echo "[obj3000] !!! SIM SMOKE FALLITO" | tee -a "$LOG"; exit 1; }
echo "[obj3000] smoke sim OK" | tee -a "$LOG"

# 4) SIM COMPLETA 3000 oggetti x 100 pose x 19 materiali (~13h GPU)
echo "[obj3000] 4) SIM 3000 oggetti $(date)..." | tee -a "$LOG"
.venv/bin/python -u -m src.experiments.resim_v2_mjx build \
  --n-objects 5000 --grasps 100 --grip-force 11 --grasp-list "" \
  --contact-csv cache/contact_full_obj3000/grasp_contact_full.csv \
  --out cache/resim_obj3000 2>&1 | tee -a "$LOG"
echo "[obj3000] === FATTO $(date) -> cache/resim_obj3000/ ===" | tee -a "$LOG"
