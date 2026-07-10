#!/bin/bash
# Data-gen object-scaling su UNA gpu dedicata: prep N oggetti nuovi (VHACD+contatti,
# CPU parallelo) -> sim chunked RESUMABLE con W worker (satura la GPU), 100 pose,
# 19 materiali reali. Resumable: ogni chunk salva, se interrompi riprende.
#
# Uso (su GPU 1):   CUDA_VISIBLE_DEVICES=1 bash run_objscale.sh            # 5000 obj, 3 worker
#                   CUDA_VISIBLE_DEVICES=1 bash run_objscale.sh 8000 4     # 8000 obj, 4 worker
set -u
cd /path/to/material-aware-grasping
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
NOBJ=${1:-5000}; W=${2:-3}; NCH=20
SH=cache/_objscale/chunks; OUT=cache/resim_objscale_chunks; LOG=outputs/objscale.log
mkdir -p outputs cache/_objscale "$SH" "$OUT"
echo "[objscale] START $(date)  N=$NOBJ oggetti, W=$W worker, 100 pose" | tee -a "$LOG"
pkill -f 'resim_v2_mjx build' 2>/dev/null; sleep 3

# 1) PREP: select N nuovi + VHACD (parallelo CPU) -> manifest (idempotente)
if [ ! -f cache/_objscale/man.csv ]; then
  PYTHONPATH=. .venv/bin/python -u -m src.data.prep_new_objects \
    --n "$NOBJ" --exclude cache/resim_pose_big/base_grasps_sim.csv \
    --out-manifest cache/_objscale/man.csv --workers 20 2>&1 \
    | grep -viE 'convex|decomp|merge|simplify|hull|%' | tee -a "$LOG"
fi
[ -f cache/_objscale/man.csv ] || { echo "[objscale] PREP FALLITO" | tee -a "$LOG"; exit 1; }

# 2) CONTATTI (20 worker CPU, cap 100) + category -> cache/contact_full_objscale
if [ ! -f cache/contact_full_objscale/grasp_contact_full.csv ]; then
  rm -rf cache/_objscale/cshards; mkdir -p cache/_objscale/cshards
  PYTHONPATH=. .venv/bin/python - <<'PY' 2>&1 | tee -a "$LOG"
import pandas as pd, numpy as np
man = pd.read_csv('cache/_objscale/man.csv')
objs = man[['mesh_hash','scale']].drop_duplicates().reset_index(drop=True)
objs['s'] = np.arange(len(objs)) % 20
man = man.merge(objs, on=['mesh_hash','scale'])
for i in range(20):
    man[man['s']==i][['mesh_hash','scale','grasp_index']].to_csv(f'cache/_objscale/cshards/m{i}.csv', index=False)
print('[shard contatti]', len(objs), 'oggetti')
PY
  seq 0 19 | xargs -P 20 -I {} .venv/bin/python -u -m src.experiments.build_contact_full \
    --manifest cache/_objscale/cshards/m{}.csv --cap 100 --out cache/_objscale/cshards/out{} >> "$LOG" 2>&1
  PYTHONPATH=. .venv/bin/python - <<'PY' 2>&1 | tee -a "$LOG"
import pandas as pd, glob, os
fs = sorted(glob.glob('cache/_objscale/cshards/out*/grasp_contact_full.csv'))
df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True); df['mesh_hash'] = df['mesh_hash'].astype(str)
cat = {}
for f in glob.glob('dataset/ShapeNetSem_dato/grasps/*.h5'):
    b = os.path.basename(f)[:-3]; p = b.rsplit('_', 2)
    if len(p) == 3: cat[p[1]] = p[0]
df['category'] = df['mesh_hash'].map(cat).fillna('Unknown')
os.makedirs('cache/contact_full_objscale', exist_ok=True)
df.to_csv('cache/contact_full_objscale/grasp_contact_full.csv', index=False)
print('[contatti]', len(df), 'prese,', df.mesh_hash.nunique(), 'oggetti, found', round(df.contact_found.mean()*100,1),'%')
PY
fi
[ -f cache/contact_full_objscale/grasp_contact_full.csv ] || { echo "[objscale] CONTATTI FALLITO" | tee -a "$LOG"; exit 1; }

# 3) SHARD sim in NCH chunk per oggetto (idempotente)
if [ ! -f "$SH/cc0.csv" ]; then
  NCH=$NCH .venv/bin/python - <<'PY' 2>&1 | tee -a "$LOG"
import pandas as pd, os
NCH = int(os.environ.get('NCH','20'))
df = pd.read_csv('cache/contact_full_objscale/grasp_contact_full.csv'); df['mesh_hash'] = df['mesh_hash'].astype(str)
objs = list(df['mesh_hash'].drop_duplicates()); sh = {h: i % NCH for i, h in enumerate(objs)}
os.makedirs('cache/_objscale/chunks', exist_ok=True)
for i in range(NCH):
    df[df['mesh_hash'].map(sh)==i].to_csv(f'cache/_objscale/chunks/cc{i}.csv', index=False)
print('[shard sim]', len(objs), 'oggetti ->', NCH, 'chunk (~'+str(len(objs)//NCH)+'/chunk)')
PY
fi

# 4) SIM chunked RESUMABLE con W worker (salta i chunk gia fatti)
TODO=""; for i in $(seq 0 $((NCH-1))); do [ -f "$OUT/chunk$i/sim_labels.npy" ] || TODO="$TODO $i"; done
echo "[objscale] chunk fatti: $(ls -d $OUT/chunk*/ 2>/dev/null | wc -l)/$NCH | da fare:$TODO" | tee -a "$LOG"
echo "[objscale] SIM con $W worker $(date)..." | tee -a "$LOG"
echo $TODO | tr ' ' '\n' | xargs -P "$W" -I {} .venv/bin/python -u -m src.experiments.resim_v2_mjx build \
  --n-objects 99999 --grasps 100 --grip-force 11 --grasp-list "" \
  --contact-csv "$SH/cc{}.csv" --out "$OUT/chunk{}" >> cache/_objscale/sim.log 2>&1

# 5) MERGE
.venv/bin/python - <<'PY' 2>&1 | tee -a "$LOG"
import pandas as pd, numpy as np, os, glob, shutil
B, L = [], []
for d in sorted(glob.glob('cache/resim_objscale_chunks/chunk*')):
    b, l = d + '/base_grasps_sim.csv', d + '/sim_labels.npy'
    if os.path.isfile(b) and os.path.isfile(l):
        bb = pd.read_csv(b); ll = np.load(l)
        if len(bb) == ll.shape[0]: B.append(bb); L.append(ll)
if B:
    base = pd.concat(B, ignore_index=True); lab = np.vstack(L)
    os.makedirs('cache/resim_objscale', exist_ok=True)
    base.to_csv('cache/resim_objscale/base_grasps_sim.csv', index=False); np.save('cache/resim_objscale/sim_labels.npy', lab)
    pt = glob.glob('cache/resim_objscale_chunks/chunk*/physics_table.json')
    if pt: shutil.copy(pt[0], 'cache/resim_objscale/physics_table.json')
    print(f'[merge] {len(B)} chunk -> {len(base):,} prese, {base.mesh_hash.nunique()} oggetti -> cache/resim_objscale/')
else:
    print('[merge] nessun chunk completo ancora')
PY
echo "[objscale] === FINE LANCIO $(date) ===" | tee -a "$LOG"
