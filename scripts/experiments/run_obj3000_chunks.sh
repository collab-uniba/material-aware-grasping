#!/bin/bash
# Sim 3000 oggetti in CHUNK piccoli (resumable): ogni chunk salva quando finisce.
# Se interrompi (es. per passare a N=4), perdi SOLO i chunk in volo (~poche centinaia
# di oggetti), NON quelli gia fatti. Rilanci e RIPRENDE da dove era.
#
# Uso:   bash run_obj3000_chunks.sh        # N=3 worker (default)
#        bash run_obj3000_chunks.sh 4      # poi, per N=4: rilancia, salta i fatti
set -u
cd /path/to/material-aware-grasping
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
N=${1:-3}            # numero worker paralleli
NCH=12              # numero chunk (~250 oggetti ciascuno)
CC=cache/_obj3000/chunks
OUT=cache/resim_obj3000_chunks
LOG=outputs/obj3000_chunks.log
mkdir -p "$CC" "$OUT" outputs
echo "[chunks] START $(date)  N=$N worker, $NCH chunk" | tee -a "$LOG"

# ferma eventuali sim attive (lo script non si auto-killa)
pkill -f 'resim_v2_mjx build'; sleep 4

# 1) shard contatti in NCH chunk per oggetto (solo se non gia fatto)
if [ ! -f "$CC/cc0.csv" ]; then
  NCH=$NCH .venv/bin/python - <<'PY' 2>&1 | tee -a "$LOG"
import pandas as pd, os
NCH = int(os.environ.get('NCH', '12'))
df = pd.read_csv('cache/contact_full_obj3000/grasp_contact_full.csv')
df['mesh_hash'] = df['mesh_hash'].astype(str)
objs = list(df['mesh_hash'].drop_duplicates())
shard = {h: i % NCH for i, h in enumerate(objs)}
os.makedirs('cache/_obj3000/chunks', exist_ok=True)
for i in range(NCH):
    df[df['mesh_hash'].map(shard) == i].to_csv(f'cache/_obj3000/chunks/cc{i}.csv', index=False)
print(f'[shard] {len(objs)} oggetti -> {NCH} chunk (~{len(objs)//NCH}/chunk)')
PY
fi

# 2) lista chunk NON ancora simulati (RESUME: salta quelli gia con sim_labels.npy)
TODO=""
for i in $(seq 0 $((NCH-1))); do
  [ -f "$OUT/chunk$i/sim_labels.npy" ] || TODO="$TODO $i"
done
echo "[chunks] chunk gia fatti: $(ls -d $OUT/chunk*/ 2>/dev/null | wc -l)/$NCH | da fare:$TODO" | tee -a "$LOG"

# 3) simula i chunk mancanti con N worker (ognuno salva alla fine -> resumable)
echo "[chunks] $N sim in parallelo $(date)..." | tee -a "$LOG"
echo $TODO | tr ' ' '\n' | xargs -P "$N" -I {} .venv/bin/python -u -m src.experiments.resim_v2_mjx build \
  --n-objects 5000 --grasps 100 --grip-force 11 --grasp-list "" \
  --contact-csv "$CC/cc{}.csv" --out "$OUT/chunk{}" >> "$CC/sim.log" 2>&1
echo "[chunks] worker finiti $(date)" | tee -a "$LOG"

# 4) merge di TUTTI i chunk fatti -> cache/resim_obj3000
.venv/bin/python - <<'PY' 2>&1 | tee -a "$LOG"
import pandas as pd, numpy as np, os, glob, shutil
bases, labs = [], []
for d in sorted(glob.glob('cache/resim_obj3000_chunks/chunk*')):
    b, l = d + '/base_grasps_sim.csv', d + '/sim_labels.npy'
    if os.path.isfile(b) and os.path.isfile(l):
        bb = pd.read_csv(b); ll = np.load(l)
        if len(bb) == ll.shape[0]:
            bases.append(bb); labs.append(ll)
if bases:
    base = pd.concat(bases, ignore_index=True); lab = np.vstack(labs)
    os.makedirs('cache/resim_obj3000', exist_ok=True)
    base.to_csv('cache/resim_obj3000/base_grasps_sim.csv', index=False)
    np.save('cache/resim_obj3000/sim_labels.npy', lab)
    pt = glob.glob('cache/resim_obj3000_chunks/chunk*/physics_table.json')
    if pt:
        shutil.copy(pt[0], 'cache/resim_obj3000/physics_table.json')
    print(f'[merge] {len(bases)} chunk -> {len(base):,} prese, {base.mesh_hash.nunique()} oggetti, '
          f'{lab.shape[1]} materiali -> cache/resim_obj3000/')
else:
    print('[merge] nessun chunk completo ancora')
PY
echo "[chunks] === FINE LANCIO $(date) ===" | tee -a "$LOG"
