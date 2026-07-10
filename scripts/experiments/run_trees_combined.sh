#!/bin/bash
# PER ANTONIO — rifà gli ALBERI (A1) su resim_combined, allo STESSO modo di EXOTIC:
#   stesso DECISIVE subset + stessi FOLD (StratifiedGroupKFold seed=0 by mesh_hash)
#   -> confronto EXOTIC-vs-alberi ad armi pari + appaiabile (test statistico).
# E' tutto CPU (niente GPU). Lancialo e basta:  bash run_trees_combined.sh
#
# NB (sanity): build_resim_dataprep era tarato sul pacchetto 40-materiali; qui lo
# punto a resim_combined (19 materiali REALI, labels (701320,19)). Se il longform
# si lamenta, controlla che cache/resim_combined/materials.json abbia 19 materiali
# con is_real tutti True (lo scrive build_complete_package).
set -u
cd /path/to/material-aware-grasping
mkdir -p outputs

# 1) manifest DECISIVE + fold da resim_combined (paths via env: modifica sicura, default invariati)
echo "[1/2] build_resim_dataprep su resim_combined $(date)"
RESIM_SRC=cache/resim_combined \
MATERIALS_SRC=cache/resim_combined/materials.json \
DATAPREP_OUT=data/processed/resim_combined \
PYTHONPATH=. .venv/bin/python -m src.data.build_resim_dataprep \
  --steps pose folds package dict longform --all-rows --n-splits 10 --seed 0 \
  2>&1 | tee outputs/trees_combined_dataprep.log
# --all-rows: manifest con TUTTE le 13,3M righe (anche non-decisive) + colonna 'decisive'
# -> gli alberi calcolano pooled (tutte) E decisive (dec_*) per fold, come EXOTIC.
# Richiede RAM abbondante (~serve >64GB; ok con 256GB).

[ -f data/processed/resim_combined/manifest_folds.csv ] || { echo "MANIFEST non creato -> controlla il log"; exit 1; }

# 2) alberi xgboost + lightgbm, KFOLD, stesso seed di EXOTIC (42), su quel pacchetto
echo "[2/2] run_a1_tabular su resim_combined $(date)"
PYTHONPATH=. .venv/bin/python -m src.experiments.run_a1_tabular \
  --resim-pkg data/processed/resim_combined --protocol kfold \
  --models xgboost lightgbm --seeds 42 \
  --out outputs/a1_resim_combined \
  2>&1 | tee outputs/a1_resim_combined.log

echo ""
echo ">>> FATTO. Alberi-su-resim_combined: outputs/a1_resim_combined/results.json"
echo ">>> Tabella significativita' EXOTIC vs alberi (+ ablation):"
echo "    PYTHONPATH=. .venv/bin/python stats_compare.py"
