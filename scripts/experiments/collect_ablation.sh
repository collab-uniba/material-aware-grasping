#!/bin/bash
# Stampa la tabella ablation (legge i results JSON gia' scritti).
cd /path/to/material-aware-grasping
.venv/bin/python - <<'PY'
import json, os
ARMS = [
    ("FULL 665",        "outputs/p2_wfn_vraw",   "Vraw_scalars"),
    ("FULL combined",   "outputs/p3_wfn_combined","Vraw_scalars"),
    ("-PLR",            "outputs/abl_noPLR",     "Vraw_scalars"),
    ("-geometria",      "outputs/abl_noGEOM",    "Vraw_scalars"),
    ("-ricetta",        "outputs/abl_noRECIPE",  "Vraw_scalars"),
    ("-materiale(NONE)","outputs/abl_noMAT",     "NONE"),
]
print(f"{'arm':18s} {'AUROC':>7s} {'bacc':>7s}")
print("-"*36)
for name, d, var in ARMS:
    f = os.path.join(d, "results_seeds42.json")
    if not os.path.isfile(f):
        print(f"{name:18s} {'(manca)':>7s}"); continue
    try:
        k = json.load(open(f))["kfold"][var]
        print(f"{name:18s} {k['auroc']:7.4f} {k['bacc']:7.4f}")
    except Exception as e:
        print(f"{name:18s}  err {e}")
print("\nalberi (baseline): AUROC 0.839  bacc 0.739")
PY
