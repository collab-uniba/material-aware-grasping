"""Tabella di SIGNIFICATIVITA' tra modelli (per la relazione).

Legge i punteggi per-fold salvati da ogni run (`<out>/kfold_ckpt.json`) e, dato che
i fold sono DETERMINISTICI e identici tra i run (StratifiedGroupKFold seed=0,
group=mesh_hash, --ignore-frozen-folds), li APPAIA e applica gli STESSI test del
syllabus che usa run_candidateC:
  - KFOLD: corrected resampled t-test (Nadeau-Bengio, Mod 2.1 slide 49), df=k-1, two-tailed
  - LOMO : corrected resampled t-test (J=19 materiali) + Wilcoxon (robustezza non-parametrica)

Confronta ogni modello vs il REFERENCE (default EXOTIC pieno). Salta i run non ancora
finiti. Aggiungi gli alberi quando hai i loro per-fold (vedi TREES_PERFOLD).

Uso:  PYTHONPATH=. .venv/bin/python stats_compare.py
"""
from __future__ import annotations
import json
import os

import numpy as np

from src.eval.metrics import corrected_resampled_ttest, paired_wilcoxon

# (nome, dir del run, variante da leggere nel kfold_ckpt)
RUNS = [
    ("EXOTIC_pieno",   "outputs/p4_exotic_full",   "Vraw_scalars"),
    ("A3(embedding)",  "outputs/a3_combined",       "V4_hypernet"),
    ("-PLR",           "outputs/abl_noPLR",         "Vraw_scalars"),
    ("-geometria",     "outputs/abl_noGEOM",        "Vraw_scalars"),
    ("-ricetta",       "outputs/abl_noRECIPE",      "Vraw_scalars"),
    ("-materiale",     "outputs/abl_noMAT",         "NONE"),
    ("const-mat(eval)","outputs/exotic_const_mat",  "Vraw_scalars"),
]
REF = "EXOTIC_pieno"
# alberi: se hai un per-fold (dict {(seed,fold):auroc/bacc} o csv), aggiungilo qui
TREES_PERFOLD = None   # es. "outputs/a1_resim_combined/perfold.json"


def load_perfold(run_dir, variant):
    """-> {(seed,fold): {'auroc':..,'bacc':..,'acc':..}} dal kfold_ckpt.json."""
    p = os.path.join(run_dir, "kfold_ckpt.json")
    if not os.path.isfile(p):
        return None
    try:
        recs = json.load(open(p)).get(variant, [])
    except Exception:
        return None
    out = {}
    for r in recs:
        out[(int(r["seed"]), int(r["fold"]))] = {
            "auroc": r.get("auroc"), "bacc": r.get("bacc"), "acc": r.get("acc")}
    return out or None


def paired(ref, other, metric):
    """diffs ref-other sui fold comuni (allineati per (seed,fold))."""
    keys = sorted(set(ref) & set(other))
    a = np.array([ref[k][metric] for k in keys], float)
    b = np.array([other[k][metric] for k in keys], float)
    m = np.isfinite(a) & np.isfinite(b)
    return a[m] - b[m], a[m].mean() if m.any() else np.nan, b[m].mean() if m.any() else np.nan, int(m.sum())


def main():
    loaded = {n: load_perfold(d, v) for n, d, v in RUNS}
    avail = {n: pf for n, pf in loaded.items() if pf}
    # ALBERI (formato a1 results.json: per_fold list -> mappo su (seed42, fold_idx),
    # i fold combaciano perche' lo split e' StratifiedGroupKFold seed=0 in entrambi)
    _tj = "outputs/a1_resim_combined/results.json"
    if os.path.isfile(_tj):
        try:
            _tr = json.load(open(_tj))["results"]["A1-material[lightgbm]"]["per_fold"]
            # usa il DECISIVE degli alberi (dec_*) per il match con EXOTIC; fallback a roc_auc
            avail["ALBERI(lgbm)"] = {(42, i): {"auroc": r.get("dec_roc_auc", r.get("roc_auc")),
                                               "bacc": r.get("dec_balanced_acc", r.get("balanced_acc")),
                                               "acc": r.get("dec_acc", r.get("acc"))} for i, r in enumerate(_tr)}
            print(f"[stats] alberi caricati da {_tj} ({len(_tr)} fold)\n")
        except Exception as e:
            print(f"[stats] alberi presenti ma non letti: {e}\n")
    print("=" * 78)
    print("SIGNIFICATIVITA' KFOLD (corrected resampled t-test, Nadeau-Bengio)")
    print("=" * 78)
    if REF not in avail:
        print(f"REFERENCE '{REF}' non ancora pronto ({RUNS[0][1]} kfold_ckpt mancante). Riprova dopo.");
    else:
        k_ref = len(avail[REF])
        tf = 1.0 / max(2, k_ref)                       # test_fraction = 1/k
        print(f"reference = {REF}  ({k_ref} fold)   |  test_fraction = {tf:.3f}\n")
        hdr = f"{'confronto':26s} {'metr':5s} {'Δ':>8s} {'t':>7s} {'df':>3s} {'p':>9s}  {'sig?':5s}  (medie)"
        print(hdr); print("-" * (len(hdr)+6))
        for name, pf in avail.items():
            if name == REF:
                continue
            for metric in ("auroc", "bacc"):
                d, ma, mb, n = paired(avail[REF], pf, metric)
                if n < 2:
                    print(f"{REF+' vs '+name:26s} {metric:5s}  (fold insuff., n={n})"); continue
                t = corrected_resampled_ttest(d, test_fraction=tf)
                sig = "SI **" if (t["p"] == t["p"] and t["p"] < 0.05) else "no"
                print(f"{REF+' vs '+name:26s} {metric:5s} {t['mean']:>+8.4f} {t['t']:>+7.2f} {t['df']:>3d} {t['p']:>9.4f}  {sig:5s}"
                      f"  ({ma:.3f} vs {mb:.3f})")
    # --- LOMO: Wilcoxon NONE vs Vraw dal lomo_ckpt ---
    print("\n" + "=" * 78)
    print("SIGNIFICATIVITA' LOMO  (corrected resampled t-test + Wilcoxon, Vraw vs NONE)")
    print("=" * 78)
    lp = "outputs/wfn_lomo_resim_combined/lomo_ckpt.json"
    if not os.path.isfile(lp):
        print("lomo_ckpt.json not ready yet (LOMO still running). Try again later.")
    else:
        L = json.load(open(lp))
        def by_mat(v, metric):
            return {r["mt"]: r[metric] for r in L.get(v, [])}
        for metric in ("auroc", "bacc"):
            A = by_mat("Vraw_scalars", metric); B = by_mat("NONE", metric)
            mats = sorted(set(A) & set(B))
            if len(mats) < 2:
                print(f"  {metric}: materiali insufficienti ({len(mats)})"); continue
            a = np.array([A[m] for m in mats]); b = np.array([B[m] for m in mats])
            tf_l = 1.0 / len(mats)                      # leave-one-material-out: 1 materiale su J
            t = corrected_resampled_ttest(a - b, test_fraction=tf_l)
            w = paired_wilcoxon(a, b)
            sigt = "SI **" if (t["p"] == t["p"] and t["p"] < 0.05) else "no"
            sigw = "SI **" if (w.get("p") is not None and w["p"] == w["p"] and w["p"] < 0.05) else "no"
            print(f"  [{metric}] Vraw-NONE={t['mean']:+.4f} | corrected-t: t={t['t']:+.2f} df={t['df']} p={t['p']:.2g} {sigt}"
                  f" | Wilcoxon p={w.get('p'):.2g} {sigw}  (J={len(mats)} mat)")


if __name__ == "__main__":
    main()
