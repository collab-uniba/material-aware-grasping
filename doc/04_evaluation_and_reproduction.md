# Evaluation and reproduction

## The metric: *decisive AUROC*

The main metric is the **AUROC on the decisive subset** (the grasps where the material flips the outcome — see [`02_data_and_benchmark.md`](02_data_and_benchmark.md)). AUROC measures the quality of the **ranking** of the predictions and is threshold-independent. We also report the *pooled* AUROC (over all grasps) for comparability, but the scientific question lives on the decisive subset.

## The split protocol

- **10-fold StratifiedGroupKFold**, `group = mesh_hash` → no object appears in both training and test (every test object is **unseen**), with a fixed seed.
- The **19 materials** of a given grasp always land in the same fold (grouping is by object), so there is no leakage between materials of the same grasp.
- **Exactly the same split for every model** (a frozen fold assignment shared as a contract), so per-fold scores are **paired** — `src/data/splits.py`, `src/eval/cv.py`.

## The statistical test

Because the folds of a cross-validation share most of the data, a plain paired t-test underestimates the variance. We use the **corrected resampled t-test (Nadeau-Bengio)**, which corrects the variance for the train/test overlap (`src/eval/metrics.py::corrected_resampled_ttest`); for leave-one-material-out we add the **Wilcoxon** signed-rank test as a non-parametric robustness check. The final comparison table is produced by `stats_compare.py`.

## Results (decisive AUROC, 10-fold)

```
material off ~0.70  <  trees 0.835  <  learned embedding (A3) 0.861  <  EXOTIC 0.875
```

All gaps are statistically significant (10/10 folds, corrected t-test). Switching the material off at inference collapses EXOTIC to the level of the blind models → the material is causal and necessary.

## How to reproduce

```bash
# environment (Python 3.12)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1) label generation (GPU) — requires the ShapeNet/ACRONYM meshes
python -m src.experiments.resim_v2_mjx build ...

# 2) training and evaluation (same folds for all models)
python -m src.experiments.run_a1_tabular    ...     # A1 trees (CPU)
python -m src.experiments.run_a2_pointnet   ...     # A2 PointNet
python -m src.experiments.run_candidateC --wfn ...  # EXOTIC (novel network)

# 3) comparison table and statistical tests
python stats_compare.py
```

Every entry point in `src/experiments/*.py` exposes `--help` with the full set of flags; the launch scripts used for the experiments are in `scripts/experiments/`.

## Tests

`tests/` contains unit tests for the statistical methods, the split contract, the label physics and the tabular data layer:

```bash
python -m pytest tests/ -v
```

## Data and license

The ShapeNetSem meshes and the point clouds are **not** included in the repository (ShapeNet/ACRONYM research license, not redistributable). The repository contains only the code and the scripts that consume or regenerate them. The code is released under the MIT license.
