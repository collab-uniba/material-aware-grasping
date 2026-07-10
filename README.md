# Material-Aware Grasp Success Prediction

Predicting whether a robotic grasp holds or slips, conditioned on the object's material.

## The problem

Given a 3D object and a 6-DoF grasp pose for a parallel-jaw gripper, predict whether the grasp **holds** or **slips** — a binary classification. What makes it distinctive is the object's **material**: density (ρ), friction (μ), restitution (e) and hardness (H). The reference grasping dataset (ACRONYM) is *material-blind* — every object is simulated with constant density and friction, so the real material properties never influenced the labels. To make the material causal we build a benchmark where each grasp is simulated under 19 real materials, keeping geometry and pose fixed:

- **701,320 grasps × 19 materials = 13.3M episodes**, over **7,806 ShapeNetSem objects**;
- simulator: **MuJoCo (Warp backend, GPU)**, grasp-and-hold under gravity with a fixed grip force decoupled from mass (so density and friction become causal);
- every grasp is simulated under all 19 materials → a controlled `do(material)` intervention: with geometry and pose fixed, only the material changes.

### The metric: decisive AUROC

The grasps whose outcome the material **flips** (holds with some materials, slips with others) form the **decisive subset** (≈38%). That is where the question "does the material matter?" is testable, and we report **AUROC** on it as the main metric (plus the *pooled* AUROC over all grasps, for comparability).

## The models

Four families, **the same folds** and the same metrics, for a fair comparison:

| | model | input |
|---|---|---|
| **A1** | Gradient-boosted trees (XGBoost / LightGBM) | tabular features + material |
| **A2** | PointNet, material-blind | point cloud + pose |
| **A3** | Hybrid with a learned material embedding | cloud + pose + material |
| **EXOTIC** | novel network: deep-tabular trunk + PointNet + material FiLM conditioning + gated fusion | cloud + pose + **raw physical scalars** |

**EXOTIC** (`src/models/novel/wrench_fusion_net.py`) is the algorithmic contribution: the material enters as **explicit physical scalars** (ρ, μ, e, H) in the trunk and modulates the geometry via FiLM, instead of being encoded into a learned embedding.

## Main results (decisive AUROC, 10-fold)

```
material off ~0.70  <  trees 0.835  <  A3 embedding 0.861  <  EXOTIC 0.875
```

- **EXOTIC beats them all** (+0.040 over the trees, +0.014 over A3), significant on 10/10 folds (*corrected resampled t-test*, Nadeau–Bengio).
- **The material is causal and necessary**: switching it off at inference collapses EXOTIC to the level of the blind models.
- **Honest negative result**: a *learned* material embedding (A3) does **not** beat raw physical scalars — the value is in **using** the physics, not in encoding it elaborately.

## Repository structure

```
.
├── README.md
├── requirements.txt
├── LICENSE                   # MIT
├── stats_compare.py          # comparison table + statistical tests from per-fold scores
├── doc/                      # documentation (see below)
├── src/
│   ├── data/                 # data layer: loader, features, materials, splits
│   ├── models/
│   │   ├── foundation/       # A1 (tabular.py) and A2 (pointnet.py) — baselines
│   │   └── novel/            # EXOTIC (wrench_fusion_net.py) + A3 and components (FiLM, fusion)
│   ├── eval/                 # metrics + corrected resampled t-test (metrics.py)
│   └── experiments/          # entry points: label generation and training
│       ├── resim_v2_mjx.py       #   MuJoCo-Warp simulation (generates the labels)
│       ├── run_a1_tabular.py     #   A1 trees
│       ├── run_a2_pointnet.py    #   A2 PointNet
│       └── run_candidateC.py     #   A3 + EXOTIC (novel network)
├── scripts/                  # helpers + scripts/experiments/ (experiment launchers)
└── tests/                    # tests (pytest)
```

> **Data not included.** The ShapeNetSem meshes, the point clouds and the simulated labels are **not** in the repository (size + license — see below). The `cache/`, `outputs/` and `dataset/` folders are in [`.gitignore`](.gitignore).

## Documentation

Short explanations in the [`doc/`](doc/) folder:

- [`doc/01_overview.md`](doc/01_overview.md) — the problem, the contribution, results at a glance
- [`doc/02_data_and_benchmark.md`](doc/02_data_and_benchmark.md) — how the labels are produced, the *decisive* subset
- [`doc/03_models_and_architecture.md`](doc/03_models_and_architecture.md) — the four families and the EXOTIC architecture
- [`doc/04_evaluation_and_reproduction.md`](doc/04_evaluation_and_reproduction.md) — metric, protocol, statistical test, how to run

## How to run

```bash
# environment (Python 3.12, PyTorch + MuJoCo-Warp)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1) label generation (GPU) — produces base_grasps + sim_labels
python -m src.experiments.resim_v2_mjx build ...

# 2) training and evaluation (same folds for all models)
python -m src.experiments.run_a1_tabular    ...     # A1 trees (CPU)
python -m src.experiments.run_a2_pointnet   ...     # A2 PointNet
python -m src.experiments.run_candidateC --wfn ...  # EXOTIC (novel network)

# 3) comparison table + statistical tests
python stats_compare.py

# tests
python -m pytest tests/ -v
```

Every entry point in `src/experiments/*.py` exposes `--help` with the full set of flags.

## Data and license

- **Code**: released under the MIT license (see [`LICENSE`](LICENSE)).
- **Data**: derived from **ShapeNetSem** and **ACRONYM** (NVIDIA), subject to their respective research licenses — **not redistributed** here. The repository contains only the code and the scripts that regenerate them; the meshes must be downloaded from the original sources under their terms of use.

---

Authors: Michele De Carolis, Antonio Bottalico.
