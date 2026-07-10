# Models and architecture

Four families, **same folds** and **same metrics**, for a fair comparison.

## The four families

| | model | input | files |
|---|---|---|---|
| **A1** | Gradient-boosted trees (XGBoost / LightGBM) | tabular features + material | `src/models/foundation/tabular.py`, `src/experiments/run_a1_tabular.py` |
| **A2** | PointNet, *material-blind* | point cloud + pose (no material) | `src/models/foundation/pointnet.py`, `src/experiments/run_a2_pointnet.py` |
| **A3** | Hybrid with a **learned material embedding** | cloud + pose + material | `src/models/novel/hybrid.py`, `src/experiments/run_candidateC.py` |
| **EXOTIC** | novel network (see below) | cloud + pose + **raw physical scalars** | `src/models/novel/wrench_fusion_net.py`, `src/experiments/run_candidateC.py` |

- **A1** is the strong tabular baseline: trees are the standard on tabular data.
- **A2** is the pure-geometry baseline: it measures how much can be obtained *without* the material.
- **A3** embodies the idea "encode the material into a learned embedding".
- **EXOTIC** is the contribution: it uses the physics in **explicit** form.

## EXOTIC architecture

Two branches that meet in a controlled fusion:

```
   physical scalars (ρ,μ,e,H) + contact geometry + pose  ──► tabular trunk (MLP) ─┐
                                                                                   ├─► gated fusion ─► P(hold)
   point cloud (grasp frame) ──► PointNet ──► [FiLM: material modulates] ──────────┘
```

1. **Tabular branch** — the 32 scalars (material included, in **raw** form) go through a residual MLP that produces a tabular "token". This anchors the model to the trees on their own ground.
2. **Geometry branch** — the point cloud, re-expressed in the grasp frame, goes through a PointNet. The material **modulates** this branch via **FiLM** — `(1+γ)·g + β`, with γ and β produced from the material (`src/models/novel/conditioning.py`): the same geometry "means something different" depending on the material (a wide grasp holds on rubber, slips on steel).
3. **Gated fusion** — a gate learns **how much** to weight geometry versus the tabular token, initialized so the model starts as mostly-tabular and "opens up" to geometry only where it helps (`src/models/novel/fusion.py`).
4. **Modern training recipe** — AdamW with selective weight decay, warmup plus cosine schedule, an exponential moving average of the weights (EMA), and early stopping on an object-grouped inner validation.

The model is compact (~0.8M parameters), and geometry contributes measurably (the gate learns to use it), but the dominant factor remains the **material**.

## The rationale

The material enters **twice** — as raw scalars in the trunk and as a modulator of the geometry — but **never** as a learned embedding: the design choice is that physical properties are used directly. The comparison against A3 (which instead encodes them) exists precisely to test this choice, and the result confirms that the explicit use of the physics is preferable.
