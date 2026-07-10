# Overview

## The problem

Given a 3D object and a 6-DoF grasp pose for a parallel-jaw gripper, predict whether the grasp **holds** or **slips** — a binary classification. What makes it distinctive is the object's **material**, described by four physical properties:

| symbol | property | role |
|---|---|---|
| ρ | density | sets the weight (mass = ρ · volume) |
| μ | friction | how much the surface grips |
| e | restitution | elasticity of the contact |
| H | hardness | stiffness of the contact |

## Why a dedicated dataset

The reference grasping dataset (ACRONYM) is **material-blind**: every object is simulated with constant density and friction, so the real material properties never influenced the labels. On that data the question "does material matter?" is, literally, unanswerable.

To make it answerable we built a benchmark in which the material **causally** drives the outcome: every grasp is simulated under 19 real materials while keeping geometry and pose fixed. Details in [`02_data_and_benchmark.md`](02_data_and_benchmark.md).

## The contribution

1. **A material-conditioned benchmark**: 701,320 grasps × 19 materials = 13.3M episodes, with a *decisive* subset in which the material flips the outcome — the point where the question is testable.
2. **A controlled comparison** of four model families on identical folds and metrics.
3. **A novel network (EXOTIC)** that uses the physical properties in **explicit** form (raw scalars plus geometry modulation) instead of encoding them into a learned embedding.
4. **An honest negative result**: a *learned* material embedding does not beat raw physical scalars — the value is in **using** the physics, not in encoding it elaborately.

## Result in one line

On the *decisive* subset (AUROC, 10-fold):

```
material off ~0.70  <  trees 0.835  <  learned embedding 0.861  <  EXOTIC 0.875
```

EXOTIC beats every baseline with statistical significance (10/10 folds), and switching the material off at inference collapses it to the level of the blind models — evidence that the material is **causal and necessary**.
