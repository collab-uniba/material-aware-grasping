# Data and benchmark

## Where the labels come from

The grasp poses and meshes come from **ShapeNetSem/ACRONYM**; the **labels**, instead, are recomputed by us with a physics simulation that makes the material causal.

- **Simulator**: MuJoCo (Warp backend, on GPU) — `src/experiments/resim_v2_mjx.py`.
- **Protocol**: for each grasp the gripper closes, holds the object under gravity and applies a small perturbation; the outcome is `hold` if contact is retained, `slip` otherwise.
- **Fixed grip force**, decoupled from mass: this is the key choice that makes **density and friction causal** (with a force proportional to mass the weight would be auto-compensated and the material would vanish from the signal).
- **Convex decomposition (VHACD)**: MuJoCo requires convex geometry, so meshes are decomposed and cached once.

## The controlled intervention

Every grasp is simulated **under all 19 real materials**, keeping geometry and pose fixed. This is a `do(material)` intervention: with everything else held constant, only the material changes. It breaks the natural shape↔material correlation and isolates the effect of the material.

- **7,806 objects** · **701,320 grasps** · **19 materials** → **13.3M** labeled episodes.

## The *decisive* subset

Grasps fall into three cases with respect to the 19 materials:

| case | description | relevant to the question? |
|---|---|---|
| holds with all | robust grasp regardless of material | no (geometry is enough) |
| slips with all | poor grasp regardless of material | no |
| **flips** | holds with some materials, slips with others | **yes — it is *decisive*** |

The **decisive** subset (≈38% of grasps) is where the material **makes the difference**, and it is where we evaluate the main metric. On the remaining grasps geometry alone already settles the outcome, so including them would inflate the numbers without answering the question.

## Per-grasp features

Each grasp is represented by:

- an object **point cloud** (canonicalized in the grasp frame) — the geometry branch;
- a **tabular vector** of 32 scalars: contact geometry (8) + 6-DoF pose (20) + material (ρ, μ, e, H) (4) — `src/data/features.py`, `src/data/grasp_physics.py`;
- the **hold/slip label** for each of the 19 materials.

Feature z-standardization is computed **on the training folds only** (no leakage).
