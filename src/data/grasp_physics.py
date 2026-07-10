"""Shared physics for the counterfactual material-causal grasp-HOLD label.

This is the single source of truth for the analytic label used by Candidate C
(see docs/CAMBIO_APPROCCIO_MATERIALE.md). Both the go/no-go sanity check and the
neural driver (`run_candidateC.py`) import `hold_label` from here so the label is
*identical* everywhere.

Physical model (parallel-jaw, 2-contact, line contact along the closing axis):

    capacity = mu * F_g * antipodal_min * (1 + alpha*(1-H_norm)*(1-antipodal_min))
    demand   = rho * V  * g  *           (1 + beta * e * lever)
    lever    = clip(moment_arm / max(grasp_width, w_min), 0, lever_cap)
    hold = 1  iff  capacity >= demand

Reading: the grasp HOLDS if the friction-limited grip capacity exceeds the
gravitational demand of the object's weight.
  * `mu`  (friction) and `rho` (density) are the primary material levers
    (re-enabling gravity is what makes density causal — ACRONYM had gravity OFF).
  * `H_norm` (hardness, 0=soft..1=hard): a SOFT material conforms to the gripper
    and rescues a geometrically POOR grasp -> the (1-H_norm)*(1-antipodal_min)
    term couples hardness to geometry NON-LINEARLY.
  * `e` (restitution, 0..1): a BOUNCY material is dynamically less stable, more so
    with a long lever -> the e*lever term couples restitution to geometry
    NON-LINEARLY.
The non-linear material x geometry coupling is deliberate: it gives a learned
multi-attribute EMBEDDING structure that 2 raw scalars cannot represent without
interaction terms.

Units: rho [kg/m^3], V [m^3], F_g [N], g [m/s^2]; mu/e/H_norm dimensionless.

Broadcasting: pass per-grasp geometry as column vectors (n,1) and per-material
attributes as row vectors (1,M) to obtain an (n,M) boolean label matrix (the
counterfactual table: every grasp under every material).
"""
from __future__ import annotations

import numpy as np

G = 9.81

# Default label hyperparameters — the SINGLE SOURCE OF TRUTH (must match the
# values used to build the committed artifacts and quoted in the report). F_g is
# the nominal Panda grip force; alpha/beta set how strongly hardness/restitution
# bend the decision. NOTE: these are phenomenological couplings (not first-
# principles dynamics); alpha/beta/F_g chosen for a target decisive fraction —
# the report shows the decisive-fraction sensitivity curve so this is transparent.
DEFAULTS = dict(F_g=70.0, g=G, alpha=2.5, beta=2.5, lever_cap=3.0)


def lever_arm(moment_arm, V, lever_cap=3.0):
    """Dimensionless lever = moment_arm / object_characteristic_size.

    The characteristic size is V**(1/3) (a length), NOT the gripper width: the
    mesh-frame grasp_width is ~0.5cm and floors out, which made the old
    moment_arm/grasp_width ratio saturate at the cap for ~92% of grasps (a
    degenerate, near-constant coupling). Normalising by object size makes the
    lever vary grasp-to-grasp so the restitution x geometry coupling is real.
    """
    char = np.cbrt(np.maximum(np.asarray(V, float), 1e-12))
    return np.clip(np.asarray(moment_arm, float) / char, 0.0, lever_cap)


def grip_capacity(antipodal_min, mu, H_norm, F_g=70.0, alpha=2.5):
    amin = np.clip(np.asarray(antipodal_min, float), 0.0, 1.0)
    return mu * F_g * amin * (1.0 + alpha * (1.0 - H_norm) * (1.0 - amin))


def weight_demand(V, rho, e, lever, g=G, beta=2.5):
    return rho * np.asarray(V, float) * g * (1.0 + beta * e * lever)


def hold_label(antipodal_min, V, moment_arm, grasp_width,
               rho, mu, e, H_norm,
               F_g=70.0, g=G, alpha=2.5, beta=2.5,
               lever_cap=3.0, return_margin=False):
    """Analytic grasp-hold label. See module docstring.

    All array args broadcast. `grasp_width` is accepted for signature stability
    but the lever now uses object size V**(1/3) (see lever_arm). Returns a boolean
    array (hold) or, if `return_margin`, the signed log stability margin
    `log(capacity) - log(demand)` (continuous; hold == margin >= 0).
    """
    lever = lever_arm(moment_arm, V, lever_cap)
    cap = grip_capacity(antipodal_min, mu, H_norm, F_g, alpha)
    dem = weight_demand(V, rho, e, lever, g, beta)
    if return_margin:
        eps = 1e-12
        return np.log(cap + eps) - np.log(dem + eps)
    return cap >= dem
