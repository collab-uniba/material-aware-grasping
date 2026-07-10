"""Grasp Wrench Space (GWS) analytic quality features — Ferrari-Canny epsilon.

This is the physics-causal, material-conditioned grasp-quality signal that the
gradient-boosted trees STRUCTURALLY cannot compute from the cached scalars, and
that extrapolates analytically to an unseen friction coefficient (the LOMO
zero-shot axis): mu enters ONLY through the Coulomb friction-cone half-angle
arctan(mu), so the same geometry yields a different epsilon per material with no
learned parameters.

Inputs are the two parallel-jaw contact points + surface normals already computed
(and currently discarded) by ``src.data.features.contact_features`` via the
Moller-Trumbore raycast, plus the object centre of mass. We keep this module
OUTSIDE features.py on purpose: features.py is numpy-only by contract, whereas the
Ferrari-Canny epsilon uses scipy.spatial.ConvexHull. build_cache (which already
imports the heavy ML stack) calls this; features.py stays lightweight.

Algorithm (follows Dex-Net / Ferrari & Canny 1992):
  1. For each contact (p, n) build a polyhedral approximation of the Coulomb
     friction cone: n_edges edge forces  f_j = n + mu*(cos t1 + sin t2),
     where t1,t2 are orthonormal tangents to the inward normal n. (Edges are NOT
     renormalised, matching Dex-Net, so |f_j| <= sqrt(1+mu^2).)
  2. Map each edge force to a 6-D wrench  w = [ f ; torque_scale * ((p-com) x f) ].
     Soft-finger torsion modes  +/- pi*r_f^2*mu*torque_scale  about the normal are
     added to lift the wrench set to full 6-D rank (avoids the rank-deficient,
     Qhull-crashing degeneracy of a perfectly on-axis symmetric grasp).
  3. GWS = convex hull of the union of all contact wrenches.
  4. Force closure  <=>  the origin is strictly interior to the hull.
     epsilon (Ferrari-Canny L1) = radius of the largest 6-D ball centred at the
     origin inscribed in the hull = min over facets of the distance from the
     origin to the facet hyperplane. 0 (no force closure) when the origin is not
     interior.

All public functions are NaN/0-safe and never raise: a degenerate or single-sided
grasp returns force_closure=False and epsilon=nan, mirroring the repo's
NaN-on-failure feature convention.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# A small bank of probe friction coefficients spanning the dataset mu range
# [0.2, 0.7]. epsilon(mu) evaluated at these gives a geometry x friction profile
# that is material-agnostic (a feature of the GEOMETRY alone), complementing the
# epsilon at the material's ACTUAL mu.
DEFAULT_MU_PROBES: Tuple[float, ...] = (0.2, 0.35, 0.5, 0.7)

_EPS = 1e-12


def _tangent_basis(n: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Two orthonormal vectors spanning the plane perpendicular to unit normal n."""
    n = np.asarray(n, dtype=np.float64)
    nn = np.linalg.norm(n)
    if nn < _EPS:
        return np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    n = n / nn
    # pick the world axis least aligned with n to avoid a degenerate cross product
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    t1 = np.cross(n, a)
    t1 /= (np.linalg.norm(t1) + _EPS)
    t2 = np.cross(n, t1)
    t2 /= (np.linalg.norm(t2) + _EPS)
    return t1, t2


def friction_cone(normal: np.ndarray, mu: float, n_edges: int = 8) -> np.ndarray:
    """(n_edges, 3) polyhedral approximation of the Coulomb friction cone.

    The normal must point INTO the object surface direction of the applied force
    (i.e. the inward contact normal). Edge j: f_j = n + mu*(cos a_j t1 + sin a_j t2).
    """
    n = np.asarray(normal, dtype=np.float64)
    nn = np.linalg.norm(n)
    if nn < _EPS:
        return np.zeros((0, 3))
    n = n / nn
    t1, t2 = _tangent_basis(n)
    ang = 2.0 * np.pi * np.arange(n_edges) / float(n_edges)
    # (n_edges, 3): each row n + mu*(cos t1 + sin t2)
    return n[None, :] + mu * (np.cos(ang)[:, None] * t1[None, :]
                              + np.sin(ang)[:, None] * t2[None, :])


def _wrench_set(
    contacts: Sequence[Tuple[np.ndarray, np.ndarray]],
    com: np.ndarray,
    mu: float,
    *,
    n_edges: int = 8,
    torque_scale: float = 1.0,
    soft_finger: bool = True,
    finger_radius: float = 0.01,
) -> np.ndarray:
    """Assemble the (K, 6) Grasp Wrench Space point set for the given contacts."""
    com = np.asarray(com, dtype=np.float64).reshape(3)
    rows: List[np.ndarray] = []
    for p, n in contacts:
        p = np.asarray(p, dtype=np.float64).reshape(3)
        n = np.asarray(n, dtype=np.float64).reshape(3)
        edges = friction_cone(n, mu, n_edges)          # (n_edges, 3) forces
        if edges.shape[0] == 0:
            continue
        r = p - com
        for f in edges:
            tau = np.cross(r, f) * torque_scale
            rows.append(np.concatenate([f, tau]))
        if soft_finger:
            # torsion about the contact normal lifts the GWS to full 6-D rank
            nn = n / (np.linalg.norm(n) + _EPS)
            tmax = np.pi * (finger_radius ** 2) * mu * torque_scale
            rows.append(np.concatenate([np.zeros(3), nn * tmax]))
            rows.append(np.concatenate([np.zeros(3), -nn * tmax]))
    if not rows:
        return np.zeros((0, 6))
    return np.asarray(rows, dtype=np.float64)


def _epsilon_from_hull(W: np.ndarray, interior_tol: float = 1e-9) -> Tuple[float, bool]:
    """Ferrari-Canny epsilon = min origin->facet distance, or (0, False) if the
    origin is not interior to conv(W). Returns (nan, False) on Qhull failure."""
    from scipy.spatial import ConvexHull
    try:
        from scipy.spatial import QhullError              # scipy >= 1.8
    except ImportError:                                    # pragma: no cover
        from scipy.spatial.qhull import QhullError

    if W.shape[0] < 7 or W.shape[1] != 6:
        return float("nan"), False
    try:
        hull = ConvexHull(W)
    except QhullError:
        # rank-deficient / flat simplex -> joggle the input and retry
        try:
            hull = ConvexHull(W, qhull_options="QJ")
        except QhullError:
            return float("nan"), False
    # scipy facet eqns: [unit_normal | offset], interior point x satisfies
    # normal.x + offset <= 0. Distance origin->facet = |offset| (unit normal).
    offsets = hull.equations[:, -1]
    if np.any(offsets > interior_tol):
        return 0.0, False                       # origin outside hull -> no closure
    epsilon = float(np.min(-offsets))
    return max(epsilon, 0.0), True


def ferrari_canny_epsilon(
    contacts: Sequence[Tuple[np.ndarray, np.ndarray]],
    com: np.ndarray,
    mu: float,
    *,
    n_edges: int = 8,
    torque_scale: float = 1.0,
    soft_finger: bool = True,
    finger_radius: float = 0.01,
) -> Tuple[float, bool]:
    """(epsilon, force_closure) for a multi-contact grasp at friction mu.

    epsilon is the radius of the largest 6-D wrench ball the grasp can resist;
    higher = more robust. Returns (nan, False) if fewer than 2 contacts or the
    hull is irrecoverably degenerate.
    """
    valid = [(p, n) for (p, n) in contacts
             if p is not None and n is not None
             and np.all(np.isfinite(np.asarray(p, float)))
             and np.all(np.isfinite(np.asarray(n, float)))]
    if len(valid) < 2:
        return float("nan"), False
    W = _wrench_set(valid, com, mu, n_edges=n_edges, torque_scale=torque_scale,
                    soft_finger=soft_finger, finger_radius=finger_radius)
    return _epsilon_from_hull(W)


def antipodal_force_closure(
    pL: np.ndarray, pR: np.ndarray, nL: np.ndarray, nR: np.ndarray, mu: float
) -> Tuple[bool, float]:
    """Closed-form 2-contact force-closure test + cone margin.

    Force closure iff the contact-connecting line lies inside BOTH friction cones,
    i.e. the angle between (other_contact - this_contact) and the inward normal is
    <= the cone half-angle arctan(mu) at each contact. Returns (closed, margin)
    where margin = arctan(mu) - max(angleL, angleR) (positive => closed, and the
    size is how deep inside the cone the grasp sits; a continuous robustness proxy
    that the trees' scalar antipodal_min only approximates).
    """
    pL = np.asarray(pL, float).reshape(3); pR = np.asarray(pR, float).reshape(3)
    nL = np.asarray(nL, float).reshape(3); nR = np.asarray(nR, float).reshape(3)
    if not (np.all(np.isfinite(pL)) and np.all(np.isfinite(pR))
            and np.all(np.isfinite(nL)) and np.all(np.isfinite(nR))):
        return False, float("nan")
    d = pR - pL
    dn = np.linalg.norm(d)
    if dn < _EPS:
        return False, float("nan")
    d = d / dn
    nLu = nL / (np.linalg.norm(nL) + _EPS)
    nRu = nR / (np.linalg.norm(nR) + _EPS)
    # angle between the contact line and each inward normal (the line from L points
    # +d toward R; from R it points -d). Take abs so normal orientation is moot.
    angL = np.arccos(np.clip(abs(np.dot(d, nLu)), 0.0, 1.0))
    angR = np.arccos(np.clip(abs(np.dot(-d, nRu)), 0.0, 1.0))
    half = np.arctan(mu)
    margin = float(half - max(angL, angR))
    return bool(margin >= 0.0), margin


def wrench_features(
    pL: Optional[np.ndarray], pR: Optional[np.ndarray],
    nL: Optional[np.ndarray], nR: Optional[np.ndarray],
    com: Optional[np.ndarray], mu: float,
    *,
    n_edges: int = 8,
    soft_finger: bool = True,
    finger_radius: float = 0.01,
) -> Dict[str, float]:
    """Material-conditioned GWS feature bundle for one parallel-jaw grasp at mu.

    torque_scale = 1/max(||p-com||) makes torque commensurate with force per grasp
    and is approximately object-size-invariant (so epsilon is comparable across
    objects); the raw radius is also returned so a downstream global re-scaling is
    possible. Returns NaN-filled values on degenerate / single-sided grasps.
    """
    out = {
        "fc_epsilon": float("nan"),       # Ferrari-Canny epsilon at this mu
        "fc_force_closure": float("nan"), # 1.0/0.0 from the GWS interior test
        "fc_cone_margin": float("nan"),   # arctan(mu) - max contact-line cone angle
        "fc_antipodal_closure": float("nan"),  # 1.0/0.0 closed-form 2-contact test
        "fc_radius": float("nan"),        # max ||contact - com|| (torque scale src)
    }
    if pL is None or pR is None or nL is None or nR is None or com is None:
        return out
    pL = np.asarray(pL, float).reshape(3); pR = np.asarray(pR, float).reshape(3)
    com = np.asarray(com, float).reshape(3)
    if not (np.all(np.isfinite(pL)) and np.all(np.isfinite(pR))
            and np.all(np.isfinite(com))):
        return out
    rmax = float(max(np.linalg.norm(pL - com), np.linalg.norm(pR - com), _EPS))
    out["fc_radius"] = rmax
    torque_scale = 1.0 / rmax
    eps, fc = ferrari_canny_epsilon(
        [(pL, nL), (pR, nR)], com, mu, n_edges=n_edges,
        torque_scale=torque_scale, soft_finger=soft_finger,
        finger_radius=finger_radius)
    out["fc_epsilon"] = eps
    out["fc_force_closure"] = float(fc) if np.isfinite(eps) else float("nan")
    closed, margin = antipodal_force_closure(pL, pR, nL, nR, mu)
    out["fc_cone_margin"] = margin
    out["fc_antipodal_closure"] = float(closed) if np.isfinite(margin) else float("nan")
    return out


def epsilon_mu_profile(
    pL, pR, nL, nR, com,
    mu_probes: Sequence[float] = DEFAULT_MU_PROBES,
    **kw,
) -> Dict[str, float]:
    """epsilon evaluated at a bank of probe-mu values -> a material-AGNOSTIC
    geometry x friction profile (keys fc_eps_mu{idx}). Complements the
    at-the-material-mu feature; lets a model read d(epsilon)/d(mu)."""
    out: Dict[str, float] = {}
    for i, m in enumerate(mu_probes):
        wf = wrench_features(pL, pR, nL, nR, com, float(m), **kw)
        out[f"fc_eps_mu{i}"] = wf["fc_epsilon"]
    return out


# --------------------------------------------------------------------------- #
# Self-test: reproduces the verified off-axis epsilon and the on-axis degeneracy.
# --------------------------------------------------------------------------- #
def _selftest() -> int:
    ok = True

    # 1) Realistic OFF-AXIS antipodal grasp (contacts not through com, normals
    #    nearly opposed but tilted) -> full-rank GWS, force closure, epsilon > 0.
    pL = np.array([0.03, 0.005, 0.0])
    pR = np.array([-0.03, -0.005, 0.01])
    nL = np.array([-1.0, 0.1, 0.0]); nL /= np.linalg.norm(nL)   # inward (toward -x)
    nR = np.array([1.0, -0.1, 0.05]); nR /= np.linalg.norm(nR)  # inward (toward +x)
    com = np.array([0.0, 0.0, 0.0])
    wf = wrench_features(pL, pR, nL, nR, com, mu=0.5)
    print(f"[gws] off-axis  eps={wf['fc_epsilon']:.4f} fc={wf['fc_force_closure']} "
          f"cone_margin={wf['fc_cone_margin']:.4f} antipodal={wf['fc_antipodal_closure']}")
    ok = ok and np.isfinite(wf["fc_epsilon"]) and wf["fc_epsilon"] > 0.0

    # 2) mu MONOTONICITY: more friction -> fatter cone -> larger epsilon.
    eps_lo = wrench_features(pL, pR, nL, nR, com, mu=0.2)["fc_epsilon"]
    eps_hi = wrench_features(pL, pR, nL, nR, com, mu=0.7)["fc_epsilon"]
    print(f"[gws] mu-monotone  eps(0.2)={eps_lo:.4f} <= eps(0.7)={eps_hi:.4f}")
    ok = ok and (eps_hi >= eps_lo - 1e-6)

    # 3) ON-AXIS symmetric degeneracy (both contacts on x through com, opposed
    #    normals) -> rank-deficient; soft-finger modes + QJ must keep it finite or
    #    return a clean (nan/0), NEVER crash.
    pLd = np.array([0.03, 0.0, 0.0]); pRd = np.array([-0.03, 0.0, 0.0])
    nLd = np.array([-1.0, 0.0, 0.0]); nRd = np.array([1.0, 0.0, 0.0])
    wfd = wrench_features(pLd, pRd, nLd, nRd, com, mu=0.5)
    print(f"[gws] on-axis degenerate  eps={wfd['fc_epsilon']} fc={wfd['fc_force_closure']} "
          "(must not crash)")

    # 4) single-sided / None -> NaN, no crash.
    wfn = wrench_features(pL, None, nL, None, com, mu=0.5)
    print(f"[gws] single-sided  eps={wfn['fc_epsilon']} (expect nan)")
    ok = ok and not np.isfinite(wfn["fc_epsilon"])

    # 5) probe bank
    prof = epsilon_mu_profile(pL, pR, nL, nR, com)
    print(f"[gws] mu-profile  {{k: round(v,4) for k,v in prof.items()}} -> "
          f"{ {k: round(v, 4) for k, v in prof.items()} }")
    ok = ok and all(np.isfinite(v) for v in prof.values())

    print(f"[gws] SELFTEST {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(_selftest())
