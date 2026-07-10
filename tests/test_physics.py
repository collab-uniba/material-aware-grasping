"""Test della fisica delle etichette (src/data/grasp_physics.py).

L'etichetta hold/slip deriva dal confronto capacità-di-presa vs peso-richiesto.
Testiamo le proprietà di monotonicità che rendono ρ e μ causali (la ragione per
cui il benchmark ha senso), più due casi limite hold/slip.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.grasp_physics import (  # noqa: E402
    grip_capacity,
    hold_label,
    lever_arm,
    weight_demand,
)


def test_capacita_cresce_con_attrito():
    # più attrito μ -> più capacità di presa (a parità di tutto il resto)
    lo = grip_capacity(antipodal_min=0.5, mu=0.3, H_norm=0.5)
    hi = grip_capacity(antipodal_min=0.5, mu=0.7, H_norm=0.5)
    assert hi > lo


def test_peso_cresce_con_densita():
    # più densità ρ -> più peso da sostenere -> presa più difficile
    lo = weight_demand(V=1e-3, rho=500.0, e=0.5, lever=0.5)
    hi = weight_demand(V=1e-3, rho=2000.0, e=0.5, lever=0.5)
    assert hi > lo


def test_lever_arm_normalizzato_e_limitato():
    lev = lever_arm(moment_arm=0.05, V=1e-2)
    assert 0.0 <= float(lev) <= 3.0                     # clip [0, lever_cap]
    # normalizzato per la dimensione dell'oggetto V**(1/3)
    assert np.isclose(float(lev), 0.05 / np.cbrt(1e-2))


def test_presa_leggera_e_ruvida_tiene():
    hold = hold_label(antipodal_min=0.9, V=1e-4, moment_arm=0.001, grasp_width=0.005,
                      rho=500.0, mu=0.9, e=0.3, H_norm=0.5)
    assert bool(hold) is True


def test_presa_pesante_e_scivolosa_cede():
    hold = hold_label(antipodal_min=0.3, V=1e-2, moment_arm=0.05, grasp_width=0.005,
                      rho=3000.0, mu=0.15, e=0.5, H_norm=0.9)
    assert bool(hold) is False


def test_margine_coerente_con_label():
    # hold  <=>  margine (log-capacità - log-peso) >= 0, sugli stessi input
    kw = dict(V=1e-3, moment_arm=0.01, grasp_width=0.005, e=0.4, H_norm=0.5)
    for amin, rho, mu in [(0.9, 500.0, 0.9), (0.3, 3000.0, 0.15), (0.6, 1500.0, 0.5)]:
        hold = bool(hold_label(antipodal_min=amin, rho=rho, mu=mu, **kw))
        margin = float(hold_label(antipodal_min=amin, rho=rho, mu=mu,
                                  return_margin=True, **kw))
        assert hold == (margin >= 0.0)
