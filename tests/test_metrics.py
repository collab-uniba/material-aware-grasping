"""Test delle metriche e del test statistico (src/eval/metrics.py).

Funzioni pure: nessun dato pesante, nessuna GPU. I valori attesi del
corrected resampled t-test sono calcolati a mano dalla formula di Nadeau-Bengio.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.eval.metrics import (  # noqa: E402
    compute_metrics,
    corrected_resampled_ttest,
    expected_calibration_error,
    paired_wilcoxon,
)


# --------------------------------------------------------------- t-test corretto
def test_corrected_ttest_valore_atteso():
    # diffs = [0.01, 0.02, 0.03] -> mean 0.02, var(ddof=1) 1e-4
    # corr = 1/3 + 0.1/0.9 = 0.44444 ; t = 0.02 / sqrt(corr*1e-4) = 3.0 esatto
    r = corrected_resampled_ttest([0.01, 0.02, 0.03], test_fraction=0.1)
    assert r["J"] == 3 and r["df"] == 2
    assert abs(r["mean"] - 0.02) < 1e-12
    assert abs(r["t"] - 3.0) < 1e-9


def test_corrected_ttest_ignora_nan():
    r = corrected_resampled_ttest([0.01, np.nan, 0.02, 0.03], test_fraction=0.1)
    assert r["J"] == 3                      # il NaN non conta
    assert abs(r["t"] - 3.0) < 1e-9


def test_corrected_ttest_troppo_pochi_fold():
    r = corrected_resampled_ttest([0.02], test_fraction=0.1)
    assert r["J"] == 1 and np.isnan(r["t"])


def test_corrected_ttest_segno():
    pos = corrected_resampled_ttest([0.01, 0.02, 0.03])["t"]
    neg = corrected_resampled_ttest([-0.01, -0.02, -0.03])["t"]
    assert pos > 0 and neg < 0 and abs(pos + neg) < 1e-9


# ------------------------------------------------------------- compute_metrics
def test_metriche_predittore_perfetto():
    m = compute_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert abs(m["roc_auc"] - 1.0) < 1e-9
    assert abs(m["acc"] - 1.0) < 1e-9
    assert m["n"] == 4 and m["n_pos"] == 2
    assert abs(m["brier"] - 0.025) < 1e-9


def test_metriche_classe_singola_auroc_nan():
    m = compute_metrics([1, 1, 1], [0.5, 0.6, 0.7])
    assert np.isnan(m["roc_auc"])
    assert m["n_pos"] == 3


def test_metriche_shape_mismatch():
    with pytest.raises(ValueError):
        compute_metrics([0, 1, 1], [0.5, 0.5])


# ----------------------------------------------------------------- calibrazione
def test_ece_calibrazione_perfetta():
    ece = expected_calibration_error([0, 0, 1, 1], [0.0, 0.0, 1.0, 1.0])
    assert ece < 1e-9


# -------------------------------------------------------------------- wilcoxon
def test_wilcoxon_identici():
    pytest.importorskip("scipy")
    r = paired_wilcoxon([0.80, 0.82, 0.85], [0.80, 0.82, 0.85])
    assert abs(r["p"] - 1.0) < 1e-9 and r["n"] == 3
