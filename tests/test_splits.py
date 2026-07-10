"""Test del contratto di split (src/data/splits.py).

Verifica le due proprietà che rendono il confronto tra modelli equo e senza
leakage: (1) nessun oggetto (mesh_hash) compare in due fold; (2) nel LOMO il
materiale tenuto fuori non appare mai nel training.
"""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

pd = pytest.importorskip("pandas")

from src.data.splits import (  # noqa: E402
    GROUP_COL,
    LABEL_COL,
    MATERIAL_COL,
    UNKNOWN_MATERIAL,
    add_group_kfold,
    leave_one_material_out,
)


def _manifest(n_groups=20, rows_per_group=4):
    """Manifest sintetico: n_groups oggetti, ognuno bilanciato (2 pos / 2 neg)."""
    rows = []
    for g in range(n_groups):
        for r in range(rows_per_group):
            rows.append({GROUP_COL: f"obj{g}", LABEL_COL: int(r < rows_per_group // 2)})
    return pd.DataFrame(rows)


def test_group_kfold_nessun_oggetto_a_cavallo():
    df = add_group_kfold(_manifest(), n_splits=5, seed=0)
    assert "fold" in df.columns
    assert df["fold"].between(0, 4).all()
    # ogni oggetto deve stare in UN SOLO fold
    per_group_folds = df.groupby(GROUP_COL)["fold"].nunique()
    assert (per_group_folds == 1).all(), "un oggetto compare in più fold (leakage)"
    # tutti e 5 i fold sono usati
    assert df["fold"].nunique() == 5


def test_group_kfold_non_muta_input():
    df = _manifest()
    cols_before = list(df.columns)
    add_group_kfold(df, n_splits=5, seed=0)
    assert list(df.columns) == cols_before      # ritorna una copia


def test_group_kfold_seed_diverso_partizione_diversa():
    df = _manifest(n_groups=40)
    a = add_group_kfold(df, n_splits=5, seed=0)["fold"].to_numpy()
    b = add_group_kfold(df, n_splits=5, seed=1)["fold"].to_numpy()
    assert not (a == b).all()                    # il seed sposta davvero gli oggetti


def test_lomo_materiale_holdout_assente_dal_train():
    df = pd.DataFrame({
        GROUP_COL: [f"o{i}" for i in range(6)],
        MATERIAL_COL: ["Metal", "Metal", "Wood", "Wood", "Rubber", UNKNOWN_MATERIAL],
    })
    seen = []
    for material, tr_idx, te_idx in leave_one_material_out(df):
        seen.append(material)
        test_mats = set(df.iloc[te_idx][MATERIAL_COL])
        train_mats = set(df.iloc[tr_idx][MATERIAL_COL])
        assert test_mats == {material}                       # il test è solo quel materiale
        assert material not in train_mats                    # ...assente dal train (zero-shot)
        assert UNKNOWN_MATERIAL not in train_mats            # gli Unknown non entrano nel train
    assert set(seen) == {"Metal", "Wood", "Rubber"}          # salta 'Unknown'
