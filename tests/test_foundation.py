"""Unit tests for Antonio's foundation models (A1 tabular, A2 PointNet) and the
A2 strong-variant frame helpers.

Runnable two ways:
    .venv/bin/python -m pytest tests/test_foundation.py -q
    .venv/bin/python tests/test_foundation.py          # no pytest needed

Covers:
* tabular.py  -- cleaning policy (no silent zero-fill / loud raise, missingness
  indicators, zero-variance guard), flat-frame column routing, train->predict.
* pointnet.py -- gripper geometry, transform, encoder + classifier forward shapes
  (vanilla + strong 4-channel), point-cloud sampling (skipped if no mesh present).
* run_a2_pointnet.py -- quaternion->R correctness and strong-input construction
  (shape, indicator channel, joint unit-sphere normalization).
"""

from __future__ import annotations

import os
import sys

import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.models.foundation import tabular as tab

try:
    import torch  # noqa: F401
    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False


# --------------------------------------------------------------------------- #
# tabular.py
# --------------------------------------------------------------------------- #
def test_require_cache_none_raises():
    """require_cache=True with no cache must raise, never fabricate zeros."""
    manifest = [{"mesh_hash": "a", "scale": 1.0, "grasp_index": 0,
                 "label": 1, "rho_bar": 0.5, "mu_bar": -0.2}]
    raised = False
    try:
        tab.build_feature_matrix(manifest, feature_cache=None, require_cache=True)
    except tab.MissingFeatureError:
        raised = True
    assert raised, "missing cache must raise MissingFeatureError"


def test_missing_cache_row_raises():
    """A supplied-but-empty cache must raise on the first missing row."""
    manifest = [{"mesh_hash": "a", "scale": 1.0, "grasp_index": 0, "label": 1,
                 "rho_bar": 0.5, "mu_bar": -0.2}]
    raised = False
    try:
        tab.build_feature_matrix(manifest, feature_cache={"pose": {}, "shape": {}},
                                 require_cache=True)
    except tab.MissingFeatureError:
        raised = True
    assert raised


def test_missingness_indicators_and_schema_width():
    """Manifest-only degraded path: pose/shape absent -> indicator 1, material -> 0."""
    manifest = [
        {"mesh_hash": "a", "scale": 1.0, "grasp_index": 0, "label": 1,
         "rho_bar": 0.5, "mu_bar": -0.2},
        {"mesh_hash": "b", "scale": 1.0, "grasp_index": 1, "label": 0,
         "rho_bar": -1.1, "mu_bar": 0.3},
    ]
    X, y, names = tab.build_feature_matrix(
        manifest, feature_cache=None, require_cache=False, return_names=True)
    assert X.shape == (2, len(tab.FEATURE_NAMES))
    assert names == tab.FEATURE_NAMES
    assert len(tab.FEATURE_NAMES) == 2 * len(tab.VALUE_FEATURE_NAMES)
    n_val = len(tab.VALUE_FEATURE_NAMES)
    rho_i = tab.VALUE_FEATURE_NAMES.index("rho_bar")
    assert X[0, n_val + rho_i] == 0.0          # material present -> indicator off
    assert X[0, n_val + 0] == 1.0              # first pose feature absent -> on
    assert list(y) == [1, 0]


def test_split_feature_columns_routing():
    """Keys/target/metadata excluded; category/argmax_material -> categorical."""
    cols = ["mesh_hash", "label", "fold", "object_success_rate", "density",
            "contact_reason", "category", "argmax_material", "tx", "rho_bar"]
    num, cat = tab._split_feature_columns(cols)
    assert set(num) == {"tx", "rho_bar"}
    assert cat == ["category", "argmax_material"]


def test_train_predict_xor():
    """train_tabular -> predict_proba recovers an XOR signal (trees) in [0,1]."""
    try:
        from sklearn.ensemble import RandomForestClassifier  # noqa: F401
    except Exception:
        return  # sklearn absent -> skip silently
    rng = np.random.RandomState(0)
    n = 400
    a, b = rng.randn(n), rng.randn(n)
    y = ((a > 0) ^ (b > 0)).astype(int)
    X = np.column_stack([a, b, rng.randn(n, 4)]).astype(np.float32)
    model = tab.train_tabular(X[:300], y[:300], model="randomforest")
    p = tab.predict_proba(model, X[300:])
    assert p.shape == (100,)
    assert float(p.min()) >= 0.0 and float(p.max()) <= 1.0
    acc = float(((p >= 0.5).astype(int) == y[300:]).mean())
    assert acc > 0.7, f"XOR accuracy too low: {acc}"


# --------------------------------------------------------------------------- #
# pointnet.py
# --------------------------------------------------------------------------- #
def test_gripper_control_points_shape():
    from src.models.foundation import pointnet as pn
    gp = pn.gripper_control_points(0.08)
    assert gp.shape == (7, 3) and gp.dtype == np.float32


def test_transform_points_identity():
    from src.models.foundation import pointnet as pn
    pts = np.random.randn(10, 3).astype(np.float32)
    out = pn._transform_points(pts, np.eye(4, dtype=np.float32))
    assert np.allclose(out, pts, atol=1e-5)


def test_pointnet_encoder_forward():
    if not _HAS_TORCH:
        return
    from src.models.foundation import pointnet as pn
    enc = pn.PointNetEncoder(in_channels=3, emb_dim=64)
    enc.eval()
    out = enc(torch.randn(4, 128, 3))      # (B, N, C) accepted
    assert tuple(out.shape) == (4, 64)


def test_classifier_vanilla_and_strong_forward():
    if not _HAS_TORCH:
        return
    from src.models.foundation import pointnet as pn
    B, N = 4, 256
    van = pn.PointNetGraspClassifier(emb_dim=64, pose_dim=17,
                                     concat_gripper_points=False)
    van.eval()
    assert tuple(van(torch.randn(B, N, 3), torch.randn(B, 17)).shape) == (B,)
    strong = pn.PointNetGraspClassifier(emb_dim=64, pose_dim=17,
                                        concat_gripper_points=True)
    strong.eval()
    assert tuple(strong(torch.randn(B, N, 4), torch.randn(B, 17)).shape) == (B,)


def test_sample_point_cloud_if_mesh_available():
    """If a real ShapeNetSem mesh/binvox is present, sampling returns (n,3)."""
    from src.models.foundation import pointnet as pn
    from src.data.features import OBJ_DIR
    if not os.path.isdir(OBJ_DIR):
        return
    objs = [f for f in os.listdir(OBJ_DIR) if f.endswith(".obj")][:1]
    if not objs:
        return
    pc = pn.sample_point_cloud(os.path.join(OBJ_DIR, objs[0]), n=256, seed=0)
    assert pc.shape == (256, 3) and pc.dtype == np.float32


# --------------------------------------------------------------------------- #
# run_a2_pointnet.py strong-variant helpers
# --------------------------------------------------------------------------- #
def test_quat_to_R_identity_and_orthonormal():
    from src.experiments.run_a2_pointnet import quat_to_R
    assert np.allclose(quat_to_R([1, 0, 0, 0]), np.eye(3), atol=1e-6)
    # a 90deg rotation about z: q = (cos45, 0, 0, sin45)
    import math
    q = [math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)]
    R = quat_to_R(q)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-5)      # orthonormal
    assert abs(np.linalg.det(R) - 1.0) < 1e-5             # proper rotation
    assert np.allclose(R @ np.array([1, 0, 0], np.float32),
                       np.array([0, 1, 0]), atol=1e-5)     # +x -> +y


def test_build_strong_input_shape_and_normalization():
    from src.experiments.run_a2_pointnet import build_strong_input
    N = 512
    raw = np.random.randn(N, 3).astype(np.float32) * 50.0 + 200.0   # raw obj frame
    comb = build_strong_input(raw, scale=0.01, quat=[1, 0, 0, 0],
                              t=[0.1, 0.2, 0.3], gripper_width=0.08)
    assert comb.shape == (N + 7, 4)
    # indicator channel: N object zeros + 7 gripper ones
    assert comb[:N, 3].sum() == 0.0 and comb[N:, 3].sum() == 7.0
    # jointly unit-sphere normalized (max norm ~1, centered near origin)
    norms = np.linalg.norm(comb[:, :3], axis=1)
    assert abs(norms.max() - 1.0) < 1e-4
    assert np.linalg.norm(comb[:, :3].mean(axis=0)) < 1e-5


# --------------------------------------------------------------------------- #
# __main__ runner (works without pytest)
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items())
           if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {fn.__name__}: {e}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"ERROR {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    raise SystemExit(1 if failed else 0)
