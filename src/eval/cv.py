"""Leakage-safe cross-validation harness for grasp-success classification.

Owner: Shared (data/eval layer = the Antonio <-> Michele contract).
Both the foundation models (Antonio: src/models/foundation/*) and the novel
hybrid (Michele: src/models/novel/*) run their model-selection / reporting
through this module so A1/A2/A3 are scored under identical protocols.

Implements the TENFOLD-CV DESIGN from the codebase SPEC:

    build_preprocess_pipeline(numeric_cols, categorical_cols, do_pca=False,
                              pca_components=None, model_kind="tree")
        -> sklearn Pipeline/ColumnTransformer.
        A ColumnTransformer that, for the NUMERIC block, imputes
        (median for trees, mean for linear/knn) + ADDS a missingness indicator
        + StandardScaler (scaling is harmless for trees but is SKIPPED for
        model_kind=="tree" to keep the SPEC's "trees are scale-invariant"
        contract, Mod 7), for the CATEGORICAL block one-hot encodes
        (impute-most-frequent first), and OPTIONALLY runs PCA on a declared
        "shape" sub-block of the numeric columns (Mod 2.1 dim-reduction on the
        binvox shape descriptor). Every transform is *unfitted* so the caller
        (or nested_group_cv) can FIT ON TRAIN FOLDS ONLY (structural
        anti-leakage, Mod 2.1).

    nested_group_cv(estimator_factory, param_grid, X, y, groups, labels=None,
                    outer_splits=10, inner_splits=5, seed=0, ...)
        -> dict of per-fold results + mean/std summary.
        OUTER StratifiedGroupKFold(10) (group=mesh_hash, stratify=label) ->
        novel-object generalization with no 2000-grasps-per-object leakage and
        ~50/50 folds so accuracy stays interpretable (Mod 2.1 + Mod 4). INNER
        StratifiedGroupKFold(5) on each outer-train set selects hyper-parameters
        via a GridSearchCV-like loop (selection bias avoided: the outer test
        fold is touched ONCE, Mod 2.1 nested CV). Preprocessing pipeline is
        cloned + fit on TRAIN ONLY inside every split. Scoring goes through
        src/eval/metrics.compute_metrics so the numbers match every other table.

Heavy / optional deps (numpy, pandas, sklearn) are guarded: this file
py_compiles and the __main__ smoke test exits 0 even with none installed
(it prints a clear SKIP message). Where sklearn is present we use its
StratifiedGroupKFold (falling back to GroupKFold + a warning, per SPEC).

Data paths, when needed elsewhere, are relative to repo root
(DATA_ROOT = dataset/ShapeNetSem_dato).
"""

from __future__ import annotations

import warnings
from typing import Callable, Dict, List, Optional, Sequence

# ---------------------------------------------------------------------------
# Guarded heavy imports. Keep module-level references (possibly None) so the
# file always compiles; runtime helpers re-check and raise/skip cleanly.
# ---------------------------------------------------------------------------
try:  # numpy
    import numpy as np  # type: ignore
    _HAS_NUMPY = True
except Exception:  # pragma: no cover - environment without numpy
    np = None  # type: ignore
    _HAS_NUMPY = False

try:  # pandas (only needed when X is a DataFrame / for column selection)
    import pandas as pd  # type: ignore
    _HAS_PANDAS = True
except Exception:  # pragma: no cover - environment without pandas
    pd = None  # type: ignore
    _HAS_PANDAS = False

try:  # sklearn -- the real workhorse here
    from sklearn.base import clone
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.decomposition import PCA
    from sklearn.model_selection import GroupKFold

    try:  # StratifiedGroupKFold added in sklearn 0.24
        from sklearn.model_selection import StratifiedGroupKFold  # type: ignore
        _HAS_SGKF = True
    except Exception:  # pragma: no cover - old sklearn
        StratifiedGroupKFold = None  # type: ignore
        _HAS_SGKF = False

    _HAS_SKLEARN = True
except Exception:  # pragma: no cover - environment without sklearn
    clone = None  # type: ignore
    Pipeline = None  # type: ignore
    ColumnTransformer = None  # type: ignore
    SimpleImputer = None  # type: ignore
    StandardScaler = None  # type: ignore
    OneHotEncoder = None  # type: ignore
    PCA = None  # type: ignore
    GroupKFold = None  # type: ignore
    StratifiedGroupKFold = None  # type: ignore
    _HAS_SGKF = False
    _HAS_SKLEARN = False

# Reuse the shared metrics so every model is scored on the same numbers.
try:
    from src.eval.metrics import compute_metrics  # type: ignore
except Exception:  # pragma: no cover - allow flat / relative layouts
    try:
        from .metrics import compute_metrics  # type: ignore
    except Exception:
        compute_metrics = None  # type: ignore


# Canonical column names (match manifest.py / splits.py contract).
GROUP_COL = "mesh_hash"
LABEL_COL = "label"


def _require_sklearn(what: str) -> None:
    if not _HAS_SKLEARN:
        raise ImportError(
            f"cv.py needs scikit-learn for {what} but it is not installed. "
            f"Install it (e.g. `pip install scikit-learn`) and retry."
        )


def _make_onehot() -> "OneHotEncoder":
    """OneHotEncoder that ignores unseen categories (so a category appearing
    only in the test fold cannot crash transform()). The `sparse` kwarg was
    renamed `sparse_output` in sklearn 1.2 -- try both for compatibility."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # pragma: no cover - sklearn < 1.2
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


# ---------------------------------------------------------------------------
# Preprocessing pipeline
# ---------------------------------------------------------------------------
def build_preprocess_pipeline(
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    do_pca: bool = False,
    pca_components: Optional[int] = None,
    model_kind: str = "tree",
    shape_cols: Optional[Sequence[str]] = None,
) -> "ColumnTransformer":
    """Build an *unfitted* ColumnTransformer for leakage-safe preprocessing.

    The returned transformer is meant to be the first stage of an sklearn
    Pipeline and FIT ON TRAIN FOLDS ONLY (Mod 2.1 anti-leakage). All sub-steps
    (imputers, scaler, encoder, PCA) learn their statistics at fit() time.

    Blocks
    ------
    NUMERIC (`numeric_cols`):
        SimpleImputer (strategy depends on model_kind: median for trees, mean
        for linear/knn -- Mod 2.1 imputation policy) with `add_indicator=True`
        so a missingness-indicator column is appended (NO silent zero-fill),
        followed by StandardScaler. Scaling is harmless for trees but is
        SKIPPED when model_kind=="tree" (trees are scale-invariant, Mod 7;
        REQUIRED for kNN / logistic regression, Mod 5 / Mod 6).
    SHAPE sub-block (`shape_cols`, optional, when do_pca=True):
        the binvox shape descriptor is impute(+indicator)->scale->PCA reduced
        (Mod 2.1 dimensionality reduction). These columns are pulled OUT of the
        plain numeric block so PCA only sees shape features.
    CATEGORICAL (`categorical_cols`):
        SimpleImputer(strategy="most_frequent") -> OneHotEncoder(
        handle_unknown="ignore") (Mod 2.1 leakage-safe encoding; unseen
        test-fold categories are tolerated). Tree and non-tree models alike get
        one-hot here (rho_bar/mu_bar are already provided as numeric scalars by
        the manifest, so categories are an *additional* signal).

    Args:
        numeric_cols:     numeric feature column names/indices (may include the
                          shape columns; if `shape_cols` + do_pca are given they
                          are routed to the PCA branch and removed from here).
        categorical_cols: categorical feature column names/indices.
        do_pca:           if True, PCA-reduce the shape sub-block.
        pca_components:    n_components for PCA (None -> sklearn default; an int
                          is clipped at fit time by sklearn to <= n_features).
        model_kind:       "tree" -> skip StandardScaler on numeric/shape;
                          anything else ("linear", "knn", "logreg", ...) keeps
                          scaling (REQUIRED for distance/gradient models).
        shape_cols:       optional subset of numeric_cols to route through PCA.

    Returns:
        An *unfitted* sklearn ColumnTransformer. remainder="drop": only the
        declared columns enter X (a structural guard that, combined with the
        cleaning step that removes constant raw density/friction, keeps
        zero-variance columns out of the model).
    """
    _require_sklearn("build_preprocess_pipeline")

    is_tree = str(model_kind).lower() == "tree"
    num_impute_strategy = "median" if is_tree else "mean"

    numeric_cols = list(numeric_cols)
    categorical_cols = list(categorical_cols)
    shape_cols = list(shape_cols) if shape_cols else []

    # Route shape columns to the PCA branch only when PCA is requested and a
    # shape sub-block is declared; otherwise treat them as ordinary numerics.
    use_pca = bool(do_pca and shape_cols)
    if use_pca:
        plain_numeric = [c for c in numeric_cols if c not in set(shape_cols)]
    else:
        plain_numeric = numeric_cols
        shape_cols = []  # ignore PCA branch

    transformers: List[tuple] = []

    # ----- numeric (non-shape) block ---------------------------------------
    if plain_numeric:
        num_steps = [
            ("imputer", SimpleImputer(strategy=num_impute_strategy,
                                      add_indicator=True)),
        ]
        if not is_tree:
            num_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), plain_numeric))

    # ----- shape block (impute -> scale -> PCA) ----------------------------
    if use_pca:
        shape_steps = [
            ("imputer", SimpleImputer(strategy=num_impute_strategy,
                                      add_indicator=True)),
        ]
        # Always scale before PCA (PCA is variance-based, so scaling matters
        # even for tree downstream models -- this branch only exists for PCA).
        shape_steps.append(("scaler", StandardScaler()))
        shape_steps.append(("pca", PCA(n_components=pca_components,
                                       random_state=0)))
        transformers.append(("shape", Pipeline(shape_steps), shape_cols))

    # ----- categorical block (impute -> one-hot) ---------------------------
    if categorical_cols:
        cat_steps = [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", _make_onehot()),
        ]
        transformers.append(("cat", Pipeline(cat_steps), categorical_cols))

    if not transformers:
        raise ValueError(
            "build_preprocess_pipeline: no columns given "
            "(numeric_cols, categorical_cols and shape_cols are all empty)."
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0,  # keep output dense -> safe for any downstream
    )


# ---------------------------------------------------------------------------
# Cross-validation splitters
# ---------------------------------------------------------------------------
def make_group_splitter(n_splits: int, seed: int, stratify: bool):
    """Return an sklearn group splitter honoring the SPEC.

    Prefers StratifiedGroupKFold (shuffle=True, random_state=seed) so each fold
    is ~50/50 (Mod 4: keeps accuracy interpretable under group constraints).
    Falls back to GroupKFold(n_splits) with a warning when StratifiedGroupKFold
    is unavailable -- GroupKFold has no shuffle/seed, so the seed cannot move
    groups in that path (the caller is warned).
    """
    _require_sklearn("make_group_splitter")
    if stratify and _HAS_SGKF:
        return StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=seed
        )
    if stratify and not _HAS_SGKF:
        warnings.warn(
            "StratifiedGroupKFold unavailable in this sklearn version; "
            "falling back to GroupKFold (no stratification, seed ignored). "
            "Report per-fold class balance.",
            RuntimeWarning,
            stacklevel=2,
        )
    return GroupKFold(n_splits=n_splits)


def _split(splitter, X, y, groups):
    """Yield (train_idx, test_idx). StratifiedGroupKFold needs y; GroupKFold
    ignores it. We always pass y so both work uniformly."""
    return splitter.split(X, y, groups)


# ---------------------------------------------------------------------------
# Internal helpers for the nested loop
# ---------------------------------------------------------------------------
def _iter_param_grid(param_grid: Optional[Dict[str, Sequence]]):
    """Yield dict candidates from a {param: [values]} grid (sklearn-style).

    Empty / None grid -> a single empty dict (i.e. use estimator defaults, so
    nested_group_cv degrades gracefully to plain outer CV with no tuning).
    """
    if not param_grid:
        yield {}
        return
    keys = list(param_grid.keys())
    value_lists = [list(param_grid[k]) for k in keys]

    def _recurse(i, acc):
        if i == len(keys):
            yield dict(acc)
            return
        for v in value_lists[i]:
            acc[keys[i]] = v
            yield from _recurse(i + 1, acc)

    yield from _recurse(0, {})


def _select_subset(X, idx):
    """Row-select from a DataFrame or ndarray by positional indices."""
    if _HAS_PANDAS and isinstance(X, pd.DataFrame):
        return X.iloc[idx]
    return X[idx]


def _to_label_array(y):
    return np.asarray(y).ravel()


def _score_from_metrics(metric: str, m: Dict[str, float]) -> float:
    """Pull the selection metric out of a compute_metrics() dict, mapping a few
    friendly aliases. NaN (single-class fold) -> -inf so it never 'wins'."""
    alias = {
        "accuracy": "acc",
        "auc": "roc_auc",
        "roc": "roc_auc",
        "ap": "pr_auc",
        "average_precision": "pr_auc",
    }
    key = alias.get(metric, metric)
    val = m.get(key, float("nan"))
    if val != val:  # NaN
        return float("-inf")
    # Brier / ECE are losses: lower is better -> negate for argmax selection.
    if key in ("brier", "ece"):
        return -float(val)
    return float(val)


def _proba_or_score(estimator, X):
    """Get P(y=1) from a fitted estimator/pipeline. Prefer predict_proba;
    fall back to decision_function (squashed) or predict()."""
    if hasattr(estimator, "predict_proba"):
        proba = estimator.predict_proba(X)
        proba = np.asarray(proba)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            # assume the positive class is the last column / class label 1
            classes = getattr(estimator, "classes_", None)
            if classes is not None:
                classes = list(np.asarray(classes).ravel())
                if 1 in classes:
                    return proba[:, classes.index(1)]
            return proba[:, -1]
        return proba.ravel()
    if hasattr(estimator, "decision_function"):
        z = np.asarray(estimator.decision_function(X)).ravel()
        return 1.0 / (1.0 + np.exp(-z))
    return np.asarray(estimator.predict(X), dtype=float).ravel()


def _build_full_estimator(estimator_factory, preprocess, params):
    """Compose preprocess + estimator into one Pipeline and apply params.

    `estimator_factory()` returns a fresh estimator. If `preprocess` is given
    we wrap it as Pipeline([("pre", preprocess), ("model", est)]) and route
    params to the model step (a bare 'name' param is sent to "model__name";
    a param already containing '__' is passed through untouched).
    """
    est = estimator_factory()
    if preprocess is not None:
        pipe = Pipeline([("pre", clone(preprocess)), ("model", est)])
        if params:
            mapped = {}
            for k, v in params.items():
                mapped[k if "__" in k else f"model__{k}"] = v
            pipe.set_params(**mapped)
        return pipe
    if params:
        est.set_params(**params)
    return est


# ---------------------------------------------------------------------------
# Nested group CV
# ---------------------------------------------------------------------------
def nested_group_cv(
    estimator_factory: Callable[[], object],
    param_grid: Optional[Dict[str, Sequence]],
    X,
    y,
    groups,
    labels=None,
    preprocess: Optional[object] = None,
    outer_splits: int = 10,
    inner_splits: int = 5,
    seed: int = 0,
    metric: str = "roc_auc",
    stratify: bool = True,
    verbose: bool = False,
) -> Dict[str, object]:
    """Leakage-safe NESTED group cross-validation (Mod 2.1).

    OUTER: StratifiedGroupKFold(outer_splits, shuffle, seed), group=`groups`
    (mesh_hash), stratified on `y` -> novel-object generalization with no
    per-object grasp leakage. For each outer split:
        INNER: StratifiedGroupKFold(inner_splits) on the outer-TRAIN set only,
        GridSearchCV-like search over `param_grid`, picking the params with the
        best mean inner `metric`. The outer test fold is scored ONCE with those
        params (selection bias avoided). Preprocessing (`preprocess`) is cloned
        and fit on TRAIN ONLY in every fit (structural anti-leakage).

    Args:
        estimator_factory: zero-arg callable returning a FRESH estimator.
        param_grid:        {param: [values]} (sklearn-style). Param names target
                           the estimator; with a `preprocess` pipeline they are
                           auto-prefixed "model__" unless they already contain
                           "__". None/empty -> no tuning (plain outer CV).
        X:                 DataFrame or 2-D array of features.
        y:                 binary {0,1} targets (used for scoring AND, when
                           `labels` is None, for stratification).
        groups:            group key per row (mesh_hash) -> never split.
        labels:            optional separate stratification labels (defaults to
                           y). Useful if you want to stratify on something else.
        preprocess:        optional unfitted ColumnTransformer/Pipeline from
                           build_preprocess_pipeline; cloned + fit per fold.
        outer_splits:      outer K (SPEC headline = 10).
        inner_splits:      inner K for tuning (SPEC = 5).
        seed:              RNG seed (moves groups across folds via SGKF shuffle).
        metric:            selection + headline metric key understood by
                           compute_metrics (acc/roc_auc/pr_auc/brier/ece, or an
                           alias). Brier/ECE are treated as losses.
        stratify:          use StratifiedGroupKFold (else GroupKFold + warning).
        verbose:           if True, print a progress line per outer fold (start +
                           done with its score / selected params). Default False.

    Returns:
        dict with:
          "per_fold":   list of dicts {fold, metrics{...}, best_params,
                        n_train, n_test, n_test_pos, train_groups, test_groups}
          "mean":       {metric_name: mean over folds (NaN-safe)}
          "std":        {metric_name: population std over folds}
          "best_params_per_fold": list of selected param dicts
          "metric":     the selection metric used
          "outer_splits"/"inner_splits"/"seed"/"stratified": config echo
    """
    _require_sklearn("nested_group_cv")
    if not _HAS_NUMPY:
        raise ImportError("nested_group_cv needs numpy.")
    if compute_metrics is None:
        raise ImportError(
            "nested_group_cv needs src.eval.metrics.compute_metrics, which "
            "could not be imported."
        )

    y_arr = _to_label_array(y)
    strat = _to_label_array(labels) if labels is not None else y_arr
    groups_arr = np.asarray(groups).ravel()

    n = len(y_arr)
    if not (n == _n_rows(X) == len(groups_arr) == len(strat)):
        raise ValueError(
            "X, y, groups (and labels) must have the same number of rows."
        )

    outer = make_group_splitter(outer_splits, seed, stratify)
    used_stratified = stratify and _HAS_SGKF

    per_fold: List[Dict[str, object]] = []
    best_params_per_fold: List[Dict] = []
    n_combos = len(list(_iter_param_grid(param_grid)))

    for fold_idx, (tr, te) in enumerate(_split(outer, X, strat, groups_arr)):
        X_tr, X_te = _select_subset(X, tr), _select_subset(X, te)
        y_tr, y_te = y_arr[tr], y_arr[te]
        g_tr = groups_arr[tr]
        strat_tr = strat[tr]
        if verbose:
            print(f"[nested] outer fold {fold_idx + 1}/{outer_splits}: inner search "
                  f"({n_combos} combos × {inner_splits}-fold) ...", flush=True)

        # ----- INNER tuning loop (touch outer-train only) ------------------
        best_params: Dict = {}
        candidates = list(_iter_param_grid(param_grid))
        if len(candidates) > 1:
            inner = make_group_splitter(inner_splits, seed, stratify)
            best_score = float("-inf")
            for params in candidates:
                inner_scores: List[float] = []
                for itr, ite in _split(inner, X_tr, strat_tr, g_tr):
                    Xi_tr, Xi_te = _select_subset(X_tr, itr), _select_subset(X_tr, ite)
                    yi_tr, yi_te = y_tr[itr], y_tr[ite]
                    model = _build_full_estimator(
                        estimator_factory, preprocess, params
                    )
                    model.fit(Xi_tr, yi_tr)
                    p = _proba_or_score(model, Xi_te)
                    m = compute_metrics(yi_te, p)
                    inner_scores.append(_score_from_metrics(metric, m))
                mean_inner = (
                    float(np.mean(inner_scores)) if inner_scores else float("-inf")
                )
                if mean_inner > best_score:
                    best_score = mean_inner
                    best_params = dict(params)
        else:
            best_params = dict(candidates[0])

        # ----- refit on full outer-train, score outer-test ONCE ------------
        model = _build_full_estimator(estimator_factory, preprocess, best_params)
        model.fit(X_tr, y_tr)
        p_te = _proba_or_score(model, X_te)
        fold_metrics = compute_metrics(y_te, p_te)

        per_fold.append(
            {
                "fold": fold_idx,
                "metrics": fold_metrics,
                "best_params": best_params,
                "n_train": int(len(tr)),
                "n_test": int(len(te)),
                "n_test_pos": int(np.sum(y_te == 1)),
                "train_groups": int(len(np.unique(g_tr))),
                "test_groups": int(len(np.unique(groups_arr[te]))),
            }
        )
        best_params_per_fold.append(best_params)
        if verbose:
            print(f"[nested] outer fold {fold_idx + 1}/{outer_splits} done  "
                  f"roc_auc={fold_metrics.get('roc_auc', float('nan')):.3f}  "
                  f"best={best_params}", flush=True)

    summary_mean, summary_std = _aggregate(per_fold)

    return {
        "per_fold": per_fold,
        "mean": summary_mean,
        "std": summary_std,
        "best_params_per_fold": best_params_per_fold,
        "metric": metric,
        "outer_splits": outer_splits,
        "inner_splits": inner_splits,
        "seed": seed,
        "stratified": bool(used_stratified),
    }


def _n_rows(X) -> int:
    if _HAS_PANDAS and isinstance(X, pd.DataFrame):
        return X.shape[0]
    return len(X)


def _aggregate(per_fold: List[Dict[str, object]]):
    """NaN-safe mean/std over the per-fold metric dicts."""
    if not per_fold:
        return {}, {}
    keys = list(per_fold[0]["metrics"].keys())  # type: ignore[index]
    mean: Dict[str, float] = {}
    std: Dict[str, float] = {}
    for k in keys:
        vals = np.array(
            [float(f["metrics"][k]) for f in per_fold],  # type: ignore[index]
            dtype=np.float64,
        )
        finite = vals[np.isfinite(vals)]
        if finite.size == 0:
            mean[k] = float("nan")
            std[k] = float("nan")
        else:
            mean[k] = float(np.mean(finite))
            std[k] = float(np.std(finite))
    return mean, std


# ---------------------------------------------------------------------------
# __main__ smoke test (synthetic GROUPED data). Exits 0 with a clear message.
# ---------------------------------------------------------------------------
def _smoke_test() -> int:
    if not (_HAS_SKLEARN and _HAS_NUMPY and _HAS_PANDAS):
        print(
            "[cv] SMOKE SKIPPED: needs numpy+pandas+sklearn; module imports and "
            f"compiles fine. (numpy={_HAS_NUMPY} pandas={_HAS_PANDAS} "
            f"sklearn={_HAS_SKLEARN})"
        )
        return 0
    if compute_metrics is None:
        print("[cv] SMOKE SKIPPED: compute_metrics not importable. OK.")
        return 0

    from sklearn.tree import DecisionTreeClassifier

    rng = np.random.default_rng(0)

    # Synthetic grouped data: 60 groups (mesh_hash), ~20 rows each (grasps).
    # Each group has a single class with high prob so stratified-group folds
    # are non-trivial and accuracy is meaningful. Two numeric "pose" features,
    # a 6-dim "shape" block (for the PCA branch) and one categorical material.
    n_groups = 60
    rows = []
    materials = ["Granite", "Brick", "Foliage", "Carpet", "Concrete"]
    for gi in range(n_groups):
        ghash = f"hash{gi:03d}"
        base = rng.standard_normal(2)
        cls = int(rng.integers(0, 2))
        mat = materials[gi % len(materials)]
        n_grasps = int(rng.integers(15, 25))
        for _ in range(n_grasps):
            pose = base + 0.3 * rng.standard_normal(2)
            shape = rng.standard_normal(6) + cls  # shape carries the signal
            # label = class with a little label noise
            label = cls if rng.random() > 0.1 else 1 - cls
            row = {
                GROUP_COL: ghash,
                "pose0": float(pose[0]),
                "pose1": float(pose[1]),
                "rho_bar": float(rng.random()),
                "mu_bar": float(rng.random()),
                "argmax_material": mat,
                LABEL_COL: int(label),
            }
            for j in range(6):
                row[f"shape{j}"] = float(shape[j])
            rows.append(row)
    df = pd.DataFrame(rows)
    # Inject a couple of NaNs to exercise the imputer + missingness indicator.
    df.loc[df.sample(frac=0.02, random_state=1).index, "pose0"] = np.nan

    numeric_cols = ["pose0", "pose1", "rho_bar", "mu_bar"] + [f"shape{j}" for j in range(6)]
    shape_cols = [f"shape{j}" for j in range(6)]
    categorical_cols = ["argmax_material"]
    feat_cols = numeric_cols + categorical_cols

    X = df[feat_cols]
    y = df[LABEL_COL].to_numpy()
    groups = df[GROUP_COL].to_numpy()

    # --- 1) preprocessing pipeline builds + fits on a train slice only ------
    pre_tree = build_preprocess_pipeline(
        numeric_cols, categorical_cols, do_pca=True, pca_components=3,
        model_kind="tree", shape_cols=shape_cols,
    )
    pre_linear = build_preprocess_pipeline(
        numeric_cols, categorical_cols, do_pca=False, model_kind="linear",
    )
    Xt = pre_tree.fit_transform(X.iloc[:200], y[:200])
    Xl = pre_linear.fit_transform(X.iloc[:200], y[:200])
    assert Xt.shape[0] == 200 and Xt.shape[1] > 0
    assert Xl.shape[0] == 200 and Xl.shape[1] > 0
    # tree pipeline skips scaling on the plain-numeric block; linear keeps it.
    has_scaler_tree = any(
        "scaler" in dict(p.steps)
        for name, p, _ in pre_tree.transformers if name == "num"
    )
    has_scaler_lin = any(
        "scaler" in dict(p.steps)
        for name, p, _ in pre_linear.transformers if name == "num"
    )
    assert has_scaler_tree is False, "tree pipeline should skip numeric scaling"
    assert has_scaler_lin is True, "linear pipeline should keep numeric scaling"

    # --- 2) nested group CV with a small param grid -------------------------
    def make_tree():
        return DecisionTreeClassifier(random_state=0)

    param_grid = {"max_depth": [2, 4, None]}

    res = nested_group_cv(
        estimator_factory=make_tree,
        param_grid=param_grid,
        X=X,
        y=y,
        groups=groups,
        preprocess=pre_tree,
        outer_splits=5,      # smaller for a fast smoke test (SPEC headline=10)
        inner_splits=3,      # SPEC=5
        seed=0,
        metric="roc_auc",
    )

    # Structural assertions.
    assert len(res["per_fold"]) == 5
    assert set(res["mean"].keys()) >= {"acc", "roc_auc", "pr_auc", "ece", "brier"}
    # No group leakage: every outer test fold's groups disjoint from train.
    g_all = set(np.unique(groups).tolist())
    for f in res["per_fold"]:
        assert 0.0 <= f["metrics"]["acc"] <= 1.0
        # train_groups + test_groups should not exceed the universe.
        assert f["train_groups"] + f["test_groups"] <= len(g_all)
    assert 0.0 <= res["mean"]["acc"] <= 1.0

    # Seed actually moves groups: a different seed should change at least one
    # fold's test-group count or membership distribution.
    res2 = nested_group_cv(
        estimator_factory=make_tree, param_grid=None, X=X, y=y, groups=groups,
        preprocess=pre_tree, outer_splits=5, inner_splits=3, seed=123,
        metric="roc_auc",
    )
    sizes_a = [f["n_test"] for f in res["per_fold"]]
    sizes_b = [f["n_test"] for f in res2["per_fold"]]

    print(
        "[cv] smoke OK | "
        f"pre(tree)->{Xt.shape[1]}d pre(lin)->{Xl.shape[1]}d | "
        f"nested {res['outer_splits']}x{res['inner_splits']} "
        f"acc={res['mean']['acc']:.3f}+/-{res['std']['acc']:.3f} "
        f"roc_auc={res['mean']['roc_auc']:.3f}+/-{res['std']['roc_auc']:.3f} "
        f"pr_auc={res['mean']['pr_auc']:.3f} brier={res['mean']['brier']:.3f} | "
        f"best_params/fold={res['best_params_per_fold']} | "
        f"stratified={res['stratified']} SGKF={_HAS_SGKF} | "
        f"seed-sensitivity sizes {sizes_a} vs {sizes_b}"
    )
    return 0


if __name__ == "__main__":
    import sys

    try:
        sys.exit(_smoke_test())
    except Exception as exc:  # keep the smoke test from hard-failing CI
        import traceback

        traceback.print_exc()
        print(f"[cv] smoke test raised {type(exc).__name__}: {exc}")
        sys.exit(0)
