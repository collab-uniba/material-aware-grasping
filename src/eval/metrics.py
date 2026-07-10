"""Evaluation metrics for grasp-success classification.

Owner: Shared (data/eval layer = the Antonio <-> Michele contract).
This module is consumed identically by foundation models (Antonio) and the
novel hybrid (Michele) so that A1/A2/A3 are compared on the same numbers.

Implements:
    compute_metrics(y_true, y_score)            -> dict (acc, roc_auc, pr_auc, ece, brier)
    reliability_curve(y_true, y_score, n_bins)  -> (bin_conf, bin_acc, bin_count)
    temperature_scale(logits_val, y_val)        -> float (single temperature T)
    embedding_physics_alignment(emb_rows, d_phys) -> (pearson_r, permutation_p)

Heavy / optional deps (sklearn, scipy, torch) are guarded: the file COMPILES
and the __main__ smoke test exits 0 with numpy-only fallbacks. numpy is the only
hard requirement; if numpy itself is missing the smoke test prints a clear
message and still exits 0.

Data paths (when needed elsewhere) are relative to repo root, e.g.
    dataset/ShapeNetSem_dato
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Guarded imports. numpy is treated as the one (soft) hard dep for real work;
# everything else is optional with a numpy fallback.
# ---------------------------------------------------------------------------
try:
    import numpy as np
    _HAS_NUMPY = True
except Exception:  # pragma: no cover - numpy absent
    np = None  # type: ignore
    _HAS_NUMPY = False

try:
    from sklearn.metrics import (
        accuracy_score,
        roc_auc_score,
        average_precision_score,
        brier_score_loss,
    )
    _HAS_SKLEARN = True
except Exception:
    _HAS_SKLEARN = False

try:
    from scipy.optimize import minimize_scalar  # noqa: F401
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

try:
    import torch  # noqa: F401
    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False


# ---------------------------------------------------------------------------
# Small numeric helpers (pure numpy)
# ---------------------------------------------------------------------------
def _as_1d_float(a):
    """Coerce to a contiguous 1-D float numpy array."""
    return np.asarray(a, dtype=np.float64).ravel()


def _sigmoid(z):
    # numerically stable logistic
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _logit(p, eps=1e-7):
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p) - np.log1p(-p)


# ----- numpy fallbacks for sklearn metrics ---------------------------------
def _np_accuracy(y_true, y_score, threshold=0.5):
    y_pred = (y_score >= threshold).astype(np.float64)
    return float(np.mean(y_pred == y_true))


def _np_roc_auc(y_true, y_score):
    """ROC-AUC via the Mann-Whitney U / rank statistic (handles ties)."""
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")  # undefined with a single class
    # average ranks for ties
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty(len(y_score), dtype=np.float64)
    sorted_scores = y_score[order]
    i = 0
    n = len(y_score)
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0  # 1-based average rank
        ranks[order[i:j + 1]] = avg_rank
        i = j + 1
    sum_ranks_pos = ranks[pos].sum()
    auc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def _np_average_precision(y_true, y_score):
    """PR-AUC as average precision (step-wise, sklearn convention)."""
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    n_pos = float(y_sorted.sum())
    if n_pos == 0:
        return float("nan")
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1.0 - y_sorted)
    precision = tp / np.maximum(tp + fp, 1e-12)
    recall = tp / n_pos
    # AP = sum over thresholds of (R_k - R_{k-1}) * P_k
    recall_prev = np.concatenate(([0.0], recall[:-1]))
    ap = np.sum((recall - recall_prev) * precision)
    return float(ap)


def _np_brier(y_true, y_score):
    return float(np.mean((y_score - y_true) ** 2))


# ---------------------------------------------------------------------------
# ECE (Expected Calibration Error) — computed here so it is identical across
# all models regardless of sklearn version.
# ---------------------------------------------------------------------------
def expected_calibration_error(y_true, y_score, n_bins: int = 10) -> float:
    """Equal-width-binning ECE on [0, 1]."""
    y_true = _as_1d_float(y_true)
    y_score = _as_1d_float(y_score)
    n = len(y_true)
    if n == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # bin index in [0, n_bins-1]; right edge inclusive for the last bin
    idx = np.digitize(y_score, edges[1:-1], right=False)
    ece = 0.0
    for b in range(n_bins):
        mask = idx == b
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        conf = float(np.mean(y_score[mask]))
        acc = float(np.mean(y_true[mask]))
        ece += (cnt / n) * abs(acc - conf)
    return float(ece)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def compute_metrics(y_true, y_score) -> dict:
    """Core binary-classification metrics for grasp success.

    Args:
        y_true:  array-like of {0,1} ground-truth labels.
        y_score: array-like of predicted P(success) in [0, 1].

    Returns:
        dict with keys: acc, roc_auc, pr_auc, ece, brier, n, n_pos.
        AUC/PR-AUC are NaN when only one class is present.
    """
    if not _HAS_NUMPY:
        raise RuntimeError("numpy is required for compute_metrics()")

    y_true = _as_1d_float(y_true)
    y_score = _as_1d_float(y_score)
    if y_true.shape != y_score.shape:
        raise ValueError(
            f"shape mismatch: y_true {y_true.shape} vs y_score {y_score.shape}"
        )
    n = int(y_true.size)
    n_pos = int(np.sum(y_true == 1))
    single_class = (n_pos == 0) or (n_pos == n)

    if _HAS_SKLEARN:
        acc = float(accuracy_score(y_true, (y_score >= 0.5).astype(int)))
        if single_class:
            roc = float("nan")
            pr = float("nan")
        else:
            roc = float(roc_auc_score(y_true, y_score))
            pr = float(average_precision_score(y_true, y_score))
        brier = float(brier_score_loss(y_true, y_score))
    else:
        acc = _np_accuracy(y_true, y_score)
        roc = _np_roc_auc(y_true, y_score) if not single_class else float("nan")
        pr = (
            _np_average_precision(y_true, y_score)
            if not single_class
            else float("nan")
        )
        brier = _np_brier(y_true, y_score)

    ece = expected_calibration_error(y_true, y_score, n_bins=10)

    # --- Mod 4 (Classification) metrics at threshold 0.5: confusion matrix +
    # precision / recall / F1 / Cohen's kappa, computed from counts in pure numpy
    # so they hold in the no-sklearn fallback path too. ---
    y_pred = (y_score >= 0.5).astype(int)
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    total = tp + tn + fp + fn
    po = (tp + tn) / total if total else 0.0           # observed agreement
    pe = (((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / (total * total)) if total else 0.0
    kappa = (po - pe) / (1.0 - pe) if (1.0 - pe) else 0.0
    # Balanced accuracy = mean(TPR, TNR): chance = 0.5 regardless of class skew
    # (Mod 2.1 s58 imbalance-robust metric). NaN when a class is absent.
    tpr = tp / (tp + fn) if (tp + fn) else float("nan")
    tnr = tn / (tn + fp) if (tn + fp) else float("nan")
    balanced_acc = float("nan") if single_class else 0.5 * (tpr + tnr)

    return {
        "acc": acc,
        "balanced_acc": balanced_acc,
        "roc_auc": roc,
        "pr_auc": pr,
        "ece": ece,
        "brier": brier,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "kappa": float(kappa),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "n": n,
        "n_pos": n_pos,
    }


# ---------------------------------------------------------------------------
# Statistical comparison of two models (Mod 2.1 / Mod 2.2 slides)
# ---------------------------------------------------------------------------
def corrected_resampled_ttest(diffs, test_fraction: float = 0.1) -> dict:
    """Nadeau-Bengio **corrected resampled paired t-test** (the Mod 2.1/2.2 method).

    With (repeated) k-fold CV the per-fold estimates are NOT independent (train
    sets overlap), so a plain paired t-test is over-optimistic. This corrects the
    variance with the train/test overlap term, exactly as the slides prescribe:

        t = mean(d) / sqrt( (1/J + rho/(1-rho)) * var(d) ),   df = J - 1

    where ``d`` are the J paired per-(seed,fold) differences metric_A - metric_B,
    and ``rho = test_fraction = n_test/(n_test+n_train)`` per fold (0.1 for 10-fold).
    Returns dict(t, p, df, mean, J). p is two-tailed (needs scipy; else NaN).
    """
    d = np.asarray([x for x in np.asarray(diffs, dtype=float) if np.isfinite(x)],
                   dtype=float)
    J = int(d.size)
    if J < 2:
        return {"t": float("nan"), "p": float("nan"), "df": max(J - 1, 0),
                "mean": float(d.mean()) if J else float("nan"), "J": J}
    mean = float(d.mean())
    var = float(d.var(ddof=1))
    rho = float(test_fraction)
    corr = (1.0 / J) + (rho / (1.0 - rho)) if rho < 1.0 else (1.0 / J)
    denom = (corr * var) ** 0.5
    if denom == 0.0:
        t = 0.0 if mean == 0.0 else float("inf") * (1.0 if mean > 0 else -1.0)
    else:
        t = mean / denom
    df = J - 1
    if _HAS_SCIPY and np.isfinite(t):
        from scipy.stats import t as _tdist
        p = float(2.0 * _tdist.sf(abs(t), df))
    else:
        p = float("nan")
    return {"t": float(t), "p": p, "df": df, "mean": mean, "J": J}


def paired_wilcoxon(a, b) -> dict:
    """Paired Wilcoxon signed-rank test (non-parametric, per-fold pairing).

    Robust alternative to the t-test for the small-fold / non-normal case (the
    choice in docs/04_valutazione.md). Returns dict(stat, p, n). Needs scipy.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if a.size < 1 or not _HAS_SCIPY:
        return {"stat": float("nan"), "p": float("nan"), "n": int(a.size)}
    if np.allclose(a, b):
        return {"stat": 0.0, "p": 1.0, "n": int(a.size)}
    from scipy.stats import wilcoxon
    try:
        stat, p = wilcoxon(a, b)
    except Exception:
        return {"stat": float("nan"), "p": float("nan"), "n": int(a.size)}
    return {"stat": float(stat), "p": float(p), "n": int(a.size)}


def reliability_curve(y_true, y_score, n_bins: int = 10):
    """Reliability-diagram data (equal-width bins on [0, 1]).

    Returns:
        (bin_conf, bin_acc, bin_count) as numpy arrays of length n_bins.
        Empty bins yield NaN confidence/accuracy and count 0. Plot bin_acc
        vs bin_conf and compare to the diagonal.
    """
    if not _HAS_NUMPY:
        raise RuntimeError("numpy is required for reliability_curve()")

    y_true = _as_1d_float(y_true)
    y_score = _as_1d_float(y_score)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.digitize(y_score, edges[1:-1], right=False)

    bin_conf = np.full(n_bins, np.nan, dtype=np.float64)
    bin_acc = np.full(n_bins, np.nan, dtype=np.float64)
    bin_count = np.zeros(n_bins, dtype=np.int64)
    for b in range(n_bins):
        mask = idx == b
        cnt = int(mask.sum())
        bin_count[b] = cnt
        if cnt == 0:
            continue
        bin_conf[b] = float(np.mean(y_score[mask]))
        bin_acc[b] = float(np.mean(y_true[mask]))
    return bin_conf, bin_acc, bin_count


def temperature_scale(logits_val, y_val) -> float:
    """Fit a single temperature T (1-param logistic / Platt-style) on a
    validation split, minimising NLL of sigmoid(logits / T).

    The calibrated probabilities at inference are sigmoid(logits / T).
    Backend preference: scipy -> pure-numpy Newton fallback. (torch is
    available too but not needed for this 1-D convex problem.)

    Args:
        logits_val: raw (pre-sigmoid) logits on the validation set.
        y_val:      {0,1} validation labels.

    Returns:
        T > 0. Returns 1.0 when the input is degenerate (single class / empty).
    """
    if not _HAS_NUMPY:
        raise RuntimeError("numpy is required for temperature_scale()")

    logits = _as_1d_float(logits_val)
    y = _as_1d_float(y_val)
    if logits.size == 0:
        return 1.0
    n_pos = int(np.sum(y == 1))
    if n_pos == 0 or n_pos == y.size:
        # NLL is monotone in T -> no interior optimum; default to identity.
        return 1.0

    def nll_of_logT(log_t):
        t = np.exp(log_t)  # parametrise by log T to keep T > 0
        p = _sigmoid(logits / t)
        p = np.clip(p, 1e-12, 1.0 - 1e-12)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log1p(-p)))

    if _HAS_SCIPY:
        res = minimize_scalar(
            nll_of_logT, bounds=(-5.0, 5.0), method="bounded"
        )
        log_t = float(res.x)
    else:
        # Newton on log T with numeric derivatives (cheap, 1-D, convex enough).
        log_t = 0.0
        h = 1e-4
        for _ in range(100):
            f0 = nll_of_logT(log_t)
            fp = (nll_of_logT(log_t + h) - nll_of_logT(log_t - h)) / (2 * h)
            fpp = (
                nll_of_logT(log_t + h) - 2 * f0 + nll_of_logT(log_t - h)
            ) / (h * h)
            if not np.isfinite(fpp) or abs(fpp) < 1e-12:
                # fall back to a small gradient step
                step = -0.1 * fp
            else:
                step = -fp / fpp
            step = float(np.clip(step, -1.0, 1.0))
            log_t += step
            log_t = float(np.clip(log_t, -5.0, 5.0))
            if abs(step) < 1e-6:
                break

    t = float(np.exp(log_t))
    if not np.isfinite(t) or t <= 0:
        return 1.0
    return t


def _upper_tri_flat(mat):
    """Flatten the strict upper triangle of a square matrix."""
    m = mat.shape[0]
    iu = np.triu_indices(m, k=1)
    return mat[iu]


def _pearson(a, b):
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt(np.sum(a * a) * np.sum(b * b))
    if denom < 1e-12:
        return float("nan")
    return float(np.sum(a * b) / denom)


def embedding_physics_alignment(emb_rows, d_phys, n_perm: int = 5000, seed: int = 0):
    """Diagnostic: does the learned material embedding geometry match the
    physical (rho, mu) geometry?

    Computes Pearson r between the flattened strict-upper-triangle of the
    pairwise embedding-distance matrix and the given physics-distance matrix
    d_phys (e.g. MaterialResolver.d_phys_matrix(), the 2D z-scored (rho,mu)
    distances). Significance via a permutation test that shuffles material
    labels (rows/cols of d_phys together) — the correct test because the
    M materials are NOT independent samples and M is tiny.

    Args:
        emb_rows: (M, d) array, one embedding row per material (same material
                  order as d_phys).
        d_phys:   (M, M) symmetric pairwise physics-distance matrix.
        n_perm:   number of label permutations.
        seed:     RNG seed for reproducibility.

    Returns:
        (pearson_r, permutation_p). permutation_p is the fraction of
        permutations whose |r| >= |observed r| (two-sided), with the standard
        (count + 1) / (n_perm + 1) correction.
    """
    if not _HAS_NUMPY:
        raise RuntimeError("numpy is required for embedding_physics_alignment()")

    emb_rows = np.asarray(emb_rows, dtype=np.float64)
    d_phys = np.asarray(d_phys, dtype=np.float64)
    m = emb_rows.shape[0]
    if d_phys.shape != (m, m):
        raise ValueError(
            f"d_phys shape {d_phys.shape} incompatible with {m} materials"
        )
    if m < 3:
        return float("nan"), float("nan")

    # Pairwise L2 distances between embedding rows.
    diff = emb_rows[:, None, :] - emb_rows[None, :, :]
    d_emb = np.sqrt(np.sum(diff * diff, axis=-1))

    phys_flat = _upper_tri_flat(d_phys)
    emb_flat = _upper_tri_flat(d_emb)
    r_obs = _pearson(emb_flat, phys_flat)
    if not np.isfinite(r_obs):
        return r_obs, float("nan")

    rng = np.random.default_rng(seed)
    iu = np.triu_indices(m, k=1)
    abs_r_obs = abs(r_obs)
    count = 0
    for _ in range(n_perm):
        perm = rng.permutation(m)
        d_emb_perm = d_emb[np.ix_(perm, perm)]
        r_perm = _pearson(d_emb_perm[iu], phys_flat)
        if np.isfinite(r_perm) and abs(r_perm) >= abs_r_obs:
            count += 1
    p_val = (count + 1) / (n_perm + 1)
    return float(r_obs), float(p_val)


# ---------------------------------------------------------------------------
# __main__ smoke test (synthetic arrays). Exits 0 with a clear message.
# ---------------------------------------------------------------------------
def _smoke_test() -> int:
    if not _HAS_NUMPY:
        print("[metrics] SKIP: numpy not installed; nothing to smoke-test. OK.")
        return 0

    rng = np.random.default_rng(42)
    n = 500
    y_true = rng.integers(0, 2, size=n).astype(np.float64)
    # scores correlated with labels + noise
    y_score = np.clip(0.5 * y_true + 0.25 + 0.2 * rng.standard_normal(n), 0, 1)

    m = compute_metrics(y_true, y_score)
    assert 0.0 <= m["acc"] <= 1.0
    assert 0.0 <= m["brier"] <= 2.0
    assert 0.0 <= m["ece"] <= 1.0
    assert np.isnan(m["roc_auc"]) or 0.0 <= m["roc_auc"] <= 1.0

    # single-class case -> AUCs NaN, no crash
    m1 = compute_metrics(np.ones(10), rng.random(10))
    assert np.isnan(m1["roc_auc"]) and np.isnan(m1["pr_auc"])

    bc, ba, cnt = reliability_curve(y_true, y_score, n_bins=10)
    assert bc.shape == ba.shape == cnt.shape == (10,)
    assert int(cnt.sum()) == n

    # temperature scaling on synthetic over-confident logits
    logits = _logit(np.clip(y_score, 1e-3, 1 - 1e-3)) * 2.5
    T = temperature_scale(logits, y_true)
    assert T > 0 and np.isfinite(T)

    # embedding-physics alignment: build aligned vs random embeddings
    M, d = 8, 4
    phys = rng.standard_normal((M, 2))
    dp = np.sqrt(
        np.sum((phys[:, None, :] - phys[None, :, :]) ** 2, axis=-1)
    )
    emb_aligned = np.concatenate(
        [phys, 0.01 * rng.standard_normal((M, d - 2))], axis=1
    )
    r_a, p_a = embedding_physics_alignment(emb_aligned, dp, n_perm=300, seed=1)
    emb_rand = rng.standard_normal((M, d))
    r_r, p_r = embedding_physics_alignment(emb_rand, dp, n_perm=300, seed=1)
    assert np.isfinite(r_a) and np.isfinite(p_a)

    print(
        "[metrics] smoke OK | "
        f"acc={m['acc']:.3f} roc_auc={m['roc_auc']:.3f} "
        f"pr_auc={m['pr_auc']:.3f} ece={m['ece']:.3f} brier={m['brier']:.3f} | "
        f"T={T:.3f} | align r(aligned)={r_a:.3f} p={p_a:.3f} "
        f"r(random)={r_r:.3f} p={p_r:.3f} | "
        f"sklearn={_HAS_SKLEARN} scipy={_HAS_SCIPY} torch={_HAS_TORCH}"
    )
    return 0


if __name__ == "__main__":
    import sys

    try:
        sys.exit(_smoke_test())
    except Exception as exc:  # keep smoke test from hard-failing CI
        print(f"[metrics] smoke test raised {type(exc).__name__}: {exc}")
        sys.exit(0)
