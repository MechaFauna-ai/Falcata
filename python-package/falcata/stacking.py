# coding: utf-8
"""Lightweight Ridge regression meta-learner for ensemble weighting and member pruning.

Fits L2-regularized (optionally non-negative) linear weights over an ``(N, K)``
matrix of ensemble member predictions using pure NumPy Gram-matrix cross-validation
(sub-millisecond, zero scikit-learn dependency), automatically prunes low-weight
members below ``min_weight``, and refits optimal weights on the kept subset.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np

__all__ = [
    "RidgeBlender",
]

_DEFAULT_ALPHAS: Tuple[float, ...] = tuple(float(a) for a in np.logspace(-3.0, 5.0, 25))


def _solve_ridge_gram(
    gram: np.ndarray,
    rhs: np.ndarray,
    alpha: float,
    *,
    non_negative: bool,
    max_iter: int,
    tol: float,
) -> np.ndarray:
    """Solve min_w 0.5 * w^T G w - rhs^T w + 0.5 * alpha * ||w||_2^2 (optionally w >= 0)."""
    k = gram.shape[0]
    if k == 0:
        return np.empty(0, dtype=np.float64)
    reg = gram.copy()
    reg[np.diag_indices(k)] += alpha
    if not non_negative:
        try:
            return np.linalg.solve(reg, rhs)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(reg, rhs, rcond=None)[0]

    # Exact non-negative Ridge via cyclic coordinate descent on the tiny K x K Gram matrix.
    # The objective is strictly convex for alpha > 0, so CCD converges rapidly to the global minimum.
    diag = np.diag(reg).copy()
    w = np.zeros(k, dtype=np.float64)
    # Warm-start from unconstrained solution clamped to >= 0 when well-conditioned.
    try:
        w_unc = np.linalg.solve(reg, rhs)
        if np.all(np.isfinite(w_unc)):
            w = np.maximum(w_unc, 0.0)
    except np.linalg.LinAlgError:
        pass

    grad = reg @ w - rhs
    for _ in range(max_iter):
        max_delta = 0.0
        for j in range(k):
            dj = diag[j]
            if dj <= 0.0:
                continue
            old_w = w[j]
            new_w = max(0.0, old_w - grad[j] / dj)
            delta = new_w - old_w
            if delta != 0.0:
                w[j] = new_w
                grad += reg[:, j] * delta
                max_delta = max(max_delta, abs(delta))
        if max_delta <= tol:
            break
    return w


def _fit_fold_stats(
    P: np.ndarray,
    y: np.ndarray,
    sw: np.ndarray,
    n_folds: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute per-fold weighted sufficient statistics in one O(N K^2) pass.

    Returns arrays indexed by fold ``f``:
    ``(w_sum[f], p_sum[f, K], y_sum[f], y_sq[f], gram[f, K, K], rhs[f, K])``.
    """
    n, k = P.shape
    # Deterministic strided fold assignment (avoids sorting bias on ordered datasets).
    fold_ids = np.arange(n, dtype=np.int64) % n_folds
    w_sum = np.zeros(n_folds, dtype=np.float64)
    p_sum = np.zeros((n_folds, k), dtype=np.float64)
    y_sum = np.zeros(n_folds, dtype=np.float64)
    y_sq = np.zeros(n_folds, dtype=np.float64)
    gram = np.zeros((n_folds, k, k), dtype=np.float64)
    rhs = np.zeros((n_folds, k), dtype=np.float64)

    for f in range(n_folds):
        mask = fold_ids == f
        Pf = P[mask]
        yf = y[mask]
        wf = sw[mask]
        ws = float(np.sum(wf))
        w_sum[f] = ws
        if ws <= 0.0:
            continue
        Pw = Pf * wf[:, None]
        p_sum[f] = np.sum(Pw, axis=0)
        y_sum[f] = float(np.dot(wf, yf))
        y_sq[f] = float(np.dot(wf, yf * yf))
        gram[f] = Pw.T @ Pf
        rhs[f] = Pw.T @ yf
    return w_sum, p_sum, y_sum, y_sq, gram, rhs


def _center_stats(
    ws: float,
    ps: np.ndarray,
    ys: float,
    gram: np.ndarray,
    rhs: np.ndarray,
    fit_intercept: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return centered (gram_c, rhs_c, p_mean, y_mean) for a training split."""
    if not fit_intercept or ws <= 0.0:
        return gram, rhs, np.zeros_like(ps), 0.0
    p_mean = ps / ws
    y_mean = ys / ws
    gram_c = gram - ws * np.outer(p_mean, p_mean)
    # Clamp numerical noise on symmetry / diagonal.
    gram_c = 0.5 * (gram_c + gram_c.T)
    np.fill_diagonal(gram_c, np.maximum(np.diag(gram_c), 0.0))
    rhs_c = rhs - ws * y_mean * p_mean
    return gram_c, rhs_c, p_mean, y_mean


def _val_weighted_sse(
    w: np.ndarray,
    intercept: float,
    ws: float,
    ps: np.ndarray,
    ys: float,
    ysq: float,
    gram: np.ndarray,
    rhs: np.ndarray,
) -> float:
    """Exact weighted sum of squared errors ||P w + b - y||_W^2 from fold sufficient statistics."""
    quad = float(w @ (gram @ w))
    lin_py = float(np.dot(w, rhs))
    lin_p = float(np.dot(w, ps))
    sse = quad + ws * (intercept * intercept) + ysq + 2.0 * intercept * lin_p - 2.0 * lin_py - 2.0 * intercept * ys
    return max(0.0, sse)


class RidgeBlender:
    """Lightweight Ridge meta-learner that selects ensemble member weights and prunes weak members.

    Parameters
    ----------
    alphas : float or sequence of float or None, default=None
        Candidate L2 regularization strengths (scaled by total sample weight internally
        or evaluated directly via ``cv``-fold cross-validation). Defaults to 25 log-spaced
        values in ``[1e-3, 1e5]``. Pass a single float to skip CV alpha selection.
    non_negative : bool, default=True
        If True, constrain all member weights to be ``>= 0`` via exact coordinate descent
        on the ``K x K`` Gram matrix. Strongly recommended for ensembling correlated trees.
    min_weight : float, default=0.01
        Pruning threshold on relative member weight ``|w_j| / sum(|w|)``. Members below
        ``min_weight`` are dropped (assigned exact weight ``0.0``) and weights are refitted
        on the surviving members. Set to ``0.0`` to keep all members.
    fit_intercept : bool, default=True
        Whether to fit an unpenalized intercept term.
    normalize_weights : bool, default=False
        If True, rescale final weights so ``sum(weights_) == 1.0`` (requires non-zero total
        weight). Useful when preserving simplex convex combinations (e.g. probability blends).
    cv : int, default=5
        Number of internal cross-validation folds used to pick the best ``alpha`` from
        ``alphas``. Ignored when ``alphas`` contains a single value.
    max_iter : int, default=1000
        Maximum coordinate descent sweeps for ``non_negative=True``.
    tol : float, default=1e-9
        Coordinate descent convergence tolerance.
    """

    def __init__(
        self,
        *,
        alphas: Optional[Union[float, Sequence[float]]] = None,
        non_negative: bool = True,
        min_weight: float = 0.01,
        fit_intercept: bool = True,
        normalize_weights: bool = False,
        cv: int = 5,
        max_iter: int = 1000,
        tol: float = 1e-9,
    ):
        if alphas is None:
            alpha_list = list(_DEFAULT_ALPHAS)
        elif isinstance(alphas, (int, float, np.floating, np.integer)):
            alpha_list = [float(alphas)]
        else:
            alpha_list = [float(a) for a in alphas]
        if not alpha_list or any((not np.isfinite(a)) or a < 0.0 for a in alpha_list):
            raise ValueError(f"alphas must be non-empty finite values >= 0, got {alphas!r}")
        if not (0.0 <= float(min_weight) < 1.0):
            raise ValueError(f"min_weight must be in [0, 1), got {min_weight}")
        if int(cv) < 2:
            raise ValueError(f"cv must be >= 2, got {cv}")

        self.alphas: Tuple[float, ...] = tuple(alpha_list)
        self.non_negative: bool = bool(non_negative)
        self.min_weight: float = float(min_weight)
        self.fit_intercept: bool = bool(fit_intercept)
        self.normalize_weights: bool = bool(normalize_weights)
        self.cv: int = int(cv)
        self.max_iter: int = int(max_iter)
        self.tol: float = float(tol)

        self.weights_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0
        self.kept_indices_: Optional[np.ndarray] = None
        self.dropped_indices_: Optional[np.ndarray] = None
        self.alpha_: float = 0.0
        self.cv_scores_: Dict[float, float] = {}
        self.n_members_: int = 0

    def _fit_subset(
        self,
        P: np.ndarray,
        y: np.ndarray,
        sw: np.ndarray,
    ) -> Tuple[np.ndarray, float, float, Dict[float, float]]:
        n, k = P.shape
        total_w = float(np.sum(sw))
        if total_w <= 0.0:
            raise ValueError("Sum of sample_weight must be > 0.")

        n_folds = min(self.cv, n)
        cv_scores: Dict[float, float] = {}

        if len(self.alphas) == 1 or n_folds < 2:
            best_alpha = self.alphas[0]
        else:
            w_f, p_f, y_f, ysq_f, g_f, r_f = _fit_fold_stats(P, y, sw, n_folds)
            w_tot = float(np.sum(w_f))
            p_tot = np.sum(p_f, axis=0)
            y_tot = float(np.sum(y_f))
            g_tot = np.sum(g_f, axis=0)
            r_tot = np.sum(r_f, axis=0)

            # Precompute centered training Gram matrices per fold once.
            train_splits = []
            for f in range(n_folds):
                wt = w_tot - w_f[f]
                if wt <= 0.0 or w_f[f] <= 0.0:
                    continue
                gc, rc, pm, ym = _center_stats(
                    wt,
                    p_tot - p_f[f],
                    y_tot - y_f[f],
                    g_tot - g_f[f],
                    r_tot - r_f[f],
                    self.fit_intercept,
                )
                train_splits.append((f, gc, rc, pm, ym))

            best_alpha = self.alphas[0]
            best_mse = float("inf")
            for alpha in self.alphas:
                sse_total = 0.0
                val_w_total = 0.0
                for f, gc, rc, pm, ym in train_splits:
                    # Scale alpha proportionally to training-fold sample weight so the
                    # selected regularization strength transfers cleanly to the full fit.
                    w_tr = _solve_ridge_gram(
                        gc,
                        rc,
                        alpha * (w_tot - w_f[f]) / max(w_tot, 1e-12),
                        non_negative=self.non_negative,
                        max_iter=self.max_iter,
                        tol=self.tol,
                    )
                    b_tr = (ym - float(np.dot(pm, w_tr))) if self.fit_intercept else 0.0
                    sse_total += _val_weighted_sse(w_tr, b_tr, w_f[f], p_f[f], y_f[f], ysq_f[f], g_f[f], r_f[f])
                    val_w_total += w_f[f]
                mse = sse_total / max(val_w_total, 1e-12)
                cv_scores[alpha] = mse
                if mse < best_mse:
                    best_mse = mse
                    best_alpha = alpha

        # Final fit on full data with best_alpha.
        Pw = P * sw[:, None]
        p_tot = np.sum(Pw, axis=0)
        y_tot = float(np.dot(sw, y))
        g_tot = Pw.T @ P
        r_tot = Pw.T @ y
        gc, rc, pm, ym = _center_stats(total_w, p_tot, y_tot, g_tot, r_tot, self.fit_intercept)
        w = _solve_ridge_gram(
            gc,
            rc,
            best_alpha,
            non_negative=self.non_negative,
            max_iter=self.max_iter,
            tol=self.tol,
        )
        intercept = (ym - float(np.dot(pm, w))) if self.fit_intercept else 0.0
        return w, intercept, best_alpha, cv_scores

    def fit(
        self,
        member_predictions: np.ndarray,
        y: np.ndarray,
        *,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "RidgeBlender":
        """Fit Ridge ensemble weights on ``(N, K)`` member predictions and prune weak members."""
        P = np.asarray(member_predictions, dtype=np.float64)
        if P.ndim == 1:
            P = P.reshape(-1, 1)
        if P.ndim != 2 or P.shape[0] == 0 or P.shape[1] == 0:
            raise ValueError(f"member_predictions must be a non-empty 2-D array, got shape {P.shape}")
        if not np.all(np.isfinite(P)):
            raise ValueError("member_predictions must contain only finite values.")

        y_arr = np.asarray(y, dtype=np.float64).ravel()
        n, k = P.shape
        if y_arr.shape[0] != n:
            raise ValueError(f"y length ({y_arr.shape[0]}) != member_predictions rows ({n})")
        if not np.all(np.isfinite(y_arr)):
            raise ValueError("y must contain only finite values.")

        if sample_weight is None:
            sw = np.ones(n, dtype=np.float64)
        else:
            sw = np.asarray(sample_weight, dtype=np.float64).ravel()
            if sw.shape[0] != n:
                raise ValueError(f"sample_weight length ({sw.shape[0]}) != rows ({n})")
            if np.any(sw < 0.0) or not np.all(np.isfinite(sw)):
                raise ValueError("sample_weight must be finite and non-negative.")

        w_init, intercept, best_alpha, cv_scores = self._fit_subset(P, y_arr, sw)

        # Prune members below min_weight (relative L1 weight share) and refit on the kept subset.
        total_abs = float(np.sum(np.abs(w_init)))
        if self.min_weight > 0.0 and total_abs > 0.0:
            rel = np.abs(w_init) / total_abs
            kept = np.flatnonzero(rel >= self.min_weight)
            if kept.size == 0:
                kept = np.array([int(np.argmax(np.abs(w_init)))], dtype=np.int64)
        elif total_abs > 0.0:
            kept = np.flatnonzero(np.abs(w_init) > 0.0)
            if kept.size == 0:
                kept = np.arange(k, dtype=np.int64)
        else:
            # Degenerate constant target / zero signal: fall back to uniform weights.
            kept = np.arange(k, dtype=np.int64)
            w_init = np.full(k, 1.0 / k, dtype=np.float64)

        if kept.size < k:
            w_kept, intercept, best_alpha, cv_scores = self._fit_subset(P[:, kept], y_arr, sw)
            # Guard against degenerate zeroing on refit.
            if float(np.sum(np.abs(w_kept))) <= 0.0:
                w_kept = w_init[kept]
            w_full = np.zeros(k, dtype=np.float64)
            w_full[kept] = w_kept
        else:
            w_full = w_init.copy()

        # Recompute kept/dropped after refit (in case non-negative refit zeroed another member).
        active_mask = np.abs(w_full) > 0.0
        if not np.any(active_mask):
            w_full[:] = 1.0 / k
            active_mask[:] = True

        if self.normalize_weights:
            w_sum = float(np.sum(w_full))
            if abs(w_sum) > 1e-12:
                w_full = w_full / w_sum
                if self.fit_intercept:
                    # Recompute optimal intercept for the normalized weights.
                    total_w = float(np.sum(sw))
                    intercept = float(np.dot(sw, y_arr - P @ w_full) / total_w)

        self.weights_ = w_full
        self.intercept_ = float(intercept)
        self.kept_indices_ = np.flatnonzero(active_mask).astype(np.int64)
        self.dropped_indices_ = np.flatnonzero(~active_mask).astype(np.int64)
        self.alpha_ = float(best_alpha)
        self.cv_scores_ = cv_scores
        self.n_members_ = k
        return self

    def predict(self, member_predictions: np.ndarray) -> np.ndarray:
        """Compute weighted ensemble predictions ``P @ weights_ + intercept_``."""
        if self.weights_ is None:
            raise ValueError("RidgeBlender has not been fitted yet.")
        P = np.asarray(member_predictions, dtype=np.float64)
        if P.ndim == 1:
            P = P.reshape(-1, 1)
        if P.ndim != 2 or P.shape[1] != self.n_members_:
            raise ValueError(f"Expected member_predictions with {self.n_members_} columns, got shape {P.shape}")
        return P @ self.weights_ + self.intercept_

    def summary(self) -> Dict[str, Any]:
        """Return a concise dictionary summarizing learned weights and pruning decisions."""
        if self.weights_ is None or self.kept_indices_ is None or self.dropped_indices_ is None:
            raise ValueError("RidgeBlender has not been fitted yet.")
        return {
            "alpha": self.alpha_,
            "intercept": self.intercept_,
            "num_members": self.n_members_,
            "num_kept": int(self.kept_indices_.size),
            "num_dropped": int(self.dropped_indices_.size),
            "kept_indices": self.kept_indices_.tolist(),
            "dropped_indices": self.dropped_indices_.tolist(),
            "weights": self.weights_.tolist(),
        }
