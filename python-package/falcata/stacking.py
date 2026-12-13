# coding: utf-8
"""Thin Python wrapper for Falcata's C++ / CUDA Ridge ensemble blender.

All numerical computation — per-fold FP64 Gram sufficient statistics (CUDA or OpenMP CPU),
default regularization grid construction, K-fold cross-validation, exact non-negative
coordinate descent / linear solving, member pruning + zero-rescan subset refitting, and
linear blend prediction — runs natively in ``lib_falcata`` via ``FLC_RidgeBlendFit`` and
``FLC_RidgeBlendPredict``.
"""

from __future__ import annotations

import ctypes
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np

from .basic import _LIB, _safe_call

__all__ = [
    "RidgeBlender",
]

_DEVICE_MAP: Dict[str, int] = {
    "auto": 0,
    "cpu": 1,
    "cuda": 2,
}


def _ridge_blend_predict(
    member_predictions: np.ndarray,
    weights: np.ndarray,
    intercept: float,
    device: str = "auto",
) -> np.ndarray:
    """Thin C ABI dispatch for ``P @ weights + intercept`` via ``FLC_RidgeBlendPredict``."""
    P = np.ascontiguousarray(member_predictions, dtype=np.float64)
    if P.ndim == 1:
        P = P.reshape(-1, 1)
    n, k = int(P.shape[0]), int(P.shape[1])
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    w_arr = np.ascontiguousarray(weights, dtype=np.float64)
    _safe_call(
        _LIB.FLC_RidgeBlendPredict(
            P.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int64(n),
            ctypes.c_int(k),
            w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_double(float(intercept)),
            ctypes.c_int(_DEVICE_MAP[str(device).lower()]),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    )
    return out


class RidgeBlender:
    """Lightweight C++ / CUDA Ridge meta-learner for ensemble weighting and member pruning.

    Parameters
    ----------
    alphas : float or sequence of float or None, default=None
        Candidate L2 regularization strengths evaluated via ``cv``-fold Gram-matrix
        cross-validation. When None, uses Falcata's native C++ default log-spaced grid.
        Pass a single float to skip CV alpha selection.
    non_negative : bool, default=True
        If True, constrain all member weights to be ``>= 0`` via exact coordinate descent
        on the ``K x K`` Gram matrix in C++. Strongly recommended for correlated trees.
    min_weight : float, default=0.01
        Pruning threshold on relative member weight ``|w_j| / sum(|w|)``. Members below
        ``min_weight`` are dropped (assigned exact weight ``0.0``) and weights are refitted
        on the surviving members using the precomputed fold sufficient statistics.
        Set to ``0.0`` to keep all members.
    fit_intercept : bool, default=True
        Whether to fit an unpenalized intercept term.
    normalize_weights : bool, default=False
        If True, rescale final active weights so ``sum(weights_) == 1.0`` (requires a
        strictly positive sum of active weights).
    cv : int, default=5
        Number of internal cross-validation folds used to pick the best ``alpha``.
        Ignored when ``alphas`` contains a single value.
    max_iter : int, default=1000
        Maximum coordinate descent sweeps for ``non_negative=True``.
    tol : float, default=1e-9
        Coordinate descent convergence tolerance.
    device : {'auto', 'cpu', 'cuda'}, default='auto'
        Execution backend for sufficient statistics and blend prediction.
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
        device: str = "auto",
    ):
        if alphas is None:
            self.alphas: Optional[Tuple[float, ...]] = None
        elif isinstance(alphas, (int, float, np.floating, np.integer)):
            a_val = float(alphas)
            if not np.isfinite(a_val) or a_val < 0.0:
                raise ValueError(f"alphas must be finite values >= 0, got {alphas!r}")
            self.alphas = (a_val,)
        else:
            alpha_list = [float(a) for a in alphas]
            if not alpha_list or any((not np.isfinite(a)) or a < 0.0 for a in alpha_list):
                raise ValueError(f"alphas must be non-empty finite values >= 0, got {alphas!r}")
            self.alphas = tuple(alpha_list)
        if not (0.0 <= float(min_weight) < 1.0):
            raise ValueError(f"min_weight must be in [0, 1), got {min_weight}")
        if int(cv) < 2:
            raise ValueError(f"cv must be >= 2, got {cv}")
        if int(max_iter) <= 0:
            raise ValueError(f"max_iter must be > 0, got {max_iter}")
        if not np.isfinite(float(tol)) or float(tol) < 0.0:
            raise ValueError(f"tol must be finite and >= 0, got {tol}")
        dev_key = str(device).lower()
        if dev_key not in _DEVICE_MAP:
            raise ValueError(f"device must be 'auto', 'cpu', or 'cuda', got {device!r}")

        self.non_negative: bool = bool(non_negative)
        self.min_weight: float = float(min_weight)
        self.fit_intercept: bool = bool(fit_intercept)
        self.normalize_weights: bool = bool(normalize_weights)
        self.cv: int = int(cv)
        self.max_iter: int = int(max_iter)
        self.tol: float = float(tol)
        self.device: str = dev_key

        self.weights_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0
        self.kept_indices_: Optional[np.ndarray] = None
        self.dropped_indices_: Optional[np.ndarray] = None
        self.alpha_: float = 0.0
        self.cv_scores_: Dict[float, float] = {}
        self.elapsed_ms_: float = 0.0
        self.n_members_: int = 0

    def fit(
        self,
        member_predictions: np.ndarray,
        y: np.ndarray,
        *,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "RidgeBlender":
        """Fit Ridge ensemble weights on ``(N, K)`` member predictions in C++ / CUDA."""
        P = np.ascontiguousarray(member_predictions, dtype=np.float64)
        if P.ndim == 1:
            P = P.reshape(-1, 1)
        if P.ndim != 2 or P.shape[0] == 0 or P.shape[1] == 0:
            raise ValueError(f"member_predictions must be a non-empty 2-D array, got shape {P.shape}")

        y_arr = np.ascontiguousarray(np.asarray(y, dtype=np.float64).ravel())
        n, k = int(P.shape[0]), int(P.shape[1])
        if y_arr.shape[0] != n:
            raise ValueError(f"y length ({y_arr.shape[0]}) != member_predictions rows ({n})")

        sw_ptr: Any = None
        sw_arr: Optional[np.ndarray] = None
        if sample_weight is not None:
            sw_arr = np.ascontiguousarray(np.asarray(sample_weight, dtype=np.float64).ravel())
            if sw_arr.shape[0] != n:
                raise ValueError(f"sample_weight length ({sw_arr.shape[0]}) != rows ({n})")
            sw_ptr = sw_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        alpha_arr: Optional[np.ndarray] = None
        if self.alphas is None:
            default_n = ctypes.c_int(0)
            _safe_call(_LIB.FLC_RidgeBlendDefaultNumAlphas(ctypes.byref(default_n)))
            eff_num_alphas = int(default_n.value)
            alphas_ptr: Any = None
            in_num_alphas = 0
        else:
            alpha_arr = np.ascontiguousarray(self.alphas, dtype=np.float64)
            eff_num_alphas = int(alpha_arr.shape[0])
            alphas_ptr = alpha_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            in_num_alphas = eff_num_alphas

        out_weights = np.zeros(k, dtype=np.float64)
        out_intercept = ctypes.c_double(0.0)
        out_kept = np.zeros(k, dtype=np.int32)
        out_num_kept = ctypes.c_int(0)
        out_best_alpha = ctypes.c_double(0.0)
        out_alphas = np.empty(eff_num_alphas, dtype=np.float64)
        out_cv_scores = np.full(eff_num_alphas, np.nan, dtype=np.float64)
        out_elapsed_ms = ctypes.c_double(0.0)

        _safe_call(
            _LIB.FLC_RidgeBlendFit(
                P.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                y_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                sw_ptr,
                ctypes.c_int64(n),
                ctypes.c_int(k),
                alphas_ptr,
                ctypes.c_int(in_num_alphas),
                ctypes.c_int(1 if self.non_negative else 0),
                ctypes.c_double(self.min_weight),
                ctypes.c_int(1 if self.fit_intercept else 0),
                ctypes.c_int(1 if self.normalize_weights else 0),
                ctypes.c_int(self.cv),
                ctypes.c_int(self.max_iter),
                ctypes.c_double(self.tol),
                ctypes.c_int(_DEVICE_MAP[self.device]),
                out_weights.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(out_intercept),
                out_kept.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                ctypes.byref(out_num_kept),
                ctypes.byref(out_best_alpha),
                ctypes.c_int(eff_num_alphas),
                out_alphas.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out_cv_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(out_elapsed_ms),
            )
        )

        kept_count = int(out_num_kept.value)
        kept_idx = out_kept[:kept_count].astype(np.int64, copy=True)
        kept_mask = np.zeros(k, dtype=bool)
        if kept_count > 0:
            kept_mask[kept_idx] = True

        self.weights_ = out_weights
        self.intercept_ = float(out_intercept.value)
        self.kept_indices_ = kept_idx
        self.dropped_indices_ = np.flatnonzero(~kept_mask).astype(np.int64)
        self.alpha_ = float(out_best_alpha.value)
        self.cv_scores_ = {float(a): float(s) for a, s in zip(out_alphas, out_cv_scores, strict=True) if np.isfinite(s)}
        self.elapsed_ms_ = float(out_elapsed_ms.value)
        self.n_members_ = k
        return self

    def predict(self, member_predictions: np.ndarray) -> np.ndarray:
        """Compute weighted ensemble predictions ``P @ weights_ + intercept_`` in C++ / CUDA."""
        if self.weights_ is None:
            raise ValueError("RidgeBlender has not been fitted yet.")
        P = np.ascontiguousarray(member_predictions, dtype=np.float64)
        if P.ndim == 1:
            P = P.reshape(-1, 1)
        if P.ndim != 2 or P.shape[1] != self.n_members_:
            raise ValueError(f"Expected member_predictions with {self.n_members_} columns, got shape {P.shape}")
        return _ridge_blend_predict(P, self.weights_, self.intercept_, device=self.device)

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
            "elapsed_ms": self.elapsed_ms_,
        }
