# coding: utf-8
"""Instance-Based Tree Uncertainty (IBUG) wrapper backed by native C++/CUDA kernels."""

from __future__ import annotations

import ctypes
import math
from typing import Any, Optional, Sequence, Tuple, Union

import numpy as np

from .basic import _LIB, Booster, _safe_call

__all__ = ["IBUGRegressor"]

_AFFINITY_MODES = {
    "count": 0,
    "cooccurrence": 0,
    "normalized": 1,
    "proximity": 1,
}

_INTERVAL_MODES = {
    "gaussian": 0,
    "normal": 0,
    "empirical": 1,
    "quantile": 1,
}


def _to_host_ndarray(arr: Any) -> np.ndarray:
    if isinstance(arr, np.ndarray):
        return arr
    if hasattr(arr, "get") and callable(arr.get):
        return np.asarray(arr.get())
    if hasattr(arr, "detach") and hasattr(arr, "cpu"):
        return np.asarray(arr.detach().cpu().numpy())
    return np.asarray(arr)


def _resolve_device(device: Optional[str]) -> Tuple[bool, Optional[str]]:
    if device is None:
        return False, None
    dev = str(device).strip().lower()
    if dev in ("cuda", "gpu"):
        return True, "cuda"
    if dev == "cpu":
        return False, "cpu"
    raise ValueError(f"Unsupported device {device!r}; expected 'cpu', 'cuda', or None.")


def _parse_affinity(affinity: str) -> int:
    key = str(affinity).strip().lower()
    if key not in _AFFINITY_MODES:
        raise ValueError(f"Unknown affinity {affinity!r}; expected 'count' or 'normalized'.")
    return _AFFINITY_MODES[key]


def _parse_interval_method(method: str) -> int:
    key = str(method).strip().lower()
    if key not in _INTERVAL_MODES:
        raise ValueError(f"Unknown interval method {method!r}; expected 'gaussian' or 'empirical'.")
    return _INTERVAL_MODES[key]


class IBUGRegressor:
    """Instance-Based Uncertainty for Gradient-Boosted Trees (IBUG, Brophy et al., ICML 2022).

    Works post-hoc on any trained single-output Falcata Booster (GBDT, RF, DART,
    oblivious, sparse oblique, or loaded from text/FALB) by building a native CSR
    inverted leaf index and computing exact leaf co-occurrence affinities on CPU or CUDA.

    Parameters
    ----------
    booster : Booster
        Trained single-output regression Falcata Booster.
    k : int, optional (default=11)
        Number of highest-affinity training neighbors used to estimate local uncertainty.
    affinity : str, optional (default="count")
        Leaf affinity kernel: ``"count"`` (unweighted leaf co-occurrence count) or
        ``"normalized"`` (leaf-size-normalized Breiman-Cutler proximity).
    weighted : bool, optional (default=False)
        If True, weight neighbor moments and empirical quantiles by leaf affinity.
    use_point_preds : bool, optional (default=True)
        If True, center predictive mean and Gaussian intervals on ``booster.predict(X)``
        while estimating variance from the ``k`` leaf neighbors (IBUG paper default).
        If False, use the ``k``-neighbor mean as the predictive mean.
    gamma : float, optional (default=1.0)
        Multiplicative variance calibration factor (``var = gamma * s_k^2 + delta``).
    delta : float, optional (default=0.0)
        Additive variance calibration floor (``>= 0``).
    device : str or None, optional (default=None)
        Execution backend for leaf prediction and affinity queries: ``"cpu"``, ``"cuda"``,
        or ``None`` (CPU affinity, default booster prediction device).
    gpu_device_id : int, optional (default=0)
        CUDA device ordinal when ``device="cuda"``.
    start_iteration : int, optional (default=0)
        First tree iteration to include when extracting leaf assignments.
    num_iteration : int or None, optional (default=None)
        Number of tree iterations to include (None uses all / ``best_iteration``).
    """

    def __init__(
        self,
        booster: Booster,
        *,
        k: int = 11,
        affinity: str = "count",
        weighted: bool = False,
        use_point_preds: bool = True,
        gamma: float = 1.0,
        delta: float = 0.0,
        device: Optional[str] = None,
        gpu_device_id: int = 0,
        start_iteration: int = 0,
        num_iteration: Optional[int] = None,
    ) -> None:
        if not isinstance(booster, Booster):
            raise TypeError(f"booster must be a falcata.Booster, got {type(booster).__name__}")
        if booster.num_model_per_iteration() != 1:
            raise ValueError(
                f"IBUGRegressor requires a single-output Booster (got {booster.num_model_per_iteration()} outputs/iter)."
            )
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) < 1:
            raise ValueError(f"k must be an integer >= 1, got {k!r}")
        gamma_f = float(gamma)
        delta_f = float(delta)
        if not math.isfinite(gamma_f) or gamma_f < 0.0:
            raise ValueError(f"gamma must be finite and >= 0, got {gamma!r}")
        if not math.isfinite(delta_f) or delta_f < 0.0:
            raise ValueError(f"delta must be finite and >= 0, got {delta!r}")
        self.booster = booster
        self.k = int(k)
        self.affinity = str(affinity).strip().lower()
        self._affinity_mode = _parse_affinity(self.affinity)
        self.weighted = bool(weighted)
        self.use_point_preds = bool(use_point_preds)
        self.gamma = gamma_f
        self.delta = delta_f
        self._use_cuda, self._pred_device = _resolve_device(device)
        self.device = self._pred_device or "cpu"
        self.gpu_device_id = int(gpu_device_id)
        self.start_iteration = int(start_iteration)
        self.num_iteration = num_iteration
        self._handle: Optional[ctypes.c_void_p] = None
        self._num_train: int = 0
        self._num_trees: int = 0
        self.best_val_nll_: Optional[float] = None

    def close(self) -> None:
        """Release native C++/CUDA inverted leaf index resources."""
        if getattr(self, "_handle", None) is not None:
            _LIB.FLC_IBUGFree(self._handle)
            self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> "IBUGRegressor":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _require_fitted(self) -> ctypes.c_void_p:
        if self._handle is None:
            raise RuntimeError("IBUGRegressor must be fitted with fit(X_train, y_train) before predicting.")
        return self._handle

    def _extract_leaves(self, X: Any, use_cuda: Optional[bool] = None) -> np.ndarray:
        pred_dev = "cuda" if use_cuda is True else ("cpu" if use_cuda is False else self._pred_device)
        leaves = _to_host_ndarray(
            self.booster.predict(
                X,
                start_iteration=self.start_iteration,
                num_iteration=self.num_iteration,
                pred_leaf=True,
                device=pred_dev,
            )
        )
        if leaves.ndim == 1:
            leaves = leaves.reshape(-1, 1)
        if leaves.ndim != 2:
            raise ValueError(f"Expected 2D leaf index array, got shape {leaves.shape}")
        return np.ascontiguousarray(leaves, dtype=np.int32)

    def _extract_point_preds(self, X: Any, use_cuda: Optional[bool] = None) -> np.ndarray:
        pred_dev = "cuda" if use_cuda is True else ("cpu" if use_cuda is False else self._pred_device)
        preds = _to_host_ndarray(
            self.booster.predict(
                X,
                start_iteration=self.start_iteration,
                num_iteration=self.num_iteration,
                raw_score=False,
                device=pred_dev,
            )
        )
        preds = np.ascontiguousarray(preds, dtype=np.float64)
        if preds.ndim != 1:
            raise ValueError(f"Expected 1D point predictions, got shape {preds.shape}")
        return preds

    def fit(
        self,
        X_train: Any,
        y_train: Any,
        *,
        X_val: Any = None,
        y_val: Any = None,
        k_grid: Optional[Sequence[int]] = None,
    ) -> "IBUGRegressor":
        """Index training leaf assignments and optionally calibrate ``(k, gamma, delta)`` on validation data."""
        y_arr = np.ascontiguousarray(_to_host_ndarray(y_train), dtype=np.float64).reshape(-1)
        leaves = self._extract_leaves(X_train)
        if leaves.shape[0] != y_arr.shape[0]:
            raise ValueError(f"X_train rows ({leaves.shape[0]}) != y_train length ({y_arr.shape[0]})")
        if leaves.shape[0] < 1 or leaves.shape[1] < 1:
            raise ValueError(f"Training leaf matrix must be non-empty, got shape {leaves.shape}")

        handle = ctypes.c_void_p()
        _safe_call(
            _LIB.FLC_IBUGCreate(
                leaves.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                y_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int32(int(leaves.shape[0])),
                ctypes.c_int32(int(leaves.shape[1])),
                ctypes.byref(handle),
            )
        )
        self.close()
        self._handle = handle
        self._num_train = int(leaves.shape[0])
        self._num_trees = int(leaves.shape[1])

        if (X_val is None) != (y_val is None):
            raise ValueError("X_val and y_val must either both be provided or both be None.")
        if X_val is not None and y_val is not None:
            self.calibrate(X_val, y_val, k_grid=k_grid)
        return self

    def calibrate(
        self,
        X_val: Any,
        y_val: Any,
        *,
        k_grid: Optional[Sequence[int]] = None,
        device: Optional[str] = None,
    ) -> Tuple[int, float, float, float]:
        """Tune ``(k, gamma, delta)`` on validation data minimizing Gaussian NLL.

        Computes top-``max(k_grid)`` leaf affinities once and profiles exact MLE ``gamma(rho)``
        over ``rho = delta / gamma``. Updates ``self.k``, ``self.gamma``, ``self.delta``, and
        ``self.best_val_nll_`` in place.

        Returns
        -------
        tuple of (best_k, best_gamma, best_delta, best_val_nll)
        """
        handle = self._require_fitted()
        use_cuda = self._use_cuda if device is None else _resolve_device(device)[0]
        y_arr = np.ascontiguousarray(_to_host_ndarray(y_val), dtype=np.float64).reshape(-1)
        val_leaves = self._extract_leaves(X_val, use_cuda=use_cuda)
        if val_leaves.shape[0] != y_arr.shape[0]:
            raise ValueError(f"X_val rows ({val_leaves.shape[0]}) != y_val length ({y_arr.shape[0]})")

        if k_grid is None:
            default_ks = [5, 11, 21, 51, 101]
            ks = [kc for kc in default_ks if kc <= self._num_train]
            if not ks:
                ks = [self._num_train]
        else:
            ks = [int(kc) for kc in k_grid]
            if not ks:
                raise ValueError("k_grid must be non-empty.")
        k_arr = np.ascontiguousarray(ks, dtype=np.int32)

        pts_arr: Optional[np.ndarray] = None
        pts_ptr: Any = None
        if self.use_point_preds:
            pts_arr = self._extract_point_preds(X_val, use_cuda=use_cuda)
            pts_ptr = pts_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        best_k = ctypes.c_int32(0)
        best_gamma = ctypes.c_double(0.0)
        best_delta = ctypes.c_double(0.0)
        best_nll = ctypes.c_double(0.0)
        _safe_call(
            _LIB.FLC_IBUGCalibrate(
                handle,
                val_leaves.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                y_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                pts_ptr,
                ctypes.c_int32(int(val_leaves.shape[0])),
                ctypes.c_int32(int(val_leaves.shape[1])),
                k_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_int32(int(k_arr.shape[0])),
                ctypes.c_int32(self._affinity_mode),
                ctypes.c_int32(1 if self.weighted else 0),
                ctypes.c_int32(1 if self.use_point_preds else 0),
                ctypes.c_int32(1 if use_cuda else 0),
                ctypes.c_int32(self.gpu_device_id),
                ctypes.byref(best_k),
                ctypes.byref(best_gamma),
                ctypes.byref(best_delta),
                ctypes.byref(best_nll),
            )
        )
        self.k = int(best_k.value)
        self.gamma = float(best_gamma.value)
        self.delta = float(best_delta.value)
        self.best_val_nll_ = float(best_nll.value)
        return self.k, self.gamma, self.delta, self.best_val_nll_

    def predict(
        self,
        X: Any,
        *,
        return_std: bool = False,
        return_var: bool = False,
        k: Optional[int] = None,
        device: Optional[str] = None,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Predict conditional mean and optionally calibrated predictive std or variance."""
        if return_std and return_var:
            raise ValueError("Specify at most one of return_std=True or return_var=True.")
        handle = self._require_fitted()
        use_cuda = self._use_cuda if device is None else _resolve_device(device)[0]
        k_use = self.k if k is None else int(k)
        leaves = self._extract_leaves(X, use_cuda=use_cuda)
        nrow = int(leaves.shape[0])

        pts_arr: Optional[np.ndarray] = None
        pts_ptr: Any = None
        if self.use_point_preds and nrow > 0:
            pts_arr = self._extract_point_preds(X, use_cuda=use_cuda)
            pts_ptr = pts_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        out_mean = np.empty(nrow, dtype=np.float64)
        out_var = np.empty(nrow, dtype=np.float64)
        _safe_call(
            _LIB.FLC_IBUGPredict(
                handle,
                leaves.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if nrow > 0 else None,
                pts_ptr,
                ctypes.c_int32(nrow),
                ctypes.c_int32(int(leaves.shape[1])),
                ctypes.c_int32(k_use),
                ctypes.c_int32(self._affinity_mode),
                ctypes.c_int32(1 if self.weighted else 0),
                ctypes.c_double(self.gamma),
                ctypes.c_double(self.delta),
                ctypes.c_double(0.1),
                ctypes.c_int32(0),
                ctypes.c_int32(1 if use_cuda else 0),
                ctypes.c_int32(self.gpu_device_id),
                out_mean.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if nrow > 0 else None,
                out_var.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if nrow > 0 else None,
                None,
                None,
                None,
                None,
            )
        )
        if return_var:
            return out_mean, out_var
        if return_std:
            return out_mean, np.sqrt(np.maximum(out_var, 0.0))
        return out_mean

    def predict_interval(
        self,
        X: Any,
        *,
        alpha: float = 0.1,
        method: str = "gaussian",
        k: Optional[int] = None,
        device: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict ``(mean, lower, upper)`` symmetric ``(1 - alpha)`` predictive intervals.

        Parameters
        ----------
        X : array-like
            Test feature matrix.
        alpha : float, optional (default=0.1)
            Miscoverage level strictly in ``(0, 1)``.
        method : str, optional (default="gaussian")
            ``"gaussian"`` for calibrated ``mean +/- z * sqrt(gamma * s_k^2 + delta)`` intervals,
            or ``"empirical"`` for non-parametric empirical quantiles of the ``k`` leaf neighbors.
        k : int or None, optional (default=None)
            Optional neighbor count override.
        device : str or None, optional (default=None)
            Optional execution device override (``"cpu"`` or ``"cuda"``).
        """
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.floating, np.integer)):
            raise TypeError(f"alpha must be a finite real number in (0, 1), got {type(alpha).__name__}")
        alpha_f = float(alpha)
        if not math.isfinite(alpha_f) or not (0.0 < alpha_f < 1.0):
            raise ValueError(f"alpha must be finite and strictly in (0, 1), got {alpha!r}")
        interval_mode = _parse_interval_method(method)
        handle = self._require_fitted()
        use_cuda = self._use_cuda if device is None else _resolve_device(device)[0]
        k_use = self.k if k is None else int(k)
        leaves = self._extract_leaves(X, use_cuda=use_cuda)
        nrow = int(leaves.shape[0])

        pts_arr: Optional[np.ndarray] = None
        pts_ptr: Any = None
        if self.use_point_preds and nrow > 0:
            pts_arr = self._extract_point_preds(X, use_cuda=use_cuda)
            pts_ptr = pts_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        out_mean = np.empty(nrow, dtype=np.float64)
        out_lower = np.empty(nrow, dtype=np.float64)
        out_upper = np.empty(nrow, dtype=np.float64)
        _safe_call(
            _LIB.FLC_IBUGPredict(
                handle,
                leaves.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if nrow > 0 else None,
                pts_ptr,
                ctypes.c_int32(nrow),
                ctypes.c_int32(int(leaves.shape[1])),
                ctypes.c_int32(k_use),
                ctypes.c_int32(self._affinity_mode),
                ctypes.c_int32(1 if self.weighted else 0),
                ctypes.c_double(self.gamma),
                ctypes.c_double(self.delta),
                ctypes.c_double(alpha_f),
                ctypes.c_int32(interval_mode),
                ctypes.c_int32(1 if use_cuda else 0),
                ctypes.c_int32(self.gpu_device_id),
                out_mean.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if nrow > 0 else None,
                None,
                None,
                None,
                out_lower.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if nrow > 0 else None,
                out_upper.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if nrow > 0 else None,
            )
        )
        return out_mean, out_lower, out_upper
