# coding: utf-8
"""Instance-Based Tree Uncertainty (IBUG) wrapper backed by native C++/CUDA kernels."""

from __future__ import annotations

import ctypes
import math
import threading
from typing import Any, Optional, Sequence, Tuple, Union

import numpy as np

from .basic import _LIB, Booster, _safe_call

__all__ = ["IBUGRegressor"]

_INT32_MAX = (1 << 31) - 1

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

_NON_REGRESSION_OBJECTIVES = frozenset(
    {
        "binary",
        "cross_entropy",
        "cross_entropy_lambda",
        "fairgbm",
        "multiclass",
        "multiclassova",
        "multi_label",
        "lambdarank",
        "rank_xendcg",
        "query_softmax",
        "yetirank",
        "distributional",
        "rmse_with_uncertainty",
        "multi_quantile",
        "ordinal_cdf",
        "multi_regression",
        "survival_aft",
        "survival_cox",
    }
)


def _to_host_ndarray(arr: Any) -> np.ndarray:
    """Convert numpy, pandas, CuPy, or PyTorch inputs to a host numpy ndarray safely."""
    if isinstance(arr, np.ndarray):
        return arr
    mod = type(arr).__module__
    if mod.startswith("cupy") and hasattr(arr, "get") and callable(arr.get):
        return np.asarray(arr.get())
    if mod.startswith("torch") and hasattr(arr, "detach") and hasattr(arr, "cpu"):
        return np.asarray(arr.detach().cpu().numpy())
    return np.asarray(arr)


def _validate_target_1d(y: Any, name: str) -> np.ndarray:
    arr = np.ascontiguousarray(_to_host_ndarray(y), dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = np.ascontiguousarray(arr.reshape(-1), dtype=np.float64)
    elif arr.ndim != 1:
        raise ValueError(f"{name} must be 1D (or shape (n, 1)), got shape {arr.shape}")
    return arr


def _validate_bool(val: Any, name: str) -> bool:
    if not isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be a bool, got {type(val).__name__}")
    return bool(val)


def _validate_int(val: Any, name: str, min_val: int, max_val: int = _INT32_MAX) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(val).__name__}")
    iv = int(val)
    if iv < min_val or iv > max_val:
        raise ValueError(f"{name} must be in [{min_val}, {max_val}], got {iv}")
    return iv


def _resolve_device(device: Optional[str]) -> Tuple[int, Optional[str], str]:
    if device is None:
        return 0, None, "cpu"
    dev = str(device).strip().lower()
    if dev in ("cuda", "gpu"):
        return 1, "cuda", "cuda"
    if dev == "metal":
        return 2, "metal", "metal"
    if dev == "cpu":
        return 0, "cpu", "cpu"
    if dev == "auto":
        return -1, None, "auto"
    raise ValueError(f"Unsupported device {device!r}; expected 'cpu', 'cuda', 'metal', 'auto', or None.")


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


def _check_regression_booster(booster: Booster) -> None:
    if not isinstance(booster, Booster):
        raise TypeError(f"booster must be a falcata.Booster, got {type(booster).__name__}")
    if booster.num_model_per_iteration() != 1:
        raise ValueError(
            f"IBUGRegressor requires a single-output regression Booster "
            f"(got {booster.num_model_per_iteration()} outputs/iter)."
        )
    if booster._leaf_value_dim() > 1:
        raise ValueError(
            f"IBUGRegressor requires a scalar-leaf regression Booster "
            f"(got vector-leaf dim={booster._leaf_value_dim()})."
        )
    # Inspect the authoritative serialized model header (1 tree max) to reject classification/ranking/etc.
    if booster.num_trees() > 0:
        header = booster.model_to_string(num_iteration=1)
        for line in header.splitlines():
            if line.startswith("objective="):
                obj_tok = line.split("=", 1)[1].strip().split()[0].lower()
                if obj_tok in _NON_REGRESSION_OBJECTIVES:
                    raise ValueError(f"IBUGRegressor requires a scalar regression Booster, got objective='{obj_tok}'.")
                break


class _IBUGHandleBox:
    """Reference-counted, thread-safe owner for a native IBUGHandle."""

    def __init__(self, handle: ctypes.c_void_p) -> None:
        self._lock = threading.Lock()
        self._handle: Optional[ctypes.c_void_p] = handle
        self._closed = False
        self._active = 0

    def acquire(self) -> ctypes.c_void_p:
        with self._lock:
            if self._closed or self._handle is None:
                raise RuntimeError("IBUGRegressor index has been closed.")
            self._active += 1
            return self._handle

    def release(self) -> None:
        to_free: Optional[ctypes.c_void_p] = None
        with self._lock:
            self._active -= 1
            if self._closed and self._active == 0 and self._handle is not None:
                to_free = self._handle
                self._handle = None
        if to_free is not None:
            _LIB.FLC_IBUGFree(to_free)

    def close(self) -> None:
        to_free: Optional[ctypes.c_void_p] = None
        with self._lock:
            self._closed = True
            if self._active == 0 and self._handle is not None:
                to_free = self._handle
                self._handle = None
        if to_free is not None:
            _LIB.FLC_IBUGFree(to_free)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class IBUGRegressor:
    """Instance-Based Uncertainty for Gradient-Boosted Trees (IBUG, Brophy et al., NeurIPS 2022).

    Works post-hoc on any trained single-output regression Falcata Booster (GBDT, RF, DART,
    oblivious, sparse oblique, or loaded from text/FALB) by building a native coordinate-compressed
    CSR inverted leaf index and computing exact leaf co-occurrence affinities on CPU or CUDA.

    Parameters
    ----------
    booster : Booster
        Trained single-output scalar-leaf regression Falcata Booster.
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
        ``"metal"``, ``"auto"`` (prefers Metal/CUDA when available, else CPU), or ``None``
        (CPU affinity, automatic booster prediction device).
    gpu_device_id : int, optional (default=0)
        CUDA device ordinal when ``device="cuda"``.
    start_iteration : int, optional (default=0)
        First tree iteration to include when extracting leaf assignments.
    num_iteration : int or None, optional (default=None)
        Number of tree iterations to include (None uses all / ``best_iteration`` at ``fit()`` time
        and pins that exact tree count for subsequent ``calibrate()`` / ``predict()`` calls).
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
        _check_regression_booster(booster)
        k_int = _validate_int(k, "k", 1)
        weighted_b = _validate_bool(weighted, "weighted")
        use_pt_b = _validate_bool(use_point_preds, "use_point_preds")
        gpu_dev_int = _validate_int(gpu_device_id, "gpu_device_id", 0)
        start_iter_int = _validate_int(start_iteration, "start_iteration", 0)
        num_iter_int = _validate_int(num_iteration, "num_iteration", 0) if num_iteration is not None else None
        gamma_f = float(gamma)
        delta_f = float(delta)
        if not math.isfinite(gamma_f) or gamma_f < 0.0:
            raise ValueError(f"gamma must be finite and >= 0, got {gamma!r}")
        if not math.isfinite(delta_f) or delta_f < 0.0:
            raise ValueError(f"delta must be finite and >= 0, got {delta!r}")

        self.booster = booster
        self._init_k = k_int
        self._init_gamma = gamma_f
        self._init_delta = delta_f
        self.k = k_int
        self.affinity = str(affinity).strip().lower()
        self._affinity_mode = _parse_affinity(self.affinity)
        self.weighted = weighted_b
        self.use_point_preds = use_pt_b
        self.gamma = gamma_f
        self.delta = delta_f
        self._device_mode, self._pred_device, self.device = _resolve_device(device)
        self.gpu_device_id = gpu_dev_int
        self.start_iteration = start_iter_int
        self.num_iteration = num_iter_int

        self._state_lock = threading.RLock()
        self._owner: Optional[_IBUGHandleBox] = None
        self._num_train: int = 0
        self._num_trees: int = 0
        self._fitted_start_iter: int = 0
        self._fitted_num_iter: Optional[int] = None
        self.best_val_nll_: Optional[float] = None

    def __copy__(self) -> "IBUGRegressor":
        raise TypeError("IBUGRegressor owns native C++/CUDA resources and cannot be copied; fit a new instance.")

    def __deepcopy__(self, memo: Any) -> "IBUGRegressor":
        raise TypeError("IBUGRegressor owns native C++/CUDA resources and cannot be deep-copied; fit a new instance.")

    def __getstate__(self) -> Any:
        raise TypeError(
            "IBUGRegressor owns native C++/CUDA resources and cannot be pickled; fit after loading booster."
        )

    def close(self) -> None:
        """Release native C++/CUDA inverted leaf index resources safely (waits for active readers)."""
        with self._state_lock:
            owner = self._owner
            self._owner = None
            self._num_train = 0
            self._num_trees = 0
            self._fitted_num_iter = None
        if owner is not None:
            owner.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> "IBUGRegressor":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _resolve_call_devices(self, device: Optional[str]) -> Tuple[int, Optional[str]]:
        if device is None:
            return self._device_mode, self._pred_device
        dev_mode, pred_dev, _ = _resolve_device(device)
        return dev_mode, pred_dev

    def _extract_leaves(
        self,
        X: Any,
        *,
        start_iteration: int,
        num_iteration: Optional[int],
        pred_device: Optional[str],
    ) -> np.ndarray:
        # Handle empty DataFrame / ndarray cleanly before Booster.predict.
        if hasattr(X, "shape") and len(X.shape) == 2 and int(X.shape[0]) == 0:
            n_t = self._num_trees if self._num_trees > 0 else max(1, self.booster.num_trees())
            return np.empty((0, n_t), dtype=np.int32)
        pred_kwargs: dict[str, Any] = {}
        if pred_device == "cuda":
            pred_kwargs["gpu_device_id"] = self.gpu_device_id
        leaves = _to_host_ndarray(
            self.booster.predict(
                X,
                start_iteration=start_iteration,
                num_iteration=num_iteration,
                pred_leaf=True,
                device=pred_device,
                **pred_kwargs,
            )
        )
        if leaves.ndim == 1:
            leaves = leaves.reshape(-1, 1)
        if leaves.ndim != 2:
            raise ValueError(f"Expected 2D leaf index array, got shape {leaves.shape}")
        return np.ascontiguousarray(leaves, dtype=np.int32)

    def _extract_point_preds(
        self,
        X: Any,
        *,
        start_iteration: int,
        num_iteration: Optional[int],
        pred_device: Optional[str],
    ) -> np.ndarray:
        if hasattr(X, "shape") and len(X.shape) == 2 and int(X.shape[0]) == 0:
            return np.empty((0,), dtype=np.float64)
        pred_kwargs: dict[str, Any] = {}
        if pred_device == "cuda":
            pred_kwargs["gpu_device_id"] = self.gpu_device_id
        preds = _to_host_ndarray(
            self.booster.predict(
                X,
                start_iteration=start_iteration,
                num_iteration=num_iteration,
                raw_score=False,
                device=pred_device,
                **pred_kwargs,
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
        """Index training leaf assignments and optionally calibrate ``(k, gamma, delta)`` on validation data.

        Transactional: if validation or native index construction fails, any previously fitted state
        remains intact. Plain ``fit()`` without ``X_val`` resets ``k``, ``gamma``, ``delta`` to
        constructor defaults and clears stale ``best_val_nll_``.
        """
        if (X_val is None) != (y_val is None):
            raise ValueError("X_val and y_val must either both be provided or both be None.")
        _check_regression_booster(self.booster)
        y_arr = _validate_target_1d(y_train, "y_train")
        leaves = self._extract_leaves(
            X_train,
            start_iteration=self.start_iteration,
            num_iteration=self.num_iteration,
            pred_device=self._pred_device,
        )
        if leaves.shape[0] != y_arr.shape[0]:
            raise ValueError(f"X_train rows ({leaves.shape[0]}) != y_train length ({y_arr.shape[0]})")
        n_train = int(leaves.shape[0])
        n_trees = int(leaves.shape[1])
        if n_train < 1 or n_trees < 1:
            raise ValueError(f"Training leaf matrix must be non-empty, got shape {leaves.shape}")
        if n_train > _INT32_MAX or n_trees > _INT32_MAX:
            raise ValueError(f"Training leaf matrix shape {leaves.shape} exceeds int32 limits.")
        if X_val is None and self._init_k > n_train:
            raise ValueError(f"k ({self._init_k}) exceeds number of training rows ({n_train}).")

        raw_handle = ctypes.c_void_p()
        _safe_call(
            _LIB.FLC_IBUGCreate(
                leaves.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                y_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int32(n_train),
                ctypes.c_int32(n_trees),
                ctypes.byref(raw_handle),
            )
        )
        new_owner = _IBUGHandleBox(raw_handle)

        # Resolve initial state from constructor defaults (clearing any stale calibration).
        new_k = self._init_k
        new_gamma = self._init_gamma
        new_delta = self._init_delta
        new_val_nll: Optional[float] = None
        pinned_start = self.start_iteration
        pinned_num_iter = n_trees

        if X_val is not None and y_val is not None:
            try:
                new_k, new_gamma, new_delta, new_val_nll = self._calibrate_on_owner(
                    new_owner,
                    n_train=n_train,
                    n_trees=n_trees,
                    start_iter=pinned_start,
                    num_iter=pinned_num_iter,
                    X_val=X_val,
                    y_val=y_val,
                    k_grid=k_grid,
                    device=None,
                )
            except Exception:
                new_owner.close()
                raise

        # Atomic swap of fitted state.
        with self._state_lock:
            old_owner = self._owner
            self._owner = new_owner
            self._num_train = n_train
            self._num_trees = n_trees
            self._fitted_start_iter = pinned_start
            self._fitted_num_iter = pinned_num_iter
            self.k = new_k
            self.gamma = new_gamma
            self.delta = new_delta
            self.best_val_nll_ = new_val_nll
        if old_owner is not None:
            old_owner.close()
        return self

    def _calibrate_on_owner(
        self,
        owner: _IBUGHandleBox,
        *,
        n_train: int,
        n_trees: int,
        start_iter: int,
        num_iter: int,
        X_val: Any,
        y_val: Any,
        k_grid: Optional[Sequence[int]],
        device: Optional[str],
    ) -> Tuple[int, float, float, float]:
        device_mode, pred_device = self._resolve_call_devices(device)
        y_arr = _validate_target_1d(y_val, "y_val")
        val_leaves = self._extract_leaves(
            X_val,
            start_iteration=start_iter,
            num_iteration=num_iter,
            pred_device=pred_device,
        )
        if val_leaves.shape[0] != y_arr.shape[0]:
            raise ValueError(f"X_val rows ({val_leaves.shape[0]}) != y_val length ({y_arr.shape[0]})")
        if val_leaves.shape[1] != n_trees:
            raise ValueError(
                f"Booster produced {val_leaves.shape[1]} trees, expected {n_trees} (fitted model changed?)."
            )
        n_val = int(val_leaves.shape[0])
        if n_val < 1 or n_val > _INT32_MAX:
            raise ValueError(f"num_val must be in [1, {_INT32_MAX}], got {n_val}")

        if k_grid is None:
            default_ks = [5, 11, 21, 51, 101]
            ks = [kc for kc in default_ks if kc <= n_train]
            if not ks:
                ks = [n_train]
        else:
            ks = [_validate_int(kc, "k_grid entry", 1, n_train) for kc in k_grid]
            if not ks:
                raise ValueError("k_grid must be non-empty.")
        k_arr = np.ascontiguousarray(ks, dtype=np.int32)

        pts_arr: Optional[np.ndarray] = None
        pts_ptr: Any = None
        if self.use_point_preds:
            pts_arr = self._extract_point_preds(
                X_val,
                start_iteration=start_iter,
                num_iteration=num_iter,
                pred_device=pred_device,
            )
            if pts_arr.shape[0] != n_val:
                raise ValueError(f"Point predictions length ({pts_arr.shape[0]}) != X_val rows ({n_val})")
            pts_ptr = pts_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        best_k = ctypes.c_int32(0)
        best_gamma = ctypes.c_double(0.0)
        best_delta = ctypes.c_double(0.0)
        best_nll = ctypes.c_double(0.0)
        handle = owner.acquire()
        try:
            _safe_call(
                _LIB.FLC_IBUGCalibrateEx(
                    handle,
                    val_leaves.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    y_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    pts_ptr,
                    ctypes.c_int32(n_val),
                    ctypes.c_int32(n_trees),
                    k_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    ctypes.c_int32(int(k_arr.shape[0])),
                    ctypes.c_int32(self._affinity_mode),
                    ctypes.c_int32(1 if self.weighted else 0),
                    ctypes.c_int32(1 if self.use_point_preds else 0),
                    ctypes.c_int32(device_mode),
                    ctypes.c_int32(self.gpu_device_id),
                    ctypes.byref(best_k),
                    ctypes.byref(best_gamma),
                    ctypes.byref(best_delta),
                    ctypes.byref(best_nll),
                )
            )
        finally:
            owner.release()
        return int(best_k.value), float(best_gamma.value), float(best_delta.value), float(best_nll.value)

    def calibrate(
        self,
        X_val: Any,
        y_val: Any,
        *,
        k_grid: Optional[Sequence[int]] = None,
        device: Optional[str] = None,
    ) -> Tuple[int, float, float, float]:
        """Tune ``(k, gamma, delta)`` on validation data minimizing Gaussian NLL.

        Computes top-``max(k_grid)`` leaf affinities once and runs a scale-invariant 1D
        profile-likelihood search over ``rho = delta / gamma`` with closed-form MLE ``gamma(rho)``.
        Updates ``self.k``, ``self.gamma``, ``self.delta``, and ``self.best_val_nll_`` in place.
        """
        with self._state_lock:
            if self._owner is None or self._fitted_num_iter is None:
                raise RuntimeError("IBUGRegressor must be fitted with fit(X_train, y_train) before calibrating.")
            owner = self._owner
            n_train = self._num_train
            n_trees = self._num_trees
            start_iter = self._fitted_start_iter
            num_iter = self._fitted_num_iter

        best_k, best_gamma, best_delta, best_nll = self._calibrate_on_owner(
            owner,
            n_train=n_train,
            n_trees=n_trees,
            start_iter=start_iter,
            num_iter=num_iter,
            X_val=X_val,
            y_val=y_val,
            k_grid=k_grid,
            device=device,
        )
        with self._state_lock:
            if self._owner is owner:
                self.k = best_k
                self.gamma = best_gamma
                self.delta = best_delta
                self.best_val_nll_ = best_nll
        return best_k, best_gamma, best_delta, best_nll

    def _snapshot_for_predict(self, k: Optional[int]) -> Tuple[_IBUGHandleBox, int, int, int, int, int, float, float]:
        with self._state_lock:
            if self._owner is None or self._fitted_num_iter is None:
                raise RuntimeError("IBUGRegressor must be fitted with fit(X_train, y_train) before predicting.")
            owner = self._owner
            n_train = self._num_train
            n_trees = self._num_trees
            start_iter = self._fitted_start_iter
            num_iter = self._fitted_num_iter
            k_use = self.k if k is None else _validate_int(k, "k", 1, n_train)
            gamma = self.gamma
            delta = self.delta
        if k_use < 1 or k_use > n_train:
            raise ValueError(f"k ({k_use}) must be in [1, num_train={n_train}].")
        return owner, n_train, n_trees, start_iter, num_iter, k_use, gamma, delta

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
        ret_std = _validate_bool(return_std, "return_std")
        ret_var = _validate_bool(return_var, "return_var")
        if ret_std and ret_var:
            raise ValueError("Specify at most one of return_std=True or return_var=True.")
        owner, _n_train, n_trees, start_iter, num_iter, k_use, gamma, delta = self._snapshot_for_predict(k)
        device_mode, pred_device = self._resolve_call_devices(device)

        leaves = self._extract_leaves(
            X,
            start_iteration=start_iter,
            num_iteration=num_iter,
            pred_device=pred_device,
        )
        nrow = int(leaves.shape[0])
        if nrow > _INT32_MAX:
            raise ValueError(f"num_test ({nrow}) exceeds int32 limit.")
        if nrow > 0 and leaves.shape[1] != n_trees:
            raise ValueError(f"Booster produced {leaves.shape[1]} trees, expected {n_trees}.")

        pts_arr: Optional[np.ndarray] = None
        pts_ptr: Any = None
        if self.use_point_preds and nrow > 0:
            pts_arr = self._extract_point_preds(
                X,
                start_iteration=start_iter,
                num_iteration=num_iter,
                pred_device=pred_device,
            )
            if pts_arr.shape[0] != nrow:
                raise ValueError(f"Point predictions length ({pts_arr.shape[0]}) != X rows ({nrow})")
            pts_ptr = pts_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        out_mean = np.empty(nrow, dtype=np.float64)
        out_var = np.empty(nrow, dtype=np.float64)
        handle = owner.acquire()
        try:
            _safe_call(
                _LIB.FLC_IBUGPredictEx(
                    handle,
                    leaves.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if nrow > 0 else None,
                    pts_ptr,
                    ctypes.c_int32(nrow),
                    ctypes.c_int32(n_trees),
                    ctypes.c_int32(k_use),
                    ctypes.c_int32(self._affinity_mode),
                    ctypes.c_int32(1 if self.weighted else 0),
                    ctypes.c_double(gamma),
                    ctypes.c_double(delta),
                    ctypes.c_double(0.1),
                    ctypes.c_int32(0),
                    ctypes.c_int32(device_mode),
                    ctypes.c_int32(self.gpu_device_id),
                    out_mean.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if nrow > 0 else None,
                    out_var.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if nrow > 0 else None,
                    None,
                    None,
                    None,
                    None,
                )
            )
        finally:
            owner.release()
        if ret_var:
            return out_mean, out_var
        if ret_std:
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
        if isinstance(alpha, (bool, np.bool_)) or not isinstance(alpha, (int, float, np.floating, np.integer)):
            raise TypeError(f"alpha must be a finite real number in (0, 1), got {type(alpha).__name__}")
        alpha_f = float(alpha)
        if not math.isfinite(alpha_f) or not (0.0 < alpha_f < 1.0) or not (0.5 * alpha_f > 0.0):
            raise ValueError(f"alpha must be finite and strictly in (0, 1) with positive alpha/2, got {alpha!r}")
        interval_mode = _parse_interval_method(method)
        owner, _n_train, n_trees, start_iter, num_iter, k_use, gamma, delta = self._snapshot_for_predict(k)
        device_mode, pred_device = self._resolve_call_devices(device)

        leaves = self._extract_leaves(
            X,
            start_iteration=start_iter,
            num_iteration=num_iter,
            pred_device=pred_device,
        )
        nrow = int(leaves.shape[0])
        if nrow > _INT32_MAX:
            raise ValueError(f"num_test ({nrow}) exceeds int32 limit.")
        if nrow > 0 and leaves.shape[1] != n_trees:
            raise ValueError(f"Booster produced {leaves.shape[1]} trees, expected {n_trees}.")

        pts_arr: Optional[np.ndarray] = None
        pts_ptr: Any = None
        if self.use_point_preds and nrow > 0:
            pts_arr = self._extract_point_preds(
                X,
                start_iteration=start_iter,
                num_iteration=num_iter,
                pred_device=pred_device,
            )
            if pts_arr.shape[0] != nrow:
                raise ValueError(f"Point predictions length ({pts_arr.shape[0]}) != X rows ({nrow})")
            pts_ptr = pts_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        out_mean = np.empty(nrow, dtype=np.float64)
        out_lower = np.empty(nrow, dtype=np.float64)
        out_upper = np.empty(nrow, dtype=np.float64)
        handle = owner.acquire()
        try:
            _safe_call(
                _LIB.FLC_IBUGPredictEx(
                    handle,
                    leaves.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if nrow > 0 else None,
                    pts_ptr,
                    ctypes.c_int32(nrow),
                    ctypes.c_int32(n_trees),
                    ctypes.c_int32(k_use),
                    ctypes.c_int32(self._affinity_mode),
                    ctypes.c_int32(1 if self.weighted else 0),
                    ctypes.c_double(gamma),
                    ctypes.c_double(delta),
                    ctypes.c_double(alpha_f),
                    ctypes.c_int32(interval_mode),
                    ctypes.c_int32(device_mode),
                    ctypes.c_int32(self.gpu_device_id),
                    out_mean.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if nrow > 0 else None,
                    None,
                    None,
                    None,
                    out_lower.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if nrow > 0 else None,
                    out_upper.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if nrow > 0 else None,
                )
            )
        finally:
            owner.release()
        return out_mean, out_lower, out_upper
