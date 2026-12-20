# coding: utf-8
"""Native CPU/CUDA Axis-Aligned and Sparse-Oblique Isolation Forest."""

import ctypes
import numbers
import warnings
import weakref
from typing import Any, Optional, Union

import numpy as np

from .basic import _LIB, _safe_call

_SPLIT_AXIS_MAP = {
    "axis_aligned": 0,
    "sparse_oblique": 1,
    "oblique": 1,
}

_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1


def _validate_int32(name: str, value: Any, min_val: int = _INT32_MIN, max_val: int = _INT32_MAX) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    iv = int(value)
    if iv < min_val or iv > max_val:
        raise ValueError(f"{name} must be in [{min_val}, {max_val}], got {iv}")
    return iv


def _as_float32_c_matrix(X: Any) -> np.ndarray:
    # Reject scipy sparse matrices clearly rather than turning them into 0-D object arrays.
    if hasattr(X, "tocsr") and hasattr(X, "nnz"):
        raise TypeError("IsolationForest requires a dense 2-D array; convert sparse matrices with .toarray() first.")
    raw = np.asarray(X)
    if np.iscomplexobj(raw):
        raise TypeError(f"IsolationForest does not support complex input dtype {raw.dtype}.")
    if raw.ndim != 2:
        raise ValueError(f"Expected 2-D feature matrix, got shape {raw.shape}")
    if raw.dtype == np.float64 and raw.size > 0:
        finite_mask = np.isfinite(raw)
        if np.any(finite_mask) and np.any(np.abs(raw[finite_mask]) > np.finfo(np.float32).max):
            warnings.warn(
                "Input contains finite float64 values exceeding float32 range; they will overflow to +/-inf.",
                RuntimeWarning,
                stacklevel=3,
            )
    # Require C-contiguous and naturally aligned float32 memory for native C++/CUDA access.
    return np.require(raw, dtype=np.float32, requirements=["C", "A"])


def _finalize_handle(free_fn: Any, handle_box: list) -> None:
    handle = handle_box[0]
    if handle is not None:
        handle_box[0] = None
        try:
            free_fn(handle)
        except Exception:
            pass


class IsolationForest:
    """GPU-accelerated Isolation Forest (axis-aligned and sparse-oblique).

    Implements Liu, Ting & Zhou (2008) Isolation Forests and Hariri et al. (2019) /
    YDF-style Sparse-Oblique Isolation Forests natively in C++/CUDA with exact
    deterministic without-replacement Floyd sampling (Philox4x32-10, 64-bit seed),
    double-precision thresholds/projections, and CPU/CUDA parity.

    Parameters
    ----------
    n_estimators : int, optional (default=300)
        Number of isolation trees.
    max_samples : int, optional (default=256)
        Number of samples drawn without replacement per tree (``psi``).
        CUDA training supports ``max_samples <= 1024`` in shared memory.
    max_depth : int or None, optional (default=None)
        Maximum depth per tree (up to 30). If None, defaults to ``ceil(log2(effective_samples))``.
    min_samples_leaf : int, optional (default=1)
        Minimum number of samples required in each child leaf.
    split_axis : {'axis_aligned', 'sparse_oblique'}, optional (default='axis_aligned')
        Axis-aligned random feature splits or centered, std-normalized sparse oblique hyperplanes.
    oblique_num_features : int or None, optional (default=None)
        Number of distinct features per sparse-oblique projection (max 8).
        If None, defaults to ``min(max(2, ceil(sqrt(n_features))), min(n_features, 8))``.
    contamination : 'auto' or float in (0, 0.5], optional (default='auto')
        Expected fraction of outliers used to set ``offset_`` for ``decision_function``
        and ``predict``. When ``'auto'``, uses ``offset_ = -0.5`` (anomaly score > 0.5).
    device_type : {'cuda', 'cpu'}, optional (default='cuda')
        Execution backend for training and scoring.
    gpu_device_id : int, optional (default=0)
        CUDA device ordinal (>= 0) when ``device_type='cuda'``.
    seed : int, optional (default=42)
        Deterministic 64-bit Philox4x32-10 random seed.
    num_threads : int, optional (default=0)
        OpenMP thread count for CPU execution (0 = default).
    """

    def __init__(
        self,
        n_estimators: int = 300,
        max_samples: int = 256,
        max_depth: Optional[int] = None,
        min_samples_leaf: int = 1,
        split_axis: str = "axis_aligned",
        oblique_num_features: Optional[int] = None,
        contamination: Union[str, float] = "auto",
        device_type: str = "cuda",
        gpu_device_id: int = 0,
        seed: int = 42,
        num_threads: int = 0,
    ) -> None:
        if not isinstance(split_axis, str):
            raise ValueError(f"split_axis must be a string, got {type(split_axis).__name__}")
        axis_key = split_axis.lower()
        if axis_key not in _SPLIT_AXIS_MAP:
            raise ValueError(f"Unknown split_axis={split_axis!r}; expected 'axis_aligned' or 'sparse_oblique'")

        if not isinstance(device_type, str):
            raise ValueError(f"device_type must be a string, got {type(device_type).__name__}")
        dev_key = device_type.lower()
        if dev_key not in ("cuda", "cpu"):
            raise ValueError(f"Unknown device_type={device_type!r}; expected 'cuda' or 'cpu'")

        if contamination != "auto":
            c_val = float(contamination)
            if not np.isfinite(c_val) or not (0.0 < c_val <= 0.5):
                raise ValueError(f"contamination must be 'auto' or in (0, 0.5], got {contamination!r}")

        self.n_estimators = _validate_int32("n_estimators", n_estimators, min_val=1)
        self.max_samples = _validate_int32("max_samples", max_samples, min_val=2)
        self.max_depth = None if max_depth is None else _validate_int32("max_depth", max_depth, min_val=1, max_val=30)
        self.min_samples_leaf = _validate_int32("min_samples_leaf", min_samples_leaf, min_val=1)
        self.split_axis = axis_key
        self.oblique_num_features = (
            None
            if oblique_num_features is None
            else _validate_int32("oblique_num_features", oblique_num_features, min_val=1, max_val=8)
        )
        self.contamination = contamination
        self.device_type = dev_key
        self.gpu_device_id = _validate_int32("gpu_device_id", gpu_device_id, min_val=0)
        if isinstance(seed, bool) or not isinstance(seed, numbers.Integral):
            raise TypeError(f"seed must be an integer, got {type(seed).__name__}")
        self.seed: int = int(seed)
        self.num_threads: int = _validate_int32("num_threads", num_threads, min_val=0)

        self._handle_box: list = [None]
        self._finalizer: Optional[weakref.finalize] = None
        self.n_features_in_: Optional[int] = None
        self.offset_: float = -0.5

    @property
    def _handle(self) -> Optional[ctypes.c_void_p]:
        return self._handle_box[0]

    def __copy__(self) -> "IsolationForest":
        raise TypeError("IsolationForest does not support shallow copying (owns a native handle).")

    def __deepcopy__(self, memo: Any) -> "IsolationForest":
        del memo
        raise TypeError("IsolationForest does not support deep copying (owns a native handle).")

    def __getstate__(self) -> Any:
        raise TypeError("IsolationForest does not support pickling yet.")

    def close(self) -> None:
        """Explicitly release native CPU/CUDA resources (idempotent)."""
        fin = getattr(self, "_finalizer", None)
        if fin is not None:
            fin()
            self._finalizer = None
        else:
            box = getattr(self, "_handle_box", None)
            if box is not None and box[0] is not None:
                handle = box[0]
                box[0] = None
                if _LIB is not None:
                    _LIB.FLC_IsolationForestFree(handle)

    def _replace_handle(self, new_handle: ctypes.c_void_p) -> None:
        self.close()
        self._handle_box = [new_handle]
        free_fn = _LIB.FLC_IsolationForestFree
        self._finalizer = weakref.finalize(self, _finalize_handle, free_fn, self._handle_box)

    def _score_with_handle(self, handle: ctypes.c_void_p, arr: np.ndarray, dev: str) -> np.ndarray:
        nrow, ncol = arr.shape
        out = np.empty(nrow, dtype=np.float64)
        data_ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if nrow > 0 else ctypes.POINTER(ctypes.c_float)()
        out_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if nrow > 0 else ctypes.POINTER(ctypes.c_double)()
        _safe_call(
            _LIB.FLC_IsolationForestScore(
                handle,
                data_ptr,
                ctypes.c_int64(nrow),
                ctypes.c_int32(ncol),
                ctypes.c_int32(1 if dev == "cuda" else 0),
                ctypes.c_int32(self.num_threads),
                out_ptr,
            )
        )
        return out

    def fit(self, X: Any, y: Any = None) -> "IsolationForest":
        """Fit the isolation forest on dense matrix X (atomic on failure)."""
        del y
        arr = _as_float32_c_matrix(X)
        nrow, ncol = arr.shape
        out_handle = ctypes.c_void_p()
        _safe_call(
            _LIB.FLC_IsolationForestFit(
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_int64(nrow),
                ctypes.c_int32(ncol),
                ctypes.c_int32(self.n_estimators),
                ctypes.c_int32(self.max_samples),
                ctypes.c_int32(0 if self.max_depth is None else self.max_depth),
                ctypes.c_int32(self.min_samples_leaf),
                ctypes.c_int32(_SPLIT_AXIS_MAP[self.split_axis]),
                ctypes.c_int32(0 if self.oblique_num_features is None else self.oblique_num_features),
                ctypes.c_int32(1 if self.device_type == "cuda" else 0),
                ctypes.c_int32(self.gpu_device_id),
                ctypes.c_uint64(self.seed & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_int32(self.num_threads),
                ctypes.byref(out_handle),
            )
        )
        try:
            if self.contamination == "auto":
                new_offset = -0.5
            else:
                scores = self._score_with_handle(out_handle, arr, self.device_type)
                offset_c = ctypes.c_double()
                _safe_call(
                    _LIB.FLC_IsolationForestComputeOffset(
                        scores.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        ctypes.c_int64(nrow),
                        ctypes.c_double(float(self.contamination)),
                        ctypes.byref(offset_c),
                    )
                )
                new_offset = float(offset_c.value)
        except Exception:
            _LIB.FLC_IsolationForestFree(out_handle)
            raise

        self._replace_handle(out_handle)
        self.n_features_in_ = ncol
        self.offset_ = new_offset
        return self

    def score_anomaly(self, X: Any, device_type: Optional[str] = None) -> np.ndarray:
        """Compute Liu et al. (2008) / YDF anomaly scores in (0, 1] (higher = more anomalous)."""
        handle = self._handle
        if handle is None:
            raise RuntimeError("IsolationForest instance is not fitted yet.")
        arr = _as_float32_c_matrix(X)
        if device_type is None:
            dev = self.device_type
        else:
            if not isinstance(device_type, str):
                raise ValueError(f"device_type must be a string, got {type(device_type).__name__}")
            dev = device_type.lower()
            if dev not in ("cuda", "cpu"):
                raise ValueError(f"Unknown device_type={device_type!r}; expected 'cuda' or 'cpu'")
        return self._score_with_handle(handle, arr, dev)

    def score_samples(self, X: Any, device_type: Optional[str] = None) -> np.ndarray:
        """Return negated anomaly scores matching scikit-learn convention (lower = more anomalous)."""
        return -self.score_anomaly(X, device_type=device_type)

    def decision_function(self, X: Any, device_type: Optional[str] = None) -> np.ndarray:
        """Return shifted anomaly scores (negative = outlier, positive = inlier)."""
        return self.score_samples(X, device_type=device_type) - self.offset_

    def predict(self, X: Any, device_type: Optional[str] = None) -> np.ndarray:
        """Predict inliers (+1) vs outliers (-1) matching scikit-learn convention."""
        return np.where(self.decision_function(X, device_type=device_type) < 0.0, -1, 1)
