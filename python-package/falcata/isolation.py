# coding: utf-8
"""Native CPU/CUDA Axis-Aligned and Sparse-Oblique Isolation Forest."""

import ctypes
from typing import Any, Optional, Union

import numpy as np

from .basic import _LIB, _safe_call

_SPLIT_AXIS_MAP = {
    "axis_aligned": 0,
    "sparse_oblique": 1,
    "oblique": 1,
}


def _as_float32_c_matrix(X: Any) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D feature matrix, got shape {arr.shape}")
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr, dtype=np.float32)
    return arr


class IsolationForest:
    """GPU-accelerated Isolation Forest (axis-aligned and sparse-oblique).

    Implements Liu, Ting & Zhou (2008) Isolation Forests and Hariri et al. (2019) /
    YDF-style Sparse-Oblique Isolation Forests natively in C++/CUDA with deterministic
    Philox4x32-10 sampling and exact CPU/CUDA parity.

    Parameters
    ----------
    n_estimators : int, optional (default=300)
        Number of isolation trees.
    max_samples : int, optional (default=256)
        Number of samples drawn without replacement per tree (``psi``).
        CUDA training supports ``max_samples <= 1024`` in shared memory.
    max_depth : int or None, optional (default=None)
        Maximum depth per tree. If None, defaults to ``ceil(log2(effective_samples))``.
    min_samples_leaf : int, optional (default=1)
        Minimum number of samples required to stop splitting a node.
    split_axis : {'axis_aligned', 'sparse_oblique'}, optional (default='axis_aligned')
        Axis-aligned random feature splits or std-normalized sparse oblique hyperplanes.
    oblique_num_features : int or None, optional (default=None)
        Number of features per sparse-oblique projection (capped at 8).
        If None, defaults to ``min(max(2, ceil(sqrt(n_features))), min(n_features, 8))``.
    contamination : 'auto' or float in (0, 0.5], optional (default='auto')
        Expected fraction of outliers used to set ``offset_`` for ``decision_function``
        and ``predict``. When ``'auto'``, uses ``offset_ = -0.5`` (anomaly score > 0.5).
    device_type : {'cuda', 'cpu'}, optional (default='cuda')
        Execution backend for training and scoring.
    gpu_device_id : int, optional (default=0)
        CUDA device ordinal when ``device_type='cuda'``.
    seed : int, optional (default=42)
        Deterministic Philox4x32-10 random seed.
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
        axis_key = split_axis.lower()
        if axis_key not in _SPLIT_AXIS_MAP:
            raise ValueError(f"Unknown split_axis={split_axis!r}; expected 'axis_aligned' or 'sparse_oblique'")
        dev_key = device_type.lower()
        if dev_key not in ("cuda", "cpu"):
            raise ValueError(f"Unknown device_type={device_type!r}; expected 'cuda' or 'cpu'")
        if contamination != "auto":
            c_val = float(contamination)
            if not (0.0 < c_val <= 0.5):
                raise ValueError(f"contamination must be 'auto' or in (0, 0.5], got {contamination!r}")

        self.n_estimators = int(n_estimators)
        self.max_samples = int(max_samples)
        self.max_depth = None if max_depth is None else int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.split_axis = axis_key
        self.oblique_num_features = None if oblique_num_features is None else int(oblique_num_features)
        self.contamination = contamination
        self.device_type = dev_key
        self.gpu_device_id = int(gpu_device_id)
        self.seed = int(seed)
        self.num_threads = int(num_threads)

        self._handle: Optional[ctypes.c_void_p] = None
        self.n_features_in_: Optional[int] = None
        self.offset_: float = -0.5

    def __del__(self) -> None:
        self._free()

    def _free(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle is not None:
            _LIB.FLC_IsolationForestFree(handle)
            self._handle = None

    def fit(self, X: Any, y: Any = None) -> "IsolationForest":
        """Fit the isolation forest on dense matrix X."""
        del y
        arr = _as_float32_c_matrix(X)
        nrow, ncol = arr.shape
        self._free()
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
        self._handle = out_handle
        self.n_features_in_ = ncol
        if self.contamination == "auto":
            self.offset_ = -0.5
        else:
            scores = self.score_samples(arr)
            self.offset_ = float(np.percentile(scores, 100.0 * float(self.contamination)))
        return self

    def score_anomaly(self, X: Any, device_type: Optional[str] = None) -> np.ndarray:
        """Compute Liu et al. (2008) / YDF anomaly scores in (0, 1] (higher = more anomalous)."""
        if self._handle is None:
            raise RuntimeError("IsolationForest instance is not fitted yet.")
        arr = _as_float32_c_matrix(X)
        nrow, ncol = arr.shape
        dev = self.device_type if device_type is None else device_type.lower()
        if dev not in ("cuda", "cpu"):
            raise ValueError(f"Unknown device_type={dev!r}; expected 'cuda' or 'cpu'")
        out = np.empty(nrow, dtype=np.float64)
        _safe_call(
            _LIB.FLC_IsolationForestScore(
                self._handle,
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_int64(nrow),
                ctypes.c_int32(ncol),
                ctypes.c_int32(1 if dev == "cuda" else 0),
                ctypes.c_int32(self.num_threads),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        )
        return out

    def score_samples(self, X: Any, device_type: Optional[str] = None) -> np.ndarray:
        """Return negated anomaly scores matching scikit-learn convention (lower = more anomalous)."""
        return -self.score_anomaly(X, device_type=device_type)

    def decision_function(self, X: Any, device_type: Optional[str] = None) -> np.ndarray:
        """Return shifted anomaly scores (negative = outlier, positive = inlier)."""
        return self.score_samples(X, device_type=device_type) - self.offset_

    def predict(self, X: Any, device_type: Optional[str] = None) -> np.ndarray:
        """Predict inliers (+1) vs outliers (-1) matching scikit-learn convention."""
        return np.where(self.decision_function(X, device_type=device_type) < 0.0, -1, 1)
