# coding: utf-8
"""Native CPU/CUDA Axis-Aligned and Sparse-Oblique Isolation Forest."""

import contextlib
import ctypes
import numbers
import os
import threading
import warnings
import weakref
from pathlib import Path
from typing import Any, Iterator, Optional, Union

import numpy as np

from .basic import _LIB, _safe_call

_SPLIT_AXIS_MAP = {
    "axis_aligned": 0,
    "sparse_oblique": 1,
    "oblique": 1,
}

_DEVICE_MODE_MAP = {
    "cpu": 0,
    "cuda": 1,
    "gpu": 1,
    "metal": 2,
    "auto": 3,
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


def _encode_path_checked(filename: Union[str, Path]) -> bytes:
    path_bytes = os.fsencode(os.fspath(filename))
    if b"\x00" in path_bytes:
        raise ValueError("File path must not contain embedded NUL bytes.")
    return path_bytes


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
        dev_key = device_type.strip().lower()
        if dev_key not in _DEVICE_MODE_MAP:
            raise ValueError(f"Unknown device_type={device_type!r}; expected 'cpu', 'cuda', 'metal', or 'auto'")
        if dev_key == "gpu":
            dev_key = "cuda"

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
        self._rw_cond: threading.Condition = threading.Condition(threading.Lock())
        self._active_readers: int = 0
        self.n_features_in_: Optional[int] = None
        self.offset_: float = -0.5

    @property
    def _handle(self) -> Optional[ctypes.c_void_p]:
        return self._handle_box[0]

    @contextlib.contextmanager
    def _borrow_handle(self) -> Iterator[ctypes.c_void_p]:
        """Acquire a shared reader lease on the native handle (allows concurrent scoring/saving while blocking close/refit)."""
        with self._rw_cond:
            handle = self._handle_box[0]
            if handle is None:
                raise RuntimeError("IsolationForest instance is not fitted yet.")
            self._active_readers += 1
        try:
            yield handle
        finally:
            with self._rw_cond:
                self._active_readers -= 1
                if self._active_readers == 0:
                    self._rw_cond.notify_all()

    @classmethod
    def _from_native_handle(
        cls,
        handle: ctypes.c_void_p,
        offset: float,
        device_type: str = "cuda",
        gpu_device_id: int = 0,
        num_threads: int = 0,
        contamination: Union[str, float] = "auto",
    ) -> "IsolationForest":
        num_trees = ctypes.c_int32()
        max_samples = ctypes.c_int32()
        effective_samples = ctypes.c_int32()
        max_depth = ctypes.c_int32()
        min_samples_leaf = ctypes.c_int32()
        split_axis_i = ctypes.c_int32()
        oblique_num_features = ctypes.c_int32()
        num_features = ctypes.c_int32()
        seed_u64 = ctypes.c_uint64()
        try:
            _safe_call(
                _LIB.FLC_IsolationForestGetMetadata(
                    handle,
                    ctypes.byref(num_trees),
                    ctypes.byref(max_samples),
                    ctypes.byref(effective_samples),
                    ctypes.byref(max_depth),
                    ctypes.byref(min_samples_leaf),
                    ctypes.byref(split_axis_i),
                    ctypes.byref(oblique_num_features),
                    ctypes.byref(num_features),
                    ctypes.byref(seed_u64),
                )
            )
            axis_str = "sparse_oblique" if split_axis_i.value == 1 else "axis_aligned"
            obj = cls(
                n_estimators=int(num_trees.value),
                max_samples=int(max_samples.value),
                max_depth=int(max_depth.value),
                min_samples_leaf=int(min_samples_leaf.value),
                split_axis=axis_str,
                oblique_num_features=int(oblique_num_features.value) if split_axis_i.value == 1 else None,
                contamination=contamination,
                device_type=device_type,
                gpu_device_id=gpu_device_id,
                seed=int(seed_u64.value),
                num_threads=num_threads,
            )
        except Exception:
            _LIB.FLC_IsolationForestFree(handle)
            raise
        obj._replace_handle(handle)
        obj.n_features_in_ = int(num_features.value)
        obj.offset_ = float(offset)
        return obj

    def save_model(self, filename: Union[str, Path]) -> "IsolationForest":
        """Save the fitted IsolationForest to a native FLIF binary file."""
        path_bytes = _encode_path_checked(filename)
        with self._borrow_handle() as handle:
            _safe_call(
                _LIB.FLC_IsolationForestSaveToFile(
                    handle,
                    ctypes.c_double(float(self.offset_)),
                    ctypes.c_char_p(path_bytes),
                )
            )
        return self

    @classmethod
    def load_model(
        cls,
        filename: Union[str, Path],
        device_type: str = "cuda",
        gpu_device_id: int = 0,
        num_threads: int = 0,
    ) -> "IsolationForest":
        """Load an IsolationForest from a native FLIF binary file."""
        dev_id = _validate_int32("gpu_device_id", gpu_device_id, min_val=0)
        path_bytes = _encode_path_checked(filename)
        out_handle = ctypes.c_void_p()
        out_offset = ctypes.c_double()
        _safe_call(
            _LIB.FLC_IsolationForestLoadFromFile(
                ctypes.c_char_p(path_bytes),
                ctypes.c_int32(dev_id),
                ctypes.byref(out_handle),
                ctypes.byref(out_offset),
            )
        )
        return cls._from_native_handle(
            out_handle,
            offset=float(out_offset.value),
            device_type=device_type,
            gpu_device_id=dev_id,
            num_threads=num_threads,
        )

    def model_to_bytes(self) -> bytes:
        """Serialize the fitted IsolationForest to a native FLIF binary ``bytes`` object."""
        with self._borrow_handle() as handle:
            out_len = ctypes.c_int64()
            _safe_call(
                _LIB.FLC_IsolationForestSaveToBuffer(
                    handle,
                    ctypes.c_double(float(self.offset_)),
                    ctypes.c_int64(0),
                    ctypes.byref(out_len),
                    ctypes.c_char_p(None),
                )
            )
            nbytes = int(out_len.value)
            buf = ctypes.create_string_buffer(nbytes)
            _safe_call(
                _LIB.FLC_IsolationForestSaveToBuffer(
                    handle,
                    ctypes.c_double(float(self.offset_)),
                    ctypes.c_int64(nbytes),
                    ctypes.byref(out_len),
                    buf,
                )
            )
            return buf.raw[: int(out_len.value)]

    @classmethod
    def from_bytes(
        cls,
        data: bytes,
        device_type: str = "cuda",
        gpu_device_id: int = 0,
        num_threads: int = 0,
    ) -> "IsolationForest":
        """Deserialize an IsolationForest from a native FLIF binary ``bytes`` payload."""
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError(f"Expected bytes-like object, got {type(data).__name__}")
        raw = bytes(data)
        dev_id = _validate_int32("gpu_device_id", gpu_device_id, min_val=0)
        out_handle = ctypes.c_void_p()
        out_offset = ctypes.c_double()
        _safe_call(
            _LIB.FLC_IsolationForestLoadFromBuffer(
                ctypes.c_char_p(raw),
                ctypes.c_int64(len(raw)),
                ctypes.c_int32(dev_id),
                ctypes.byref(out_handle),
                ctypes.byref(out_offset),
            )
        )
        return cls._from_native_handle(
            out_handle,
            offset=float(out_offset.value),
            device_type=device_type,
            gpu_device_id=dev_id,
            num_threads=num_threads,
        )

    def __copy__(self) -> "IsolationForest":
        raise TypeError("IsolationForest does not support shallow copying; use copy.deepcopy() instead.")

    def __deepcopy__(self, memo: Any) -> "IsolationForest":
        cls = type(self)
        cloned = cls.__new__(cls)
        memo[id(self)] = cloned
        cloned.__setstate__(self.__getstate__())
        return cloned

    def __getstate__(self) -> dict:
        with self._rw_cond:
            is_fitted = self._handle_box[0] is not None
        return {
            "n_estimators": self.n_estimators,
            "max_samples": self.max_samples,
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "split_axis": self.split_axis,
            "oblique_num_features": self.oblique_num_features,
            "contamination": self.contamination,
            "device_type": self.device_type,
            "gpu_device_id": self.gpu_device_id,
            "seed": self.seed,
            "num_threads": self.num_threads,
            "n_features_in_": self.n_features_in_,
            "offset_": self.offset_,
            "flif_bytes": self.model_to_bytes() if is_fitted else None,
        }

    def __setstate__(self, state: dict) -> None:
        # Validate and deserialize replacement state first so a failed __setstate__ leaves any
        # pre-existing fitted instance untouched.
        n_estimators = _validate_int32("n_estimators", state["n_estimators"], min_val=1)
        max_samples = _validate_int32("max_samples", state["max_samples"], min_val=2)
        raw_depth = state["max_depth"]
        max_depth = None if raw_depth is None else _validate_int32("max_depth", raw_depth, min_val=1, max_val=30)
        min_samples_leaf = _validate_int32("min_samples_leaf", state["min_samples_leaf"], min_val=1)
        axis_key = str(state["split_axis"]).lower()
        if axis_key not in _SPLIT_AXIS_MAP:
            raise ValueError(f"Unknown split_axis={state['split_axis']!r}")
        raw_obl = state["oblique_num_features"]
        oblique_num_features = (
            None if raw_obl is None else _validate_int32("oblique_num_features", raw_obl, min_val=1, max_val=8)
        )
        contamination = state["contamination"]
        dev_key = str(state["device_type"]).strip().lower()
        if dev_key not in _DEVICE_MODE_MAP:
            raise ValueError(f"Unknown device_type={state['device_type']!r}")
        if dev_key == "gpu":
            dev_key = "cuda"
        gpu_device_id = _validate_int32("gpu_device_id", state["gpu_device_id"], min_val=0)
        seed = int(state["seed"])
        num_threads = _validate_int32("num_threads", state["num_threads"], min_val=0)

        new_handle: Optional[ctypes.c_void_p] = None
        new_n_features: Optional[int] = state.get("n_features_in_")
        new_offset: float = float(state.get("offset_", -0.5))
        flif_bytes = state.get("flif_bytes")
        if flif_bytes is not None:
            if not isinstance(flif_bytes, (bytes, bytearray, memoryview)):
                raise TypeError(f"Expected bytes-like flif_bytes, got {type(flif_bytes).__name__}")
            raw = bytes(flif_bytes)
            out_handle = ctypes.c_void_p()
            out_offset = ctypes.c_double()
            _safe_call(
                _LIB.FLC_IsolationForestLoadFromBuffer(
                    ctypes.c_char_p(raw),
                    ctypes.c_int64(len(raw)),
                    ctypes.c_int32(gpu_device_id),
                    ctypes.byref(out_handle),
                    ctypes.byref(out_offset),
                )
            )
            num_features = ctypes.c_int32()
            try:
                _safe_call(
                    _LIB.FLC_IsolationForestGetMetadata(
                        out_handle,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        ctypes.byref(num_features),
                        None,
                    )
                )
            except Exception:
                _LIB.FLC_IsolationForestFree(out_handle)
                raise
            new_handle = out_handle
            new_n_features = int(num_features.value)
            new_offset = float(state.get("offset_", out_offset.value))

        # Initialize handle tracking if constructing fresh via __new__, otherwise cleanly close old handle.
        if getattr(self, "_rw_cond", None) is None:
            self._rw_cond = threading.Condition(threading.Lock())
            self._active_readers = 0
            self._handle_box = [None]
            self._finalizer = None

        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.split_axis = axis_key
        self.oblique_num_features = oblique_num_features
        self.contamination = contamination
        self.device_type = dev_key
        self.gpu_device_id = gpu_device_id
        self.seed = seed
        self.num_threads = num_threads
        if new_handle is not None:
            self._replace_handle(new_handle)
        else:
            self.close()
        self.n_features_in_ = new_n_features
        self.offset_ = new_offset

    def close(self) -> None:
        """Explicitly release native CPU/CUDA resources (idempotent; waits for active native readers)."""
        rw_cond = getattr(self, "_rw_cond", None)
        if rw_cond is not None:
            with rw_cond:
                while self._active_readers > 0:
                    rw_cond.wait()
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
        else:
            fin = getattr(self, "_finalizer", None)
            if fin is not None:
                fin()
                self._finalizer = None

    def _replace_handle(self, new_handle: ctypes.c_void_p) -> None:
        with self._rw_cond:
            while self._active_readers > 0:
                self._rw_cond.wait()
            fin = getattr(self, "_finalizer", None)
            if fin is not None:
                fin()
                self._finalizer = None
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
                ctypes.c_int32(_DEVICE_MODE_MAP[dev]),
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
                ctypes.c_int32(_DEVICE_MODE_MAP[self.device_type]),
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
        arr = _as_float32_c_matrix(X)
        if device_type is None:
            dev = self.device_type
        else:
            if not isinstance(device_type, str):
                raise ValueError(f"device_type must be a string, got {type(device_type).__name__}")
            dev = device_type.strip().lower()
            if dev not in _DEVICE_MODE_MAP:
                raise ValueError(f"Unknown device_type={device_type!r}; expected 'cpu', 'cuda', 'metal', or 'auto'")
            if dev == "gpu":
                dev = "cuda"
        with self._borrow_handle() as handle:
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
