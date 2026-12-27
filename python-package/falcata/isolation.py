# coding: utf-8
"""Native CPU/CUDA Axis-Aligned and Sparse-Oblique Isolation Forest.

Drop-in scikit-learn-compatible outlier detector (passes ``check_estimator``, works with
``clone``, ``Pipeline``, ``GridSearchCV``, and GATK's custom-backend hook) without eagerly
importing scikit-learn at module import time.
"""

import contextlib
import ctypes
import inspect
import numbers
import os
import threading
import warnings
import weakref
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Union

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


class _IsolationNotFittedError(RuntimeError, ValueError, AttributeError):
    """Raised when scoring/saving an unfitted IsolationForest.

    Inherits from RuntimeError (backward compatibility), ValueError, and AttributeError
    so both legacy callers and scikit-learn's check_is_fitted / NotFittedError checks match.
    """


def _validate_int32(name: str, value: Any, min_val: int = _INT32_MIN, max_val: int = _INT32_MAX) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    iv = int(value)
    if iv < min_val or iv > max_val:
        raise ValueError(f"{name} must be in [{min_val}, {max_val}], got {iv}")
    return iv


def _validate_max_samples(value: Any) -> Union[str, int, float]:
    if isinstance(value, str):
        if value.lower() != "auto":
            raise ValueError(f"max_samples must be 'auto', an int >= 2, or a float in (0, 1], got {value!r}")
        return "auto"
    if isinstance(value, bool):
        raise TypeError("max_samples must not be bool")
    if isinstance(value, numbers.Integral):
        return _validate_int32("max_samples", value, min_val=2)
    if isinstance(value, numbers.Real):
        fv = float(value)
        if not np.isfinite(fv) or not (0.0 < fv <= 1.0):
            raise ValueError(f"float max_samples must be in (0, 1], got {value!r}")
        return fv
    raise TypeError(f"max_samples must be 'auto', int, or float, got {type(value).__name__}")


def _validate_max_features(value: Any) -> Union[int, float]:
    if isinstance(value, bool):
        raise TypeError("max_features must not be bool")
    if isinstance(value, numbers.Integral):
        return _validate_int32("max_features", value, min_val=1)
    if isinstance(value, numbers.Real):
        fv = float(value)
        if not np.isfinite(fv) or not (0.0 < fv <= 1.0):
            raise ValueError(f"float max_features must be in (0, 1], got {value!r}")
        return fv
    raise TypeError(f"max_features must be int or float, got {type(value).__name__}")


def _resolve_seed(seed: int, random_state: Any) -> int:
    if random_state is None:
        return int(seed)
    if isinstance(random_state, bool):
        raise TypeError("random_state must not be bool")
    if isinstance(random_state, numbers.Integral):
        return int(random_state)
    if isinstance(random_state, np.random.RandomState):
        return int(random_state.randint(0, (1 << 31) - 1))
    if isinstance(random_state, np.random.Generator):
        return int(random_state.integers(0, (1 << 63) - 1))
    raise TypeError(f"Unsupported random_state type: {type(random_state).__name__}")


def _resolve_num_threads(num_threads: int, n_jobs: Optional[int]) -> int:
    if n_jobs is None:
        return int(num_threads)
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, numbers.Integral):
        raise TypeError(f"n_jobs must be an int or None, got {type(n_jobs).__name__}")
    nj = int(n_jobs)
    if nj <= 0:
        return 0
    return nj


def _as_float32_c_matrix(X: Any, *, accept_sparse: bool = True) -> np.ndarray:
    if hasattr(X, "tocsr") and hasattr(X, "nnz"):
        if not accept_sparse:
            raise TypeError(
                "IsolationForest requires a dense 2-D array; convert sparse matrices with .toarray() first."
            )
        raw = np.asarray(X.toarray())
    else:
        raw = np.asarray(X)
    if np.iscomplexobj(raw):
        raise TypeError(f"IsolationForest does not support complex input dtype {raw.dtype}.")
    if raw.ndim != 2:
        raise ValueError(f"Expected 2-D feature matrix, got shape {raw.shape}")
    if raw.dtype == object or raw.dtype.kind in ("U", "S"):
        try:
            raw = raw.astype(np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"IsolationForest requires numeric features, got dtype {raw.dtype}.") from exc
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


def _extract_feature_names(X: Any) -> Optional[np.ndarray]:
    if hasattr(X, "columns"):
        cols = [str(c) for c in X.columns]
        return np.asarray(cols, dtype=object)
    return None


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
    deterministic Floyd / bootstrap sampling (Philox4x32-10, 64-bit seed),
    double-precision thresholds/projections, scikit-learn estimator compatibility
    (``check_estimator``, ``clone``, ``fit_predict``), and exact CPU/CUDA parity.
    """

    _estimator_type = "outlier_detector"

    def __init__(
        self,
        n_estimators: int = 300,
        max_samples: Union[str, int, float] = 256,
        max_depth: Optional[int] = None,
        min_samples_leaf: int = 1,
        split_axis: str = "axis_aligned",
        oblique_num_features: Optional[int] = None,
        contamination: Union[str, float] = "auto",
        max_features: Union[int, float] = 1.0,
        bootstrap: bool = False,
        device_type: str = "cuda",
        gpu_device_id: int = 0,
        seed: int = 42,
        num_threads: int = 0,
        n_jobs: Optional[int] = None,
        random_state: Any = None,
        verbose: int = 0,
        warm_start: bool = False,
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

        _validate_int32("n_estimators", n_estimators, min_val=1)
        _validate_max_samples(max_samples)
        if max_depth is not None:
            _validate_int32("max_depth", max_depth, min_val=1, max_val=30)
        _validate_int32("min_samples_leaf", min_samples_leaf, min_val=1)
        if oblique_num_features is not None:
            _validate_int32("oblique_num_features", oblique_num_features, min_val=1, max_val=8)
        _validate_max_features(max_features)
        if not isinstance(bootstrap, (bool, np.bool_)):
            raise TypeError(f"bootstrap must be a bool, got {type(bootstrap).__name__}")
        _validate_int32("gpu_device_id", gpu_device_id, min_val=0)
        if isinstance(seed, bool) or not isinstance(seed, numbers.Integral):
            raise TypeError(f"seed must be an integer, got {type(seed).__name__}")
        _validate_int32("num_threads", num_threads, min_val=0)

        # Store original parameter objects unmodified so sklearn.base.clone() identity checks pass.
        self.n_estimators: int = n_estimators
        self.max_samples: Union[str, int, float] = max_samples
        self.max_depth: Optional[int] = max_depth
        self.min_samples_leaf: int = min_samples_leaf
        self.split_axis: str = split_axis
        self.oblique_num_features: Optional[int] = oblique_num_features
        self.contamination: Union[str, float] = contamination
        self.max_features: Union[int, float] = max_features
        self.bootstrap: bool = bootstrap
        self.device_type: str = device_type
        self.gpu_device_id: int = gpu_device_id
        self.seed: int = seed
        self.num_threads: int = num_threads
        self.n_jobs: Optional[int] = n_jobs
        self.random_state: Any = random_state
        self.verbose: int = verbose
        self.warm_start: bool = warm_start

        self._handle_box: list = [None]
        self._finalizer: Optional[weakref.finalize] = None
        self._rw_cond: threading.Condition = threading.Condition(threading.Lock())
        self._active_readers: int = 0
        self._n_features_in: Optional[int] = None
        self._offset: float = -0.5
        self._max_samples_fitted: Optional[int] = None
        self._feature_names_in: Optional[np.ndarray] = None

    # ---- scikit-learn estimator protocol (duck-typed; no eager sklearn import) ----
    @classmethod
    def _get_param_names(cls) -> list:
        init = cls.__init__
        sig = inspect.signature(init)
        return sorted(p.name for p in sig.parameters.values() if p.name != "self")

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        """Get parameters for this estimator."""
        del deep
        return {name: getattr(self, name) for name in self._get_param_names()}

    def set_params(self, **params: Any) -> "IsolationForest":
        """Set the parameters of this estimator."""
        valid = set(self._get_param_names())
        for key, value in params.items():
            if key not in valid:
                raise ValueError(f"Invalid parameter {key!r} for estimator {type(self).__name__}.")
            setattr(self, key, value)
        return self

    def __sklearn_is_fitted__(self) -> bool:
        return self._handle_box[0] is not None

    def __sklearn_tags__(self) -> Any:
        from sklearn.utils._tags import InputTags, Tags, TargetTags  # noqa: PLC0415

        return Tags(
            estimator_type="outlier_detector",
            target_tags=TargetTags(required=False),
            input_tags=InputTags(
                two_d_array=True,
                sparse=True,
                allow_nan=True,
            ),
        )

    @property
    def n_features_in_(self) -> Optional[int]:
        """Number of features seen during fit."""
        return self._n_features_in

    @n_features_in_.setter
    def n_features_in_(self, value: Optional[int]) -> None:
        self._n_features_in = value

    @property
    def offset_(self) -> float:
        """Decision-function offset calibrated on training data."""
        return self._offset

    @offset_.setter
    def offset_(self, value: float) -> None:
        self._offset = value

    @property
    def max_samples_(self) -> int:
        """Effective subsample size used per tree during fit."""
        if self._max_samples_fitted is None:
            raise AttributeError("max_samples_ is only available after fit().")
        return self._max_samples_fitted

    @property
    def feature_names_in_(self) -> np.ndarray:
        """Names of features seen during fit when trained on a DataFrame."""
        if self._feature_names_in is None:
            raise AttributeError("feature_names_in_ is only available when fitted on a DataFrame with column names.")
        return self._feature_names_in

    @property
    def _handle(self) -> Optional[ctypes.c_void_p]:
        return self._handle_box[0]

    @contextlib.contextmanager
    def _borrow_handle(self) -> Iterator[ctypes.c_void_p]:
        """Acquire a shared reader lease on the native handle (allows concurrent scoring/saving while blocking close/refit)."""
        with self._rw_cond:
            handle = self._handle_box[0]
            if handle is None:
                raise _IsolationNotFittedError("IsolationForest instance is not fitted yet.")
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
        obj._n_features_in = int(num_features.value)
        obj._max_samples_fitted = int(effective_samples.value)
        obj._offset = float(offset)
        return obj

    def save_model(self, filename: Union[str, Path]) -> "IsolationForest":
        """Save the fitted IsolationForest to a native FLIF binary file."""
        path_bytes = _encode_path_checked(filename)
        with self._borrow_handle() as handle:
            _safe_call(
                _LIB.FLC_IsolationForestSaveToFile(
                    handle,
                    ctypes.c_double(float(self._offset)),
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
                    ctypes.c_double(float(self._offset)),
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
                    ctypes.c_double(float(self._offset)),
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
            "max_features": self.max_features,
            "bootstrap": self.bootstrap,
            "device_type": self.device_type,
            "gpu_device_id": self.gpu_device_id,
            "seed": self.seed,
            "num_threads": self.num_threads,
            "n_jobs": self.n_jobs,
            "random_state": self.random_state,
            "verbose": self.verbose,
            "warm_start": self.warm_start,
            "n_features_in_": self._n_features_in,
            "max_samples_": self._max_samples_fitted,
            "feature_names_in_": self._feature_names_in,
            "offset_": self._offset,
            "flif_bytes": self.model_to_bytes() if is_fitted else None,
        }

    def __setstate__(self, state: dict) -> None:
        n_estimators = _validate_int32("n_estimators", state["n_estimators"], min_val=1)
        max_samples = _validate_max_samples(state["max_samples"])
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
        max_features = _validate_max_features(state.get("max_features", 1.0))
        bootstrap = bool(state.get("bootstrap", False))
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
        new_max_samples_fitted: Optional[int] = state.get("max_samples_")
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
            eff_samples = ctypes.c_int32()
            try:
                _safe_call(
                    _LIB.FLC_IsolationForestGetMetadata(
                        out_handle,
                        None,
                        None,
                        ctypes.byref(eff_samples),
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
            new_max_samples_fitted = int(eff_samples.value)
            new_offset = float(state.get("offset_", out_offset.value))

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
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.device_type = dev_key
        self.gpu_device_id = gpu_device_id
        self.seed = seed
        self.num_threads = num_threads
        self.n_jobs = state.get("n_jobs")
        self.random_state = state.get("random_state")
        self.verbose = state.get("verbose", 0)
        self.warm_start = state.get("warm_start", False)
        if new_handle is not None:
            self._replace_handle(new_handle)
        else:
            self.close()
        self._n_features_in = new_n_features
        self._max_samples_fitted = new_max_samples_fitted
        self._feature_names_in = state.get("feature_names_in_")
        self._offset = new_offset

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
        eff_threads = _resolve_num_threads(self.num_threads, self.n_jobs)
        _safe_call(
            _LIB.FLC_IsolationForestScore(
                handle,
                data_ptr,
                ctypes.c_int64(nrow),
                ctypes.c_int32(ncol),
                ctypes.c_int32(_DEVICE_MODE_MAP[dev]),
                ctypes.c_int32(eff_threads),
                out_ptr,
            )
        )
        return out

    def fit(self, X: Any, y: Any = None, sample_weight: Any = None) -> "IsolationForest":
        """Fit the isolation forest on matrix X (dense or sparse, atomic on failure)."""
        del y
        if sample_weight is not None:
            warnings.warn(
                "IsolationForest ignores sample_weight during tree construction.",
                UserWarning,
                stacklevel=2,
            )
        feat_names = _extract_feature_names(X)
        arr = _as_float32_c_matrix(X, accept_sparse=True)
        nrow, ncol = arr.shape
        if nrow < 1 or ncol < 1:
            raise ValueError(f"IsolationForest requires non-empty 2-D input, got shape {(nrow, ncol)}.")

        # Resolve max_samples ("auto", int, or float fraction)
        ms = _validate_max_samples(self.max_samples)
        if ms == "auto":
            ms_int = min(256, max(2, nrow))
        elif isinstance(ms, float):
            ms_int = max(2, int(round(ms * nrow)))
        else:
            ms_int = int(ms)

        # Resolve max_features (int or float fraction)
        mf = _validate_max_features(self.max_features)
        if isinstance(mf, float):
            mf_int = max(1, int(round(mf * ncol)))
        else:
            mf_int = int(mf)
            if mf_int > ncol:
                raise ValueError(f"max_features ({mf_int}) cannot exceed n_features ({ncol}).")

        eff_seed = _resolve_seed(int(self.seed), self.random_state)
        eff_threads = _resolve_num_threads(int(self.num_threads), self.n_jobs)
        axis_key = str(self.split_axis).lower()
        dev_key = str(self.device_type).strip().lower()
        out_handle = ctypes.c_void_p()
        _safe_call(
            _LIB.FLC_IsolationForestFitEx(
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_int64(nrow),
                ctypes.c_int32(ncol),
                ctypes.c_int32(int(self.n_estimators)),
                ctypes.c_int32(ms_int),
                ctypes.c_int32(0 if self.max_depth is None else int(self.max_depth)),
                ctypes.c_int32(int(self.min_samples_leaf)),
                ctypes.c_int32(_SPLIT_AXIS_MAP[axis_key]),
                ctypes.c_int32(0 if self.oblique_num_features is None else int(self.oblique_num_features)),
                ctypes.c_int32(mf_int),
                ctypes.c_int32(1 if self.bootstrap else 0),
                ctypes.c_int32(_DEVICE_MODE_MAP[dev_key]),
                ctypes.c_int32(int(self.gpu_device_id)),
                ctypes.c_uint64(eff_seed & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_int32(eff_threads),
                ctypes.byref(out_handle),
            )
        )
        try:
            if self.contamination == "auto":
                new_offset = -0.5
            else:
                scores = self._score_with_handle(out_handle, arr, dev_key)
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
        self._n_features_in = ncol
        self._max_samples_fitted = min(nrow, ms_int)
        self._feature_names_in = feat_names
        self._offset = new_offset
        return self

    def fit_predict(self, X: Any, y: Any = None) -> np.ndarray:
        """Fit on X and return inlier (+1) / outlier (-1) predictions for X."""
        return self.fit(X, y).predict(X)

    def score_anomaly(self, X: Any, device_type: Optional[str] = None) -> np.ndarray:
        """Compute Liu et al. (2008) / YDF anomaly scores in (0, 1] (higher = more anomalous)."""
        arr = _as_float32_c_matrix(X, accept_sparse=True)
        if device_type is None:
            dev = str(self.device_type).strip().lower()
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
        return self.score_samples(X, device_type=device_type) - self._offset

    def predict(self, X: Any, device_type: Optional[str] = None) -> np.ndarray:
        """Predict inliers (+1) vs outliers (-1) matching scikit-learn convention."""
        return np.where(self.decision_function(X, device_type=device_type) < 0.0, -1, 1)
