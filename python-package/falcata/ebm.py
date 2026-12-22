# coding: utf-8
"""Native CPU/CUDA Explainable Boosting Machine (EBM / GA2M) glass-box models."""

import contextlib
import ctypes
import numbers
import os
import threading
import warnings
import weakref
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from .basic import _LIB, _cuda_predictor_usable, _safe_call

__all__ = [
    "EBMRegressor",
    "EBMClassifier",
]

_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1
_UINT64_MAX = (1 << 64) - 1

_OBJ_REGRESSION = 0
_OBJ_BINARY = 1
_OBJ_MULTICLASS = 2


def _validate_int(name: str, value: Any, min_val: int = _INT32_MIN, max_val: int = _INT32_MAX) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    iv = int(value)
    if iv < min_val or iv > max_val:
        raise ValueError(f"{name} must be in [{min_val}, {max_val}], got {iv}")
    return iv


def _validate_float(
    name: str,
    value: Any,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
    strict_min: bool = False,
    strict_max: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    fv = float(value)
    if not np.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {fv}")
    if min_val is not None:
        if (strict_min and not (fv > min_val)) or (not strict_min and fv < min_val):
            op = ">" if strict_min else ">="
            raise ValueError(f"{name} must be {op} {min_val}, got {fv}")
    if max_val is not None:
        if (strict_max and not (fv < max_val)) or (not strict_max and fv > max_val):
            op = "<" if strict_max else "<="
            raise ValueError(f"{name} must be {op} {max_val}, got {fv}")
    return fv


def _to_host_array(x: Any) -> np.ndarray:
    if hasattr(x, "tocsr") and hasattr(x, "nnz"):
        raise TypeError("EBM requires a dense 2-D array; convert sparse matrices with .toarray() first.")
    # Handle PyTorch / CuPy tensors gracefully without adding hard dependencies.
    if hasattr(x, "detach") and hasattr(x, "cpu") and hasattr(x, "numpy"):
        x = x.detach().cpu().numpy()
    elif hasattr(x, "get") and type(x).__module__.startswith("cupy"):
        x = x.get()
    elif hasattr(x, "to_numpy"):
        x = x.to_numpy()
    return np.asarray(x)


def _as_float32_c_matrix(X: Any) -> Tuple[np.ndarray, Optional[List[str]]]:
    col_names: Optional[List[str]] = None
    if hasattr(X, "columns") and hasattr(X, "to_numpy"):
        col_names = [str(c) for c in X.columns]
    raw = _to_host_array(X)
    if np.iscomplexobj(raw):
        raise TypeError(f"EBM does not support complex input dtype {raw.dtype}.")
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
    arr = np.require(raw, dtype=np.float32, requirements=["C", "A"])
    return arr, col_names


def _as_float64_c_vec(v: Any, name: str, expected_len: int) -> np.ndarray:
    raw = _to_host_array(v)
    if np.iscomplexobj(raw):
        raise TypeError(f"{name} does not support complex dtype {raw.dtype}.")
    if raw.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {raw.shape}")
    if raw.shape[0] != expected_len:
        raise ValueError(f"{name} length ({raw.shape[0]}) must match nrow ({expected_len})")
    return np.require(raw, dtype=np.float64, requirements=["C", "A"])


def _encode_path_checked(filename: Union[str, Path]) -> bytes:
    path_bytes = os.fsencode(os.fspath(filename))
    if b"\x00" in path_bytes:
        raise ValueError("File path must not contain NUL bytes.")
    return path_bytes


def _resolve_device(device: str) -> int:
    if not isinstance(device, str):
        raise TypeError(f"device must be a string, got {type(device).__name__}")
    d = device.strip().lower()
    if d == "cpu":
        return 0
    if d in ("cuda", "gpu"):
        return 1
    if d == "auto":
        return 1 if _cuda_predictor_usable() else 0
    raise ValueError(f"device must be one of 'cpu', 'cuda', 'gpu', or 'auto'; got {device!r}")


_CAPI_LOCK = threading.Lock()
_CAPI_STATE = {"bound": False}


def _bind_capi() -> None:
    if _CAPI_STATE["bound"]:
        return
    with _CAPI_LOCK:
        if _CAPI_STATE["bound"]:
            return
        _LIB.FLC_EBMFit.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_uint64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        _LIB.FLC_EBMFit.restype = ctypes.c_int

        _LIB.FLC_EBMFree.argtypes = [ctypes.c_void_p]
        _LIB.FLC_EBMFree.restype = ctypes.c_int

        _LIB.FLC_EBMPredict.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_double),
        ]
        _LIB.FLC_EBMPredict.restype = ctypes.c_int

        _LIB.FLC_EBMExplainLocal.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_double),
        ]
        _LIB.FLC_EBMExplainLocal.restype = ctypes.c_int

        _LIB.FLC_EBMGetMetadata.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        _LIB.FLC_EBMGetMetadata.restype = ctypes.c_int

        _LIB.FLC_EBMGetFeatureBinning.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        _LIB.FLC_EBMGetFeatureBinning.restype = ctypes.c_int

        _LIB.FLC_EBMGetTerm.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        _LIB.FLC_EBMGetTerm.restype = ctypes.c_int

        _LIB.FLC_EBMSaveToFile.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        _LIB.FLC_EBMSaveToFile.restype = ctypes.c_int

        _LIB.FLC_EBMSaveToBuffer.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
        ]
        _LIB.FLC_EBMSaveToBuffer.restype = ctypes.c_int

        _LIB.FLC_EBMLoadFromFile.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
        _LIB.FLC_EBMLoadFromFile.restype = ctypes.c_int

        _LIB.FLC_EBMLoadFromBuffer.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        _LIB.FLC_EBMLoadFromBuffer.restype = ctypes.c_int

        _CAPI_STATE["bound"] = True


def _free_raw_handle(raw_handle: int) -> None:
    if raw_handle:
        _LIB.FLC_EBMFree(ctypes.c_void_p(raw_handle))


class _EBMHandleBox:
    """Thread-safe ref-counted owner of a native EBMHandle."""

    def __init__(self, raw_handle: ctypes.c_void_p) -> None:
        self._lock = threading.Lock()
        self._handle: Optional[int] = int(raw_handle.value or 0) or None
        self._in_use = 0
        self._closed = False
        self._finalizer = weakref.finalize(self, _free_raw_handle, self._handle or 0)

    @contextlib.contextmanager
    def use(self) -> Iterator[ctypes.c_void_p]:
        with self._lock:
            if self._closed or self._handle is None:
                raise RuntimeError("EBM model handle has been closed.")
            h = self._handle
            self._in_use += 1
        try:
            yield ctypes.c_void_p(h)
        finally:
            to_free: Optional[int] = None
            with self._lock:
                self._in_use -= 1
                if self._closed and self._in_use == 0 and self._handle is not None:
                    to_free = self._handle
                    self._handle = None
                    self._finalizer.detach()
            if to_free is not None:
                _free_raw_handle(to_free)

    def close(self) -> None:
        to_free: Optional[int] = None
        with self._lock:
            self._closed = True
            if self._in_use == 0 and self._handle is not None:
                to_free = self._handle
                self._handle = None
                self._finalizer.detach()
        if to_free is not None:
            _free_raw_handle(to_free)


class _BaseEBM:
    """Shared implementation for EBMRegressor and EBMClassifier."""

    def __init__(
        self,
        *,
        max_bins: int = 256,
        max_interaction_bins: int = 32,
        outer_bags: int = 8,
        validation_size: float = 0.15,
        max_rounds: int = 2000,
        max_interaction_rounds: int = 500,
        early_stopping_rounds: int = 50,
        learning_rate: float = 0.01,
        interaction_learning_rate: Optional[float] = None,
        max_leaves: int = 3,
        max_interaction_leaves: int = 4,
        min_samples_leaf: int = 2,
        min_hessian_leaf: float = 1e-3,
        l2_reg: float = 1.0,
        interactions: Union[int, Sequence[Tuple[int, int]]] = 10,
        shuffle_features: bool = True,
        purify: bool = True,
        categorical_features: Optional[Sequence[int]] = None,
        monotone_constraints: Optional[Sequence[int]] = None,
        device: str = "auto",
        gpu_device_id: int = 0,
        random_state: int = 42,
        n_jobs: int = 0,
    ) -> None:
        self.max_bins = _validate_int("max_bins", max_bins, 2, 256)
        self.max_interaction_bins = _validate_int("max_interaction_bins", max_interaction_bins, 2, 32)
        self.outer_bags = _validate_int("outer_bags", outer_bags, 1, _INT32_MAX)
        self.validation_size = _validate_float("validation_size", validation_size, 0.0, 1.0, strict_max=True)
        self.max_rounds = _validate_int("max_rounds", max_rounds, 0, _INT32_MAX)
        self.max_interaction_rounds = _validate_int("max_interaction_rounds", max_interaction_rounds, 0, _INT32_MAX)
        self.early_stopping_rounds = _validate_int(
            "early_stopping_rounds", early_stopping_rounds, _INT32_MIN, _INT32_MAX
        )
        self.learning_rate = _validate_float("learning_rate", learning_rate, 0.0, strict_min=True)
        ilr = learning_rate if interaction_learning_rate is None else interaction_learning_rate
        self.interaction_learning_rate = _validate_float("interaction_learning_rate", ilr, 0.0, strict_min=True)
        self.max_leaves = _validate_int("max_leaves", max_leaves, 2, 256)
        self.max_interaction_leaves = _validate_int("max_interaction_leaves", max_interaction_leaves, 2, 256)
        self.min_samples_leaf = _validate_int("min_samples_leaf", min_samples_leaf, 1, _INT32_MAX)
        self.min_hessian_leaf = _validate_float("min_hessian_leaf", min_hessian_leaf, 0.0)
        self.l2_reg = _validate_float("l2_reg", l2_reg, 0.0)
        self.interactions = interactions
        self.shuffle_features = bool(shuffle_features)
        self.purify = bool(purify)
        self.categorical_features = categorical_features
        self.monotone_constraints = monotone_constraints
        _resolve_device(device)
        self.device = device
        self.gpu_device_id = _validate_int("gpu_device_id", gpu_device_id, 0, _INT32_MAX)
        self.random_state = _validate_int("random_state", random_state, 0, _UINT64_MAX)
        self.n_jobs = _validate_int("n_jobs", n_jobs, _INT32_MIN, _INT32_MAX)

        self._box: Optional[_EBMHandleBox] = None
        self._objective: int = _OBJ_REGRESSION
        self._num_features: int = 0
        self._num_class: int = 1
        self._num_score_cols: int = 1
        self._num_terms: int = 0
        self.feature_names_in_: Optional[List[str]] = None

    def _require_fitted(self) -> _EBMHandleBox:
        if self._box is None:
            raise RuntimeError(f"{type(self).__name__} is not fitted yet; call fit() first.")
        return self._box

    def close(self) -> None:
        """Release underlying native C++ model resources."""
        if self._box is not None:
            self._box.close()
            self._box = None

    def _fit_native(
        self,
        X: Any,
        y_encoded: np.ndarray,
        sample_weight: Optional[Any],
        objective: int,
        num_class: int,
        feature_names: Optional[Sequence[str]],
    ) -> None:
        _bind_capi()
        x_arr, df_cols = _as_float32_c_matrix(X)
        nrow, ncol = x_arr.shape
        if nrow <= 0 or ncol <= 0:
            raise ValueError(f"X must be non-empty, got shape {x_arr.shape}")

        y_arr = _as_float64_c_vec(y_encoded, "y", nrow)
        w_ptr = ctypes.POINTER(ctypes.c_double)()
        w_arr: Optional[np.ndarray] = None
        if sample_weight is not None:
            w_arr = _as_float64_c_vec(sample_weight, "sample_weight", nrow)
            w_ptr = w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        cat_ptr = ctypes.POINTER(ctypes.c_int8)()
        cat_arr: Optional[np.ndarray] = None
        if self.categorical_features is not None:
            cat_arr = np.zeros(ncol, dtype=np.int8)
            for idx in self.categorical_features:
                fi = _validate_int("categorical_features entry", idx, 0, ncol - 1)
                cat_arr[fi] = 1
            cat_ptr = cat_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))

        mono_ptr = ctypes.POINTER(ctypes.c_int8)()
        mono_arr: Optional[np.ndarray] = None
        if self.monotone_constraints is not None:
            if len(self.monotone_constraints) != ncol:
                raise ValueError(
                    f"monotone_constraints length ({len(self.monotone_constraints)}) must match n_features ({ncol})"
                )
            mono_arr = np.empty(ncol, dtype=np.int8)
            for i, v in enumerate(self.monotone_constraints):
                iv = _validate_int(f"monotone_constraints[{i}]", v, -1, 1)
                mono_arr[i] = iv
            mono_ptr = mono_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))

        max_interactions = 0
        pairs_ptr = ctypes.POINTER(ctypes.c_int32)()
        pairs_arr: Optional[np.ndarray] = None
        num_explicit = 0
        if isinstance(self.interactions, (int, np.integer)) and not isinstance(self.interactions, bool):
            max_interactions = _validate_int("interactions", self.interactions, 0, _INT32_MAX)
        else:
            if isinstance(self.interactions, bool):
                raise TypeError("interactions must be a non-negative int or a sequence of (i, j) pairs.")
            pair_list: List[int] = []
            for pair in self.interactions:
                if len(pair) != 2:
                    raise ValueError(f"Each interaction pair must have length 2, got {pair!r}")
                a = _validate_int("interaction feature index", pair[0], 0, ncol - 1)
                b = _validate_int("interaction feature index", pair[1], 0, ncol - 1)
                if a == b:
                    raise ValueError(f"Interaction pair features must be distinct, got ({a}, {b})")
                pair_list.extend([a, b])
            num_explicit = len(pair_list) // 2
            if num_explicit > 0:
                pairs_arr = np.asarray(pair_list, dtype=np.int32)
                pairs_ptr = pairs_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))

        use_cuda = _resolve_device(self.device)
        out_handle = ctypes.c_void_p()
        _safe_call(
            _LIB.FLC_EBMFit(
                x_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                y_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                w_ptr,
                ctypes.c_int64(nrow),
                ctypes.c_int32(ncol),
                ctypes.c_int32(objective),
                ctypes.c_int32(num_class),
                ctypes.c_int32(self.max_bins),
                ctypes.c_int32(self.max_interaction_bins),
                ctypes.c_int32(self.outer_bags),
                ctypes.c_double(self.validation_size),
                ctypes.c_int32(self.max_rounds),
                ctypes.c_int32(self.max_interaction_rounds),
                ctypes.c_int32(self.early_stopping_rounds),
                ctypes.c_double(self.learning_rate),
                ctypes.c_double(self.interaction_learning_rate),
                ctypes.c_int32(self.max_leaves),
                ctypes.c_int32(self.max_interaction_leaves),
                ctypes.c_int32(self.min_samples_leaf),
                ctypes.c_double(self.min_hessian_leaf),
                ctypes.c_double(self.l2_reg),
                ctypes.c_int32(max_interactions),
                ctypes.c_int32(1 if self.shuffle_features else 0),
                ctypes.c_int32(1 if self.purify else 0),
                ctypes.c_int32(use_cuda),
                ctypes.c_int32(self.gpu_device_id),
                ctypes.c_uint64(self.random_state),
                ctypes.c_int32(self.n_jobs),
                cat_ptr,
                mono_ptr,
                pairs_ptr,
                ctypes.c_int32(num_explicit),
                ctypes.byref(out_handle),
            )
        )

        new_box = _EBMHandleBox(out_handle)
        try:
            meta = self._read_metadata(new_box)
        except Exception:
            new_box.close()
            raise

        resolved_names: List[str]
        if feature_names is not None:
            if len(feature_names) != ncol:
                new_box.close()
                raise ValueError(f"feature_names length ({len(feature_names)}) must match n_features ({ncol})")
            resolved_names = [str(n) for n in feature_names]
        elif df_cols is not None:
            resolved_names = df_cols
        else:
            resolved_names = [f"feature_{i}" for i in range(ncol)]

        old_box = self._box
        self._box = new_box
        self._objective = meta["objective"]
        self._num_features = meta["num_features"]
        self._num_class = meta["num_class"]
        self._num_score_cols = meta["num_score_cols"]
        self._num_terms = meta["num_terms"]
        self.feature_names_in_ = resolved_names
        if old_box is not None:
            old_box.close()

    @staticmethod
    def _read_metadata(box: _EBMHandleBox) -> Dict[str, Any]:
        _bind_capi()
        obj = ctypes.c_int32()
        nf = ctypes.c_int32()
        nc = ctypes.c_int32()
        nsc = ctypes.c_int32()
        ob = ctypes.c_int32()
        nt = ctypes.c_int32()
        with box.use() as h:
            _safe_call(
                _LIB.FLC_EBMGetMetadata(
                    h,
                    ctypes.byref(obj),
                    ctypes.byref(nf),
                    ctypes.byref(nc),
                    ctypes.byref(nsc),
                    ctypes.byref(ob),
                    ctypes.byref(nt),
                    None,
                    None,
                )
            )
            intercept = np.empty(nsc.value, dtype=np.float64)
            intercept_std = np.empty(nsc.value, dtype=np.float64)
            _safe_call(
                _LIB.FLC_EBMGetMetadata(
                    h,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    intercept.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    intercept_std.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
            )
        return {
            "objective": int(obj.value),
            "num_features": int(nf.value),
            "num_class": int(nc.value),
            "num_score_cols": int(nsc.value),
            "outer_bags": int(ob.value),
            "num_terms": int(nt.value),
            "intercept": intercept,
            "intercept_std": intercept_std,
        }

    def _predict_native(self, X: Any, raw_score: bool, device: Optional[str] = None) -> np.ndarray:
        box = self._require_fitted()
        _bind_capi()
        x_arr, _ = _as_float32_c_matrix(X)
        nrow, ncol = x_arr.shape
        if ncol != self._num_features:
            raise ValueError(f"X has {ncol} features, expected {self._num_features}.")
        out = np.empty((nrow, self._num_score_cols), dtype=np.float64)
        if nrow == 0:
            return out
        use_cuda = _resolve_device(self.device if device is None else device)
        with box.use() as h:
            _safe_call(
                _LIB.FLC_EBMPredict(
                    h,
                    x_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ctypes.c_int64(nrow),
                    ctypes.c_int32(ncol),
                    ctypes.c_int32(1 if raw_score else 0),
                    ctypes.c_int32(use_cuda),
                    ctypes.c_int32(self.gpu_device_id),
                    ctypes.c_int32(self.n_jobs),
                    out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
            )
        return out

    @property
    def n_features_in_(self) -> int:
        self._require_fitted()
        return self._num_features

    @property
    def intercept_(self) -> Union[float, np.ndarray]:
        meta = self._read_metadata(self._require_fitted())
        arr = meta["intercept"]
        return float(arr[0]) if self._num_score_cols == 1 else arr

    @property
    def term_names_(self) -> List[str]:
        return list(self.explain_global()["names"])

    @property
    def term_features_(self) -> List[Tuple[int, ...]]:
        return list(self.explain_global()["term_features"])

    @property
    def term_importances_(self) -> np.ndarray:
        return np.asarray(self.explain_global()["importances"], dtype=np.float64)

    def explain_global(self, feature_names: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        """Return exact global glass-box shape tables, outer-bag stds, bin edges, and importances."""
        box = self._require_fitted()
        _bind_capi()
        meta = self._read_metadata(box)
        nf = meta["num_features"]
        nt = meta["num_terms"]
        nsc = meta["num_score_cols"]

        if feature_names is not None:
            if len(feature_names) != nf:
                raise ValueError(f"feature_names length ({len(feature_names)}) must match {nf}")
            fnames = [str(n) for n in feature_names]
        elif self.feature_names_in_ is not None and len(self.feature_names_in_) == nf:
            fnames = list(self.feature_names_in_)
        else:
            fnames = [f"feature_{i}" for i in range(nf)]

        binnings: List[Dict[str, Any]] = []
        terms: List[Dict[str, Any]] = []
        names: List[str] = []
        term_features: List[Tuple[int, ...]] = []
        importances = np.empty(nt, dtype=np.float64)

        with box.use() as h:
            for f in range(nf):
                is_cat = ctypes.c_int32()
                n_main = ctypes.c_int32()
                n_inter = ctypes.c_int32()
                n_edges = ctypes.c_int32()
                _safe_call(
                    _LIB.FLC_EBMGetFeatureBinning(
                        h,
                        ctypes.c_int32(f),
                        ctypes.byref(is_cat),
                        ctypes.byref(n_main),
                        ctypes.byref(n_inter),
                        ctypes.byref(n_edges),
                        None,
                        None,
                    )
                )
                edges = np.empty(n_edges.value, dtype=np.float64)
                m2i = np.empty(n_main.value, dtype=np.uint8)
                _safe_call(
                    _LIB.FLC_EBMGetFeatureBinning(
                        h,
                        ctypes.c_int32(f),
                        None,
                        None,
                        None,
                        None,
                        edges.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if n_edges.value > 0 else None,
                        m2i.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    )
                )
                binnings.append(
                    {
                        "is_categorical": bool(is_cat.value),
                        "num_main_bins": int(n_main.value),
                        "num_inter_bins": int(n_inter.value),
                        "bin_edges": edges,
                        "main_to_inter": m2i,
                    }
                )

            for t in range(nt):
                arity = ctypes.c_int32()
                num_cells = ctypes.c_int32()
                imp = ctypes.c_double()
                feats_c = (ctypes.c_int32 * 2)()
                dims_c = (ctypes.c_int32 * 2)()
                _safe_call(
                    _LIB.FLC_EBMGetTerm(
                        h,
                        ctypes.c_int32(t),
                        ctypes.byref(arity),
                        feats_c,
                        dims_c,
                        ctypes.byref(num_cells),
                        ctypes.byref(imp),
                        None,
                        None,
                        None,
                    )
                )
                a = int(arity.value)
                nc = int(num_cells.value)
                scores_flat = np.empty(nc * nsc, dtype=np.float64)
                stds_flat = np.empty(nc * nsc, dtype=np.float64)
                weights_flat = np.empty(nc, dtype=np.float64)
                _safe_call(
                    _LIB.FLC_EBMGetTerm(
                        h,
                        ctypes.c_int32(t),
                        None,
                        None,
                        None,
                        None,
                        None,
                        scores_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        stds_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        weights_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    )
                )
                ftuple = tuple(int(feats_c[i]) for i in range(a))
                dims = tuple(int(dims_c[i]) for i in range(a))
                shape = dims if nsc == 1 else (*dims, nsc)
                tname = fnames[ftuple[0]] if a == 1 else f"{fnames[ftuple[0]]} & {fnames[ftuple[1]]}"
                names.append(tname)
                term_features.append(ftuple)
                importances[t] = float(imp.value)
                entry: Dict[str, Any] = {
                    "name": tname,
                    "features": ftuple,
                    "is_interaction": a == 2,
                    "bin_dims": dims,
                    "scores": scores_flat.reshape(shape),
                    "stds": stds_flat.reshape(shape),
                    "bin_weights": weights_flat.reshape(dims),
                    "importance": float(imp.value),
                }
                if a == 1:
                    fb = binnings[ftuple[0]]
                    entry["is_categorical"] = fb["is_categorical"]
                    entry["bin_edges"] = fb["bin_edges"]
                else:
                    entry["is_categorical"] = (
                        binnings[ftuple[0]]["is_categorical"],
                        binnings[ftuple[1]]["is_categorical"],
                    )
                    entry["bin_edges"] = (
                        binnings[ftuple[0]]["bin_edges"],
                        binnings[ftuple[1]]["bin_edges"],
                    )
                    entry["main_to_inter"] = (
                        binnings[ftuple[0]]["main_to_inter"],
                        binnings[ftuple[1]]["main_to_inter"],
                    )
                terms.append(entry)

        intercept_val: Union[float, np.ndarray] = float(meta["intercept"][0]) if nsc == 1 else meta["intercept"]
        intercept_std_val: Union[float, np.ndarray] = (
            float(meta["intercept_std"][0]) if nsc == 1 else meta["intercept_std"]
        )
        return {
            "intercept": intercept_val,
            "intercept_std": intercept_std_val,
            "names": names,
            "term_features": term_features,
            "importances": importances,
            "terms": terms,
        }

    def explain_local(
        self,
        X: Any,
        feature_names: Optional[Sequence[str]] = None,
        device: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Compute exact additive per-term local contributions for each row in X."""
        box = self._require_fitted()
        _bind_capi()
        x_arr, _ = _as_float32_c_matrix(X)
        nrow, ncol = x_arr.shape
        if ncol != self._num_features:
            raise ValueError(f"X has {ncol} features, expected {self._num_features}.")
        meta = self._read_metadata(box)
        nt = meta["num_terms"]
        nsc = meta["num_score_cols"]
        contribs = np.empty((nrow, nt, nsc), dtype=np.float64)
        if nrow > 0:
            use_cuda = _resolve_device(self.device if device is None else device)
            with box.use() as h:
                _safe_call(
                    _LIB.FLC_EBMExplainLocal(
                        h,
                        x_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        ctypes.c_int64(nrow),
                        ctypes.c_int32(ncol),
                        ctypes.c_int32(use_cuda),
                        ctypes.c_int32(self.gpu_device_id),
                        ctypes.c_int32(self.n_jobs),
                        contribs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    )
                )

        if nsc == 1:
            contribs_out = contribs[:, :, 0]
            intercept_val: Union[float, np.ndarray] = float(meta["intercept"][0])
            raw_scores = float(meta["intercept"][0]) + contribs_out.sum(axis=1)
        else:
            contribs_out = contribs
            intercept_arr = np.asarray(meta["intercept"], dtype=np.float64)
            intercept_val = intercept_arr
            raw_scores = intercept_arr[None, :] + contribs_out.sum(axis=1)

        g = self.explain_global(feature_names=feature_names)
        return {
            "names": g["names"],
            "term_features": g["term_features"],
            "intercept": intercept_val,
            "contributions": contribs_out,
            "raw_scores": raw_scores,
        }

    def save_model(self, filename: Union[str, Path]) -> None:
        """Save fitted EBM model to a binary file."""
        box = self._require_fitted()
        _bind_capi()
        path_bytes = _encode_path_checked(filename)
        with box.use() as h:
            _safe_call(_LIB.FLC_EBMSaveToFile(h, ctypes.c_char_p(path_bytes)))

    def _serialize_to_bytes(self) -> bytes:
        box = self._require_fitted()
        _bind_capi()
        req = ctypes.c_int64(0)
        with box.use() as h:
            _safe_call(_LIB.FLC_EBMSaveToBuffer(h, ctypes.c_int64(0), ctypes.byref(req), None))
            buf = ctypes.create_string_buffer(req.value)
            _safe_call(_LIB.FLC_EBMSaveToBuffer(h, req, ctypes.byref(req), buf))
        return buf.raw[: req.value]

    def _restore_from_bytes(self, payload: bytes) -> None:
        _bind_capi()
        out_handle = ctypes.c_void_p()
        _safe_call(
            _LIB.FLC_EBMLoadFromBuffer(
                ctypes.c_char_p(payload),
                ctypes.c_int64(len(payload)),
                ctypes.byref(out_handle),
            )
        )
        new_box = _EBMHandleBox(out_handle)
        meta = self._read_metadata(new_box)
        old_box = self._box
        self._box = new_box
        self._objective = meta["objective"]
        self._num_features = meta["num_features"]
        self._num_class = meta["num_class"]
        self._num_score_cols = meta["num_score_cols"]
        self._num_terms = meta["num_terms"]
        if old_box is not None:
            old_box.close()

    @classmethod
    def load_model(cls, filename: Union[str, Path], device: str = "auto", gpu_device_id: int = 0) -> Any:
        """Load a fitted EBM model from a binary file."""
        _bind_capi()
        path_bytes = _encode_path_checked(filename)
        out_handle = ctypes.c_void_p()
        _safe_call(_LIB.FLC_EBMLoadFromFile(ctypes.c_char_p(path_bytes), ctypes.byref(out_handle)))
        box = _EBMHandleBox(out_handle)
        try:
            meta = cls._read_metadata(box)
            expected_objs = (_OBJ_REGRESSION,) if cls is EBMRegressor else (_OBJ_BINARY, _OBJ_MULTICLASS)
            if meta["objective"] not in expected_objs:
                raise ValueError(
                    f"Model file has objective code {meta['objective']}, incompatible with {cls.__name__}."
                )
            inst = cls(device=device, gpu_device_id=gpu_device_id)
            inst._box = box
            inst._objective = meta["objective"]
            inst._num_features = meta["num_features"]
            inst._num_class = meta["num_class"]
            inst._num_score_cols = meta["num_score_cols"]
            inst._num_terms = meta["num_terms"]
            inst.feature_names_in_ = [f"feature_{i}" for i in range(meta["num_features"])]
            if isinstance(inst, EBMClassifier):
                n_cls = 2 if meta["objective"] == _OBJ_BINARY else meta["num_class"]
                inst.classes_ = np.arange(n_cls, dtype=np.int64)
            return inst
        except Exception:
            box.close()
            raise

    def __getstate__(self) -> Dict[str, Any]:
        state = {k: v for k, v in self.__dict__.items() if k != "_box"}
        state["_serialized_model"] = self._serialize_to_bytes() if self._box is not None else None
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        payload = state.pop("_serialized_model", None)
        self.__dict__.update(state)
        self._box = None
        if payload is not None:
            self._restore_from_bytes(payload)


class EBMRegressor(_BaseEBM):
    """Glass-box Explainable Boosting Machine (EBM / GA2M) Regressor on CPU and CUDA."""

    def fit(
        self,
        X: Any,
        y: Any,
        sample_weight: Optional[Any] = None,
        feature_names: Optional[Sequence[str]] = None,
    ) -> "EBMRegressor":
        """Fit an EBMRegressor model."""
        self._fit_native(
            X,
            y_encoded=_to_host_array(y),
            sample_weight=sample_weight,
            objective=_OBJ_REGRESSION,
            num_class=1,
            feature_names=feature_names,
        )
        return self

    def predict(self, X: Any, device: Optional[str] = None) -> np.ndarray:
        """Predict continuous target values."""
        return self._predict_native(X, raw_score=True, device=device)[:, 0]

    def score(self, X: Any, y: Any, sample_weight: Optional[Any] = None) -> float:
        """Compute coefficient of determination (R^2)."""
        y_pred = self.predict(X)
        y_true = _as_float64_c_vec(y, "y", y_pred.shape[0])
        if sample_weight is None:
            ss_res = float(np.sum((y_true - y_pred) ** 2))
            ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        else:
            w = _as_float64_c_vec(sample_weight, "sample_weight", y_pred.shape[0])
            y_mean = float(np.average(y_true, weights=w))
            ss_res = float(np.sum(w * (y_true - y_pred) ** 2))
            ss_tot = float(np.sum(w * (y_true - y_mean) ** 2))
        return 1.0 - ss_res / ss_tot if ss_tot > 0.0 else (1.0 if ss_res == 0.0 else 0.0)


class EBMClassifier(_BaseEBM):
    """Glass-box Explainable Boosting Machine (EBM / GA2M) Classifier (binary & multiclass) on CPU and CUDA."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.classes_: Optional[np.ndarray] = None

    def fit(
        self,
        X: Any,
        y: Any,
        sample_weight: Optional[Any] = None,
        feature_names: Optional[Sequence[str]] = None,
    ) -> "EBMClassifier":
        """Fit an EBMClassifier model (binary or multiclass)."""
        y_raw = _to_host_array(y)
        if y_raw.ndim != 1:
            raise ValueError(f"y must be 1-D, got shape {y_raw.shape}")
        if y_raw.size == 0:
            raise ValueError("y must be non-empty.")
        classes, inv = np.unique(y_raw, return_inverse=True)
        if classes.size < 2:
            raise ValueError(f"EBMClassifier requires at least 2 classes, got {classes.size}.")
        if classes.size == 2:
            obj = _OBJ_BINARY
            num_class = 1
        else:
            obj = _OBJ_MULTICLASS
            num_class = int(classes.size)
        self._fit_native(
            X,
            y_encoded=inv.astype(np.float64, copy=False),
            sample_weight=sample_weight,
            objective=obj,
            num_class=num_class,
            feature_names=feature_names,
        )
        self.classes_ = classes
        return self

    def decision_function(self, X: Any, device: Optional[str] = None) -> np.ndarray:
        """Compute raw additive log-odds / class margins."""
        raw = self._predict_native(X, raw_score=True, device=device)
        return raw[:, 0] if self._objective == _OBJ_BINARY else raw

    def predict_proba(self, X: Any, device: Optional[str] = None) -> np.ndarray:
        """Predict class probabilities."""
        probs = self._predict_native(X, raw_score=False, device=device)
        if self._objective == _OBJ_BINARY:
            p1 = probs[:, 0]
            return np.column_stack([1.0 - p1, p1])
        return probs

    def predict(self, X: Any, device: Optional[str] = None) -> np.ndarray:
        """Predict class labels."""
        self._require_fitted()
        if self.classes_ is None:
            raise RuntimeError("EBMClassifier classes_ not initialized.")
        probs = self.predict_proba(X, device=device)
        idx = np.argmax(probs, axis=1)
        return self.classes_[idx]

    def score(self, X: Any, y: Any, sample_weight: Optional[Any] = None) -> float:
        """Compute classification accuracy."""
        preds = self.predict(X)
        y_arr = _to_host_array(y)
        if y_arr.shape != preds.shape:
            raise ValueError(f"y shape {y_arr.shape} must match predictions shape {preds.shape}")
        correct = (preds == y_arr).astype(np.float64)
        if sample_weight is None:
            return float(np.mean(correct))
        w = _as_float64_c_vec(sample_weight, "sample_weight", preds.shape[0])
        return float(np.average(correct, weights=w))
