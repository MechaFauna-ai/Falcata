"""Shared batched multi-model trainer over one binned feature matrix (CPU and CUDA)."""

import contextlib
import ctypes
import threading
import weakref
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from .basic import _LIB, _safe_call

_LEARNER_MAP = {
    "gbdt": 0,
    "rf": 1,
    "random_forest": 1,
    "extra_trees": 2,
    "et": 2,
}

_TASK_MAP = {
    "regression": 0,
    "l2": 0,
    "mse": 0,
    "binary": 1,
    "classification": 1,
    "logloss": 1,
}

_DEVICE_MAP = {
    "auto": 0,
    "cpu": 1,
    "cuda": 2,
    "metal": 3,
}


def _to_f32_2d(X: Any, name: str = "X") -> np.ndarray:
    """Convert dense array, DataFrame, SciPy sparse, or AnnData to contiguous float32 2-D ndarray."""
    if hasattr(X, "X") and hasattr(X, "obs") and hasattr(X, "var"):
        X = X.X
    if hasattr(X, "toarray") and callable(X.toarray):
        X = X.toarray()
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array, got shape {arr.shape}.")
    return np.ascontiguousarray(arr, dtype=np.float32)


class FitManyBinnedMatrix:
    """Reusable column-major uint8 binned feature matrix shared across fit_many calls."""

    def __init__(self, X: Any, max_bin: int = 254, num_threads: int = 0) -> None:
        arr = _to_f32_2d(X, "X")
        self.n_rows: int = int(arr.shape[0])
        self.n_features: int = int(arr.shape[1])
        self.max_bin: int = int(max_bin)
        handle = ctypes.c_void_p()
        _safe_call(
            _LIB.FLC_FitManyBinnedCreate(
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_int32(self.n_rows),
                ctypes.c_int32(self.n_features),
                ctypes.c_int32(self.max_bin),
                ctypes.c_int32(int(num_threads)),
                ctypes.byref(handle),
            )
        )
        self._handle: Optional[ctypes.c_void_p] = handle
        self._finalizer = weakref.finalize(self, _LIB.FLC_FitManyBinnedFree, handle)

    def close(self) -> None:
        """Release native binned matrix memory immediately."""
        if self._handle is not None:
            self._finalizer()
            self._handle = None


_STATE_SWAP_LOCK = threading.RLock()


def _free_fit_many_raw_handle(raw_handle: int) -> None:
    if raw_handle:
        try:
            _LIB.FLC_FitManyModelFree(ctypes.c_void_p(raw_handle))
        except Exception:
            pass


class _FitManyHandleBox:
    """Thread-safe ref-counted owner of a native FitManyModelHandle and its immutable dimensions."""

    def __init__(self, raw_handle: ctypes.c_void_p, n_models: int, n_features: int) -> None:
        self._lock = _STATE_SWAP_LOCK
        self._handle: Optional[int] = int(raw_handle.value or 0) or None
        self.n_models = int(n_models)
        self.n_features = int(n_features)
        self._in_use = 0
        self._closed = False
        self._finalizer = weakref.finalize(self, _free_fit_many_raw_handle, self._handle or 0)
        # Do not run the finalizer during interpreter shutdown while daemon threads may still
        # hold an active native lease; OS exit reclaims process memory safely.
        self._finalizer.atexit = False  # type: ignore[misc]

    def _detach_for_free_locked(self) -> Optional[int]:
        if self._handle is None:
            return None
        h = self._handle
        self._handle = None
        return h if self._finalizer.detach() is not None else None

    @property
    def is_open(self) -> bool:
        with self._lock:
            return not self._closed and self._handle is not None and self._finalizer.alive

    def try_acquire(self) -> Optional[Tuple[ctypes.c_void_p, int, int]]:
        with self._lock:
            if self._closed or self._handle is None or not self._finalizer.alive:
                return None
            h = self._handle
            self._in_use += 1
        return ctypes.c_void_p(h), self.n_models, self.n_features

    def release(self) -> None:
        to_free: Optional[int] = None
        with self._lock:
            self._in_use -= 1
            if self._closed and self._in_use == 0:
                to_free = self._detach_for_free_locked()
        if to_free is not None:
            _free_fit_many_raw_handle(to_free)

    def close(self) -> None:
        to_free: Optional[int] = None
        with self._lock:
            self._closed = True
            if self._in_use == 0:
                to_free = self._detach_for_free_locked()
        if to_free is not None:
            _free_fit_many_raw_handle(to_free)


_LIVE_BOXES_BY_FINALIZER: "weakref.WeakValueDictionary[int, _FitManyHandleBox]" = weakref.WeakValueDictionary()


@dataclass
class FitManyResult:
    """Streaming outputs and optional retained models from ``falcata.fit_many()``."""

    importances_gain: np.ndarray
    importances_gain_raw: np.ndarray
    importances_split: np.ndarray
    n_iters: np.ndarray
    oob_predictions: Optional[np.ndarray] = None
    train_predictions: Optional[np.ndarray] = None
    test_predictions: Optional[np.ndarray] = None
    peak_gpu_mb: float = 0.0
    _model_handle: Optional[ctypes.c_void_p] = None
    _n_models: int = 0
    _n_features: int = 0
    _finalizer: Optional[weakref.finalize] = None

    def __post_init__(self) -> None:
        if self._finalizer is not None and "_handle_box" not in self.__dict__:
            with _STATE_SWAP_LOCK:
                box = _LIVE_BOXES_BY_FINALIZER.get(id(self._finalizer))
                if box is not None and box._finalizer is self._finalizer:
                    self.__dict__["_handle_box"] = box

    def _set_model_handle(self, handle: ctypes.c_void_p) -> None:
        box = _FitManyHandleBox(handle, self._n_models, self._n_features)
        with _STATE_SWAP_LOCK:
            old_box = self.__dict__.get("_handle_box")
            _LIVE_BOXES_BY_FINALIZER[id(box._finalizer)] = box
            self.__dict__["_handle_box"] = box
            self._model_handle = handle
            self._finalizer = box._finalizer
        if old_box is not None and old_box is not box:
            old_box.close()

    def _has_live_model_handle(self) -> bool:
        with _STATE_SWAP_LOCK:
            box = self.__dict__.get("_handle_box")
            return box is not None and box.is_open

    @contextlib.contextmanager
    def _acquire_model_handle(self, error_message: str) -> Iterator[Tuple[ctypes.c_void_p, int, int]]:
        with _STATE_SWAP_LOCK:
            box = self.__dict__.get("_handle_box")
            lease = box.try_acquire() if box is not None else None
        if box is None or lease is None:
            raise ValueError(error_message)
        try:
            yield lease
        finally:
            box.release()

    def __getstate__(self) -> Dict[str, Any]:
        with _STATE_SWAP_LOCK:
            state = dict(self.__dict__)
            box = state.pop("_handle_box", None)
            state.pop("_finalizer", None)
            state.pop("_model_handle", None)
            lease = box.try_acquire() if box is not None else None
        if box is not None and lease is not None:
            try:
                handle, n_models, n_features = lease
                state["_n_models"] = n_models
                state["_n_features"] = n_features
                save_fn = _LIB.FLC_FitManyModelSaveToBuffer
                save_fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.c_char_p]
                save_fn.restype = ctypes.c_int
                size = ctypes.c_int64(0)
                _safe_call(save_fn(handle, ctypes.c_int64(0), ctypes.byref(size), None))
                buf = ctypes.create_string_buffer(size.value)
                _safe_call(save_fn(handle, size, ctypes.byref(size), buf))
                state["_model_bytes"] = buf.raw
            finally:
                box.release()
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        state = dict(state)
        state.pop("_handle_box", None)
        state.pop("_finalizer", None)
        state.pop("_model_handle", None)
        model_bytes = state.pop("_model_bytes", None)
        new_handle: Optional[ctypes.c_void_p] = None
        new_box: Optional[_FitManyHandleBox] = None
        if model_bytes is not None:
            if not isinstance(model_bytes, (bytes, bytearray)):
                raise TypeError("Serialized FitManyResult model payload must be bytes.")
            raw = bytes(model_bytes)
            load_fn = _LIB.FLC_FitManyModelLoadFromBuffer
            load_fn.argtypes = [ctypes.c_char_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_void_p)]
            load_fn.restype = ctypes.c_int
            handle = ctypes.c_void_p()
            try:
                _safe_call(load_fn(raw, ctypes.c_int64(len(raw)), ctypes.byref(handle)))
                info_fn = _LIB.FLC_FitManyModelGetInfo
                info_fn.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_int32),
                ]
                info_fn.restype = ctypes.c_int
                native_models = ctypes.c_int32(0)
                native_features = ctypes.c_int32(0)
                _safe_call(info_fn(handle, ctypes.byref(native_models), ctypes.byref(native_features), None))
                state_models = state.get("_n_models")
                state_features = state.get("_n_features")
                if state_models is not None and int(state_models) != int(native_models.value):
                    raise ValueError(
                        f"Serialized FitManyResult _n_models ({state_models}) does not match native model ({native_models.value})."
                    )
                if state_features is not None and int(state_features) != int(native_features.value):
                    raise ValueError(
                        f"Serialized FitManyResult _n_features ({state_features}) does not match native model ({native_features.value})."
                    )
                state["_n_models"] = int(native_models.value)
                state["_n_features"] = int(native_features.value)
                new_handle = handle
                new_box = _FitManyHandleBox(new_handle, state["_n_models"], state["_n_features"])
            except BaseException:
                if new_box is None and handle.value:
                    _free_fit_many_raw_handle(int(handle.value))
                raise

        # Release any previously held native handle only after the replacement loaded cleanly.
        with _STATE_SWAP_LOCK:
            old_box = self.__dict__.get("_handle_box")
            state["_model_handle"] = new_handle
            state["_finalizer"] = new_box._finalizer if new_box is not None else None
            self.__dict__.update(state)
            if new_box is not None:
                _LIVE_BOXES_BY_FINALIZER[id(new_box._finalizer)] = new_box
                self.__dict__["_handle_box"] = new_box
            else:
                self.__dict__.pop("_handle_box", None)
        if old_box is not None:
            old_box.close()

    def predict(self, X: Any, *, raw_score: bool = False, num_threads: int = 0) -> np.ndarray:
        """Predict with retained models (requires ``keep_models=True``). Returns shape ``(n_rows, n_models)``."""
        err_msg = "Models were not retained; pass keep_models=True to fit_many() to call predict()."
        if not self._has_live_model_handle():
            raise ValueError(err_msg)
        arr = _to_f32_2d(X, "X")
        with self._acquire_model_handle(err_msg) as (handle, n_models, n_features):
            if arr.shape[1] != n_features:
                raise ValueError(f"Expected {n_features} features, got {arr.shape[1]}.")
            n_rows = int(arr.shape[0])
            out_tm = np.empty((n_models, n_rows), dtype=np.float64)
            _safe_call(
                _LIB.FLC_FitManyModelPredict(
                    handle,
                    arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ctypes.c_int32(n_rows),
                    ctypes.c_int32(1 if raw_score else 0),
                    ctypes.c_int32(int(num_threads)),
                    out_tm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
            )
            return out_tm.T.copy()

    def close(self) -> None:
        """Release retained native models immediately."""
        with _STATE_SWAP_LOCK:
            old_box = self.__dict__.pop("_handle_box", None)
            self._finalizer = None
            self._model_handle = None
        if old_box is not None:
            old_box.close()


def _encode_feature_masks(
    feature_masks: Optional[Union[Sequence[Sequence[int]], Tuple[np.ndarray, np.ndarray]]],
    n_models: int,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if feature_masks is None:
        return None, None
    if isinstance(feature_masks, tuple) and len(feature_masks) == 2:
        indptr = np.ascontiguousarray(feature_masks[0], dtype=np.int32).ravel()
        indices = np.ascontiguousarray(feature_masks[1], dtype=np.int32).ravel()
        if indptr.shape[0] != n_models + 1:
            raise ValueError(
                f"feature_masks indptr must have length n_models + 1 ({n_models + 1}), got {indptr.shape[0]}."
            )
        return indptr, indices
    if len(feature_masks) != n_models:
        raise ValueError(f"feature_masks must have length n_models ({n_models}), got {len(feature_masks)}.")
    indptr_list: List[int] = [0]
    idx_chunks: List[np.ndarray] = []
    for mask in feature_masks:
        m = np.asarray(mask, dtype=np.int32).ravel()
        idx_chunks.append(m)
        indptr_list.append(indptr_list[-1] + int(m.shape[0]))
    indptr = np.asarray(indptr_list, dtype=np.int32)
    indices = np.concatenate(idx_chunks) if idx_chunks else np.empty(0, dtype=np.int32)
    return np.ascontiguousarray(indptr, dtype=np.int32), np.ascontiguousarray(indices, dtype=np.int32)


def fit_many(
    X: Union[FitManyBinnedMatrix, Any],
    Y: Any,
    *,
    learner: str = "gbdt",
    tasks: Optional[Union[str, Sequence[Union[str, int]]]] = None,
    seeds: Optional[Sequence[int]] = None,
    feature_masks: Optional[Union[Sequence[Sequence[int]], Tuple[np.ndarray, np.ndarray]]] = None,
    exclude_feature: Optional[Sequence[int]] = None,
    include_shadow_features: bool = False,
    n_features_out: Optional[int] = None,
    perm_seeds: Optional[Sequence[int]] = None,
    row_weights: Optional[Any] = None,
    X_test: Optional[Any] = None,
    feature_weights: Optional[Any] = None,
    n_estimators: int = 100,
    max_depth: int = 3,
    min_child_samples: int = 2,
    learning_rate: float = 0.05,
    reg_lambda: float = 1.0,
    min_split_gain: float = 0.0,
    subsample: float = 1.0,
    bootstrap: bool = False,
    max_features: Union[str, int, float] = 1.0,
    early_stopping_window: int = 0,
    max_bin: int = 254,
    device: str = "auto",
    gpu_device_id: int = 0,
    num_threads: int = 0,
    return_oob_predictions: bool = False,
    return_train_predictions: bool = False,
    keep_models: bool = False,
    max_active_slots: int = 0,
) -> FitManyResult:
    """Fit ``T`` independent tree ensembles over one shared binned feature matrix on CPU or CUDA.

    Parameters
    ----------
    X : FitManyBinnedMatrix, ndarray, DataFrame, scipy.sparse, or AnnData
        Shared feature matrix of shape ``(n_rows, n_features)``. Pass a pre-binned
        :class:`FitManyBinnedMatrix` to reuse bins across repeated calls.
    Y : array-like of shape ``(n_rows, T)`` or ``(n_rows,)``
        Target columns (one model per column).
    learner : ``{"gbdt", "rf", "extra_trees"}``, default ``"gbdt"``
        Tree ensemble learner.
    tasks : str or sequence of ``{"regression", "binary"}`` or ints, optional
        Per-model task type (defaults to regression for every column).
    seeds : sequence of int of length ``T``, optional
        Per-model deterministic RNG seeds (model ``t`` is bit-identical regardless of batch size).
    feature_masks : sequence of index arrays or ``(indptr, indices)`` CSR tuple, optional
        Allowed feature indices per model. Indices ``>= n_features`` read virtual zero-copy
        row-permuted shadow copies of ``idx - n_features``.
    exclude_feature : sequence of int of length ``T``, optional
        Optional single real feature index excluded per model (fast path when ``feature_masks`` is None).
    include_shadow_features : bool, default False
        If True and ``feature_masks`` is None, automatically expose all ``[0, 2 * n_features)`` features
        (real + zero-copy virtual permuted shadows) to every model.
    perm_seeds : sequence of int of length ``T``, optional
        Per-model seeds controlling virtual column permutations.
    row_weights : array-like of shape ``(n_rows,)`` or ``(n_rows, T)``, optional
        Optional continuous row weights (zero weight excludes a row, e.g. missing targets or CV folds).
    X_test : array-like of shape ``(n_test, n_features)``, optional
        Optional test matrix scored on the fly without retaining all ``T`` ensembles in memory.
    max_features : ``"sqrt"``, float in ``(0, 1]``, or int ``>= 1``, default ``1.0``
        Features sampled per split node.
    early_stopping_window : int, default ``0``
        When ``> 0`` (with ``learner="gbdt"`` and ``subsample < 1`` or ``bootstrap=True``), stop each
        model independently once its mean OOB loss improvement over the last ``W`` rounds turns ``<= 0``.
    """
    learner_key = str(learner).lower()
    if learner_key not in _LEARNER_MAP:
        raise ValueError(f"Unknown learner={learner!r}; expected one of {sorted(_LEARNER_MAP)}.")
    learner_code = _LEARNER_MAP[learner_key]

    dev_key = str(device).lower()
    if dev_key not in _DEVICE_MAP:
        raise ValueError(f"Unknown device={device!r}; expected 'auto', 'cpu', 'cuda', or 'metal'.")
    device_code = _DEVICE_MAP[dev_key]

    owned_binned = not isinstance(X, FitManyBinnedMatrix)
    binned = FitManyBinnedMatrix(X, max_bin=max_bin, num_threads=num_threads) if owned_binned else X
    assert binned._handle is not None
    n_rows = binned.n_rows
    n_features = binned.n_features

    try:
        Y_arr = np.asarray(Y, dtype=np.float32)
        if Y_arr.ndim == 1:
            Y_arr = Y_arr[:, None]
        if Y_arr.ndim != 2 or Y_arr.shape[0] != n_rows:
            raise ValueError(f"Y must have shape ({n_rows}, T), got {Y_arr.shape}.")
        n_models = int(Y_arr.shape[1])
        # C++ expects model-major [T, N] for contiguous per-model access.
        y_tm = np.ascontiguousarray(Y_arr.T, dtype=np.float32)

        # Tasks
        task_arr: Optional[np.ndarray] = None
        if tasks is not None:
            if isinstance(tasks, str):
                code = _TASK_MAP[tasks.lower()]
                task_arr = np.full(n_models, code, dtype=np.int32)
            else:
                codes = [int(t) if isinstance(t, (int, np.integer)) else _TASK_MAP[str(t).lower()] for t in tasks]
                if len(codes) != n_models:
                    raise ValueError(f"tasks length ({len(codes)}) must match n_models ({n_models}).")
                task_arr = np.ascontiguousarray(codes, dtype=np.int32)

        # Seeds
        seed_arr: Optional[np.ndarray] = None
        if seeds is not None:
            seed_arr = np.ascontiguousarray(seeds, dtype=np.uint32).ravel()
            if seed_arr.shape[0] != n_models:
                raise ValueError(f"seeds length ({seed_arr.shape[0]}) must match n_models ({n_models}).")

        perm_seed_arr: Optional[np.ndarray] = None
        if perm_seeds is not None:
            perm_seed_arr = np.ascontiguousarray(perm_seeds, dtype=np.uint32).ravel()
            if perm_seed_arr.shape[0] != n_models:
                raise ValueError(f"perm_seeds length ({perm_seed_arr.shape[0]}) must match n_models ({n_models}).")

        # Feature masks / shadow features
        if include_shadow_features and feature_masks is None:
            all_idx = np.arange(2 * n_features, dtype=np.int32)
            indptr = np.arange(n_models + 1, dtype=np.int32) * (2 * n_features)
            indices = np.tile(all_idx, n_models)
            mask_indptr: Optional[np.ndarray] = np.ascontiguousarray(indptr, dtype=np.int32)
            mask_indices: Optional[np.ndarray] = np.ascontiguousarray(indices, dtype=np.int32)
            feat_out = 2 * n_features if n_features_out is None else int(n_features_out)
        else:
            mask_indptr, mask_indices = _encode_feature_masks(feature_masks, n_models)
            if n_features_out is not None:
                feat_out = int(n_features_out)
            elif mask_indices is not None and mask_indices.size > 0 and int(mask_indices.max()) >= n_features:
                feat_out = 2 * n_features
            else:
                feat_out = n_features

        excl_arr: Optional[np.ndarray] = None
        if exclude_feature is not None:
            excl_arr = np.ascontiguousarray(exclude_feature, dtype=np.int32).ravel()
            if excl_arr.shape[0] != n_models:
                raise ValueError(f"exclude_feature length ({excl_arr.shape[0]}) must match n_models ({n_models}).")

        # Row weights
        rw_mode = 0
        rw_arr: Optional[np.ndarray] = None
        if row_weights is not None:
            rw_raw = np.asarray(row_weights, dtype=np.float32)
            if rw_raw.ndim == 1:
                if rw_raw.shape[0] != n_rows:
                    raise ValueError(f"1-D row_weights length ({rw_raw.shape[0]}) must match n_rows ({n_rows}).")
                rw_mode = 1
                rw_arr = np.ascontiguousarray(rw_raw, dtype=np.float32)
            elif rw_raw.ndim == 2:
                if rw_raw.shape != (n_rows, n_models):
                    raise ValueError(f"2-D row_weights shape {rw_raw.shape} must match ({n_rows}, {n_models}).")
                rw_mode = 2
                rw_arr = np.ascontiguousarray(rw_raw.T, dtype=np.float32)
            else:
                raise ValueError(f"row_weights must be 1-D or 2-D, got shape {rw_raw.shape}.")

        # Optional test matrix
        x_test_arr: Optional[np.ndarray] = None
        n_test = 0
        if X_test is not None:
            x_test_arr = _to_f32_2d(X_test, "X_test")
            if x_test_arr.shape[1] != n_features:
                raise ValueError(f"X_test has {x_test_arr.shape[1]} features, expected {n_features}.")
            n_test = int(x_test_arr.shape[0])

        # Optional per-feature sampling weights (length feat_out)
        fw_arr: Optional[np.ndarray] = None
        if feature_weights is not None:
            fw_arr = np.ascontiguousarray(feature_weights, dtype=np.float64).ravel()
            if fw_arr.shape[0] != feat_out:
                raise ValueError(f"feature_weights length ({fw_arr.shape[0]}) must match n_features_out ({feat_out}).")

        # max_features parsing
        if isinstance(max_features, str):
            if max_features.lower() == "sqrt":
                mf_val = 0.0
            else:
                raise ValueError(f"Unknown max_features={max_features!r}; expected 'sqrt', float, or int.")
        else:
            mf_val = float(max_features)

        # Allocate streaming outputs
        imp_gain = np.empty((n_models, feat_out), dtype=np.float64)
        imp_gain_raw = np.empty((n_models, feat_out), dtype=np.float64)
        imp_split = np.empty((n_models, feat_out), dtype=np.float64)
        n_iters = np.empty(n_models, dtype=np.int32)
        oob_tm = np.empty((n_models, n_rows), dtype=np.float64) if return_oob_predictions else None
        train_tm = np.empty((n_models, n_rows), dtype=np.float64) if return_train_predictions else None
        test_tm = np.empty((n_models, n_test), dtype=np.float64) if n_test > 0 else None
        peak_gpu_mb = ctypes.c_double(0.0)
        model_handle = ctypes.c_void_p()

        if fw_arr is not None:
            _safe_call(
                _LIB.FLC_FitManyRunWeighted(
                    binned._handle,
                    ctypes.c_int32(n_models),
                    y_tm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    task_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if task_arr is not None else None,
                    seed_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if seed_arr is not None else None,
                    mask_indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if mask_indptr is not None else None,
                    mask_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if mask_indices is not None else None,
                    excl_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if excl_arr is not None else None,
                    ctypes.c_int32(feat_out),
                    perm_seed_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
                    if perm_seed_arr is not None
                    else None,
                    ctypes.c_int32(rw_mode),
                    rw_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if rw_arr is not None else None,
                    ctypes.c_int32(n_test),
                    x_test_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if x_test_arr is not None else None,
                    fw_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ctypes.c_int32(learner_code),
                    ctypes.c_int32(int(n_estimators)),
                    ctypes.c_int32(int(max_depth)),
                    ctypes.c_int32(int(min_child_samples)),
                    ctypes.c_double(float(learning_rate)),
                    ctypes.c_double(float(reg_lambda)),
                    ctypes.c_double(float(min_split_gain)),
                    ctypes.c_double(float(subsample)),
                    ctypes.c_int32(1 if bootstrap else 0),
                    ctypes.c_double(mf_val),
                    ctypes.c_int32(int(early_stopping_window)),
                    ctypes.c_int32(device_code),
                    ctypes.c_int32(int(gpu_device_id)),
                    ctypes.c_int32(int(num_threads)),
                    ctypes.c_int32(1 if keep_models else 0),
                    ctypes.c_int32(int(max_active_slots)),
                    imp_gain.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    imp_gain_raw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    imp_split.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    n_iters.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    oob_tm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if oob_tm is not None else None,
                    train_tm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if train_tm is not None else None,
                    test_tm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if test_tm is not None else None,
                    ctypes.byref(peak_gpu_mb),
                    ctypes.byref(model_handle) if keep_models else None,
                )
            )
        else:
            _safe_call(
                _LIB.FLC_FitManyRun(
                    binned._handle,
                    ctypes.c_int32(n_models),
                    y_tm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    task_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if task_arr is not None else None,
                    seed_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if seed_arr is not None else None,
                    mask_indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if mask_indptr is not None else None,
                    mask_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if mask_indices is not None else None,
                    excl_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if excl_arr is not None else None,
                    ctypes.c_int32(feat_out),
                    perm_seed_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
                    if perm_seed_arr is not None
                    else None,
                    ctypes.c_int32(rw_mode),
                    rw_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if rw_arr is not None else None,
                    ctypes.c_int32(n_test),
                    x_test_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if x_test_arr is not None else None,
                    ctypes.c_int32(learner_code),
                    ctypes.c_int32(int(n_estimators)),
                    ctypes.c_int32(int(max_depth)),
                    ctypes.c_int32(int(min_child_samples)),
                    ctypes.c_double(float(learning_rate)),
                    ctypes.c_double(float(reg_lambda)),
                    ctypes.c_double(float(min_split_gain)),
                    ctypes.c_double(float(subsample)),
                    ctypes.c_int32(1 if bootstrap else 0),
                    ctypes.c_double(mf_val),
                    ctypes.c_int32(int(early_stopping_window)),
                    ctypes.c_int32(device_code),
                    ctypes.c_int32(int(gpu_device_id)),
                    ctypes.c_int32(int(num_threads)),
                    ctypes.c_int32(1 if keep_models else 0),
                    ctypes.c_int32(int(max_active_slots)),
                    imp_gain.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    imp_gain_raw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    imp_split.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    n_iters.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    oob_tm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if oob_tm is not None else None,
                    train_tm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if train_tm is not None else None,
                    test_tm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if test_tm is not None else None,
                    ctypes.byref(peak_gpu_mb),
                    ctypes.byref(model_handle) if keep_models else None,
                )
            )

        res = FitManyResult(
            importances_gain=imp_gain,
            importances_gain_raw=imp_gain_raw,
            importances_split=imp_split,
            n_iters=n_iters,
            oob_predictions=oob_tm.T.copy() if oob_tm is not None else None,
            train_predictions=train_tm.T.copy() if train_tm is not None else None,
            test_predictions=test_tm.T.copy() if test_tm is not None else None,
            peak_gpu_mb=float(peak_gpu_mb.value),
            _model_handle=None,
            _n_models=n_models,
            _n_features=n_features,
        )
        if keep_models and model_handle.value:
            res._set_model_handle(model_handle)
        return res
    finally:
        if owned_binned:
            binned.close()
