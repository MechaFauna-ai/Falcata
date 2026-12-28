# coding: utf-8
"""Thin Python wrapper for native C++/CUDA/Metal TabM-mini Periodic-Embedding BatchEnsemble MLP."""

import ctypes
import operator
import threading
from os import environ
from typing import Any, Optional

import numpy as np

from .basic import FalcataError, _safe_call
from .ensemble import _validate_time_limit_sec
from .libpath import _LIB
from .rff_kernel import RFFKernelModel

__all__ = ["NeuralTabularModel"]

_FLC_NT_FIT_CV: Any = None
_FLC_NT_FIT_CV_EX2: Any = None
_FLC_NT_PREDICT_EX: Any = None
_FLC_NT_PREDICT_EX2: Any = None
_FLC_NT_GET_INFO: Any = None
_FLC_NT_TO_BYTES: Any = None
_FLC_NT_FROM_BYTES: Any = None
_FLC_NT_FREE: Any = None

if environ.get("FALCATA_BUILD_DOC", "False") != "True":
    _FLC_NT_FIT_CV = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # X_num
        ctypes.c_int64,  # n_rows
        ctypes.c_int32,  # n_num
        ctypes.c_void_p,  # X_cat
        ctypes.c_int32,  # n_cat
        ctypes.c_void_p,  # y
        ctypes.c_void_p,  # fold_ids
        ctypes.c_int32,  # task
        ctypes.c_int32,  # num_classes
        ctypes.c_int32,  # k_members
        ctypes.c_int32,  # hidden_dim
        ctypes.c_int32,  # max_epochs
        ctypes.c_int32,  # patience
        ctypes.c_float,  # learning_rate
        ctypes.c_float,  # weight_decay
        ctypes.c_float,  # dropout
        ctypes.c_uint64,  # seed
        ctypes.c_int32,  # use_cuda
        ctypes.c_int32,  # num_threads
        ctypes.c_double,  # time_limit_sec
        ctypes.c_void_p,  # out_oof
        ctypes.POINTER(ctypes.c_double),  # out_cv_loss
        ctypes.POINTER(ctypes.c_void_p),  # out_handle
        ctypes.POINTER(ctypes.c_int),  # out_time_limit_reached
    )(("FLC_NeuralTabularFitCVEx", _LIB))
    _FLC_NT_FIT_CV_EX2 = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # X_num
        ctypes.c_int64,  # n_rows
        ctypes.c_int32,  # n_num
        ctypes.c_void_p,  # X_cat
        ctypes.c_int32,  # n_cat
        ctypes.c_void_p,  # y
        ctypes.c_void_p,  # fold_ids
        ctypes.c_int32,  # task
        ctypes.c_int32,  # num_classes
        ctypes.c_int32,  # k_members
        ctypes.c_int32,  # hidden_dim
        ctypes.c_int32,  # max_epochs
        ctypes.c_int32,  # patience
        ctypes.c_float,  # learning_rate
        ctypes.c_float,  # weight_decay
        ctypes.c_float,  # dropout
        ctypes.c_uint64,  # seed
        ctypes.c_int32,  # device_mode
        ctypes.c_int32,  # num_threads
        ctypes.c_double,  # time_limit_sec
        ctypes.c_void_p,  # out_oof
        ctypes.POINTER(ctypes.c_double),  # out_cv_loss
        ctypes.POINTER(ctypes.c_void_p),  # out_handle
        ctypes.POINTER(ctypes.c_int),  # out_time_limit_reached
    )(("FLC_NeuralTabularFitCVEx2", _LIB))
    _FLC_NT_PREDICT_EX = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # handle
        ctypes.c_void_p,  # X_num
        ctypes.c_int64,  # n_rows
        ctypes.c_int32,  # n_num
        ctypes.c_void_p,  # X_cat
        ctypes.c_int32,  # n_cat
        ctypes.c_int32,  # use_cuda
        ctypes.c_int32,  # num_threads
        ctypes.c_int64,  # out_preds_len
        ctypes.c_void_p,  # out_preds
    )(("FLC_NeuralTabularPredictEx", _LIB))
    _FLC_NT_PREDICT_EX2 = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # handle
        ctypes.c_void_p,  # X_num
        ctypes.c_int64,  # n_rows
        ctypes.c_int32,  # n_num
        ctypes.c_void_p,  # X_cat
        ctypes.c_int32,  # n_cat
        ctypes.c_int32,  # device_mode
        ctypes.c_int32,  # num_threads
        ctypes.c_int64,  # out_preds_len
        ctypes.c_void_p,  # out_preds
    )(("FLC_NeuralTabularPredictEx2", _LIB))
    _FLC_NT_GET_INFO = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # handle
        ctypes.POINTER(ctypes.c_int32),  # out_task
        ctypes.POINTER(ctypes.c_int32),  # out_num_classes
        ctypes.POINTER(ctypes.c_int32),  # out_n_num
        ctypes.POINTER(ctypes.c_int32),  # out_n_cat
        ctypes.POINTER(ctypes.c_int32),  # out_k_members
        ctypes.POINTER(ctypes.c_int32),  # out_hidden_dim
        ctypes.POINTER(ctypes.c_int32),  # out_n_folds
        ctypes.POINTER(ctypes.c_double),  # out_cv_loss
    )(("FLC_NeuralTabularGetInfo", _LIB))
    _FLC_NT_TO_BYTES = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # handle
        ctypes.c_int64,  # buffer_len
        ctypes.POINTER(ctypes.c_int64),  # out_len
        ctypes.c_void_p,  # out_buf
    )(("FLC_NeuralTabularToBytes", _LIB))
    _FLC_NT_FROM_BYTES = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # data
        ctypes.c_int64,  # len
        ctypes.POINTER(ctypes.c_void_p),  # out_handle
    )(("FLC_NeuralTabularFromBytes", _LIB))
    _FLC_NT_FREE = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
    )(("FLC_NeuralTabularFree", _LIB))


_TASK_CODE_TO_STR = {0: "regression", 1: "binary", 2: "multiclass"}


def _nt_device_dispatch(device_type: str) -> tuple[bool, int]:
    """Return ``(use_ex2, mode_code)`` preserving legacy CUDA fallback while routing Metal/auto via Ex2."""
    if device_type in ("cuda", "gpu"):
        return False, 1
    if device_type == "metal":
        return True, 2
    if device_type == "auto":
        return True, -1
    if device_type == "cpu":
        return False, 0
    raise ValueError(f"device_type must be 'cuda', 'gpu', 'metal', 'auto', or 'cpu', got {device_type!r}")


def _validate_cat_codes_int32(X_cat: Any) -> np.ndarray:
    """Validate 2-D integral categorical code matrix without silent truncation or int32 wraparound."""
    arr = np.asarray(X_cat)
    if arr.ndim != 2:
        raise ValueError(f"X_cat must be 2-D, got shape {arr.shape}")
    if arr.size == 0:
        return np.ascontiguousarray(arr, dtype=np.int32)
    if np.issubdtype(arr.dtype, np.bool_):
        raise ValueError("X_cat must contain integer category codes, not booleans")
    if np.issubdtype(arr.dtype, np.integer):
        iinfo = np.iinfo(np.int32)
        lo = int(np.min(arr))
        hi = int(np.max(arr))
        if lo < iinfo.min or hi > iinfo.max:
            raise ValueError(f"X_cat values [{lo}, {hi}] overflow int32 range")
        return np.ascontiguousarray(arr, dtype=np.int32)
    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)):
            raise ValueError("X_cat contains non-finite values; use negative integers (e.g. -1) for missing codes")
        if not np.all(np.floor(arr) == arr):
            raise ValueError("X_cat must contain integral category codes, not fractional floats")
        iinfo = np.iinfo(np.int32)
        lo_f = float(np.min(arr))
        hi_f = float(np.max(arr))
        if lo_f < float(iinfo.min) or hi_f > float(iinfo.max):
            raise ValueError(f"X_cat values [{lo_f}, {hi_f}] overflow int32 range")
        return np.ascontiguousarray(arr, dtype=np.int32)
    raise ValueError(f"X_cat must have an integer dtype, got {arr.dtype}")


def _query_handle_info(handle: ctypes.c_void_p) -> tuple[str, int, int, int, int, int, float]:
    out_task = ctypes.c_int32(0)
    out_nc = ctypes.c_int32(1)
    out_n_num = ctypes.c_int32(0)
    out_n_cat = ctypes.c_int32(0)
    out_k = ctypes.c_int32(1)
    out_h = ctypes.c_int32(16)
    out_folds = ctypes.c_int32(0)
    out_cv = ctypes.c_double(0.0)
    _safe_call(
        _FLC_NT_GET_INFO(
            handle,
            ctypes.byref(out_task),
            ctypes.byref(out_nc),
            ctypes.byref(out_n_num),
            ctypes.byref(out_n_cat),
            ctypes.byref(out_k),
            ctypes.byref(out_h),
            ctypes.byref(out_folds),
            ctypes.byref(out_cv),
        )
    )
    task_str = _TASK_CODE_TO_STR.get(int(out_task.value))
    if task_str is None:
        raise FalcataError(f"Invalid native task code {out_task.value}")
    return (
        task_str,
        int(out_nc.value),
        int(out_n_num.value),
        int(out_n_cat.value),
        int(out_k.value),
        int(out_h.value),
        float(out_cv.value),
    )


def _sigmoid_stable(z: np.ndarray) -> np.ndarray:
    z_arr = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z_arr, dtype=np.float64)
    pos = z_arr >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-z_arr[pos]))
    ez = np.exp(z_arr[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _softmax_stable(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z_shift = z - np.max(z, axis=1, keepdims=True)
    ez = np.exp(z_shift)
    return ez / np.sum(ez, axis=1, keepdims=True)


class NeuralTabularModel:
    """Native C++/CUDA TabM-mini Periodic-Embedding + Categorical-Embedding BatchEnsemble MLP.

    Trains ``K`` parallel rank-1 BatchEnsemble sub-networks (sharing hidden weights with independent
    output heads and per-member losses, zero PyTorch/cuBLAS dependencies) across CV folds with
    per-fold leak-free 64-knot RankGauss numeric preprocessing, learnable periodic sinusoidal
    embeddings (PLR), learned categorical embeddings, RMSNorm + SiLU + residual skip connections,
    AdamW with warmup + cosine LR decay, and early stopping on held-out CV fold loss.
    """

    def __init__(
        self,
        *,
        task: str = "regression",
        num_class: int = 1,
        k_members: int = 8,
        hidden_dim: int = 0,
        max_epochs: int = 120,
        patience: int = 16,
        learning_rate: float = 2e-3,
        weight_decay: float = 1e-3,
        dropout: float = 0.10,
        device_type: str = "cuda",
        seed: int = 42,
        num_threads: int = 0,
        time_limit: Optional[float] = None,
    ) -> None:
        if task not in ("regression", "binary", "multiclass"):
            raise ValueError(f"NeuralTabularModel task must be 'regression', 'binary', or 'multiclass', got {task!r}")
        if isinstance(num_class, (bool, np.bool_)):
            raise ValueError(f"num_class must be an int, got {num_class!r}")
        nc_i = operator.index(num_class)
        if task == "multiclass":
            if not 2 <= nc_i <= 64:
                raise ValueError(f"num_class must lie in [2, 64] for multiclass, got {nc_i}")
        else:
            nc_i = 1
        if isinstance(k_members, (bool, np.bool_)):
            raise ValueError(f"k_members must be an int in [1, 16], got {k_members!r}")
        k_i = operator.index(k_members)
        if not 1 <= k_i <= 16:
            raise ValueError(f"k_members must lie in [1, 16], got {k_i}")
        if isinstance(hidden_dim, (bool, np.bool_)):
            raise ValueError(f"hidden_dim must be 0 (auto) or in [16, 512], got {hidden_dim!r}")
        h_i = operator.index(hidden_dim)
        if h_i != 0 and not 16 <= h_i <= 512:
            raise ValueError(f"hidden_dim must be 0 (auto) or in [16, 512], got {h_i}")
        if isinstance(max_epochs, (bool, np.bool_)):
            raise ValueError(f"max_epochs must be an int in [1, 1000], got {max_epochs!r}")
        ep_i = operator.index(max_epochs)
        if not 1 <= ep_i <= 1000:
            raise ValueError(f"max_epochs must lie in [1, 1000], got {ep_i}")
        if isinstance(patience, (bool, np.bool_)):
            raise ValueError(f"patience must be an int in [1, 500], got {patience!r}")
        pat_i = operator.index(patience)
        if not 1 <= pat_i <= 500:
            raise ValueError(f"patience must lie in [1, 500], got {pat_i}")
        lr_f = float(learning_rate)
        wd_f = float(weight_decay)
        dp_f = float(dropout)
        if not np.isfinite(lr_f) or lr_f <= 0.0:
            raise ValueError(f"learning_rate must be finite and > 0, got {learning_rate!r}")
        if not np.isfinite(wd_f) or wd_f < 0.0:
            raise ValueError(f"weight_decay must be finite and >= 0, got {weight_decay!r}")
        if not np.isfinite(dp_f) or not (0.0 <= dp_f <= 0.5):
            raise ValueError(f"dropout must lie in [0.0, 0.5], got {dropout!r}")
        if device_type not in ("cuda", "gpu", "metal", "auto", "cpu"):
            raise ValueError(f"device_type must be 'cuda', 'gpu', 'metal', 'auto', or 'cpu', got {device_type!r}")
        tl_f = _validate_time_limit_sec(time_limit)
        self.time_limit: Optional[float] = tl_f if time_limit is not None else None

        self.task: str = task
        self.num_class: int = nc_i
        self.k_members: int = k_i
        self.hidden_dim: int = h_i
        self.max_epochs: int = ep_i
        self.patience: int = pat_i
        self.learning_rate: float = lr_f
        self.weight_decay: float = wd_f
        self.dropout: float = dp_f
        self.device_type: str = device_type
        self.seed: int = int(seed)
        self.num_threads: int = int(num_threads)

        self._lock: threading.RLock = threading.RLock()
        self._handle: Optional[ctypes.c_void_p] = None
        self._fitted_task_: Optional[str] = None
        self._fitted_num_class_: int = 1
        self._fitted_n_num_: int = 0
        self._fitted_n_cat_: int = 0
        self.n_num_: int = 0
        self.n_cat_: int = 0
        self.oof_: Optional[np.ndarray] = None
        self.cv_loss_: float = float("inf")
        self.time_limit_reached_: bool = False

    def _free_handle(self) -> None:
        lock = getattr(self, "_lock", None)
        if lock is not None:
            with lock:
                handle = getattr(self, "_handle", None)
                self._handle = None
                if handle is not None and _FLC_NT_FREE is not None:
                    _FLC_NT_FREE(handle)
        else:
            handle = getattr(self, "_handle", None)
            self._handle = None
            if handle is not None and _FLC_NT_FREE is not None:
                _FLC_NT_FREE(handle)

    def __del__(self) -> None:
        self._free_handle()

    def fit_cv(
        self,
        X_num: Optional[Any],
        X_cat: Optional[Any],
        y: Any,
        fold_ids: Any,
        *,
        time_limit: Optional[float] = None,
    ) -> "NeuralTabularModel":
        """Fit CV-bagged TabM BatchEnsemble MLP natively via ``FLC_NeuralTabularFitCVEx``."""
        eff_tl = getattr(self, "time_limit", None) if time_limit is None else time_limit
        tl_sec = _validate_time_limit_sec(eff_tl)
        num_arr: Optional[np.ndarray] = None
        cat_arr: Optional[np.ndarray] = None
        n_rows = 0
        n_num = 0
        n_cat = 0
        if X_num is not None:
            num_arr = np.ascontiguousarray(X_num, dtype=np.float32)
            if num_arr.ndim != 2:
                raise ValueError(f"X_num must be 2-D, got shape {num_arr.shape}")
            n_rows, n_num = num_arr.shape
        if X_cat is not None:
            cat_arr = _validate_cat_codes_int32(X_cat)
            if num_arr is not None and cat_arr.shape[0] != n_rows:
                raise ValueError(f"X_cat rows ({cat_arr.shape[0]}) != X_num rows ({n_rows})")
            n_rows, n_cat = cat_arr.shape
        if n_rows < 4 or (n_num + n_cat) < 1:
            raise ValueError(
                f"Need n_rows >= 4 and n_num + n_cat >= 1, got n_rows={n_rows}, n_num={n_num}, n_cat={n_cat}"
            )

        y_arr = np.ascontiguousarray(y, dtype=np.float64).ravel()
        if y_arr.shape[0] != n_rows:
            raise ValueError(f"y length ({y_arr.shape[0]}) != rows ({n_rows})")
        fids_arr = RFFKernelModel._validate_fold_ids_int32(fold_ids, n_rows)

        task_code = 0 if self.task == "regression" else (1 if self.task == "binary" else 2)
        c_out = self.num_class if self.task == "multiclass" else 1
        out_oof = np.empty((n_rows, c_out), dtype=np.float64) if c_out > 1 else np.empty(n_rows, dtype=np.float64)
        out_cv_loss = ctypes.c_double(0.0)
        new_handle = ctypes.c_void_p(0)
        out_tl_reached = ctypes.c_int(0)

        num_ptr = (
            ctypes.c_void_p(int(num_arr.ctypes.data)) if (num_arr is not None and n_num > 0) else ctypes.c_void_p(0)
        )
        cat_ptr = (
            ctypes.c_void_p(int(cat_arr.ctypes.data)) if (cat_arr is not None and n_cat > 0) else ctypes.c_void_p(0)
        )
        use_ex2, dev_code = _nt_device_dispatch(self.device_type)
        fit_fn = _FLC_NT_FIT_CV_EX2 if use_ex2 else _FLC_NT_FIT_CV

        # Build the new native model before touching existing fitted state (failure-atomic & thread-safe).
        _safe_call(
            fit_fn(
                num_ptr,
                ctypes.c_int64(n_rows),
                ctypes.c_int32(n_num),
                cat_ptr,
                ctypes.c_int32(n_cat),
                ctypes.c_void_p(int(y_arr.ctypes.data)),
                ctypes.c_void_p(int(fids_arr.ctypes.data)),
                ctypes.c_int32(task_code),
                ctypes.c_int32(c_out),
                ctypes.c_int32(self.k_members),
                ctypes.c_int32(self.hidden_dim),
                ctypes.c_int32(self.max_epochs),
                ctypes.c_int32(self.patience),
                ctypes.c_float(self.learning_rate),
                ctypes.c_float(self.weight_decay),
                ctypes.c_float(self.dropout),
                ctypes.c_uint64(self.seed & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_int32(dev_code),
                ctypes.c_int32(self.num_threads),
                ctypes.c_double(tl_sec),
                ctypes.c_void_p(int(out_oof.ctypes.data)),
                ctypes.byref(out_cv_loss),
                ctypes.byref(new_handle),
                ctypes.byref(out_tl_reached),
            )
        )
        fitted_handle = new_handle if new_handle.value else None
        if fitted_handle is None:
            raise FalcataError("FLC_NeuralTabularFitCV returned a null handle.")
        try:
            f_task, f_nc, f_n_num, f_n_cat, _, _, f_cv = _query_handle_info(fitted_handle)
        except Exception:
            if _FLC_NT_FREE is not None:
                _FLC_NT_FREE(fitted_handle)
            raise
        with self._lock:
            old_handle = self._handle
            self._handle = fitted_handle
            self._fitted_task_ = f_task
            self._fitted_num_class_ = f_nc
            self._fitted_n_num_ = f_n_num
            self._fitted_n_cat_ = f_n_cat
            self.n_num_ = f_n_num
            self.time_limit_reached_ = bool(out_tl_reached.value != 0)
            self.n_cat_ = f_n_cat
            self.oof_ = out_oof
            self.cv_loss_ = float(f_cv)
            if old_handle is not None and _FLC_NT_FREE is not None:
                _FLC_NT_FREE(old_handle)
        return self

    def predict(
        self,
        X_num: Optional[Any],
        X_cat: Optional[Any] = None,
        *,
        raw_score: bool = False,
        device_type: Optional[str] = None,
        num_threads: Optional[int] = None,
    ) -> np.ndarray:
        """Predict via capacity-checked native C++/CUDA ``FLC_NeuralTabularPredictEx``."""
        with self._lock:
            if self._handle is None:
                raise FalcataError("NeuralTabularModel must be fitted before calling predict().")
            # Always query/use authoritative native handle dimensions to prevent buffer overruns
            # even if mutable Python attributes (task/num_class/n_num_/n_cat_) were modified.
            f_task, c_out, f_n_num, f_n_cat, _, _, _ = _query_handle_info(self._handle)
            num_arr: Optional[np.ndarray] = None
            cat_arr: Optional[np.ndarray] = None
            n_rows = 0
            if f_n_num > 0:
                if X_num is None:
                    raise ValueError(f"Expected X_num with {f_n_num} columns, got None")
                num_arr = np.ascontiguousarray(X_num, dtype=np.float32)
                if num_arr.ndim != 2 or num_arr.shape[1] != f_n_num:
                    raise ValueError(f"Expected X_num shape (N, {f_n_num}), got {num_arr.shape}")
                n_rows = num_arr.shape[0]
            if f_n_cat > 0:
                if X_cat is None:
                    raise ValueError(f"Expected X_cat with {f_n_cat} columns, got None")
                cat_arr = _validate_cat_codes_int32(X_cat)
                if cat_arr.shape[1] != f_n_cat:
                    raise ValueError(f"Expected X_cat shape (N, {f_n_cat}), got {cat_arr.shape}")
                if num_arr is not None and cat_arr.shape[0] != n_rows:
                    raise ValueError(f"X_cat rows ({cat_arr.shape[0]}) != X_num rows ({n_rows})")
                n_rows = cat_arr.shape[0]

            eff_dev = self.device_type if device_type is None else device_type
            use_ex2, dev_code = _nt_device_dispatch(eff_dev)
            pred_fn = _FLC_NT_PREDICT_EX2 if use_ex2 else _FLC_NT_PREDICT_EX
            out = np.empty((n_rows, c_out), dtype=np.float64) if c_out > 1 else np.empty(n_rows, dtype=np.float64)
            if n_rows > 0:
                nt = self.num_threads if num_threads is None else int(num_threads)
                num_ptr = (
                    ctypes.c_void_p(int(num_arr.ctypes.data))
                    if (num_arr is not None and f_n_num > 0)
                    else ctypes.c_void_p(0)
                )
                cat_ptr = (
                    ctypes.c_void_p(int(cat_arr.ctypes.data))
                    if (cat_arr is not None and f_n_cat > 0)
                    else ctypes.c_void_p(0)
                )
                _safe_call(
                    pred_fn(
                        self._handle,
                        num_ptr,
                        ctypes.c_int64(n_rows),
                        ctypes.c_int32(f_n_num),
                        cat_ptr,
                        ctypes.c_int32(f_n_cat),
                        ctypes.c_int32(dev_code),
                        ctypes.c_int32(nt),
                        ctypes.c_int64(out.size),
                        ctypes.c_void_p(int(out.ctypes.data)),
                    )
                )
        if raw_score or f_task == "regression":
            return out
        if f_task == "binary":
            return _sigmoid_stable(out)
        return _softmax_stable(out)

    def to_bytes(self) -> bytes:
        """Serialize fitted NeuralTabularModel to a compact binary payload."""
        with self._lock:
            if self._handle is None:
                raise FalcataError("NeuralTabularModel must be fitted before serialization.")
            req = ctypes.c_int64(0)
            _safe_call(_FLC_NT_TO_BYTES(self._handle, ctypes.c_int64(0), ctypes.byref(req), ctypes.c_void_p(0)))
            nbytes = int(req.value)
            buf = (ctypes.c_uint8 * nbytes)()
            _safe_call(_FLC_NT_TO_BYTES(self._handle, ctypes.c_int64(nbytes), ctypes.byref(req), ctypes.byref(buf)))
            return bytes(buf)

    def __getstate__(self) -> dict[str, Any]:
        with self._lock:
            state = self.__dict__.copy()
            state.pop("_lock", None)
            state["_handle"] = None
            state["_serialized_bytes"] = self.to_bytes() if self._handle is not None else None
            return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        raw = state.pop("_serialized_bytes", None)
        state.pop("_lock", None)
        state.setdefault("time_limit", None)
        state.setdefault("time_limit_reached_", False)
        self.__dict__.update(state)
        self._lock = threading.RLock()
        self._handle = None
        if raw is not None:
            arr = np.frombuffer(raw, dtype=np.uint8)
            new_handle = ctypes.c_void_p(0)
            _safe_call(
                _FLC_NT_FROM_BYTES(
                    ctypes.c_void_p(int(arr.ctypes.data)),
                    ctypes.c_int64(arr.size),
                    ctypes.byref(new_handle),
                )
            )
            loaded = new_handle if new_handle.value else None
            if loaded is None:
                raise FalcataError("FLC_NeuralTabularFromBytes returned a null handle.")
            try:
                f_task, f_nc, f_n_num, f_n_cat, f_k, f_h, f_cv = _query_handle_info(loaded)
            except Exception:
                if _FLC_NT_FREE is not None:
                    _FLC_NT_FREE(loaded)
                raise
            self._handle = loaded
            self._fitted_task_ = f_task
            self._fitted_num_class_ = f_nc
            self._fitted_n_num_ = f_n_num
            self._fitted_n_cat_ = f_n_cat
            self.task = f_task
            self.num_class = f_nc
            self.n_num_ = f_n_num
            self.time_limit_reached_ = bool(state.get("time_limit_reached_", False))
            self.n_cat_ = f_n_cat
            self.k_members = f_k
            self.hidden_dim = f_h
            self.cv_loss_ = f_cv
