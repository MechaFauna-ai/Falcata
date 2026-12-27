# coding: utf-8
"""Thin Python wrapper for native C++ multi-scale Random Fourier Feature kernel models."""

import ctypes
from typing import Any, Optional, Sequence, Tuple

import numpy as np

from .basic import FalcataError, _safe_call
from .libpath import _LIB

__all__ = ["RFFKernelModel"]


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


class RFFKernelModel:
    """Native C++ multi-scale Random Fourier Feature Kernel Ridge / Kernel Logistic model.

    Maps numeric input features ``x`` through standardized linear skip connections plus
    three RBF bandwidth scales ``{0.25, 1.0, 4.0} / D_active`` via deterministic SplitMix64
    Random Fourier Features, solving CV-regularized Kernel Ridge (``task="regression"``),
    damped Newton-Cholesky Kernel Logistic Regression (``task="binary"``), or Böhning MM
    Multiclass Kernel Logistic Regression (``task="multiclass"``) natively in C++.
    """

    def __init__(
        self,
        *,
        task: str = "regression",
        num_class: int = 1,
        n_rff: int = 256,
        seed: int = 42,
        lambdas: Optional[Sequence[float]] = None,
        max_iter: Optional[int] = None,
        num_threads: int = 0,
    ) -> None:
        if task not in ("regression", "binary", "multiclass"):
            raise ValueError(f"RFFKernelModel task must be 'regression', 'binary', or 'multiclass', got {task!r}")
        if isinstance(num_class, bool) or not isinstance(num_class, (int, np.integer)):
            raise ValueError(f"num_class must be an int, got {num_class!r}")
        nc_i = int(num_class)
        if task == "multiclass":
            if not 2 <= nc_i <= 64:
                raise ValueError(f"num_class must lie in [2, 64] for multiclass, got {nc_i}")
        else:
            nc_i = 1
        if isinstance(n_rff, bool) or not isinstance(n_rff, (int, np.integer)):
            raise ValueError(f"n_rff must be an int in [8, 2048], got {n_rff!r}")
        n_rff_i = int(n_rff)
        if not 8 <= n_rff_i <= 2048:
            raise ValueError(f"n_rff must lie in [8, 2048], got {n_rff_i}")
        self.task: str = task
        self.num_class: int = nc_i
        self.n_rff: int = n_rff_i
        self.seed: int = int(seed)
        self.lambdas: Optional[Tuple[float, ...]] = tuple(float(v) for v in lambdas) if lambdas is not None else None
        self.max_iter: int = int(max_iter) if max_iter is not None else (60 if task == "multiclass" else 20)
        self.num_threads: int = int(num_threads)

        self.n_cols_: int = 0
        self.n_rff_: int = 0
        self.col_indices_: Optional[list[int]] = None
        self.mu_: Optional[np.ndarray] = None
        self.inv_sd_: Optional[np.ndarray] = None
        self.W_: Optional[np.ndarray] = None
        self.b_: Optional[np.ndarray] = None
        self.weights_: Optional[np.ndarray] = None
        self.oof_: Optional[np.ndarray] = None
        self.best_lambda_: float = 0.0
        self.cv_loss_: float = float("inf")

    @staticmethod
    def _validate_fold_ids_int32(fold_ids: Any, n_rows: int) -> np.ndarray:
        raw = np.asarray(fold_ids).ravel()
        if raw.shape[0] != n_rows:
            raise ValueError(f"fold_ids length ({raw.shape[0]}) != X rows ({n_rows})")
        if np.issubdtype(raw.dtype, np.bool_):
            raise ValueError("fold_ids must be finite integer fold labels, not bool")
        if np.issubdtype(raw.dtype, np.floating):
            if not np.all(np.isfinite(raw)) or not np.all(raw == np.floor(raw)):
                raise ValueError("fold_ids must contain finite integral values")
            raw_i64 = raw.astype(np.int64)
        elif np.issubdtype(raw.dtype, np.integer):
            raw_i64 = raw.astype(np.int64, copy=False)
        else:
            raise ValueError(f"fold_ids must have an integer dtype, got {raw.dtype}")
        if raw_i64.size > 0 and (int(raw_i64.min()) < -(1 << 31) or int(raw_i64.max()) > (1 << 31) - 1):
            _, inv = np.unique(raw_i64, return_inverse=True)
            return np.ascontiguousarray(inv, dtype=np.int32)
        return np.ascontiguousarray(raw_i64, dtype=np.int32)

    def fit_cv(
        self,
        X: Any,
        y: Any,
        fold_ids: Any,
        *,
        sample_weight: Optional[Any] = None,
    ) -> "RFFKernelModel":
        """Fit via native C++ ``FLC_RFFKernelFitCV`` and populate OOF predictions & final weights."""
        X_arr = np.ascontiguousarray(X, dtype=np.float32)
        if X_arr.ndim != 2 or X_arr.shape[0] < 2 or X_arr.shape[1] < 1:
            raise ValueError(f"X must be 2-D with shape (N>=2, D>=1), got {X_arr.shape}")
        n_rows, n_cols = X_arr.shape
        y_arr = np.ascontiguousarray(y, dtype=np.float64).ravel()
        if y_arr.shape[0] != n_rows:
            raise ValueError(f"y length ({y_arr.shape[0]}) != X rows ({n_rows})")
        fids_arr = self._validate_fold_ids_int32(fold_ids, n_rows)

        sw_ptr: Any = None
        sw_arr: Optional[np.ndarray] = None
        if sample_weight is not None:
            sw_arr = np.ascontiguousarray(sample_weight, dtype=np.float64).ravel()
            if sw_arr.shape[0] != n_rows:
                raise ValueError(f"sample_weight length ({sw_arr.shape[0]}) != X rows ({n_rows})")
            sw_ptr = sw_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        lam_ptr: Any = None
        lam_arr: Optional[np.ndarray] = None
        n_lam = 0
        if self.lambdas is not None and len(self.lambdas) > 0:
            lam_arr = np.ascontiguousarray(self.lambdas, dtype=np.float64)
            n_lam = int(lam_arr.size)
            lam_ptr = lam_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        n_rff = self.n_rff
        P = 1 + n_cols + n_rff
        out_mu = np.empty(n_cols, dtype=np.float64)
        out_inv_sd = np.empty(n_cols, dtype=np.float64)
        out_W = np.empty((n_rff, n_cols), dtype=np.float64)
        out_b = np.empty(n_rff, dtype=np.float64)
        out_best_lam = ctypes.c_double(0.0)
        out_cv_loss = ctypes.c_double(0.0)
        out_weights: np.ndarray
        out_oof: np.ndarray

        if self.task == "multiclass":
            nc = self.num_class
            out_weights = np.empty((nc, P), dtype=np.float64)
            out_oof = np.empty((n_rows, nc), dtype=np.float64)
            _safe_call(
                _LIB.FLC_RFFKernelFitCVMulticlass(
                    X_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ctypes.c_int64(n_rows),
                    ctypes.c_int32(n_cols),
                    y_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    sw_ptr,
                    fids_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    ctypes.c_int32(nc),
                    ctypes.c_int32(n_rff),
                    ctypes.c_uint64(self.seed & 0xFFFFFFFFFFFFFFFF),
                    ctypes.c_int32(n_lam),
                    lam_ptr,
                    ctypes.c_int32(self.max_iter),
                    ctypes.c_int32(self.num_threads),
                    out_mu.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    out_inv_sd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    out_W.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    out_b.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    out_weights.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    out_oof.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ctypes.byref(out_best_lam),
                    ctypes.byref(out_cv_loss),
                )
            )
        else:
            out_weights = np.empty(P, dtype=np.float64)
            out_oof = np.empty(n_rows, dtype=np.float64)
            _safe_call(
                _LIB.FLC_RFFKernelFitCV(
                    X_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ctypes.c_int64(n_rows),
                    ctypes.c_int32(n_cols),
                    y_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    sw_ptr,
                    fids_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    ctypes.c_int32(0 if self.task == "regression" else 1),
                    ctypes.c_int32(n_rff),
                    ctypes.c_uint64(self.seed & 0xFFFFFFFFFFFFFFFF),
                    ctypes.c_int32(n_lam),
                    lam_ptr,
                    ctypes.c_int32(self.max_iter),
                    ctypes.c_int32(self.num_threads),
                    out_mu.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    out_inv_sd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    out_W.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    out_b.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    out_weights.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    out_oof.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ctypes.byref(out_best_lam),
                    ctypes.byref(out_cv_loss),
                )
            )

        self.n_cols_ = n_cols
        self.n_rff_ = n_rff
        self.mu_ = out_mu
        self.inv_sd_ = out_inv_sd
        self.W_ = out_W
        self.b_ = out_b
        self.weights_ = out_weights
        self.oof_ = out_oof
        self.best_lambda_ = float(out_best_lam.value)
        self.cv_loss_ = float(out_cv_loss.value)
        return self

    def predict(self, X: Any, *, raw_score: bool = False, num_threads: Optional[int] = None) -> np.ndarray:
        """Predict via native C++ ``FLC_RFFKernelPredict``."""
        if self.mu_ is None or self.inv_sd_ is None or self.W_ is None or self.b_ is None or self.weights_ is None:
            raise FalcataError("RFFKernelModel must be fitted via fit_cv() before calling predict().")
        X_arr = np.ascontiguousarray(X, dtype=np.float32)
        if X_arr.ndim != 2:
            raise ValueError(f"X must be 2-D, got shape {X_arr.shape}")
        n_rows, n_cols = X_arr.shape
        n_rff = int(getattr(self, "n_rff_", 0) or len(self.b_))
        if n_cols != self.n_cols_:
            raise ValueError(f"X has {n_cols} columns, expected {self.n_cols_}")
        mu_arr = np.ascontiguousarray(self.mu_, dtype=np.float64)
        inv_sd_arr = np.ascontiguousarray(self.inv_sd_, dtype=np.float64)
        W_arr = np.ascontiguousarray(self.W_, dtype=np.float64)
        b_arr = np.ascontiguousarray(self.b_, dtype=np.float64)
        weights_arr = np.ascontiguousarray(self.weights_, dtype=np.float64)
        P = 1 + self.n_cols_ + n_rff
        out: np.ndarray
        if self.task == "multiclass":
            nc = int(getattr(self, "num_class", 0))
            if (
                mu_arr.shape != (self.n_cols_,)
                or inv_sd_arr.shape != (self.n_cols_,)
                or W_arr.shape != (n_rff, self.n_cols_)
                or b_arr.shape != (n_rff,)
                or weights_arr.shape != (nc, P)
            ):
                raise FalcataError("RFFKernelModel fitted buffers have inconsistent shapes.")
            out = np.empty((n_rows, nc), dtype=np.float64)
            if n_rows > 0:
                nt = self.num_threads if num_threads is None else int(num_threads)
                _safe_call(
                    _LIB.FLC_RFFKernelPredictMulticlass(
                        X_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        ctypes.c_int64(n_rows),
                        ctypes.c_int32(n_cols),
                        ctypes.c_int32(nc),
                        ctypes.c_int32(n_rff),
                        mu_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        inv_sd_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        W_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        b_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        weights_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        ctypes.c_int32(nt),
                        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    )
                )
            return out if raw_score else _softmax_stable(out)

        if (
            mu_arr.shape != (self.n_cols_,)
            or inv_sd_arr.shape != (self.n_cols_,)
            or W_arr.shape != (n_rff, self.n_cols_)
            or b_arr.shape != (n_rff,)
            or weights_arr.shape != (P,)
        ):
            raise FalcataError("RFFKernelModel fitted buffers have inconsistent shapes.")
        out = np.empty(n_rows, dtype=np.float64)
        if n_rows > 0:
            nt = self.num_threads if num_threads is None else int(num_threads)
            _safe_call(
                _LIB.FLC_RFFKernelPredict(
                    X_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ctypes.c_int64(n_rows),
                    ctypes.c_int32(n_cols),
                    ctypes.c_int32(n_rff),
                    mu_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    inv_sd_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    W_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    b_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    weights_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ctypes.c_int32(nt),
                    out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
            )
        if self.task == "binary" and not raw_score:
            return _sigmoid_stable(out)
        return out

    def to_bytes(self, *, col_indices: Optional[Sequence[int]] = None, intercept: float = 0.0) -> bytes:
        """Serialize fitted RFFKernelModel to a deterministic native C++ ``FLRF`` binary payload."""
        if self.mu_ is None or self.inv_sd_ is None or self.W_ is None or self.b_ is None or self.weights_ is None:
            raise FalcataError("RFFKernelModel must be fitted via fit_cv() before serialization.")
        task_code = 0 if self.task == "regression" else (1 if self.task == "binary" else 2)
        nc = int(self.num_class) if self.task == "multiclass" else 1
        n_cols = int(self.n_cols_)
        n_rff = int(getattr(self, "n_rff_", 0) or len(self.b_))
        mu_arr = np.ascontiguousarray(self.mu_, dtype=np.float64)
        inv_sd_arr = np.ascontiguousarray(self.inv_sd_, dtype=np.float64)
        W_arr = np.ascontiguousarray(self.W_, dtype=np.float64)
        b_arr = np.ascontiguousarray(self.b_, dtype=np.float64)
        w_arr = np.ascontiguousarray(self.weights_, dtype=np.float64)
        P = 1 + n_cols + n_rff
        expected_w_shape = (nc, P) if self.task == "multiclass" else (P,)
        if (
            n_cols < 1
            or n_rff < 1
            or mu_arr.shape != (n_cols,)
            or inv_sd_arr.shape != (n_cols,)
            or W_arr.shape != (n_rff, n_cols)
            or b_arr.shape != (n_rff,)
            or w_arr.shape != expected_w_shape
        ):
            raise FalcataError("RFFKernelModel fitted buffers have inconsistent shapes.")
        eff_col_indices = col_indices if col_indices is not None else getattr(self, "col_indices_", None)
        col_arr: Optional[np.ndarray] = None
        col_ptr: Any = None
        n_col_idx = 0
        if eff_col_indices is not None:
            col_arr = np.ascontiguousarray([int(c) for c in eff_col_indices], dtype=np.int32)
            n_col_idx = int(col_arr.size)
            if n_col_idx > 0:
                col_ptr = col_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        req = ctypes.c_int64(0)
        _safe_call(
            _LIB.FLC_RFFKernelToBytes(
                ctypes.c_int32(task_code),
                ctypes.c_int32(nc),
                ctypes.c_int32(n_cols),
                ctypes.c_int32(n_rff),
                mu_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                inv_sd_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                W_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                b_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                col_ptr,
                ctypes.c_int32(n_col_idx),
                ctypes.c_double(float(intercept)),
                ctypes.c_int64(0),
                ctypes.byref(req),
                None,
            )
        )
        nbytes = int(req.value)
        buf = (ctypes.c_uint8 * nbytes)()
        _safe_call(
            _LIB.FLC_RFFKernelToBytes(
                ctypes.c_int32(task_code),
                ctypes.c_int32(nc),
                ctypes.c_int32(n_cols),
                ctypes.c_int32(n_rff),
                mu_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                inv_sd_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                W_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                b_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                col_ptr,
                ctypes.c_int32(n_col_idx),
                ctypes.c_double(float(intercept)),
                ctypes.c_int64(nbytes),
                ctypes.byref(req),
                ctypes.byref(buf),
            )
        )
        return bytes(buf)

    @classmethod
    def from_bytes(cls, data: bytes) -> "RFFKernelModel":
        """Deserialize an ``RFFKernelModel`` from ``FLRF`` bytes produced by ``to_bytes()``."""
        arr = np.frombuffer(data, dtype=np.uint8)
        data_ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        nbytes = ctypes.c_int64(int(arr.size))
        out_task = ctypes.c_int32(0)
        out_nc = ctypes.c_int32(1)
        out_ncols = ctypes.c_int32(0)
        out_nrff = ctypes.c_int32(0)
        out_ncol_idx = ctypes.c_int32(0)
        out_int = ctypes.c_double(0.0)
        _safe_call(
            _LIB.FLC_RFFKernelFromBytesInfo(
                data_ptr,
                nbytes,
                ctypes.byref(out_task),
                ctypes.byref(out_nc),
                ctypes.byref(out_ncols),
                ctypes.byref(out_nrff),
                ctypes.byref(out_ncol_idx),
                ctypes.byref(out_int),
            )
        )
        task_map = {0: "regression", 1: "binary", 2: "multiclass"}
        task_s = task_map.get(int(out_task.value))
        if task_s is None:
            raise FalcataError(f"Invalid RFF task code {out_task.value}")
        nc = int(out_nc.value)
        n_cols = int(out_ncols.value)
        n_rff = int(out_nrff.value)
        n_col_idx = int(out_ncol_idx.value)
        P = 1 + n_cols + n_rff

        mu = np.empty(n_cols, dtype=np.float64)
        inv_sd = np.empty(n_cols, dtype=np.float64)
        W = np.empty((n_rff, n_cols), dtype=np.float64)
        b = np.empty(n_rff, dtype=np.float64)
        weights = np.empty((nc, P), dtype=np.float64) if task_s == "multiclass" else np.empty(P, dtype=np.float64)
        col_idx = np.empty(n_col_idx, dtype=np.int32) if n_col_idx > 0 else None
        col_ptr = col_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if col_idx is not None else None
        _safe_call(
            _LIB.FLC_RFFKernelFromBytes(
                data_ptr,
                nbytes,
                mu.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                inv_sd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                W.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                b.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                weights.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                col_ptr,
            )
        )
        obj = cls(task=task_s, num_class=nc, n_rff=max(8, n_rff))
        obj.n_rff = n_rff
        obj.n_cols_ = n_cols
        obj.n_rff_ = n_rff
        obj.col_indices_ = col_idx.tolist() if col_idx is not None else None
        obj.mu_ = mu
        obj.inv_sd_ = inv_sd
        obj.W_ = W
        obj.b_ = b
        obj.weights_ = weights
        if out_int.value != 0.0:
            if task_s == "multiclass":
                obj.weights_[:, 0] += float(out_int.value)
            else:
                obj.weights_[0] += float(out_int.value)
        return obj
