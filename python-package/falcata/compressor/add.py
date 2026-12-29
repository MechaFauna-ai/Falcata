# coding: utf-8
"""Algebraic Decision Diagrams (ADD) compressor (Gossen & Steffen, ADD-Lib)."""

import ctypes
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np

from ..basic import _LIB, Booster, FalcataError, _safe_call
from .base import (
    CompressedModel,
    CompressorStats,
    _pack_pandas_categorical_footer,
    _to_dense_host_matrix,
    _unpack_pandas_categorical_footer,
    register_compressor,
)

__all__ = [
    "AddModel",
    "compress_add",
]

_MODE_MAP = {
    "exact": 0,
    "sum": 0,
    "sign": 1,
    "majority": 1,
    "classification": 1,
}

_VAR_ORDER_MAP = {
    "frequency": 0,
    "top_down": 1,
    "top-down": 1,
    "index": 2,
}


class AddModel(CompressedModel):
    """Compiled Algebraic Decision Diagram (ADD) DAG model with native C++ inference."""

    def __init__(
        self,
        handle: ctypes.c_void_p,
        stats: CompressorStats,
        *,
        mode: str,
        pre_transform: Optional[Callable[[Any], Any]] = None,
        pandas_categorical: Optional[List[List[Any]]] = None,
    ) -> None:
        super().__init__(
            method="algebraic-decision-diagram",
            stats=stats,
            pre_transform=pre_transform,
            pandas_categorical=pandas_categorical,
        )
        self._handle: Optional[ctypes.c_void_p] = handle
        self.mode = mode

    def __del__(self) -> None:
        h = getattr(self, "_handle", None)
        if h is not None:
            self._handle = None
            try:
                _LIB.FLC_AddFree(h)
            except Exception:
                pass

    def predict(
        self,
        data: Any,
        *,
        raw_score: bool = False,
        num_threads: Optional[int] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Evaluate the reduced ADD DAG(s) on ``data``."""
        if self._handle is None:
            raise FalcataError("AddModel handle has been freed.")
        X = _to_dense_host_matrix(
            self._prepare_input(data),
            pandas_categorical=self._pandas_categorical,
            dtype_policy="f64_or_f32",
        )
        n_rows, n_cols = X.shape
        out = np.empty(n_rows, dtype=np.float64)
        nthreads = -1 if num_threads is None else int(num_threads)
        if X.dtype == np.float32:
            _safe_call(
                _LIB.FLC_AddPredictFloat32(
                    self._handle,
                    X.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ctypes.c_int64(n_rows),
                    ctypes.c_int(n_cols),
                    ctypes.c_int(1 if raw_score else 0),
                    ctypes.c_int(nthreads),
                    out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
            )
        else:
            _safe_call(
                _LIB.FLC_AddPredictFloat64(
                    self._handle,
                    X.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ctypes.c_int64(n_rows),
                    ctypes.c_int(n_cols),
                    ctypes.c_int(1 if raw_score else 0),
                    ctypes.c_int(nthreads),
                    out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
            )
        return out

    def to_bytes(self) -> bytes:
        """Serialize the compiled ADD DAG to a compact binary payload."""
        if self._handle is None:
            raise FalcataError("AddModel handle has been freed.")
        out_len = ctypes.c_int64(0)
        out_buf = ctypes.c_void_p()
        _safe_call(_LIB.FLC_AddSerializeOwned(self._handle, ctypes.byref(out_len), ctypes.byref(out_buf)))
        try:
            if out_len.value > 0 and out_buf.value is not None:
                raw = ctypes.string_at(out_buf.value, out_len.value)
            else:
                raw = b""
        finally:
            _LIB.FLC_FreeOwnedBuffer(out_buf)
        return _pack_pandas_categorical_footer(raw, self._pandas_categorical)

    def save(self, path: Union[str, Path]) -> None:
        """Persist the compiled ADD binary artifact to disk."""
        Path(path).write_bytes(self.to_bytes())

    @classmethod
    def from_bytes(cls, payload: bytes) -> "AddModel":
        """Deserialize an :class:`AddModel` from binary bytes."""
        raw, pd_cat = _unpack_pandas_categorical_footer(payload)
        out_handle = ctypes.c_void_p()
        _safe_call(_LIB.FLC_AddDeserialize(raw, ctypes.c_int64(len(raw)), ctypes.byref(out_handle)))
        stats = CompressorStats(
            method="algebraic-decision-diagram",
            compress_time_s=0.0,
            original_num_trees=0,
            original_num_nodes=0,
            original_num_leaves=0,
            original_size_bytes=len(payload),
            compressed_size_bytes=len(payload),
        )
        return cls(handle=out_handle, stats=stats, mode="exact", pandas_categorical=pd_cat)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "AddModel":
        """Load a persisted :class:`AddModel` from disk."""
        return cls.from_bytes(Path(path).read_bytes())

    def __getstate__(self) -> Dict[str, Any]:
        return {
            "payload": self.to_bytes(),
            "mode": self.mode,
            "stats": self.stats,
            "pre_transform": self._pre_transform,
        }

    def __setstate__(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, dict):
            raise TypeError(f"Expected dict state for {type(self).__name__}, got {type(state).__name__}")
        payload = state["payload"]
        mode = state["mode"]
        stats = state["stats"]
        pre_transform = state.get("pre_transform")
        if not isinstance(payload, (bytes, bytearray)):
            raise TypeError(f"Expected bytes payload for {type(self).__name__}, got {type(payload).__name__}")
        restored = type(self).from_bytes(bytes(payload))
        handle = restored._handle
        restored._handle = None
        old_handle = getattr(self, "_handle", None)
        self._handle = None
        if (
            old_handle is not None
            and old_handle.value
            and old_handle.value != (handle.value if handle is not None else None)
        ):
            try:
                _LIB.FLC_AddFree(old_handle)
            except Exception:
                pass
        restored_dict = restored.__dict__.copy()
        restored_dict["_handle"] = handle
        self.__dict__.update(restored_dict)
        self.mode = mode
        self.stats = stats
        self._pre_transform = pre_transform


def compress_add(
    booster: Booster,
    *,
    mode: str = "exact",
    var_order: str = "frequency",
    decision_threshold: float = 0.0,
    leaf_precision: float = 0.0,
    max_nodes: int = 500_000,
    eliminate_infeasible: bool = True,
) -> AddModel:
    """Aggregate a Falcata ``Booster`` into a reduced Algebraic Decision Diagram (ADD).

    Implements Gossen & Steffen's ADD-Lib aggregation: converts trees into a canonical
    global predicate order, merges isomorphic subgraphs via a unique table, eliminates
    infeasible same-feature paths (e.g. ``x <= 3`` followed by ``x > 5``), optionally
    collapses early-decided sign subtrees for binary classification, and partitions into
    lossless ADD blocks if the ensemble exceeds ``max_nodes``.

    Parameters
    ----------
    booster : Booster
        Trained single-output axis-aligned Falcata ``Booster``.
    mode : {"exact", "sign"}, default="exact"
        ``"exact"`` preserves exact raw scores / probabilities losslessly.
        ``"sign"`` collapses sub-DAGs whose binary decision sign is fixed by early trees
        (falling back to exact blocks if a single sign-ADD exceeds ``max_nodes``).
    var_order : {"frequency", "top_down", "index"}, default="frequency"
        Global feature ordering heuristic for the reduced ordered ADD.
    decision_threshold : float, default=0.0
        Raw-score boundary used when ``mode="sign"``.
    leaf_precision : float, default=0.0
        Optional terminal value rounding step (``0.0`` = exact lossless IEEE-754 double).
    max_nodes : int, default=500000
        Maximum live nodes per ADD DAG block before flushing a new lossless block.
    eliminate_infeasible : bool, default=True
        Eliminate infeasible same-feature threshold tests during DAG construction.

    Returns
    -------
    AddModel
        Compiled ADD model exposing ``.predict(...)``, ``.stats``, ``.save(...)``, and ``.to_bytes()``.
    """
    if booster._handle is None:
        raise FalcataError("Cannot compress an uninitialized Booster.")
    mode_key = mode.strip().lower()
    if mode_key not in _MODE_MAP:
        raise ValueError(f"Unknown ADD mode {mode!r}; expected 'exact' or 'sign'.")
    order_key = var_order.strip().lower()
    if order_key not in _VAR_ORDER_MAP:
        raise ValueError(f"Unknown var_order {var_order!r}; expected 'frequency', 'top_down', or 'index'.")

    orig_size_bytes = len(booster.model_to_string().encode("utf-8"))
    out_handle = ctypes.c_void_p()
    stats_buf = (ctypes.c_int64 * 15)()
    compress_time = ctypes.c_double(0.0)

    _safe_call(
        _LIB.FLC_CompressAdd(
            booster._handle,
            ctypes.c_int(_MODE_MAP[mode_key]),
            ctypes.c_int(_VAR_ORDER_MAP[order_key]),
            ctypes.c_double(float(decision_threshold)),
            ctypes.c_double(float(leaf_precision)),
            ctypes.c_int64(int(max_nodes)),
            ctypes.c_int(1 if eliminate_infeasible else 0),
            ctypes.byref(out_handle),
            stats_buf,
            ctypes.byref(compress_time),
        )
    )

    stats = CompressorStats(
        method="algebraic-decision-diagram",
        compress_time_s=float(compress_time.value),
        original_num_trees=int(stats_buf[0]),
        original_num_nodes=int(stats_buf[1]),
        original_num_leaves=int(stats_buf[2]),
        original_size_bytes=orig_size_bytes,
        compressed_size_bytes=int(stats_buf[14]),
        extra={
            "mode": mode_key,
            "var_order": order_key,
            "original_max_depth": int(stats_buf[3]),
            "num_dags": int(stats_buf[4]),
            "dag_internal_nodes": int(stats_buf[5]),
            "dag_terminal_nodes": int(stats_buf[6]),
            "dag_total_nodes": int(stats_buf[5] + stats_buf[6]),
            "dag_max_depth": int(stats_buf[7]),
            "active_features": int(stats_buf[8]),
            "total_unique_predicates": int(stats_buf[9]),
            "isomorphic_shares": int(stats_buf[10]),
            "redundant_eliminated": int(stats_buf[11]),
            "infeasible_eliminated": int(stats_buf[12]),
            "early_sign_collapses": int(stats_buf[13]),
            "memory_bytes": int(stats_buf[14]),
        },
    )
    return AddModel(
        handle=out_handle,
        stats=stats,
        mode=mode_key,
        pandas_categorical=getattr(booster, "pandas_categorical", None),
    )


register_compressor(["algebraic-decision-diagram", "add", "add-lib"], compress_add)
