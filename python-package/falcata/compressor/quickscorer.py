# coding: utf-8
"""QuickScorer, v-QuickScorer (AVX2), and RapidScorer compressors."""

import ctypes
from typing import Any, Callable, Optional

import numpy as np

from ..basic import _LIB, Booster, FalcataError, _safe_call
from ..compat import PANDAS_INSTALLED, pd_DataFrame
from .base import CompressedModel, CompressorStats, register_compressor

__all__ = [
    "QuickScorerModel",
    "compress_quickscorer",
    "compress_v_quickscorer",
    "compress_rapidscorer",
]

_VARIANT_MAP = {
    "quickscorer": (0, "quickscorer"),
    "v-quickscorer": (1, "v-quickscorer"),
    "v_quickscorer": (1, "v-quickscorer"),
    "rapidscorer": (2, "rapidscorer"),
}


def _to_dense_matrix(data: Any) -> np.ndarray:
    if PANDAS_INSTALLED and isinstance(data, pd_DataFrame):
        arr = data.to_numpy(copy=False)
    else:
        arr = np.asarray(data)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D input array, got shape {arr.shape}")
    if arr.dtype == np.float32:
        return np.ascontiguousarray(arr, dtype=np.float32)
    return np.ascontiguousarray(arr, dtype=np.float64)


class QuickScorerModel(CompressedModel):
    """Compiled QuickScorer / v-QuickScorer / RapidScorer model with AVX2 SIMD inference."""

    def __init__(
        self,
        handle: ctypes.c_void_p,
        stats: CompressorStats,
        *,
        variant: str,
        pre_transform: Optional[Callable[[Any], Any]] = None,
    ) -> None:
        super().__init__(method=variant, stats=stats, pre_transform=pre_transform)
        self._handle: Optional[ctypes.c_void_p] = handle
        self.variant = variant

    def __del__(self) -> None:
        h = getattr(self, "_handle", None)
        if h is not None:
            self._handle = None
            try:
                _LIB.FLC_QuickScorerFree(h)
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
        """Evaluate the threshold-sorted bitvector representation on ``data``."""
        if self._handle is None:
            raise FalcataError("QuickScorerModel handle has been freed.")
        X = _to_dense_matrix(self._prepare_input(data))
        n_rows, n_cols = X.shape
        out = np.empty(n_rows, dtype=np.float64)
        nthreads = -1 if num_threads is None else int(num_threads)
        if X.dtype == np.float32:
            _safe_call(
                _LIB.FLC_QuickScorerPredictFloat32(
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
                _LIB.FLC_QuickScorerPredictFloat64(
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


def _compress_variant(
    booster: Booster,
    *,
    variant: str = "rapidscorer",
    block_size: int = 64,
) -> QuickScorerModel:
    if booster._handle is None:
        raise FalcataError("Cannot compress an uninitialized Booster.")
    key = variant.strip().lower()
    if key not in _VARIANT_MAP:
        raise ValueError(f"Unknown QuickScorer variant {variant!r}; expected quickscorer, v-quickscorer, rapidscorer.")
    var_id, canon = _VARIANT_MAP[key]
    orig_size_bytes = len(booster.model_to_string().encode("utf-8"))

    out_handle = ctypes.c_void_p()
    stats_buf = (ctypes.c_int64 * 13)()
    compress_time = ctypes.c_double(0.0)
    _safe_call(
        _LIB.FLC_CompressQuickScorer(
            booster._handle,
            ctypes.c_int(var_id),
            ctypes.c_int(int(block_size)),
            ctypes.byref(out_handle),
            stats_buf,
            ctypes.byref(compress_time),
        )
    )

    total_splits = int(stats_buf[8])
    unique_thresholds = int(stats_buf[9])
    stats = CompressorStats(
        method=canon,
        compress_time_s=float(compress_time.value),
        original_num_trees=int(stats_buf[0]),
        original_num_nodes=int(stats_buf[1]),
        original_num_leaves=int(stats_buf[2]),
        original_size_bytes=orig_size_bytes,
        compressed_size_bytes=int(stats_buf[11]),
        extra={
            "variant": canon,
            "block_size": int(block_size),
            "original_max_depth": int(stats_buf[3]),
            "num_blocks": int(stats_buf[4]),
            "num_single_word_trees": int(stats_buf[5]),
            "num_wide_trees": int(stats_buf[6]),
            "active_features": int(stats_buf[7]),
            "total_splits": total_splits,
            "unique_thresholds": unique_thresholds,
            "threshold_dedup_ratio": float(total_splits) / float(max(unique_thresholds, 1)),
            "total_mask_updates": int(stats_buf[10]),
            "memory_bytes": int(stats_buf[11]),
            "used_avx2": bool(stats_buf[12]),
        },
    )
    return QuickScorerModel(handle=out_handle, stats=stats, variant=canon)


def compress_quickscorer(booster: Booster, *, block_size: int = 64) -> QuickScorerModel:
    """Compile a Falcata ``Booster`` into scalar QuickScorer (Lucchese et al., SIGIR 2015)."""
    return _compress_variant(booster, variant="quickscorer", block_size=block_size)


def compress_v_quickscorer(booster: Booster, *, block_size: int = 64) -> QuickScorerModel:
    """Compile a Falcata ``Booster`` into AVX2 SIMD v-QuickScorer (Lucchese et al., SIGIR 2016)."""
    return _compress_variant(booster, variant="v-quickscorer", block_size=block_size)


def compress_rapidscorer(booster: Booster, *, block_size: int = 64) -> QuickScorerModel:
    """Compile a Falcata ``Booster`` into RapidScorer with merged thresholds & epitome bitmasks (Ye et al., KDD 2018)."""
    return _compress_variant(booster, variant="rapidscorer", block_size=block_size)


register_compressor(["quickscorer", "qs"], compress_quickscorer)
register_compressor(["v-quickscorer", "v_quickscorer", "vqs"], compress_v_quickscorer)
register_compressor(["rapidscorer", "rs"], compress_rapidscorer)
