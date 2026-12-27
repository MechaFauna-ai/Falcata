# coding: utf-8
"""Lossless Entropy Encoding of Tree Ensembles (Painsky & Rosset, IEEE TPAMI 2019)."""

import ctypes
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np

from ..basic import _LIB, Booster, FalcataError, _safe_call
from .base import (
    CompressedModel,
    CompressorStats,
    _pack_pandas_categorical_footer,
    _unpack_pandas_categorical_footer,
    register_compressor,
)

__all__ = [
    "LosslessEncodedModel",
    "compress_lossless_encoding",
]


class LosslessEncodedModel(CompressedModel):
    """Bit-for-bit entropy-coded Falcata model (Painsky & Rosset, IEEE TPAMI).

    Stores the model in compact arithmetic-coded bytes on disk / in RAM and
    decompresses on demand (with optional caching) back to a bit-identical
    native Falcata ``Booster``.
    """

    def __init__(
        self,
        payload: bytes,
        stats: CompressorStats,
        *,
        cache_booster: bool = True,
        pre_transform: Optional[Callable[[Any], Any]] = None,
        pandas_categorical: Optional[List[List[Any]]] = None,
    ) -> None:
        super().__init__(
            method="lossless-encoding",
            stats=stats,
            pre_transform=pre_transform,
            pandas_categorical=pandas_categorical,
        )
        self._payload = payload
        self._cache_booster = cache_booster
        self._cached_booster: Optional[Booster] = None
        self.last_decompress_time_s: float = 0.0

    @property
    def payload(self) -> bytes:
        """Return the raw compressed binary payload."""
        return self._payload

    def to_bytes(self) -> bytes:
        """Return the compressed binary bytes."""
        return _pack_pandas_categorical_footer(self._payload, self._pandas_categorical)

    def to_booster(self) -> Booster:
        """Decompress the entropy-coded payload into a bit-identical Falcata ``Booster``."""
        out_handle = ctypes.c_void_p()
        dt = ctypes.c_double(0.0)
        _safe_call(
            _LIB.FLC_DecompressLosslessEncoding(
                self._payload,
                ctypes.c_int64(len(self._payload)),
                ctypes.byref(out_handle),
                ctypes.byref(dt),
            )
        )
        self.last_decompress_time_s = float(dt.value)
        bst = Booster._from_handle(out_handle)
        if self._pandas_categorical:
            bst.pandas_categorical = deepcopy(self._pandas_categorical)
        return bst

    def clear_cache(self) -> None:
        """Drop the cached decompressed Booster so only the compressed bytes stay in RAM."""
        self._cached_booster = None

    def predict(
        self,
        data: Any,
        *,
        raw_score: bool = False,
        num_threads: Optional[int] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Predict by decompressing (or reusing cached) bit-identical native ``Booster``."""
        bst = self._cached_booster
        if bst is None:
            bst = self.to_booster()
            if self._cache_booster:
                self._cached_booster = bst
        X_in = self._prepare_input(data)
        pred_kwargs: Dict[str, Any] = dict(kwargs)
        if num_threads is not None:
            pred_kwargs["num_threads"] = int(num_threads)
        return np.asarray(bst.predict(X_in, raw_score=raw_score, **pred_kwargs), dtype=np.float64)

    def save(self, path: Union[str, Path]) -> None:
        """Write the entropy-coded binary artifact directly to disk."""
        Path(path).write_bytes(self.to_bytes())

    @classmethod
    def from_bytes(cls, payload: bytes, *, cache_booster: bool = True) -> "LosslessEncodedModel":
        """Wrap raw compressed bytes as a :class:`LosslessEncodedModel`."""
        raw, pd_cat = _unpack_pandas_categorical_footer(payload)
        stats = CompressorStats(
            method="lossless-encoding",
            compress_time_s=0.0,
            original_num_trees=0,
            original_num_nodes=0,
            original_num_leaves=0,
            original_size_bytes=len(payload),
            compressed_size_bytes=len(payload),
        )
        return cls(payload=raw, stats=stats, cache_booster=cache_booster, pandas_categorical=pd_cat)

    @classmethod
    def load(cls, path: Union[str, Path], *, cache_booster: bool = True) -> "LosslessEncodedModel":
        """Load a persisted entropy-coded model file from disk."""
        return cls.from_bytes(Path(path).read_bytes(), cache_booster=cache_booster)

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["_cached_booster"] = None
        return state


def compress_lossless_encoding(
    booster: Booster,
    *,
    use_interval_narrowing: bool = True,
    use_depth_conditioning: bool = True,
    cache_booster: bool = True,
) -> LosslessEncodedModel:
    """Losslessly entropy-code a Falcata ``Booster`` (Painsky & Rosset, IEEE TPAMI 2019).

    Encodes:
      1. Tree topology via depth-conditioned binary range coding.
      2. Split features via depth-conditioned empirical range coding.
      3. Split thresholds via per-feature sorted dictionary + path-interval-narrowed
         conditional range coding.
      4. Leaf values via exact bit-for-bit unique-dictionary range coding or
         IEEE-754 sign/exponent range coding + mantissa byte-planes (automatically picking
         whichever is smaller).

    Parameters
    ----------
    booster : Booster
        Trained axis-aligned Falcata ``Booster``.
    use_interval_narrowing : bool, default=True
        Narrow feasible per-feature threshold index intervals along root-to-node paths.
    use_depth_conditioning : bool, default=True
        Condition topology and feature distributions on node depth.
    cache_booster : bool, default=True
        Cache the decompressed ``Booster`` after the first ``predict()`` call.

    Returns
    -------
    LosslessEncodedModel
        Compressed model storing only the entropy-coded bytes and detailed stream breakdown.
    """
    if booster._handle is None:
        raise FalcataError("Cannot compress an uninitialized Booster.")
    orig_size_bytes = len(booster.model_to_string().encode("utf-8"))

    out_len = ctypes.c_int64(0)
    out_buf = ctypes.c_void_p()
    stats_buf = (ctypes.c_int64 * 14)()
    compress_time = ctypes.c_double(0.0)

    _safe_call(
        _LIB.FLC_CompressLosslessEncodingOwned(
            booster._handle,
            ctypes.c_int(1 if use_interval_narrowing else 0),
            ctypes.c_int(1 if use_depth_conditioning else 0),
            ctypes.byref(out_len),
            ctypes.byref(out_buf),
            stats_buf,
            ctypes.byref(compress_time),
        )
    )
    try:
        payload = ctypes.string_at(out_buf.value, out_len.value) if (out_len.value > 0 and out_buf.value) else b""
    finally:
        _LIB.FLC_FreeOwnedBuffer(out_buf)

    packed_leaf = int(stats_buf[13])
    orig_nodes = int(stats_buf[1])
    total_bytes = int(stats_buf[11])
    stats = CompressorStats(
        method="lossless-encoding",
        compress_time_s=float(compress_time.value),
        original_num_trees=int(stats_buf[0]),
        original_num_nodes=orig_nodes,
        original_num_leaves=int(stats_buf[2]),
        original_size_bytes=orig_size_bytes,
        compressed_size_bytes=total_bytes,
        extra={
            "original_max_depth": int(stats_buf[3]),
            "meta_bytes": int(stats_buf[4]),
            "topology_bytes": int(stats_buf[5]),
            "feature_bytes": int(stats_buf[6]),
            "decision_bytes": int(stats_buf[7]),
            "threshold_dict_bytes": int(stats_buf[8]),
            "threshold_idx_bytes": int(stats_buf[9]),
            "leaf_bytes": int(stats_buf[10]),
            "unique_thresholds": int(stats_buf[12]),
            "unique_leaves": packed_leaf >> 1,
            "used_leaf_dict": bool(packed_leaf & 1),
            "bits_per_node": (8.0 * total_bytes) / float(max(orig_nodes, 1)),
            "use_interval_narrowing": use_interval_narrowing,
            "use_depth_conditioning": use_depth_conditioning,
        },
    )
    return LosslessEncodedModel(
        payload=payload,
        stats=stats,
        cache_booster=cache_booster,
        pandas_categorical=getattr(booster, "pandas_categorical", None),
    )


register_compressor(["lossless-encoding", "lossless_encoding", "entropy", "painsky-rosset"], compress_lossless_encoding)
