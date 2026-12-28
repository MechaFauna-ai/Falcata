# coding: utf-8
"""Sparse oblique projection pool: random feature interactions for Falcata.

Axis-aligned trees cannot express y ~ f(w1*x1 + w2*x2) without staircasing.
Sparse random projections ("Sparse Projection Oblique Randomer Forests",
Tomita et al., JMLR 2020; shipped in Yggdrasil DF as SPARSE_OBLIQUE splits)
give every node the chance to split on a random linear combination of a few
features instead.

This module implements the projection pool at the DATASET level rather than
per node: K sparse projections are drawn once, computed over the raw feature
matrix (GPU via cupy when the matrix already lives there), and appended as
ordinary columns before binning. Per-tree diversity then comes from
``feature_fraction`` sampling the pool. Unlike per-node oblique splits, this
needs no new split type, no model-format change and no predictor change --
a split on a projection column is a normal threshold split in z-space -- at
the price of a fixed pool instead of fresh randomness per node. The
projection definitions must be applied at predict time; ``ObliquePool``
serializes itself next to the model for that.

Usage::

    pool = ObliquePool(num_projections=256, density=3, seed=17)
    X_aug = pool.fit_transform(X)               # X plus K z-columns
    booster = falcata.train(params, falcata.Dataset(X_aug, label=y))
    ...
    preds = booster.predict(pool.transform(X_new))
    pool.save(path); pool = ObliquePool.load(path)

Numerical design choices (documented because they differ from the papers):

- Weights are continuous uniform in [-1, 1] (YDF: "consistently gives better
  quality models than binary weights").
- Each projection draws ``density`` distinct features on average (geometric
  around it, min 2): Tomita's lambda, recommended range [1, 5].
- Features are robust-scaled before projecting (median/IQR from a row
  sample), so weights are comparable across feature scales -- YDF ships
  MIN_MAX normalization in its benchmark template for the same reason.
- NaNs are imputed with the feature median inside projections only (the
  original columns keep their NaNs); propagating NaN would make a z-column
  missing whenever ANY of its terms is, which on NaN-heavy data silences
  the pool almost entirely.
- Pandas DataFrame columns must be numerical. Nullable values such as
  ``pd.NA`` become NaN during projection calculations while the original
  feature columns preserve their values.
- Fitting on a DataFrame records the exact typed column labels and their
  order. Later DataFrame inputs must match that schema. Non-DataFrame inputs
  cannot carry a verifiable schema and therefore require the explicit
  ``check_schema=False`` opt-out at transform time.
"""

import ctypes
import json
from os import environ
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np

from .basic import (
    _C_API_DTYPE_FLOAT16,
    _C_API_DTYPE_FLOAT32,
    _C_API_DTYPE_FLOAT64,
    _C_API_DTYPE_INT8,
    _C_API_DTYPE_INT16,
    _C_API_DTYPE_INT32,
    _C_API_DTYPE_INT64,
    _C_API_DTYPE_UINT8,
    _C_API_DTYPE_UINT16,
    FalcataError,
    _decode_native_text,
    _has_metal_predictor,
)
from .compat import PANDAS_INSTALLED, pd_DataFrame
from .libpath import _LIB

try:  # optional: only needed when the caller passes CuPy device matrices
    import cupy as _cupy
except ImportError:
    _cupy = None

__all__ = ["ObliquePool"]

_NUMPY_TO_C_API_DTYPE = {
    np.dtype(np.float32): _C_API_DTYPE_FLOAT32,
    np.dtype(np.float64): _C_API_DTYPE_FLOAT64,
    np.dtype(np.int32): _C_API_DTYPE_INT32,
    np.dtype(np.int64): _C_API_DTYPE_INT64,
    np.dtype(np.int8): _C_API_DTYPE_INT8,
    np.dtype(np.int16): _C_API_DTYPE_INT16,
    np.dtype(np.uint8): _C_API_DTYPE_UINT8,
    np.dtype(np.uint16): _C_API_DTYPE_UINT16,
    np.dtype(np.float16): _C_API_DTYPE_FLOAT16,
}

_FLC_OBLIQUE_TRANSFORM: Any = None
_FLC_OBLIQUE_TRANSFORM_RANK_GAUSS: Any = None
_FLC_OBLIQUE_TRANSFORM_CUDA: Any = None
_FLC_OBLIQUE_TRANSFORM_CUDA_RANK_GAUSS: Any = None
_FLC_OBLIQUE_TRANSFORM_METAL: Any = None
_FLC_OBLIQUE_TRANSFORM_METAL_RANK_GAUSS: Any = None
_FLC_OBLIQUE_SHOULD_USE_METAL: Any = None
_FLC_OBLIQUE_POOL_FIT: Any = None
_FLC_OBLIQUE_POOL_FIT_SUPERVISED: Any = None
_FLC_OBLIQUE_POOL_FIT_RANK_GAUSS: Any = None
_FLC_OBLIQUE_POOL_FIT_FREE: Any = None
_FLC_OBLIQUE_POOL_FIT_RANK_GAUSS_FREE: Any = None
_FLC_COMPUTE_MISSING_SUMMARY: Any = None
if environ.get("FALCATA_BUILD_DOC", "False") != "True":
    _FLC_OBLIQUE_TRANSFORM = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
    )(("FLC_ObliqueTransform", _LIB))
    _FLC_OBLIQUE_TRANSFORM_RANK_GAUSS = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
    )(("FLC_ObliqueTransformRankGauss", _LIB))
    _FLC_OBLIQUE_TRANSFORM_CUDA = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    )(("FLC_ObliqueTransformCUDA", _LIB))
    _FLC_OBLIQUE_TRANSFORM_CUDA_RANK_GAUSS = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    )(("FLC_ObliqueTransformCUDARankGauss", _LIB))
    _FLC_OBLIQUE_TRANSFORM_METAL = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
    )(("FLC_ObliqueTransformMetal", _LIB))
    _FLC_OBLIQUE_TRANSFORM_METAL_RANK_GAUSS = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
    )(("FLC_ObliqueTransformMetalRankGauss", _LIB))
    try:
        _FLC_OBLIQUE_SHOULD_USE_METAL = ctypes.CFUNCTYPE(
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        )(("FLC_ObliqueShouldUseMetal", _LIB))
    except AttributeError:
        _FLC_OBLIQUE_SHOULD_USE_METAL = None
    _FLC_OBLIQUE_POOL_FIT = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_int32)),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_double)),
        ctypes.POINTER(ctypes.c_int64),
    )(("FLC_ObliquePoolFit", _LIB))
    _FLC_OBLIQUE_POOL_FIT_SUPERVISED = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_int32)),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_double)),
        ctypes.POINTER(ctypes.c_int64),
    )(("FLC_ObliquePoolFitSupervised", _LIB))
    _FLC_OBLIQUE_POOL_FIT_RANK_GAUSS = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_int32)),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_double)),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_double)),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_double)),
        ctypes.POINTER(ctypes.c_int64),
    )(("FLC_ObliquePoolFitRankGauss", _LIB))
    _FLC_OBLIQUE_POOL_FIT_FREE = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
    )(("FLC_ObliquePoolFitFree", _LIB))
    _FLC_OBLIQUE_POOL_FIT_RANK_GAUSS_FREE = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    )(("FLC_ObliquePoolFitRankGaussFree", _LIB))
    _FLC_COMPUTE_MISSING_SUMMARY = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
    )(("FLC_ComputeMissingSummary", _LIB))


def compute_missing_summary(X: np.ndarray, na_blocks: int = 4, dtype: Any = np.float32) -> np.ndarray:
    """Compute native per-row missingness counts ``[total_na, blk_0_na, ..., blk_{B-1}_na]``."""
    arr = np.asarray(X)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D array, got shape {arr.shape}")
    blocks = int(na_blocks)
    if blocks < 1 or blocks > 32:
        raise ValueError(f"na_blocks must be in [1, 32], got {blocks}")
    nrow, ncol = int(arr.shape[0]), int(arr.shape[1])
    out_dt = np.dtype(dtype)
    if out_dt not in (np.float32, np.float64):
        out_dt = np.dtype(np.float32)
    out = np.empty((nrow, 1 + blocks), dtype=out_dt)
    if nrow == 0:
        return out
    if _FLC_COMPUTE_MISSING_SUMMARY is None:
        raise RuntimeError("FLC_ComputeMissingSummary native symbol is unavailable")
    kept_ref, in_dtype_code, row_stride, col_stride = _prepare_host_input_for_c(arr, allow_float32_fallback=True)
    out_dtype_code = _NUMPY_TO_C_API_DTYPE[out_dt]
    ret = _FLC_COMPUTE_MISSING_SUMMARY(
        ctypes.c_void_p(int(kept_ref.ctypes.data)),
        in_dtype_code,
        nrow,
        ncol,
        row_stride,
        col_stride,
        blocks,
        out_dtype_code,
        ctypes.c_void_p(int(out.ctypes.data)),
        0,
    )
    del kept_ref
    if ret != 0:
        raise FalcataError(_decode_native_text(_LIB.FLC_GetLastError()))
    return out


def _normalize_rank_gauss_mode(value: Any) -> Union[str, bool]:
    """Validate and normalize a ``rank_gauss`` option to ``False``, ``True``, or ``'auto'``."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str) and value == "auto":
        return "auto"
    raise ValueError(f"rank_gauss must be False, True, or 'auto', got {value!r}")


def _validate_rank_gauss_arrays(
    num_features: int,
    rg_offsets: Any,
    rg_knots_x: Any,
    rg_knots_z: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly validate RankGauss CSR arrays before crossing any native ctypes boundary.

    Returns contiguous ``(rg_offsets_i64, rg_knots_x_f32, rg_knots_z_f32)``.
    """
    if rg_offsets is None or rg_knots_x is None or rg_knots_z is None:
        raise ValueError("incomplete RankGauss metadata: rg_offsets_, rg_knots_x_, and rg_knots_z_ must all be set")
    off = np.ascontiguousarray(rg_offsets, dtype=np.int64)
    if off.ndim != 1 or off.shape[0] != num_features + 1:
        raise ValueError(f"rg_offsets_ must be 1-D of length {num_features + 1}, got shape {off.shape}")
    if int(off[0]) != 0:
        raise ValueError(f"rg_offsets_[0] must be 0, got {int(off[0])}")
    counts = np.diff(off)
    if np.any(counts < 0):
        raise ValueError("rg_offsets_ must be non-decreasing")
    bad_cnt = (counts != 0) & ((counts < 2) | (counts > 64))
    if np.any(bad_cnt):
        raise ValueError("per-column RankGauss knot count must be 0 or in [2, 64]")
    total = int(off[-1])
    kx_f64 = np.asarray(rg_knots_x, dtype=np.float64)
    kz_f64 = np.asarray(rg_knots_z, dtype=np.float64)
    if kx_f64.ndim != 1 or kz_f64.ndim != 1 or kx_f64.shape[0] != total or kz_f64.shape[0] != total:
        raise ValueError(f"rg_knots_x_ {kx_f64.shape} and rg_knots_z_ {kz_f64.shape} must be 1-D of length {total}")
    kx_f32 = np.ascontiguousarray(kx_f64, dtype=np.float32)
    kz_f32 = np.ascontiguousarray(kz_f64, dtype=np.float32)
    if not np.all(np.isfinite(kx_f64)) or not np.all(np.isfinite(kz_f64)):
        raise ValueError("RankGauss knots must be finite")
    if not np.all(np.isfinite(kx_f32)) or not np.all(np.isfinite(kz_f32)):
        raise ValueError("RankGauss knots must be finite in float32")
    for c in range(num_features):
        lo, hi = int(off[c]), int(off[c + 1])
        if hi > lo:
            if np.any(kx_f32[lo + 1 : hi] <= kx_f32[lo : hi - 1]):
                raise ValueError(f"rg_knots_x_ must be strictly ascending in float32 for column {c}")
            if np.any(kz_f32[lo + 1 : hi] < kz_f32[lo : hi - 1]):
                raise ValueError(f"rg_knots_z_ must be non-decreasing in float32 for column {c}")
    return off, kx_f32, kz_f32


def _pack_projection_metadata(
    feature_indices: List[np.ndarray],
    weights: List[np.ndarray],
    num_projections: int,
    num_features: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if (
        len(feature_indices) != num_projections
        or len(weights) != num_projections
        or any(np.ndim(indices) != 1 for indices in feature_indices)
        or any(np.ndim(weight) != 1 for weight in weights)
        or any(len(indices) != len(weight) for indices, weight in zip(feature_indices, weights, strict=True))
    ):
        raise ValueError("projection metadata have inconsistent shapes")
    offsets = np.zeros(num_projections + 1, dtype=np.int64)
    np.cumsum([len(indices) for indices in feature_indices], out=offsets[1:])
    total_terms = int(offsets[-1])
    if total_terms == 0:
        return offsets, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64)
    raw_indices = np.concatenate(feature_indices)
    if raw_indices.dtype.kind not in "iu" or np.any(raw_indices < 0) or np.any(raw_indices >= num_features):
        raise ValueError("projection metadata contain invalid feature indices")
    if np.any(raw_indices > np.iinfo(np.int32).max):
        raise ValueError("projection metadata exceed the int32 feature index limit")
    packed_indices = np.ascontiguousarray(raw_indices, dtype=np.int32)
    packed_weights = np.ascontiguousarray(np.concatenate(weights), dtype=np.float64)
    return offsets, packed_indices, packed_weights


_PackedCacheKey = Tuple[
    List[np.ndarray],
    List[np.ndarray],
    Tuple[np.ndarray, ...],
    Tuple[np.ndarray, ...],
]


def _build_packed_projection_views(
    feature_indices: List[np.ndarray],
    weights: List[np.ndarray],
    num_projections: int,
    num_features: int,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    List[np.ndarray],
    List[np.ndarray],
    _PackedCacheKey,
]:
    offsets, packed_indices, packed_weights = _pack_projection_metadata(
        feature_indices, weights, num_projections, num_features
    )
    idx_views = [packed_indices[int(offsets[j]) : int(offsets[j + 1])] for j in range(num_projections)]
    w_views = [packed_weights[int(offsets[j]) : int(offsets[j + 1])] for j in range(num_projections)]
    cache_key: _PackedCacheKey = (idx_views, w_views, tuple(idx_views), tuple(w_views))
    return offsets, packed_indices, packed_weights, idx_views, w_views, cache_key


def _is_cuda_array(mat: Any) -> bool:
    """Return whether mat exposes a CUDA device buffer via ``__cuda_array_interface__``."""
    if _is_torch_tensor(mat):
        return bool(mat.is_cuda)
    return hasattr(mat, "__cuda_array_interface__")


def _is_cupy_array(mat: Any) -> bool:
    return _cupy is not None and type(mat).__module__.startswith("cupy")


def _is_torch_tensor(mat: Any) -> bool:
    return type(mat).__module__.startswith("torch")


def _cuda_stream_and_device(mat: Any) -> Tuple[int, int]:
    """Return (device_id, cuda_stream_ptr) for a CUDA device array."""
    if _is_cupy_array(mat):
        device_id = int(mat.device.id)
        with mat.device:
            stream_ptr = int(_cupy.cuda.get_current_stream().ptr)
        return device_id, stream_ptr
    if _is_torch_tensor(mat):
        import torch  # noqa: PLC0415

        device_id = int(mat.device.index) if mat.device.index is not None else int(torch.cuda.current_device())
        stream_ptr = int(torch.cuda.current_stream(device_id).cuda_stream)
        return device_id, stream_ptr
    cai = mat.__cuda_array_interface__
    stream = cai.get("stream")
    if stream in (None, 1):
        stream_ptr = 0
    elif stream == 2:
        stream_ptr = 2  # cudaStreamPerThread
    else:
        stream_ptr = int(stream)
    return -1, stream_ptr


def _prepare_cuda_input(mat: Any) -> Tuple[Any, int, int, int, int, int, int, int, int]:
    """Normalize a 2-D CUDA device array for native FLC_Oblique*CUDA calls.

    Returns ``(kept_ref, ptr, dtype_code, nrow, ncol, row_stride, col_stride, device_id, stream_ptr)``.
    """
    if _is_torch_tensor(mat) and getattr(mat, "requires_grad", False):
        raise ValueError("ObliquePool does not support PyTorch tensors with requires_grad=True; call .detach() first")
    cai = mat.__cuda_array_interface__
    shape = cai["shape"]
    if len(shape) != 2:
        raise ValueError(f"Expected 2-D CUDA array, got shape {shape}")
    dt = np.dtype(cai["typestr"])
    mat_in = mat
    if dt == np.bool_:
        if _is_cupy_array(mat_in):
            with mat_in.device:
                mat_in = mat_in.astype(_cupy.uint8)
        elif _is_torch_tensor(mat_in):
            import torch  # noqa: PLC0415

            mat_in = mat_in.to(torch.uint8)
        else:
            raise ValueError("Unsupported boolean CUDA array without CuPy or PyTorch cast support")
        cai = mat_in.__cuda_array_interface__
        dt = np.dtype(cai["typestr"])
    elif dt == np.uint32:
        if _is_cupy_array(mat_in):
            with mat_in.device:
                mat_in = mat_in.astype(_cupy.int64)
        else:
            raise ValueError("Unsupported uint32 CUDA array")
        cai = mat_in.__cuda_array_interface__
        dt = np.dtype(cai["typestr"])
    elif dt == np.uint64:
        if _is_cupy_array(mat_in):
            with mat_in.device:
                mat_in = mat_in.astype(_cupy.float64)
        else:
            raise ValueError("Unsupported uint64 CUDA array")
        cai = mat_in.__cuda_array_interface__
        dt = np.dtype(cai["typestr"])

    dtype_code = _NUMPY_TO_C_API_DTYPE.get(dt)
    if dtype_code is None:
        native_dt = dt.newbyteorder("=")
        dtype_code = _NUMPY_TO_C_API_DTYPE.get(native_dt)
        if dtype_code is None:
            raise ValueError(f"Unsupported CUDA array dtype: {dt}")
        if not _is_cupy_array(mat_in):
            raise ValueError(f"Byte-swapped CUDA array dtype {dt} is only supported for CuPy arrays")
        with mat_in.device:
            mat_in = _cupy.ascontiguousarray(mat_in, dtype=native_dt)
        cai = mat_in.__cuda_array_interface__
        dt = np.dtype(cai["typestr"])

    nrow, ncol = int(cai["shape"][0]), int(cai["shape"][1])
    itemsize = int(dt.itemsize)
    strides = cai.get("strides")
    if strides is None:
        row_stride, col_stride = ncol, 1
    else:
        if strides[0] % itemsize != 0 or strides[1] % itemsize != 0:
            if _is_cupy_array(mat_in):
                with mat_in.device:
                    mat_in = _cupy.ascontiguousarray(mat_in)
            elif _is_torch_tensor(mat_in):
                mat_in = mat_in.contiguous()
            else:
                raise ValueError("CUDA array strides must be multiples of itemsize")
            cai = mat_in.__cuda_array_interface__
            row_stride, col_stride = ncol, 1
        else:
            row_stride = int(strides[0]) // itemsize
            col_stride = int(strides[1]) // itemsize

    ptr = int(cai["data"][0])
    device_id, stream_ptr = _cuda_stream_and_device(mat_in)
    return mat_in, ptr, dtype_code, nrow, ncol, row_stride, col_stride, device_id, stream_ptr


def _allocate_cuda_output(template: Any, shape: Tuple[int, int], out_dtype: np.dtype) -> Tuple[Any, int]:
    """Allocate a C-contiguous CUDA output array matching ``template``'s array library and device."""
    if _is_cupy_array(template):
        with template.device:
            out = _cupy.empty(shape, dtype=out_dtype)
        return out, int(out.__cuda_array_interface__["data"][0])
    if _is_torch_tensor(template):
        import torch  # noqa: PLC0415

        t_dtype = torch.float64 if out_dtype == np.dtype(np.float64) else torch.float32
        out = torch.empty(shape, dtype=t_dtype, device=template.device)
        return out, int(out.data_ptr())
    raise TypeError(
        f"Cannot allocate CUDA output for {type(template).__name__}; pass a CuPy array or PyTorch CUDA tensor"
    )


def _cast_cuda_output(arr: Any, requested_dtype: Any) -> Any:
    """Cast a CUDA output array to a caller-requested non-float32/float64 dtype (e.g. float16)."""
    if _is_cupy_array(arr):
        with arr.device:
            return arr.astype(requested_dtype)
    if _is_torch_tensor(arr):
        import torch  # noqa: PLC0415

        if isinstance(requested_dtype, torch.dtype):
            return arr.to(requested_dtype)
        np_dt = np.dtype(requested_dtype)
        torch_map = {
            np.dtype(np.float16): torch.float16,
            np.dtype(np.float32): torch.float32,
            np.dtype(np.float64): torch.float64,
            np.dtype(np.int8): torch.int8,
            np.dtype(np.int16): torch.int16,
            np.dtype(np.int32): torch.int32,
            np.dtype(np.int64): torch.int64,
            np.dtype(np.uint8): torch.uint8,
            np.dtype(np.bool_): torch.bool,
        }
        if np_dt in torch_map:
            return arr.to(torch_map[np_dt])
        raise ValueError(f"Unsupported output dtype for PyTorch CUDA oblique transform: {requested_dtype}")
    raise ValueError(f"Unsupported output dtype for CUDA oblique transform: {requested_dtype}")


def _resolve_out_dtype_for_cuda(mat: Any, dtype: Any) -> Tuple[np.dtype, Any]:
    """Return ``(native_out_dtype, final_cast_dtype_or_None)`` for CUDA oblique transforms."""
    if dtype is None:
        in_dt = np.dtype(mat.__cuda_array_interface__["typestr"])
        return (in_dt if in_dt in (np.dtype(np.float32), np.dtype(np.float64)) else np.dtype(np.float32)), None
    if _is_torch_tensor(mat):
        import torch  # noqa: PLC0415

        if dtype is torch.float64:
            return np.dtype(np.float64), None
        if dtype is torch.float32:
            return np.dtype(np.float32), None
        if isinstance(dtype, torch.dtype):
            return np.dtype(np.float32), dtype
    req_np = np.dtype(dtype)
    if req_np in (np.dtype(np.float32), np.dtype(np.float64)):
        return req_np, None
    return np.dtype(np.float32), dtype


def _prepare_host_input_for_c(
    matrix: np.ndarray, *, allow_float32_fallback: bool = False
) -> Tuple[np.ndarray, int, int, int]:
    """Normalize a 2-D host NumPy array for native FLC_Oblique* C API calls.

    Returns ``(mat_in, in_dtype_code, row_stride, col_stride)``.
    """
    mat_in = matrix
    if mat_in.dtype == np.bool_:
        mat_in = np.asarray(mat_in, dtype=np.uint8)
    elif mat_in.dtype == np.uint32:
        mat_in = np.ascontiguousarray(mat_in, dtype=np.int64)
    elif mat_in.dtype == np.uint64:
        mat_in = np.ascontiguousarray(mat_in, dtype=np.float64)
    in_dtype_code = _NUMPY_TO_C_API_DTYPE.get(mat_in.dtype)
    if in_dtype_code is None:
        native_dt = mat_in.dtype.newbyteorder("=")
        if native_dt in _NUMPY_TO_C_API_DTYPE:
            mat_in = np.ascontiguousarray(mat_in, dtype=native_dt)
            in_dtype_code = _NUMPY_TO_C_API_DTYPE[native_dt]
        elif allow_float32_fallback:
            mat_in = np.ascontiguousarray(np.asarray(mat_in, dtype=np.float32))
            in_dtype_code = _C_API_DTYPE_FLOAT32
        else:
            raise ValueError(f"Unsupported input dtype for oblique operation: {mat_in.dtype}")
    itemsize = mat_in.itemsize
    if not mat_in.flags["ALIGNED"]:
        mat_in = np.array(mat_in, copy=True, order="C")
    elif mat_in.strides[0] % itemsize != 0 or mat_in.strides[1] % itemsize != 0:
        mat_in = np.ascontiguousarray(mat_in)
    row_stride = mat_in.strides[0] // itemsize
    col_stride = mat_in.strides[1] // itemsize
    return mat_in, in_dtype_code, row_stride, col_stride


def _is_pandas_dataframe(mat: Any) -> bool:
    """Return whether mat is a pandas DataFrame without requiring pandas."""
    return PANDAS_INSTALLED and isinstance(mat, pd_DataFrame)


def _dataframe_to_numpy(frame: Any) -> np.ndarray:
    """Convert a numerical DataFrame to NumPy, including nullable dtypes."""
    bad_columns = []
    for name, pandas_dtype in zip(frame.columns, frame.dtypes, strict=True):
        # Match Falcata's supported pandas types: bool, integer, unsigned
        # integer, and floating-point (including pandas extension dtypes).
        if getattr(pandas_dtype, "kind", None) not in {"b", "i", "u", "f"}:
            bad_columns.append(str(name))
    if bad_columns:
        raise ValueError(f"pandas DataFrame columns must be numeric; invalid columns: {', '.join(bad_columns)}")

    values = frame.to_numpy(copy=False)
    if values.dtype.kind in "biuf":
        return values
    # Nullable pandas dtypes produce an object array; convert pd.NA to NaN.
    return frame.to_numpy(dtype=np.float64, copy=False, na_value=np.nan)


def _column_schema_key(column: Any) -> Any:
    """Return a JSON-safe, type-sensitive identity for a pandas column label."""
    column_type = type(column)
    type_name = f"{column_type.__module__}.{column_type.__qualname__}"
    if isinstance(column, tuple):
        return {"type": type_name, "items": [_column_schema_key(item) for item in column]}
    if isinstance(column, np.generic):
        return {"type": type_name, "dtype": column.dtype.str, "value": repr(column.item())}
    return {"type": type_name, "value": repr(column)}


def _validate_dataframe_columns(frame: Any, num_projections: int) -> tuple[List[str], List[Any]]:
    """Validate DataFrame labels and return display names plus typed schema."""
    feature_names = [str(column) for column in frame.columns]
    if not frame.columns.is_unique or len(set(feature_names)) != len(feature_names):
        raise ValueError("pandas DataFrame columns must have unique names after conversion to strings")
    generated_names = {f"oblique_{j}" for j in range(num_projections)}
    collisions = generated_names.intersection(feature_names)
    if collisions:
        raise ValueError(f"pandas DataFrame columns conflict with generated features: {', '.join(sorted(collisions))}")
    return feature_names, [_column_schema_key(column) for column in frame.columns]


class ObliquePool:
    """A fixed pool of sparse random linear projections over numerical columns.

    Parameters
    ----------
    num_projections : int
        K, the number of z-columns appended.
    density : float or sequence of float
        Average number of features per projection (>= 2 enforced per draw). Passing a
        sequence (e.g. ``(2.0, 3.0, 5.0)``) builds a multi-scale pool by partitioning
        ``num_projections`` evenly across the specified sparsity scales.
    seed : int
        Generator seed; the pool is fully determined by (shape, params, seed).
    sample_rows : int
        Row sample used to estimate per-feature median/IQR and optional RankGauss knots.
    rank_gauss : bool or str, default=False
        Monotone piecewise-linear RankGauss quantile-normal normalization (up to 64 knots per
        column, mapped into ``[-3, +3]`` with test-time outliers clamped at each column's
        learned endpoint z-values and ``NaN`` mapped to ``0``): ``False`` (standard robust
        median/IQR), ``"auto"`` (activate on skewed, heavy-tailed, or zero-inflated spiky
        continuous columns), or ``True`` (activate on all continuous columns). Columns require
        at least 32 finite sampled values, at least 8 distinct float32 values, and at least 4
        distinct merged knots to activate RankGauss; others fall back to median/IQR.
    """

    RANK_GAUSS_FORMAT_VERSION = 3
    FORMAT_VERSION = 2
    LEGACY_FORMAT_VERSION = 1

    def __init__(
        self,
        num_projections: int = 256,
        density: Union[float, Sequence[float]] = 3.0,
        seed: int = 0,
        sample_rows: int = 100_000,
        rank_gauss: Union[str, bool] = False,
    ) -> None:
        if num_projections <= 0:
            raise ValueError("num_projections must be positive")
        rank_gauss_norm = _normalize_rank_gauss_mode(rank_gauss)
        if isinstance(density, (int, float)) and not isinstance(density, bool):
            d_val = float(density)
            if not np.isfinite(d_val) or d_val < 1.0:
                raise ValueError("density must be finite and >= 1")
            self.density: Union[float, Tuple[float, ...]] = d_val
            self._densities: Tuple[float, ...] = (d_val,)
        elif isinstance(density, Sequence) and not isinstance(density, (str, bytes)):
            if len(density) == 0:
                raise ValueError("density sequence must be non-empty")
            d_list: List[float] = []
            for d_item in density:
                if isinstance(d_item, bool) or not isinstance(d_item, (int, float)):
                    raise ValueError(f"density entries must be numeric, got {d_item!r}")
                d_f = float(d_item)
                if not np.isfinite(d_f) or d_f < 1.0:
                    raise ValueError("density entries must be finite and >= 1")
                d_list.append(d_f)
            self.density = d_list[0] if len(d_list) == 1 else tuple(d_list)
            self._densities = tuple(d_list)
        else:
            raise ValueError("density must be a number >= 1 or a non-empty sequence of numbers >= 1")
        if sample_rows <= 0:
            raise ValueError("sample_rows must be positive")
        self.num_projections = int(num_projections)
        self.seed = int(seed)
        self.sample_rows = int(sample_rows)
        self.rank_gauss: Union[str, bool] = rank_gauss_norm
        # set by fit(): parallel lists, one entry per projection
        self.feature_idx_: Optional[List[np.ndarray]] = None
        self.weights_: Optional[List[np.ndarray]] = None
        self.center_: Optional[np.ndarray] = None  # per-feature median
        self.scale_: Optional[np.ndarray] = None  # per-feature robust scale
        self.rg_offsets_: Optional[np.ndarray] = None  # [num_features + 1] int64 when RankGauss active
        self.rg_knots_x_: Optional[np.ndarray] = None  # [total_rg_knots] float64
        self.rg_knots_z_: Optional[np.ndarray] = None  # [total_rg_knots] float64
        self.num_features_: Optional[int] = None
        self.feature_names_: Optional[List[str]] = None
        self.feature_schema_: Optional[List[Any]] = None
        # packed contiguous backing arrays for zero-copy C++ transform dispatch
        self._packed_offsets_: Optional[np.ndarray] = None
        self._packed_indices_: Optional[np.ndarray] = None
        self._packed_weights_: Optional[np.ndarray] = None
        self._packed_cache_key_: Optional[_PackedCacheKey] = None

    @property
    def has_rank_gauss_(self) -> bool:
        """Whether this fitted pool carries RankGauss piecewise-linear knot tables."""
        return (self.rg_offsets_ is not None or self.rg_knots_x_ is not None or self.rg_knots_z_ is not None) and not (
            self.rg_offsets_ is not None
            and self.rg_knots_x_ is not None
            and self.rg_knots_z_ is not None
            and len(self.rg_knots_x_) == 0
            and int(np.asarray(self.rg_offsets_).ravel()[-1]) == 0
        )

    def __getstate__(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_packed_")}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self.__dict__.setdefault("rank_gauss", False)
        self.__dict__.setdefault("rg_offsets_", None)
        self.__dict__.setdefault("rg_knots_x_", None)
        self.__dict__.setdefault("rg_knots_z_", None)
        self.rank_gauss = _normalize_rank_gauss_mode(self.rank_gauss)
        self._packed_offsets_ = None
        self._packed_indices_ = None
        self._packed_weights_ = None
        self._packed_cache_key_ = None
        if self.feature_idx_ is not None and self.weights_ is not None and self.num_features_ is not None:
            try:
                (
                    self._packed_offsets_,
                    self._packed_indices_,
                    self._packed_weights_,
                    self.feature_idx_,
                    self.weights_,
                    self._packed_cache_key_,
                ) = _build_packed_projection_views(
                    self.feature_idx_, self.weights_, self.num_projections, int(self.num_features_)
                )
            except ValueError:
                # Leave malformed state uncached so transform() reports the validation error.
                pass

    # ---- fitting ----

    def fit(
        self,
        X: Any,
        y: Optional[Any] = None,
        *,
        supervised_fraction: float = 0.0,
        ridge_lambda: float = 10.0,
    ) -> "ObliquePool":
        """Draw the pool for a raw numerical feature matrix (rows x features).

        Uses the native C++ (and CUDA sample-gather for device arrays) ``FLC_ObliquePoolFit`` /
        ``FLC_ObliquePoolFitSupervised`` engine so host and CUDA matrices with identical values
        produce bit-identical pools. When ``y`` is provided with ``supervised_fraction > 0``,
        that fraction of projections uses regularized Ridge hyperplanes on sparse feature subsets.
        Pandas column names are retained as the fitted feature schema.
        """
        is_dataframe = _is_pandas_dataframe(X)
        matrix = _dataframe_to_numpy(X) if is_dataframe else X
        is_cuda = _is_cuda_array(matrix)
        if not is_cuda and not isinstance(matrix, np.ndarray):
            matrix = np.asarray(matrix)
        if len(matrix.shape) != 2:
            raise ValueError(f"Expected 2-D feature matrix, got shape {matrix.shape}")
        n, p = int(matrix.shape[0]), int(matrix.shape[1])
        if p < 2:
            raise ValueError("need at least 2 features to form projections")

        y_arr: Optional[np.ndarray] = None
        use_sup = y is not None and float(supervised_fraction) > 0.0
        if use_sup:
            y_arr = np.ascontiguousarray(y, dtype=np.float64).ravel()
            if y_arr.shape[0] != n:
                raise ValueError(f"y length ({y_arr.shape[0]}) must match X rows ({n})")
            if _FLC_OBLIQUE_POOL_FIT_SUPERVISED is None:
                raise RuntimeError("FLC_ObliquePoolFitSupervised native symbol is unavailable")

        feature_names = None
        feature_schema = None
        if is_dataframe:
            feature_names, feature_schema = _validate_dataframe_columns(X, self.num_projections)

        if _FLC_OBLIQUE_POOL_FIT is None or _FLC_OBLIQUE_POOL_FIT_FREE is None:
            raise RuntimeError("FLC_ObliquePoolFit native symbol is unavailable")

        if is_cuda:
            (
                kept_ref,
                data_ptr,
                in_dtype_code,
                n,
                p,
                row_stride,
                col_stride,
                device_id,
                stream_ptr,
            ) = _prepare_cuda_input(matrix)
            is_device_data = 1
        else:
            kept_ref, in_dtype_code, row_stride, col_stride = _prepare_host_input_for_c(
                matrix, allow_float32_fallback=True
            )
            data_ptr = int(kept_ref.ctypes.data)
            is_device_data = 0
            device_id = -1
            stream_ptr = 0

        center = np.empty(p, dtype=np.float64)
        scale = np.empty(p, dtype=np.float64)
        rg_mode = 2 if self.rank_gauss is True else (1 if self.rank_gauss == "auto" else 0)
        rg_offsets_fit: Optional[np.ndarray] = None
        rg_knots_x_fit: Optional[np.ndarray] = None
        rg_knots_z_fit: Optional[np.ndarray] = None

        densities = getattr(
            self,
            "_densities",
            (float(self.density),) if isinstance(self.density, (int, float)) else tuple(self.density),
        )
        n_scales = len(densities)
        base_k = self.num_projections // n_scales
        rem_k = self.num_projections % n_scales
        scale_chunks = [(densities[s], base_k + (1 if s < rem_k else 0), s) for s in range(n_scales)]
        scale_chunks = [c for c in scale_chunks if c[1] > 0]

        offset_parts: List[np.ndarray] = [np.zeros(1, dtype=np.int64)]
        idx_parts: List[np.ndarray] = []
        w_parts: List[np.ndarray] = []
        running_terms = 0

        try:
            for chunk_density, chunk_k, scale_idx in scale_chunks:
                chunk_offsets = np.empty(chunk_k + 1, dtype=np.int64)
                out_cols_ptr = ctypes.POINTER(ctypes.c_int32)()
                out_weights_ptr = ctypes.POINTER(ctypes.c_double)()
                out_total_terms = ctypes.c_int64(0)
                chunk_center = center if scale_idx == 0 else np.empty(p, dtype=np.float64)
                chunk_scale = scale if scale_idx == 0 else np.empty(p, dtype=np.float64)
                chunk_seed = (self.seed + scale_idx * 1_000_003) & 0xFFFFFFFFFFFFFFFF
                chunk_rg_off = np.empty(p + 1, dtype=np.int64) if rg_mode > 0 else None
                out_rg_x_ptr = ctypes.POINTER(ctypes.c_double)()
                out_rg_z_ptr = ctypes.POINTER(ctypes.c_double)()
                out_total_rg = ctypes.c_int64(0)
                try:
                    if rg_mode > 0:
                        if _FLC_OBLIQUE_POOL_FIT_RANK_GAUSS is None or _FLC_OBLIQUE_POOL_FIT_RANK_GAUSS_FREE is None:
                            raise RuntimeError("FLC_ObliquePoolFitRankGauss native symbol is unavailable")
                        assert chunk_rg_off is not None
                        ret = _FLC_OBLIQUE_POOL_FIT_RANK_GAUSS(
                            ctypes.c_void_p(data_ptr),
                            in_dtype_code,
                            n,
                            p,
                            row_stride,
                            col_stride,
                            is_device_data,
                            device_id,
                            ctypes.c_void_p(stream_ptr),
                            ctypes.c_void_p(int(y_arr.ctypes.data))
                            if (use_sup and y_arr is not None)
                            else ctypes.c_void_p(0),
                            chunk_k,
                            float(chunk_density),
                            float(supervised_fraction) if use_sup else 0.0,
                            float(ridge_lambda),
                            int(rg_mode),
                            ctypes.c_uint64(self.seed & 0xFFFFFFFFFFFFFFFF),
                            ctypes.c_uint64(chunk_seed),
                            self.sample_rows,
                            0,
                            chunk_center.ctypes.data,
                            chunk_scale.ctypes.data,
                            chunk_offsets.ctypes.data,
                            ctypes.byref(out_cols_ptr),
                            ctypes.byref(out_weights_ptr),
                            ctypes.byref(out_total_terms),
                            chunk_rg_off.ctypes.data,
                            ctypes.byref(out_rg_x_ptr),
                            ctypes.byref(out_rg_z_ptr),
                            ctypes.byref(out_total_rg),
                        )
                    elif use_sup and y_arr is not None:
                        assert _FLC_OBLIQUE_POOL_FIT_SUPERVISED is not None
                        ret = _FLC_OBLIQUE_POOL_FIT_SUPERVISED(
                            ctypes.c_void_p(data_ptr),
                            in_dtype_code,
                            n,
                            p,
                            row_stride,
                            col_stride,
                            is_device_data,
                            device_id,
                            ctypes.c_void_p(stream_ptr),
                            ctypes.c_void_p(int(y_arr.ctypes.data)),
                            chunk_k,
                            float(chunk_density),
                            float(supervised_fraction),
                            float(ridge_lambda),
                            ctypes.c_uint64(chunk_seed),
                            self.sample_rows,
                            0,
                            chunk_center.ctypes.data,
                            chunk_scale.ctypes.data,
                            chunk_offsets.ctypes.data,
                            ctypes.byref(out_cols_ptr),
                            ctypes.byref(out_weights_ptr),
                            ctypes.byref(out_total_terms),
                        )
                    else:
                        ret = _FLC_OBLIQUE_POOL_FIT(
                            ctypes.c_void_p(data_ptr),
                            in_dtype_code,
                            n,
                            p,
                            row_stride,
                            col_stride,
                            is_device_data,
                            device_id,
                            ctypes.c_void_p(stream_ptr),
                            chunk_k,
                            float(chunk_density),
                            ctypes.c_uint64(chunk_seed),
                            self.sample_rows,
                            0,
                            chunk_center.ctypes.data,
                            chunk_scale.ctypes.data,
                            chunk_offsets.ctypes.data,
                            ctypes.byref(out_cols_ptr),
                            ctypes.byref(out_weights_ptr),
                            ctypes.byref(out_total_terms),
                        )
                    if ret != 0:
                        msg = _decode_native_text(_LIB.FLC_GetLastError())
                        raise FalcataError(msg)
                    chunk_terms = int(out_total_terms.value)
                    if chunk_terms > 0:
                        idx_parts.append(np.ctypeslib.as_array(out_cols_ptr, shape=(chunk_terms,)).copy())
                        w_parts.append(np.ctypeslib.as_array(out_weights_ptr, shape=(chunk_terms,)).copy())
                    if rg_mode > 0 and scale_idx == 0:
                        tot_rg = int(out_total_rg.value)
                        if tot_rg > 0:
                            assert chunk_rg_off is not None
                            rg_offsets_fit = chunk_rg_off.copy()
                            rg_knots_x_fit = np.ctypeslib.as_array(out_rg_x_ptr, shape=(tot_rg,)).copy()
                            rg_knots_z_fit = np.ctypeslib.as_array(out_rg_z_ptr, shape=(tot_rg,)).copy()
                    offset_parts.append(chunk_offsets[1:] + running_terms)
                    running_terms += chunk_terms
                finally:
                    if out_cols_ptr or out_weights_ptr:
                        _FLC_OBLIQUE_POOL_FIT_FREE(out_cols_ptr, out_weights_ptr)
                    if out_rg_x_ptr or out_rg_z_ptr:
                        assert _FLC_OBLIQUE_POOL_FIT_RANK_GAUSS_FREE is not None
                        _FLC_OBLIQUE_POOL_FIT_RANK_GAUSS_FREE(out_rg_x_ptr, out_rg_z_ptr)
        finally:
            del kept_ref

        packed_offsets = np.concatenate(offset_parts)
        if idx_parts:
            packed_indices = np.concatenate(idx_parts)
            packed_weights = np.concatenate(w_parts)
        else:
            packed_indices = np.empty(0, dtype=np.int32)
            packed_weights = np.empty(0, dtype=np.float64)

        idx_views = [
            packed_indices[int(packed_offsets[j]) : int(packed_offsets[j + 1])] for j in range(self.num_projections)
        ]
        w_views = [
            packed_weights[int(packed_offsets[j]) : int(packed_offsets[j + 1])] for j in range(self.num_projections)
        ]
        cache_key: _PackedCacheKey = (idx_views, w_views, tuple(idx_views), tuple(w_views))

        # Commit the fitted state only after every validation and calculation
        # succeeds, so a rejected refit leaves the previous pool usable.
        self.num_features_ = int(p)
        self.feature_names_ = feature_names
        self.feature_schema_ = feature_schema
        self.center_ = center
        self.scale_ = scale
        self.rg_offsets_ = rg_offsets_fit
        self.rg_knots_x_ = rg_knots_x_fit
        self.rg_knots_z_ = rg_knots_z_fit
        self.feature_idx_ = idx_views
        self.weights_ = w_views
        self._packed_offsets_ = packed_offsets
        self._packed_indices_ = packed_indices
        self._packed_weights_ = packed_weights
        self._packed_cache_key_ = cache_key
        return self

    def _get_cpu_packed_metadata(
        self, num_features: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        assert self.feature_idx_ is not None
        assert self.weights_ is not None
        assert self.center_ is not None
        assert self.scale_ is not None
        if self.center_.shape != (num_features,) or self.scale_.shape != (num_features,):
            raise ValueError("projection metadata have inconsistent shapes")
        key = getattr(self, "_packed_cache_key_", None)
        packed_offsets = getattr(self, "_packed_offsets_", None)
        packed_indices = getattr(self, "_packed_indices_", None)
        packed_weights = getattr(self, "_packed_weights_", None)
        if (
            key is not None
            and packed_offsets is not None
            and packed_indices is not None
            and packed_weights is not None
            and self.feature_idx_ is key[0]
            and self.weights_ is key[1]
            and len(self.feature_idx_) == self.num_projections
            and len(self.weights_) == self.num_projections
            and len(key[2]) == self.num_projections
            and len(key[3]) == self.num_projections
            and all(a is b for a, b in zip(self.feature_idx_, key[2], strict=True))
            and all(a is b for a, b in zip(self.weights_, key[3], strict=True))
        ):
            offsets = packed_offsets
            indices = packed_indices
            weights_f32 = np.ascontiguousarray(packed_weights, dtype=np.float32)
        else:
            offsets, indices, packed_w = _pack_projection_metadata(
                self.feature_idx_, self.weights_, self.num_projections, num_features
            )
            weights_f32 = np.ascontiguousarray(packed_w, dtype=np.float32)
        center_f32 = np.ascontiguousarray(self.center_, dtype=np.float32)
        scale_f32 = np.ascontiguousarray(self.scale_, dtype=np.float32)
        return offsets, indices, weights_f32, center_f32, scale_f32

    def _transform_cpu_native(
        self,
        matrix: np.ndarray,
        out_dtype: np.dtype,
        *,
        copy_orig: int = 1,
        use_metal: bool = False,
        auto_metal: bool = False,
    ) -> Optional[np.ndarray]:
        if matrix.ndim != 2:
            return None
        if out_dtype == np.dtype(np.float32):
            out_dtype_code = _C_API_DTYPE_FLOAT32
        elif out_dtype == np.dtype(np.float64):
            out_dtype_code = _C_API_DTYPE_FLOAT64
        else:
            return None
        if matrix.dtype.kind not in "biuf":
            return None

        mat_in = matrix
        if mat_in.dtype == np.bool_:
            mat_in = np.asarray(mat_in, dtype=np.uint8)
        elif mat_in.dtype == np.uint32:
            mat_in = np.ascontiguousarray(mat_in, dtype=np.int64)
        in_dtype_code = _NUMPY_TO_C_API_DTYPE.get(mat_in.dtype)
        if in_dtype_code is None:
            native_dt = mat_in.dtype.newbyteorder("=")
            if native_dt in _NUMPY_TO_C_API_DTYPE:
                mat_in = np.ascontiguousarray(mat_in, dtype=native_dt)
                in_dtype_code = _NUMPY_TO_C_API_DTYPE[native_dt]
            else:
                return None

        itemsize = mat_in.itemsize
        if not mat_in.flags["ALIGNED"]:
            mat_in = np.array(mat_in, copy=True, order="C")
        elif mat_in.strides[0] % itemsize != 0 or mat_in.strides[1] % itemsize != 0:
            mat_in = np.ascontiguousarray(mat_in)
        row_stride = mat_in.strides[0] // itemsize
        col_stride = mat_in.strides[1] // itemsize

        n, p = mat_in.shape
        offsets, indices, weights_f32, center_f32, scale_f32 = self._get_cpu_packed_metadata(p)
        resolved_metal = use_metal
        if auto_metal and not use_metal and _FLC_OBLIQUE_SHOULD_USE_METAL is not None:
            flag = ctypes.c_int(0)
            total_terms = int(offsets[-1]) if offsets.size > 0 else 0
            ret_q = _FLC_OBLIQUE_SHOULD_USE_METAL(
                n,
                p,
                total_terms,
                int(bool(self.has_rank_gauss_)),
                in_dtype_code,
                out_dtype_code,
                int(bool(mat_in.flags["C_CONTIGUOUS"])),
                ctypes.byref(flag),
            )
            if ret_q == 0 and flag.value != 0:
                resolved_metal = True
        fn_plain = _FLC_OBLIQUE_TRANSFORM_METAL if resolved_metal else _FLC_OBLIQUE_TRANSFORM
        fn_rg = _FLC_OBLIQUE_TRANSFORM_METAL_RANK_GAUSS if resolved_metal else _FLC_OBLIQUE_TRANSFORM_RANK_GAUSS
        if fn_plain is None:
            return None
        out_cols = (p if copy_orig else 0) + self.num_projections
        augmented = np.empty((n, out_cols), dtype=out_dtype)
        if self.has_rank_gauss_:
            assert fn_rg is not None
            rg_off, rg_x_f32, rg_z_f32 = _validate_rank_gauss_arrays(
                p, self.rg_offsets_, self.rg_knots_x_, self.rg_knots_z_
            )
            ret = fn_rg(
                mat_in.ctypes.data,
                in_dtype_code,
                n,
                p,
                row_stride,
                col_stride,
                self.num_projections,
                offsets.ctypes.data,
                indices.ctypes.data,
                weights_f32.ctypes.data,
                center_f32.ctypes.data,
                scale_f32.ctypes.data,
                rg_off.ctypes.data,
                rg_x_f32.ctypes.data,
                rg_z_f32.ctypes.data,
                copy_orig,
                out_dtype_code,
                augmented.ctypes.data,
                0,
            )
        else:
            ret = fn_plain(
                mat_in.ctypes.data,
                in_dtype_code,
                n,
                p,
                row_stride,
                col_stride,
                self.num_projections,
                offsets.ctypes.data,
                indices.ctypes.data,
                weights_f32.ctypes.data,
                center_f32.ctypes.data,
                scale_f32.ctypes.data,
                copy_orig,
                out_dtype_code,
                augmented.ctypes.data,
                0,
            )
        if ret != 0:
            msg = _decode_native_text(_LIB.FLC_GetLastError())
            if "projection metadata" in msg:
                raise ValueError(msg)
            raise FalcataError(msg)
        return augmented

    def _transform_cuda_native(self, matrix: Any, out_dtype: np.dtype, *, copy_orig: int = 1) -> Any:
        if _FLC_OBLIQUE_TRANSFORM_CUDA is None:
            raise RuntimeError("FLC_ObliqueTransformCUDA native symbol is unavailable")
        if out_dtype == np.dtype(np.float32):
            out_dtype_code = _C_API_DTYPE_FLOAT32
        elif out_dtype == np.dtype(np.float64):
            out_dtype_code = _C_API_DTYPE_FLOAT64
        else:
            raise ValueError(f"Unsupported output dtype for CUDA oblique transform: {out_dtype}")

        (
            kept_ref,
            data_ptr,
            in_dtype_code,
            n,
            p,
            row_stride,
            col_stride,
            device_id,
            stream_ptr,
        ) = _prepare_cuda_input(matrix)

        offsets, indices, weights_f32, center_f32, scale_f32 = self._get_cpu_packed_metadata(p)
        out_cols = (p if copy_orig else 0) + self.num_projections
        out_arr, out_ptr = _allocate_cuda_output(matrix, (n, out_cols), out_dtype)

        if self.has_rank_gauss_:
            assert _FLC_OBLIQUE_TRANSFORM_CUDA_RANK_GAUSS is not None
            rg_off, rg_x_f32, rg_z_f32 = _validate_rank_gauss_arrays(
                p, self.rg_offsets_, self.rg_knots_x_, self.rg_knots_z_
            )
            ret = _FLC_OBLIQUE_TRANSFORM_CUDA_RANK_GAUSS(
                ctypes.c_void_p(data_ptr),
                in_dtype_code,
                n,
                p,
                row_stride,
                col_stride,
                self.num_projections,
                offsets.ctypes.data,
                indices.ctypes.data,
                weights_f32.ctypes.data,
                center_f32.ctypes.data,
                scale_f32.ctypes.data,
                rg_off.ctypes.data,
                rg_x_f32.ctypes.data,
                rg_z_f32.ctypes.data,
                copy_orig,
                out_dtype_code,
                ctypes.c_void_p(out_ptr),
                device_id,
                ctypes.c_void_p(stream_ptr),
            )
        else:
            ret = _FLC_OBLIQUE_TRANSFORM_CUDA(
                ctypes.c_void_p(data_ptr),
                in_dtype_code,
                n,
                p,
                row_stride,
                col_stride,
                self.num_projections,
                offsets.ctypes.data,
                indices.ctypes.data,
                weights_f32.ctypes.data,
                center_f32.ctypes.data,
                scale_f32.ctypes.data,
                copy_orig,
                out_dtype_code,
                ctypes.c_void_p(out_ptr),
                device_id,
                ctypes.c_void_p(stream_ptr),
            )
        del kept_ref
        if ret != 0:
            msg = _decode_native_text(_LIB.FLC_GetLastError())
            if "projection metadata" in msg:
                raise ValueError(msg)
            raise FalcataError(msg)
        return out_arr

    # ---- applying ----

    def transform(self, X: Any, dtype: Any = None, *, check_schema: bool = True, device: str = "cpu") -> Any:
        """Return X with the K projection columns appended (same device).

        A pandas input produces a DataFrame with its index and column names
        preserved as strings. If the pool was fitted on a DataFrame,
        transform-time DataFrame columns must match the fitted typed labels in
        the same order. Array inputs cannot prove their column order and are
        rejected unless ``check_schema=False`` explicitly opts out.

        ``device`` may be ``'cpu'`` (default), ``'metal'`` (Apple Silicon Metal GPU),
        ``'cuda'``, or ``'auto'`` (CUDA for device arrays, Metal on Apple Silicon, else CPU).
        """
        if self.feature_idx_ is None or self.weights_ is None:
            raise RuntimeError("pool is not fitted; call fit() or load()")
        if not isinstance(device, str):
            raise TypeError(f"device must be a string, got {type(device).__name__}")
        dev_key = device.strip().lower()
        if dev_key == "gpu":
            dev_key = "cuda"
        if dev_key not in ("cpu", "cuda", "metal", "auto"):
            raise ValueError(f"Unknown device={device!r}; expected 'cpu', 'cuda', 'metal', or 'auto'")
        assert self.center_ is not None
        assert self.scale_ is not None
        if X.shape[1] != self.num_features_:
            raise ValueError(f"matrix has {X.shape[1]} features, pool was fitted on {self.num_features_}")
        is_dataframe = _is_pandas_dataframe(X)
        feature_names = None
        feature_schema = None
        if is_dataframe:
            feature_names, feature_schema = _validate_dataframe_columns(X, self.num_projections)
        if self.feature_schema_ is not None and check_schema:
            if not is_dataframe:
                raise ValueError(
                    "pool was fitted on a pandas DataFrame; transform input must be a DataFrame to verify its "
                    "column schema, or pass check_schema=False to opt out"
                )
            if feature_schema != self.feature_schema_:
                raise ValueError("pandas DataFrame columns must match the fitted columns in the same order")
        matrix = _dataframe_to_numpy(X) if is_dataframe else X
        if _is_cuda_array(matrix):
            native_out_dtype, cast_dtype = _resolve_out_dtype_for_cuda(matrix, dtype)
            if cast_dtype is None:
                return self._transform_cuda_native(matrix, native_out_dtype, copy_orig=1)
            # Explicit non-float32/float64 output dtype (e.g. float16, int64):
            # compute projections natively on device (copy_orig=0) and cast original columns directly
            # so wide integer values (e.g. int64 > 2^24) do not lose precision via float32.
            z_dev = self._transform_cuda_native(matrix, np.dtype(np.float32), copy_orig=0)
            orig_cast = _cast_cuda_output(matrix, cast_dtype)
            z_cast = _cast_cuda_output(z_dev, cast_dtype)
            if _is_cupy_array(matrix):
                cupy_dev: Any = matrix.device
                with cupy_dev:
                    return _cupy.concatenate([orig_cast, z_cast], axis=1)
            if _is_torch_tensor(matrix):
                import torch  # noqa: PLC0415

                return torch.cat([orig_cast, z_cast], dim=1)
            raise TypeError(f"Unsupported CUDA array type for explicit cast concatenation: {type(matrix).__name__}")

        if dev_key == "cuda":
            raise ValueError(
                "ObliquePool.transform(device='cuda') requires a CUDA device array "
                "(e.g., CuPy array or CUDA PyTorch tensor); got a host array."
            )
        if not isinstance(matrix, np.ndarray):
            matrix = np.asarray(matrix)
        n = matrix.shape[0]
        if dtype is not None:
            out_dtype = np.dtype(dtype)
        elif matrix.dtype in (np.float32, np.float64):
            out_dtype = matrix.dtype
        else:
            out_dtype = np.dtype(np.float32)
        use_metal = dev_key == "metal"
        auto_metal = dev_key == "auto" and _has_metal_predictor()
        augmented: Any = self._transform_cpu_native(matrix, out_dtype, use_metal=use_metal, auto_metal=auto_metal)
        if augmented is None:
            # Explicit non-float32/float64 output dtype (e.g. float16, int) or exotic input dtype:
            # compute projections via the native engine in float32 (copy_orig=0) so RankGauss and
            # median/IQR match CPU/CUDA/Metal bit-for-bit, then cast and concatenate with original columns.
            mat_native = matrix if matrix.dtype.kind in "biuf" else np.ascontiguousarray(matrix, dtype=np.float32)
            z_native = self._transform_cpu_native(
                mat_native, np.dtype(np.float32), copy_orig=0, use_metal=use_metal, auto_metal=auto_metal
            )
            if z_native is None:
                z_native = self._transform_cpu_native(
                    np.ascontiguousarray(matrix, dtype=np.float32),
                    np.dtype(np.float32),
                    copy_orig=0,
                    use_metal=use_metal,
                    auto_metal=auto_metal,
                )
            if z_native is not None:
                augmented = np.concatenate([np.asarray(matrix, dtype=out_dtype), z_native.astype(out_dtype)], axis=1)
            else:
                if self.has_rank_gauss_:
                    raise RuntimeError("Native RankGauss transform is unavailable for fallback evaluation")
                Z = np.empty((n, self.num_projections), dtype=np.float32)
                center = np.asarray(self.center_, dtype=np.float32)
                scale = np.asarray(self.scale_, dtype=np.float32)
                for j, (idx_h, w_h) in enumerate(zip(self.feature_idx_, self.weights_, strict=True)):
                    cols = np.asarray(matrix[:, idx_h], dtype=np.float32)
                    cols = np.where(np.isnan(cols), center[idx_h], cols)
                    cols = (cols - center[idx_h]) / scale[idx_h]
                    Z[:, j] = cols @ np.asarray(w_h, dtype=np.float32)
                augmented = np.concatenate([np.asarray(matrix, dtype=out_dtype), Z.astype(out_dtype)], axis=1)
        if is_dataframe:
            assert feature_names is not None
            columns = feature_names + [f"oblique_{j}" for j in range(self.num_projections)]
            return pd_DataFrame(augmented, index=X.index, columns=columns)
        return augmented

    def fit_transform(
        self,
        X: Any,
        dtype: Any = None,
        *,
        y: Optional[Any] = None,
        supervised_fraction: float = 0.0,
        ridge_lambda: float = 10.0,
        device: str = "cpu",
    ) -> Any:
        """Fit the pool on X and return X with the K z-columns appended."""
        return self.fit(X, y=y, supervised_fraction=supervised_fraction, ridge_lambda=ridge_lambda).transform(
            X, dtype=dtype, device=device
        )

    def feature_names(self, base_names: Optional[List[str]] = None) -> List[str]:
        """Names for the augmented matrix: originals then oblique_<j>."""
        if self.num_features_ is None:
            raise RuntimeError("pool is not fitted; call fit() or load()")
        if base_names is None:
            base_names = self.feature_names_ or [f"Column_{i}" for i in range(self.num_features_)]
        return [str(name) for name in base_names] + [f"oblique_{j}" for j in range(self.num_projections)]

    # ---- persistence (sidecar next to the model file) ----

    def save(self, path: Any) -> None:
        """Write the pool definition as JSON (sidecar next to the model)."""
        if self.feature_idx_ is None or self.weights_ is None:
            raise RuntimeError("pool is not fitted; call fit() or load()")
        assert self.center_ is not None
        assert self.scale_ is not None
        has_schema = self.feature_names_ is not None
        if has_schema and self.feature_schema_ is None:
            raise RuntimeError("fitted DataFrame schema is incomplete")
        uses_rg_format = self.has_rank_gauss_ or (self.rank_gauss is not False)
        if uses_rg_format:
            format_version = self.RANK_GAUSS_FORMAT_VERSION
        elif has_schema:
            format_version = self.FORMAT_VERSION
        else:
            format_version = self.LEGACY_FORMAT_VERSION
        blob: dict[str, Any] = {
            "format_version": format_version,
            "num_projections": self.num_projections,
            "density": list(self.density) if isinstance(self.density, tuple) else self.density,
            "seed": self.seed,
            "num_features": self.num_features_,
            "center": self.center_.tolist(),
            "scale": self.scale_.tolist(),
            "projections": [
                {"features": idx.tolist(), "weights": w.tolist()}
                for idx, w in zip(self.feature_idx_, self.weights_, strict=True)
            ],
        }
        if self.feature_names_ is not None:
            blob["feature_names"] = self.feature_names_
            blob["feature_schema"] = self.feature_schema_
        if uses_rg_format:
            if self.has_rank_gauss_:
                assert self.num_features_ is not None
                rg_off, _, _ = _validate_rank_gauss_arrays(
                    int(self.num_features_), self.rg_offsets_, self.rg_knots_x_, self.rg_knots_z_
                )
                assert self.rg_knots_x_ is not None
                assert self.rg_knots_z_ is not None
                blob["rank_gauss"] = {
                    "mode": self.rank_gauss,
                    "offsets": rg_off.tolist(),
                    "knots_x": np.asarray(self.rg_knots_x_, dtype=np.float64).tolist(),
                    "knots_z": np.asarray(self.rg_knots_z_, dtype=np.float64).tolist(),
                }
            else:
                blob["rank_gauss"] = {"mode": self.rank_gauss}
        Path(path).write_text(json.dumps(blob))

    @classmethod
    def load(cls, path: Any) -> "ObliquePool":
        """Read a pool previously written by save()."""
        blob = json.loads(Path(path).read_text())
        format_version = blob["format_version"]
        if format_version not in {cls.LEGACY_FORMAT_VERSION, cls.FORMAT_VERSION, cls.RANK_GAUSS_FORMAT_VERSION}:
            raise ValueError(f"unsupported oblique pool format {blob['format_version']}")
        rg_blob = blob.get("rank_gauss")
        if format_version == cls.RANK_GAUSS_FORMAT_VERSION:
            if not isinstance(rg_blob, dict) or "mode" not in rg_blob:
                raise ValueError("invalid rank_gauss metadata in v3 oblique pool")
            rg_mode = _normalize_rank_gauss_mode(rg_blob["mode"])
        elif rg_blob is not None:
            raise ValueError("unexpected rank_gauss metadata in legacy v1/v2 oblique pool")
        else:
            rg_mode = False
        pool = cls(
            num_projections=blob["num_projections"],
            density=blob["density"],
            seed=blob["seed"],
            rank_gauss=rg_mode,
        )
        pool.num_features_ = int(blob["num_features"])
        feature_names = blob.get("feature_names")
        if feature_names is not None:
            if (
                not isinstance(feature_names, list)
                or len(feature_names) != pool.num_features_
                or not all(isinstance(name, str) for name in feature_names)
            ):
                raise ValueError("invalid feature_names in oblique pool")
            pool.feature_names_ = feature_names
        feature_schema = blob.get("feature_schema")
        if format_version == cls.FORMAT_VERSION or (
            format_version == cls.RANK_GAUSS_FORMAT_VERSION and feature_names is not None
        ):
            if (
                feature_names is None
                or not isinstance(feature_schema, list)
                or len(feature_schema) != pool.num_features_
                or not all(isinstance(column, dict) for column in feature_schema)
            ):
                raise ValueError("invalid feature_schema in oblique pool")
            pool.feature_schema_ = feature_schema
        elif feature_names is not None:
            # Compatibility with sidecars written by the pre-merge PR branch.
            pool.feature_schema_ = [_column_schema_key(name) for name in feature_names]
        pool.center_ = np.asarray(blob["center"], dtype=np.float64)
        pool.scale_ = np.asarray(blob["scale"], dtype=np.float64)
        if isinstance(rg_blob, dict) and any(k in rg_blob for k in ("offsets", "knots_x", "knots_z")):
            if not all(k in rg_blob for k in ("offsets", "knots_x", "knots_z")):
                raise ValueError("incomplete rank_gauss knot arrays in v3 oblique pool")
            rg_off_arr = np.asarray(rg_blob["offsets"], dtype=np.int64)
            rg_x_arr = np.asarray(rg_blob["knots_x"], dtype=np.float64)
            rg_z_arr = np.asarray(rg_blob["knots_z"], dtype=np.float64)
            _validate_rank_gauss_arrays(pool.num_features_, rg_off_arr, rg_x_arr, rg_z_arr)
            if len(rg_x_arr) > 0:
                pool.rg_offsets_ = rg_off_arr
                pool.rg_knots_x_ = rg_x_arr
                pool.rg_knots_z_ = rg_z_arr
        feature_idx = [np.asarray(p["features"], dtype=np.int32) for p in blob["projections"]]
        weights = [np.asarray(p["weights"], dtype=np.float64) for p in blob["projections"]]
        assert pool.num_features_ is not None
        (
            pool._packed_offsets_,
            pool._packed_indices_,
            pool._packed_weights_,
            pool.feature_idx_,
            pool.weights_,
            pool._packed_cache_key_,
        ) = _build_packed_projection_views(feature_idx, weights, pool.num_projections, int(pool.num_features_))
        return pool
