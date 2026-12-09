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
from functools import lru_cache
from os import environ
from pathlib import Path
from typing import Any, List, Optional, Tuple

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
)
from .compat import PANDAS_INSTALLED, pd_DataFrame
from .libpath import _LIB

try:  # optional: only needed when the caller passes device matrices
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


def _xp(mat: Any) -> Any:
    """Return numpy or cupy, matching where the matrix lives."""
    if _cupy is not None and type(mat).__module__.startswith("cupy"):
        return _cupy
    return np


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


@lru_cache(maxsize=1)
def _cupy_projection_kernel(xp: Any) -> Any:
    return xp.ElementwiseKernel(
        "raw T data, raw int32 indices, raw int64 offsets, raw float32 weights, "
        "raw float32 center, raw float32 scale, int64 projections",
        "float32 projected",
        """
        const long long row = i / projections;
        const long long projection = i % projections;
        float total = 0.0f;
        for (long long term = offsets[projection]; term < offsets[projection + 1]; ++term) {
            const int feature = indices[term];
            const long long position[2] = {row, static_cast<long long>(feature)};
            float value = static_cast<float>(data[position]);
            if (isnan(value)) value = center[feature];
            const float normalized = (value - center[feature]) / scale[feature];
            total += normalized * weights[term];
        }
        projected = total;
        """,
        "falcata_oblique_projection",
        reduce_dims=False,
    )


def _fill_cupy_projections(
    xp: Any,
    matrix: Any,
    *,
    feature_indices: List[np.ndarray],
    weights: List[np.ndarray],
    center: Any,
    scale: Any,
    output: Any,
) -> None:
    if output.size == 0:
        return
    if (
        len(feature_indices) != output.shape[1]
        or len(weights) != len(feature_indices)
        or any(np.ndim(indices) != 1 for indices in feature_indices)
        or any(np.ndim(weight) != 1 for weight in weights)
        or any(len(indices) != len(weight) for indices, weight in zip(feature_indices, weights, strict=True))
        or center.shape != (matrix.shape[1],)
        or scale.shape != (matrix.shape[1],)
    ):
        raise ValueError("projection metadata have inconsistent shapes")
    # Ragged metadata avoids padding and keeps uploads constant in the number
    # of projections. No device arrays are retained in the serialized pool.
    offsets = np.zeros(len(feature_indices) + 1, dtype=np.int64)
    np.cumsum([len(indices) for indices in feature_indices], out=offsets[1:])
    indices = np.concatenate(feature_indices)
    if indices.dtype.kind not in "iu" or np.any(indices < 0) or np.any(indices >= matrix.shape[1]):
        raise ValueError("projection metadata contain invalid feature indices")
    if np.any(indices > np.iinfo(np.int32).max):
        raise ValueError("projection metadata exceed the int32 feature index limit")
    indices = indices.astype(np.int32, copy=False)
    packed_weights = np.concatenate(weights).astype(np.float32)
    matrix = xp.asarray(matrix)
    _cupy_projection_kernel(xp)(
        matrix,
        xp.asarray(indices),
        xp.asarray(offsets),
        xp.asarray(packed_weights),
        center,
        scale,
        output.shape[1],
        output.ravel(),
    )


class ObliquePool:
    """A fixed pool of sparse random linear projections over numerical columns.

    Parameters
    ----------
    num_projections : int
        K, the number of z-columns appended.
    density : float
        Average number of features per projection (>= 2 enforced per draw).
    seed : int
        Generator seed; the pool is fully determined by (shape, params, seed).
    sample_rows : int
        Row sample used to estimate per-feature median/IQR for scaling.
    """

    FORMAT_VERSION = 2
    LEGACY_FORMAT_VERSION = 1

    def __init__(
        self,
        num_projections: int = 256,
        density: float = 3.0,
        seed: int = 0,
        sample_rows: int = 100_000,
    ) -> None:
        if num_projections <= 0:
            raise ValueError("num_projections must be positive")
        if density < 1:
            raise ValueError("density must be >= 1")
        self.num_projections = int(num_projections)
        self.density = float(density)
        self.seed = int(seed)
        self.sample_rows = int(sample_rows)
        # set by fit(): parallel lists, one entry per projection
        self.feature_idx_: Optional[List[np.ndarray]] = None
        self.weights_: Optional[List[np.ndarray]] = None
        self.center_: Optional[np.ndarray] = None  # per-feature median
        self.scale_: Optional[np.ndarray] = None  # per-feature robust scale
        self.num_features_: Optional[int] = None
        self.feature_names_: Optional[List[str]] = None
        self.feature_schema_: Optional[List[Any]] = None
        # packed contiguous backing arrays for zero-copy C++ transform dispatch
        self._packed_offsets_: Optional[np.ndarray] = None
        self._packed_indices_: Optional[np.ndarray] = None
        self._packed_weights_: Optional[np.ndarray] = None
        self._packed_cache_key_: Optional[_PackedCacheKey] = None

    def __getstate__(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_packed_")}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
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

    def fit(self, X: Any) -> "ObliquePool":
        """Draw the pool for a raw numerical feature matrix (rows x features).

        Pandas column names are retained as the fitted feature schema.
        """
        is_dataframe = _is_pandas_dataframe(X)
        matrix = _dataframe_to_numpy(X) if is_dataframe else X
        xp = _xp(matrix)
        n, p = matrix.shape
        if p < 2:
            raise ValueError("need at least 2 features to form projections")

        feature_names = None
        feature_schema = None
        if is_dataframe:
            feature_names, feature_schema = _validate_dataframe_columns(X, self.num_projections)

        rng = np.random.default_rng(self.seed)
        sample = matrix
        if n > self.sample_rows:
            take = np.sort(rng.choice(n, size=self.sample_rows, replace=False))
            sample = matrix[xp.asarray(take)] if xp is not np else matrix[take]
        sample = xp.asarray(sample, dtype=xp.float32)
        # The statistics are computed on the host: CuPy has no nanpercentile, the sample is at most sample_rows
        # rows, and the pool definition is host data regardless of device. It also makes a CuPy fit draw exactly
        # the pool a NumPy fit of the same values draws.
        if xp is not np:
            sample = sample.get()
        med = np.nanmedian(sample, axis=0)
        med = np.nan_to_num(med, nan=0.0)  # all-NaN column: center 0
        q75 = np.nanpercentile(sample, 75, axis=0)
        q25 = np.nanpercentile(sample, 25, axis=0)
        iqr = np.nan_to_num(q75 - q25, nan=0.0)
        scale = np.where(iqr > 0, iqr, 1.0)
        center = np.asarray(med, dtype=np.float64)
        scale = np.asarray(scale, dtype=np.float64)

        feature_idx = []
        weights = []
        for _ in range(self.num_projections):
            # geometric around `density`, floored at 2 (1-feature projections
            # are just rescaled originals and waste a slot)
            k = max(2, int(rng.geometric(1.0 / self.density)))
            k = min(k, p)
            idx = rng.choice(p, size=k, replace=False)
            w = rng.uniform(-1.0, 1.0, size=k)
            feature_idx.append(np.sort(idx).astype(np.int32))
            # keep weights aligned with the sorted index order
            order = np.argsort(idx)
            weights.append(w[order].astype(np.float64))

        packed_offsets, packed_indices, packed_weights, idx_views, w_views, cache_key = _build_packed_projection_views(
            feature_idx, weights, self.num_projections, int(p)
        )

        # Commit the fitted state only after every validation and calculation
        # succeeds, so a rejected refit leaves the previous pool usable.
        self.num_features_ = int(p)
        self.feature_names_ = feature_names
        self.feature_schema_ = feature_schema
        self.center_ = center
        self.scale_ = scale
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

    def _transform_cpu_native(self, matrix: np.ndarray, out_dtype: np.dtype) -> Optional[np.ndarray]:
        if _FLC_OBLIQUE_TRANSFORM is None or matrix.ndim != 2:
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
        augmented = np.empty((n, p + self.num_projections), dtype=out_dtype)
        ret = _FLC_OBLIQUE_TRANSFORM(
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
            1,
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

    # ---- applying ----

    def transform(self, X: Any, dtype: Any = None, *, check_schema: bool = True) -> Any:
        """Return X with the K projection columns appended (same device).

        A pandas input produces a DataFrame with its index and column names
        preserved as strings. If the pool was fitted on a DataFrame,
        transform-time DataFrame columns must match the fitted typed labels in
        the same order. Array inputs cannot prove their column order and are
        rejected unless ``check_schema=False`` explicitly opts out.
        """
        if self.feature_idx_ is None or self.weights_ is None:
            raise RuntimeError("pool is not fitted; call fit() or load()")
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
        xp = _xp(matrix)
        n = matrix.shape[0]
        out_dtype = dtype or (matrix.dtype if matrix.dtype in (xp.float32, xp.float64) else xp.float32)
        augmented: Any = None
        if xp is np and isinstance(matrix, np.ndarray):
            augmented = self._transform_cpu_native(matrix, np.dtype(out_dtype))
        if augmented is None:
            Z = xp.empty((n, self.num_projections), dtype=xp.float32)
            center = xp.asarray(self.center_, dtype=xp.float32)
            scale = xp.asarray(self.scale_, dtype=xp.float32)
            if xp is not np and matrix.dtype.kind != "c":
                _fill_cupy_projections(
                    xp,
                    matrix,
                    feature_indices=self.feature_idx_,
                    weights=self.weights_,
                    center=center,
                    scale=scale,
                    output=Z,
                )
            else:
                for j, (idx_h, w_h) in enumerate(zip(self.feature_idx_, self.weights_, strict=True)):
                    idx = xp.asarray(idx_h)
                    w = xp.asarray(w_h, dtype=xp.float32)
                    cols = xp.asarray(matrix[:, idx], dtype=xp.float32)
                    cols = xp.where(xp.isnan(cols), center[idx], cols)
                    cols = (cols - center[idx]) / scale[idx]
                    Z[:, j] = cols @ w
            augmented = xp.concatenate([xp.asarray(matrix, dtype=out_dtype), Z.astype(out_dtype)], axis=1)
        if is_dataframe:
            assert feature_names is not None
            columns = feature_names + [f"oblique_{j}" for j in range(self.num_projections)]
            return pd_DataFrame(augmented, index=X.index, columns=columns)
        return augmented

    def fit_transform(self, X: Any, dtype: Any = None) -> Any:
        """Fit the pool on X and return X with the K z-columns appended."""
        return self.fit(X).transform(X, dtype=dtype)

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
        format_version = self.FORMAT_VERSION if has_schema else self.LEGACY_FORMAT_VERSION
        blob = {
            "format_version": format_version,
            "num_projections": self.num_projections,
            "density": self.density,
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
        Path(path).write_text(json.dumps(blob))

    @classmethod
    def load(cls, path: Any) -> "ObliquePool":
        """Read a pool previously written by save()."""
        blob = json.loads(Path(path).read_text())
        format_version = blob["format_version"]
        if format_version not in {cls.LEGACY_FORMAT_VERSION, cls.FORMAT_VERSION}:
            raise ValueError(f"unsupported oblique pool format {blob['format_version']}")
        pool = cls(
            num_projections=blob["num_projections"],
            density=blob["density"],
            seed=blob["seed"],
        )
        pool.num_features_ = blob["num_features"]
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
        if format_version == cls.FORMAT_VERSION:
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
