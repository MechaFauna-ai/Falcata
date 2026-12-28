# coding: utf-8
"""Base classes and registry for lossless Falcata forest compressors."""

import json
import struct
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np

from ..basic import Booster, FalcataError, _data_from_pandas, _json_default_with_numpy
from ..compat import PANDAS_INSTALLED, pd_DataFrame

__all__ = [
    "CompressorStats",
    "CompressedModel",
    "available_compressors",
    "compress",
    "register_compressor",
]

_PANDAS_CAT_FOOTER_MAGIC = b"FLCPDCAT"


def _pack_pandas_categorical_footer(
    payload: bytes,
    pandas_categorical: Optional[List[List[Any]]],
) -> bytes:
    """Append a length-prefixed JSON footer storing ``pandas_categorical`` when non-empty."""
    if not pandas_categorical:
        return payload
    meta = json.dumps(pandas_categorical, default=_json_default_with_numpy).encode("utf-8")
    return payload + meta + struct.pack("<I8s", len(meta), _PANDAS_CAT_FOOTER_MAGIC)


def _unpack_pandas_categorical_footer(raw: bytes) -> Tuple[bytes, Optional[List[List[Any]]]]:
    """Strip and decode the optional ``pandas_categorical`` footer if present."""
    if len(raw) >= 12 and raw.endswith(_PANDAS_CAT_FOOTER_MAGIC):
        meta_len = struct.unpack_from("<I", raw, len(raw) - 12)[0]
        if meta_len <= len(raw) - 12:
            meta_start = len(raw) - 12 - meta_len
            try:
                parsed = json.loads(raw[meta_start : len(raw) - 12].decode("utf-8"))
                if isinstance(parsed, list):
                    return raw[:meta_start], parsed
            except (UnicodeDecodeError, json.JSONDecodeError):
                pass
    return raw, None


def _to_dense_host_matrix(
    data: Any,
    *,
    pandas_categorical: Optional[List[List[Any]]] = None,
    dtype_policy: str = "f64_or_f32",
) -> np.ndarray:
    """Convert host tabular input (DataFrame or array-like) to a contiguous 2-D float array."""
    if PANDAS_INSTALLED and isinstance(data, pd_DataFrame):
        arr, _, _, _ = _data_from_pandas(
            data=data,
            feature_name="auto",
            categorical_feature="auto",
            pandas_categorical=pandas_categorical if pandas_categorical else None,
        )
    else:
        arr = np.asarray(data)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D input array, got shape {arr.shape}")
    if dtype_policy == "f32":
        return np.ascontiguousarray(arr, dtype=np.float32)
    if dtype_policy == "f32_or_f64":
        if arr.dtype == np.float64:
            return np.ascontiguousarray(arr, dtype=np.float64)
        return np.ascontiguousarray(arr, dtype=np.float32)
    # Default "f64_or_f32": preserve float32, otherwise promote to float64.
    if arr.dtype == np.float32:
        return np.ascontiguousarray(arr, dtype=np.float32)
    return np.ascontiguousarray(arr, dtype=np.float64)


@dataclass
class CompressorStats:
    """Summary metrics produced by compressing a Falcata model."""

    method: str
    compress_time_s: float
    original_num_trees: int
    original_num_nodes: int
    original_num_leaves: int
    original_size_bytes: int
    compressed_size_bytes: int
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def compression_ratio(self) -> float:
        """Ratio of original serialized bytes to compressed representation bytes."""
        return float(self.original_size_bytes) / float(max(self.compressed_size_bytes, 1))


class CompressedModel:
    """Base interface for all compressed Falcata models.

    Every compressor returns a :class:`CompressedModel` exposing ``.predict(...)``,
    ``.stats``, and ``.method``. Compressors whose output is a valid Falcata
    ``Booster`` also implement ``.to_booster()``.
    """

    def __init__(
        self,
        *,
        method: str,
        stats: CompressorStats,
        pre_transform: Optional[Callable[[Any], Any]] = None,
        pandas_categorical: Optional[List[List[Any]]] = None,
    ) -> None:
        self.method = method
        self.stats = stats
        self._pre_transform = pre_transform
        self._pandas_categorical: Optional[List[List[Any]]] = (
            deepcopy(pandas_categorical) if pandas_categorical else None
        )

    def _prepare_input(self, data: Any) -> Any:
        if self._pre_transform is not None:
            return self._pre_transform(data)
        return data

    def predict(
        self,
        data: Any,
        *,
        raw_score: bool = False,
        num_threads: Optional[int] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Run inference on ``data`` using the compressed representation."""
        raise NotImplementedError

    def to_booster(self) -> Booster:
        """Return an equivalent Falcata ``Booster`` if this compressor emits trees."""
        raise NotImplementedError(f"CompressedModel({self.method!r}) cannot be exported as a Booster.")

    def save(self, path: Union[str, Path]) -> None:
        """Persist the compressed model to disk."""
        raise NotImplementedError(f"CompressedModel({self.method!r}) does not implement save().")

    @classmethod
    def load(cls, path: Union[str, Path]) -> "CompressedModel":
        """Load a persisted compressed model from disk."""
        raise NotImplementedError(f"{cls.__name__} does not implement load().")


_CompressorFn = Callable[..., CompressedModel]
_REGISTRY: Dict[str, _CompressorFn] = {}


def _canonical_name(name: str) -> str:
    return name.strip().lower().replace("_", "-")


def register_compressor(names: Union[str, Iterable[str]], fn: _CompressorFn) -> None:
    """Register a compression callable under one or more method aliases."""
    alias_list = [names] if isinstance(names, str) else list(names)
    for alias in alias_list:
        _REGISTRY[_canonical_name(alias)] = fn


def available_compressors() -> Tuple[str, ...]:
    """Return sorted names of all registered compression methods."""
    return tuple(sorted(_REGISTRY.keys()))


def _truncate_booster_to_best_iteration(booster: Booster) -> Booster:
    """Return a cloned Booster truncated to ``best_iteration`` when early stopping kept extra trees."""
    best_iter = getattr(booster, "best_iteration", -1)
    if best_iter is not None and best_iter > 0:
        cur_iter = booster.current_iteration()
        if best_iter < cur_iter:
            cloned_handle = booster._clone_handle(start_iteration=0, num_iteration=int(best_iter))
            cloned = Booster._from_handle(cloned_handle)
            cloned.pandas_categorical = deepcopy(getattr(booster, "pandas_categorical", None))
            cloned.best_iteration = int(best_iter)
            return cloned
    return booster


def _extract_booster_and_transform(model: Any) -> Tuple[Booster, Optional[Callable[[Any], Any]]]:
    """Extract a ``Booster`` and optional feature pre-transform from a trained Falcata object."""
    if isinstance(model, Booster):
        return _truncate_booster_to_best_iteration(model), None
    # DiverseEnsemble duck-typing to avoid circular import
    if hasattr(model, "to_booster") and hasattr(model, "selection_"):
        bst = _truncate_booster_to_best_iteration(model.to_booster())
        pre_fn: Optional[Callable[[Any], Any]] = None
        has_native_ctr = getattr(bst, "has_cat_ctr_pool", False)
        has_native_fp = getattr(bst, "has_feature_pool", False)
        has_native_ob = getattr(bst, "has_oblique_pool", False)
        need_py_ctr = (not has_native_ctr) and getattr(model, "cat_ctr_pool_", None) is not None
        need_py_fp = (not has_native_fp) and getattr(model, "feature_pool_", None) is not None
        need_py_ob = (not has_native_ob) and getattr(model, "oblique_pool_", None) is not None
        if need_py_ctr or need_py_fp or need_py_ob:
            needs_transform = (
                need_py_ctr
                or need_py_fp
                or getattr(model, "selected_uses_oblique_", False)
                or (bst.num_feature() > getattr(model, "_n_raw_features", bst.num_feature()))
            )
            if needs_transform and hasattr(model, "transform_features"):
                pre_fn = model.transform_features
        return bst, pre_fn
    # scikit-learn FalcataModel duck-typing
    if hasattr(model, "booster_"):
        bst_attr = model.booster_
        if isinstance(bst_attr, Booster):
            return _truncate_booster_to_best_iteration(bst_attr), None
    raise TypeError(f"Expected a Falcata Booster, DiverseEnsemble, or fitted FalcataModel; got {type(model).__name__}.")


def compress(model: Any, method: str, **kwargs: Any) -> CompressedModel:
    """Losslessly compress a trained Falcata model using the requested compressor.

    Parameters
    ----------
    model : Booster, DiverseEnsemble, or fitted FalcataModel
        Trained model to compress.
    method : str
        Compression method name (see :func:`available_compressors`).
    **kwargs : Any
        Method-specific keyword arguments.

    Returns
    -------
    compressed : CompressedModel
        Compressed model exposing ``.predict(...)`` and ``.stats``.
    """
    if not isinstance(method, str) or not method.strip():
        raise ValueError(f"compression method must be a non-empty string, got {method!r}")
    key = _canonical_name(method)
    fn = _REGISTRY.get(key)
    if fn is None:
        avail = ", ".join(available_compressors()) or "(none)"
        raise FalcataError(f"Unknown compression method {method!r}. Available compressors: {avail}.")
    # Delegate hybrid DiverseEnsemble instances (linear_tree, log1p, RFF, neural, L2 stacker)
    # directly to DiverseEnsemble.compress() so flc.compress(ens, ...) matches ens.compress(...).
    if hasattr(model, "compress") and hasattr(model, "selection_"):
        is_hybrid = bool(
            getattr(model, "l2_applied_", False)
            or getattr(model, "linear_booster_", None) is not None
            or getattr(model, "log_target_boosters_", None)
            or getattr(model, "signed_magnitude_boosters_", None)
            or (getattr(model, "rff_model_", None) is not None and float(getattr(model, "rff_weight_", 0.0)) != 0.0)
            or (
                getattr(model, "neural_model_", None) is not None
                and float(getattr(model, "neural_weight_", 0.0)) != 0.0
            )
        )
        if is_hybrid:
            return model.compress(method, **kwargs)
    booster, pre_transform = _extract_booster_and_transform(model)
    compressed = fn(booster, **kwargs)
    if pre_transform is not None and compressed._pre_transform is None:
        compressed._pre_transform = pre_transform
    pd_cat = getattr(booster, "pandas_categorical", None)
    if pd_cat and not compressed._pandas_categorical:
        compressed._pandas_categorical = deepcopy(pd_cat)
    return compressed
