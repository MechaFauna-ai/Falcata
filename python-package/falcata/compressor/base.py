# coding: utf-8
"""Base classes and registry for lossless Falcata forest compressors."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Optional, Tuple, Union

import numpy as np

from ..basic import Booster, FalcataError

__all__ = [
    "CompressorStats",
    "CompressedModel",
    "available_compressors",
    "compress",
    "register_compressor",
]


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
    ) -> None:
        self.method = method
        self.stats = stats
        self._pre_transform = pre_transform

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


def _extract_booster_and_transform(model: Any) -> Tuple[Booster, Optional[Callable[[Any], Any]]]:
    """Extract a ``Booster`` and optional feature pre-transform from a trained Falcata object."""
    if isinstance(model, Booster):
        return model, None
    # DiverseEnsemble duck-typing to avoid circular import
    if hasattr(model, "to_booster") and hasattr(model, "selection_"):
        bst = model.to_booster()
        pre_fn: Optional[Callable[[Any], Any]] = None
        if (
            getattr(model, "selected_uses_oblique_", False)
            and not getattr(bst, "has_oblique_pool", False)
            and hasattr(model, "transform_features")
        ):
            pre_fn = model.transform_features
        return bst, pre_fn
    # scikit-learn FalcataModel duck-typing
    if hasattr(model, "booster_"):
        bst_attr = model.booster_
        if isinstance(bst_attr, Booster):
            return bst_attr, None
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
    booster, pre_transform = _extract_booster_and_transform(model)
    compressed = fn(booster, **kwargs)
    if pre_transform is not None and compressed._pre_transform is None:
        compressed._pre_transform = pre_transform
    return compressed
