# coding: utf-8
"""Born-Again Tree Ensembles compressor (Vidal & Schiffer, ICML 2020)."""

import ctypes
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Union

import numpy as np

from ..basic import _LIB, Booster, FalcataError, _log_warning, _safe_call
from .base import CompressedModel, CompressorStats, register_compressor

__all__ = [
    "BornAgainModel",
    "compress_born_again",
]

_MODE_MAP = {
    "sign": 0,
    "classification": 0,
    "exact": 1,
    "regression": 1,
}

_OBJECTIVE_MAP = {
    "depth_leaves": 0,
    "depth-leaves": 0,
    "dl": 0,
    "leaves_depth": 1,
    "leaves-depth": 1,
    "ld": 1,
    "heuristic": 2,
}


def _infer_default_mode(booster: Booster) -> str:
    params_str = booster.params.get("objective", "")
    if not params_str:
        try:
            model_hdr = booster.model_to_string(num_iteration=1)[:512]
            for line in model_hdr.splitlines():
                if line.startswith("objective="):
                    params_str = line.split("=", 1)[1].strip()
                    break
        except Exception:
            params_str = ""
    if "binary" in str(params_str).lower():
        return "sign"
    return "exact"


class BornAgainModel(CompressedModel):
    """Single-tree Born-Again model backed by a native 1-tree Falcata ``Booster``."""

    def __init__(
        self,
        booster: Booster,
        stats: CompressorStats,
        *,
        mode: str,
        pre_transform: Optional[Callable[[Any], Any]] = None,
    ) -> None:
        super().__init__(method="born-again", stats=stats, pre_transform=pre_transform)
        self.booster = booster
        self.mode = mode

    def predict(
        self,
        data: Any,
        *,
        raw_score: bool = False,
        num_threads: Optional[int] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Predict using the single compiled Born-Again tree."""
        X_in = self._prepare_input(data)
        pred_kwargs: Dict[str, Any] = dict(kwargs)
        if num_threads is not None:
            pred_kwargs["num_threads"] = int(num_threads)
        return np.asarray(self.booster.predict(X_in, raw_score=raw_score, **pred_kwargs), dtype=np.float64)

    def to_booster(self) -> Booster:
        """Return the underlying single-tree Falcata ``Booster``."""
        return self.booster

    def num_trees(self) -> int:
        """Return the number of trees in the compressed Booster (always 1)."""
        return int(self.booster.num_trees())

    def trees_to_dataframe(self) -> Any:
        """Export the single Born-Again tree to a DataFrame for interpretability."""
        return self.booster.trees_to_dataframe()

    def dump_model(self, **kwargs: Any) -> Dict[str, Any]:
        """Dump the single Born-Again tree structure as a dictionary."""
        return self.booster.dump_model(**kwargs)

    def save(self, path: Union[str, Path]) -> None:
        """Save the single Born-Again tree Booster to disk."""
        self.booster.save_model(str(path))

    @classmethod
    def load(cls, path: Union[str, Path]) -> "BornAgainModel":
        """Load a saved Born-Again single-tree Booster from disk."""
        bst = Booster(model_file=str(path))
        raw_bytes = len(bst.model_to_string().encode("utf-8"))
        stats = CompressorStats(
            method="born-again",
            compress_time_s=0.0,
            original_num_trees=1,
            original_num_nodes=0,
            original_num_leaves=0,
            original_size_bytes=raw_bytes,
            compressed_size_bytes=raw_bytes,
        )
        return cls(booster=bst, stats=stats, mode=_infer_default_mode(bst))


def compress_born_again(
    booster: Booster,
    *,
    mode: Optional[str] = None,
    objective: str = "depth_leaves",
    decision_threshold: float = 0.0,
    tolerance: float = 1e-9,
    max_dp_states: int = 500_000,
    max_leaves: int = 1_000_000,
    time_limit_s: float = 30.0,
    fallback_to_heuristic: bool = True,
    post_prune: bool = True,
) -> BornAgainModel:
    """Compile a Falcata ``Booster`` into a single equivalent Born-Again tree.

    Implements Vidal & Schiffer (ICML 2020), *Born-Again Tree Ensembles*: dynamic
    programming over hyper-rectangles with branch-and-bound pruning to find a
    minimal single decision tree functionally identical to the ensemble over the
    entire feature space.

    Parameters
    ----------
    booster : Booster
        Trained single-output axis-aligned Falcata ``Booster``.
    mode : {"sign", "exact"} or None, default=None
        ``"sign"`` preserves the exact binary decision boundary ``F(x) > decision_threshold``.
        ``"exact"`` preserves the exact raw ensemble output within ``tolerance``.
        When ``None``, automatically chooses ``"sign"`` for binary objectives and ``"exact"`` otherwise.
    objective : {"depth_leaves", "leaves_depth", "heuristic"}, default="depth_leaves"
        Optimization criterion for DP (``"depth_leaves"`` / ``"leaves_depth"``) or fast
        lossless top-down construction (``"heuristic"``).
    decision_threshold : float, default=0.0
        Raw-score decision boundary for ``mode="sign"`` (``0.0`` corresponds to probability ``0.5``).
    tolerance : float, default=1e-9
        Uniformity tolerance for ``mode="exact"``.
    max_dp_states : int, default=500000
        Safety cap on DP memoized states.
    max_leaves : int, default=1000000
        Safety cap on emitted tree leaves. If it is reached, the tree is no longer exact and can predict
        something else than the booster: Falcata warns and ``stats.extra["lossless"]`` is ``False``.
    time_limit_s : float, default=30.0
        Wall-clock time limit for DP search in seconds.
    fallback_to_heuristic : bool, default=True
        Complete unvisited subregions losslessly with the greedy heuristic if the DP budget is hit.
    post_prune : bool, default=True
        Collapse redundant sibling leaves bottom-up after construction.

    Returns
    -------
    BornAgainModel
        Compressed single-tree model exposing ``.predict(...)``, ``.to_booster()``, and ``.stats``.
    """
    if booster._handle is None:
        raise FalcataError("Cannot compress an uninitialized Booster.")

    resolved_mode = _infer_default_mode(booster) if mode is None else mode.strip().lower()
    if resolved_mode not in _MODE_MAP:
        raise ValueError(f"Unknown Born-Again mode {mode!r}; expected 'sign' or 'exact'.")
    obj_key = objective.strip().lower()
    if obj_key not in _OBJECTIVE_MAP:
        raise ValueError(
            f"Unknown Born-Again objective {objective!r}; expected 'depth_leaves', 'leaves_depth', or 'heuristic'."
        )

    orig_size_bytes = len(booster.model_to_string().encode("utf-8"))

    out_handle = ctypes.c_void_p()
    stats_buf = (ctypes.c_int64 * 13)()
    compress_time = ctypes.c_double(0.0)
    _safe_call(
        _LIB.FLC_CompressBornAgain(
            booster._handle,
            ctypes.c_int(_MODE_MAP[resolved_mode]),
            ctypes.c_int(_OBJECTIVE_MAP[obj_key]),
            ctypes.c_double(float(decision_threshold)),
            ctypes.c_double(float(tolerance)),
            ctypes.c_int64(int(max_dp_states)),
            ctypes.c_int64(int(max_leaves)),
            ctypes.c_double(float(time_limit_s)),
            ctypes.c_int(1 if fallback_to_heuristic else 0),
            ctypes.c_int(1 if post_prune else 0),
            ctypes.byref(out_handle),
            stats_buf,
            ctypes.byref(compress_time),
        )
    )

    compressed_bst = Booster._from_handle(out_handle)
    compressed_bst.pandas_categorical = booster.pandas_categorical
    compressed_bst.params = dict(booster.params)
    compressed_size_bytes = len(compressed_bst.model_to_string().encode("utf-8"))

    flags = int(stats_buf[12])
    stats = CompressorStats(
        method="born-again",
        compress_time_s=float(compress_time.value),
        original_num_trees=int(stats_buf[0]),
        original_num_nodes=int(stats_buf[1]),
        original_num_leaves=int(stats_buf[2]),
        original_size_bytes=orig_size_bytes,
        compressed_size_bytes=compressed_size_bytes,
        extra={
            "mode": resolved_mode,
            "objective": obj_key,
            "original_max_depth": int(stats_buf[3]),
            "compressed_num_trees": 1,
            "compressed_num_nodes": int(stats_buf[4]),
            "compressed_num_leaves": int(stats_buf[5]),
            "compressed_max_depth": int(stats_buf[6]),
            "active_features": int(stats_buf[7]),
            "total_unique_thresholds": int(stats_buf[8]),
            "dp_states_visited": int(stats_buf[9]),
            "dp_cache_hits": int(stats_buf[10]),
            "pruned_merges": int(stats_buf[11]),
            "exact_optimal": bool(flags & 1),
            "lossless": bool(flags & 2),
            "hit_budget": bool(flags & 4),
        },
    )
    if not stats.extra["lossless"]:
        _log_warning(
            f"born-again: construction stopped at max_leaves={max_leaves}, so the compressed tree is not exact and "
            "can predict something else than the original model. Raise max_leaves, compress a smaller model or use another method."
        )
    return BornAgainModel(booster=compressed_bst, stats=stats, mode=resolved_mode)


register_compressor(["born-again", "born_again", "born-again-trees"], compress_born_again)
