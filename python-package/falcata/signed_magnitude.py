# coding: utf-8
"""Two-model signed magnitude candidate: an L2 model of the size times a cross-entropy model of the direction."""

import copy
import ctypes
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from .basic import Booster, Dataset, _safe_call
from .ensemble import _validate_fold_ids_uint8
from .libpath import _LIB

__all__ = ["SignedMagnitude", "build_signed_magnitude_targets", "train_signed_magnitude"]


@dataclass
class SignedMagnitude:
    """Options of a two-model signed candidate, for :attr:`ModelSpec.signed_magnitude`.

    One model fits the magnitude ``S`` with L2 loss, another fits ``(1 + D / S) / 2`` with ``cross_entropy`` loss and
    weight ``S``. The prediction is ``min(max(0, size), cap) * (2 * q - 1)``.

    Parameters
    ----------
    cap : float or None, optional (default=None)
        Upper bound on the magnitude, used on the training targets and on the predictions.
    positive, negative : array-like of shape = [n_samples] or None, optional (default=None)
        Separate non-negative upward and downward magnitudes of the training rows, with
        ``S = positive + negative`` and ``D = positive - negative``. Pass both or neither.
        Without them ``S = |y|`` and ``D = y``.
    """

    cap: Optional[float] = None
    positive: Optional[Any] = None
    negative: Optional[Any] = None

    def __post_init__(self) -> None:
        if self.cap is not None and not (np.isfinite(self.cap) and self.cap > 0):
            raise ValueError(f"SignedMagnitude.cap must be a finite number > 0 or None, got {self.cap!r}")
        if (self.positive is None) != (self.negative is None):
            raise ValueError("SignedMagnitude needs both positive and negative, or neither")

    def take(self, idx: np.ndarray) -> "SignedMagnitude":
        """Return the options for a subset of the training rows."""
        if self.positive is None:
            return self
        return SignedMagnitude(self.cap, np.asarray(self.positive)[idx], np.asarray(self.negative)[idx])


def _float64_column(values: Optional[Any], num_data: int, name: str) -> Optional[np.ndarray]:
    if values is None:
        return None
    arr = np.ascontiguousarray(values, dtype=np.float64).ravel()
    if arr.size != num_data:
        raise ValueError(f"{name} has {arr.size} values, expected one for each of the {num_data} rows")
    return arr


def _ptr(arr: Optional[np.ndarray], ctype: Any) -> Any:
    return None if arr is None else arr.ctypes.data_as(ctypes.POINTER(ctype))


def build_signed_magnitude_targets(
    y: Optional[Any] = None,
    *,
    positive: Optional[Any] = None,
    negative: Optional[Any] = None,
    weight: Optional[Any] = None,
    cap: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the training targets of a two-model signed candidate via ``FLC_BuildSignedMagnitudeTargets``.

    Returns
    -------
    size, direction, direction_weight : tuple of numpy float32 arrays
        L2 target, ``cross_entropy`` target in [0, 1], and weight of the direction model.
        The size model uses ``weight`` unchanged.
    """
    opts = SignedMagnitude(cap, positive, negative)
    if y is None and positive is None:
        raise ValueError("build_signed_magnitude_targets needs y, or both positive and negative")
    n = int(np.asarray(y if y is not None else positive).size)
    y_arr = None if y is None else np.ascontiguousarray(y, dtype=np.float32).ravel()
    w_arr = None if weight is None else np.ascontiguousarray(weight, dtype=np.float32).ravel()
    if w_arr is not None and w_arr.size != n:
        raise ValueError(f"weight has {w_arr.size} values, expected one for each of the {n} rows")
    out = tuple(np.empty(n, dtype=np.float32) for _ in range(3))
    _safe_call(
        _LIB.FLC_BuildSignedMagnitudeTargets(
            _ptr(y_arr, ctypes.c_float),
            _ptr(_float64_column(opts.positive, n, "positive"), ctypes.c_double),
            _ptr(_float64_column(opts.negative, n, "negative"), ctypes.c_double),
            _ptr(w_arr, ctypes.c_float),
            ctypes.c_int64(n),
            ctypes.c_double(opts.cap or 0.0),
            *[_ptr(o, ctypes.c_float) for o in out],
        )
    )
    return out[0], out[1], out[2]


def train_signed_magnitude(
    train_set: Dataset,
    fold_ids: Sequence[np.ndarray],
    options: SignedMagnitude,
    c_args: Dict[str, Any],
    *,
    nfold: int,
    num_boost_round: int,
    early_stopping_rounds: int,
    seed: int = 0,
    time_limit: Optional[float] = None,
    fold_datasets: Optional[Sequence[Dataset]] = None,
    repeat_use_nested: Optional[Sequence[bool]] = None,
) -> Tuple[Optional[Tuple[Booster, Booster]], np.ndarray, Dict[str, Any]]:
    """Train one signed candidate with repeated CV via ``FLC_EnsembleTrainSignedMagnitude``.

    ``c_args`` holds the packed parameters of the one spec, from ``DiverseEnsemble._prepare_group_c_arrays``.
    Returns the size and direction Boosters (None if no repeat completed), out-of-fold predictions and statistics.
    """
    train_set = train_set.construct()
    n = int(train_set.num_data())
    fids = np.ascontiguousarray(np.vstack([_validate_fold_ids_uint8(f, n) for f in fold_ids]), dtype=np.uint8)
    n_repeats = int(fids.shape[0])
    nested = [d.construct() for d in fold_datasets] if fold_datasets is not None else []
    nested_arr = (ctypes.c_void_p * len(nested))(*[d._handle for d in nested]) if nested else None
    if nested and repeat_use_nested is not None and len(repeat_use_nested) != n_repeats:
        raise ValueError(f"repeat_use_nested has {len(repeat_use_nested)} flags, expected {n_repeats}")
    use_nested = (
        np.ascontiguousarray([1 if v else 0 for v in repeat_use_nested], dtype=np.uint8)
        if repeat_use_nested is not None and nested
        else None
    )
    rounds = int(c_args["iters_arr"][0])
    patience = int(c_args["es_arr"][0])
    size_h, direction_h = ctypes.c_void_p(), ctypes.c_void_p()
    oof = np.empty(n, dtype=np.float64)
    reps, tl_reached = ctypes.c_int(0), ctypes.c_int(0)
    train_s, peak_vram = ctypes.c_double(0.0), ctypes.c_double(0.0)
    trees, eff_trees = ctypes.c_int64(0), ctypes.c_int64(0)
    _safe_call(
        _LIB.FLC_EnsembleTrainSignedMagnitude(
            train_set._handle,
            nested_arr,
            ctypes.c_int(len(nested)),
            _ptr(use_nested, ctypes.c_uint8),
            c_args["base_str"],
            c_args["ov_bytes"][0],
            ctypes.c_int(int(c_args["spec_indices_arr"][0])),
            ctypes.c_int(rounds if rounds >= 0 else int(num_boost_round)),
            ctypes.c_int(patience if patience >= 0 else max(0, int(early_stopping_rounds))),
            _ptr(c_args["feat_masks_arr"], ctypes.c_uint8),
            ctypes.c_int(c_args["mask_cols"]),
            _ptr(_float64_column(options.positive, n, "SignedMagnitude.positive"), ctypes.c_double),
            _ptr(_float64_column(options.negative, n, "SignedMagnitude.negative"), ctypes.c_double),
            ctypes.c_double(options.cap or 0.0),
            ctypes.c_int(int(nfold)),
            ctypes.c_int(n_repeats),
            _ptr(fids, ctypes.c_uint8),
            ctypes.c_int64(n),
            ctypes.c_int(c_args["is_cuda"]),
            ctypes.c_int(int(seed)),
            ctypes.c_int(0),
            ctypes.c_double(float(time_limit) if time_limit is not None else 0.0),
            ctypes.byref(size_h),
            ctypes.byref(direction_h),
            None,
            _ptr(oof, ctypes.c_double),
            ctypes.byref(reps),
            ctypes.byref(tl_reached),
            ctypes.byref(train_s),
            ctypes.byref(trees),
            ctypes.byref(eff_trees),
            ctypes.byref(peak_vram),
        )
    )
    heads: Optional[Tuple[Booster, Booster]] = None
    if size_h.value:
        heads = (Booster._from_handle(size_h), Booster._from_handle(direction_h))
        pandas_categorical = getattr(train_set, "pandas_categorical", None)
        for bst in heads:
            if pandas_categorical is not None:
                bst.pandas_categorical = copy.deepcopy(pandas_categorical)
    stats = {
        "completed_repeats": int(reps.value),
        "time_limit_reached": bool(tl_reached.value),
        "train_s": float(train_s.value),
        "trees_trained": int(trees.value),
        "effective_trees": int(eff_trees.value),
        "trees_per_sec": float(trees.value / max(train_s.value, 1e-9)),
        "peak_vram_mb": float(peak_vram.value),
    }
    return heads, oof, stats
