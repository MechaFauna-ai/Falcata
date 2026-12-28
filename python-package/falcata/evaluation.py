# coding: utf-8
"""Comparisons of fixed predictions, independent of how the models were fitted."""

import ctypes
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from .basic import _LIB, _safe_call

__all__ = ["PairedBootstrapResult", "paired_group_bootstrap"]

_DEVICE_MODES = {"cpu": 0, "cuda": 1, "gpu": 1, "metal": 2, "auto": 3}


@dataclass(frozen=True)
class PairedBootstrapResult:
    """Result of :func:`paired_group_bootstrap`.

    ``difference`` is ``score_b - score_a``. A better B has a negative difference under RMSE and a positive one under
    Pearson. ``standard_error``, ``lower`` and ``upper`` are NaN with fewer than two valid replicates.
    """

    metric: str
    score_a: float
    score_b: float
    difference: float
    standard_error: float
    lower: float
    upper: float
    confidence_level: float
    num_groups: int
    num_zero_weight_groups: int
    num_replicates: int
    num_valid_replicates: int
    num_excluded_zero_weight: int
    num_excluded_constant_label: int
    num_excluded_constant_prediction: int
    replicate_scores: Optional[np.ndarray] = None


def _float_column(values: Any, name: str, num_rows: Optional[int] = None) -> np.ndarray:
    column = np.require(np.asarray(values), dtype=np.float64, requirements=["C", "A"])
    if column.ndim == 2 and column.shape[1] == 1:
        column = np.require(column[:, 0], requirements=["C", "A"])
    if column.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {column.shape}")
    if num_rows is not None and column.shape[0] != num_rows:
        raise ValueError(f"{name} has {column.shape[0]} rows, expected {num_rows}")
    return column


def _group_column(groups: Any, num_rows: int) -> np.ndarray:
    ids = np.asarray(groups)
    if ids.dtype.kind in "fUS" and not hasattr(groups, "dtype"):
        # NumPy may merge the ids of a list: large integers become floats, and 1 and "1" the same string
        ids = np.asarray(groups, dtype=object)
    if ids.shape != (num_rows,):
        raise ValueError(f"groups must have shape ({num_rows},), got {ids.shape}")
    if ids.dtype.kind not in "iub" or (ids.dtype.kind == "u" and ids.dtype.itemsize == 8):
        # strings, dates, floats, 64-bit unsigned: any sortable ids, numbered in sorted order
        if np.not_equal(ids, ids).any():  # NaN and NaT differ from themselves
            raise ValueError("groups must not contain missing values")
        ids = np.unique(ids, return_inverse=True)[1]
    return np.require(ids, dtype=np.int64, requirements=["C", "A"])


def paired_group_bootstrap(
    y: Any,
    pred_a: Any,
    pred_b: Any,
    groups: Optional[Any] = None,
    *,
    sample_weight: Optional[Any] = None,
    metric: str = "rmse",
    num_replicates: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 0,
    device: str = "auto",
    gpu_device_id: int = 0,
    num_threads: int = 0,
    return_replicates: bool = False,
) -> PairedBootstrapResult:
    """Bootstrap the difference between two sets of predictions of the same rows, resampling whole groups.

    Each replicate draws as many groups as there are, with replacement, and scores both predictions on the same draw.
    That keeps the dependence between rows of a group and the pairing between the predictions.

    The result measures sampling uncertainty for two **fixed** sets of predictions, assuming the groups are independent
    of each other. It covers neither refitting nor a future change of distribution, and it does not correct for having
    chosen a winner after looking at the results.

    Parameters
    ----------
    y : array-like of shape (n_rows,)
        Labels.
    pred_a, pred_b : array-like of shape (n_rows,)
        Predictions to compare, for example out-of-fold predictions.
    groups : array-like of shape (n_rows,) or None, optional (default=None)
        Id of the independent sampling unit each row belongs to, in any order. None resamples single rows.
    sample_weight : array-like of shape (n_rows,) or None, optional (default=None)
        Nonnegative weights. Rows with weight zero contribute nothing and may hold NaN, but a group that has only such
        rows can still be drawn. Remove the rows to leave the group out.
    metric : str, optional (default="rmse")
        ``"rmse"``, or ``"pearson"`` for the weighted correlation over all rows pooled.
    num_replicates : int, optional (default=2000)
        Number of bootstrap replicates.
    confidence_level : float, optional (default=0.95)
        Coverage of the percentile interval.
    seed : int, optional (default=0)
        Random seed, not negative. A seed draws the same groups on every device and with any number of threads.
    device : str, optional (default="auto")
        ``"cpu"``, ``"cuda"``, ``"metal"``, or ``"auto"`` (CUDA if available; Metal on Apple Silicon when
        ``num_groups * num_replicates >= 50,000,000``; CPU otherwise).
    gpu_device_id : int, optional (default=0)
        CUDA device.
    num_threads : int, optional (default=0)
        CPU threads, 0 for the default.
    return_replicates : bool, optional (default=False)
        Whether to return the scores of both predictions in every replicate.

    Returns
    -------
    result : PairedBootstrapResult
        Scores, difference B - A, its standard error and interval, and how many replicates were left out because a score
        is undefined on them: no weight at all or, for Pearson, a constant label or prediction. ``replicate_scores`` has
        shape (num_replicates, 2) and NaN in those replicates.
    """
    if device not in _DEVICE_MODES:
        raise ValueError(f"device must be one of {sorted(_DEVICE_MODES)}, got {device!r}")
    if not 0 <= seed < 2**64:
        raise ValueError(f"seed must lie in [0, 2**64), got {seed}")
    if not 1 <= num_replicates < 2**31:
        raise ValueError(f"num_replicates must lie in [1, 2**31), got {num_replicates}")
    label = _float_column(y, "y")
    num_rows = label.shape[0]
    if num_rows >= 2**31:
        raise ValueError(f"At most 2**31 - 1 rows are supported, got {num_rows}")
    a = _float_column(pred_a, "pred_a", num_rows)
    b = _float_column(pred_b, "pred_b", num_rows)
    weight = None if sample_weight is None else _float_column(sample_weight, "sample_weight", num_rows)
    ids = None if groups is None else _group_column(groups, num_rows)
    values = np.empty(6, dtype=np.float64)
    counts = np.empty(6, dtype=np.int64)
    replicate_scores = np.empty((num_replicates, 2), dtype=np.float64) if return_replicates else None

    def pointer(array: Optional[np.ndarray]) -> Optional[ctypes.c_void_p]:
        return None if array is None else array.ctypes.data_as(ctypes.c_void_p)

    _safe_call(
        _LIB.FLC_PairedGroupBootstrap(
            pointer(label),
            pointer(a),
            pointer(b),
            pointer(weight),
            pointer(ids),
            ctypes.c_int32(num_rows),
            metric.encode("utf-8"),
            ctypes.c_int32(num_replicates),
            ctypes.c_double(confidence_level),
            ctypes.c_uint64(seed),
            ctypes.c_int32(_DEVICE_MODES[device]),
            ctypes.c_int32(gpu_device_id),
            ctypes.c_int32(num_threads),
            pointer(values),
            pointer(counts),
            pointer(replicate_scores),
        )
    )
    return PairedBootstrapResult(
        metric=metric,
        score_a=float(values[0]),
        score_b=float(values[1]),
        difference=float(values[2]),
        standard_error=float(values[3]),
        lower=float(values[4]),
        upper=float(values[5]),
        confidence_level=confidence_level,
        num_groups=int(counts[0]),
        num_zero_weight_groups=int(counts[1]),
        num_replicates=num_replicates,
        num_valid_replicates=int(counts[2]),
        num_excluded_zero_weight=int(counts[3]),
        num_excluded_constant_label=int(counts[4]),
        num_excluded_constant_prediction=int(counts[5]),
        replicate_scores=replicate_scores,
    )
