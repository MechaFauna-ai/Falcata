# coding: utf-8
"""Feature importances of many regression targets that share one feature matrix."""

import ctypes
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .basic import _LIB, _safe_call

__all__ = ["many_target_importance"]


def _pointer(array: Optional[np.ndarray], ctype: Any) -> Any:
    return None if array is None else array.ctypes.data_as(ctypes.POINTER(ctype))


def many_target_importance(
    X: Any,
    Y: Any,
    params: Optional[Dict[str, Any]] = None,
    self_feature: Optional[Any] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit one small boosted model or random forest per target and return only the feature importances.

    Built for gene regulatory network inference, where each of thousands of genes is regressed on the same transcription
    factors. ``boosting="gbdt"`` with ``oob_early_stopping_window`` is the GRNBoost2 recipe, ``boosting="rf"`` the
    GENIE3 one.

    Parameters
    ----------
    X : numpy array or scipy.sparse matrix of shape (n_rows, n_features)
        Features shared by all targets. Must be finite.
    Y : numpy array or scipy.sparse matrix of shape (n_rows, n_targets)
        Targets, one per column. Sparse targets are passed on without making them dense.
    params : dict or None, optional (default=None)
        ``boosting``, ``device_type``, ``num_iterations``, ``learning_rate``, ``max_depth``, ``feature_fraction_bynode``,
        ``bagging_fraction``, ``oob_early_stopping_window``, ``seed``, ``num_threads``, ``gpu_device_id``,
        ``max_concurrent_targets`` and ``num_repeats``. Other names are rejected.
        ``num_repeats=10`` trains ten independent models per target together and averages their importances, which
        makes the ranking of features much less dependent on the seed and is far cheaper than ten calls.
        ``max_concurrent_targets`` (boosting on CUDA) defaults to a value chosen from the number of rows. Changing it
        changes the random draws of features, so results differ slightly, as with another seed.
    self_feature : array-like of shape (n_targets,) or None, optional (default=None)
        For each target, the column of ``X`` that is the target itself and must not explain it (-1 for none).

    Returns
    -------
    importance : numpy array of shape (n_targets, n_features)
        Split gains. Each row sums to 1 for ``boosting="rf"`` and to the number of trees for ``boosting="gbdt"``,
        averaged over the repeats.
    n_trees : numpy array of shape (n_targets,)
        Trees grown for each target, summed over the repeats.
    """
    features = np.ascontiguousarray(X.toarray() if hasattr(X, "toarray") else X, dtype=np.float32)
    indptr = indices = None
    if hasattr(Y, "tocsc"):
        columns = Y.tocsc()
        columns.sum_duplicates()
        values = np.ascontiguousarray(columns.data, dtype=np.float32)
        indptr = np.ascontiguousarray(columns.indptr, dtype=np.int64)
        indices = np.ascontiguousarray(columns.indices, dtype=np.int32)
        shape = columns.shape
    else:
        values = np.asfortranarray(Y, dtype=np.float32)
        shape = values.shape
    if features.ndim != 2 or len(shape) != 2 or features.shape[0] != shape[0]:
        raise ValueError(f"X and Y must be two-dimensional with the same rows, got {features.shape} and {shape}")
    own = None
    if self_feature is not None:
        own = np.ascontiguousarray(self_feature, dtype=np.int32)
        if own.shape != (shape[1],):
            raise ValueError(f"self_feature must have one entry per target ({shape[1]}), got shape {own.shape}")
    importance = np.empty((shape[1], features.shape[1]), dtype=np.float32)
    n_trees = np.empty(shape[1], dtype=np.int32)
    _safe_call(
        _LIB.FLC_ManyTargetImportance(
            _pointer(features, ctypes.c_float),
            ctypes.c_int32(features.shape[0]),
            ctypes.c_int32(features.shape[1]),
            _pointer(values, ctypes.c_float),
            _pointer(indptr, ctypes.c_int64),
            _pointer(indices, ctypes.c_int32),
            ctypes.c_int32(shape[1]),
            _pointer(own, ctypes.c_int32),
            " ".join(f"{k}={v}" for k, v in (params or {}).items()).encode("utf-8"),
            _pointer(importance, ctypes.c_float),
            _pointer(n_trees, ctypes.c_int32),
        )
    )
    return importance, n_trees
