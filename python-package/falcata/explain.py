# coding: utf-8
"""Model explanation & ecological boosting helpers: Partial Dependence, SHAP explanations and gbm.step.

Partial dependence computation lives in the C++/CUDA core (``FLC_BoosterPartialDependence``);
this module provides thin Python bindings returning scikit-learn-compatible dictionaries,
plus ``gbm_step`` (Elith, Leathwick & Hastie 2008) built on native ``falcata.cv`` and ``falcata.train``.
"""

from __future__ import annotations

import contextlib
import ctypes
from dataclasses import dataclass
from itertools import product
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from .basic import (
    _C_API_DTYPE_FLOAT32,
    _C_API_DTYPE_FLOAT64,
    _EMPTY_C_STR,
    Booster,
    Dataset,
    FalcataError,
    _c_str,
    _canonical_sparse,
    _data_from_pandas,
    _is_higher_better,
    _param_dict_to_str,
    _safe_call,
)
from .callback import early_stopping as _early_stopping_cb
from .compat import _is_scipy_spmatrix, pd_DataFrame
from .engine import cv as _cv
from .engine import train as _train
from .libpath import _LIB

__all__ = [
    "GbmStepResult",
    "gbm_step",
    "partial_dependence",
]

_C_API_PDP_METHOD_RECURSION = 0
_C_API_PDP_METHOD_BRUTE = 1


def _unwrap_booster(model: Any) -> Booster:
    if isinstance(model, Booster):
        return model
    if hasattr(model, "booster_"):
        return model.booster_
    raise TypeError(f"Expected a falcata.Booster or fitted FalcataModel estimator, got {type(model).__name__}.")


def _resolve_features(
    booster: Booster,
    features: Union[int, str, Sequence[Union[int, str]]],
) -> Tuple[Tuple[int, ...], Tuple[str, ...]]:
    feat_names = booster.feature_name()
    num_features = booster.num_feature()
    if isinstance(features, (int, np.integer, str)):
        raw_list: Sequence[Union[int, str]] = [features]
    else:
        raw_list = list(features)
    if len(raw_list) < 1 or len(raw_list) > 8:
        raise ValueError(f"features must contain between 1 and 8 features, got {len(raw_list)}.")
    indices: List[int] = []
    names: List[str] = []
    seen = set()
    for item in raw_list:
        if isinstance(item, str):
            try:
                idx = feat_names.index(item)
            except ValueError as exc:
                raise ValueError(f"Feature name {item!r} not found in model feature names.") from exc
        elif isinstance(item, (int, np.integer)):
            idx = int(item)
            if idx < 0:
                idx += num_features
            if idx < 0 or idx >= num_features:
                raise ValueError(f"Feature index {item} out of range [0, {num_features}).")
        else:
            raise TypeError(f"Feature specifier must be int or str, got {type(item).__name__}.")
        if idx in seen:
            raise ValueError(f"Duplicate feature index {idx} in features.")
        seen.add(idx)
        indices.append(idx)
        names.append(feat_names[idx] if idx < len(feat_names) else f"Column_{idx}")
    return tuple(indices), tuple(names)


def _as_dense_array(X: Any) -> np.ndarray:
    if hasattr(X, "to_numpy"):
        arr = X.to_numpy()
    else:
        arr = np.asarray(X)
    if arr.ndim != 2:
        raise ValueError(f"X must be 2-dimensional, got shape {arr.shape}.")
    if arr.dtype == np.float32:
        out = arr if (arr.flags.c_contiguous or arr.flags.f_contiguous) else np.ascontiguousarray(arr, dtype=np.float32)
    else:
        out = (
            arr
            if (arr.dtype == np.float64 and (arr.flags.c_contiguous or arr.flags.f_contiguous))
            else np.ascontiguousarray(arr, dtype=np.float64)
        )
    return out


def _build_grid_1d(col: np.ndarray, grid_resolution: int, percentiles: Tuple[float, float]) -> np.ndarray:
    finite = col[np.isfinite(col)]
    if finite.size == 0:
        raise ValueError("Cannot construct partial dependence grid from an all-NaN/Inf feature column.")
    uniq = np.unique(finite)
    if uniq.size <= grid_resolution:
        return uniq.astype(np.float64, copy=False)
    lo_q, hi_q = float(percentiles[0]) * 100.0, float(percentiles[1]) * 100.0
    if not (0.0 <= lo_q < hi_q <= 100.0):
        raise ValueError(f"percentiles must satisfy 0 <= low < high <= 1, got {percentiles}.")
    lo, hi = np.percentile(finite, [lo_q, hi_q])
    if lo == hi:
        return np.array([float(lo)], dtype=np.float64)
    return np.linspace(float(lo), float(hi), int(grid_resolution), dtype=np.float64)


def partial_dependence(
    model: Any,
    features: Union[int, str, Sequence[Union[int, str]]],
    X: Optional[Any] = None,
    *,
    grid_values: Optional[Sequence[Sequence[float]]] = None,
    grid_resolution: int = 100,
    percentiles: Tuple[float, float] = (0.05, 0.95),
    method: str = "auto",
    raw_score: Optional[bool] = None,
    sample_weight: Optional[np.ndarray] = None,
    start_iteration: int = 0,
    num_iteration: Optional[int] = None,
    device: str = "auto",
    gpu_device_id: Optional[int] = None,
    num_threads: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute 1D, 2D, or k-D partial dependence using Falcata's native C++/CUDA engine.

    Parameters
    ----------
    model : Booster or fitted FalcataModel
        Trained Falcata model (GBDT, Random Forest, multiclass, multi-target, etc.).
    features : int, str, or sequence of int/str
        1 to 8 target features (indices or feature names) for 1D, 2D, or k-D PDP.
    X : array-like of shape (n_samples, n_features), optional
        Background matrix. Required when ``method='brute'`` or when ``grid_values`` is omitted.
    grid_values : sequence of 1D arrays, optional
        Explicit per-feature grid points. If omitted, inferred from ``X`` using
        ``grid_resolution`` and ``percentiles`` (matching scikit-learn).
    grid_resolution : int, default=100
        Maximum number of evenly-spaced grid points per continuous feature when ``grid_values`` is None.
    percentiles : tuple of (float, float), default=(0.05, 0.95)
        Lower and upper quantiles used to bound automatic grids.
    method : {'auto', 'recursion', 'brute'}, default='auto'
        - ``'recursion'``: Friedman (2001) exact weighted-tree traversal (margin space, no ``X`` pass).
        - ``'brute'``: Exact zero-copy empirical average over ``X`` (supports raw margin or response).
        - ``'auto'``: Uses ``'recursion'`` when ``raw_score`` is True or None, else ``'brute'``.
    raw_score : bool, optional
        If True, compute PDP in raw margin space; if False, apply model output transform
        (e.g. probability, exp rate). Defaults to True for ``'recursion'`` and False for ``'brute'``.
        For random forests, raw scores are the average over the trees with ``'recursion'``, and their sum with
        ``'brute'``, as in ``predict(raw_score=True)``.
    sample_weight : array-like of shape (n_samples,), optional
        Non-negative observation weights for ``method='brute'``.
    start_iteration : int, default=0
        First boosting iteration (0-based).
    num_iteration : int, optional
        Number of iterations to include (None or <= 0 uses all remaining iterations).
    device : {'auto', 'cpu', 'cuda', 'metal'}, default='auto'
        Execution backend.
    gpu_device_id : int, optional
        CUDA device ID when ``device='cuda'``.
    num_threads : int, optional
        OpenMP thread count when running on CPU.

    Returns
    -------
    dict
        Dictionary matching ``sklearn.inspection.partial_dependence``:
        - ``'grid_values'``: list of 1D ``np.ndarray`` of grid points per target feature.
        - ``'average'``: ``np.ndarray`` of shape ``(n_outputs, g_0, g_1, ...)``.
        - ``'feature_indices'``: tuple of integer feature indices.
        - ``'feature_names'``: tuple of feature names.
    """
    booster = _unwrap_booster(model)
    feat_indices, feat_names = _resolve_features(booster, features)
    n_target = len(feat_indices)

    method_lc = method.lower()
    if method_lc not in ("auto", "recursion", "brute"):
        raise ValueError(f"method must be 'auto', 'recursion', or 'brute', got {method!r}.")
    if method_lc == "auto":
        if raw_score is False:
            method_lc = "brute"
        else:
            method_lc = "recursion"
    if raw_score is None:
        raw_score_bool = method_lc == "recursion"
    else:
        raw_score_bool = bool(raw_score)
    if method_lc == "recursion" and not raw_score_bool:
        raise ValueError("method='recursion' only supports raw_score=True; use method='brute' for response-space PDP.")

    X_arr: Optional[np.ndarray] = None
    if X is not None:
        X_arr = _as_dense_array(X)

    grids: List[np.ndarray] = []
    if grid_values is not None:
        if n_target == 1 and len(grid_values) > 0 and np.ndim(grid_values[0]) == 0:
            grids = [np.asarray(grid_values, dtype=np.float64).ravel()]
        else:
            if len(grid_values) != n_target:
                raise ValueError(f"Expected {n_target} grid arrays in grid_values, got {len(grid_values)}.")
            grids = [np.asarray(g, dtype=np.float64).ravel() for g in grid_values]
    else:
        if X_arr is None:
            raise ValueError("Either X or grid_values must be provided to construct the evaluation grid.")
        for idx in feat_indices:
            if idx >= X_arr.shape[1]:
                raise ValueError(f"Feature index {idx} exceeds X.shape[1]={X_arr.shape[1]}.")
            grids.append(_build_grid_1d(X_arr[:, idx], grid_resolution, percentiles))

    grid_shape = tuple(len(g) for g in grids)
    if any(sz == 0 for sz in grid_shape):
        raise ValueError("Each feature grid must contain at least one value.")

    if n_target == 1:
        grid_mat = np.ascontiguousarray(grids[0].reshape(-1, 1), dtype=np.float64)
    else:
        grid_mat = np.ascontiguousarray(np.array(list(product(*grids)), dtype=np.float64))
    n_grid = int(grid_mat.shape[0])

    if method_lc == "brute" and X_arr is None:
        raise ValueError("method='brute' requires background data X.")

    w_arr: Optional[np.ndarray] = None
    if sample_weight is not None:
        if method_lc != "brute":
            raise ValueError("sample_weight is only supported with method='brute'.")
        w_arr = np.ascontiguousarray(sample_weight, dtype=np.float64).ravel()
        assert X_arr is not None
        if w_arr.shape[0] != X_arr.shape[0]:
            raise ValueError(f"sample_weight length ({w_arr.shape[0]}) != X.shape[0] ({X_arr.shape[0]}).")

    dev_lc = device.lower()
    if dev_lc == "metal":
        use_cuda = 2
    elif dev_lc in ("cuda", "gpu"):
        use_cuda = 1
    elif dev_lc == "cpu":
        use_cuda = 0
    elif dev_lc == "auto":
        use_cuda = -1
    else:
        raise ValueError(f"device must be 'auto', 'cpu', 'cuda', or 'metal', got {device!r}.")

    params_dict: Dict[str, Any] = {}
    if gpu_device_id is not None:
        params_dict["gpu_device_id"] = int(gpu_device_id)
    if num_threads is not None:
        params_dict["num_threads"] = int(num_threads)
    param_str = _c_str(_param_dict_to_str(params_dict)) if params_dict else _EMPTY_C_STR

    tf_arr = np.ascontiguousarray(feat_indices, dtype=np.int32)
    n_iter = -1 if num_iteration is None else int(num_iteration)

    # Vector-leaf boosters have num_model_per_iteration()==1 but num_class outputs. Ask the library: params need not
    # hold num_class (objective="ordinal_cdf" sets it from the labels).
    out_num_class = ctypes.c_int(0)
    _safe_call(_LIB.FLC_BoosterGetNumClasses(booster._handle, ctypes.byref(out_num_class)))
    num_out = max(1, int(booster.num_model_per_iteration()), out_num_class.value)

    out_buf = np.empty(n_grid * num_out, dtype=np.float64)
    out_len = ctypes.c_int64(0)

    if method_lc == "brute":
        assert X_arr is not None
        nrow, ncol = X_arr.shape
        is_row_major = 1 if X_arr.flags.c_contiguous else 0
        ptr_data = X_arr.ctypes.data_as(ctypes.c_void_p)
        dtype_code = _C_API_DTYPE_FLOAT32 if X_arr.dtype == np.float32 else _C_API_DTYPE_FLOAT64
    else:
        nrow, ncol, is_row_major = 0, 0, 1
        ptr_data = ctypes.c_void_p(0)
        dtype_code = _C_API_DTYPE_FLOAT64

    w_ptr = (
        w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        if w_arr is not None
        else ctypes.POINTER(ctypes.c_double)()
    )

    _safe_call(
        _LIB.FLC_BoosterPartialDependence(
            booster._handle,
            tf_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int32(n_target),
            grid_mat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int32(n_grid),
            ptr_data,
            ctypes.c_int(dtype_code),
            ctypes.c_int32(nrow),
            ctypes.c_int32(ncol),
            ctypes.c_int(is_row_major),
            w_ptr,
            ctypes.c_int(_C_API_PDP_METHOD_BRUTE if method_lc == "brute" else _C_API_PDP_METHOD_RECURSION),
            ctypes.c_int(1 if raw_score_bool else 0),
            ctypes.c_int(int(start_iteration)),
            ctypes.c_int(n_iter),
            ctypes.c_int(use_cuda),
            param_str,
            ctypes.c_int64(out_buf.size),
            ctypes.byref(out_len),
            out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    )

    written = int(out_len.value)
    actual_out = written // n_grid if n_grid > 0 else num_out
    # Reshape [n_grid, actual_out] -> [actual_out, g_0, g_1, ...] (matching sklearn.inspection.partial_dependence)
    avg = out_buf[:written].reshape(n_grid, actual_out).T.reshape((actual_out,) + grid_shape)
    return {
        "grid_values": grids,
        "average": avg,
        "feature_indices": feat_indices,
        "feature_names": feat_names,
    }


def _explanation_data(booster: Booster, X: Any) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[List[str]]]:
    """Return the matrix the model reads, the values to display when they differ from it, and the column names."""
    if isinstance(X, pd_DataFrame):
        names = [str(col) for col in X.columns]
        numeric = _data_from_pandas(
            data=X, feature_name="auto", categorical_feature="auto", pandas_categorical=booster.pandas_categorical
        )[0]
        has_labels = any(getattr(dtype, "kind", "O") not in "biuf" for dtype in X.dtypes)
        return numeric, (X.to_numpy(dtype=object) if has_labels else None), names
    labels = getattr(X, "column_names", None) or getattr(X, "columns", None)  # pyarrow, polars
    if labels is not None:
        values = _to_host(X)
        if values.dtype == object:  # Arrow booleans and integers with nulls
            with contextlib.suppress(TypeError, ValueError):
                values = values.astype(np.float64)
        return values, None, [str(name) for name in labels]
    return _to_host(X), None, None


def _to_host(values: Any) -> np.ndarray:
    if _is_scipy_spmatrix(values) or hasattr(values, "tocsr"):
        return values.toarray()
    if hasattr(values, "detach"):  # torch
        return values.detach().cpu().numpy()
    if hasattr(values, "__cuda_array_interface__"):  # predict() needs CuPy for these too
        import cupy  # noqa: PLC0415

        return cupy.asnumpy(cupy.asarray(values))
    return np.asarray(values)


def _shap_explanation(
    booster: Booster,
    X: Any,
    *,
    predict: Callable[..., Any],
    cuda_predict: Optional[Callable[..., Optional[np.ndarray]]] = None,
    start_iteration: int = 0,
    num_iteration: Optional[int] = None,
    output_names: Optional[Iterable[Any]] = None,
    derived_from: Optional[np.ndarray] = None,
    display_X: Optional[Any] = None,
    **kwargs: Any,
) -> Any:
    """Build the ``shap.Explanation`` of ``predict(X, pred_contrib=True)``, a prediction of ``booster``.

    ``derived_from`` (int32, model input columns x 2) has the two columns of ``display_X`` each column the booster reads was
    derived from; both get half of its contribution, and they are the same column when there is only one.
    """
    try:
        import shap  # noqa: PLC0415
    except ImportError as err:
        raise ImportError("You must install shap to use shap_explanation().") from err

    # besides the other kinds of prediction: options that pred_contrib ignores or that change the number of columns
    for name in (
        "raw_score",
        "pred_leaf",
        "pred_contrib",
        "pred_interactions",
        "offset",
        "exposure",
        "pred_early_stop",
        "predict_disable_shape_check",
    ):
        if name in kwargs:
            raise TypeError(f"shap_explanation() does not take {name}")
    if num_iteration is None:
        num_iteration = booster.best_iteration if start_iteration <= 0 else -1
    if _is_scipy_spmatrix(X) or hasattr(X, "tocsr"):
        X = X if getattr(X, "format", "") in ("csr", "csc") else X.tocsr()
        X = _canonical_sparse(X).astype(np.float64)  # sparse contributions have the type of the input

    folded: Optional[np.ndarray] = None
    num_source_cols = 0 if display_X is None else display_X.shape[1]
    if cuda_predict is not None or predict == booster.predict:
        try:
            if cuda_predict is not None:
                folded = cuda_predict(
                    X,
                    start_iteration=start_iteration,
                    num_iteration=num_iteration,
                    derived_from=derived_from,
                    num_source_columns=num_source_cols,
                    **kwargs,
                )
            else:
                folded = booster._predict_contrib_to_input_cuda(
                    X,
                    start_iteration=start_iteration,
                    num_iteration=num_iteration,
                    derived_from=derived_from,
                    num_source_columns=num_source_cols,
                    **kwargs,
                )
        except FalcataError as err:
            message = str(err)
            if "SHAP" not in message and "pred_contrib" not in message:
                raise
            raise FalcataError(
                f"{message} For numeric input, a model-agnostic explainer works instead, for example "
                "shap.PermutationExplainer(model.predict, background)(X), or predict_proba for a classifier."
            ) from err

    num_outputs = booster.num_model_per_iteration()
    if folded is not None:
        nrow = folded.shape[0]
        data, display_data, feature_names = _explanation_data(booster, X)
        expected_cols = (data if display_X is None else display_X).shape[1] + 1
        if folded.shape[2] != expected_cols:
            raise ValueError(
                f"cannot reshape array of size {folded.size} into shape ({nrow},{num_outputs},{expected_cols})"
            )
    else:
        try:
            contrib = predict(
                X, start_iteration=start_iteration, num_iteration=num_iteration, pred_contrib=True, **kwargs
            )
        except FalcataError as err:
            message = str(err)
            if "SHAP" not in message and "pred_contrib" not in message:
                raise
            raise FalcataError(
                f"{message} For numeric input, a model-agnostic explainer works instead, for example "
                "shap.PermutationExplainer(model.predict, background)(X), or predict_proba for a classifier."
            ) from err
        if isinstance(contrib, list):  # one sparse matrix per output
            contrib = np.stack([_to_host(matrix) for matrix in contrib], axis=1)
        contrib = np.ascontiguousarray(_to_host(contrib), dtype=np.float64)

        nrow = contrib.shape[0]
        out_len = ctypes.c_int64(0)
        args: Tuple[Any, ...] = (
            booster._handle,
            contrib.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int64(contrib.size),
            ctypes.c_int64(nrow),
            ctypes.c_int(start_iteration),
            ctypes.c_int(num_iteration),
            None if derived_from is None else derived_from.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int32(num_source_cols),
        )
        _safe_call(_LIB.FLC_BoosterContribToInput(*args, ctypes.c_int64(0), ctypes.byref(out_len), None))
        buffer = np.empty(out_len.value, dtype=np.float64)
        out_ptr = buffer.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        _safe_call(_LIB.FLC_BoosterContribToInput(*args, ctypes.c_int64(buffer.size), ctypes.byref(out_len), out_ptr))
        data, display_data, feature_names = _explanation_data(booster, X)
        folded = buffer.reshape(nrow, num_outputs, (data if display_X is None else display_X).shape[1] + 1)
    values, base_values = folded[:, :, :-1], folded[:, :, -1]
    if num_outputs == 1:
        values, base_values, output_names = values[:, 0], base_values[:, 0], None
    else:
        values = values.transpose(0, 2, 1)
    if output_names is not None:
        output_names = [str(name) for name in output_names]
        if len(output_names) != num_outputs:
            raise ValueError(f"output_names has {len(output_names)} names, the model has {num_outputs} outputs")

    if display_X is not None:
        # the first model column of each input column: a date as its day number, anything else unchanged
        numeric = np.full((nrow, display_X.shape[1]), np.nan)
        for column, sources in reversed(list(enumerate(derived_from))):  # type: ignore[arg-type]
            if sources[0] == sources[1]:
                numeric[:, sources[0]] = data[:, column]
        data, display_data = numeric, display_X.to_numpy(dtype=object)
        feature_names = [str(col) for col in display_X.columns]
    if feature_names is None:
        feature_names = booster.feature_name()[: values.shape[1]]
    return shap.Explanation(
        values=values,
        base_values=base_values,
        data=data,
        display_data=display_data,
        feature_names=feature_names,
        output_names=output_names,
    )


@dataclass
class GbmStepResult:
    """Result of ``gbm_step`` cross-validated tree-count selection and full-data refit."""

    booster: Booster
    best_iteration: int
    one_se_iteration: int
    best_cv_score: float
    best_cv_se: float
    metric_name: str
    cv_trees: np.ndarray
    cv_mean: np.ndarray
    cv_std: np.ndarray
    cv_se: np.ndarray
    n_folds: int
    cv_boosters: Optional[Any] = None


def gbm_step(
    X: Any,
    y: Any,
    params: Optional[Dict[str, Any]] = None,
    *,
    n_folds: int = 10,
    init_trees: int = 50,
    step_size: int = 50,
    max_trees: int = 10000,
    tolerance_method: str = "auto",
    tolerance: float = 0.001,
    stratified: Optional[bool] = None,
    sample_weight: Optional[Any] = None,
    init_score: Optional[Any] = None,
    categorical_feature: Any = "auto",
    seed: int = 0,
    device_type: Optional[str] = None,
    return_cv_boosters: bool = False,
) -> GbmStepResult:
    """Cross-validated step-wise tree-count selection mirroring R ``dismo::gbm.step`` (Elith et al. 2008).

    Evaluates ``n_folds``-fold cross-validation using Falcata's native batched CV engine (CPU or CUDA),
    tracks the mean CV metric and its fold standard error at ``step_size`` milestones from ``init_trees`` up to
    ``max_trees``, stops when the metric ceases to improve (up for metrics such as AUC, down for losses), and
    refits a single final ``Booster`` on the full dataset with ``best_iteration`` trees.
    """
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}.")
    if init_trees < 1 or step_size < 1 or max_trees < init_trees:
        raise ValueError(
            f"Require 1 <= init_trees <= max_trees and step_size >= 1 "
            f"(got init_trees={init_trees}, step_size={step_size}, max_trees={max_trees})."
        )
    if tolerance_method not in ("auto", "fixed"):
        raise ValueError(f"tolerance_method must be 'auto' or 'fixed', got {tolerance_method!r}.")

    cfg: Dict[str, Any] = dict(params) if params is not None else {}
    cfg.setdefault("objective", "binary")
    cfg.setdefault("learning_rate", 0.01)
    cfg.setdefault("max_depth", 5)
    cfg.setdefault("num_leaves", min(31, 1 << int(cfg["max_depth"])) if int(cfg["max_depth"]) > 0 else 31)
    cfg.setdefault("bagging_fraction", 0.75)
    cfg.setdefault("bagging_freq", 1)
    cfg.setdefault("verbosity", -1)
    cfg.setdefault("seed", int(seed))
    if device_type is not None:
        cfg["device_type"] = device_type

    obj = str(cfg.get("objective", "binary")).lower()
    if stratified is None:
        stratified = obj in ("binary", "multiclass", "multiclassova", "cross_entropy")

    if "metric" not in cfg:
        if obj in ("binary", "cross_entropy"):
            cfg["metric"] = "binary_logloss"
        elif obj in ("multiclass", "multiclassova"):
            cfg["metric"] = "multi_logloss"
        elif obj in ("poisson",):
            cfg["metric"] = "poisson"
        elif obj in ("tweedie",):
            cfg["metric"] = "tweedie"
        elif obj in ("gamma",):
            cfg["metric"] = "gamma_deviance"
        else:
            cfg["metric"] = "l2"

    dtrain = Dataset(
        X,
        label=y,
        weight=sample_weight,
        init_score=init_score,
        categorical_feature=categorical_feature,
        free_raw_data=False,
    )

    # Use step_size * 2 patience so step-wise checks never terminate prematurely before checking a full step.
    es_rounds = max(int(step_size) * 2, 10)
    cv_out = _cv(
        cfg,
        dtrain,
        num_boost_round=int(max_trees),
        nfold=int(n_folds),
        stratified=bool(stratified),
        shuffle=True,
        seed=int(seed),
        callbacks=[_early_stopping_cb(stopping_rounds=es_rounds, first_metric_only=True, verbose=False)],
        return_cvbooster=bool(return_cv_boosters),
    )

    cv_boosters = cv_out.pop("cvbooster", None) if return_cv_boosters else None
    mean_keys = [k for k in cv_out if k.endswith("-mean")]
    if not mean_keys:
        raise RuntimeError(f"falcata.cv returned no '-mean' metric series; keys={list(cv_out.keys())}")
    mean_key = mean_keys[0]
    metric_name = mean_key[: -len("-mean")]
    std_key = f"{metric_name}-stdv"

    all_mean = np.asarray(cv_out[mean_key], dtype=np.float64)
    all_std = np.asarray(cv_out.get(std_key, np.zeros_like(all_mean)), dtype=np.float64)
    total_fitted = int(all_mean.shape[0])

    # Evaluate at dismo-style step milestones: init_trees, init_trees + step_size, ...
    milestones = list(range(min(init_trees, total_fitted), total_fitted + 1, int(step_size)))
    if not milestones or milestones[-1] != total_fitted:
        milestones.append(total_fitted)
    step_idx = np.asarray(milestones, dtype=np.int32) - 1
    cv_trees = np.asarray(milestones, dtype=np.int32)
    cv_mean = all_mean[step_idx]
    cv_std = all_std[step_idx]
    cv_se = cv_std / np.sqrt(float(n_folds))

    # Compare the steps by a loss: the metric itself, or its negative where a higher value is better
    higher_better = _is_higher_better(metric_name.split(" ", 1)[-1])
    cv_loss = -cv_mean if higher_better else cv_mean

    # Apply dismo tolerance rule along milestones
    tol_val = (float(tolerance) * abs(float(cv_loss[0]))) if tolerance_method == "auto" else float(tolerance)
    best_step = 0
    for s in range(1, len(cv_loss)):
        if cv_loss[s] < cv_loss[best_step] - tol_val:
            best_step = s
        elif cv_loss[s] < cv_loss[best_step]:
            best_step = s
        else:
            # First step that worsens relative to running minimum ends step-wise expansion if followed by non-improvement
            if s >= best_step + 2:
                break

    # Refine to exact best iteration within [1, cv_trees[best_step]] (or global best across evaluated milestones)
    global_best_step = int(np.argmin(cv_loss))
    best_iter = int(cv_trees[global_best_step])
    best_score = float(cv_mean[global_best_step])
    best_se = float(cv_se[global_best_step])

    # 1-SE rule: smallest milestone whose mean CV metric is within best_se of the best one
    within_1se = np.where(cv_loss <= cv_loss[global_best_step] + best_se)[0]
    one_se_iter = int(cv_trees[int(within_1se[0])]) if within_1se.size > 0 else best_iter

    # Refit single final model on the full dataset with best_iter trees
    full_train = Dataset(
        X,
        label=y,
        weight=sample_weight,
        init_score=init_score,
        categorical_feature=categorical_feature,
    )
    booster = _train(cfg, full_train, num_boost_round=best_iter)

    return GbmStepResult(
        booster=booster,
        best_iteration=best_iter,
        one_se_iteration=one_se_iter,
        best_cv_score=best_score,
        best_cv_se=best_se,
        metric_name=metric_name,
        cv_trees=cv_trees,
        cv_mean=cv_mean,
        cv_std=cv_std,
        cv_se=cv_se,
        n_folds=int(n_folds),
        cv_boosters=cv_boosters,
    )
