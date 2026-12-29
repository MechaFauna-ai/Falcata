# coding: utf-8
"""Scikit-learn wrapper interface for Falcata."""

import copy
import functools
import textwrap
import warnings
import weakref
from inspect import signature
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from .basic import (
    _MULTICLASS_OBJECTIVES,
    Booster,
    Dataset,
    FalcataDeprecationWarning,
    FalcataError,
    _choose_param_value,
    _ConfigAliases,
    _FALCATA_BoosterBestScoreType,
    _FALCATA_CategoricalFeatureConfiguration,
    _FALCATA_EvalFunctionResultType,
    _FALCATA_FeatureNameConfiguration,
    _FALCATA_GroupType,
    _FALCATA_InitScoreType,
    _FALCATA_LabelType,
    _FALCATA_PredictReturnType,
    _FALCATA_WeightType,
    _label_matrix_to_numpy,
    _log_warning,
    _offset_argument,
    _validate_params_if_strict,
)
from .callback import _EvalResultDict, record_evaluation
from .compat import (
    SKLEARN_CHECK_SAMPLE_WEIGHT_HAS_ALLOW_ZERO_WEIGHTS_ARG,
    SKLEARN_INSTALLED,
    FalcataNotFittedError,
    _arrow_dataframe_shape,
    _ArrowCStreamLike,
    _FalcataAssertAllFinite,
    _FalcataCheckClassificationTargets,
    _FalcataCheckSampleWeight,
    _FalcataClassifierBase,
    _FalcataComputeSampleWeight,
    _FalcataCpuCount,
    _FalcataLabelEncoder,
    _FalcataModelBase,
    _FalcataOutlierBase,
    _FalcataRegressorBase,
    _FalcataValidateData,
    _is_arrow_dataframe,
    _sklearn_version,
    pd_DataFrame,
    pd_Series,
)
from .engine import train

if TYPE_CHECKING:
    import scipy.sparse

    from .compat import _sklearn_Tags


__all__ = [
    "FalcataClassifier",
    "FalcataModel",
    "FalcataRanker",
    "FalcataRegressor",
]

# Objective, with its aliases, that fits several quantiles of one label per row, and skips rows without a label.
_MULTI_QUANTILE_OBJECTIVES = {"multi_quantile", "multiquantile", "quantile_multi"}

# Objectives, with their aliases, that fit one output per label column.
_LABEL_MATRIX_OBJECTIVES = {
    "multi_regression",
    "multi_label",
    "multilabel",
    "multi_binary",
    "binary_multi",
}


def _label_column_with_missing(y: Any) -> Optional[np.ndarray]:
    """Return one label per row as a 1-D array if some labels are missing (NaN or null), else None."""
    try:
        column = (
            y.to_numpy(dtype=np.float64, na_value=np.nan) if isinstance(y, pd_Series) else np.asarray(y, np.float64)
        )
    except (TypeError, ValueError):
        return None  # left to the usual checks of y
    if column.ndim == 2 and column.shape[1] == 1:
        column = column[:, 0]
    return column.astype(np.float32) if column.ndim == 1 and np.isnan(column).any() else None


_CACHEABLE_SCALAR_TYPES = (bool, int, float, str)
# Keyed by estimator instance without mutating estimator.__dict__ (required by sklearn check_dict_unchanged).
_PREDICT_PARAMS_CACHE: "weakref.WeakKeyDictionary[Any, Tuple[Any, Dict[str, Any]]]" = weakref.WeakKeyDictionary()


# Computed lazily so importing falcata without lib_falcata.so (e.g. FALCATA_BUILD_DOC=True) still works.
@functools.lru_cache(maxsize=1)
def _predict_skip_aliases() -> "frozenset[str]":
    return frozenset(
        _ConfigAliases.get_by_alias(
            "data",
            "X",
            "raw_score",
            "start_iteration",
            "num_iteration",
            "pred_leaf",
            "pred_contrib",
            "pred_interactions",
        )
    )


@functools.lru_cache(maxsize=1)
def _disable_shape_check_aliases() -> "frozenset[str]":
    return frozenset(_ConfigAliases.get("predict_disable_shape_check"))


_CLASS_PARAM_NAMES_CACHE: Dict[type, Tuple[str, ...]] = {}


def _cached_class_param_names(cls: type) -> Tuple[str, ...]:
    cached = _CLASS_PARAM_NAMES_CACHE.get(cls)
    if cached is not None:
        return cached
    names: List[str] = []
    seen = set()
    for base in cls.__mro__:
        if base is object or "__init__" not in base.__dict__:
            continue
        init_sig = signature(base.__dict__["__init__"])
        for param in init_sig.parameters.values():
            if (
                param.name != "self"
                and param.kind not in (param.VAR_POSITIONAL, param.VAR_KEYWORD)
                and param.name not in seen
            ):
                seen.add(param.name)
                names.append(param.name)
    result = tuple(names)
    _CLASS_PARAM_NAMES_CACHE[cls] = result
    return result


_FALCATA_ScikitMatrixLike = Union[
    List[Union[List[float], List[int]]],
    np.ndarray,
    pd_DataFrame,
    _ArrowCStreamLike,
    "scipy.sparse.spmatrix",
]
_FALCATA_ScikitCustomObjectiveFunction = Union[
    # f(labels, preds)
    Callable[
        [Optional[np.ndarray], np.ndarray],
        Tuple[np.ndarray, np.ndarray],
    ],
    # f(labels, preds, weights)
    Callable[
        [Optional[np.ndarray], np.ndarray, Optional[np.ndarray]],
        Tuple[np.ndarray, np.ndarray],
    ],
    # f(labels, preds, weights, group)
    Callable[
        [Optional[np.ndarray], np.ndarray, Optional[np.ndarray], Optional[np.ndarray]],
        Tuple[np.ndarray, np.ndarray],
    ],
]
_FALCATA_ScikitCustomEvalFunction = Union[
    # f(labels, preds)
    Callable[
        [Optional[np.ndarray], np.ndarray],
        _FALCATA_EvalFunctionResultType,
    ],
    Callable[
        [Optional[np.ndarray], np.ndarray],
        List[_FALCATA_EvalFunctionResultType],
    ],
    # f(labels, preds, weights)
    Callable[
        [Optional[np.ndarray], np.ndarray, Optional[np.ndarray]],
        _FALCATA_EvalFunctionResultType,
    ],
    Callable[
        [Optional[np.ndarray], np.ndarray, Optional[np.ndarray]],
        List[_FALCATA_EvalFunctionResultType],
    ],
    # f(labels, preds, weights, group)
    Callable[
        [Optional[np.ndarray], np.ndarray, Optional[np.ndarray], Optional[np.ndarray]],
        _FALCATA_EvalFunctionResultType,
    ],
    Callable[
        [Optional[np.ndarray], np.ndarray, Optional[np.ndarray], Optional[np.ndarray]],
        List[_FALCATA_EvalFunctionResultType],
    ],
]
_FALCATA_ScikitEvalMetricType = Union[
    str,
    _FALCATA_ScikitCustomEvalFunction,
    List[Union[str, _FALCATA_ScikitCustomEvalFunction]],
]
_FALCATA_ScikitValidSet = Tuple[_FALCATA_ScikitMatrixLike, _FALCATA_LabelType]


def _get_group_from_constructed_dataset(dataset: Dataset) -> Optional[np.ndarray]:
    group = dataset.get_group()
    error_msg = (
        "Estimators in falcata.sklearn should only retrieve query groups from a constructed Dataset. "
        "If you're seeing this message, it's a bug in falcata. Please report it at https://github.com/MechaFauna-ai/Falcata/issues."
    )
    assert group is None or isinstance(group, np.ndarray), error_msg
    return group


def _get_label_from_constructed_dataset(dataset: Dataset, preds: np.ndarray) -> np.ndarray:
    label = dataset.get_label()
    if preds.ndim == 2:
        label_matrix = dataset._get_label_matrix()
        if label_matrix is not None:  # 1-D for multi_quantile
            label = label_matrix
    error_msg = (
        "Estimators in falcata.sklearn should only retrieve labels from a constructed Dataset. "
        "If you're seeing this message, it's a bug in falcata. Please report it at https://github.com/MechaFauna-ai/Falcata/issues."
    )
    assert isinstance(label, np.ndarray), error_msg
    return label


def _get_weight_from_constructed_dataset(dataset: Dataset) -> Optional[np.ndarray]:
    weight = dataset.get_weight()
    error_msg = (
        "Estimators in falcata.sklearn should only retrieve weights from a constructed Dataset. "
        "If you're seeing this message, it's a bug in falcata. Please report it at https://github.com/MechaFauna-ai/Falcata/issues."
    )
    assert weight is None or isinstance(weight, np.ndarray), error_msg
    return weight


class _ObjectiveFunctionWrapper:
    """Proxy class for objective function."""

    def __init__(self, func: _FALCATA_ScikitCustomObjectiveFunction):
        """Construct a proxy class.

        This class transforms objective function to match objective function with signature ``new_func(preds, dataset)``
        as expected by ``falcata.engine.train``.

        Parameters
        ----------
        func : callable
            Expects a callable with following signatures:
            ``func(y_true, y_pred)``,
            ``func(y_true, y_pred, weight)``
            or ``func(y_true, y_pred, weight, group)``
            and returns (grad, hess):

                y_true : numpy 1-D array of shape = [n_samples] or numpy 2-D array of shape = [n_samples, n_targets] (for multi-target regression, NaN = missing)
                    The target values.
                y_pred : numpy 1-D array of shape = [n_samples] or numpy 2-D array of shape = [n_samples, n_classes] (for multi-class task)
                    The predicted values.
                    Predicted values are returned before any transformation,
                    e.g. they are raw margin instead of probability of positive class for binary task.
                weight : numpy 1-D array of shape = [n_samples]
                    The weight of samples. Weights should be non-negative.
                group : numpy 1-D array
                    Group/query data.
                    Only used in the learning-to-rank task.
                    sum(group) = n_samples.
                    For example, if you have a 100-document dataset with ``group = [10, 20, 40, 10, 10, 10]``, that means that you have 6 groups,
                    where the first 10 records are in the first group, records 11-30 are in the second group, records 31-70 are in the third group, etc.
                grad : numpy 1-D array of shape = [n_samples] or numpy 2-D array of shape [n_samples, n_classes] (for multi-class task)
                    The value of the first order derivative (gradient) of the loss
                    with respect to the elements of y_pred for each sample point.
                hess : numpy 1-D array of shape = [n_samples] or numpy 2-D array of shape = [n_samples, n_classes] (for multi-class task)
                    The value of the second order derivative (Hessian) of the loss
                    with respect to the elements of y_pred for each sample point.

        .. note::

            For multi-class task, y_pred is a numpy 2-D array of shape = [n_samples, n_classes],
            and grad and hess should be returned in the same format.
        """
        self.func = func
        self._argc = len(signature(func).parameters)

    def __call__(
        self,
        preds: np.ndarray,
        dataset: Dataset,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Call passed function with appropriate arguments.

        Parameters
        ----------
        preds : numpy 1-D array of shape = [n_samples] or numpy 2-D array of shape = [n_samples, n_classes] (for multi-class task)
            The predicted values.
        dataset : Dataset
            The training dataset.

        Returns
        -------
        grad : numpy 1-D array of shape = [n_samples] or numpy 2-D array of shape = [n_samples, n_classes] (for multi-class task)
            The value of the first order derivative (gradient) of the loss
            with respect to the elements of preds for each sample point.
        hess : numpy 1-D array of shape = [n_samples] or numpy 2-D array of shape = [n_samples, n_classes] (for multi-class task)
            The value of the second order derivative (Hessian) of the loss
            with respect to the elements of preds for each sample point.
        """
        labels = _get_label_from_constructed_dataset(dataset, preds)
        argc = self._argc
        if argc == 2:
            grad, hess = self.func(labels, preds)  # type: ignore[call-arg]
            return grad, hess

        weight = _get_weight_from_constructed_dataset(dataset)
        if argc == 3:
            grad, hess = self.func(labels, preds, weight)  # type: ignore[call-arg]
            return grad, hess

        if argc == 4:
            group = _get_group_from_constructed_dataset(dataset)
            return self.func(labels, preds, weight, group)  # type: ignore[call-arg]

        raise TypeError(f"Self-defined objective function should have 2, 3 or 4 arguments, got {argc}")


class _EvalFunctionWrapper:
    """Proxy class for evaluation function."""

    def __init__(self, func: _FALCATA_ScikitCustomEvalFunction):
        """Construct a proxy class.

        This class transforms evaluation function to match evaluation function with signature ``new_func(preds, dataset)``
        as expected by ``falcata.engine.train``.

        Parameters
        ----------
        func : callable
            Expects a callable with following signatures:
            ``func(y_true, y_pred)``,
            ``func(y_true, y_pred, weight)``
            or ``func(y_true, y_pred, weight, group)``
            and returns (metric_name, metric_value, maximize) or
            list of (metric_name, metric_value, maximize):

                y_true : numpy 1-D array of shape = [n_samples] or numpy 2-D array of shape = [n_samples, n_targets] (for multi-target regression, NaN = missing)
                    The target values.
                y_pred : numpy 1-D array of shape = [n_samples] or numpy 2-D array shape = [n_samples, n_classes] (for multi-class task)
                    The predicted values.
                    In case of custom ``objective``, predicted values are returned before any transformation,
                    e.g. they are raw margin instead of probability of positive class for binary task in this case.
                weight : numpy 1-D array of shape = [n_samples]
                    The weight of samples. Weights should be non-negative.
                group : numpy 1-D array
                    Group/query data.
                    Only used in the learning-to-rank task.
                    sum(group) = n_samples.
                    For example, if you have a 100-document dataset with ``group = [10, 20, 40, 10, 10, 10]``, that means that you have 6 groups,
                    where the first 10 records are in the first group, records 11-30 are in the second group, records 31-70 are in the third group, etc.
                metric_name : str
                    Unique identifier for the metric (e.g. "custom_adjusted_mse").
                metric_value : float
                    Value of the evaluation metric.
                maximize : bool
                    Are higher values better? e.g. ``True`` for AUC and ``False`` for binary error.
        """
        self.func = func
        self._argc = len(signature(func).parameters)

    def __call__(
        self,
        preds: np.ndarray,
        dataset: Dataset,
    ) -> Union[_FALCATA_EvalFunctionResultType, List[_FALCATA_EvalFunctionResultType]]:
        """Call passed function with appropriate arguments.

        Parameters
        ----------
        preds : numpy 1-D array of shape = [n_samples] or numpy 2-D array of shape = [n_samples, n_classes] (for multi-class task)
            The predicted values.
        dataset : Dataset
            The training dataset.

        Returns
        -------
        metric_name : str
            Unique identifier for the metric (e.g. "custom_adjusted_mse").
        metric_value : float
            Value of the evaluation metric.
        maximize : bool
            Are higher values better? e.g. ``True`` for AUC and ``False`` for binary error.
        """
        labels = _get_label_from_constructed_dataset(dataset, preds)
        argc = self._argc
        if argc == 2:
            return self.func(labels, preds)  # type: ignore[call-arg]

        weight = _get_weight_from_constructed_dataset(dataset)
        if argc == 3:
            return self.func(labels, preds, weight)  # type: ignore[call-arg]

        if argc == 4:
            group = _get_group_from_constructed_dataset(dataset)
            return self.func(labels, preds, weight, group)  # type: ignore[call-arg]

        raise TypeError(f"Self-defined eval function should have 2, 3 or 4 arguments, got {argc}")


# documentation templates for FalcataModel methods are shared between the classes in
# this module and those in the ``dask`` module

_lgbmmodel_doc_fit = """
    Build a gradient boosting model from the training set (X, y).

    Parameters
    ----------
    X : {X_shape}
        Input feature matrix.
    y : {y_shape}
        The target values (class labels in classification, real numbers in regression).
    sample_weight : {sample_weight_shape}
        Weights of training data. Weights should be non-negative.
    init_score : {init_score_shape}
        Init score of training data.
    group : {group_shape}
        Group/query data.
        Only used in the learning-to-rank task.
        sum(group) = n_samples.
        For example, if you have a 100-document dataset with ``group = [10, 20, 40, 10, 10, 10]``, that means that you have 6 groups,
        where the first 10 records are in the first group, records 11-30 are in the second group, records 31-70 are in the third group, etc.
    eval_set : list or None, optional (default=None)
        .. deprecated:: 1.0.0
            A list of (X, y) tuple pairs to use as validation sets.
            Use ``eval_X`` and ``eval_y`` instead.
    eval_names : list of str, or None, optional (default=None)
        Unique identifiers for each evaluation dataset.
        Should be the same length as ``eval_set`` / ``eval_X``.
    eval_sample_weight : {eval_sample_weight_shape}
        Weights of eval data. Weights should be non-negative.
    eval_class_weight : list or None, optional (default=None)
        Class weights of eval data.
    eval_init_score : {eval_init_score_shape}
        Init score of eval data.
    eval_group : {eval_group_shape}
        Group data of eval data.
    eval_metric : str, callable, list or None, optional (default=None)
        If str, it should be a built-in evaluation metric to use.
        If callable, it should be a custom evaluation metric, see note below for more details.
        If list, it can be a list of built-in metrics, a list of custom evaluation metrics, or a mix of both.
        In either case, the ``metric`` from the model parameters will be evaluated and used as well.
        Default: 'l2' for FalcataRegressor, 'logloss' for FalcataClassifier, 'ndcg' for FalcataRanker.
    feature_name : list of str, or 'auto', optional (default='auto')
        Feature names.
        If 'auto' and data is pandas DataFrame, data columns names are used.
    categorical_feature : list of str or int, or 'auto', optional (default='auto')
        Categorical features.
        If list of int, interpreted as indices.
        If list of str, interpreted as feature names (need to specify ``feature_name`` as well).
        If 'auto' and data is pandas DataFrame, pandas unordered categorical columns are used.
        All values in categorical features will be cast to int32 and thus should be less than int32 max value (2147483647).
        Large values could be memory consuming. Consider using consecutive integers starting from zero.
        All negative values in categorical features will be treated as missing values.
        The output cannot be monotonically constrained with respect to a categorical feature.
        Floating point numbers in categorical features will be rounded towards 0.
    callbacks : list of callable, or None, optional (default=None)
        List of callback functions that are applied at each iteration.
        See Callbacks in Python API for more information.
    init_model : str, pathlib.Path, Booster, FalcataModel or None, optional (default=None)
        Filename of Falcata model, Booster instance or FalcataModel instance used for continue training.
    eval_X : {X_shape}, or tuple of such inputs, or None, optional (default=None)
        Feature matrix or tuple thereof, e.g. ``(X_val0, X_val1)``, to use as validation sets.
    eval_y : {y_shape}, or tuple of such inputs, or None, optional (default=None)
        Target values or tuple thereof, e.g. ``(y_val0, y_val1)``, to use as validation sets.

    Returns
    -------
    self : FalcataModel
        Returns self.
    """

_lgbmmodel_doc_custom_eval_note = """
    Note
    ----
    Custom eval function expects a callable with following signatures:
    ``func(y_true, y_pred)``, ``func(y_true, y_pred, weight)`` or
    ``func(y_true, y_pred, weight, group)``
    and returns (metric_name, metric_value, maximize) or
    list of (metric_name, metric_value, maximize):

        y_true : numpy 1-D array of shape = [n_samples]
            The target values.
        y_pred : numpy 1-D array of shape = [n_samples] or numpy 2-D array of shape = [n_samples, n_classes] (for multi-class task)
            The predicted values.
            In case of custom ``objective``, predicted values are returned before any transformation,
            e.g. they are raw margin instead of probability of positive class for binary task in this case.
        weight : numpy 1-D array of shape = [n_samples]
            The weight of samples. Weights should be non-negative.
        group : numpy 1-D array
            Group/query data.
            Only used in the learning-to-rank task.
            sum(group) = n_samples.
            For example, if you have a 100-document dataset with ``group = [10, 20, 40, 10, 10, 10]``, that means that you have 6 groups,
            where the first 10 records are in the first group, records 11-30 are in the second group, records 31-70 are in the third group, etc.
        metric_name : str
            Unique identifier for the metric (e.g. "custom_adjusted_mse").
        metric_value : float
            Value of the evaluation metric.
        maximize : bool
            Are higher values better? e.g. ``True`` for AUC and ``False`` for binary error.
"""

_lgbmmodel_doc_predict = """
    {description}

    Parameters
    ----------
    X : {X_shape}
        Input features matrix.
    raw_score : bool, optional (default=False)
        Whether to predict raw scores.
    start_iteration : int, optional (default=0)
        Start index of the iteration to predict.
        If <= 0, starts from the first iteration.
    num_iteration : int or None, optional (default=None)
        Total number of iterations used in the prediction.
        If None, if the best iteration exists and start_iteration <= 0, the best iteration is used;
        otherwise, all iterations from ``start_iteration`` are used (no limits).
        If <= 0, all iterations from ``start_iteration`` are used (no limits).
    pred_leaf : bool, optional (default=False)
        Whether to predict leaf index.
    pred_contrib : bool, optional (default=False)
        Whether to predict feature contributions using exact Gauss-Legendre Quadrature-TreeSHAP.

        .. note::

            Unlike the shap package, with ``pred_contrib`` we return a matrix with an extra
            column, where the last column is the expected value.
            Pass ``pred_interactions=True`` for native CPU and CUDA exact pairwise SHAP interaction values.

    pred_interactions : bool, optional (default=False)
        Whether to predict exact pairwise SHAP interaction values (shape ``(n_samples, n_features + 1, n_features + 1)``
        or ``(n_samples, n_classes, n_features + 1, n_features + 1)`` for multiclass). Supported on both CPU and
        ``device="cuda"``. Cannot be combined with ``pred_leaf`` or ``pred_contrib``.

    validate_features : bool, optional (default=False)
        If True, ensure that the features used to predict match the ones used to train.
        Used only if data is pandas DataFrame.
    offset : float, array-like or None, optional (default=None)
        One value, or one per row, added once to the raw score before the objective converts it.
        Dask estimators take one value only.
    exposure : float, array-like or None, optional (default=None)
        Positive values: the same as ``offset=log(exposure)``. Specify at most one of the two.
    **kwargs
        Other parameters for the prediction.

    Returns
    -------
    {output_name} : {predicted_result_shape}
        The predicted values.
    X_leaves : {X_leaves_shape}
        If ``pred_leaf=True``, the predicted leaf of every tree for each sample.
    X_SHAP_values : {X_SHAP_values_shape}
        If ``pred_contrib=True``, the feature contributions for each sample.
    """


def _extract_evaluation_meta_data(
    *,
    collection: Optional[Union[Dict[Any, Any], List[Any]]],
    name: str,
    i: int,
) -> Optional[Any]:
    """Try to extract the ith element of one of the ``eval_*`` inputs."""
    if collection is None:
        return None
    elif isinstance(collection, list):
        # It's possible, for example, to pass 3 eval sets through `eval_set`,
        # but only 1 init_score through `eval_init_score`.
        #
        # This if-else accounts for that possibility.
        if len(collection) > i:
            return collection[i]
        else:
            return None
    elif isinstance(collection, dict):
        return collection.get(i, None)
    else:
        raise TypeError(f"{name} should be dict or list")


def _validate_eval_set_Xy(
    *,
    eval_set: Optional[List[_FALCATA_ScikitValidSet]],
    eval_X: Optional[Union[_FALCATA_ScikitMatrixLike, Tuple[_FALCATA_ScikitMatrixLike]]],
    eval_y: Optional[Union[_FALCATA_LabelType, Tuple[_FALCATA_LabelType]]],
) -> Optional[List[_FALCATA_ScikitValidSet]]:
    """Validate eval args.

    Returns
    -------
    eval_set
    """
    if eval_set is not None:
        msg = "The argument 'eval_set' is deprecated, use 'eval_X' and 'eval_y' instead."
        warnings.warn(msg, category=FalcataDeprecationWarning, stacklevel=2)
        if eval_X is not None or eval_y is not None:
            raise ValueError("Specify either 'eval_set' or 'eval_X' and 'eval_y', but not both.")
        if isinstance(eval_set, tuple):
            return [eval_set]
        else:
            return eval_set
    if (eval_X is None) != (eval_y is None):
        raise ValueError("You must specify eval_X and eval_y, not just one of them.")
    if eval_set is None and eval_X is not None:
        if isinstance(eval_X, tuple) != isinstance(eval_y, tuple):
            raise ValueError("If eval_X is a tuple, eval_y must be a tuple of same length, and vice versa.")
        if isinstance(eval_X, tuple) and isinstance(eval_y, tuple):
            if len(eval_X) != len(eval_y):
                raise ValueError("If eval_X is a tuple, eval_y must be a tuple of same length, and vice versa.")
        if isinstance(eval_X, tuple) and isinstance(eval_y, tuple):
            eval_set = list(zip(eval_X, eval_y, strict=True))
        else:
            eval_set = [(eval_X, eval_y)]
    return eval_set


class FalcataModel(_FalcataModelBase):
    """Implementation of the scikit-learn API for Falcata."""

    # columns of the y given to the last fit; a class attribute so that estimators pickled before it existed have it
    _n_targets: int = 1
    # the classes of a classifier while a Dask worker trains it, whose rows may lack some of them
    _all_classes: Optional[np.ndarray] = None

    def __init__(
        self,
        *,
        boosting_type: str = "gbdt",
        num_leaves: int = 31,
        max_depth: int = -1,
        learning_rate: float = 0.1,
        n_estimators: int = 100,
        subsample_for_bin: int = 200000,
        objective: Optional[Union[str, _FALCATA_ScikitCustomObjectiveFunction]] = None,
        class_weight: Optional[Union[Dict, str]] = None,
        min_split_gain: float = 0.0,
        min_child_weight: float = 1e-3,
        min_child_samples: int = 20,
        subsample: float = 1.0,
        subsample_freq: int = 0,
        colsample_bytree: float = 1.0,
        reg_alpha: float = 0.0,
        reg_lambda: float = 0.0,
        random_state: Optional[Union[int, np.random.RandomState, np.random.Generator]] = None,
        n_jobs: Optional[int] = None,
        importance_type: str = "split",
        compression: Optional[str] = None,
        compression_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ):
        r"""Construct a gradient boosting model.

        Parameters
        ----------
        boosting_type : str, optional (default='gbdt')
            'gbdt', traditional Gradient Boosting Decision Tree.
            'dart', Dropouts meet Multiple Additive Regression Trees.
            'rf', Random Forest.
        num_leaves : int, optional (default=31)
            Maximum tree leaves for base learners.
        max_depth : int, optional (default=-1)
            Maximum tree depth for base learners, <=0 means no limit.
            If setting this to a positive value, consider also changing ``num_leaves`` to ``<= 2^max_depth``.
        learning_rate : float, optional (default=0.1)
            Boosting learning rate.
            You can use ``callbacks`` parameter of ``fit`` method to shrink/adapt learning rate
            in training using ``reset_parameter`` callback.
            Note, that this will ignore the ``learning_rate`` argument in training.
        n_estimators : int, optional (default=100)
            Number of boosted trees to fit.
        subsample_for_bin : int, optional (default=200000)
            Number of samples for constructing bins.
        objective : str, callable or None, optional (default=None)
            Specify the learning task and the corresponding learning objective or
            a custom objective function to be used (see note below).
            Default: 'regression' for FalcataRegressor, 'binary' or 'multiclass' for FalcataClassifier, 'lambdarank' for FalcataRanker.
        class_weight : dict, 'balanced' or None, optional (default=None)
            Weights associated with classes in the form ``{class_label: weight}``.
            Use this parameter only for multi-class classification task;
            for binary classification task you may use ``is_unbalance`` or ``scale_pos_weight`` parameters.
            Note, that the usage of all these parameters will result in poor estimates of the individual class probabilities.
            You may want to consider performing probability calibration
            (https://scikit-learn.org/stable/modules/calibration.html) of your model.
            The 'balanced' mode uses the values of y to automatically adjust weights
            inversely proportional to class frequencies in the input data as ``n_samples / (n_classes * np.bincount(y))``.
            If None, all classes are supposed to have weight one.
            Note, that these weights will be multiplied with ``sample_weight`` (passed through the ``fit`` method)
            if ``sample_weight`` is specified.
        min_split_gain : float, optional (default=0.)
            Minimum loss reduction required to make a further partition on a leaf node of the tree.
        min_child_weight : float, optional (default=1e-3)
            Minimum sum of instance weight (Hessian) needed in a child (leaf).
        min_child_samples : int, optional (default=20)
            Minimum number of data needed in a child (leaf).
        subsample : float, optional (default=1.)
            Subsample ratio of the training instance.
        subsample_freq : int, optional (default=0)
            Frequency of subsample, <=0 means no enable.
        colsample_bytree : float, optional (default=1.)
            Subsample ratio of columns when constructing each tree.
        reg_alpha : float, optional (default=0.)
            L1 regularization term on weights.
        reg_lambda : float, optional (default=0.)
            L2 regularization term on weights.
        random_state : int, RandomState object or None, optional (default=None)
            Random number seed.
            If int, this number is used to seed the C++ code.
            If RandomState or Generator object (numpy), a random integer is picked based on its state to seed the C++ code.
            If None, default seeds in C++ code are used.
        n_jobs : int or None, optional (default=None)
            Number of parallel threads to use for training (can be changed at prediction time by
            passing it as an extra keyword argument).

            For better performance, it is recommended to set this to the number of physical cores
            in the CPU.

            Negative integers are interpreted as following joblib's formula (n_cpus + 1 + n_jobs), just like
            scikit-learn (so e.g. -1 means using all threads). A value of zero corresponds the default number of
            threads configured for OpenMP in the system. A value of ``None`` (the default) corresponds
            to using the number of physical cores in the system (its correct detection requires
            either the ``joblib`` or the ``psutil`` util libraries to be installed).

        importance_type : str, optional (default='split')
            The type of feature importance to be filled into ``feature_importances_``.
            If 'split', result contains numbers of times the feature is used in a model.
            If 'gain', result contains total gains of splits which use the feature.
        **kwargs
            Other parameters for the model.
            Check https://github.com/MechaFauna-ai/Falcata/blob/master/docs/Parameters.rst for more parameters.

            .. warning::

                \*\*kwargs is not supported in sklearn, it may cause unexpected issues.

        Note
        ----
        A custom objective function can be provided for the ``objective`` parameter.
        In this case, it should have the signature
        ``objective(y_true, y_pred) -> grad, hess``,
        ``objective(y_true, y_pred, weight) -> grad, hess``
        or ``objective(y_true, y_pred, weight, group) -> grad, hess``:

            y_true : numpy 1-D array of shape = [n_samples]
                The target values.
            y_pred : numpy 1-D array of shape = [n_samples] or numpy 2-D array of shape = [n_samples, n_classes] (for multi-class task)
                The predicted values.
                Predicted values are returned before any transformation,
                e.g. they are raw margin instead of probability of positive class for binary task.
            weight : numpy 1-D array of shape = [n_samples]
                The weight of samples. Weights should be non-negative.
            group : numpy 1-D array
                Group/query data.
                Only used in the learning-to-rank task.
                sum(group) = n_samples.
                For example, if you have a 100-document dataset with ``group = [10, 20, 40, 10, 10, 10]``, that means that you have 6 groups,
                where the first 10 records are in the first group, records 11-30 are in the second group, records 31-70 are in the third group, etc.
            grad : numpy 1-D array of shape = [n_samples] or numpy 2-D array of shape = [n_samples, n_classes] (for multi-class task)
                The value of the first order derivative (gradient) of the loss
                with respect to the elements of y_pred for each sample point.
            hess : numpy 1-D array of shape = [n_samples] or numpy 2-D array of shape = [n_samples, n_classes] (for multi-class task)
                The value of the second order derivative (Hessian) of the loss
                with respect to the elements of y_pred for each sample point.

        For multi-class task, y_pred is a numpy 2-D array of shape = [n_samples, n_classes],
        and grad and hess should be returned in the same format.
        """
        if not SKLEARN_INSTALLED:
            raise FalcataError(
                "scikit-learn is required for falcata.sklearn. "
                "You must install scikit-learn and restart your session to use this module."
            )

        self.boosting_type = boosting_type
        self.objective = objective
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.subsample_for_bin = subsample_for_bin
        self.min_split_gain = min_split_gain
        self.min_child_weight = min_child_weight
        self.min_child_samples = min_child_samples
        self.subsample = subsample
        self.subsample_freq = subsample_freq
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.importance_type = importance_type
        self.compression = compression
        self.compression_kwargs = compression_kwargs
        self._Booster: Optional[Booster] = None
        self._compressed_model: Optional[Any] = None
        self._compression_spec: Optional[Tuple[str, Dict[str, Any]]] = None
        self._evals_result: _EvalResultDict = {}
        self._best_score: _FALCATA_BoosterBestScoreType = {}
        self._best_iteration: int = -1
        self._other_params: Dict[str, Any] = {}
        self._objective = objective
        self.class_weight = class_weight
        self._class_weight: Optional[Union[Dict, str]] = None
        self._class_map: Optional[Dict[int, int]] = None
        self._fitted_with_feature_names: bool = False
        self._n_features: int = -1
        self._n_features_in: int = -1
        self._classes: Optional[np.ndarray] = None
        self._n_classes: int = -1
        self.set_params(**kwargs)

    # scikit-learn 1.6 introduced an __sklearn__tags() method intended to replace _more_tags().
    # _more_tags() can be removed whenever falcata's minimum supported scikit-learn version
    # is >=1.6.
    # ref: https://github.com/lightgbm-org/LightGBM/pull/6651
    def _more_tags(self) -> Dict[str, Any]:
        check_sample_weight_str = (
            "In Falcata, setting a sample's weight to 0 can produce a different result than omitting the sample. "
            "Such samples intentionally still affect count-based measures like 'min_data_in_leaf' "
            "(https://github.com/lightgbm-org/LightGBM/issues/5626#issuecomment-1712706678) and the estimated distribution "
            "of features for Dataset construction (see https://github.com/lightgbm-org/LightGBM/issues/5553)."
        )
        # "check_sample_weight_equivalence" can be removed when falcata's
        # minimum supported scikit-learn version is at least 1.6
        # ref: https://github.com/scikit-learn/scikit-learn/pull/30137
        xfail_checks = {
            "check_no_attributes_set_in_init": (
                "scikit-learn incorrectly asserts that private attributes "
                "cannot be set in __init__: "
                "(see https://github.com/lightgbm-org/LightGBM/issues/2628)"
            ),
            "check_all_zero_sample_weights_error": (
                "Beginning in scikit-learn 1.9, by default estimators are expected to reject "
                "sample weight arrays that are all-0. Falcata intentionally accepts such arrays. "
                "Falcata supports some operations where training on an all-0-weight input could make sense, "
                "like batch updates with training continuation or manual model creation with forced splits."
            ),
            "check_sample_weight_equivalence": check_sample_weight_str,
            "check_sample_weight_equivalence_on_dense_data": check_sample_weight_str,
            "check_sample_weight_equivalence_on_sparse_data": check_sample_weight_str,
        }
        # "check_decision_proba_consistency" can be removed when falcata's
        # minimum supported scikit-learn version is at least 1.2
        sklearn_major, sklearn_minor, *_ = _sklearn_version.split(".")
        if (int(sklearn_major), int(sklearn_minor)) < (1, 2):
            xfail_checks["check_decision_proba_consistency"] = (
                "decision_function() returns raw margins while predict_proba() applies sigmoid in C++ "
                "independently, causing different tie structures after rounding. "
                "scikit-learn >= 1.2 relaxed this check to accept monotonically consistent scores."
            )
        return {
            "allow_nan": True,
            "X_types": ["2darray", "sparse", "1dlabels"],
            "_xfail_checks": xfail_checks,
        }

    @staticmethod
    def _update_sklearn_tags_from_dict(
        *,
        tags: "_sklearn_Tags",
        tags_dict: Dict[str, Any],
    ) -> "_sklearn_Tags":
        """Update ``sklearn.utils.Tags`` inherited from ``scikit-learn`` base classes.

        ``scikit-learn`` 1.6 introduced a dataclass-based interface for estimator tags.
        ref: https://github.com/scikit-learn/scikit-learn/pull/29677

        This method handles updating that instance based on the value in ``self._more_tags()``.
        """
        tags.input_tags.allow_nan = tags_dict["allow_nan"]
        tags.input_tags.sparse = "sparse" in tags_dict["X_types"]
        tags.target_tags.one_d_labels = "1dlabels" in tags_dict["X_types"]
        tags.target_tags.multi_output = tags_dict.get("multioutput", False)
        return tags

    def __sklearn_tags__(self) -> Optional["_sklearn_Tags"]:
        # _FalcataModelBase.__sklearn_tags__() cannot be called unconditionally,
        # because that method isn't defined for scikit-learn<1.6
        if not hasattr(_FalcataModelBase, "__sklearn_tags__"):
            err_msg = (
                "__sklearn_tags__() should not be called when using scikit-learn<1.6. "
                f"Detected version: {_sklearn_version}"
            )
            raise AttributeError(err_msg)

        # take whatever tags are provided by BaseEstimator, then modify
        # them with Falcata-specific values
        return self._update_sklearn_tags_from_dict(
            tags=super().__sklearn_tags__(),
            tags_dict=self._more_tags(),
        )

    def __sklearn_is_fitted__(self) -> bool:
        return getattr(self, "fitted_", False)

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        """Get parameters for this estimator.

        Parameters
        ----------
        deep : bool, optional (default=True)
            If True, will return the parameters for this estimator and
            contained subobjects that are estimators.

        Returns
        -------
        params : dict
            Parameter names mapped to their values.
        """
        # Based on: https://github.com/dmlc/xgboost/blob/bd92b1c9c0db3e75ec3dfa513e1435d518bb535d/python-package/xgboost/sklearn.py#L941
        # which was based on: https://stackoverflow.com/questions/59248211
        #
        # `get_params()` flows like this:
        #
        # 0. Get parameters in subclass (self.__class__) first, by using inspect.
        # 1. Get parameters in all parent classes (especially `FalcataModel`).
        # 2. Get whatever was passed via `**kwargs`.
        # 3. Merge them.
        #
        # This needs to accommodate being called recursively in the following
        # inheritance graphs (and similar for classification and ranking):
        #
        #   DaskFalcataRegressor -> FalcataRegressor     -> FalcataModel -> BaseEstimator
        #   (custom subclass) -> FalcataRegressor     -> FalcataModel -> BaseEstimator
        #                        FalcataRegressor     -> FalcataModel -> BaseEstimator
        #                        (custom subclass) -> FalcataModel -> BaseEstimator
        #                                             FalcataModel -> BaseEstimator
        #
        params = super().get_params(deep=deep)
        cp = copy.copy(self)
        # If the immediate parent defines get_params(), use that.
        if callable(getattr(cp.__class__.__bases__[0], "get_params", None)):
            cp.__class__ = cp.__class__.__bases__[0]
        # Otherwise, skip it and assume the next class will have it.
        # This is here primarily for cases where the first class in MRO is a scikit-learn mixin.
        else:
            cp.__class__ = cp.__class__.__bases__[1]
        params.update(cp.__class__.get_params(cp, deep))
        params.update(self._other_params)
        return params

    def __copy__(self) -> "FalcataModel":
        """Shallow-copy without triggering pickle/recompression of non-picklable compressed models."""
        cls = self.__class__
        cp = cls.__new__(cls)
        cp.__dict__.update(self.__dict__)
        if "_other_params" in self.__dict__ and isinstance(self._other_params, dict):
            cp._other_params = self._other_params.copy()
        return cp

    def set_params(self, **params: Any) -> "FalcataModel":
        """Set the parameters of this estimator.

        Parameters
        ----------
        **params
            Parameter names with their new values.

        Returns
        -------
        self : object
            Returns self.
        """
        for key, value in params.items():
            setattr(self, key, value)
            if hasattr(self, f"_{key}"):
                setattr(self, f"_{key}", value)
            self._other_params[key] = value
        return self

    def _process_params(self, stage: str) -> Dict[str, Any]:
        """Process the parameters of this estimator based on its type, parameter aliases, etc.

        Parameters
        ----------
        stage : str
            Name of the stage (can be ``fit`` or ``predict``) this method is called from.

        Returns
        -------
        processed_params : dict
            Processed parameter names mapped to their values.
        """
        assert stage in {"fit", "predict"}
        params = self.get_params()

        params.pop("objective", None)
        for alias in _ConfigAliases.get("objective"):
            if alias in params:
                obj = params.pop(alias)
                _log_warning(f"Found '{alias}' in params. Will use it instead of 'objective' argument")
                if stage == "fit":
                    self._objective = obj
        soft_labels = isinstance(self, FalcataClassifier) and params.pop("soft_labels", False)
        if stage == "fit" and soft_labels and self._objective is None:
            self._objective = "cross_entropy"  # an objective alias set to None
        if stage == "fit":
            if self._objective is None:
                if isinstance(self, FalcataRegressor):
                    self._objective = "multi_regression" if self._n_targets > 1 else "regression"
                elif isinstance(self, FalcataClassifier):
                    if self._n_classes > 2:
                        self._objective = "multiclass"
                    else:
                        self._objective = "binary"
                elif isinstance(self, FalcataRanker):
                    self._objective = "lambdarank"
                else:
                    raise ValueError("Unknown FalcataModel type.")
        if (
            stage == "fit"
            and isinstance(self, FalcataClassifier)
            and isinstance(self._objective, str)
            and self._objective.lower() in ("ordinal_cdf", "ordinal", "ordinal_regression")
        ):
            raise ValueError(
                f'objective="{self._objective}" predicts tail probabilities, not classes. Use FalcataRegressor.'
            )
        if callable(self._objective):
            if stage == "fit":
                params["objective"] = _ObjectiveFunctionWrapper(self._objective)
            else:
                params["objective"] = "None"
        else:
            params["objective"] = self._objective

        params.pop("importance_type", None)
        params.pop("n_estimators", None)
        params.pop("class_weight", None)
        params.pop("compression", None)
        params.pop("compression_kwargs", None)

        if isinstance(params["random_state"], np.random.RandomState):
            params["random_state"] = params["random_state"].randint(np.iinfo(np.int32).max)
        elif isinstance(params["random_state"], np.random.Generator):
            params["random_state"] = int(params["random_state"].integers(np.iinfo(np.int32).max))
        if self._n_classes > 2:
            for alias in _ConfigAliases.get("num_class"):
                params.pop(alias, None)
            params["num_class"] = self._n_classes
        elif self._n_targets > 1:
            for alias in _ConfigAliases.get("num_class"):
                num_class = params.pop(alias, None)
                if num_class is not None and int(num_class) != self._n_targets:
                    raise ValueError(f"{alias}={num_class} does not match the {self._n_targets} columns of y")
            params["num_class"] = self._n_targets
        if hasattr(self, "_eval_at"):
            eval_at = self._eval_at
            for alias in _ConfigAliases.get("eval_at"):
                if alias in params:
                    _log_warning(f"Found '{alias}' in params. Will use it instead of 'eval_at' argument")
                    eval_at = params.pop(alias)
            params["eval_at"] = eval_at

        # register default metric for consistency with callable eval_metric case
        original_metric = self._objective if isinstance(self._objective, str) else None
        if original_metric is None:
            # try to deduce from class instance
            if isinstance(self, FalcataRegressor):
                original_metric = "multi_rmse" if self._n_targets > 1 else "l2"
            elif isinstance(self, FalcataClassifier):
                original_metric = "multi_logloss" if self._n_classes > 2 else "binary_logloss"
            elif isinstance(self, FalcataRanker):
                original_metric = "ndcg"

        # overwrite default metric by explicitly set metric
        params = _choose_param_value("metric", params, original_metric)

        # use joblib conventions for negative n_jobs, just like scikit-learn
        # at predict time, this is handled later due to the order of parameter updates
        if stage == "fit":
            params = _choose_param_value("num_threads", params, self.n_jobs)
            params["num_threads"] = self._process_n_jobs(params["num_threads"])

        return params

    def _process_n_jobs(self, n_jobs: Optional[int]) -> int:
        """Convert special values of n_jobs to their actual values according to the formulas that apply.

        Parameters
        ----------
        n_jobs : int or None
            The original value of n_jobs, potentially having special values such as 'None' or
            negative integers.

        Returns
        -------
        n_jobs : int
            The value of n_jobs with special values converted to actual number of threads.
        """
        if n_jobs is None:
            n_jobs = _FalcataCpuCount(only_physical_cores=True)
        elif n_jobs < 0:
            n_jobs = max(_FalcataCpuCount(only_physical_cores=False) + 1 + n_jobs, 1)
        return n_jobs

    def fit(
        self,
        X: _FALCATA_ScikitMatrixLike,
        y: _FALCATA_LabelType,
        sample_weight: Optional[_FALCATA_WeightType] = None,
        init_score: Optional[_FALCATA_InitScoreType] = None,
        group: Optional[_FALCATA_GroupType] = None,
        eval_set: Optional[List[_FALCATA_ScikitValidSet]] = None,
        eval_names: Optional[List[str]] = None,
        eval_sample_weight: Optional[List[_FALCATA_WeightType]] = None,
        eval_class_weight: Optional[List[float]] = None,
        eval_init_score: Optional[List[_FALCATA_InitScoreType]] = None,
        eval_group: Optional[List[_FALCATA_GroupType]] = None,
        eval_metric: Optional[_FALCATA_ScikitEvalMetricType] = None,
        feature_name: _FALCATA_FeatureNameConfiguration = "auto",
        categorical_feature: _FALCATA_CategoricalFeatureConfiguration = "auto",
        callbacks: Optional[List[Callable]] = None,
        init_model: Optional[Union[str, Path, Booster, "FalcataModel"]] = None,
        *,
        eval_X: Optional[Union[_FALCATA_ScikitMatrixLike, Tuple[_FALCATA_ScikitMatrixLike]]] = None,
        eval_y: Optional[Union[_FALCATA_LabelType, Tuple[_FALCATA_LabelType]]] = None,
        offset: Optional[_FALCATA_InitScoreType] = None,
        exposure: Optional[_FALCATA_InitScoreType] = None,
        eval_offset: Optional[List[_FALCATA_InitScoreType]] = None,
        eval_exposure: Optional[List[_FALCATA_InitScoreType]] = None,
    ) -> "FalcataModel":
        """Docstring is set after definition, using a template."""
        y_matrix = self._check_label_matrix(y)
        params = self._process_params(stage="fit")
        if y_matrix is not None and y_matrix.ndim == 2 and isinstance(self._objective, str):
            if self._objective.strip().lower() not in _LABEL_MATRIX_OBJECTIVES:
                raise ValueError(
                    f"objective='{self._objective}' takes one label per row, but y has {y_matrix.shape[1]} columns"
                )

        # Do not modify original args in fit function
        # Refer to https://github.com/lightgbm-org/LightGBM/pull/2619
        eval_metric_list: List[Union[str, _FALCATA_ScikitCustomEvalFunction]]
        if eval_metric is None:
            eval_metric_list = []
        elif isinstance(eval_metric, list):
            eval_metric_list = copy.deepcopy(eval_metric)
        else:
            eval_metric_list = [copy.deepcopy(eval_metric)]

        # Separate built-in from callable evaluation metrics
        eval_metrics_callable = [_EvalFunctionWrapper(f) for f in eval_metric_list if callable(f)]
        eval_metrics_builtin = [m for m in eval_metric_list if isinstance(m, str)]

        # concatenate metric from params (or default if not provided in params) and eval_metric
        params["metric"] = [params["metric"]] if isinstance(params["metric"], (str, type(None))) else params["metric"]
        params["metric"] = [e for e in eval_metrics_builtin if e not in params["metric"]] + params["metric"]
        params["metric"] = [metric for metric in params["metric"] if metric is not None]

        # Validate parameter keys after sklearn wrapper options are consumed and before Dataset/GPU work.
        _validate_params_if_strict(params)

        _y: Any
        if isinstance(X, pd_DataFrame):
            _X, _y = X, y
            self.n_features_in_ = _X.shape[1]
        elif _is_arrow_dataframe(X):
            _X, _y = X, y
            shape = _arrow_dataframe_shape(X)
            assert shape is not None
            self.n_features_in_ = shape[1]
        elif y_matrix is not None:
            # y was checked above: unlike scikit-learn's own check, that one lets NaN (missing labels) through
            _X, _y = (
                _FalcataValidateData(
                    self,
                    X,
                    y="no_validation",
                    reset=True,
                    accept_sparse=True,
                    ensure_all_finite=False,
                    ensure_min_samples=2,
                ),
                None,
            )
            self.n_features_in_ = _X.shape[1]
        else:
            # NOTE: _FalcataValidateData() is also responsible for setting n_features_in_
            _X, _y = _FalcataValidateData(
                self,
                X,
                y,
                reset=True,
                # allow any input type (this validation is done further down, in lgb.Dataset())
                accept_sparse=True,
                # do not raise an error if Inf of NaN values are found (Falcata handles these internally)
                ensure_all_finite=False,
                # raise an error on 0-row and 1-row inputs
                ensure_min_samples=2,
            )
        if y_matrix is not None:
            if y_matrix.shape[0] != _X.shape[0]:
                raise ValueError(f"y has {y_matrix.shape[0]} rows, but X has {_X.shape[0]} rows")
            _y = y_matrix
        if sample_weight is not None:
            if SKLEARN_CHECK_SAMPLE_WEIGHT_HAS_ALLOW_ZERO_WEIGHTS_ARG:
                sample_weight = _FalcataCheckSampleWeight(sample_weight, _X, allow_all_zero_weights=True)
            else:
                sample_weight = _FalcataCheckSampleWeight(sample_weight, _X)

        if self._class_weight is None:
            self._class_weight = self.class_weight
        if self._class_weight is not None:
            class_sample_weight = _FalcataComputeSampleWeight(self._class_weight, y)
            if sample_weight is None or len(sample_weight) == 0:
                sample_weight = class_sample_weight
            else:
                sample_weight = np.multiply(sample_weight, class_sample_weight)  # type: ignore[arg-type]

        train_set = Dataset(
            data=_X,
            label=_y,
            weight=sample_weight,
            group=group,
            init_score=init_score,
            offset=offset,
            exposure=exposure,
            categorical_feature=categorical_feature,
            feature_name=feature_name,
            params=params,
        )

        valid_sets: List[Dataset] = []
        eval_set = _validate_eval_set_Xy(eval_set=eval_set, eval_X=eval_X, eval_y=eval_y)
        if eval_set is not None:
            # check eval_group (only relevant for ranking tasks)
            if eval_group is not None:
                if len(eval_group) != len(eval_set):
                    raise ValueError(
                        f"Length of eval_group ({len(eval_group)}) not equal to length of eval_set ({len(eval_set)})"
                    )

            for i, valid_data in enumerate(eval_set):
                # reduce cost for prediction training data
                if valid_data[0] is X and valid_data[1] is y:
                    valid_set = train_set
                else:
                    eval_label = valid_data[1]
                    if self._fit_objective_name() in _MULTI_QUANTILE_OBJECTIVES:
                        eval_column = _label_column_with_missing(eval_label)
                        eval_label = eval_label if eval_column is None else eval_column
                    if y_matrix is not None:
                        eval_matrix = _label_matrix_to_numpy(eval_label)
                        eval_targets = 1 if eval_matrix is None else eval_matrix.shape[1]
                        if eval_targets != self._n_targets:
                            raise ValueError(
                                f"The labels of eval_set {i} have {eval_targets} columns, but y has {self._n_targets}"
                            )
                    valid_weight = _extract_evaluation_meta_data(
                        collection=eval_sample_weight,
                        name="eval_sample_weight",
                        i=i,
                    )
                    valid_class_weight = _extract_evaluation_meta_data(
                        collection=eval_class_weight,
                        name="eval_class_weight",
                        i=i,
                    )
                    if valid_class_weight is not None:
                        if isinstance(valid_class_weight, dict) and self._class_map is not None:
                            valid_class_weight = self._encode_class_weight(valid_class_weight, valid_data[1])
                        valid_class_sample_weight = _FalcataComputeSampleWeight(valid_class_weight, valid_data[1])
                        if valid_weight is None or len(valid_weight) == 0:
                            valid_weight = valid_class_sample_weight
                        else:
                            valid_weight = np.multiply(valid_weight, valid_class_sample_weight)
                    valid_init_score = _extract_evaluation_meta_data(
                        collection=eval_init_score,
                        name="eval_init_score",
                        i=i,
                    )
                    valid_offset = _extract_evaluation_meta_data(
                        collection=eval_offset,
                        name="eval_offset",
                        i=i,
                    )
                    valid_exposure = _extract_evaluation_meta_data(
                        collection=eval_exposure,
                        name="eval_exposure",
                        i=i,
                    )
                    valid_group = _extract_evaluation_meta_data(
                        collection=eval_group,
                        name="eval_group",
                        i=i,
                    )
                    valid_set = Dataset(
                        data=valid_data[0],
                        label=eval_label,
                        weight=valid_weight,
                        group=valid_group,
                        init_score=valid_init_score,
                        offset=valid_offset,
                        exposure=valid_exposure,
                        categorical_feature="auto",
                        params=params,
                    )

                valid_sets.append(valid_set)

        if isinstance(init_model, FalcataModel):
            init_model = init_model.booster_

        if callbacks is None:
            callbacks = []
        else:
            callbacks = copy.copy(callbacks)  # don't use deepcopy here to allow non-serializable objects

        evals_result: _EvalResultDict = {}
        callbacks.append(record_evaluation(evals_result))

        self._Booster = train(
            params=params,
            train_set=train_set,
            num_boost_round=self.n_estimators,
            valid_sets=valid_sets,
            valid_names=eval_names,
            feval=eval_metrics_callable,  # type: ignore[arg-type]
            init_model=init_model,
            callbacks=callbacks,
        )

        # This populates the property self.n_features_, the number of features in the fitted model,
        # and so should only be set after fitting.
        #
        # The related property self._n_features_in, which populates self.n_features_in_,
        # is set BEFORE fitting.
        self._n_features = self._Booster.num_feature()

        # This attribute informs self.features_in_, but isn't set until here
        # because Dataset.construct(), called by train(), is responsible for updating it.
        self._fitted_with_feature_names = train_set._has_non_default_feature_names

        self._evals_result = evals_result
        self._best_iteration = self._Booster.best_iteration
        self._best_score = self._Booster.best_score

        self.fitted_ = True

        # free dataset
        self._Booster.free_dataset()
        del train_set, valid_sets
        self._compressed_model = None
        self._compression_spec = None
        if self.compression is not None:
            from .compressor import compress as _compress  # noqa: PLC0415

            comp_kw = dict(self.compression_kwargs or {})
            canon = self.compression.strip().lower().replace("_", "-")
            if canon in ("dynamic", "auto") and "X_sample" not in comp_kw:
                import scipy.sparse  # noqa: PLC0415

                if scipy.sparse.issparse(X):
                    x_any: Any = X
                    x_sparse = x_any.tocsr()
                    comp_kw["X_sample"] = x_sparse[: min(x_sparse.shape[0], 4096)].toarray()
                elif not _is_arrow_dataframe(X):
                    comp_kw["X_sample"] = X
            self._compressed_model = _compress(
                self._Booster,
                method=self.compression,
                **comp_kw,
            )
            saved_kw = {k: v for k, v in comp_kw.items() if k != "X_sample"}
            self._compression_spec = (self.compression, saved_kw)
        return self

    def _fit_objective_name(self) -> Optional[str]:
        """Return the objective ``fit`` will use, also if given under a parameter alias; None if unset or a callable."""
        objective = self.objective
        for alias in _ConfigAliases.get("objective"):
            objective = self._other_params.get(alias, objective)
        return objective.strip().lower() if isinstance(objective, str) else None

    def _encode_class_weight(self, class_weight: Dict[Any, float], encoded_labels: Any) -> Dict[int, float]:
        """Give the keys of ``class_weight`` the numbers of their classes."""
        assert self._class_map is not None
        encoded = {self._class_map[k]: v for k, v in class_weight.items()}
        if self._all_classes is not None:
            # scikit-learn refuses weights of classes that are not in the labels, which this worker may lack
            present = set(np.unique(encoded_labels).tolist())
            encoded = {k: v for k, v in encoded.items() if k in present}
        return encoded

    def _check_label_matrix(self, y: Any) -> Optional[np.ndarray]:
        """Return a ``y`` with several columns, or with missing labels the objective skips; None: the usual checks apply."""
        return None

    def compress(self, method: str, **kwargs: Any) -> Any:
        """Losslessly compress the fitted Booster of this estimator."""
        if not self.__sklearn_is_fitted__():
            raise FalcataNotFittedError("Estimator not fitted, call fit before compressing the model.")
        from .compressor import compress as _compress  # noqa: PLC0415

        self._compressed_model = _compress(self.booster_, method=method, **kwargs)
        saved_kw = {k: v for k, v in kwargs.items() if k != "X_sample"}
        self._compression_spec = (method, saved_kw)
        return self._compressed_model

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        cm = state.get("_compressed_model")
        if cm is not None:
            from .compressor.add import AddModel  # noqa: PLC0415
            from .compressor.auto import AutoCompressedModel  # noqa: PLC0415
            from .compressor.born_again import BornAgainModel  # noqa: PLC0415
            from .compressor.lossless_encoding import LosslessEncodedModel  # noqa: PLC0415

            natively_picklable = (
                isinstance(cm, (AutoCompressedModel, AddModel, LosslessEncodedModel, BornAgainModel))
                and getattr(cm, "_pre_transform", None) is None
            )
            if not natively_picklable:
                state["_compressed_model"] = None
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        if self._compressed_model is None and self._Booster is not None:
            from .compressor import compress as _compress  # noqa: PLC0415

            spec = getattr(self, "_compression_spec", None)
            if spec is not None:
                method, comp_kw = spec
                self._compressed_model = _compress(self._Booster, method=method, **dict(comp_kw))
            elif self.compression is not None:
                comp_kw = {k: v for k, v in (self.compression_kwargs or {}).items() if k != "X_sample"}
                self._compressed_model = _compress(self._Booster, method=self.compression, **comp_kw)

    fit.__doc__ = (
        _lgbmmodel_doc_fit.format(
            X_shape="numpy array, pandas DataFrame, pyarrow Table, polars DataFrame, scipy.sparse, list of lists of int or float of shape = [n_samples, n_features]",
            y_shape="numpy array, pandas DataFrame, pandas Series, list of int or float, pyarrow ChunkedArray or polars Series of shape = [n_samples]",
            sample_weight_shape="numpy array, pandas Series, list of int or float, pyarrow ChunkedArray, polars Series of shape = [n_samples] or None, optional (default=None)",
            init_score_shape="numpy array, pandas DataFrame, pandas Series, list of int or float, list of lists, pyarrow ChunkedArray, pyarrow Table, polars Series, polars DataFrame of shape = [n_samples] or shape = [n_samples * n_classes] (for multi-class task) or shape = [n_samples, n_classes] (for multi-class task) or None, optional (default=None)",
            group_shape="numpy array, pandas Series, pyarrow ChunkedArray, polars Series, list of int or float, or None, optional (default=None)",
            eval_sample_weight_shape="list of array (same types as ``sample_weight`` supports), or None, optional (default=None)",
            eval_init_score_shape="list of array (same types as ``init_score`` supports), or None, optional (default=None)",
            eval_group_shape="list of array (same types as ``group`` supports), or None, optional (default=None)",
        )
        + "\n\n"
        + _lgbmmodel_doc_custom_eval_note
    )

    def _get_base_predict_params(self) -> Dict[str, Any]:
        """Return processed estimator params for ``predict()``, cached when all estimator params are immutable."""
        if type(self).get_params is FalcataModel.get_params and not isinstance(
            self.random_state, (np.random.RandomState, np.random.Generator)
        ):
            param_names = _cached_class_param_names(type(self))
            values: List[Any] = [getattr(self, name, None) for name in param_names]
            other_items = tuple(self._other_params.items()) if self._other_params else ()
            extra = (self._objective, self._n_classes, getattr(self, "_eval_at", None))
            cacheable = all(v is None or isinstance(v, _CACHEABLE_SCALAR_TYPES) for v in values)
            if cacheable and other_items:
                cacheable = all(v is None or isinstance(v, _CACHEABLE_SCALAR_TYPES) for _, v in other_items)
            if cacheable:
                cacheable = all(v is None or isinstance(v, _CACHEABLE_SCALAR_TYPES) for v in extra)
            if cacheable:
                state_key = (tuple(values), other_items, extra)
                try:
                    cached = _PREDICT_PARAMS_CACHE.get(self)
                except TypeError:
                    # Unhashable or non-weakrefable custom estimator subclass: bypass cache.
                    cached = None
                    cacheable = False
                if cacheable and cached is not None and cached[0] == state_key:
                    return cached[1].copy()
                base_params = self._process_params(stage="predict")
                for alias in _predict_skip_aliases():
                    base_params.pop(alias, None)
                if cacheable:
                    try:
                        _PREDICT_PARAMS_CACHE[self] = (state_key, base_params)
                    except TypeError:
                        pass
                return base_params.copy()
        base_params = self._process_params(stage="predict")
        for alias in _predict_skip_aliases():
            base_params.pop(alias, None)
        return base_params

    def predict(
        self,
        X: _FALCATA_ScikitMatrixLike,
        raw_score: bool = False,
        start_iteration: int = 0,
        num_iteration: Optional[int] = None,
        pred_leaf: bool = False,
        pred_contrib: bool = False,
        validate_features: bool = False,
        *,
        pred_interactions: bool = False,
        offset: Optional[Any] = None,
        exposure: Optional[Any] = None,
        **kwargs: Any,
    ) -> _FALCATA_PredictReturnType:
        """Docstring is set after definition, using a template."""
        if not self.__sklearn_is_fitted__():
            raise FalcataNotFittedError("Estimator not fitted, call fit before exploiting the model.")
        # retrieve original params that possibly can be used in both training and prediction
        # and then overwrite them (considering aliases) with params that were passed directly in prediction
        predict_params = self._get_base_predict_params()
        if kwargs:
            for alias in _ConfigAliases.get_by_alias(*kwargs.keys()):
                predict_params.pop(alias, None)
            predict_params.update(kwargs)

        cai = getattr(X, "__cuda_array_interface__", None)
        if cai is not None:
            shape = cai.get("shape")
            if not isinstance(shape, tuple) or len(shape) != 2:
                ndim = len(shape) if isinstance(shape, tuple) else "invalid"
                raise ValueError(f"Expected 2D array, got {ndim}D array instead.")
            if shape[0] < 1:
                raise ValueError(
                    f"Found array with {shape[0]} sample(s) (shape={shape}) while a minimum of 1 is required."
                )
            disable_shape_check = any(bool(predict_params.get(a)) for a in _disable_shape_check_aliases())
            expected_features = getattr(self, "n_features_in_", self._n_features)
            if not disable_shape_check and shape[1] != expected_features:
                raise ValueError(
                    f"X has {shape[1]} features, but {type(self).__name__} is expecting "
                    f"{expected_features} features as input."
                )
        elif (
            type(X) is np.ndarray
            and X.ndim == 2
            and X.shape[0] >= 1
            and X.dtype.kind in ("f", "i", "u", "b")
            and X.shape[1] == getattr(self, "n_features_in_", self._n_features)
            and not hasattr(self, "feature_names_in_")
        ):
            pass
        elif not isinstance(X, pd_DataFrame) and not _is_arrow_dataframe(X):
            X = _FalcataValidateData(
                self,
                X,
                # 'y' being omitted = run scikit-learn's check_array() instead of check_X_y()
                #
                # Prevent scikit-learn from deleting or modifying attributes like 'feature_names_in_' and 'n_features_in_'.
                # These shouldn't be changed at predict() time.
                reset=False,
                # allow any input type (this validation is done further down, in lgb.Dataset())
                accept_sparse=True,
                # do not raise an error if Inf of NaN values are found (Falcata handles these internally)
                ensure_all_finite=False,
                # raise an error on 0-row inputs
                ensure_min_samples=1,
            )

        # number of threads can have values with special meaning which is only applied
        # in the scikit-learn interface, these should not reach the c++ side as-is
        predict_params = _choose_param_value("num_threads", predict_params, self.n_jobs)
        predict_params["num_threads"] = self._process_n_jobs(predict_params["num_threads"])

        if (
            self._compressed_model is not None
            and not pred_leaf
            and not pred_contrib
            and not pred_interactions
            and not validate_features
            and start_iteration == 0
            and num_iteration is None
            and not _is_arrow_dataframe(X)
        ):
            import scipy.sparse  # noqa: PLC0415

            has_early_stop = any(bool(predict_params.get(a)) for a in _ConfigAliases.get("pred_early_stop"))
            if not scipy.sparse.issparse(X) and not has_early_stop:
                comp_pred_kw: Dict[str, Any] = {}
                n_thr = predict_params.get("num_threads", 0)
                if isinstance(n_thr, int) and n_thr > 0:
                    comp_pred_kw["num_threads"] = n_thr
                if "device" in kwargs:
                    comp_pred_kw["device"] = kwargs["device"]
                if offset is not None or exposure is not None:
                    values, is_exposure = _offset_argument(offset, exposure)
                    raw = self._compressed_model.predict(X, raw_score=True, **comp_pred_kw)
                    comp_booster = (
                        self._compressed_model.booster
                        if isinstance(getattr(self._compressed_model, "booster", None), Booster)
                        else self._Booster
                    )
                    assert comp_booster is not None
                    result = comp_booster._apply_offset(
                        raw,
                        values,
                        is_exposure,
                        raw_score,
                        start_iteration=0,
                        num_iteration=None,
                        deterministic=bool(predict_params.get("deterministic")),
                    )
                else:
                    result = self._compressed_model.predict(X, raw_score=raw_score, **comp_pred_kw)
                return result if raw_score else self._ordinal_mean_for_regressor(result)
        if (
            isinstance(self, FalcataRegressor)
            and not (raw_score or pred_leaf or pred_contrib or pred_interactions)
            and offset is None
            and exposure is None
            and self._Booster.ordinal_info() is not None  # type: ignore[union-attr]
        ):
            return self._Booster.predict_ordinal_mean(  # type: ignore[union-attr]
                X,
                start_iteration=start_iteration,
                num_iteration=num_iteration,
                validate_features=validate_features,
                **predict_params,
            )
        result = self._Booster.predict(  # type: ignore[union-attr]
            X,
            raw_score=raw_score,
            start_iteration=start_iteration,
            num_iteration=num_iteration,
            pred_leaf=pred_leaf,
            pred_contrib=pred_contrib,
            pred_interactions=pred_interactions,
            offset=offset,
            exposure=exposure,
            validate_features=validate_features,
            **predict_params,
        )
        if raw_score or pred_leaf or pred_contrib or pred_interactions:
            return result
        return self._ordinal_mean_for_regressor(result)

    def _ordinal_mean_for_regressor(self, result: Any) -> Any:
        """With objective="ordinal_cdf" a regressor predicts y; booster_.predict() has the tail probabilities."""
        if isinstance(self, FalcataRegressor) and self._Booster.ordinal_info() is not None:  # type: ignore[union-attr]
            return self._Booster._ordinal_expected_value(result)  # type: ignore[union-attr]
        return result

    predict.__doc__ = _lgbmmodel_doc_predict.format(
        description="Return the predicted value for each sample.",
        X_shape="numpy array, pandas DataFrame, scipy.sparse, list of lists of int or float of shape = [n_samples, n_features]",
        output_name="predicted_result",
        predicted_result_shape="array-like of shape = [n_samples] or shape = [n_samples, n_classes]",
        X_leaves_shape="array-like of shape = [n_samples, n_trees] or shape = [n_samples, n_trees * n_classes]",
        X_SHAP_values_shape="array-like of shape = [n_samples, n_features + 1] or shape = [n_samples, (n_features + 1) * n_classes] or list with n_classes length of such objects",
    )

    def predict_virtual_ensemble(
        self,
        X: _FALCATA_ScikitMatrixLike,
        virtual_ensembles_count: int = 10,
        predict_type: str = "total_uncertainty",
        start_iteration: int = 0,
        num_iteration: Optional[int] = None,
        raw_score: bool = False,
        validate_features: bool = False,
        device: Optional[str] = None,
        deterministic: Optional[bool] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Predict virtual ensemble members or epistemic/aleatoric uncertainty in a single pass.

        Delegates to :meth:`falcata.Booster.predict_virtual_ensemble`.
        """
        if not self.__sklearn_is_fitted__():
            raise FalcataNotFittedError("Estimator not fitted, call fit before exploiting the model.")
        predict_params = self._get_base_predict_params()
        if kwargs:
            for alias in _ConfigAliases.get_by_alias(*kwargs.keys()):
                predict_params.pop(alias, None)
            predict_params.update(kwargs)
        # Prevent keyword collisions with explicit arguments of Booster.predict_virtual_ensemble.
        for alias in _ConfigAliases.get("device_type", "deterministic"):
            predict_params.pop(alias, None)
        predict_params.pop("device", None)
        predict_params.pop("deterministic", None)
        predict_params = _choose_param_value("num_threads", predict_params, self.n_jobs)
        predict_params["num_threads"] = self._process_n_jobs(predict_params["num_threads"])
        return self._Booster.predict_virtual_ensemble(  # type: ignore[union-attr]
            X,
            virtual_ensembles_count=virtual_ensembles_count,
            predict_type=predict_type,
            start_iteration=start_iteration,
            num_iteration=num_iteration,
            raw_score=raw_score,
            validate_features=validate_features,
            device=device,
            deterministic=deterministic,
            **predict_params,
        )

    @property
    def n_features_(self) -> int:
        """:obj:`int`: The number of features of fitted model."""
        if not self.__sklearn_is_fitted__():
            raise FalcataNotFittedError("No n_features found. Need to call fit beforehand.")
        ctr_info = self._Booster.cat_ctr_pool_info() if self._Booster is not None else None
        if ctr_info is not None:
            return ctr_info[0]
        fp_info = self._Booster.feature_pool_info() if self._Booster is not None else None
        if fp_info is not None:
            return fp_info[0]
        pool_info = self._Booster.oblique_pool_info() if self._Booster is not None else None
        return pool_info[0] if pool_info is not None else self._n_features

    @property
    def n_features_in_(self) -> int:
        """:obj:`int`: The number of features of fitted model."""
        if not self.__sklearn_is_fitted__():
            raise FalcataNotFittedError("No n_features_in found. Need to call fit beforehand.")
        ctr_info = self._Booster.cat_ctr_pool_info() if self._Booster is not None else None
        if ctr_info is not None:
            return ctr_info[0]
        fp_info = self._Booster.feature_pool_info() if self._Booster is not None else None
        if fp_info is not None:
            return fp_info[0]
        pool_info = self._Booster.oblique_pool_info() if self._Booster is not None else None
        return pool_info[0] if pool_info is not None else self._n_features_in

    @n_features_in_.setter
    def n_features_in_(self, value: int) -> None:
        """Set number of features found in passed-in dataset.

        Starting with ``scikit-learn`` 1.6, ``scikit-learn`` expects to be able to directly
        set this property in functions like ``validate_data()``.

        .. note::

            Do not call ``estimator.n_features_in_ = some_int`` or anything else that invokes
            this method. It is only here for compatibility with ``scikit-learn`` validation
            functions used internally in ``falcata``.
        """
        self._n_features_in = value

    @property
    def best_score_(self) -> _FALCATA_BoosterBestScoreType:
        """:obj:`dict`: The best score of fitted model."""
        if not self.__sklearn_is_fitted__():
            raise FalcataNotFittedError("No best_score found. Need to call fit beforehand.")
        return self._best_score

    @property
    def best_iteration_(self) -> int:
        """:obj:`int`: The best iteration of fitted model if ``early_stopping()`` callback has been specified."""
        if not self.__sklearn_is_fitted__():
            raise FalcataNotFittedError(
                "No best_iteration found. Need to call fit with early_stopping callback beforehand."
            )
        return self._best_iteration

    @property
    def objective_(self) -> Union[str, _FALCATA_ScikitCustomObjectiveFunction]:
        """:obj:`str` or :obj:`callable`: The concrete objective used while fitting this model."""
        if not self.__sklearn_is_fitted__():
            raise FalcataNotFittedError("No objective found. Need to call fit beforehand.")
        return self._objective  # type: ignore[return-value]

    @property
    def n_estimators_(self) -> int:
        """:obj:`int`: True number of boosting iterations performed.

        This might be less than parameter ``n_estimators`` if early stopping was enabled or
        if boosting stopped early due to limits on complexity like ``min_gain_to_split``.
        """
        if not self.__sklearn_is_fitted__():
            raise FalcataNotFittedError("No n_estimators found. Need to call fit beforehand.")
        return self._Booster.current_iteration()  # type: ignore

    @property
    def n_iter_(self) -> int:
        """:obj:`int`: True number of boosting iterations performed.

        This might be less than parameter ``n_estimators`` if early stopping was enabled or
        if boosting stopped early due to limits on complexity like ``min_gain_to_split``.
        """
        if not self.__sklearn_is_fitted__():
            raise FalcataNotFittedError("No n_iter found. Need to call fit beforehand.")
        return self._Booster.current_iteration()  # type: ignore

    @property
    def booster_(self) -> Booster:
        """Booster: The underlying Booster of this model."""
        if not self.__sklearn_is_fitted__():
            raise FalcataNotFittedError("No booster found. Need to call fit beforehand.")
        return self._Booster  # type: ignore[return-value]

    def to_lightgbm(self) -> Any:
        """Convert the fitted model to a stock ``lightgbm.Booster``. See ``Booster.to_lightgbm``.

        Returns
        -------
        booster : lightgbm.Booster
            The converted model. For a classifier its ``predict()`` returns probabilities.
        """
        booster = self.booster_
        params = self.get_params()
        early_stop = (params.get(name) for name in _ConfigAliases.get("pred_early_stop"))
        if self._compressed_model is not None or any(
            str(v).strip(" \"'").lower() not in ("", "none", "false", "-") for v in early_stop
        ):
            raise FalcataError(
                "This estimator predicts with a compressed model or with pred_early_stop, a converted model does not. "
                "Use estimator.booster_.to_lightgbm() to convert the full model."
            )
        return booster.to_lightgbm()

    @property
    def evals_result_(self) -> _EvalResultDict:
        """:obj:`dict`: The evaluation results if validation sets have been specified."""
        if not self.__sklearn_is_fitted__():
            raise FalcataNotFittedError("No results found. Need to call fit with eval_set beforehand.")
        return self._evals_result

    @property
    def feature_importances_(self) -> np.ndarray:
        """:obj:`array` of shape = [n_features]: The feature importances (the higher, the more important).

        .. note::

            ``importance_type`` attribute is passed to the function
            to configure the type of importance values to be extracted.
        """
        if not self.__sklearn_is_fitted__():
            raise FalcataNotFittedError("No feature_importances found. Need to call fit beforehand.")
        return self._Booster.feature_importance(importance_type=self.importance_type)  # type: ignore[union-attr]

    def partial_dependence(
        self,
        features: Any,
        X: Optional[Any] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Compute 1D, 2D, or k-D partial dependence using Falcata's native C++/CUDA engine."""
        if not self.__sklearn_is_fitted__():
            raise FalcataNotFittedError("Model must be fitted before calling partial_dependence.")
        from .explain import partial_dependence as _partial_dependence  # noqa: PLC0415

        return _partial_dependence(self, features, X=X, **kwargs)

    def _predict_contrib_to_input_cuda(
        self,
        X: Any,
        *,
        start_iteration: int = 0,
        num_iteration: Optional[int] = None,
        derived_from: Optional[np.ndarray] = None,
        num_source_columns: int = 0,
        validate_features: bool = False,
        **kwargs: Any,
    ) -> Optional[np.ndarray]:
        if not self.__sklearn_is_fitted__():
            raise FalcataNotFittedError("Estimator not fitted, call fit before exploiting the model.")
        if getattr(type(X), "__module__", "").startswith("dask.") or hasattr(self, "client"):
            return None
        is_host_known = (
            type(X) is np.ndarray or isinstance(X, pd_DataFrame) or type(X).__module__.startswith("scipy.sparse")
        )
        cai = None if is_host_known else getattr(X, "__cuda_array_interface__", None)
        device = kwargs.get("device")
        if device == "auto":
            device = None
        # For C_API_PREDICT_CONTRIB, host inputs only run on CUDA when device="cuda" is explicitly requested.
        # Returning early here avoids duplicate _get_base_predict_params() / RNG draws / validation on CPU.
        if cai is None and device != "cuda":
            return None
        predict_params = self._get_base_predict_params()
        if kwargs:
            for alias in _ConfigAliases.get_by_alias(*kwargs.keys()):
                predict_params.pop(alias, None)
            predict_params.update(kwargs)
        if cai is not None:
            shape = cai.get("shape")
            if not isinstance(shape, tuple) or len(shape) != 2:
                ndim = len(shape) if isinstance(shape, tuple) else "invalid"
                raise ValueError(f"Expected 2D array, got {ndim}D array instead.")
            if shape[0] < 1:
                raise ValueError(
                    f"Found array with {shape[0]} sample(s) (shape={shape}) while a minimum of 1 is required."
                )
            disable_shape_check = any(bool(predict_params.get(a)) for a in _disable_shape_check_aliases())
            expected_features = getattr(self, "n_features_in_", self._n_features)
            if not disable_shape_check and shape[1] != expected_features:
                raise ValueError(
                    f"X has {shape[1]} features, but {type(self).__name__} is expecting "
                    f"{expected_features} features as input."
                )
        elif (
            type(X) is np.ndarray
            and X.ndim == 2
            and X.shape[0] >= 1
            and X.dtype.kind in ("f", "i", "u", "b")
            and X.shape[1] == getattr(self, "n_features_in_", self._n_features)
            and not hasattr(self, "feature_names_in_")
        ):
            pass
        elif not isinstance(X, pd_DataFrame) and not _is_arrow_dataframe(X):
            X = _FalcataValidateData(
                self,
                X,
                reset=False,
                accept_sparse=True,
                ensure_all_finite=False,
                ensure_min_samples=1,
            )
        predict_params = _choose_param_value("num_threads", predict_params, self.n_jobs)
        predict_params["num_threads"] = self._process_n_jobs(predict_params["num_threads"])
        return self._Booster._predict_contrib_to_input_cuda(  # type: ignore[union-attr]
            X,
            start_iteration=start_iteration,
            num_iteration=num_iteration,
            derived_from=derived_from,
            num_source_columns=num_source_columns,
            validate_features=validate_features,
            **predict_params,
        )

    def shap_explanation(
        self,
        X: Any,
        start_iteration: int = 0,
        num_iteration: Optional[int] = None,
        **kwargs: Any,
    ) -> Any:
        """Explain predictions as a ``shap.Explanation``, ready for shap's plots (needs the ``shap`` package).

        See :meth:`falcata.Booster.shap_explanation`. ``kwargs`` are passed to ``predict()``. The outputs of a
        multiclass classifier are named after ``classes_`` unless ``output_names`` is given.
        """
        booster = self.booster_
        kwargs.setdefault("output_names", getattr(self, "classes_", None))
        params = self.get_params()
        early_stop = (params.get(name) for name in _ConfigAliases.get("pred_early_stop"))
        if self._compressed_model is not None or any(
            str(v).strip(" \"'").lower() not in ("", "none", "false", "-") for v in early_stop
        ):
            raise FalcataError(
                "This estimator predicts with a compressed model or with pred_early_stop, for which there are no feature "
                "contributions. Use estimator.booster_.shap_explanation(X) to explain the full model."
            )
        from .explain import _shap_explanation  # noqa: PLC0415

        return _shap_explanation(
            booster,
            X,
            predict=self.predict,
            cuda_predict=self._predict_contrib_to_input_cuda,
            start_iteration=start_iteration,
            num_iteration=num_iteration,
            **kwargs,
        )

    @property
    def feature_name_(self) -> List[str]:
        """:obj:`list` of shape = [n_features]: The names of features.

        .. note::

            If input does not contain feature names, they will be added during fitting in the format ``Column_0``, ``Column_1``, ..., ``Column_N``.
        """
        if not self.__sklearn_is_fitted__():
            raise FalcataNotFittedError("No feature_name found. Need to call fit beforehand.")
        return self._Booster.feature_name()  # type: ignore[union-attr]

    @property
    def feature_names_in_(self) -> np.ndarray:
        """:obj:`array` of shape = [n_features]: scikit-learn compatible version of ``.feature_name_``.

        Only available when training data had feature names (e.g. a pandas DataFrame).
        When training was done with data without feature names (e.g. a numpy array),
        accessing this attribute raises ``AttributeError``.
        """
        if not self.__sklearn_is_fitted__():
            raise FalcataNotFittedError("No feature_names_in_ found. Need to call fit beforehand.")
        if not self._fitted_with_feature_names:
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute 'feature_names_in_'. "
                "The training data did not have feature names "
                "(e.g. was a numpy array rather than a pandas DataFrame)."
            )
        return np.array(self.feature_name_)

    @feature_names_in_.deleter
    def feature_names_in_(self) -> None:
        """Intercept calls to delete ``feature_names_in_``.

        Some code paths in ``scikit-learn`` try to delete the ``feature_names_in_`` attribute
        on estimators when a new training dataset that doesn't have features is passed.
        Falcata has custom handling of feature names and has chosen to opt out of this behavior.

        However, that behavior is coupled to ``scikit-learn`` automatically updating
        ``n_features_in_`` in those same code paths, which is necessary for compliance
        with its API (via argument ``reset`` to functions like ``validate_data()`` and
        ``check_array()``).

        .. note::

            Do not call ``del estimator.feature_names_in_`` or anything else that invokes
            this method. It is only here for compatibility with ``scikit-learn`` validation
            functions used internally in ``falcata``.
        """
        pass


class FalcataRegressor(_FalcataRegressorBase, FalcataModel):
    """Falcata regressor."""

    # NOTE: all args from FalcataModel.__init__() are intentionally repeated here for
    #       docs, help(), and tab completion.
    def __init__(
        self,
        *,
        boosting_type: str = "gbdt",
        num_leaves: int = 31,
        max_depth: int = -1,
        learning_rate: float = 0.1,
        n_estimators: int = 100,
        subsample_for_bin: int = 200000,
        objective: Optional[Union[str, _FALCATA_ScikitCustomObjectiveFunction]] = None,
        class_weight: Optional[Union[Dict, str]] = None,
        min_split_gain: float = 0.0,
        min_child_weight: float = 1e-3,
        min_child_samples: int = 20,
        subsample: float = 1.0,
        subsample_freq: int = 0,
        colsample_bytree: float = 1.0,
        reg_alpha: float = 0.0,
        reg_lambda: float = 0.0,
        random_state: Optional[Union[int, np.random.RandomState, np.random.Generator]] = None,
        n_jobs: Optional[int] = None,
        importance_type: str = "split",
        compression: Optional[str] = None,
        compression_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            boosting_type=boosting_type,
            num_leaves=num_leaves,
            max_depth=max_depth,
            learning_rate=learning_rate,
            n_estimators=n_estimators,
            subsample_for_bin=subsample_for_bin,
            objective=objective,
            class_weight=class_weight,
            min_split_gain=min_split_gain,
            min_child_weight=min_child_weight,
            min_child_samples=min_child_samples,
            subsample=subsample,
            subsample_freq=subsample_freq,
            colsample_bytree=colsample_bytree,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            random_state=random_state,
            n_jobs=n_jobs,
            importance_type=importance_type,
            compression=compression,
            compression_kwargs=compression_kwargs,
            **kwargs,
        )

    __init__.__doc__ = FalcataModel.__init__.__doc__

    def _more_tags(self) -> Dict[str, Any]:
        # handle the case where RegressorMixin possibly provides _more_tags()
        if callable(getattr(_FalcataRegressorBase, "_more_tags", None)):
            tags = _FalcataRegressorBase._more_tags(self)
        else:
            tags = {}
        # override those with Falcata-specific preferences
        tags.update(FalcataModel._more_tags(self))
        tags["multioutput"] = True
        return tags

    def __sklearn_tags__(self) -> "_sklearn_Tags":
        return super().__sklearn_tags__()

    def _check_label_matrix(self, y: Any) -> Optional[np.ndarray]:
        matrix = _label_matrix_to_numpy(y)
        if matrix is None and self._fit_objective_name() in _MULTI_QUANTILE_OBJECTIVES:
            matrix = _label_column_with_missing(y)
        self._n_targets = 1 if matrix is None or matrix.ndim == 1 else matrix.shape[1]
        if self.objective is None:
            self._objective = None  # infer it from this y, not from the one of an earlier fit
        if matrix is not None and np.isinf(matrix).any():
            raise ValueError("Input y contains infinity or a value too large for dtype('float32').")
        return matrix

    def score(self, X: Any, y: Any, sample_weight: Any = None) -> float:
        """Return the coefficient of determination R^2 of ``self.predict(X)``.

        Parameters
        ----------
        X : array-like of shape = [n_samples, n_features]
            Test samples.
        y : array-like of shape = [n_samples] or [n_samples, n_targets]
            True values. In a matrix, NaN is a missing label.
        sample_weight : array-like of shape = [n_samples] or None, optional (default=None)
            Sample weights.

        Returns
        -------
        score : float
            R^2, for several targets their unweighted mean. With missing labels, each target is scored on its own
            labelled rows, and targets with fewer than two labels, or only labels of weight 0, are left out.
        """
        matrix = _label_matrix_to_numpy(y, dtype=np.float64)
        if matrix is None or not np.isnan(matrix).any():
            return super().score(X, y, sample_weight=sample_weight)
        from sklearn.metrics import r2_score  # noqa: PLC0415

        pred = np.asarray(self.predict(X))
        if pred.shape != matrix.shape:
            raise ValueError(f"y has shape {matrix.shape}, but the predictions have shape {pred.shape}")
        weight = None if sample_weight is None else np.asarray(sample_weight)
        scores = []
        for target in range(matrix.shape[1]):
            rows = ~np.isnan(matrix[:, target])
            if weight is not None and not np.any(weight[rows]):
                continue
            if np.count_nonzero(rows) >= 2:
                target_weight = None if weight is None else weight[rows]
                scores.append(r2_score(matrix[rows, target], pred[rows, target], sample_weight=target_weight))
        return float(np.mean(scores)) if scores else float("nan")

    def fit(  # type: ignore[override]
        self,
        X: _FALCATA_ScikitMatrixLike,
        y: _FALCATA_LabelType,
        sample_weight: Optional[_FALCATA_WeightType] = None,
        init_score: Optional[_FALCATA_InitScoreType] = None,
        eval_set: Optional[List[_FALCATA_ScikitValidSet]] = None,
        eval_names: Optional[List[str]] = None,
        eval_sample_weight: Optional[List[_FALCATA_WeightType]] = None,
        eval_init_score: Optional[List[_FALCATA_InitScoreType]] = None,
        eval_metric: Optional[_FALCATA_ScikitEvalMetricType] = None,
        feature_name: _FALCATA_FeatureNameConfiguration = "auto",
        categorical_feature: _FALCATA_CategoricalFeatureConfiguration = "auto",
        callbacks: Optional[List[Callable]] = None,
        init_model: Optional[Union[str, Path, Booster, FalcataModel]] = None,
        *,
        eval_X: Optional[Union[_FALCATA_ScikitMatrixLike, Tuple[_FALCATA_ScikitMatrixLike]]] = None,
        eval_y: Optional[Union[_FALCATA_LabelType, Tuple[_FALCATA_LabelType]]] = None,
        offset: Optional[_FALCATA_InitScoreType] = None,
        exposure: Optional[_FALCATA_InitScoreType] = None,
        eval_offset: Optional[List[_FALCATA_InitScoreType]] = None,
        eval_exposure: Optional[List[_FALCATA_InitScoreType]] = None,
    ) -> "FalcataRegressor":
        """Docstring is inherited from the FalcataModel."""
        super().fit(
            X,
            y,
            sample_weight=sample_weight,
            init_score=init_score,
            eval_set=eval_set,
            eval_X=eval_X,
            eval_y=eval_y,
            eval_names=eval_names,
            eval_sample_weight=eval_sample_weight,
            eval_init_score=eval_init_score,
            eval_metric=eval_metric,
            feature_name=feature_name,
            categorical_feature=categorical_feature,
            callbacks=callbacks,
            init_model=init_model,
            offset=offset,
            exposure=exposure,
            eval_offset=eval_offset,
            eval_exposure=eval_exposure,
        )
        return self

    @property
    def negbin_dispersion_(self) -> Optional[float]:
        """Fitted or estimated Negative Binomial size/dispersion parameter ``r``, if applicable."""
        if not self.__sklearn_is_fitted__():
            raise FalcataNotFittedError("Estimator not fitted, call fit before accessing negbin_dispersion_.")
        return self._Booster.negbin_dispersion  # type: ignore[union-attr]

    _base_doc = FalcataModel.fit.__doc__.replace("self : FalcataModel", "self : FalcataRegressor")  # type: ignore
    _base_doc = (
        _base_doc[: _base_doc.find("group :")]  # type: ignore
        + _base_doc[_base_doc.find("eval_set :") :]
    )  # type: ignore
    _base_doc = _base_doc.replace(
        "polars Series of shape = [n_samples]\n",
        "polars Series of shape = [n_samples], or a numpy array, DataFrame or list of lists "
        "of shape = [n_samples, n_targets] (NaN = missing label)\n",
        1,
    )
    _base_doc = _base_doc[: _base_doc.find("eval_class_weight :")] + _base_doc[_base_doc.find("eval_init_score :") :]
    fit.__doc__ = _base_doc[: _base_doc.find("eval_group :")] + _base_doc[_base_doc.find("eval_metric :") :]


# Options that need two classes, or that objective="cross_entropy" ignores, with their neutral values.
_SOFT_LABEL_REFUSED_PARAMS: Dict[str, float] = {
    "is_unbalance": 0.0,
    "scale_pos_weight": 1.0,
    "focal_gamma": 0.0,
    "focal_alpha": -1.0,
    "asl_gamma_neg": 0.0,
    "binary_pos_margin": 0.0,
    "rf_breiman_leaves": 0.0,
    "sigmoid": 1.0,
    "pos_bagging_fraction": 1.0,
    "neg_bagging_fraction": 1.0,
}
_SOFT_LABEL_OBJECTIVES = ("cross_entropy", "xentropy")
# Metrics that split the labels into two classes, so they need 0/1 evaluation labels.
_HARD_LABEL_METRICS = frozenset(
    {"auc", "roc_auc", "average_precision", "pr_auc", "prauc", "ap", "error", "binary_error", "binary_focal", "focal"}
    | {"focal_loss", "binary_logloss", "binary", "fairgbm", "fair_binary"}
)


def _insert_param_doc(doc: Optional[str], param: str) -> str:
    """Insert a parameter before ``**kwargs`` at the indentation of ``doc``, which Python >= 3.13 strips."""
    before, _, after = (doc or "").partition("**kwargs\n")  # doc is None under python -OO
    indent = before.rpartition("\n")[2]
    return before + textwrap.indent(param, indent).lstrip(" ") + indent + "**kwargs\n" + after


def _as_soft_labels(y: Any, name: str) -> np.ndarray:
    """Convert labels to a 1-D float array, refusing anything outside ``[0, 1]``."""
    try:
        arr = np.asarray(y, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"soft_labels=True requires numeric labels in [0, 1], but {name} is not numeric") from exc
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr.ravel()
    if arr.ndim != 1:
        raise ValueError(f"soft_labels=True requires 1-D labels, but {name} has shape {arr.shape}")
    if not np.all((arr >= 0.0) & (arr <= 1.0)):  # also refuses NaN
        raise ValueError(f"soft_labels=True requires every label to be in [0, 1], but {name} has others")
    return arr


class FalcataClassifier(_FalcataClassifierBase, FalcataModel):
    """Falcata classifier."""

    soft_labels: bool = False  # classifiers pickled before the parameter existed do not carry it

    # NOTE: all args from FalcataModel.__init__() are intentionally repeated here for
    #       docs, help(), and tab completion.
    def __init__(
        self,
        *,
        boosting_type: str = "gbdt",
        num_leaves: int = 31,
        max_depth: int = -1,
        learning_rate: float = 0.1,
        n_estimators: int = 100,
        subsample_for_bin: int = 200000,
        objective: Optional[Union[str, _FALCATA_ScikitCustomObjectiveFunction]] = None,
        class_weight: Optional[Union[Dict, str]] = None,
        min_split_gain: float = 0.0,
        min_child_weight: float = 1e-3,
        min_child_samples: int = 20,
        subsample: float = 1.0,
        subsample_freq: int = 0,
        colsample_bytree: float = 1.0,
        reg_alpha: float = 0.0,
        reg_lambda: float = 0.0,
        random_state: Optional[Union[int, np.random.RandomState, np.random.Generator]] = None,
        n_jobs: Optional[int] = None,
        importance_type: str = "split",
        compression: Optional[str] = None,
        compression_kwargs: Optional[Dict[str, Any]] = None,
        soft_labels: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            boosting_type=boosting_type,
            num_leaves=num_leaves,
            max_depth=max_depth,
            learning_rate=learning_rate,
            n_estimators=n_estimators,
            subsample_for_bin=subsample_for_bin,
            objective=objective,
            class_weight=class_weight,
            min_split_gain=min_split_gain,
            min_child_weight=min_child_weight,
            min_child_samples=min_child_samples,
            subsample=subsample,
            subsample_freq=subsample_freq,
            colsample_bytree=colsample_bytree,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            random_state=random_state,
            n_jobs=n_jobs,
            importance_type=importance_type,
            compression=compression,
            compression_kwargs=compression_kwargs,
            **kwargs,
        )
        self.soft_labels = soft_labels

    __init__.__doc__ = _insert_param_doc(
        FalcataModel.__init__.__doc__,
        """\
soft_labels : bool, optional (default=False)
    Train on labels that are probabilities in ``[0, 1]`` with ``objective="cross_entropy"``
    instead of ``"binary"``, which needs hard 0/1 classes.
    ``classes_`` is ``[0, 1]`` and ``predict_proba`` returns the probability of class 1.
    Class weights, focal and asymmetric losses, class-wise bagging and ``sigmoid`` are refused.
    Early stopping uses the cross-entropy; metrics that need classes (``auc``, ``binary_error``, ...)
    and ``score`` work only on evaluation data with hard 0/1 labels.
""",
    )

    def _encode_eval_labels(self, labels: Any) -> Any:
        """Encode evaluation labels like the training labels and refuse labels that training did not have."""
        if np.size(labels) == 0:
            return np.empty(0, dtype=np.int64)  # a Dask worker may have no rows of an evaluation set
        encoded = self._le.transform(labels)
        # LabelEncoder converts to the type of the classes first, which cuts "apple" to "a" and 1.5 to 1
        given = np.asarray(labels).ravel()
        classes = self._le.classes_
        if classes.dtype.kind != "O" and given.dtype.kind == "O":
            given = given.astype(str if classes.dtype.kind == "U" else np.float64)
        if (given.dtype.kind in "biuf") != (classes.dtype.kind in "biuf"):
            given, classes = given.astype(str), classes.astype(str)
        if np.any(classes[encoded] != given):
            raise ValueError("The evaluation labels contain previously unseen labels.")
        return encoded

    def _fit_soft_labels(
        self,
        X: Any,
        y: Any,
        *,
        eval_set: Any,
        eval_X: Any,
        eval_y: Any,
        eval_class_weight: Any,
        eval_metric: Any,
        **kwargs: Any,
    ) -> "FalcataClassifier":
        """Fit ``objective="cross_entropy"`` on labels in ``[0, 1]``, refusing what needs hard classes."""
        params = self.get_params()
        if not isinstance(self.soft_labels, (bool, np.bool_)):
            raise ValueError(f"soft_labels must be True or False, got {self.soft_labels!r}")
        for alias in _ConfigAliases.get("objective"):
            objective = params.get(alias)
            if objective is not None and not (
                isinstance(objective, str) and objective.strip().lower() in _SOFT_LABEL_OBJECTIVES
            ):
                raise ValueError(f"soft_labels=True trains objective='cross_entropy', got {alias}={objective!r}")
        if self.class_weight is not None or eval_class_weight is not None:
            raise ValueError("soft_labels=True does not support class weights; use sample_weight instead")
        for name, neutral in _SOFT_LABEL_REFUSED_PARAMS.items():
            for alias in _ConfigAliases.get(name):
                value = params.get(alias)
                if value is None:
                    continue
                if isinstance(value, str):
                    lowered = value.strip().lower()
                    value = float(lowered == "true") if lowered in ("true", "false") else float(value)
                if float(value) != neutral and not (name == "focal_alpha" and float(value) < 0.0):
                    raise ValueError(
                        f"soft_labels=True does not support {alias}: it needs hard 0/1 classes, or "
                        "objective='cross_entropy' ignores it"
                    )

        y_soft = _as_soft_labels(y, "y")
        pairs = _validate_eval_set_Xy(eval_set=eval_set, eval_X=eval_X, eval_y=eval_y)
        valid_X: Optional[Tuple[Any, ...]] = None
        valid_y: Optional[Tuple[Any, ...]] = None
        if pairs is not None:
            valid_X = tuple(vx for vx, _ in pairs)
            valid_y = tuple(
                y_soft if (vx is X and vy is y) else _as_soft_labels(vy, f"evaluation set {i}")
                for i, (vx, vy) in enumerate(pairs)
            )

        def split_names(value: Any) -> List[Any]:
            """Split comma-separated names and lower them, as the native parser does; keep callables."""
            items = [value] if isinstance(value, str) or callable(value) else list(value or ())
            out: List[Any] = []
            for item in items:
                out.extend([m.strip().lower() for m in item.split(",")] if isinstance(item, str) else [item])
            return [m for m in out if m is not None and m != ""]

        aliases = {"logloss": "cross_entropy", "binary_logloss": "cross_entropy", "multi_logloss": "cross_entropy"}
        aliases.update(error="binary_error", multi_error="binary_error")
        metrics = [aliases.get(m, m) if isinstance(m, str) else m for m in split_names(eval_metric)]
        named = [m for m in metrics if isinstance(m, str)]
        for alias in _ConfigAliases.get("metric"):
            value = params.get(alias)
            named.extend(m for m in split_names(value) if isinstance(m, str))
        hard_metrics = sorted(set(named) & _HARD_LABEL_METRICS)
        # the metric is also evaluated on the training data when that is an evaluation set
        if hard_metrics and any(np.any((v > 0.0) & (v < 1.0)) for v in valid_y or ()):
            raise ValueError(
                f"metric {hard_metrics} needs hard 0/1 labels, but an evaluation set has labels strictly between "
                "0 and 1; use 'cross_entropy', or evaluate on hard labels"
            )

        self._le = _FalcataLabelEncoder().fit(np.array([0, 1]))
        self._classes = self._le.classes_
        self._n_classes = 2
        self._class_map = {0: 0, 1: 1}
        self._class_weight = None
        self._objective = "cross_entropy"
        super().fit(X, y_soft, eval_X=valid_X, eval_y=valid_y, eval_metric=metrics or None, **kwargs)
        return self

    def score(self, X: Any, y: Any, sample_weight: Optional[Any] = None) -> float:
        """Return the accuracy on hard 0/1 labels."""
        if getattr(self, "soft_labels", False):
            labels = _as_soft_labels(y, "y")
            if np.any((labels > 0.0) & (labels < 1.0)):
                raise ValueError(
                    "score() is the accuracy, which needs hard 0/1 labels; compare predict_proba(X)[:, 1] with "
                    "the soft labels instead, for example with falcata.ensemble.eval_oof_loss(..., metric='cross_entropy')"
                )
            y = labels
        return super().score(X, y, sample_weight=sample_weight)

    def _more_tags(self) -> Dict[str, Any]:
        # handle the case where ClassifierMixin possibly provides _more_tags()
        if callable(getattr(_FalcataClassifierBase, "_more_tags", None)):
            tags = _FalcataClassifierBase._more_tags(self)
        else:
            tags = {}
        # override those with Falcata-specific preferences
        tags.update(FalcataModel._more_tags(self))
        return tags

    def __sklearn_tags__(self) -> "_sklearn_Tags":
        tags = super().__sklearn_tags__()
        if tags is not None:
            tags.classifier_tags.multi_class = True
            tags.classifier_tags.multi_label = False
        return tags

    def fit(  # type: ignore[override]
        self,
        X: _FALCATA_ScikitMatrixLike,
        y: _FALCATA_LabelType,
        sample_weight: Optional[_FALCATA_WeightType] = None,
        init_score: Optional[_FALCATA_InitScoreType] = None,
        eval_set: Optional[List[_FALCATA_ScikitValidSet]] = None,
        eval_names: Optional[List[str]] = None,
        eval_sample_weight: Optional[List[_FALCATA_WeightType]] = None,
        eval_class_weight: Optional[List[float]] = None,
        eval_init_score: Optional[List[_FALCATA_InitScoreType]] = None,
        eval_metric: Optional[_FALCATA_ScikitEvalMetricType] = None,
        feature_name: _FALCATA_FeatureNameConfiguration = "auto",
        categorical_feature: _FALCATA_CategoricalFeatureConfiguration = "auto",
        callbacks: Optional[List[Callable]] = None,
        init_model: Optional[Union[str, Path, Booster, FalcataModel]] = None,
        *,
        eval_X: Optional[Union[_FALCATA_ScikitMatrixLike, Tuple[_FALCATA_ScikitMatrixLike]]] = None,
        eval_y: Optional[Union[_FALCATA_LabelType, Tuple[_FALCATA_LabelType]]] = None,
    ) -> "FalcataClassifier":
        """Docstring is inherited from the FalcataModel."""
        # sklearn's check_classification_targets / LabelEncoder route through
        # narwhals in recent versions and raise TypeError on a bare pyarrow
        # Array / ChunkedArray ("Please set `allow_series=True`...") because
        # sklearn does not pass that flag. Convert eagerly to numpy on this
        # side so the downstream sklearn calls see a familiar 1-D array.
        # Detect pyarrow by module (both pa.Array and pa.ChunkedArray live in
        # pyarrow.lib) without importing pyarrow or relying on compat symbols
        # removed by the upstream Arrow PyCapsule refactor.
        if type(y).__module__.split(".", 1)[0] == "pyarrow":
            # np.asarray goes through pyarrow's __array__ and works on both
            # pa.Array and pa.ChunkedArray across every supported pyarrow
            # version (ChunkedArray.to_numpy(zero_copy_only=...) is unavailable
            # on the oldest pyarrow we still test against).
            y = np.asarray(y)
        if getattr(self, "soft_labels", False):
            return self._fit_soft_labels(
                X,
                y,
                sample_weight=sample_weight,
                init_score=init_score,
                eval_set=eval_set,
                eval_names=eval_names,
                eval_sample_weight=eval_sample_weight,
                eval_class_weight=eval_class_weight,
                eval_init_score=eval_init_score,
                eval_metric=eval_metric,
                feature_name=feature_name,
                categorical_feature=categorical_feature,
                callbacks=callbacks,
                init_model=init_model,
                eval_X=eval_X,
                eval_y=eval_y,
            )
        _FalcataAssertAllFinite(y)
        _FalcataCheckClassificationTargets(y)
        self._le = _FalcataLabelEncoder().fit(y if self._all_classes is None else self._all_classes)
        _y = self._le.transform(y)
        self._class_map = dict(zip(self._le.classes_, self._le.transform(self._le.classes_), strict=True))
        if isinstance(self.class_weight, dict):
            self._class_weight = self._encode_class_weight(self.class_weight, _y)

        self._classes = self._le.classes_
        self._n_classes = len(self._classes)  # type: ignore[arg-type]
        if self.objective is None:
            self._objective = None

        # adjust eval metrics to match whether binary or multiclass
        # classification is being performed
        if not callable(eval_metric):
            if isinstance(eval_metric, list):
                eval_metric_list = eval_metric
            elif isinstance(eval_metric, str):
                eval_metric_list = [eval_metric]
            else:
                eval_metric_list = []
            if self.__is_multiclass:
                for index, metric in enumerate(eval_metric_list):
                    if metric in {"logloss", "binary_logloss"}:
                        eval_metric_list[index] = "multi_logloss"
                    elif metric in {"error", "binary_error"}:
                        eval_metric_list[index] = "multi_error"
            else:
                for index, metric in enumerate(eval_metric_list):
                    if metric in {"logloss", "multi_logloss"}:
                        eval_metric_list[index] = "binary_logloss"
                    elif metric in {"error", "multi_error"}:
                        eval_metric_list[index] = "binary_error"
            eval_metric = eval_metric_list

        # do not modify args, as it causes errors in model selection tools
        valid_sets: Optional[List[_FALCATA_ScikitValidSet]] = None
        if eval_set is not None:
            if isinstance(eval_set, tuple):
                eval_set = [eval_set]
            valid_sets = []
            for valid_x, valid_y in eval_set:
                if valid_x is X and valid_y is y:
                    valid_sets.append((valid_x, _y))
                else:
                    valid_sets.append((valid_x, self._encode_eval_labels(valid_y)))
        if eval_X is not None and eval_y is not None:
            if isinstance(eval_y, tuple):
                eval_y = tuple(self._encode_eval_labels(valid_y) for valid_y in eval_y)
            else:
                eval_y = self._encode_eval_labels(eval_y)

        super().fit(
            X,
            _y,
            sample_weight=sample_weight,
            init_score=init_score,
            eval_set=valid_sets,
            eval_names=eval_names,
            eval_X=eval_X,
            eval_y=eval_y,
            eval_sample_weight=eval_sample_weight,
            eval_class_weight=eval_class_weight,
            eval_init_score=eval_init_score,
            eval_metric=eval_metric,
            feature_name=feature_name,
            categorical_feature=categorical_feature,
            callbacks=callbacks,
            init_model=init_model,
        )
        return self

    _base_doc = FalcataModel.fit.__doc__.replace("self : FalcataModel", "self : FalcataClassifier")  # type: ignore
    _base_doc = (
        _base_doc[: _base_doc.find("group :")]  # type: ignore
        + _base_doc[_base_doc.find("eval_set :") :]
    )  # type: ignore
    fit.__doc__ = _base_doc[: _base_doc.find("eval_group :")] + _base_doc[_base_doc.find("eval_metric :") :]

    def predict(
        self,
        X: _FALCATA_ScikitMatrixLike,
        raw_score: bool = False,
        start_iteration: int = 0,
        num_iteration: Optional[int] = None,
        pred_leaf: bool = False,
        pred_contrib: bool = False,
        validate_features: bool = False,
        *,
        pred_interactions: bool = False,
        offset: Optional[Any] = None,
        exposure: Optional[Any] = None,
        **kwargs: Any,
    ) -> _FALCATA_PredictReturnType:
        """Docstring is inherited from the FalcataModel."""
        result = self.predict_proba(
            X=X,
            raw_score=raw_score,
            start_iteration=start_iteration,
            num_iteration=num_iteration,
            pred_leaf=pred_leaf,
            pred_contrib=pred_contrib,
            pred_interactions=pred_interactions,
            validate_features=validate_features,
            offset=offset,
            exposure=exposure,
            **kwargs,
        )
        if callable(self._objective) or raw_score or pred_leaf or pred_contrib or pred_interactions:
            return result
        else:
            if hasattr(result, "__cuda_array_interface__"):
                dev_result: Any = result
                if type(dev_result).__module__.startswith("torch"):
                    class_index = dev_result.argmax(dim=1).cpu().numpy()
                else:
                    class_index = dev_result.argmax(axis=1).get()
            else:
                class_index = np.argmax(result, axis=1)
            return self._le.inverse_transform(class_index)

    predict.__doc__ = FalcataModel.predict.__doc__

    def predict_proba(
        self,
        X: _FALCATA_ScikitMatrixLike,
        raw_score: bool = False,
        start_iteration: int = 0,
        num_iteration: Optional[int] = None,
        pred_leaf: bool = False,
        pred_contrib: bool = False,
        validate_features: bool = False,
        *,
        pred_interactions: bool = False,
        offset: Optional[Any] = None,
        exposure: Optional[Any] = None,
        **kwargs: Any,
    ) -> _FALCATA_PredictReturnType:
        """Docstring is set after definition, using a template."""
        result = super().predict(
            X=X,
            raw_score=raw_score,
            start_iteration=start_iteration,
            num_iteration=num_iteration,
            pred_leaf=pred_leaf,
            pred_contrib=pred_contrib,
            pred_interactions=pred_interactions,
            validate_features=validate_features,
            offset=offset,
            exposure=exposure,
            **kwargs,
        )
        if callable(self._objective) and not (raw_score or pred_leaf or pred_contrib or pred_interactions):
            _log_warning(
                "Cannot compute class probabilities or labels "
                "due to the usage of customized objective function.\n"
                "Returning raw scores instead."
            )
            return result
        elif self.__is_multiclass or raw_score or pred_leaf or pred_contrib or pred_interactions:  # type: ignore [operator]
            return result
        elif hasattr(result, "__cuda_array_interface__"):
            dev_result: Any = result
            mod = type(dev_result).__module__
            if mod.startswith("torch"):
                import torch  # noqa: PLC0415

                return torch.stack((1.0 - dev_result, dev_result), dim=1)
            if mod.startswith("cupy"):
                import cupy  # noqa: PLC0415

                return cupy.stack((1.0 - dev_result, dev_result), axis=1)
            raise TypeError(f"Unsupported device array type for binary predict_proba: {type(dev_result).__name__}")
        else:
            error_msg = (
                "predict() should return np.ndarray when pred_contrib=False. "
                "If you're seeing this message, it's a bug in falcata. Please report it at https://github.com/MechaFauna-ai/Falcata/issues."
            )
            assert isinstance(result, np.ndarray), error_msg
            return np.vstack((1.0 - result, result)).transpose()

    predict_proba.__doc__ = _lgbmmodel_doc_predict.format(
        description="Return the predicted probability for each class for each sample.",
        X_shape="numpy array, pandas DataFrame, scipy.sparse, list of lists of int or float of shape = [n_samples, n_features]",
        output_name="predicted_probability",
        predicted_result_shape="array-like of shape = [n_samples] or shape = [n_samples, n_classes]",
        X_leaves_shape="array-like of shape = [n_samples, n_trees] or shape = [n_samples, n_trees * n_classes]",
        X_SHAP_values_shape="array-like of shape = [n_samples, n_features + 1] or shape = [n_samples, (n_features + 1) * n_classes] or list with n_classes length of such objects",
    )

    def decision_function(
        self,
        X: _FALCATA_ScikitMatrixLike,
        *,
        start_iteration: int = 0,
        num_iteration: Optional[int] = None,
        validate_features: bool = False,
        **kwargs: Any,
    ) -> _FALCATA_PredictReturnType:
        """Return the raw margin score for each sample.

        Parameters
        ----------
        X : numpy array, pandas DataFrame, scipy.sparse, list of lists of int or float of shape = [n_samples, n_features]
            Input features matrix.
        start_iteration : int, optional (default=0)
            Start index of the iteration to predict.
            If <= 0, starts from the first iteration.
        num_iteration : int or None, optional (default=None)
            Total number of iterations used in the prediction.
            If None, if the best iteration exists and start_iteration <= 0, the best iteration is used;
            otherwise, all iterations from ``start_iteration`` are used (no limits).
            If <= 0, all iterations from ``start_iteration`` are used (no limits).
        validate_features : bool, optional (default=False)
            If True, ensure that the features used to predict match the ones used to train.
            Used only if data is pandas DataFrame.
        **kwargs
            Other parameters forwarded to ``predict()``.

        Returns
        -------
        raw_score : array-like of shape = [n_samples] or shape = [n_samples, n_classes]
            The predicted values.
        """
        return super().predict(
            X=X,
            raw_score=True,
            start_iteration=start_iteration,
            num_iteration=num_iteration,
            validate_features=validate_features,
            **kwargs,
        )

    @property
    def classes_(self) -> np.ndarray:
        """:obj:`array` of shape = [n_classes]: The class label array."""
        if not self.__sklearn_is_fitted__():
            raise FalcataNotFittedError("No classes found. Need to call fit beforehand.")
        return self._classes  # type: ignore[return-value]

    @property
    def n_classes_(self) -> int:
        """:obj:`int`: The number of classes."""
        if not self.__sklearn_is_fitted__():
            raise FalcataNotFittedError("No classes found. Need to call fit beforehand.")
        return self._n_classes

    @property
    def __is_multiclass(self) -> bool:
        """:obj:`bool`:  Indicator of whether the classifier is used for multiclass."""
        return self._n_classes > 2 or (isinstance(self._objective, str) and self._objective in _MULTICLASS_OBJECTIVES)


class FalcataRanker(FalcataModel):
    """Falcata ranker.

    .. warning::

        scikit-learn doesn't support ranking applications yet,
        therefore this class is not really compatible with the sklearn ecosystem.
        Please use this class mainly for training and applying ranking models in common sklearnish way.
    """

    # NOTE: all args from FalcataModel.__init__() are intentionally repeated here for
    #       docs, help(), and tab completion.
    def __init__(
        self,
        *,
        boosting_type: str = "gbdt",
        num_leaves: int = 31,
        max_depth: int = -1,
        learning_rate: float = 0.1,
        n_estimators: int = 100,
        subsample_for_bin: int = 200000,
        objective: Optional[Union[str, _FALCATA_ScikitCustomObjectiveFunction]] = None,
        class_weight: Optional[Union[Dict, str]] = None,
        min_split_gain: float = 0.0,
        min_child_weight: float = 1e-3,
        min_child_samples: int = 20,
        subsample: float = 1.0,
        subsample_freq: int = 0,
        colsample_bytree: float = 1.0,
        reg_alpha: float = 0.0,
        reg_lambda: float = 0.0,
        random_state: Optional[Union[int, np.random.RandomState, np.random.Generator]] = None,
        n_jobs: Optional[int] = None,
        importance_type: str = "split",
        compression: Optional[str] = None,
        compression_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            boosting_type=boosting_type,
            num_leaves=num_leaves,
            max_depth=max_depth,
            learning_rate=learning_rate,
            n_estimators=n_estimators,
            subsample_for_bin=subsample_for_bin,
            objective=objective,
            class_weight=class_weight,
            min_split_gain=min_split_gain,
            min_child_weight=min_child_weight,
            min_child_samples=min_child_samples,
            subsample=subsample,
            subsample_freq=subsample_freq,
            colsample_bytree=colsample_bytree,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            random_state=random_state,
            n_jobs=n_jobs,
            importance_type=importance_type,
            compression=compression,
            compression_kwargs=compression_kwargs,
            **kwargs,
        )

    __init__.__doc__ = FalcataModel.__init__.__doc__

    def fit(  # type: ignore[override]
        self,
        X: _FALCATA_ScikitMatrixLike,
        y: _FALCATA_LabelType,
        sample_weight: Optional[_FALCATA_WeightType] = None,
        init_score: Optional[_FALCATA_InitScoreType] = None,
        group: Optional[_FALCATA_GroupType] = None,
        eval_set: Optional[List[_FALCATA_ScikitValidSet]] = None,
        eval_names: Optional[List[str]] = None,
        eval_sample_weight: Optional[List[_FALCATA_WeightType]] = None,
        eval_init_score: Optional[List[_FALCATA_InitScoreType]] = None,
        eval_group: Optional[List[_FALCATA_GroupType]] = None,
        eval_metric: Optional[_FALCATA_ScikitEvalMetricType] = None,
        eval_at: Union[List[int], Tuple[int, ...]] = (1, 2, 3, 4, 5),
        feature_name: _FALCATA_FeatureNameConfiguration = "auto",
        categorical_feature: _FALCATA_CategoricalFeatureConfiguration = "auto",
        callbacks: Optional[List[Callable]] = None,
        init_model: Optional[Union[str, Path, Booster, FalcataModel]] = None,
        *,
        eval_X: Optional[Union[_FALCATA_ScikitMatrixLike, Tuple[_FALCATA_ScikitMatrixLike]]] = None,
        eval_y: Optional[Union[_FALCATA_LabelType, Tuple[_FALCATA_LabelType]]] = None,
    ) -> "FalcataRanker":
        """Docstring is inherited from the FalcataModel."""
        # check group data
        if group is None:
            raise ValueError("Should set group for ranking task")

        if eval_group is None and (eval_set is not None or eval_X is not None or eval_y is not None):
            raise ValueError("eval_group cannot be None if any of eval_set, eval_X, or eval_y are provided")

        self._eval_at = eval_at
        super().fit(
            X,
            y,
            sample_weight=sample_weight,
            init_score=init_score,
            group=group,
            eval_set=eval_set,
            eval_names=eval_names,
            eval_X=eval_X,
            eval_y=eval_y,
            eval_sample_weight=eval_sample_weight,
            eval_init_score=eval_init_score,
            eval_group=eval_group,
            eval_metric=eval_metric,
            feature_name=feature_name,
            categorical_feature=categorical_feature,
            callbacks=callbacks,
            init_model=init_model,
        )
        return self

    _base_doc = FalcataModel.fit.__doc__.replace("self : FalcataModel", "self : FalcataRanker")  # type: ignore
    fit.__doc__ = (
        _base_doc[: _base_doc.find("eval_class_weight :")]  # type: ignore
        + _base_doc[_base_doc.find("eval_init_score :") :]
    )  # type: ignore
    _base_doc = fit.__doc__
    _before_feature_name, _feature_name, _after_feature_name = _base_doc.partition("feature_name :")
    fit.__doc__ = f"""{_before_feature_name}eval_at : list or tuple of int, optional (default=(1, 2, 3, 4, 5))
        The evaluation positions of the specified metric.
    {_feature_name}{_after_feature_name}"""


class FalcataIsolationForest(_FalcataOutlierBase, _FalcataModelBase):
    """Scikit-learn-compliant GPU/CPU Isolation Forest (drop-in for ``sklearn.ensemble.IsolationForest``).

    Wraps Falcata's native C++/CUDA ``IsolationForest`` while strictly adhering to scikit-learn's
    estimator contract (no parameter mutation or validation in ``__init__``, full ``validate_data``,
    ``clone``, ``Pipeline``, ``GridSearchCV``, and ``check_estimator`` compliance).
    """

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        max_samples: Union[str, int, float] = "auto",
        contamination: Union[str, float] = "auto",
        max_features: Union[int, float] = 1.0,
        bootstrap: bool = False,
        n_jobs: Optional[int] = None,
        random_state: Any = None,
        verbose: int = 0,
        warm_start: bool = False,
        max_depth: Optional[int] = None,
        min_samples_leaf: int = 1,
        split_axis: str = "axis_aligned",
        oblique_num_features: Optional[int] = None,
        device_type: str = "cpu",
        gpu_device_id: int = 0,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.contamination = contamination
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose
        self.warm_start = warm_start
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.split_axis = split_axis
        self.oblique_num_features = oblique_num_features
        self.device_type = device_type
        self.gpu_device_id = gpu_device_id

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = True
        tags.input_tags.allow_nan = True
        return tags

    def __sklearn_is_fitted__(self) -> bool:
        return hasattr(self, "_impl_") and self._impl_.__sklearn_is_fitted__()

    def fit(self, X: Any, y: Any = None, sample_weight: Any = None) -> "FalcataIsolationForest":
        """Fit the forest.

        Parameters
        ----------
        X : array-like or sparse matrix of shape = [n_samples, n_features]
            Training samples, at least two. NaN is allowed.
        y : None
            Not used, there for the scikit-learn API.
        sample_weight : array-like of shape = [n_samples] or None, optional (default=None)
            Checked but not used, with a warning: every sample counts the same.

        Returns
        -------
        self : FalcataIsolationForest
            Fitted estimator.
        """
        del y
        X_val = _FalcataValidateData(
            self,
            X,
            accept_sparse=True,
            ensure_all_finite="allow-nan",
            ensure_min_samples=2,
            dtype="numeric",
            reset=True,
        )
        if sample_weight is not None:
            _FalcataCheckSampleWeight(sample_weight, X_val)
            warnings.warn(
                "FalcataIsolationForest ignores sample_weight during tree construction.",
                UserWarning,
                stacklevel=2,
            )
        from .isolation import IsolationForest as _NativeIsolationForest  # noqa: PLC0415

        impl = _NativeIsolationForest(
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            split_axis=self.split_axis,
            oblique_num_features=self.oblique_num_features,
            contamination=self.contamination,
            max_features=self.max_features,
            bootstrap=self.bootstrap,
            device_type=self.device_type,
            gpu_device_id=self.gpu_device_id,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
            verbose=self.verbose,
            warm_start=self.warm_start,
        )
        impl.fit(X_val)
        self._impl_ = impl
        self.offset_ = impl.offset_
        self.max_samples_ = impl.max_samples_
        return self

    def _validate_score_input(self, X: Any) -> Any:
        if not self.__sklearn_is_fitted__():
            raise FalcataNotFittedError("This FalcataIsolationForest instance is not fitted yet.")
        return _FalcataValidateData(
            self,
            X,
            accept_sparse=True,
            ensure_all_finite="allow-nan",
            ensure_min_samples=0,
            dtype="numeric",
            reset=False,
        )

    def score_samples(self, X: Any) -> np.ndarray:
        """Return the negated anomaly score of each sample.

        Parameters
        ----------
        X : array-like or sparse matrix of shape = [n_samples, n_features]
            Input samples. NaN is allowed.

        Returns
        -------
        scores : numpy array of shape = [n_samples]
            Scores in [-1, 0). Lower means more anomalous.
        """
        X_val = self._validate_score_input(X)
        return self._impl_.score_samples(X_val)

    def decision_function(self, X: Any) -> np.ndarray:
        """Return ``score_samples(X) - offset_``.

        Parameters
        ----------
        X : array-like or sparse matrix of shape = [n_samples, n_features]
            Input samples. NaN is allowed.

        Returns
        -------
        scores : numpy array of shape = [n_samples]
            Negative for outliers, zero or positive for inliers.
        """
        X_val = self._validate_score_input(X)
        return self._impl_.decision_function(X_val)

    def predict(self, X: Any) -> np.ndarray:
        """Label each sample as inlier or outlier.

        Parameters
        ----------
        X : array-like or sparse matrix of shape = [n_samples, n_features]
            Input samples. NaN is allowed.

        Returns
        -------
        labels : numpy array of shape = [n_samples]
            1 for inliers, -1 for outliers.
        """
        X_val = self._validate_score_input(X)
        return self._impl_.predict(X_val)


# LightGBM's names, for code written as 'from lightgbm.sklearn import LGBMClassifier'
LGBMModel = FalcataModel
LGBMRegressor = FalcataRegressor
LGBMClassifier = FalcataClassifier
LGBMRanker = FalcataRanker
LGBMNotFittedError = FalcataNotFittedError
_LGBMModelBase = _FalcataModelBase  # MLflow's autolog reads it
