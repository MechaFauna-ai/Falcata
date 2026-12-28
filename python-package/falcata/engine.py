# coding: utf-8
"""Library with training routines of Falcata."""

import copy
import ctypes
import json
import math
import time
from collections import OrderedDict, defaultdict
from operator import attrgetter
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np

from . import callback
from .basic import (
    _LIB,
    Booster,
    Dataset,
    FalcataError,
    _choose_param_value,
    _ConfigAliases,
    _cv_boosters_update_many_with_eval,
    _FALCATA_BoosterEvalMethodResultType,
    _FALCATA_BoosterEvalMethodResultWithStandardDeviationType,
    _FALCATA_CustomObjectiveFunction,
    _FALCATA_EvalFunctionResultType,
    _InnerPredictor,
    _log_info,
    _log_warning,
    _safe_call,
    _strip_strict_keys,
    _validate_params_if_strict,
)

if TYPE_CHECKING:
    from .compat import _FalcataBaseCrossValidator

__all__ = [
    "cv",
    "CVBooster",
    "train",
]


_FALCATA_CustomMetricFunction = Union[
    Callable[
        [np.ndarray, Dataset],
        _FALCATA_EvalFunctionResultType,
    ],
    Callable[
        [np.ndarray, Dataset],
        List[_FALCATA_EvalFunctionResultType],
    ],
]

_FALCATA_PreprocFunction = Callable[
    [Dataset, Dataset, Dict[str, Any]],
    Tuple[Dataset, Dataset, Dict[str, Any]],
]


def _choose_num_iterations(*, num_boost_round_kwarg: int, params: Dict[str, Any]) -> Dict[str, Any]:
    """Choose number of boosting rounds.

    In ``train()`` and ``cv()``, there are multiple ways to provide configuration for
    the number of boosting rounds to perform:

      * the ``num_boost_round`` keyword argument
      * any of the ``num_iterations`` or its aliases via the ``params`` dictionary

    These should be preferred in the following order (first one found wins):

      1. ``num_iterations`` provided via ``params`` (because it's the main parameter name)
      2. any other aliases of ``num_iterations`` provided via ``params``
      3. the ``num_boost_round`` keyword argument

    This function handles that choice, and issuing helpful warnings in the cases where the
    result might be surprising.

    Returns
    -------
    params : dict
        Parameters, with ``"num_iterations"`` set to the preferred value and all other
        aliases of ``num_iterations`` removed.
    """
    num_iteration_configs_provided = {
        alias: params[alias] for alias in _ConfigAliases.get("num_iterations") if alias in params
    }

    # now that the relevant information has been pulled out of params, it's safe to overwrite it
    # with the content that should be used for training (i.e. with aliases resolved)
    params = _choose_param_value(
        main_param_name="num_iterations",
        params=params,
        default_value=num_boost_round_kwarg,
    )

    # if there were not multiple boosting rounds configurations provided in params,
    # then by definition they cannot have conflicting values... no need to warn
    if len(num_iteration_configs_provided) <= 1:
        return params

    # if all the aliases have the same value, no need to warn
    if len(set(num_iteration_configs_provided.values())) <= 1:
        return params

    # if this line is reached, falcata should warn
    value_string = ", ".join(f"{alias}={val}" for alias, val in num_iteration_configs_provided.items())
    _log_warning(
        f"Found conflicting values for num_iterations provided via 'params': {value_string}. "
        f"Falcata will perform up to {params['num_iterations']} boosting rounds. "
        "To be confident in the maximum number of boosting rounds Falcata will perform and to "
        "suppress this warning, modify 'params' so that only one of those is present."
    )
    return params


def _is_native_truthy(val: Any) -> bool:
    if isinstance(val, str):
        return val.strip().lower() in ("true", "1", "yes", "on", "+")
    return bool(val)


def _param_enables_nesterov(params: Dict[str, Any]) -> bool:
    for alias in _ConfigAliases.get("nesterov"):
        if alias in params and _is_native_truthy(params[alias]):
            return True
    return False


def _param_is_fairgbm(params: Dict[str, Any]) -> bool:
    for alias in _ConfigAliases.get("objective"):
        if alias in params and str(params[alias]).strip().lower() in ("fairgbm", "fair_binary"):
            return True
    return False


def _oob_window(params: Dict[str, Any]) -> int:
    """Return ``oob_early_stopping_window`` (it has no aliases)."""
    return int(params.get("oob_early_stopping_window") or 0)


def _oob_finished(boosters: List[Booster]) -> bool:
    """Whether ``oob_early_stopping_window`` has stopped every output of every booster."""
    return all(len(stops) > 0 and bool(np.all(stops > 0)) for stops in (b.oob_stop_iterations() for b in boosters))


def _rollback_nesterov_to_best(booster: Booster, params: Dict[str, Any]) -> None:
    if (_param_enables_nesterov(params) or _param_is_fairgbm(params)) and booster.best_iteration > 0:
        while booster.current_iteration() > booster.best_iteration:
            booster.rollback_one_iter()


def train(
    params: Dict[str, Any],
    train_set: Dataset,
    num_boost_round: int = 100,
    valid_sets: Optional[List[Dataset]] = None,
    valid_names: Optional[List[str]] = None,
    feval: Optional[Union[_FALCATA_CustomMetricFunction, List[_FALCATA_CustomMetricFunction]]] = None,
    init_model: Optional[Union[str, Path, Booster]] = None,
    keep_training_booster: bool = False,
    callbacks: Optional[List[Callable]] = None,
    eval_freq: int = 1,
    row_mult: Optional[np.ndarray] = None,
    compression: Optional[str] = None,
    compression_kwargs: Optional[Dict[str, Any]] = None,
    feature_views: Optional[List[Dataset]] = None,
) -> Any:
    """Perform the training with given parameters.

    Parameters
    ----------
    params : dict
        Parameters for training. Values passed through ``params`` take precedence over those
        supplied via arguments.
    train_set : Dataset
        Data to be trained on.
    num_boost_round : int, optional (default=100)
        Number of boosting iterations.
    valid_sets : list of Dataset, or None, optional (default=None)
        List of data to be evaluated on during training.
    valid_names : list of str, or None, optional (default=None)
        Names of ``valid_sets``.
    feval : callable, list of callable, or None, optional (default=None)
        Customized evaluation function.
        Each evaluation function should accept two parameters: preds, eval_data,
        and return (metric_name, metric_value, maximize) or list of such tuples.

            preds : numpy 1-D array or numpy 2-D array (for multi-class task)
                The predicted values.
                For multi-class task, preds are numpy 2-D array of shape = [n_samples, n_classes].
                If custom objective function is used, predicted values are returned before any transformation,
                e.g. they are raw margin instead of probability of positive class for binary task in this case.
            eval_data : Dataset
                A ``Dataset`` to evaluate.
            metric_name : str
                Unique identifier for the metric (e.g. "custom_adjusted_mse").
            metric_value : float
                Value of the evaluation metric.
            maximize : bool
                Are higher values better? e.g. ``True`` for AUC and ``False`` for binary error.

        To ignore the default metric corresponding to the used objective,
        set the ``metric`` parameter to the string ``"None"`` in ``params``.
    init_model : str, pathlib.Path, Booster or None, optional (default=None)
        Filename of Falcata model or Booster instance used for continue training.
    keep_training_booster : bool, optional (default=False)
        Whether the returned Booster will be used to keep training.
        If False, the returned value will be converted into _InnerPredictor before returning.
        This means you won't be able to use ``eval``, ``eval_train`` or ``eval_valid`` methods of the returned Booster.
        When your model is very large and cause the memory error,
        you can try to set this param to ``True`` to avoid the model conversion performed during the internal call of ``model_to_string``.
        You can still use _InnerPredictor as ``init_model`` for future continue training.
    callbacks : list of callable, or None, optional (default=None)
        List of callback functions that are applied at each iteration.
        See Callbacks in Python API for more information.
    eval_freq : int, optional (default=1)
        Evaluate ``valid_sets`` only every ``eval_freq`` iterations (and on
        the final one). The default of 1 preserves the historical behaviour
        of evaluating after every iteration.

        This exists because evaluation can cost more than the boosting it
        guards. A custom ``feval`` that scores a large validation slice can
        dominate the run when it fires 100,000 times, while firing it every
        few thousand iterations is enough to detect a plateau. On iterations
        that are skipped, ``evaluation_result_list`` is empty and callbacks
        which consume it -- ``early_stopping``, ``log_evaluation``, and
        ``record_evaluation`` -- do nothing.

        Note this changes what ``stopping_rounds`` counts: with
        ``eval_freq > 1`` early stopping tolerates ``stopping_rounds``
        EVALUATIONS without improvement, i.e. ``stopping_rounds * eval_freq``
        boosting iterations.
    row_mult : numpy 1-D array of uint8/int/bool, or None, optional (default=None)
        Unified 1-byte-per-row sample multiplicity vector ``row_mult[0..N-1]`` in ``[0, 255]``
        (``0`` = excluded, ``1`` = active 1x, ``2..255`` = zero-copy integer multiplicity).
        See :func:`build_row_mult` and :func:`find_tomek_links`.
    feature_views : list of Dataset, or None, optional (default=None)
        Aligned per-permutation training ``Dataset`` views (for example from
        :meth:`CatCTRPool.fit_ordered_datasets`) for CatBoost-style rotating Ordered Target
        Statistics. Iteration ``t`` grows its tree on ``feature_views[t % len(feature_views)]``
        while preserving accumulated training and validation scores.

    Note
    ----
    A custom objective function can be provided for the ``objective`` parameter.
    It should accept two parameters: preds, train_data and return (grad, hess).

        preds : numpy 1-D array or numpy 2-D array (for multi-class task)
            The predicted values.
            Predicted values are returned before any transformation,
            e.g. they are raw margin instead of probability of positive class for binary task.
        train_data : Dataset
            The training dataset.
        grad : numpy 1-D array or numpy 2-D array (for multi-class task)
            The value of the first order derivative (gradient) of the loss
            with respect to the elements of preds for each sample point.
        hess : numpy 1-D array or numpy 2-D array (for multi-class task)
            The value of the second order derivative (Hessian) of the loss
            with respect to the elements of preds for each sample point.

    For multi-class task, preds are numpy 2-D array of shape = [n_samples, n_classes],
    and grad and hess should be returned in the same format.

    Returns
    -------
    booster : Booster
        The trained Booster model.
    """
    if not isinstance(train_set, Dataset):
        raise TypeError(f"train() only accepts Dataset object, train_set has type '{type(train_set).__name__}'.")

    _dynamic_x_sample: Any = None
    if compression is not None:
        _canon_comp = compression.strip().lower().replace("_", "-")
        if _canon_comp in ("dynamic", "auto") and "X_sample" not in (compression_kwargs or {}):
            _raw_data = getattr(train_set, "data", None)
            if _raw_data is not None and not isinstance(_raw_data, (str, Path, bytes)):
                try:
                    _dynamic_x_sample = _raw_data[:16384] if hasattr(_raw_data, "__getitem__") else _raw_data
                except Exception:
                    _dynamic_x_sample = _raw_data

    if isinstance(valid_sets, list):
        for i, valid_item in enumerate(valid_sets):
            if not isinstance(valid_item, Dataset):
                raise TypeError(
                    "Every item in valid_sets must be a Dataset object. "
                    f"Item {i} has type '{type(valid_item).__name__}'."
                )

    if feature_views is not None:
        feature_views = list(feature_views)
        for i, view_item in enumerate(feature_views):
            if not isinstance(view_item, Dataset):
                raise TypeError(
                    "Every item in feature_views must be a Dataset object. "
                    f"Item {i} has type '{type(view_item).__name__}'."
                )

    # create predictor first
    params = copy.deepcopy(params)
    params = _choose_param_value(
        main_param_name="objective",
        params=params,
        default_value=None,
    )
    fobj: Optional[_FALCATA_CustomObjectiveFunction] = None
    if callable(params["objective"]):
        fobj = params["objective"]
        params["objective"] = "none"

    params = _choose_num_iterations(num_boost_round_kwarg=num_boost_round, params=params)
    num_boost_round = params["num_iterations"]
    if num_boost_round <= 0:
        raise ValueError(f"Number of boosting rounds must be greater than 0. Got {num_boost_round}.")

    # setting early stopping via global params should be possible
    params = _choose_param_value(
        main_param_name="early_stopping_round",
        params=params,
        default_value=None,
    )
    if params["early_stopping_round"] is None:
        params.pop("early_stopping_round")
    first_metric_only = params.get("first_metric_only", False)

    # Validate parameter keys across params and any unconstructed datasets BEFORE predictor loading,
    # dataset bin construction, or GPU allocation. Already-constructed datasets keep frozen params.
    train_effective = {**(train_set.params or {}), **params} if train_set._handle is None else params
    strict_enabled = _validate_params_if_strict(train_effective)
    if valid_sets is not None:
        _vs_iter = [valid_sets] if isinstance(valid_sets, Dataset) else valid_sets
        for _vs in _vs_iter:
            if _vs is not train_set and _vs._handle is None:
                _validate_params_if_strict({**(_vs.params or {}), **params}, inherited_strict=strict_enabled)
    if feature_views:
        for _fv in feature_views:
            if _fv is not train_set and _fv._handle is None:
                _validate_params_if_strict({**(_fv.params or {}), **params}, inherited_strict=strict_enabled)

    predictor: Optional[_InnerPredictor] = None
    if isinstance(init_model, (str, Path)):
        predictor = _InnerPredictor.from_model_file(model_file=init_model, pred_parameter=params)
    elif isinstance(init_model, Booster):
        # Avoid letting legacy unknown keys from a permissive init_model break a strict continuation.
        pred_params = params if strict_enabled else dict(_strip_strict_keys(init_model.params), **params)
        predictor = _InnerPredictor.from_booster(booster=init_model, pred_parameter=pred_params)

    if predictor is not None:
        if predictor.has_cat_ctr_pool:
            raise FalcataError(
                "Continuing training via init_model is not supported directly on a Booster with an embedded CatCTR "
                "pool; call clear_cat_ctr_pool() on a copy, train on the transformed features, and re-attach with "
                "set_cat_ctr_pool()."
            )
        if predictor.has_feature_pool:
            raise FalcataError(
                "Continuing training via init_model is not supported directly on a Booster with an embedded "
                "FeaturePool; call clear_feature_pool() on a copy, train on the transformed features, and re-attach "
                "with set_feature_pool()."
            )
        if predictor.has_oblique_pool:
            raise FalcataError(
                "Continuing training via init_model is not supported directly on a Booster with an embedded oblique "
                "pool; call clear_oblique_pool() on a copy, train on the transformed features, and re-attach with "
                "set_oblique_pool()."
            )
        if _param_is_fairgbm(params):
            _log_warning(
                "Continuing objective='fairgbm' from init_model restarts dual Lagrange multipliers from 0 "
                "(multipliers are not persisted in serialized models)."
            )
        init_iteration = predictor.current_iteration()
    else:
        init_iteration = 0

    train_set._update_params(params)._set_predictor(predictor)

    is_valid_contain_train = False
    train_data_name = "training"
    reduced_valid_sets = []
    name_valid_sets = []
    if valid_sets is not None:
        if isinstance(valid_sets, Dataset):
            valid_sets = [valid_sets]
        if isinstance(valid_names, str):
            valid_names = [valid_names]
        for i, valid_data in enumerate(valid_sets):
            # reduce cost for prediction training data
            if valid_data is train_set:
                is_valid_contain_train = True
                if valid_names is not None:
                    train_data_name = valid_names[i]
                continue
            reduced_valid_sets.append(valid_data._update_params(params).set_reference(train_set))
            if valid_names is not None and len(valid_names) > i:
                name_valid_sets.append(valid_names[i])
            else:
                name_valid_sets.append(f"valid_{i}")
    # process callbacks
    if callbacks is None:
        callbacks_set = set()
    else:
        for i, cb in enumerate(callbacks):
            cb.__dict__.setdefault("order", i - len(callbacks))
        callbacks_set = set(callbacks)

    if callback._should_enable_early_stopping(params.get("early_stopping_round", 0)):
        callbacks_set.add(
            callback.early_stopping(
                stopping_rounds=params["early_stopping_round"],  # type: ignore[arg-type]
                first_metric_only=first_metric_only,
                min_delta=params.get("early_stopping_min_delta", 0.0),
                verbose=_choose_param_value(
                    main_param_name="verbosity",
                    params=params,
                    default_value=1,
                ).pop("verbosity")
                > 0,
            )
        )

    callbacks_before_iter_set = {cb for cb in callbacks_set if getattr(cb, "before_iteration", False)}
    callbacks_after_iter_set = callbacks_set - callbacks_before_iter_set
    callbacks_before_iter = sorted(callbacks_before_iter_set, key=attrgetter("order"))
    callbacks_after_iter = sorted(callbacks_after_iter_set, key=attrgetter("order"))

    reduced_feature_views: List[Dataset] = []
    updated_feature_views: List[Dataset] = []
    if feature_views:
        for view_data in feature_views:
            if view_data is train_set:
                reduced_feature_views.append(train_set)
            else:
                updated_view = view_data._update_params(params).set_reference(train_set)
                reduced_feature_views.append(updated_view)
                updated_feature_views.append(updated_view)

    # construct booster
    booster: Optional[Booster] = None
    try:
        try:
            booster = Booster(params=params, train_set=train_set)
            if row_mult is not None:
                booster.set_row_mult(row_mult)
            if reduced_feature_views:
                booster.set_feature_views(reduced_feature_views)
            if is_valid_contain_train:
                booster.set_train_data_name(train_data_name)
            for valid_set, name_valid_set in zip(reduced_valid_sets, name_valid_sets, strict=True):
                booster.add_valid(valid_set, name_valid_set)
        finally:
            train_set._reverse_update_params()
            for valid_set in reduced_valid_sets:
                valid_set._reverse_update_params()
            for view_set in updated_feature_views:
                view_set._reverse_update_params()
        booster.best_iteration = 0

        if eval_freq < 1:
            raise ValueError(f"eval_freq must be >= 1, got {eval_freq}")

        # start training
        fast_eval_result = _try_cpp_train_loop(
            booster=booster,
            params=params,
            init_iteration=init_iteration,
            num_boost_round=num_boost_round,
            has_valid_sets=(valid_sets is not None) and (is_valid_contain_train or len(reduced_valid_sets) > 0),
            is_valid_contain_train=is_valid_contain_train,
            fobj=fobj,
            feval=feval,
            callbacks_before_iter=callbacks_before_iter,
            callbacks_after_iter=callbacks_after_iter,
            eval_freq=eval_freq,
        )
        if fast_eval_result is not None:
            evaluation_result_list = fast_eval_result
        else:
            end_iteration = init_iteration + num_boost_round
            for i in range(init_iteration, init_iteration + num_boost_round):
                for cb in callbacks_before_iter:
                    cb(
                        callback.CallbackEnv(
                            model=booster,
                            params=params,
                            iteration=i,
                            begin_iteration=init_iteration,
                            end_iteration=init_iteration + num_boost_round,
                            evaluation_result_list=None,
                        )
                    )

                booster.update(fobj=fobj)
                if _oob_finished([booster]):
                    end_iteration = i + 1  # the last iteration: evaluated and reported as such

                evaluation_result_list = []
                # check evaluation result. With eval_freq > 1 most iterations skip
                # this entirely and leave the list empty; the final iteration always
                # evaluates so the reported best score reflects the finished model.
                is_eval_iteration = (
                    eval_freq <= 1 or (i - init_iteration + 1) % eval_freq == 0 or i == end_iteration - 1
                )
                if valid_sets is not None and is_eval_iteration:
                    if is_valid_contain_train:
                        evaluation_result_list.extend(booster.eval_train(feval))
                    evaluation_result_list.extend(booster.eval_valid(feval))
                try:
                    for cb in callbacks_after_iter:
                        cb(
                            callback.CallbackEnv(
                                model=booster,
                                params=params,
                                iteration=i,
                                begin_iteration=init_iteration,
                                end_iteration=end_iteration,
                                evaluation_result_list=evaluation_result_list,
                            )
                        )
                except callback.EarlyStopException as earlyStopException:
                    booster.best_iteration = earlyStopException.best_iteration + 1
                    # eval results from cv() have a 5th element with the standard deviation of metrics,
                    # which is not needed for early stopping
                    evaluation_result_list = [item[:4] for item in earlyStopException.best_score]
                    break
                if i == end_iteration - 1:
                    break
        booster.best_score = defaultdict(OrderedDict)
        for dataset_name, metric_name, metric_value, _ in evaluation_result_list:
            booster.best_score[dataset_name][metric_name] = metric_value
        if not keep_training_booster:
            booster._clone_in_place(start_iteration=0, num_iteration=booster.best_iteration).free_dataset()
        else:
            _rollback_nesterov_to_best(booster, params)
        if compression is not None:
            from .compressor import compress as _compress  # noqa: PLC0415

            comp_kw = dict(compression_kwargs or {})
            canon = compression.strip().lower().replace("_", "-")
            if canon in ("dynamic", "auto") and "X_sample" not in comp_kw and _dynamic_x_sample is not None:
                comp_kw["X_sample"] = _dynamic_x_sample
            return _compress(booster, method=compression, **comp_kw)
        return booster
    except BaseException:
        if booster is not None and booster._network:
            booster.free_network()
        raise


def _classify_fast_callbacks(
    callbacks_after_iter: List[Callable],
) -> Optional[
    Tuple[
        List[callback._RecordEvaluationCallback],
        List[callback._LogEvaluationCallback],
        Optional[callback._EarlyStoppingCallback],
    ]
]:
    """Classify built-in after-iteration callbacks eligible for the C++ batch loop.

    Returns ``None`` if any custom callback, subclass, multiple early-stopping
    callbacks, or non-standard callback ordering requires the Python loop.
    """
    record_cbs: List[callback._RecordEvaluationCallback] = []
    log_cbs: List[callback._LogEvaluationCallback] = []
    es_cb: Optional[callback._EarlyStoppingCallback] = None
    for cb in callbacks_after_iter:
        if isinstance(cb, callback._RecordEvaluationCallback) and type(cb) is callback._RecordEvaluationCallback:
            record_cbs.append(cb)
        elif isinstance(cb, callback._LogEvaluationCallback) and type(cb) is callback._LogEvaluationCallback:
            log_cbs.append(cb)
        elif isinstance(cb, callback._EarlyStoppingCallback) and type(cb) is callback._EarlyStoppingCallback:
            if es_cb is not None:
                return None
            es_cb = cb
        else:
            return None
    if es_cb is not None:
        if any(cb.order >= es_cb.order for cb in record_cbs):
            return None
        if any(cb.period > 0 and cb.order >= es_cb.order for cb in log_cbs):
            return None
    return record_cbs, log_cbs, es_cb


def _count_eval_steps(start_step: int, num_iters: int, total_iters: int, eval_freq: int) -> int:
    """Count evaluation steps within ``[start_step, start_step + num_iters)``."""
    if num_iters <= 0:
        return 0
    if eval_freq <= 1:
        return num_iters
    end_step = start_step + num_iters
    count = (end_step // eval_freq) - (start_step // eval_freq)
    if end_step == total_iters and total_iters % eval_freq != 0:
        count += 1
    return count


def _next_log_eval_step(
    cur_step: int,
    init_iteration: int,
    total_iters: int,
    eval_freq: int,
    active_log_cbs: List[callback._LogEvaluationCallback],
) -> int:
    """Return the earliest evaluated step in ``[cur_step, total_iters - 1]`` where any log callback fires."""
    last_step = total_iters - 1
    step_stride = max(1, eval_freq)
    first_eval = cur_step if step_stride == 1 else ((cur_step // step_stride) + 1) * step_stride - 1
    if first_eval >= last_step:
        return last_step
    best = last_step
    base = init_iteration + first_eval + 1
    for cb in active_log_cbs:
        period = cb.period
        rhs = (-base) % period
        g = math.gcd(step_stride, period)
        if rhs % g != 0:
            continue
        mod = period // g
        k = ((rhs // g) * pow(step_stride // g, -1, mod)) % mod
        candidate = first_eval + k * step_stride
        best = min(best, candidate)
    return best


_CPP_LOOP_INIT_CHUNK = 32
_CPP_LOOP_MAX_CHUNK = 256
_CPP_LOOP_TARGET_SECONDS = 0.05


def _next_adaptive_chunk(cur_chunk: int, completed_iters: int, elapsed_s: float) -> int:
    """Adapt C++ batch size to target ~50 ms per native call for Ctrl-C and lock responsiveness."""
    if completed_iters <= 0 or elapsed_s <= 0.0:
        return cur_chunk
    per_iter = elapsed_s / completed_iters
    if per_iter >= _CPP_LOOP_TARGET_SECONDS:
        return 1
    target = int(_CPP_LOOP_TARGET_SECONDS / per_iter)
    if target > cur_chunk:
        return min(_CPP_LOOP_MAX_CHUNK, target, cur_chunk * 2)
    return max(1, min(_CPP_LOOP_MAX_CHUNK, target))


def _update_many_chunked(booster: Booster, num_iters: int) -> None:
    """Run ``num_iters`` native updates in adaptively sized chunks; fewer if ``oob_early_stopping_window`` ends training."""
    remaining = num_iters
    chunk = _CPP_LOOP_INIT_CHUNK
    while remaining > 0:
        step_iters = min(remaining, chunk)
        t0 = time.perf_counter()
        completed, _ = booster._update_many(step_iters)
        elapsed = time.perf_counter() - t0
        if completed < step_iters:
            break
        remaining -= completed
        chunk = _next_adaptive_chunk(chunk, completed, elapsed)


def _row_to_eval_list(
    row: np.ndarray,
    slot_meta: List[Tuple[str, str, bool]],
) -> List[_FALCATA_BoosterEvalMethodResultType]:
    return [(ds, metric, row[j], higher_better) for j, (ds, metric, higher_better) in enumerate(slot_meta)]


def _run_eval_freq_batched_loop(
    *,
    booster: Booster,
    params: Dict[str, Any],
    init_iteration: int,
    num_boost_round: int,
    is_valid_contain_train: bool,
    feval: Optional[Union[_FALCATA_CustomMetricFunction, List[_FALCATA_CustomMetricFunction]]],
    callbacks_after_iter: List[Callable],
    eval_freq: int,
) -> List[_FALCATA_BoosterEvalMethodResultType]:
    """Batch non-eval iterations in C++ when ``eval_freq > 1`` with custom ``feval`` or per-iter logging."""
    end_iteration = init_iteration + num_boost_round

    def _run_after(iteration: int, eval_list: List[_FALCATA_BoosterEvalMethodResultType]) -> None:
        env = callback.CallbackEnv(
            model=booster,
            params=params,
            iteration=iteration,
            begin_iteration=init_iteration,
            end_iteration=end_iteration,
            evaluation_result_list=eval_list,
        )
        for cb in callbacks_after_iter:
            cb(env)

    first_eval_step = min(eval_freq - 1, num_boost_round - 1)
    if first_eval_step > 0 and callbacks_after_iter:
        _run_after(init_iteration, [])
    prev_completed = 0
    eval_step = first_eval_step
    evaluation_result_list: List[_FALCATA_BoosterEvalMethodResultType] = []
    while True:
        gap = (eval_step + 1) - prev_completed
        _update_many_chunked(booster, gap)
        prev_completed = eval_step + 1
        evaluation_result_list = []
        if is_valid_contain_train:
            evaluation_result_list.extend(booster.eval_train(feval))
        evaluation_result_list.extend(booster.eval_valid(feval))
        try:
            _run_after(init_iteration + eval_step, evaluation_result_list)
        except callback.EarlyStopException as earlyStopException:
            booster.best_iteration = earlyStopException.best_iteration + 1
            return [item[:4] for item in earlyStopException.best_score]
        if eval_step == num_boost_round - 1:
            break
        eval_step = min(eval_step + eval_freq, num_boost_round - 1)
    return evaluation_result_list


def _run_cpp_eval_loop(
    *,
    booster: Booster,
    params: Dict[str, Any],
    init_iteration: int,
    num_boost_round: int,
    is_valid_contain_train: bool,
    callbacks_after_iter: List[Callable],
    record_cbs: List[callback._RecordEvaluationCallback],
    active_log_cbs: List[callback._LogEvaluationCallback],
    es_cb: Optional[callback._EarlyStoppingCallback],
    eval_data_indices: List[int],
    slot_meta: List[Tuple[str, str, bool]],
    eval_freq: int,
) -> List[_FALCATA_BoosterEvalMethodResultType]:
    """Run training with built-in evaluation and optional early stopping inside C++."""
    end_iteration = init_iteration + num_boost_round

    def _run_after(iteration: int, eval_list: List[_FALCATA_BoosterEvalMethodResultType]) -> None:
        env = callback.CallbackEnv(
            model=booster,
            params=params,
            iteration=iteration,
            begin_iteration=init_iteration,
            end_iteration=end_iteration,
            evaluation_result_list=eval_list,
        )
        for cb in callbacks_after_iter:
            cb(env)

    # Run up to and including the first evaluation step through Python callbacks so that
    # callback initialization (_init, parameter validation, and startup log ordering) is
    # 100% identical, then run the remaining iterations inside C++.
    first_eval_step = min(eval_freq - 1, num_boost_round - 1)
    if first_eval_step > 0:
        if callbacks_after_iter:
            _run_after(init_iteration, [])
        _update_many_chunked(booster, first_eval_step)

    booster.update(fobj=None)
    evaluation_result_list: List[_FALCATA_BoosterEvalMethodResultType] = []
    if is_valid_contain_train:
        evaluation_result_list.extend(booster.eval_train(None))
    evaluation_result_list.extend(booster.eval_valid(None))
    try:
        _run_after(init_iteration + first_eval_step, evaluation_result_list)
    except callback.EarlyStopException as earlyStopException:
        booster.best_iteration = earlyStopException.best_iteration + 1
        return [item[:4] for item in earlyStopException.best_score]

    cur_step = first_eval_step + 1
    if cur_step >= num_boost_round:
        return evaluation_result_list

    num_slots = len(slot_meta)
    eval_indices_arr = np.asarray(eval_data_indices, dtype=np.intc)
    last_eval_row = np.empty(num_slots, dtype=np.float64)

    use_es = es_cb is not None and es_cb.enabled
    stopping_rounds = 0
    min_iterations = 0
    early_stop_active: Optional[np.ndarray] = None
    higher_better_arr: Optional[np.ndarray] = None
    min_delta_arr: Optional[np.ndarray] = None
    es_has_best: Optional[ctypes.c_int] = None
    es_best_score: Optional[np.ndarray] = None
    es_best_iter: Optional[np.ndarray] = None
    es_evals_since_best: Optional[np.ndarray] = None
    es_best_score_rows: Optional[np.ndarray] = None

    if use_es:
        assert es_cb is not None
        stopping_rounds = es_cb.stopping_rounds
        min_iterations = es_cb.min_iterations
        early_stop_active = np.asarray(
            [
                0 if (ds == booster._train_data_name or (es_cb.first_metric_only and m != es_cb.first_metric)) else 1
                for ds, m, _ in slot_meta
            ],
            dtype=np.int8,
        )
        higher_better_arr = np.asarray([1 if hb else 0 for _, _, hb in slot_meta], dtype=np.int8)
        min_delta_arr = np.asarray(es_cb._deltas, dtype=np.float64)
        has_best_init = len(es_cb.best_score_list) > 0
        es_has_best = ctypes.c_int(1 if has_best_init else 0)
        es_best_score = np.asarray(es_cb.best_score, dtype=np.float64)
        es_best_iter = np.asarray(es_cb.best_iter, dtype=np.intc)
        if has_best_init:
            es_evals_since_best = np.asarray(es_cb.evals_since_best, dtype=np.intc)
            es_best_score_rows = np.asarray(
                [[item[2] for item in row_list] for row_list in es_cb.best_score_list],
                dtype=np.float64,
            )
        else:
            es_evals_since_best = np.zeros(num_slots, dtype=np.intc)
            es_best_score_rows = np.zeros((num_slots, num_slots), dtype=np.float64)

    need_record = len(record_cbs) > 0
    slot_keys = [(ds_name, metric_name) for ds_name, metric_name, _ in slot_meta]
    has_unique_slot_keys = len(set(slot_keys)) == len(slot_keys)
    stop_reason = 0
    winning_slot = -1
    any_eval_in_cpp = False
    adaptive_chunk = _CPP_LOOP_INIT_CHUNK
    next_log_step = -1

    while cur_step < num_boost_round:
        if active_log_cbs:
            if cur_step > next_log_step:
                next_log_step = _next_log_eval_step(
                    cur_step, init_iteration, num_boost_round, eval_freq, active_log_cbs
                )
            chunk_iters = min(next_log_step - cur_step + 1, adaptive_chunk)
        else:
            chunk_iters = min(num_boost_round - cur_step, adaptive_chunk)

        max_chunk_evals = _count_eval_steps(cur_step, chunk_iters, num_boost_round, eval_freq)
        chunk_eval_buf = (
            np.empty((max_chunk_evals, num_slots), dtype=np.float64) if (need_record and max_chunk_evals > 0) else None
        )

        t0 = time.perf_counter()
        completed_iters, num_evals, stop_reason, winning_slot = booster._update_many_with_eval(
            num_iters=chunk_iters,
            init_iteration=init_iteration,
            start_step=cur_step,
            total_iters=num_boost_round,
            eval_freq=eval_freq,
            eval_data_indices=eval_indices_arr,
            stopping_rounds=stopping_rounds,
            min_iterations=min_iterations,
            early_stop_active=early_stop_active,
            higher_better=higher_better_arr,
            min_delta=min_delta_arr,
            es_has_best=es_has_best,
            es_best_score=es_best_score,
            es_best_iter=es_best_iter,
            es_evals_since_best=es_evals_since_best,
            es_best_score_rows=es_best_score_rows,
            out_eval_results=chunk_eval_buf,
            out_last_eval_results=last_eval_row,
        )
        elapsed_s = time.perf_counter() - t0
        adaptive_chunk = _next_adaptive_chunk(adaptive_chunk, completed_iters, elapsed_s)

        if num_evals > 0:
            any_eval_in_cpp = True
            if chunk_eval_buf is not None:
                valid_evals = chunk_eval_buf[:num_evals]
                if has_unique_slot_keys:
                    for rec_cb in record_cbs:
                        for slot, (ds_name, metric_name) in enumerate(slot_keys):
                            rec_cb.eval_result[ds_name][metric_name].extend(valid_evals[:, slot])
                else:
                    for rec_cb in record_cbs:
                        for row_idx in range(num_evals):
                            row = valid_evals[row_idx]
                            for slot, (ds_name, metric_name) in enumerate(slot_keys):
                                rec_cb.eval_result[ds_name][metric_name].append(row[slot])

        last_executed_step = cur_step + completed_iters - 1
        cur_step += completed_iters

        if active_log_cbs and num_evals > 0:
            is_last_eval = (
                eval_freq <= 1 or (last_executed_step + 1) % eval_freq == 0 or last_executed_step == num_boost_round - 1
            )
            if is_last_eval:
                last_iter = init_iteration + last_executed_step
                if any((last_iter + 1) % cb.period == 0 for cb in active_log_cbs):
                    log_eval_list = _row_to_eval_list(last_eval_row, slot_meta)
                    log_env = callback.CallbackEnv(
                        model=booster,
                        params=params,
                        iteration=last_iter,
                        begin_iteration=init_iteration,
                        end_iteration=end_iteration,
                        evaluation_result_list=log_eval_list,
                    )
                    for log_cb in active_log_cbs:
                        log_cb(log_env)

        if stop_reason != 0:
            break

    if use_es:
        assert es_cb is not None
        assert es_has_best is not None
        assert es_best_score is not None
        assert es_best_iter is not None
        assert es_evals_since_best is not None
        assert es_best_score_rows is not None
        if es_has_best.value != 0:
            n_populated = (winning_slot + 1) if es_has_best.value == 2 else num_slots
            es_cb.best_score = [es_best_score[k] for k in range(num_slots)]
            es_cb.best_iter = [int(es_best_iter[k]) for k in range(num_slots)]
            es_cb.evals_since_best = [int(es_evals_since_best[k]) for k in range(n_populated)]
            es_cb.best_score_list = [_row_to_eval_list(es_best_score_rows[k], slot_meta) for k in range(n_populated)]

        if stop_reason in (1, 2):
            best_iter = int(es_best_iter[winning_slot])
            best_eval_list = _row_to_eval_list(es_best_score_rows[winning_slot], slot_meta)
            if es_cb.verbose:
                best_score_str = "\t".join([callback._format_eval_result(x, show_stdv=True) for x in best_eval_list])
                if stop_reason == 1:
                    _log_info(f"Early stopping, best iteration is:\n[{best_iter + 1}]\t{best_score_str}")
                else:
                    _log_info(f"Did not meet early stopping. Best iteration is:\n[{best_iter + 1}]\t{best_score_str}")
                if es_cb.first_metric_only:
                    _log_info(f"Evaluated only: {slot_meta[winning_slot][1]}")
            booster.best_iteration = best_iter + 1
            return best_eval_list

    return _row_to_eval_list(last_eval_row, slot_meta) if any_eval_in_cpp else evaluation_result_list


def _try_cpp_train_loop(
    *,
    booster: Booster,
    params: Dict[str, Any],
    init_iteration: int,
    num_boost_round: int,
    has_valid_sets: bool,
    is_valid_contain_train: bool,
    fobj: Optional[_FALCATA_CustomObjectiveFunction],
    feval: Optional[Union[_FALCATA_CustomMetricFunction, List[_FALCATA_CustomMetricFunction]]],
    callbacks_before_iter: List[Callable],
    callbacks_after_iter: List[Callable],
    eval_freq: int,
) -> Optional[List[_FALCATA_BoosterEvalMethodResultType]]:
    """Run training inside C++ when semantics match the Python loop identically.

    Returns the final ``evaluation_result_list`` if handled, or ``None`` to fall
    back to the per-iteration Python loop.
    """
    classified = None if (fobj is not None or callbacks_before_iter) else _classify_fast_callbacks(callbacks_after_iter)
    if classified is None:
        return None
    record_cbs, log_cbs, es_cb = classified
    active_log_cbs = [cb for cb in log_cbs if cb.period > 0]

    eval_data_indices: List[int] = []
    slot_meta: List[Tuple[str, str, bool]] = []
    if has_valid_sets and feval is None:
        eval_data_indices, slot_meta = booster._get_eval_metadata(include_train=is_valid_contain_train)

    # Branch 1: No evaluations will ever be produced.
    if (not has_valid_sets) or (feval is None and len(slot_meta) == 0):
        if callbacks_after_iter:
            env = callback.CallbackEnv(
                model=booster,
                params=params,
                iteration=init_iteration,
                begin_iteration=init_iteration,
                end_iteration=init_iteration + num_boost_round,
                evaluation_result_list=[],
            )
            for cb in callbacks_after_iter:
                cb(env)
        _update_many_chunked(booster, num_boost_round)
        return []

    # Branch 2: Valid sets present with built-in metrics, but no active callback consumes
    # intermediate evaluations — only the final evaluation is needed for booster.best_score.
    if feval is None and not record_cbs and es_cb is None and not active_log_cbs:
        _update_many_chunked(booster, num_boost_round)
        final_eval: List[_FALCATA_BoosterEvalMethodResultType] = []
        if is_valid_contain_train:
            final_eval.extend(booster.eval_train(None))
        final_eval.extend(booster.eval_valid(None))
        return final_eval

    # oob_early_stopping_window can end training between two evaluations, or before the C++ loop starts: the Python
    # loop evaluates that last iteration.
    ends_unevaluated = _oob_window(params) > 0

    # Branch 4: Custom feval (or per-iteration log_evaluation) with eval_freq > 1.
    if ends_unevaluated or feval is not None or any(cb.period == 1 for cb in active_log_cbs):
        if ends_unevaluated or eval_freq <= 1:
            return None
        return _run_eval_freq_batched_loop(
            booster=booster,
            params=params,
            init_iteration=init_iteration,
            num_boost_round=num_boost_round,
            is_valid_contain_train=is_valid_contain_train,
            feval=feval,
            callbacks_after_iter=callbacks_after_iter,
            eval_freq=eval_freq,
        )

    # Branch 3: Built-in metrics + record_evaluation / early_stopping / log_evaluation(period > 1).
    return _run_cpp_eval_loop(
        booster=booster,
        params=params,
        init_iteration=init_iteration,
        num_boost_round=num_boost_round,
        is_valid_contain_train=is_valid_contain_train,
        callbacks_after_iter=callbacks_after_iter,
        record_cbs=record_cbs,
        active_log_cbs=active_log_cbs,
        es_cb=es_cb,
        eval_data_indices=eval_data_indices,
        slot_meta=slot_meta,
        eval_freq=eval_freq,
    )


class CVBooster:
    """CVBooster in Falcata.

    Auxiliary data structure to hold and redirect all boosters of ``cv()`` function.
    This class has the same methods as Booster class.
    All method calls, except for the following methods, are actually performed for underlying Boosters and
    then all returned results are returned in a list.

    - ``model_from_string()``
    - ``model_to_string()``
    - ``save_model()``

    Attributes
    ----------
    boosters : list of Booster
        The list of underlying fitted models.
    best_iteration : int
        The best iteration of fitted model.
    """

    def __init__(
        self,
        model_file: Optional[Union[str, Path]] = None,
    ):
        """Initialize the CVBooster.

        Parameters
        ----------
        model_file : str, pathlib.Path or None, optional (default=None)
            Path to the CVBooster model file.
        """
        self.boosters: List[Booster] = []
        self.best_iteration = -1

        if model_file is not None:
            with open(model_file, "r") as file:
                self._from_dict(json.load(file))

    def _from_dict(self, models: Dict[str, Any]) -> None:
        """Load CVBooster from dict."""
        self.best_iteration = models["best_iteration"]
        self.boosters = []
        for model_str in models["boosters"]:
            self.boosters.append(Booster(model_str=model_str))

    def _to_dict(
        self,
        *,
        num_iteration: Optional[int],
        start_iteration: int,
        importance_type: str,
    ) -> Dict[str, Any]:
        """Serialize CVBooster to dict."""
        models_str = []
        for booster in self.boosters:
            models_str.append(
                booster.model_to_string(
                    num_iteration=num_iteration, start_iteration=start_iteration, importance_type=importance_type
                )
            )
        return {"boosters": models_str, "best_iteration": self.best_iteration}

    def __getattr__(self, name: str) -> Callable[[Any, Any], List[Any]]:
        """Redirect methods call of CVBooster."""
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)

        def handler_function(*args: Any, **kwargs: Any) -> List[Any]:
            """Call methods with each booster, and concatenate their results."""
            ret = []
            for booster in self.boosters:
                ret.append(getattr(booster, name)(*args, **kwargs))
            return ret

        return handler_function

    def __getstate__(self) -> Dict[str, Any]:
        return vars(self)

    def __setstate__(self, state: Dict[str, Any]) -> None:
        vars(self).update(state)

    def model_from_string(self, model_str: str) -> "CVBooster":
        """Load CVBooster from a string.

        Parameters
        ----------
        model_str : str
            Model will be loaded from this string.

        Returns
        -------
        self : CVBooster
            Loaded CVBooster object.
        """
        self._from_dict(json.loads(model_str))
        return self

    def model_to_string(
        self,
        num_iteration: Optional[int] = None,
        start_iteration: int = 0,
        importance_type: str = "split",
    ) -> str:
        """Save CVBooster to JSON string.

        Parameters
        ----------
        num_iteration : int or None, optional (default=None)
            Index of the iteration that should be saved.
            If None, if the best iteration exists, it is saved; otherwise, all iterations are saved.
            If <= 0, all iterations are saved.
        start_iteration : int, optional (default=0)
            Start index of the iteration that should be saved.
        importance_type : str, optional (default="split")
            What type of feature importance should be saved.
            If "split", result contains numbers of times the feature is used in a model.
            If "gain", result contains total gains of splits which use the feature.

        Returns
        -------
        str_repr : str
            JSON string representation of CVBooster.
        """
        return json.dumps(
            self._to_dict(num_iteration=num_iteration, start_iteration=start_iteration, importance_type=importance_type)
        )

    def save_model(
        self,
        filename: Union[str, Path],
        num_iteration: Optional[int] = None,
        start_iteration: int = 0,
        importance_type: str = "split",
    ) -> "CVBooster":
        """Save CVBooster to a file as JSON text.

        Parameters
        ----------
        filename : str or pathlib.Path
            Filename to save CVBooster.
        num_iteration : int or None, optional (default=None)
            Index of the iteration that should be saved.
            If None, if the best iteration exists, it is saved; otherwise, all iterations are saved.
            If <= 0, all iterations are saved.
        start_iteration : int, optional (default=0)
            Start index of the iteration that should be saved.
        importance_type : str, optional (default="split")
            What type of feature importance should be saved.
            If "split", result contains numbers of times the feature is used in a model.
            If "gain", result contains total gains of splits which use the feature.

        Returns
        -------
        self : CVBooster
            Returns self.
        """
        with open(filename, "w") as file:
            json.dump(
                self._to_dict(
                    num_iteration=num_iteration, start_iteration=start_iteration, importance_type=importance_type
                ),
                file,
            )

        return self


_C_API_CV_FOLD_KFOLD = 0
_C_API_CV_FOLD_STRATIFIED = 1
_C_API_CV_FOLD_GROUP = 2


def _build_fold_ids_from_dataset(
    full_data: Dataset,
    nfold: int,
    mode: int,
    shuffle: bool,
    seed: int,
) -> np.ndarray:
    """Build deterministic fold IDs in ``[0, nfold - 1]`` natively in C++ from a constructed Dataset."""
    num_data = full_data.num_data()
    out = np.empty(num_data, dtype=np.int32)
    _safe_call(
        _LIB.FLC_BuildFoldIdsFromDataset(
            full_data._handle,
            ctypes.c_int32(int(nfold)),
            ctypes.c_int(int(mode)),
            ctypes.c_int(1 if shuffle else 0),
            ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
    )
    return out


def _make_n_folds(
    *,
    full_data: Dataset,
    folds: Optional[Union[Iterable[Tuple[np.ndarray, np.ndarray]], "_FalcataBaseCrossValidator"]],
    nfold: int,
    params: Dict[str, Any],
    seed: int,
    fpreproc: Optional[_FALCATA_PreprocFunction],
    stratified: bool,
    shuffle: bool,
    eval_train_metric: bool,
) -> CVBooster:
    """Make a n-fold list of Booster from random indices."""
    full_data = full_data.construct()
    num_data = full_data.num_data()
    native_sorted = False
    if folds is not None:
        if not hasattr(folds, "__iter__") and not hasattr(folds, "split"):
            raise AttributeError(
                "folds should be a generator or iterator of (train_idx, test_idx) tuples "
                "or scikit-learn splitter object with split method"
            )
        if hasattr(folds, "split"):
            group_info = full_data.get_group()
            if group_info is not None:
                group_info = np.asarray(group_info, dtype=np.int32)
                flatted_group = np.repeat(range(len(group_info)), repeats=group_info)
            else:
                flatted_group = np.zeros(num_data, dtype=np.int32)
            folds = folds.split(X=np.empty(num_data), y=full_data.get_label(), groups=flatted_group)
    else:
        if any(
            str(params.get(obj_alias, "")).strip().lower()
            in {
                "lambdarank",
                "rank_xendcg",
                "xendcg",
                "xe_ndcg",
                "xe_ndcg_mart",
                "xendcg_mart",
                "query_softmax",
                "querysmax",
                "query_smax",
                "listnet",
                "yetirank",
                "yeti_rank",
            }
            for obj_alias in _ConfigAliases.get("objective")
        ):
            fold_ids = _build_fold_ids_from_dataset(
                full_data=full_data,
                nfold=nfold,
                mode=_C_API_CV_FOLD_GROUP,
                shuffle=False,
                seed=seed,
            )
        elif stratified:
            fold_ids = _build_fold_ids_from_dataset(
                full_data=full_data,
                nfold=nfold,
                mode=_C_API_CV_FOLD_STRATIFIED,
                shuffle=shuffle,
                seed=seed,
            )
        else:
            fold_ids = _build_fold_ids_from_dataset(
                full_data=full_data,
                nfold=nfold,
                mode=_C_API_CV_FOLD_KFOLD,
                shuffle=shuffle,
                seed=seed,
            )
        idx = np.arange(num_data, dtype=np.int32)
        folds = [(idx[fold_ids != f], idx[fold_ids == f]) for f in range(nfold)]
        native_sorted = True

    ret = CVBooster()
    for train_idx, test_idx in folds:
        tr_indices: Any = train_idx if native_sorted else sorted(train_idx)
        va_indices: Any = test_idx if native_sorted else sorted(test_idx)
        train_set = full_data.subset(tr_indices)
        valid_set = full_data.subset(va_indices)
        # run preprocessing on the data set if needed
        if fpreproc is not None:
            train_set, valid_set, tparam = fpreproc(train_set, valid_set, params.copy())
        else:
            tparam = params
        booster_for_fold = Booster(tparam, train_set)
        if eval_train_metric:
            booster_for_fold.add_valid(train_set, "train")
        booster_for_fold.add_valid(valid_set, "valid")
        ret.boosters.append(booster_for_fold)
    return ret


def _agg_cv_result(
    raw_results: List[List[_FALCATA_BoosterEvalMethodResultType]],
) -> List[_FALCATA_BoosterEvalMethodResultWithStandardDeviationType]:
    """Aggregate cross-validation results."""
    # build up 2 maps, of the form:
    #
    # OrderedDict{
    #     (<dataset_name>, <metric_name>): <maximize>
    # }
    #
    # OrderedDict{
    #     (<dataset_name>, <metric_name>): list[<metric_value>]
    # }
    #
    metric_types: Dict[Tuple[str, str], bool] = OrderedDict()
    metric_values: Dict[Tuple[str, str], List[float]] = OrderedDict()
    for one_result in raw_results:
        for dataset_name, metric_name, metric_value, maximize in one_result:
            key = (dataset_name, metric_name)
            metric_types[key] = maximize
            metric_values.setdefault(key, [])
            metric_values[key].append(metric_value)

    # turn that into a list of tuples of the form:
    #
    # [
    #     (<dataset_name>, <metric_name>, mean(<values>), <maximize>, std_dev(<values>))
    # ]
    return [(k[0], k[1], float(np.mean(v)), metric_types[k], float(np.std(v))) for k, v in metric_values.items()]


def _cv_row_to_eval_list(
    mean_row: np.ndarray,
    std_row: np.ndarray,
    slot_meta: List[Tuple[str, str, bool]],
) -> List[_FALCATA_BoosterEvalMethodResultWithStandardDeviationType]:
    return [
        (ds, metric, float(mean_row[j]), higher_better, float(std_row[j]))
        for j, (ds, metric, higher_better) in enumerate(slot_meta)
    ]


def _build_cv_results_dict(
    all_means: np.ndarray,
    all_stds: np.ndarray,
    slot_meta: List[Tuple[str, str, bool]],
    n_keep: int,
) -> Dict[str, List[float]]:
    results: Dict[str, List[float]] = {}
    for slot, (ds_name, metric_name, _) in enumerate(slot_meta):
        results[f"{ds_name} {metric_name}-mean"] = all_means[:n_keep, slot].tolist()
        results[f"{ds_name} {metric_name}-stdv"] = all_stds[:n_keep, slot].tolist()
    return results


def _run_cpp_cv_eval_loop(
    *,
    cvbooster: CVBooster,
    params: Dict[str, Any],
    num_boost_round: int,
    callbacks_after_iter: List[Callable],
    record_cbs: List[callback._RecordEvaluationCallback],
    active_log_cbs: List[callback._LogEvaluationCallback],
    es_cb: Optional[callback._EarlyStoppingCallback],
    eval_data_indices: List[int],
    slot_meta: List[Tuple[str, str, bool]],
) -> Dict[str, List[float]]:
    """Run CV boosting with built-in cross-fold metrics and optional callbacks inside C++."""
    boosters = cvbooster.boosters
    num_slots = len(slot_meta)
    adaptive_chunk = max(1, _CPP_LOOP_INIT_CHUNK // len(boosters))
    all_means = np.empty((num_boost_round, num_slots), dtype=np.float64)
    all_stds = np.empty((num_boost_round, num_slots), dtype=np.float64)
    cur_step = 0

    if callbacks_after_iter:
        # Run iteration 0 in Python so callback initialization (_init, parameter validation,
        # DART detection, and startup log ordering) is 100% identical to the Python loop.
        cvbooster.update(fobj=None)  # type: ignore[call-arg]
        res0 = _agg_cv_result(cvbooster.eval_valid(None))  # type: ignore[call-arg]
        for slot, (_, _, metric_mean, _, metric_std_dev) in enumerate(res0):
            all_means[0, slot] = metric_mean
            all_stds[0, slot] = metric_std_dev
        try:
            env0 = callback.CallbackEnv(
                model=cvbooster,
                params=params,
                iteration=0,
                begin_iteration=0,
                end_iteration=num_boost_round,
                evaluation_result_list=res0,
            )
            for cb in callbacks_after_iter:
                cb(env0)
        except callback.EarlyStopException as earlyStopException:
            cvbooster.best_iteration = earlyStopException.best_iteration + 1
            for bst in boosters:
                bst.best_iteration = cvbooster.best_iteration
            return _build_cv_results_dict(all_means, all_stds, slot_meta, cvbooster.best_iteration)
        cur_step = 1
        if cur_step >= num_boost_round:
            return _build_cv_results_dict(all_means, all_stds, slot_meta, cur_step)

    use_es = es_cb is not None and es_cb.enabled
    stopping_rounds = 0
    min_iterations = 0
    early_stop_active: Optional[np.ndarray] = None
    higher_better_arr: Optional[np.ndarray] = None
    min_delta_arr: Optional[np.ndarray] = None
    es_has_best: Optional[ctypes.c_int] = None
    es_best_score: Optional[np.ndarray] = None
    es_best_iter: Optional[np.ndarray] = None
    es_evals_since_best: Optional[np.ndarray] = None

    if use_es:
        assert es_cb is not None
        stopping_rounds = es_cb.stopping_rounds
        min_iterations = es_cb.min_iterations
        early_stop_active = np.asarray(
            [
                0 if (ds == "train" or (es_cb.first_metric_only and m != es_cb.first_metric)) else 1
                for ds, m, _ in slot_meta
            ],
            dtype=np.int8,
        )
        higher_better_arr = np.asarray([1 if hb else 0 for _, _, hb in slot_meta], dtype=np.int8)
        min_delta_arr = np.asarray(es_cb._deltas, dtype=np.float64)
        has_best_init = len(es_cb.best_score_list) > 0
        es_has_best = ctypes.c_int(1 if has_best_init else 0)
        es_best_score = np.asarray(es_cb.best_score, dtype=np.float64)
        es_best_iter = np.asarray(es_cb.best_iter, dtype=np.intc)
        if has_best_init:
            es_evals_since_best = np.asarray(es_cb.evals_since_best, dtype=np.intc)
        else:
            es_evals_since_best = np.zeros(num_slots, dtype=np.intc)

    eval_indices_arr = np.asarray(eval_data_indices, dtype=np.intc)
    stop_reason = 0
    winning_slot = -1
    next_log_step = -1

    while cur_step < num_boost_round:
        if active_log_cbs:
            if cur_step > next_log_step:
                next_log_step = _next_log_eval_step(cur_step, 0, num_boost_round, 1, active_log_cbs)
            chunk_iters = min(next_log_step - cur_step + 1, adaptive_chunk)
        else:
            chunk_iters = min(num_boost_round - cur_step, adaptive_chunk)

        chunk_means = all_means[cur_step : cur_step + chunk_iters]
        chunk_stds = all_stds[cur_step : cur_step + chunk_iters]

        t0 = time.perf_counter()
        completed_iters, num_evals, stop_reason, winning_slot = _cv_boosters_update_many_with_eval(
            boosters,
            num_iters=chunk_iters,
            init_iteration=0,
            start_step=cur_step,
            total_iters=num_boost_round,
            eval_freq=1,
            eval_data_indices=eval_indices_arr,
            stopping_rounds=stopping_rounds,
            min_iterations=min_iterations,
            early_stop_active=early_stop_active,
            higher_better=higher_better_arr,
            min_delta=min_delta_arr,
            es_has_best=es_has_best,
            es_best_score=es_best_score,
            es_best_iter=es_best_iter,
            es_evals_since_best=es_evals_since_best,
            es_best_mean_rows=None,
            es_best_std_rows=None,
            out_eval_means=chunk_means,
            out_eval_stds=chunk_stds,
            out_last_eval_means=None,
            out_last_eval_stds=None,
        )
        elapsed_s = time.perf_counter() - t0
        adaptive_chunk = _next_adaptive_chunk(adaptive_chunk, completed_iters, elapsed_s)

        if num_evals > 0 and record_cbs:
            valid_means = chunk_means[:num_evals]
            valid_stds = chunk_stds[:num_evals]
            for rec_cb in record_cbs:
                for slot, (ds_name, metric_name, _) in enumerate(slot_meta):
                    rec_cb.eval_result[ds_name][f"{metric_name}-mean"].extend(valid_means[:, slot].tolist())
                    rec_cb.eval_result[ds_name][f"{metric_name}-stdv"].extend(valid_stds[:, slot].tolist())

        last_executed_step = cur_step + completed_iters - 1
        cur_step += completed_iters

        if active_log_cbs and num_evals > 0:
            if any((last_executed_step + 1) % cb.period == 0 for cb in active_log_cbs):
                log_eval_list = _cv_row_to_eval_list(
                    all_means[last_executed_step], all_stds[last_executed_step], slot_meta
                )
                log_env = callback.CallbackEnv(
                    model=cvbooster,
                    params=params,
                    iteration=last_executed_step,
                    begin_iteration=0,
                    end_iteration=num_boost_round,
                    evaluation_result_list=log_eval_list,
                )
                for log_cb in active_log_cbs:
                    log_cb(log_env)

        if stop_reason != 0:
            break

    n_keep = cur_step
    if use_es:
        assert es_cb is not None
        assert es_has_best is not None
        assert es_best_score is not None
        assert es_best_iter is not None
        assert es_evals_since_best is not None
        if es_has_best.value != 0:
            n_populated = (winning_slot + 1) if es_has_best.value == 2 else num_slots
            es_cb.best_score = [float(es_best_score[k]) for k in range(num_slots)]
            es_cb.best_iter = [int(es_best_iter[k]) for k in range(num_slots)]
            es_cb.evals_since_best = [int(es_evals_since_best[k]) for k in range(n_populated)]
            es_cb.best_score_list = [
                _cv_row_to_eval_list(all_means[int(es_best_iter[k])], all_stds[int(es_best_iter[k])], slot_meta)
                for k in range(n_populated)
            ]

        if stop_reason in (1, 2):
            best_iter = int(es_best_iter[winning_slot])
            best_eval_list = _cv_row_to_eval_list(all_means[best_iter], all_stds[best_iter], slot_meta)
            if es_cb.verbose:
                best_score_str = "\t".join([callback._format_eval_result(x, show_stdv=True) for x in best_eval_list])
                if stop_reason == 1:
                    _log_info(f"Early stopping, best iteration is:\n[{best_iter + 1}]\t{best_score_str}")
                else:
                    _log_info(f"Did not meet early stopping. Best iteration is:\n[{best_iter + 1}]\t{best_score_str}")
                if es_cb.first_metric_only:
                    _log_info(f"Evaluated only: {slot_meta[winning_slot][1]}")
            cvbooster.best_iteration = best_iter + 1
            for bst in boosters:
                bst.best_iteration = cvbooster.best_iteration
            n_keep = cvbooster.best_iteration

    return _build_cv_results_dict(all_means, all_stds, slot_meta, n_keep)


def _try_cpp_cv_loop(
    *,
    cvbooster: CVBooster,
    params: Dict[str, Any],
    num_boost_round: int,
    fobj: Optional[_FALCATA_CustomObjectiveFunction],
    feval: Optional[Union[_FALCATA_CustomMetricFunction, List[_FALCATA_CustomMetricFunction]]],
    callbacks_before_iter: List[Callable],
    callbacks_after_iter: List[Callable],
) -> Optional[Dict[str, List[float]]]:
    """Run CV boosting, cross-fold metric aggregation, and optional early stopping inside C++.

    Returns the aggregated CV results dict if handled, or ``None`` to fall back to the
    per-iteration Python loop.
    """
    boosters = cvbooster.boosters
    classified = (
        None
        if (not boosters or fobj is not None or feval is not None or callbacks_before_iter)
        else _classify_fast_callbacks(callbacks_after_iter)
    )
    if classified is None:
        return None
    record_cbs, log_cbs, es_cb = classified
    active_log_cbs = [cb for cb in log_cbs if cb.period > 0]

    eval_data_indices, slot_meta = boosters[0]._get_eval_metadata(include_train=False)
    for bst in boosters[1:]:
        fold_indices, fold_meta = bst._get_eval_metadata(include_train=False)
        if fold_indices != eval_data_indices or fold_meta != slot_meta:
            return None

    slot_keys = [(ds_name, metric_name) for ds_name, metric_name, _ in slot_meta]
    if len(set(slot_keys)) != len(slot_keys):
        return None

    # Branch 1: No built-in metrics (e.g. metrics="None").
    if not slot_meta:
        cur_step = 0
        if callbacks_after_iter:
            cvbooster.update(fobj=None)  # type: ignore[call-arg]
            env0 = callback.CallbackEnv(
                model=cvbooster,
                params=params,
                iteration=0,
                begin_iteration=0,
                end_iteration=num_boost_round,
                evaluation_result_list=[],
            )
            for cb in callbacks_after_iter:
                cb(env0)
            cur_step = 1
        adaptive_chunk = max(1, _CPP_LOOP_INIT_CHUNK // len(boosters))
        empty_indices = np.empty(0, dtype=np.intc)
        while cur_step < num_boost_round:
            chunk_iters = min(num_boost_round - cur_step, adaptive_chunk)
            t0 = time.perf_counter()
            completed_iters, _, stop_reason, _ = _cv_boosters_update_many_with_eval(
                boosters,
                num_iters=chunk_iters,
                init_iteration=0,
                start_step=cur_step,
                total_iters=num_boost_round,
                eval_freq=1,
                eval_data_indices=empty_indices,
                stopping_rounds=0,
                min_iterations=0,
                early_stop_active=None,
                higher_better=None,
                min_delta=None,
                es_has_best=None,
                es_best_score=None,
                es_best_iter=None,
                es_evals_since_best=None,
                es_best_mean_rows=None,
                es_best_std_rows=None,
                out_eval_means=None,
                out_eval_stds=None,
                out_last_eval_means=None,
                out_last_eval_stds=None,
            )
            elapsed_s = time.perf_counter() - t0
            adaptive_chunk = _next_adaptive_chunk(adaptive_chunk, completed_iters, elapsed_s)
            cur_step += completed_iters
            if stop_reason != 0:
                break
        return {}

    # oob_early_stopping_window can end training in the first iteration, which the C++ loop leaves to Python
    # (fpreproc may have set it for each fold)
    if any(_oob_window(booster.params) > 0 for booster in cvbooster.boosters):
        return None

    # Branch 2: Built-in metrics with optional record_evaluation / log_evaluation / early_stopping.
    return _run_cpp_cv_eval_loop(
        cvbooster=cvbooster,
        params=params,
        num_boost_round=num_boost_round,
        callbacks_after_iter=callbacks_after_iter,
        record_cbs=record_cbs,
        active_log_cbs=active_log_cbs,
        es_cb=es_cb,
        eval_data_indices=eval_data_indices,
        slot_meta=slot_meta,
    )


class _BatchedCVIneligible(Exception):
    """Internal sentinel raised when a cv() configuration must fall back to the legacy loop."""


def _try_batched_cuda_cv(
    *,
    params: Dict[str, Any],
    train_set: Dataset,
    num_boost_round: int,
    folds: Optional[Union[Iterable[Tuple[np.ndarray, np.ndarray]], "_FalcataBaseCrossValidator"]],
    nfold: int,
    stratified: bool,
    shuffle: bool,
    fobj: Optional[_FALCATA_CustomObjectiveFunction],
    feval: Optional[Union[_FALCATA_CustomMetricFunction, List[_FALCATA_CustomMetricFunction]]],
    init_model: Optional[Union[str, Path, Booster]],
    fpreproc: Optional[_FALCATA_PreprocFunction],
    seed: int,
    callbacks: Optional[List[Callable]],
    eval_train_metric: bool,
    return_cvbooster: bool,
    return_oof: bool,
    early_stopping_mode: str,
    seeds: str,
    batched: Union[str, bool],
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Run all-folds-at-once shared-dataset GPU CV when eligible; return (None, reason) to fall back."""
    if batched not in ("auto", True, False):
        raise ValueError(f"batched must be 'auto', True, or False, got {batched!r}")
    if early_stopping_mode not in ("mean", "per_fold"):
        raise ValueError(f"early_stopping_mode must be 'mean' or 'per_fold', got {early_stopping_mode!r}")
    if seeds not in ("shared", "per_member"):
        raise ValueError(f"seeds must be 'shared' or 'per_member', got {seeds!r}")

    if batched is False:
        return None, "batched=False"

    def _reject(reason: str) -> None:
        if batched is True:
            raise FalcataError(f"batched=True CUDA CV is not supported for this configuration: {reason}")
        raise _BatchedCVIneligible(reason)

    try:
        # Canonicalize parameter aliases with C++-matching precedence (main name wins, then sorted aliases)
        # so Python buffer sizing and eligibility checks always agree with C++ Config::Set.
        canon_params = dict(params)
        for _key in (
            "device_type",
            "boosting",
            "data_sample_strategy",
            "objective",
            "num_class",
            "eval_at",
            "metric",
            "multi_error_top_k",
            "early_stopping_round",
            "early_stopping_min_delta",
            "langevin",
            "model_shrink_rate",
            "era_split_mode",
            "nesterov",
        ):
            if any(a in canon_params for a in _ConfigAliases.get(_key)):
                canon_params = _choose_param_value(_key, canon_params, None)

        dev_raw = canon_params.get("device_type")
        use_metal_cv = False
        if dev_raw is not None:
            dev = str(dev_raw).lower()
            if dev == "metal":
                use_metal_cv = True
            elif dev != "cuda":
                _reject(f"device_type={dev!r} is not CUDA or Metal")
        elif batched == "auto":
            raise _BatchedCVIneligible(
                "device_type is unset under batched='auto' (pass device_type='cuda'/'metal' or batched=True)"
            )

        if fobj is not None or feval is not None or fpreproc is not None or init_model is not None or eval_train_metric:
            _reject("fobj, feval, fpreproc, init_model, and eval_train_metric require the legacy CV loop")
        has_init_score = (
            train_set.init_score is not None if train_set._handle is None else train_set.get_init_score() is not None
        )
        if has_init_score:
            _reject("Dataset init_score is not supported in batched CUDA CV")

        boosting = canon_params.get("boosting")
        if boosting is not None and str(boosting).lower() != "gbdt":
            _reject(f"boosting={boosting!r} (only 'gbdt' is supported)")

        sample_strategy = canon_params.get("data_sample_strategy")
        if sample_strategy is not None and str(sample_strategy).lower() != "bagging":
            _reject(f"data_sample_strategy={sample_strategy!r} (only 'bagging' is supported)")

        if canon_params.get("langevin"):
            _reject("langevin=True is not supported in batched CUDA CV")
        if float(canon_params.get("model_shrink_rate") or 0.0) > 0.0:
            _reject("model_shrink_rate > 0 is not supported in batched CUDA CV")

        for alias in _ConfigAliases.get("pos_bagging_fraction"):
            if alias in params and abs(float(params[alias]) - 1.0) > 1e-12:
                _reject("pos_bagging_fraction != 1.0 is not supported")
        for alias in _ConfigAliases.get("neg_bagging_fraction"):
            if alias in params and abs(float(params[alias]) - 1.0) > 1e-12:
                _reject("neg_bagging_fraction != 1.0 is not supported")
        for alias in _ConfigAliases.get("reg_sqrt"):
            if params.get(alias, False):
                _reject("reg_sqrt=True is not supported")
        for alias in _ConfigAliases.get("linear_tree"):
            if params.get(alias, False):
                _reject("linear_tree=True is not supported")
        for alias in _ConfigAliases.get("bagging_by_query"):
            if params.get(alias, False):
                _reject("bagging_by_query=True is not supported")
        if int(params.get("trees_per_gradient", 1)) > 1:
            _reject("trees_per_gradient > 1 is not supported")
        if _oob_window(params) > 0:
            _reject("oob_early_stopping_window > 0 is not supported")
        for alias in _ConfigAliases.get("interaction_constraints"):
            if params.get(alias):
                _reject("interaction_constraints is not supported")
        for alias in _ConfigAliases.get("forcedsplits_filename"):
            if params.get(alias):
                _reject("forcedsplits_filename is not supported")
        if str(canon_params.get("tree_mode", "scalar")).strip().lower() == "vector_leaf":
            _reject("tree_mode='vector_leaf' is not supported in batched CUDA CV")
        era_mode = str(canon_params.get("era_split_mode", "none")).strip().lower()
        if era_mode not in ("none", "off", "false", ""):
            _reject(f"era_split_mode='{era_mode}' is not supported in batched CUDA CV")
        nesterov_raw = canon_params.get("nesterov", False)
        if _is_native_truthy(nesterov_raw):
            _reject("nesterov=True is not supported in batched CUDA CV")
        pgbm_raw = canon_params.get("pgbm_leaf_variance", False)
        if _is_native_truthy(pgbm_raw):
            _reject("pgbm_leaf_variance=True is not supported in batched CUDA CV")
        fn_lambda_raw = canon_params.get("feature_neutral_lambda", 0.0)
        if fn_lambda_raw is not None and float(fn_lambda_raw) > 0.0:
            _reject("feature_neutral_lambda > 0 is not supported in batched CUDA CV")

        obj_raw = canon_params.get("objective")
        obj = "regression" if obj_raw is None else str(obj_raw).lower()
        is_reg = obj in (
            "regression",
            "regression_l2",
            "l2",
            "mean_squared_error",
            "mse",
            "l2_root",
            "root_mean_squared_error",
            "rmse",
        )
        is_focal = obj in ("focal", "binary_focal", "focal_loss")
        is_bin = obj in ("binary", "binary_logloss") or is_focal
        is_mc = obj in ("multiclass", "softmax")
        is_rank = obj in (
            "lambdarank",
            "rank_xendcg",
            "xendcg",
            "xe_ndcg",
            "xe_ndcg_mart",
            "xendcg_mart",
            "query_softmax",
            "querysmax",
            "query_smax",
            "listnet",
            "yetirank",
            "yeti_rank",
        )
        if use_metal_cv and return_cvbooster and batched == "auto":
            _reject("return_cvbooster=True uses legacy Metal CV to preserve attached validation datasets")
        if not (is_reg or is_bin or is_mc or is_rank):
            _reject(f"objective={obj!r} (only regression L2, binary, focal, multiclass, and ranking are supported)")

        num_class = 1
        if is_mc:
            nc_raw = canon_params.get("num_class")
            if nc_raw is None or int(nc_raw) < 2:
                _reject("multiclass requires num_class >= 2")
            assert nc_raw is not None
            num_class = int(nc_raw)

        # Parse eval_at for ranking objectives (single cutoff supported in batched CUDA CV;
        # unset eval_at defaults to [1,2,3,4,5] in LightGBM/Falcata, which produces 5 metrics).
        rank_eval_at = 1
        if is_rank:
            eval_at_raw = canon_params.get("eval_at")
            if eval_at_raw is None:
                _reject(
                    "ranking batched CUDA CV requires a single eval_at cutoff (e.g. eval_at=[5]); "
                    "unset eval_at defaults to [1, 2, 3, 4, 5]"
                )
            assert eval_at_raw is not None
            if isinstance(eval_at_raw, str):
                parts = [int(p.strip()) for p in eval_at_raw.split(",") if p.strip()]
            elif isinstance(eval_at_raw, (int, np.integer)):
                parts = [int(eval_at_raw)]
            else:
                parts = [int(p) for p in eval_at_raw]
            if len(parts) != 1:
                _reject("multiple eval_at positions are not supported in batched CUDA CV")
            if parts[0] <= 0:
                _reject(f"eval_at must be positive, got {parts[0]}")
            rank_eval_at = parts[0]

        from .ensemble import (  # noqa: PLC0415
            _ES_MEAN,
            _ES_NONE,
            _ES_PER_FOLD,
            _VALID_METRIC_BINARY_AP,
            _VALID_METRIC_BINARY_AUC,
            _VALID_METRIC_BINARY_FOCAL,
            _VALID_METRIC_BINARY_LOGLOSS,
            _VALID_METRIC_L2,
            _VALID_METRIC_MULTI_ERROR,
            _VALID_METRIC_MULTI_LOGLOSS,
            _VALID_METRIC_NDCG,
            _VALID_METRIC_RMSE,
            TimeSeriesSplit,
            _run_ensemble_train_cuda,
        )
        from .imbalance import _POLICY_FOLD_MASK  # noqa: PLC0415

        # Validate metrics (including aliases like 'metrics'): single built-in loss matching objective.
        metric_param = canon_params.get("metric")
        if metric_param is None:
            if is_reg:
                metric_name = "l2"
                valid_metric_kind = _VALID_METRIC_L2
            elif is_focal:
                metric_name = "binary_focal"
                valid_metric_kind = _VALID_METRIC_BINARY_FOCAL
            elif is_bin:
                metric_name = "binary_logloss"
                valid_metric_kind = _VALID_METRIC_BINARY_LOGLOSS
            elif is_mc:
                metric_name = "multi_logloss"
                valid_metric_kind = _VALID_METRIC_MULTI_LOGLOSS
            else:
                metric_name = f"ndcg@{rank_eval_at}"
                valid_metric_kind = _VALID_METRIC_NDCG
        else:
            m_list = [metric_param] if isinstance(metric_param, str) else list(metric_param)
            if len(m_list) != 1:
                _reject("multiple metrics are not supported")
            m0 = str(m_list[0]).lower()
            if is_reg and m0 in ("rmse", "l2_root", "root_mean_squared_error"):
                metric_name = "rmse"
                valid_metric_kind = _VALID_METRIC_RMSE
            elif is_reg and m0 in ("l2", "regression", "regression_l2", "mse", "mean_squared_error"):
                metric_name = "l2"
                valid_metric_kind = _VALID_METRIC_L2
            elif is_bin and m0 in ("binary_logloss", "binary"):
                metric_name = "binary_logloss"
                valid_metric_kind = _VALID_METRIC_BINARY_LOGLOSS
            elif is_bin and m0 in ("binary_focal", "focal", "focal_loss"):
                metric_name = "binary_focal"
                valid_metric_kind = _VALID_METRIC_BINARY_FOCAL
            elif is_bin and m0 in ("average_precision",):
                metric_name = "average_precision"
                valid_metric_kind = _VALID_METRIC_BINARY_AP
            elif is_bin and m0 in ("auc",):
                metric_name = "auc"
                valid_metric_kind = _VALID_METRIC_BINARY_AUC
            elif is_mc and m0 in (
                "multi_logloss",
                "multiclass",
                "softmax",
                "multiclassova",
                "multiclass_ova",
                "ova",
                "ovr",
            ):
                metric_name = "multi_logloss"
                valid_metric_kind = _VALID_METRIC_MULTI_LOGLOSS
            elif is_mc and m0 in ("multi_error",):
                if int(canon_params.get("multi_error_top_k") or 1) != 1:
                    _reject("multi_error_top_k != 1 is not supported in batched CUDA CV")
                metric_name = "multi_error"
                valid_metric_kind = _VALID_METRIC_MULTI_ERROR
            elif is_rank and m0 in (
                "ndcg",
                "lambdarank",
                "rank_xendcg",
                "xendcg",
                "xe_ndcg",
                "xe_ndcg_mart",
                "xendcg_mart",
                "query_softmax",
                "querysmax",
                "query_smax",
                "listnet",
                "yetirank",
                "yeti_rank",
            ):
                metric_name = f"ndcg@{rank_eval_at}"
                valid_metric_kind = _VALID_METRIC_NDCG
            else:
                _reject(f"metric={m0!r} is not supported for objective={obj!r}")

        # Validate callbacks: optional early_stopping (supporting min_delta via base_config).
        param_es_min_delta_set = "early_stopping_min_delta" in canon_params
        param_es_min_delta = float(canon_params.get("early_stopping_min_delta") or 0.0)
        if param_es_min_delta < 0.0:
            _reject(f"negative early_stopping_min_delta={param_es_min_delta} is not supported")
        es_rounds = int(canon_params.get("early_stopping_round") or 0)
        cb_min_deltas: List[float] = []
        if callbacks:
            for cb in callbacks:
                if isinstance(cb, callback._EarlyStoppingCallback):
                    if not callback._should_enable_early_stopping(cb.stopping_rounds):
                        continue
                    raw_md = cb.min_delta
                    if isinstance(raw_md, list):
                        if len(raw_md) == 0:
                            cb_md = 0.0
                        elif len(raw_md) == 1:
                            cb_md = float(raw_md[0])
                        else:
                            _reject("multi-element list early_stopping min_delta is not supported")
                    else:
                        cb_md = float(raw_md)
                    if cb_md < 0.0:
                        _reject(f"negative early_stopping min_delta={cb_md} is not supported")
                    if cb.min_iterations != 0:
                        _reject("non-zero early_stopping min_iterations is not supported")
                    if es_rounds > 0 and es_rounds != int(cb.stopping_rounds):
                        _reject("conflicting early_stopping_round values are not supported")
                    es_rounds = int(cb.stopping_rounds)
                    cb_min_deltas.append(cb_md)
                else:
                    _reject(f"callback {type(cb).__name__} is not supported in batched CUDA CV")
        if len(cb_min_deltas) > 1 and any(d != cb_min_deltas[0] for d in cb_min_deltas[1:]):
            _reject("conflicting early_stopping min_delta values across callbacks are not supported")
        if cb_min_deltas:
            cb_md0 = cb_min_deltas[0]
            if param_es_min_delta_set and param_es_min_delta != cb_md0:
                _reject("conflicting params early_stopping_min_delta and callback min_delta are not supported")
            es_min_delta = cb_md0
        else:
            es_min_delta = param_es_min_delta

        full_data = train_set.construct()
        if full_data.get_init_score() is not None:
            _reject("Dataset init_score is not supported in batched CUDA CV")
        if is_rank:
            q_info = full_data.get_group()
            if q_info is None or len(q_info) == 0:
                _reject("ranking objective requires Dataset group/query metadata")
            if full_data.get_position() is not None:
                _reject("ranking with position debiasing is not supported in batched CUDA CV")
        num_data = full_data.num_data()
        if num_data <= 0:
            _reject("empty dataset")

        # Build 1-byte fold_ids[num_data] (plus optional contiguous [train_start, train_end) ranges for
        # TimeSeriesSplit / chronological CV where train_idx is a contiguous prefix/rolling window).
        fold_ids: Optional[np.ndarray] = None
        member_train_starts: Optional[List[int]] = None
        member_train_ends: Optional[List[int]] = None
        k = nfold
        if folds is not None:
            if isinstance(folds, TimeSeriesSplit):
                tr_s, tr_e, te_s, te_e = folds.fold_ranges(num_data)
                k = len(tr_s)
                if k < 2 or k > 254:
                    _reject(f"number of TimeSeriesSplit folds {k} outside [2, 254]")
                fids = np.full(num_data, 255, dtype=np.uint8)
                for f_idx in range(k):
                    fids[int(te_s[f_idx]) : int(te_e[f_idx])] = f_idx
                fold_ids = fids
                member_train_starts = [int(v) for v in tr_s]
                member_train_ends = [int(v) for v in tr_e]
            elif hasattr(folds, "fold_ids"):
                fold_ids = np.asarray(folds.fold_ids(), dtype=np.uint8)
                if fold_ids.ndim != 1 or fold_ids.shape[0] != num_data:
                    _reject("folds.fold_ids() length does not match dataset rows")
                k = int(fold_ids.max()) + 1
                counts = np.bincount(fold_ids, minlength=k)
                if k < 2 or k > 255 or np.any(counts <= 0) or np.any(counts >= num_data):
                    _reject("folds must form a valid partition with 2..255 non-empty folds")
            else:
                if hasattr(folds, "split"):
                    group_info = full_data.get_group()
                    if group_info is not None:
                        group_info = np.asarray(group_info, dtype=np.int32)
                        flatted_group = np.repeat(range(len(group_info)), repeats=group_info)
                    else:
                        flatted_group = np.zeros(num_data, dtype=np.int32)
                    fold_iter = list(folds.split(X=np.empty(num_data), y=full_data.get_label(), groups=flatted_group))
                else:
                    fold_iter = list(folds)
                k = len(fold_iter)
                if k < 2 or k > 255:
                    _reject(f"number of folds {k} outside [2, 255]")
                # Accept either:
                #   (a) a complete disjoint partition where train_idx is the exact unique complement of test_idx, OR
                #   (b) disjoint validation folds where each train_idx is a contiguous range [tr_start, tr_end)
                #       disjoint from its own test_idx (e.g. sklearn.model_selection.TimeSeriesSplit).
                fids = np.full(num_data, 255, dtype=np.uint8)
                assigned = 0
                is_complete_partition = True
                range_starts: List[int] = []
                range_ends: List[int] = []
                all_contiguous_ranges = True
                for f_idx, (tr_idx, te_idx) in enumerate(fold_iter):
                    tr_arr = np.asarray(tr_idx, dtype=np.int64).ravel()
                    te_arr = np.asarray(te_idx, dtype=np.int64).ravel()
                    if len(tr_arr) == 0 or len(te_arr) == 0:
                        _reject("folds must have non-empty train and validation indices")
                    if tr_arr.min() < 0 or tr_arr.max() >= num_data or te_arr.min() < 0 or te_arr.max() >= num_data:
                        _reject("fold indices out of bounds")
                    fold_mask = np.zeros(num_data, dtype=np.bool_)
                    fold_mask[te_arr] = True
                    if int(fold_mask.sum()) != len(te_arr):
                        _reject("fold contains duplicate validation indices")
                    if np.any(fold_mask[tr_arr]):
                        _reject("fold has overlapping train and validation indices")
                    if np.any(fids[te_arr] != 255):
                        _reject("folds have overlapping validation indices across folds")
                    fids[te_arr] = f_idx
                    assigned += len(te_arr)

                    # Check complete complement condition
                    if len(tr_arr) + len(te_arr) == num_data:
                        fold_mask[tr_arr] = True
                        if not bool(np.all(fold_mask)):
                            is_complete_partition = False
                    else:
                        is_complete_partition = False

                    # Check contiguous range condition [tr_min, tr_max + 1)
                    if all_contiguous_ranges:
                        tr_sorted = np.sort(tr_arr)
                        if tr_sorted[-1] - tr_sorted[0] + 1 == len(tr_sorted) and (
                            len(tr_sorted) <= 1 or bool(np.all(np.diff(tr_sorted) == 1))
                        ):
                            range_starts.append(int(tr_sorted[0]))
                            range_ends.append(int(tr_sorted[-1]) + 1)
                        else:
                            all_contiguous_ranges = False

                if is_complete_partition and assigned == num_data:
                    fold_ids = fids
                elif all_contiguous_ranges and k <= 254:
                    fold_ids = fids
                    member_train_starts = range_starts
                    member_train_ends = range_ends
                else:
                    _reject(
                        "folds must either have train as the exact complement of disjoint validation folds, "
                        "or use contiguous training ranges with disjoint validation folds (such as TimeSeriesSplit)"
                    )
        else:
            if nfold < 2 or nfold > 255:
                _reject(f"nfold={nfold} outside [2, 255]")
            if nfold > num_data:
                _reject(f"nfold={nfold} exceeds num_data={num_data}")
            if is_rank:
                q_info = full_data.get_group()
                if q_info is not None and nfold > len(q_info):
                    _reject(f"nfold={nfold} exceeds num_queries={len(q_info)}")
                mode = _C_API_CV_FOLD_GROUP
                eff_shuffle = False
            else:
                mode = _C_API_CV_FOLD_STRATIFIED if stratified else _C_API_CV_FOLD_KFOLD
                eff_shuffle = shuffle
            fold_ids = _build_fold_ids_from_dataset(
                full_data=full_data,
                nfold=nfold,
                mode=mode,
                shuffle=eff_shuffle,
                seed=seed,
            ).astype(np.uint8, copy=False)

        if is_rank and fold_ids is not None:
            # Vectorized query integrity check before entering C++ (gives a clean fallback under batched='auto'
            # if a caller supplied a non-query-aligned splitter such as row-level TimeSeriesSplit).
            q_sizes = np.asarray(full_data.get_group(), dtype=np.int64)
            nz = q_sizes > 0
            q_ends_all = np.cumsum(q_sizes)
            q_starts = (q_ends_all - q_sizes)[nz]
            q_ends = q_ends_all[nz]
            if len(q_starts) > 0:
                expected_fids = np.repeat(fold_ids[q_starts], q_sizes[nz])
                if not bool(np.array_equal(fold_ids, expected_fids)):
                    _reject("ranking folds split a query across multiple folds (use query-aligned folds)")
                if member_train_starts is not None and member_train_ends is not None:
                    for ts_i, te_i in zip(member_train_starts, member_train_ends, strict=True):
                        overlaps = (q_starts < te_i) & (q_ends > ts_i)
                        contained = (q_starts >= ts_i) & (q_ends <= te_i)
                        if bool(np.any(overlaps & ~contained)):
                            _reject(
                                "ranking time-series train window splits a query (align test_size/gap to query size)"
                            )
        if valid_metric_kind == _VALID_METRIC_BINARY_AP and fold_ids is not None:
            # Ordinary AveragePrecisionMetric returns 1.0 on folds with zero positive weight, whereas
            # batched AP returns 0.0 (matching sklearn). Fall back when any fold has zero positive
            # weight so batched='auto' preserves exact parity with ordinary CV.
            y_all = np.asarray(full_data.get_label(), dtype=np.float64)
            w_all = full_data.get_weight()
            w_pos = (y_all > 0.0).astype(np.float64)
            if w_all is not None:
                w_pos *= np.asarray(w_all, dtype=np.float64)
            for f_idx in range(k):
                if float(np.sum(w_pos[fold_ids == f_idx])) <= 0.0:
                    _reject("average_precision with zero-positive validation fold falls back to ordinary CV")
    except _BatchedCVIneligible as exc:
        return None, str(exc)

    base_p = dict(canon_params)
    base_p.pop("early_stopping_round", None)
    if es_min_delta != 0.0:
        base_p["early_stopping_min_delta"] = es_min_delta
    base_p.setdefault("device_type", "cuda")
    if base_p.get("objective") is None:
        base_p["objective"] = "regression"

    es_mode_int = _ES_NONE
    if es_rounds > 0:
        es_mode_int = _ES_PER_FOLD if early_stopping_mode == "per_fold" else _ES_MEAN

    member_ov: List[Dict[str, Any]] = []
    for f_idx in range(k):
        if seeds == "per_member":
            member_ov.append(
                {
                    "bagging_seed": seed + f_idx,
                    "feature_fraction_seed": seed + f_idx,
                    "extra_seed": seed + f_idx,
                }
            )
        else:
            member_ov.append({})

    num_gpu_req = 1
    for alias in _ConfigAliases.get("num_gpu"):
        if alias in base_p:
            num_gpu_req = max(num_gpu_req, int(base_p[alias]))

    try:
        res = _run_ensemble_train_cuda(
            train_set=full_data,
            base_params=base_p,
            member_overrides=member_ov,
            member_row_policies=[_POLICY_FOLD_MASK] * k,
            member_fold_ids=list(range(k)),
            member_row_params=[1.0] * k,
            member_row_stochastic=[1] * k,
            member_seeds=[seed] * k,
            member_max_iterations=[-1] * k,
            fold_ids=fold_ids,
            base_row_mult=None,
            shared_feature_sampling=(seeds == "shared"),
            num_boost_round=num_boost_round,
            early_stopping_rounds=es_rounds,
            early_stopping_mode=es_mode_int,
            return_oof=return_oof,
            oof_raw_score=False,
            valid_metric_kind=valid_metric_kind,
            use_metal=use_metal_cv,
            member_train_starts=member_train_starts,
            member_train_ends=member_train_ends,
            num_class=num_class,
        )
    except FalcataError as exc:
        # In batched="auto" mode with num_gpu > 1, a dataset that exceeds a single GPU's VRAM
        # cannot be replicated per fold; fall back cleanly to sequential row-partitioned NCCL CV.
        if batched == "auto" and num_gpu_req > 1 and "out of memory" in str(exc).lower():
            return None, str(exc)
        raise

    vm = res["valid_metrics"]  # shape (completed, k) — exact requested metric (L2, RMSE, logloss, or focal)

    n_keep = res["completed_iterations"]
    if es_rounds > 0 and es_mode_int == _ES_MEAN and res["global_best_iteration"] > 0:
        n_keep = res["global_best_iteration"]

    means = np.mean(vm[:n_keep], axis=1).tolist()
    stds = np.std(vm[:n_keep], axis=1).tolist()

    out: Dict[str, Any] = {
        f"valid {metric_name}-mean": means,
        f"valid {metric_name}-stdv": stds,
    }
    if return_cvbooster:
        cvb = CVBooster()
        cvb.boosters = res["boosters"]
        cvb.best_iteration = res["global_best_iteration"] if res["global_best_iteration"] > 0 else -1
        out["cvbooster"] = cvb
    if return_oof:
        out["oof_predictions"] = res["oof_predictions"]
    if early_stopping_mode == "per_fold":
        out["best_iterations"] = res["best_iterations"]
    return out, None


def cv(
    params: Dict[str, Any],
    train_set: Dataset,
    num_boost_round: int = 100,
    folds: Optional[Union[Iterable[Tuple[np.ndarray, np.ndarray]], "_FalcataBaseCrossValidator"]] = None,
    nfold: int = 5,
    stratified: bool = True,
    shuffle: bool = True,
    metrics: Optional[Union[str, List[str]]] = None,
    feval: Optional[Union[_FALCATA_CustomMetricFunction, List[_FALCATA_CustomMetricFunction]]] = None,
    init_model: Optional[Union[str, Path, Booster]] = None,
    fpreproc: Optional[_FALCATA_PreprocFunction] = None,
    seed: int = 0,
    callbacks: Optional[List[Callable]] = None,
    eval_train_metric: bool = False,
    return_cvbooster: bool = False,
    *,
    batched: Union[str, bool] = "auto",
    early_stopping_mode: str = "mean",
    return_oof: bool = False,
    seeds: str = "shared",
) -> Dict[str, Union[List[float], CVBooster]]:
    """Perform the cross-validation with given parameters.

    Parameters
    ----------
    params : dict
        Parameters for training. Values passed through ``params`` take precedence over those
        supplied via arguments.
    train_set : Dataset
        Data to be trained on.
    num_boost_round : int, optional (default=100)
        Number of boosting iterations.
    folds : generator or iterator of (train_idx, test_idx) tuples, scikit-learn splitter object or None, optional (default=None)
        If generator or iterator, it should yield the train and test indices for each fold.
        If object, it should be one of the scikit-learn splitter classes
        (https://scikit-learn.org/stable/modules/classes.html#splitter-classes)
        and have ``split`` method.
        This argument has highest priority over other data split arguments.
    nfold : int, optional (default=5)
        Number of folds in CV.
    stratified : bool, optional (default=True)
        Whether to perform stratified sampling.
    shuffle : bool, optional (default=True)
        Whether to shuffle before splitting data.
    metrics : str, list of str, or None, optional (default=None)
        Evaluation metrics to be monitored while CV.
        If not None, the metric in ``params`` will be overridden.
    feval : callable, list of callable, or None, optional (default=None)
        Customized evaluation function.
        Each evaluation function should accept two parameters: preds, eval_data,
        and return (metric_name, metric_value, maximize) or list of such tuples.

            preds : numpy 1-D array or numpy 2-D array (for multi-class task)
                The predicted values.
                For multi-class task, preds are numpy 2-D array of shape = [n_samples, n_classes].
                If custom objective function is used, predicted values are returned before any transformation,
                e.g. they are raw margin instead of probability of positive class for binary task in this case.
            eval_data : Dataset
                A ``Dataset`` to evaluate.
            metric_name : str
                Unique identifier for the metric (e.g. "custom_adjusted_mse").
            metric_value : float
                Value of the evaluation metric.
            maximize : bool
                Are higher values better? e.g. ``True`` for AUC and ``False`` for binary error.

        To ignore the default metric corresponding to the used objective,
        set ``metrics`` to the string ``"None"``.
    init_model : str, pathlib.Path, Booster or None, optional (default=None)
        Filename of Falcata model or Booster instance used for continue training.
    fpreproc : callable or None, optional (default=None)
        Preprocessing function that takes (dtrain, dtest, params)
        and returns transformed versions of those.
    seed : int, optional (default=0)
        Seed used to generate the folds (passed to numpy.random.seed).
    callbacks : list of callable, or None, optional (default=None)
        List of callback functions that are applied at each iteration.
        See Callbacks in Python API for more information.
    eval_train_metric : bool, optional (default=False)
        Whether to display the train metric in progress.
        The score of the metric is calculated again after each training step, so there is some impact on performance.
    return_cvbooster : bool, optional (default=False)
        Whether to return Booster models trained on each fold through ``CVBooster``.

    Note
    ----
    A custom objective function can be provided for the ``objective`` parameter.
    It should accept two parameters: preds, train_data and return (grad, hess).

        preds : numpy 1-D array or numpy 2-D array (for multi-class task)
            The predicted values.
            Predicted values are returned before any transformation,
            e.g. they are raw margin instead of probability of positive class for binary task.
        train_data : Dataset
            The training dataset.
        grad : numpy 1-D array or numpy 2-D array (for multi-class task)
            The value of the first order derivative (gradient) of the loss
            with respect to the elements of preds for each sample point.
        hess : numpy 1-D array or numpy 2-D array (for multi-class task)
            The value of the second order derivative (Hessian) of the loss
            with respect to the elements of preds for each sample point.

    For multi-class task, preds are numpy 2-D array of shape = [n_samples, n_classes],
    and grad and hess should be returned in the same format.

    Returns
    -------
    eval_results : dict
        History of evaluation results of each metric.
        The dictionary has the following format:
        {'valid metric1-mean': [values], 'valid metric1-stdv': [values],
        'valid metric2-mean': [values], 'valid metric2-stdv': [values],
        ...}.
        If ``return_cvbooster=True``, also returns trained boosters wrapped in a ``CVBooster`` object via ``cvbooster`` key.
        If ``eval_train_metric=True``, also returns the train metric history.
        In this case, the dictionary has the following format:
        {'train metric1-mean': [values], 'valid metric1-mean': [values],
        'train metric2-mean': [values], 'valid metric2-mean': [values],
        ...}.
    """
    if not isinstance(train_set, Dataset):
        raise TypeError(f"cv() only accepts Dataset object, train_set has type '{type(train_set).__name__}'.")

    params = copy.deepcopy(params)
    params = _choose_param_value(
        main_param_name="objective",
        params=params,
        default_value=None,
    )
    fobj: Optional[_FALCATA_CustomObjectiveFunction] = None
    if callable(params["objective"]):
        fobj = params["objective"]
        params["objective"] = "none"

    params = _choose_num_iterations(num_boost_round_kwarg=num_boost_round, params=params)
    num_boost_round = params["num_iterations"]
    if num_boost_round <= 0:
        raise ValueError(f"Number of boosting rounds must be greater than 0. Got {num_boost_round}.")

    # setting early stopping via global params should be possible
    params = _choose_param_value(
        main_param_name="early_stopping_round",
        params=params,
        default_value=None,
    )
    if params["early_stopping_round"] is None:
        params.pop("early_stopping_round")
    first_metric_only = params.get("first_metric_only", False)

    # Validate parameter keys before predictor loading, dataset bin construction, or GPU allocation.
    cv_effective = {**(train_set.params or {}), **params} if train_set._handle is None else params
    cv_strict = _validate_params_if_strict(cv_effective)

    if isinstance(init_model, (str, Path)):
        predictor = _InnerPredictor.from_model_file(
            model_file=init_model,
            pred_parameter=params,
        )
    elif isinstance(init_model, Booster):
        pred_params = params if cv_strict else dict(_strip_strict_keys(init_model.params), **params)
        predictor = _InnerPredictor.from_booster(
            booster=init_model,
            pred_parameter=pred_params,
        )
    else:
        predictor = None

    if predictor is not None:
        if predictor.has_cat_ctr_pool:
            raise FalcataError(
                "Continuing training via init_model in cv() is not supported directly on a Booster with an embedded "
                "CatCTR pool; call clear_cat_ctr_pool() on a copy, train on the transformed features, and re-attach "
                "with set_cat_ctr_pool()."
            )
        if predictor.has_feature_pool:
            raise FalcataError(
                "Continuing training via init_model in cv() is not supported directly on a Booster with an embedded "
                "FeaturePool; call clear_feature_pool() on a copy, train on the transformed features, and re-attach "
                "with set_feature_pool()."
            )
        if predictor.has_oblique_pool:
            raise FalcataError(
                "Continuing training via init_model in cv() is not supported directly on a Booster with an embedded "
                "oblique pool; call clear_oblique_pool() on a copy, train on the transformed features, and re-attach "
                "with set_oblique_pool()."
            )

    if metrics is not None:
        for metric_alias in _ConfigAliases.get("metric"):
            params.pop(metric_alias, None)
        params["metric"] = metrics

    train_set._update_params(params)._set_predictor(predictor)

    if (
        batched is not False
        and folds is not None
        and not hasattr(folds, "fold_ids")
        and not hasattr(folds, "split")
        and not isinstance(folds, (list, tuple))
    ):
        folds = list(folds)

    batched_results, batched_reject_reason = _try_batched_cuda_cv(
        params=params,
        train_set=train_set,
        num_boost_round=num_boost_round,
        folds=folds,
        nfold=nfold,
        stratified=stratified,
        shuffle=shuffle,
        fobj=fobj,
        feval=feval,
        init_model=init_model,
        fpreproc=fpreproc,
        seed=seed,
        callbacks=callbacks,
        eval_train_metric=eval_train_metric,
        return_cvbooster=return_cvbooster,
        return_oof=return_oof,
        early_stopping_mode=early_stopping_mode,
        seeds=seeds,
        batched=batched,
    )
    if batched_results is not None:
        return batched_results
    if return_oof or early_stopping_mode != "mean" or seeds != "shared":
        raise FalcataError(
            "cv() options return_oof=True, early_stopping_mode='per_fold', and seeds='per_member' "
            f"require the batched CUDA CV engine, which could not be used: {batched_reject_reason}"
        )

    cvbooster = _make_n_folds(
        full_data=train_set,
        folds=folds,
        nfold=nfold,
        params=params,
        seed=seed,
        fpreproc=fpreproc,
        stratified=stratified,
        shuffle=shuffle,
        eval_train_metric=eval_train_metric,
    )

    # setup callbacks
    if callbacks is None:
        callbacks_set = set()
    else:
        for i, cb in enumerate(callbacks):
            cb.__dict__.setdefault("order", i - len(callbacks))
        callbacks_set = set(callbacks)

    if callback._should_enable_early_stopping(params.get("early_stopping_round", 0)):
        callbacks_set.add(
            callback.early_stopping(
                stopping_rounds=params["early_stopping_round"],  # type: ignore[arg-type]
                first_metric_only=first_metric_only,
                min_delta=params.get("early_stopping_min_delta", 0.0),
                verbose=_choose_param_value(
                    main_param_name="verbosity",
                    params=params,
                    default_value=1,
                ).pop("verbosity")
                > 0,
            )
        )

    callbacks_before_iter_set = {cb for cb in callbacks_set if getattr(cb, "before_iteration", False)}
    callbacks_after_iter_set = callbacks_set - callbacks_before_iter_set
    callbacks_before_iter = sorted(callbacks_before_iter_set, key=attrgetter("order"))
    callbacks_after_iter = sorted(callbacks_after_iter_set, key=attrgetter("order"))

    fast_results = _try_cpp_cv_loop(
        cvbooster=cvbooster,
        params=params,
        num_boost_round=num_boost_round,
        fobj=fobj,
        feval=feval,
        callbacks_before_iter=callbacks_before_iter,
        callbacks_after_iter=callbacks_after_iter,
    )
    if fast_results is not None:
        results: Dict[str, Union[List[float], CVBooster]] = dict(fast_results)
    else:
        py_results: Dict[str, List[float]] = defaultdict(list)
        end_iteration = num_boost_round
        for i in range(num_boost_round):
            for cb in callbacks_before_iter:
                cb(
                    callback.CallbackEnv(
                        model=cvbooster,
                        params=params,
                        iteration=i,
                        begin_iteration=0,
                        end_iteration=num_boost_round,
                        evaluation_result_list=None,
                    )
                )
            cvbooster.update(fobj=fobj)  # type: ignore[call-arg]
            if _oob_finished(cvbooster.boosters):
                end_iteration = i + 1
            res = _agg_cv_result(cvbooster.eval_valid(feval))  # type: ignore[call-arg]
            for dataset_name, metric_name, metric_mean, _, metric_std_dev in res:
                py_results[f"{dataset_name} {metric_name}-mean"].append(metric_mean)
                py_results[f"{dataset_name} {metric_name}-stdv"].append(metric_std_dev)
            try:
                for cb in callbacks_after_iter:
                    cb(
                        callback.CallbackEnv(
                            model=cvbooster,
                            params=params,
                            iteration=i,
                            begin_iteration=0,
                            end_iteration=end_iteration,
                            evaluation_result_list=res,
                        )
                    )
            except callback.EarlyStopException as earlyStopException:
                cvbooster.best_iteration = earlyStopException.best_iteration + 1
                for bst in cvbooster.boosters:
                    bst.best_iteration = cvbooster.best_iteration
                    _rollback_nesterov_to_best(bst, params)
                for k in py_results:
                    py_results[k] = py_results[k][: cvbooster.best_iteration]
                break
            if i == end_iteration - 1:
                break
        results = dict(py_results)

    for name, values in results.items():
        if name.endswith("-mean") and len(values) > 0 and np.isnan(values[0]):  # type: ignore[arg-type,index]
            _log_warning(
                f"cv(): '{name}' is NaN, because at least one fold gives NaN. A fold without any label does; "
                "choose other folds."
            )

    if return_cvbooster:
        results["cvbooster"] = cvbooster

    return results
