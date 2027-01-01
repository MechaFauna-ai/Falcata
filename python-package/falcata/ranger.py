# coding: utf-8
"""Native CPU/CUDA forests: scikit-learn-style random forests and extra-trees, and R's ranger."""

import ctypes
import math
import numbers
import sys
import types
import weakref
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .basic import _LIB, _log_warning, _safe_call
from .compat import (
    FalcataNotFittedError,
    _FalcataCheckClassificationTargets,
    _FalcataClassifierBase,
    _FalcataColumnOr1d,
    _FalcataModelBase,
    _FalcataRegressorBase,
    _FalcataValidateData,
)

_TASK_MAP = {
    "regression": 0,
    "classification": 1,
    "probability": 2,
}

_SPLIT_RULE_MAP = {
    "variance": 0,
    "gini": 1,
    "extratrees": 2,
    "extra_trees": 2,
    "hellinger": 3,
    "maxstat": 4,
    "beta": 5,
    "poisson": 6,
    "geurts": 7,
}

_IMP_MAP = {
    "none": 0,
    None: 0,
    "impurity": 1,
    "impurity_corrected": 2,
    "permutation": 3,
}

_FACTOR_MAP = {
    "ignore": 0,
    "order": 1,
}

_SE_MAP = {
    "none": 0,
    None: 0,
    "jack": 1,
    "infjack": 2,
}

_DEVICE_MAP = {
    "auto": 0,
    "cpu": 1,
    "cuda": 2,
    "gpu": 2,
    "metal": 3,
}


def _finalize_ranger(free_fn: Any, box: list) -> None:
    h = box[0]
    if h is not None:
        box[0] = None
        try:
            free_fn(h)
        except Exception:
            pass


def _is_category_like(dtype: Any) -> bool:
    return str(dtype) == "category" or getattr(dtype, "kind", "") == "O" or str(dtype).startswith("str")


def _frame_to_float32(X: Any, categories: Dict[int, Any], *, fit: bool) -> Tuple[np.ndarray, List[int]]:
    """Convert a DataFrame, coding categorical and string columns by ``categories``, which ``fit`` fills in."""
    cols = []
    cat_cols = []
    for i in range(X.shape[1]):
        s = X.iloc[:, i]
        if i in categories or (fit and _is_category_like(s.dtype)):
            s = s.astype("category")
            if i not in categories:
                categories[i] = s.cat.categories
            codes = s.cat.set_categories(categories[i]).cat.codes.to_numpy(dtype=np.float32)
            cols.append(np.where(codes < 0, np.nan, codes).astype(np.float32))
            cat_cols.append(i)
        else:
            cols.append(s.to_numpy(dtype=np.float32, na_value=np.nan))
    arr = np.column_stack(cols) if cols else np.empty((len(X), 0), dtype=np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32), cat_cols


def _resolve_max_features(max_features: Optional[Union[int, float, str]], n_features: int) -> int:
    """Resolve the number of candidate features per split: the one mapping behind ``max_features`` and ranger's ``mtry``.

    ``None`` means all features, as in scikit-learn. The core receives the resulting count, so the CPU and CUDA engines
    cannot resolve it differently.
    """
    if max_features is None:
        return n_features
    if isinstance(max_features, str):
        if max_features == "sqrt":
            return max(1, int(math.sqrt(n_features)))
        if max_features == "log2":
            return max(1, int(math.log2(n_features)))
    elif isinstance(max_features, numbers.Integral) and not isinstance(max_features, (bool, np.bool_)):
        if max_features >= 1:
            return min(n_features, int(max_features))
    elif isinstance(max_features, numbers.Real) and not isinstance(max_features, (bool, np.bool_)):
        if 0.0 < max_features <= 1.0:
            return max(1, int(max_features * n_features))
    raise ValueError(
        f"max_features must be 'sqrt', 'log2', None, an int >= 1 or a float in (0, 1], got {max_features!r}."
    )


def _resolve_min_samples(value: Union[int, float], n_samples: int, *, name: str, minimum: int) -> int:
    """Resolve a row count given as an int or as a fraction of the training rows, as scikit-learn does."""
    if not isinstance(value, (bool, np.bool_)):
        if isinstance(value, numbers.Integral) and value >= minimum:
            return int(value)
        if isinstance(value, numbers.Real) and not isinstance(value, numbers.Integral) and 0.0 < value <= 1.0:
            return max(minimum, math.ceil(value * n_samples))
    raise ValueError(f"{name} must be an int >= {minimum} or a float in (0, 1], got {value!r}.")


def _resolve_max_samples(max_samples: Optional[Union[int, float]], n_samples: int) -> Tuple[int, float]:
    """Resolve the draws per tree to a count (0: none given) and a fraction of the rows with a positive weight."""
    if max_samples is None:
        return n_samples, 1.0
    if not isinstance(max_samples, (bool, np.bool_)):
        if isinstance(max_samples, numbers.Integral):
            if 1 <= max_samples <= n_samples:
                return int(max_samples), 1.0
        elif isinstance(max_samples, numbers.Real) and 0 < max_samples <= 1:
            return 0, float(max_samples)
    raise ValueError(f"max_samples must be None, an int in [1, {n_samples}] or a float in (0, 1], got {max_samples!r}.")


def _resolve_seed(random_state: Any) -> int:
    """Seed of a fit. ``None`` is a fixed seed, as in the other Falcata estimators."""
    if random_state is None:
        return 42
    if isinstance(random_state, np.random.RandomState):
        return int(random_state.randint(np.iinfo(np.int32).max))
    if isinstance(random_state, np.random.Generator):
        return int(random_state.integers(np.iinfo(np.int32).max))
    return int(random_state)


def _resolve_n_jobs(n_jobs: Optional[int]) -> int:
    return 0 if (n_jobs is None or int(n_jobs) <= 0) else int(n_jobs)


class _RangerBase(_FalcataModelBase):
    """Shared wrapper around the native CPU/CUDA forest: conversion, validation, prediction and pickling."""

    # scikit-learn estimator checks that cannot pass, with the reason
    _xfail_checks: Dict[str, str] = {}

    def _set_handle(self, handle: ctypes.c_void_p) -> None:
        self._handle_box = [handle]
        self._finalizer = weakref.finalize(self, _finalize_ranger, _LIB.FLC_RangerForestFree, self._handle_box)

    def _close_handle(self) -> None:
        finalizer = self.__dict__.pop("_finalizer", None)
        if finalizer is not None:
            finalizer()
        self.__dict__.pop("_handle_box", None)

    def __getstate__(self) -> Dict[str, Any]:
        state = dict(super().__getstate__() if hasattr(super(), "__getstate__") else self.__dict__)
        state.pop("_finalizer", None)
        box = state.pop("_handle_box", None)
        if box is not None and box[0] is not None:
            size = ctypes.c_int64(0)
            _safe_call(_LIB.FLC_RangerForestSaveToBuffer(box[0], ctypes.c_int64(0), ctypes.byref(size), None))
            buffer = ctypes.create_string_buffer(size.value)
            _safe_call(_LIB.FLC_RangerForestSaveToBuffer(box[0], size, ctypes.byref(size), buffer))
            state["_forest_bytes"] = buffer.raw
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        state = dict(state)
        forest = state.pop("_forest_bytes", None)
        if hasattr(super(), "__setstate__"):
            super().__setstate__(state)
        else:
            self.__dict__.update(state)
        if forest is not None:
            handle = ctypes.c_void_p()
            _safe_call(_LIB.FLC_RangerForestLoadFromBuffer(forest, ctypes.c_int64(len(forest)), ctypes.byref(handle)))
            self._set_handle(handle)

    def __sklearn_is_fitted__(self) -> bool:
        return self.__dict__.get("_handle_box") is not None

    def _more_tags(self) -> Dict[str, Any]:
        return {"allow_nan": True, "X_types": ["2darray", "sparse", "1dlabels"], "_xfail_checks": self._xfail_checks}

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        tags.input_tags.sparse = True
        return tags

    def _to_float32(self, X: Any, *, fit: bool) -> Tuple[np.ndarray, List[int]]:
        """Validate ``X`` and convert it to the row-major float32 the core reads, plus its categorical columns.

        Categorical and string columns of a DataFrame keep the codes they had in ``fit()``; a category that is new at
        prediction time becomes a missing value.
        """
        if hasattr(X, "columns") and hasattr(X, "dtypes"):
            if fit:
                self._categories: Dict[int, Any] = {}
            if (fit and any(_is_category_like(d) for d in X.dtypes)) or (not fit and self._categories):
                names = np.asarray([str(c) for c in X.columns], dtype=object)
                if fit:
                    self.n_features_in_ = len(names)
                    self.feature_names_in_ = names
                elif len(names) != self.n_features_in_ or list(names) != list(self.feature_names_in_):
                    raise ValueError(
                        f"X has the columns {list(names)}, but {type(self).__name__} is expecting "
                        f"{list(self.feature_names_in_)}."
                    )
                arr, cat_cols = _frame_to_float32(X, self._categories, fit=fit)
                if np.isinf(arr).any():
                    raise ValueError("Input X contains infinity.")
                return arr, cat_cols
        elif fit:
            self._categories = {}
        columns = getattr(X, "columns", None)
        if _FalcataValidateData is not None:  # scikit-learn is optional
            X = _FalcataValidateData(
                self, X, accept_sparse="csr", ensure_all_finite="allow-nan", reset=fit, dtype=np.float32, order="C"
            )
        if hasattr(X, "toarray"):
            X = X.toarray()
        if np.iscomplexobj(X):
            raise ValueError("Complex data not supported.")
        arr = np.ascontiguousarray(X, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"X must be a non-empty 2-D array, got shape {np.shape(X)}.")
        if np.isinf(arr).any():
            raise ValueError("Input X contains infinity or a value too large for dtype('float32').")
        if fit:
            self.n_features_in_ = arr.shape[1]
            if columns is not None and all(isinstance(c, str) for c in columns):
                self.feature_names_in_ = np.asarray(columns, dtype=object)
        elif arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {arr.shape[1]} features, but {type(self).__name__} is expecting {self.n_features_in_} "
                "features as input."
            )
        return arr, []

    @property
    def _n_features(self) -> int:
        # read by the validate_data() stand-in for scikit-learn < 1.6
        return self.n_features_in_

    def _prepare_fit(self, X: Any, y: Any) -> Tuple[np.ndarray, List[int], np.ndarray]:
        if y is None:
            raise ValueError(f"{type(self).__name__} requires y to be passed, but the target y is None.")
        # forget the old forest first: a refit that fails below must not leave it with new column metadata
        self._close_handle()
        self.__dict__.pop("feature_names_in_", None)
        X_f32, cat_cols = self._to_float32(X, fit=True)
        if _FalcataColumnOr1d is not None:
            y_1d = _FalcataColumnOr1d(y, warn=True)
        else:
            y_1d = np.asarray(y)
            if y_1d.ndim == 2 and y_1d.shape[1] == 1:
                y_1d = y_1d.ravel()
            if y_1d.ndim != 1:
                raise ValueError(f"y should be a 1d array, got an array of shape {y_1d.shape} instead.")
        if len(y_1d) != len(X_f32):
            raise ValueError(f"X has {len(X_f32)} rows but y has {len(y_1d)}.")
        return X_f32, cat_cols, y_1d

    @staticmethod
    def _check_row_weights(values: Any, n_rows: int) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim != 1:
            raise ValueError(f"Sample weights must be 1D array or scalar, got shape {arr.shape}.")
        if arr.shape[0] != n_rows:
            raise ValueError(f"sample_weight.shape == {arr.shape}, expected {(n_rows,)}!")
        if np.any(arr < 0) or not np.isfinite(arr).all():
            raise ValueError("sample_weight must be finite and non-negative.")
        if not np.any(arr > 0):
            raise ValueError("sample_weight must have at least one positive value; all are zero.")
        return arr

    def _encode_classes(self, y: np.ndarray) -> np.ndarray:
        if _FalcataCheckClassificationTargets is not None:
            _FalcataCheckClassificationTargets(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self.n_classes_ = int(len(self.classes_))
        return y_idx.ravel()

    def _resolve_class_weight(
        self, class_weight: Any, y_idx: np.ndarray, sample_weight: Optional[Any] = None
    ) -> Optional[Any]:
        if isinstance(class_weight, str):
            if class_weight != "balanced":
                raise ValueError(f"Unsupported class_weight string {class_weight!r}; expected 'balanced'.")
            if sample_weight is not None:
                counts = np.bincount(
                    y_idx, weights=np.asarray(sample_weight, dtype=np.float64), minlength=self.n_classes_
                )
                return np.divide(counts.sum(), counts * self.n_classes_, out=np.zeros_like(counts), where=counts > 0)
            counts = np.bincount(y_idx, minlength=self.n_classes_).astype(np.float64)
            return (float(len(y_idx)) / (float(self.n_classes_) * np.maximum(counts, 1.0))).tolist()
        return class_weight

    def _class_weight_array(self, class_weights: Any) -> np.ndarray:
        if isinstance(class_weights, dict):
            return np.array([float(class_weights.get(c, 1.0)) for c in self.classes_], dtype=np.float64)
        return np.asarray(class_weights, dtype=np.float64)

    def _fit_core(
        self,
        X_f32: np.ndarray,
        cat_cols: List[int],
        y: Any,
        *,
        task_type: str,
        split_rule: str,
        num_trees: int,
        mtry: Optional[Union[int, float, str]],
        min_node_size: int,
        max_depth: Optional[int],
        max_bin: int,
        replace: bool,
        sample_fraction: Union[float, Sequence[float]],
        num_random_splits: int,
        alpha: float,
        minprop: float,
        importance: Optional[str],
        scale_permutation_importance: bool,
        local_importance: bool,
        quantreg: bool,
        keep_inbag: bool,
        holdout: bool,
        respect_unordered_factors: str,
        seed: int,
        num_threads: int,
        device: str,
        gpu_device_id: int,
        case_weights: Optional[np.ndarray],
        class_weights: Optional[Union[Sequence[float], Dict[Any, float]]],
        split_select_weights: Optional[np.ndarray],
        always_split_variables: Optional[Sequence[Union[int, str]]],
        categorical_features: Optional[Sequence[Union[int, str]]],
        classes: Optional[np.ndarray] = None,
        min_bucket: int = 1,
        min_weight_fraction: float = 0.0,
        num_draws: int = 0,
        sklearn_rules: bool = False,
        sample_weights: Optional[np.ndarray] = None,
    ) -> "_RangerBase":
        self._close_handle()
        n_rows, n_features = X_f32.shape
        names = getattr(self, "feature_names_in_", None)
        feat_names = None if names is None else list(names)

        y_arr = np.asarray(y, dtype=np.float32).ravel()
        if y_arr.shape[0] != n_rows:
            raise ValueError(f"X has {n_rows} rows but y has {y_arr.shape[0]}.")
        if not np.isfinite(y_arr).all():
            raise ValueError("y contains NaN or infinity.")

        is_reg = task_type == "regression"
        n_labels = 1 if is_reg else int(len(classes)) if classes is not None else int(np.max(y_arr)) + 1
        num_classes = 1 if is_reg else max(2, n_labels)  # the core gets an empty second class for a single one

        task_code = _TASK_MAP[task_type]
        if split_rule not in _SPLIT_RULE_MAP:
            raise ValueError(f"Unknown split_rule {split_rule!r}; expected one of {sorted(_SPLIT_RULE_MAP)}.")
        sr_code = _SPLIT_RULE_MAP[split_rule]
        imp_code = _IMP_MAP[importance]
        fac_code = _FACTOR_MAP[respect_unordered_factors]
        dev_code = _DEVICE_MAP[device]

        eff_mtry = _resolve_max_features(mtry, n_features)
        eff_max_depth = 0 if (max_depth is None or int(max_depth) <= 0) else int(max_depth)

        # Case weights are drawing probabilities, sample weights enter the split score and the leaves.
        float_ptr = ctypes.POINTER(ctypes.c_float)
        cw_arr = None
        if case_weights is not None:
            cw_arr = np.ascontiguousarray(self._check_row_weights(case_weights, n_rows), dtype=np.float32)
            self._check_row_weights(cw_arr, n_rows)  # single precision can overflow
        sw_arr = None
        if sample_weights is not None:
            sw_arr = np.ascontiguousarray(self._check_row_weights(sample_weights, n_rows))
        cw_ptr = None if cw_arr is None else cw_arr.ctypes.data_as(float_ptr)
        sw_ptr = None if sw_arr is None else sw_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        # Class weights.
        clw_ptr = None
        clw_arr = None
        if class_weights is not None and not is_reg:
            if isinstance(class_weights, dict) and classes is not None:
                clw_arr = self._class_weight_array(class_weights)
            else:
                clw_arr = np.ascontiguousarray(class_weights, dtype=np.float64).ravel()
                if clw_arr.shape[0] != n_labels:
                    raise ValueError(f"class_weights length {clw_arr.shape[0]} != num_classes {n_labels}.")
            clw_arr = np.append(clw_arr, np.ones(num_classes - n_labels))
            clw_ptr = clw_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        # Sample fraction (scalar or per-class vector).
        pcsf_ptr = None
        pcsf_arr = None
        if isinstance(sample_fraction, (int, float)):
            scalar_sf = float(sample_fraction)
            if not (0.0 < scalar_sf <= 1.0):
                raise ValueError(f"sample_fraction must be in (0, 1], got {scalar_sf}.")
        else:
            pcsf_arr = np.ascontiguousarray(sample_fraction, dtype=np.float64).ravel()
            if is_reg or pcsf_arr.shape[0] != n_labels:
                raise ValueError(
                    f"Vector sample_fraction is only valid for classification with length num_classes={n_labels}."
                )
            pcsf_arr = np.append(pcsf_arr, np.ones(num_classes - n_labels))
            pcsf_ptr = pcsf_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            scalar_sf = float(np.mean(pcsf_arr[:n_labels]))

        # Split select weights (1-D [p] or 2-D [num_trees, p]).
        ssw_ptr = None
        ssw_arr = None
        ssw_per_tree = 0
        if split_select_weights is not None:
            ssw_raw = np.asarray(split_select_weights, dtype=np.float64)
            if ssw_raw.ndim == 1:
                if ssw_raw.shape[0] != n_features:
                    raise ValueError(f"split_select_weights length {ssw_raw.shape[0]} != n_features {n_features}.")
                ssw_arr = np.ascontiguousarray(ssw_raw, dtype=np.float64)
                ssw_per_tree = 0
            elif ssw_raw.ndim == 2:
                if ssw_raw.shape != (int(num_trees), n_features):
                    raise ValueError(
                        f"Per-tree split_select_weights shape {ssw_raw.shape} != ({num_trees}, {n_features})."
                    )
                ssw_arr = np.ascontiguousarray(ssw_raw, dtype=np.float64)
                ssw_per_tree = 1
            else:
                raise ValueError("split_select_weights must be 1-D or 2-D.")
            ssw_ptr = ssw_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        # Always split variables.
        asv_ptr = None
        asv_arr = None
        n_asv = 0
        if always_split_variables is not None and len(always_split_variables) > 0:
            idxs: List[int] = []
            for v in always_split_variables:
                if isinstance(v, str):
                    if feat_names is None or v not in feat_names:
                        raise ValueError(f"Unknown always_split_variables feature name {v!r}.")
                    idxs.append(feat_names.index(v))
                else:
                    idxs.append(int(v))
            asv_arr = np.ascontiguousarray(idxs, dtype=np.int32)
            asv_ptr = asv_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            n_asv = int(asv_arr.shape[0])

        # Categorical feature flags.
        cat_arr = np.zeros(n_features, dtype=np.uint8)
        cat_arr[cat_cols] = 1
        if categorical_features is not None:
            for v in categorical_features:
                if isinstance(v, str):
                    if feat_names is None or v not in feat_names:
                        raise ValueError(f"Unknown categorical_features name {v!r}.")
                    cat_arr[feat_names.index(v)] = 1
                else:
                    cat_arr[int(v)] = 1
        cat_ptr = cat_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if np.any(cat_arr) else None

        handle = ctypes.c_void_p()
        _safe_call(
            _LIB.FLC_RangerForestFitEx(
                X_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                y_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_int32(n_rows),
                ctypes.c_int32(n_features),
                ctypes.c_int32(num_classes),
                ctypes.c_int32(task_code),
                ctypes.c_int32(sr_code),
                ctypes.c_int32(int(num_trees)),
                ctypes.c_int32(eff_mtry),
                ctypes.c_int32(int(min_node_size)),
                ctypes.c_int32(int(min_bucket)),
                ctypes.c_double(float(min_weight_fraction)),
                ctypes.c_int32(int(num_draws)),
                ctypes.c_int32(1 if sklearn_rules else 0),
                ctypes.c_int32(eff_max_depth),
                ctypes.c_int32(int(max_bin)),
                ctypes.c_int32(1 if replace else 0),
                ctypes.c_double(scalar_sf),
                ctypes.c_int32(int(num_random_splits)),
                ctypes.c_double(float(alpha)),
                ctypes.c_double(float(minprop)),
                ctypes.c_int32(imp_code),
                ctypes.c_int32(1 if scale_permutation_importance else 0),
                ctypes.c_int32(1 if local_importance else 0),
                ctypes.c_int32(1 if quantreg else 0),
                ctypes.c_int32(1 if keep_inbag else 0),
                ctypes.c_int32(1 if holdout else 0),
                ctypes.c_int32(fac_code),
                ctypes.c_uint32(int(seed) & 0xFFFFFFFF),
                ctypes.c_int32(int(num_threads)),
                ctypes.c_int32(dev_code),
                ctypes.c_int32(int(gpu_device_id)),
                cw_ptr,
                sw_ptr,
                clw_ptr,
                pcsf_ptr,
                ssw_ptr,
                ctypes.c_int32(ssw_per_tree),
                asv_ptr,
                ctypes.c_int32(n_asv),
                cat_ptr,
                ctypes.byref(handle),
            )
        )
        self._set_handle(handle)

        # Read metadata and outputs back into standard attributes.
        out_n = ctypes.c_int32(0)
        out_p = ctypes.c_int32(0)
        out_c = ctypes.c_int32(0)
        out_t = ctypes.c_int32(0)
        out_cuda = ctypes.c_int32(0)
        out_oob_err = ctypes.c_double(0.0)
        _safe_call(
            _LIB.FLC_RangerForestGetMeta(
                handle,
                ctypes.byref(out_n),
                ctypes.byref(out_p),
                ctypes.byref(out_c),
                ctypes.byref(out_t),
                ctypes.byref(out_cuda),
                ctypes.byref(out_oob_err),
            )
        )

        self._n_rows_fit = int(out_n.value)
        self._num_classes_fit = int(out_c.value)
        self._n_labels_fit = n_labels
        self._num_trees_fit = int(out_t.value)
        self._task_type_fit = task_type
        self.used_cuda_ = bool(out_cuda.value != 0)
        self.oob_prediction_error_ = float(out_oob_err.value)

        oob_dim = 1 if is_reg else num_classes
        oob_preds = np.empty((n_rows, oob_dim), dtype=np.float64)
        imp_raw = np.zeros(n_features, dtype=np.float64)
        imp_norm = np.zeros(n_features, dtype=np.float64)
        loc_imp = np.empty((n_rows, n_features), dtype=np.float64) if local_importance else None
        inbag = np.empty((n_rows, int(out_t.value)), dtype=np.uint16) if keep_inbag else None

        _safe_call(
            _LIB.FLC_RangerForestGetOutputs(
                handle,
                oob_preds.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                imp_raw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                imp_norm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                loc_imp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if loc_imp is not None else None,
                inbag.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)) if inbag is not None else None,
            )
        )

        self.oob_predictions_ = oob_preds.ravel() if is_reg else oob_preds[:, :n_labels]
        self.variable_importance_ = imp_raw
        self.feature_importances_ = imp_norm
        self.local_importance_ = loc_imp
        self.inbag_counts_ = inbag
        return self

    def _require_fitted(self) -> ctypes.c_void_p:
        if not self.__sklearn_is_fitted__():
            raise FalcataNotFittedError("This forest instance is not fitted yet. Call 'fit' first.")
        return self._handle_box[0]

    def _predict_raw(
        self, X: Any, *, se: Optional[str] = None, num_threads: int = 0
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        handle = self._require_fitted()
        X_f32, _ = self._to_float32(X, fit=False)
        n_test = X_f32.shape[0]
        se_code = _SE_MAP[se]
        is_reg = self._task_type_fit == "regression"
        out_dim = 1 if is_reg else self._num_classes_fit
        preds = np.empty((n_test, out_dim), dtype=np.float64)
        se_out = np.empty((n_test, out_dim), dtype=np.float64) if se_code != 0 else None
        _safe_call(
            _LIB.FLC_RangerForestPredict(
                handle,
                X_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_int32(n_test),
                ctypes.c_int32(se_code),
                ctypes.c_int32(int(num_threads)),
                preds.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                se_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if se_out is not None else None,
            )
        )
        if is_reg:
            return preds.ravel(), (se_out.ravel() if se_out is not None else None)
        n_labels = self._n_labels_fit
        return preds[:, :n_labels], (se_out[:, :n_labels] if se_out is not None else None)

    def apply(self, X: Any, num_threads: int = 0) -> np.ndarray:
        """Return terminal node IDs of shape ``(n_samples, num_trees)`` (matches ``predict(..., type='terminalNodes')``)."""
        handle = self._require_fitted()
        X_f32, _ = self._to_float32(X, fit=False)
        n_test = X_f32.shape[0]
        nodes = np.empty((n_test, self._num_trees_fit), dtype=np.int32)
        _safe_call(
            _LIB.FLC_RangerForestPredictTerminalNodes(
                handle,
                X_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_int32(n_test),
                ctypes.c_int32(int(num_threads)),
                nodes.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
        )
        return nodes

    def tree_info(self, tree_idx: int = 0) -> Dict[str, np.ndarray]:
        """Return the structure of tree ``tree_idx`` (mirrors ``ranger::treeInfo()``)."""
        handle = self._require_fitted()
        n_nodes = ctypes.c_int32(0)
        _safe_call(
            _LIB.FLC_RangerForestGetTreeInfo(
                handle,
                ctypes.c_int32(int(tree_idx)),
                ctypes.byref(n_nodes),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
        )
        nn = int(n_nodes.value)
        left = np.empty(nn, dtype=np.int32)
        right = np.empty(nn, dtype=np.int32)
        sfeat = np.empty(nn, dtype=np.int32)
        sthr = np.empty(nn, dtype=np.float64)
        defl = np.empty(nn, dtype=np.uint8)
        iscat = np.empty(nn, dtype=np.uint8)
        lcnt = np.empty(nn, dtype=np.int32)
        is_reg = self._task_type_fit == "regression"
        val_dim = 1 if is_reg else self._num_classes_fit
        vals = np.empty((nn, val_dim), dtype=np.float64)
        _safe_call(
            _LIB.FLC_RangerForestGetTreeInfo(
                handle,
                ctypes.c_int32(int(tree_idx)),
                ctypes.byref(n_nodes),
                left.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                right.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                sfeat.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                sthr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                defl.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                iscat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                lcnt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                vals.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        )
        return {
            "node_id": np.arange(nn, dtype=np.int32),
            "left_child": left,
            "right_child": right,
            "split_feature": sfeat,
            "split_threshold": sthr,
            "default_left": defl.astype(bool),
            "is_categorical_split": iscat.astype(bool),
            "terminal": left < 0,
            "leaf_count": lcnt,
            "prediction": vals.ravel() if is_reg else vals[:, : self._n_labels_fit],
        }


class _RandomForestBase(_RangerBase):
    """What the two random forests share."""

    _xfail_checks = dict.fromkeys(
        ("check_sample_weight_equivalence_on_dense_data", "check_sample_weight_equivalence_on_sparse_data"),
        "a sample weight is the probability of drawing the row, not a repeat count",
    )

    def _tree_rules(self, n_rows: int) -> Dict[str, Any]:
        """Turn the parameters whose meaning depends on ``rules`` into arguments of the core."""
        if self.rules == "ranger":
            if self.min_samples_leaf != 1 or self.min_weight_fraction_leaf != 0:
                raise ValueError(
                    "rules='ranger' has no min_samples_leaf and min_weight_fraction_leaf; use min_samples_split, "
                    "ranger's min.node.size."
                )
            return {
                "min_node_size": max(1, int(self.min_samples_split)),
                "sample_fraction": 1.0 if self.max_samples is None else self.max_samples,
            }
        if self.rules != "sklearn":
            raise ValueError(f"rules must be 'sklearn' or 'ranger', got {self.rules!r}.")
        if not isinstance(self.n_estimators, numbers.Integral) or self.n_estimators < 1:
            raise ValueError(f"n_estimators must be an int >= 1, got {self.n_estimators!r}.")
        if self.max_depth is not None and self.max_depth < 1:
            raise ValueError(f"max_depth must be None or an int >= 1, got {self.max_depth!r}.")
        if self.max_samples is not None and not self.bootstrap:
            raise ValueError("max_samples needs bootstrap=True: without a bootstrap every tree sees every row.")
        if not 0.0 <= self.min_weight_fraction_leaf <= 0.5:
            raise ValueError(f"min_weight_fraction_leaf must be in [0, 0.5], got {self.min_weight_fraction_leaf!r}.")
        num_draws, fraction = _resolve_max_samples(self.max_samples, n_rows) if self.bootstrap else (0, 1.0)
        return {
            "sklearn_rules": True,
            "min_node_size": _resolve_min_samples(self.min_samples_split, n_rows, name="min_samples_split", minimum=2),
            "min_bucket": _resolve_min_samples(self.min_samples_leaf, n_rows, name="min_samples_leaf", minimum=1),
            "min_weight_fraction": self.min_weight_fraction_leaf,
            "num_draws": num_draws,
            "sample_fraction": fraction,
        }

    def _warn_if_weights_unused(self, sample_weight: Optional[np.ndarray]) -> None:
        # the weights are drawing probabilities: without a draw they do nothing, except that 0 leaves a row out
        full_sample = self.max_samples is None or (
            isinstance(self.max_samples, (int, float)) and self.max_samples == 1.0
        )
        if sample_weight is not None and not self.bootstrap and full_sample:
            positive = np.asarray(sample_weight, dtype=np.float64)
            positive = positive[positive > 0]
            if len(positive) > 0 and positive.min() != positive.max():
                _log_warning(
                    f"{type(self).__name__} uses sample_weight as drawing probabilities, so it has no effect with "
                    "bootstrap=False."
                )


_RANDOM_FOREST_DOC = """Random forest {kind} with scikit-learn's parameters and defaults (CPU, CUDA & Metal).

    A replacement for ``sklearn.ensemble.RandomForest{cls}``. ``falcata.ranger()`` returns the same class with
    ``rules="ranger"`` and the parameters and defaults of R's ``ranger``.

    Parameters
    ----------
    n_estimators : int, optional (default=100)
        Number of trees.
{probability}    split_rule : str, optional (default="{split_rule}")
        How splits are scored: {split_rules}. ``"extratrees"`` is ranger's variant; see ``FalcataExtraTrees{cls}`` for
        scikit-learn's.
    max_features : "sqrt", "log2", int, float or None, optional (default={max_features})
        Number of features tried at each split, resolved in ``fit()`` against the number of columns. A float is a
        fraction of the columns, ``None`` means all of them. If every tried feature is constant in the node, more are
        drawn until one is not.
    max_depth : int or None, optional (default=None)
        Maximum depth of a tree. ``None``: no limit.
    min_samples_split : int or float, optional (default=2)
        Smallest number of rows a node needs to be split. A float is a fraction of the training rows.
    min_samples_leaf : int or float, optional (default=1)
        Smallest number of rows in a leaf. A float is a fraction of the training rows.
    min_weight_fraction_leaf : float, optional (default=0.0)
        Smallest share of the tree's total row weight in a leaf, at most 0.5.
    max_bin : int, optional (default=254)
        Number of histogram bins per feature, at most 254.
    bootstrap : bool, optional (default=True)
        Draw the rows of each tree with replacement.
    max_samples : int, float or None, optional (default=None)
        With ``bootstrap=True``, the number of rows drawn for each tree, at most as many as ``X`` has; a float is a
        fraction of the rows with a positive weight. ``None``: as many as ``X`` has.
    importance : str or None, optional (default="impurity")
        ``"impurity"``, ``"impurity_corrected"``, ``"permutation"`` or ``"none"``.
{class_weight}    random_state : int, RandomState, Generator or None, optional (default=None)
        Seed. ``None`` is a fixed seed, as in the other Falcata estimators; scikit-learn draws a new one.
    n_jobs : int or None, optional (default=None)
        Number of CPU threads. ``None`` and values below 1 use all of them.
    device : str, optional (default="auto")
        ``"cpu"``, ``"cuda"``, ``"metal"``, or ``"auto"`` for CUDA or Metal when available and above the GPU crossover.
        Models trained on CUDA also run row sampling, out-of-bag evaluation, and prediction on CUDA.
    gpu_device_id : int, optional (default=0)
        CUDA device to train on.
    rules : str, optional (default="sklearn")
        ``"ranger"`` decides as R's ``ranger`` which nodes are split: ``min_samples_split`` is its ``min.node.size`` and
        counts repeated draws, ``min_samples_leaf`` and ``min_weight_fraction_leaf`` are not available, a node becomes a leaf when every tried feature is
        constant in it or no split has a gain, and trees are at most 32 levels deep. ``max_samples`` then also applies
        without a bootstrap, and can hold one fraction per class.

    The other parameters are those of ``falcata.ranger()``.

    Note
    ----
    Differences from scikit-learn:

    - Features are binned first, and a threshold lies halfway between two bins that hold rows of the node. A feature with at most ``max_bin`` distinct
      values loses nothing.
    - Values closer than 1e-7 are separated, while scikit-learn treats them as equal.
    - ``sample_weight`` in ``fit()`` sets the probability of drawing a row into a tree, as in scikit-learn since 1.9. It
      does nothing with ``bootstrap=False``, except that 0 leaves a row out. A float ``max_samples`` is a fraction of
      the rows, not of the sum of the weights.
    - Missing values are supported; at each split both directions are tried and the better one is kept.
    - ``criterion`` (see ``split_rule``), ``max_leaf_nodes``, ``min_impurity_decrease``,
      ``ccp_alpha``, ``monotonic_cst``, ``oob_score``, ``warm_start`` and ``class_weight="balanced_subsample"`` are not
      available. ``oob_predictions_`` and ``oob_prediction_error_`` are always set.
    """


class FalcataRandomForestRegressor(_FalcataRegressorBase, _RandomForestBase):
    """Random forest regressor."""

    def __init__(
        self,
        n_estimators: int = 100,
        *,
        split_rule: str = "variance",
        max_features: Optional[Union[int, float, str]] = 1.0,
        max_depth: Optional[int] = None,
        min_samples_split: Union[int, float] = 2,
        min_samples_leaf: Union[int, float] = 1,
        min_weight_fraction_leaf: float = 0.0,
        max_bin: int = 254,
        bootstrap: bool = True,
        max_samples: Optional[Union[int, float]] = None,
        num_random_splits: int = 1,
        alpha: float = 0.5,
        minprop: float = 0.1,
        importance: Optional[str] = "impurity",
        scale_permutation_importance: bool = False,
        local_importance: bool = False,
        quantreg: bool = False,
        keep_inbag: bool = False,
        holdout: bool = False,
        respect_unordered_factors: str = "ignore",
        split_select_weights: Optional[np.ndarray] = None,
        always_split_variables: Optional[Sequence[Union[int, str]]] = None,
        categorical_features: Optional[Sequence[Union[int, str]]] = None,
        random_state: Optional[Union[int, np.random.RandomState, np.random.Generator]] = None,
        n_jobs: Optional[int] = None,
        device: str = "auto",
        gpu_device_id: int = 0,
        rules: str = "sklearn",
    ) -> None:
        self.n_estimators = n_estimators
        self.split_rule = split_rule
        self.max_features = max_features
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.max_depth = max_depth
        self.max_bin = max_bin
        self.bootstrap = bootstrap
        self.max_samples = max_samples
        self.num_random_splits = num_random_splits
        self.alpha = alpha
        self.minprop = minprop
        self.importance = importance
        self.scale_permutation_importance = scale_permutation_importance
        self.local_importance = local_importance
        self.quantreg = quantreg
        self.keep_inbag = keep_inbag
        self.holdout = holdout
        self.respect_unordered_factors = respect_unordered_factors
        self.split_select_weights = split_select_weights
        self.always_split_variables = always_split_variables
        self.categorical_features = categorical_features
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.device = device
        self.gpu_device_id = gpu_device_id
        self.rules = rules

    def fit(
        self,
        X: Any,
        y: Any,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "FalcataRandomForestRegressor":
        """Fit the random forest regressor on ``(X, y)``."""
        X_f32, cat_cols, y_1d = self._prepare_fit(X, y)
        self._warn_if_weights_unused(sample_weight)
        self._fit_core(
            X_f32,
            cat_cols,
            y_1d,
            task_type="regression",
            split_rule=self.split_rule,
            num_trees=self.n_estimators,
            mtry=self.max_features,
            max_depth=self.max_depth,
            max_bin=self.max_bin,
            replace=self.bootstrap,
            **self._tree_rules(len(X_f32)),
            num_random_splits=self.num_random_splits,
            alpha=self.alpha,
            minprop=self.minprop,
            importance=self.importance,
            scale_permutation_importance=self.scale_permutation_importance,
            local_importance=self.local_importance,
            quantreg=self.quantreg,
            keep_inbag=self.keep_inbag,
            holdout=self.holdout,
            respect_unordered_factors=self.respect_unordered_factors,
            seed=_resolve_seed(self.random_state),
            num_threads=_resolve_n_jobs(self.n_jobs),
            device=self.device,
            gpu_device_id=self.gpu_device_id,
            case_weights=sample_weight,
            class_weights=None,
            split_select_weights=self.split_select_weights,
            always_split_variables=self.always_split_variables,
            categorical_features=self.categorical_features,
        )
        return self

    def predict(self, X: Any, *, se: Optional[str] = None) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Predict regression targets (and optional jackknife/infjack standard errors)."""
        n_thr = _resolve_n_jobs(self.n_jobs)
        preds, se_arr = self._predict_raw(X, se=se, num_threads=n_thr)
        if se is not None and se != "none":
            assert se_arr is not None
            return preds, se_arr
        return preds

    def predict_quantiles(self, X: Any, quantiles: Sequence[float] = (0.1, 0.5, 0.9)) -> np.ndarray:
        """Predict conditional quantiles of shape ``(n_samples, len(quantiles))`` (requires ``quantreg=True``)."""
        handle = self._require_fitted()
        X_f32, _ = self._to_float32(X, fit=False)
        q_arr = np.ascontiguousarray(quantiles, dtype=np.float64).ravel()
        out = np.empty((X_f32.shape[0], q_arr.shape[0]), dtype=np.float64)
        n_thr = _resolve_n_jobs(self.n_jobs)
        _safe_call(
            _LIB.FLC_RangerForestPredictQuantiles(
                handle,
                X_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_int32(X_f32.shape[0]),
                q_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int32(q_arr.shape[0]),
                ctypes.c_int32(n_thr),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        )
        return out


FalcataRandomForestRegressor.__doc__ = _RANDOM_FOREST_DOC.format(
    kind="regressor",
    cls="Regressor",
    probability="",
    split_rule="variance",
    split_rules='``"variance"`` (squared error), ``"extratrees"``, ``"maxstat"``, ``"beta"`` or ``"poisson"``',
    max_features="1.0",
    class_weight="",
)


class FalcataRandomForestClassifier(_FalcataClassifierBase, _RandomForestBase):
    """Random forest classifier."""

    def __init__(
        self,
        n_estimators: int = 100,
        *,
        probability: bool = True,
        split_rule: str = "gini",
        max_features: Optional[Union[int, float, str]] = "sqrt",
        max_depth: Optional[int] = None,
        min_samples_split: Union[int, float] = 2,
        min_samples_leaf: Union[int, float] = 1,
        min_weight_fraction_leaf: float = 0.0,
        max_bin: int = 254,
        bootstrap: bool = True,
        max_samples: Optional[Union[int, float, Sequence[float]]] = None,
        num_random_splits: int = 1,
        importance: Optional[str] = "impurity",
        scale_permutation_importance: bool = False,
        local_importance: bool = False,
        keep_inbag: bool = False,
        holdout: bool = False,
        respect_unordered_factors: str = "ignore",
        class_weight: Optional[Union[Sequence[float], Dict[Any, float], str]] = None,
        split_select_weights: Optional[np.ndarray] = None,
        always_split_variables: Optional[Sequence[Union[int, str]]] = None,
        categorical_features: Optional[Sequence[Union[int, str]]] = None,
        random_state: Optional[Union[int, np.random.RandomState, np.random.Generator]] = None,
        n_jobs: Optional[int] = None,
        device: str = "auto",
        gpu_device_id: int = 0,
        rules: str = "sklearn",
    ) -> None:
        self.n_estimators = n_estimators
        self.probability = probability
        self.split_rule = split_rule
        self.max_features = max_features
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.max_depth = max_depth
        self.max_bin = max_bin
        self.bootstrap = bootstrap
        self.max_samples = max_samples
        self.num_random_splits = num_random_splits
        self.importance = importance
        self.scale_permutation_importance = scale_permutation_importance
        self.local_importance = local_importance
        self.keep_inbag = keep_inbag
        self.holdout = holdout
        self.respect_unordered_factors = respect_unordered_factors
        self.class_weight = class_weight
        self.split_select_weights = split_select_weights
        self.always_split_variables = always_split_variables
        self.categorical_features = categorical_features
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.device = device
        self.gpu_device_id = gpu_device_id
        self.rules = rules

    def fit(
        self,
        X: Any,
        y: Any,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "FalcataRandomForestClassifier":
        """Fit the random forest or probability forest classifier on ``(X, y)``."""
        X_f32, cat_cols, y_1d = self._prepare_fit(X, y)
        y_idx = self._encode_classes(y_1d)
        self._warn_if_weights_unused(sample_weight)
        balance = None  # row weights for class_weight="balanced"
        if sample_weight is not None and self.rules == "sklearn":
            balance = self._check_row_weights(sample_weight, len(y_idx))
            if not self.bootstrap:  # the weights then only leave rows out
                balance = balance > 0
        self._fit_core(
            X_f32,
            cat_cols,
            y_idx.astype(np.float32),
            task_type="probability" if self.probability else "classification",
            split_rule=self.split_rule,
            num_trees=self.n_estimators,
            mtry=self.max_features,
            max_depth=self.max_depth,
            max_bin=self.max_bin,
            replace=self.bootstrap,
            **self._tree_rules(len(X_f32)),
            num_random_splits=self.num_random_splits,
            alpha=0.5,
            minprop=0.1,
            importance=self.importance,
            scale_permutation_importance=self.scale_permutation_importance,
            local_importance=self.local_importance,
            quantreg=False,
            keep_inbag=self.keep_inbag,
            holdout=self.holdout,
            respect_unordered_factors=self.respect_unordered_factors,
            seed=_resolve_seed(self.random_state),
            num_threads=_resolve_n_jobs(self.n_jobs),
            device=self.device,
            gpu_device_id=self.gpu_device_id,
            case_weights=sample_weight,
            class_weights=self._resolve_class_weight(self.class_weight, y_idx, balance),
            split_select_weights=self.split_select_weights,
            always_split_variables=self.always_split_variables,
            categorical_features=self.categorical_features,
            classes=self.classes_,
        )
        return self

    def predict_proba(self, X: Any, *, se: Optional[str] = None) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Predict class probabilities (and optional jackknife/infjack standard errors)."""
        n_thr = _resolve_n_jobs(self.n_jobs)
        probs, se_arr = self._predict_raw(X, se=se, num_threads=n_thr)
        if se is not None and se != "none":
            assert se_arr is not None
            return probs, se_arr
        return probs

    def predict(self, X: Any) -> np.ndarray:
        """Predict class labels for samples in ``X``."""
        probs = self.predict_proba(X)
        assert isinstance(probs, np.ndarray)
        return self.classes_[np.argmax(probs, axis=1)]


FalcataRandomForestClassifier.__doc__ = _RANDOM_FOREST_DOC.format(
    kind="classifier",
    cls="Classifier",
    probability="""    probability : bool, optional (default=True)
        Average the class shares of the leaves, as scikit-learn does. ``False``: every tree votes for one class.
""",
    split_rule="gini",
    split_rules='``"gini"``, ``"extratrees"`` or ``"hellinger"``',
    max_features='"sqrt"',
    class_weight="""    class_weight : dict, list, "balanced" or None, optional (default=None)
        Weights of the classes in the split score and the leaves.
""",
)


class _ExtraTreesBase(_RangerBase):
    """Extra-trees as in scikit-learn, on the core's ``geurts`` split rule."""

    def _fit_extra_trees(self, X: Any, y: Any, sample_weight: Any, *, classifier: bool) -> None:
        X_f32, _, y_1d = self._prepare_fit(X, y)
        n_rows = len(X_f32)
        class_weights = None
        if classifier:
            y_1d = self._encode_classes(y_1d)
            if sample_weight is not None:
                sample_weight = self._check_row_weights(sample_weight, n_rows)
            relative = None if sample_weight is None else sample_weight / sample_weight.max()
            class_weights = self._resolve_class_weight(self.class_weight, y_1d, relative)
            if class_weights is not None and sample_weight is not None:
                # multiply in double precision: a class of tiny weights can have a huge class weight
                sample_weight = sample_weight * self._class_weight_array(class_weights)[y_1d]
                class_weights = None
        if not isinstance(self.n_estimators, numbers.Integral) or self.n_estimators < 1:
            raise ValueError(f"n_estimators must be an int >= 1, got {self.n_estimators!r}.")
        if self.max_depth is not None and self.max_depth < 1:
            raise ValueError(f"max_depth must be None or an int >= 1, got {self.max_depth!r}.")
        if not 0.0 <= self.min_weight_fraction_leaf <= 0.5:
            raise ValueError(f"min_weight_fraction_leaf must be in [0, 0.5], got {self.min_weight_fraction_leaf!r}.")
        if self.max_samples is not None and not self.bootstrap:
            raise ValueError("max_samples needs bootstrap=True: without a bootstrap every tree sees every row.")
        # a fraction refers to the rows the core can draw, a count is exact
        num_draws, fraction = _resolve_max_samples(self.max_samples, n_rows) if self.bootstrap else (0, 1.0)
        self._fit_core(
            X_f32,
            [],  # the rule splits categories by code, like numbers
            y_1d,
            task_type="probability" if classifier else "regression",
            split_rule="geurts",
            num_trees=int(self.n_estimators),
            mtry=self.max_features,
            min_node_size=_resolve_min_samples(self.min_samples_split, n_rows, name="min_samples_split", minimum=2),
            min_bucket=_resolve_min_samples(self.min_samples_leaf, n_rows, name="min_samples_leaf", minimum=1),
            min_weight_fraction=self.min_weight_fraction_leaf,
            num_draws=num_draws,
            max_depth=self.max_depth,
            max_bin=self.max_bin,
            replace=self.bootstrap,
            sample_fraction=fraction,
            num_random_splits=1,
            alpha=0.5,
            minprop=0.1,
            importance="impurity",
            scale_permutation_importance=False,
            local_importance=False,
            quantreg=False,
            keep_inbag=False,
            holdout=False,
            respect_unordered_factors="ignore",
            seed=_resolve_seed(self.random_state),
            num_threads=_resolve_n_jobs(self.n_jobs),
            device=self.device,
            gpu_device_id=self.gpu_device_id,
            case_weights=None,
            sample_weights=sample_weight,
            class_weights=class_weights,
            split_select_weights=None,
            always_split_variables=None,
            categorical_features=None,
            classes=self.classes_ if classifier else None,
        )


_EXTRA_TREES_DOC = """Extremely randomized trees {kind} with scikit-learn's parameters and defaults (CPU, CUDA & Metal).

    A replacement for ``sklearn.ensemble.ExtraTrees{cls}``. Every tree sees every row; at each node, each of
    ``max_features`` random features gets one random threshold, and the best of these splits is taken. The CPU and CUDA
    engines draw the same random numbers and give the same model.

    Parameters
    ----------
    n_estimators : int, optional (default=100)
        Number of trees.
    max_depth : int or None, optional (default=None)
        Maximum depth of a tree. ``None``: no limit.
    min_samples_split : int or float, optional (default=2)
        Smallest number of rows a node needs to be split. A float is a fraction of the training rows.
    min_samples_leaf : int or float, optional (default=1)
        Smallest number of rows in a leaf. A float is a fraction of the training rows.
    min_weight_fraction_leaf : float, optional (default=0.0)
        Smallest share of the tree's total row weight in a leaf, at most 0.5.
    max_features : "sqrt", "log2", int, float or None, optional (default={max_features})
        Number of features tried at each split, resolved in ``fit()`` against the number of columns. A float is a
        fraction of the columns, ``None`` means all of them. If every tried feature is constant in the node, more are
        drawn until one is not.
    bootstrap : bool, optional (default=False)
        Draw the rows of each tree with replacement. ``oob_predictions_`` and ``oob_prediction_error_`` are NaN without
        it.
    max_samples : int, float or None, optional (default=None)
        With ``bootstrap=True``, the number of rows drawn for each tree, at most as many as ``X`` has; a float is a
        fraction of the rows with a positive weight. ``None``: as many as ``X`` has.
{class_weight}    max_bin : int, optional (default=254)
        Number of histogram bins per feature, at most 254.
    random_state : int, RandomState, Generator or None, optional (default=None)
        Seed. ``None`` is a fixed seed, as in the other Falcata estimators; scikit-learn draws a new one.
    n_jobs : int or None, optional (default=None)
        Number of CPU threads. ``None`` and values below 1 use all of them.
    device : str, optional (default="auto")
        ``"cpu"``, ``"cuda"``, or ``"auto"`` for CUDA when it is available. Models trained on CUDA also run row
        sampling, out-of-bag evaluation, and prediction on CUDA.
    gpu_device_id : int, optional (default=0)
        CUDA device to train on.

    Note
    ----
    Differences from scikit-learn:

    - Features are binned first. A threshold is drawn uniformly between the smallest and the largest value of the
      feature in the node, as in scikit-learn, and then moved to the nearest edge between two bins. A feature with at
      most ``max_bin`` distinct values loses nothing. Otherwise rows in the same bin are never separated on that
      feature, and a node whose rows share one bin treats the feature as constant.
    - Missing values are supported; at each split both directions are tried and the better one is kept, where
      scikit-learn picks one at random.
    - With ``bootstrap=True``, ``sample_weight`` still weights the split score and the leaves; since scikit-learn 1.9 it
      sets the probability of drawing a row there. A weight below roughly 1e-9 of the largest counts as that much.
    - Categorical and string columns of a DataFrame are split by category code.
    - Targets are stored in single precision, and only one target is supported.
    - ``criterion``, ``max_leaf_nodes``, ``min_impurity_decrease``, ``ccp_alpha``,
      ``monotonic_cst``, ``oob_score``, ``warm_start`` and ``class_weight="balanced_subsample"`` are not available. The
      criterion is {criterion}.
    """


class FalcataExtraTreesRegressor(_FalcataRegressorBase, _ExtraTreesBase):
    """Extremely randomized trees regressor."""

    def __init__(
        self,
        n_estimators: int = 100,
        *,
        max_depth: Optional[int] = None,
        min_samples_split: Union[int, float] = 2,
        min_samples_leaf: Union[int, float] = 1,
        min_weight_fraction_leaf: float = 0.0,
        max_features: Optional[Union[int, float, str]] = 1.0,
        bootstrap: bool = False,
        max_samples: Optional[Union[int, float]] = None,
        max_bin: int = 254,
        random_state: Optional[Union[int, np.random.RandomState, np.random.Generator]] = None,
        n_jobs: Optional[int] = None,
        device: str = "auto",
        gpu_device_id: int = 0,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.max_samples = max_samples
        self.max_bin = max_bin
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.device = device
        self.gpu_device_id = gpu_device_id

    def fit(self, X: Any, y: Any, sample_weight: Optional[np.ndarray] = None) -> "FalcataExtraTreesRegressor":
        """Fit the forest; ``sample_weight`` weights the split score and the leaf means, and 0 leaves a row out."""
        self._fit_extra_trees(X, y, sample_weight, classifier=False)
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Predict the mean of the trees' predictions."""
        return self._predict_raw(X, num_threads=_resolve_n_jobs(self.n_jobs))[0]


FalcataExtraTreesRegressor.__doc__ = _EXTRA_TREES_DOC.format(
    kind="regressor", cls="Regressor", max_features="1.0", class_weight="", criterion="the squared error"
)


class FalcataExtraTreesClassifier(_FalcataClassifierBase, _ExtraTreesBase):
    """Extremely randomized trees classifier."""

    def __init__(
        self,
        n_estimators: int = 100,
        *,
        max_depth: Optional[int] = None,
        min_samples_split: Union[int, float] = 2,
        min_samples_leaf: Union[int, float] = 1,
        min_weight_fraction_leaf: float = 0.0,
        max_features: Optional[Union[int, float, str]] = "sqrt",
        bootstrap: bool = False,
        max_samples: Optional[Union[int, float]] = None,
        class_weight: Optional[Union[Dict[Any, float], str]] = None,
        max_bin: int = 254,
        random_state: Optional[Union[int, np.random.RandomState, np.random.Generator]] = None,
        n_jobs: Optional[int] = None,
        device: str = "auto",
        gpu_device_id: int = 0,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.max_samples = max_samples
        self.class_weight = class_weight
        self.max_bin = max_bin
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.device = device
        self.gpu_device_id = gpu_device_id

    def fit(self, X: Any, y: Any, sample_weight: Optional[np.ndarray] = None) -> "FalcataExtraTreesClassifier":
        """Fit the forest; ``sample_weight`` weights the split score and the class shares, and 0 leaves a row out."""
        self._fit_extra_trees(X, y, sample_weight, classifier=True)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Predict class probabilities: the mean over the trees of the class shares in the leaf."""
        return self._predict_raw(X, num_threads=_resolve_n_jobs(self.n_jobs))[0]

    def predict(self, X: Any) -> np.ndarray:
        """Predict the class with the highest probability."""
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


FalcataExtraTreesClassifier.__doc__ = _EXTRA_TREES_DOC.format(
    kind="classifier",
    cls="Classifier",
    max_features='"sqrt"',
    class_weight="""    class_weight : dict, "balanced" or None, optional (default=None)
        Weights of the classes, multiplied with ``sample_weight``.
""",
    criterion="the Gini impurity",
)


def ranger(
    X: Any,
    y: Any,
    *,
    num_trees: int = 500,
    mtry: Optional[Union[int, float, str]] = None,
    importance: str = "none",
    min_node_size: Optional[int] = None,
    max_depth: Optional[int] = None,
    replace: bool = True,
    sample_fraction: Union[float, Sequence[float]] = 1.0,
    case_weights: Optional[np.ndarray] = None,
    class_weights: Optional[Union[Sequence[float], Dict[Any, float]]] = None,
    splitrule: Optional[str] = None,
    num_random_splits: int = 1,
    alpha: float = 0.5,
    minprop: float = 0.1,
    split_select_weights: Optional[np.ndarray] = None,
    always_split_variables: Optional[Sequence[Union[int, str]]] = None,
    respect_unordered_factors: str = "ignore",
    scale_permutation_importance: bool = False,
    local_importance: bool = False,
    probability: bool = False,
    classification: Optional[bool] = None,
    quantreg: bool = False,
    keep_inbag: bool = False,
    holdout: bool = False,
    categorical_features: Optional[Sequence[Union[int, str]]] = None,
    seed: int = 42,
    num_threads: int = 0,
    device: str = "auto",
) -> Union[FalcataRandomForestRegressor, FalcataRandomForestClassifier]:
    """Drop-in Python mirror of R's ``ranger::ranger()`` function backed by Falcata (CPU, CUDA & Metal)."""
    y_arr = np.asarray(y).ravel()
    if classification is None:
        is_cls = probability or (y_arr.dtype.kind in ("U", "S", "O", "b"))
    else:
        is_cls = bool(classification) or probability

    # mtry=0 is ranger's default too
    eff_mtry: Optional[Union[int, float, str]]
    eff_mtry = "sqrt" if mtry is None or (isinstance(mtry, numbers.Integral) and mtry < 1) else mtry
    if isinstance(eff_mtry, str) and eff_mtry == "all":
        eff_mtry = None
    if is_cls:
        eff_sr = splitrule if splitrule is not None else "gini"
        eff_min = (10 if probability else 1) if min_node_size is None else int(min_node_size)
        est_c = FalcataRandomForestClassifier(
            n_estimators=num_trees,
            probability=probability,
            split_rule=eff_sr,
            max_features=eff_mtry,
            min_samples_split=eff_min,
            rules="ranger",
            max_depth=max_depth,
            bootstrap=replace,
            max_samples=sample_fraction,
            num_random_splits=num_random_splits,
            importance=importance,
            scale_permutation_importance=scale_permutation_importance,
            local_importance=local_importance,
            keep_inbag=keep_inbag,
            holdout=holdout,
            respect_unordered_factors=respect_unordered_factors,
            class_weight=class_weights,
            split_select_weights=split_select_weights,
            always_split_variables=always_split_variables,
            categorical_features=categorical_features,
            random_state=seed,
            n_jobs=num_threads,
            device=device,
        )
        return est_c.fit(X, y_arr, sample_weight=case_weights)

    eff_sr = splitrule if splitrule is not None else "variance"
    eff_min = 5 if min_node_size is None else int(min_node_size)
    est_r = FalcataRandomForestRegressor(
        n_estimators=num_trees,
        split_rule=eff_sr,
        max_features=eff_mtry,
        min_samples_split=eff_min,
        rules="ranger",
        max_depth=max_depth,
        bootstrap=replace,
        max_samples=float(sample_fraction) if isinstance(sample_fraction, (int, float)) else 1.0,
        num_random_splits=num_random_splits,
        alpha=alpha,
        minprop=minprop,
        importance=importance,
        scale_permutation_importance=scale_permutation_importance,
        local_importance=local_importance,
        quantreg=quantreg,
        keep_inbag=keep_inbag,
        holdout=holdout,
        respect_unordered_factors=respect_unordered_factors,
        split_select_weights=split_select_weights,
        always_split_variables=always_split_variables,
        categorical_features=categorical_features,
        random_state=seed,
        n_jobs=num_threads,
        device=device,
    )
    return est_r.fit(X, y_arr, sample_weight=case_weights)


class _CallableModule(types.ModuleType):
    """Lets ``falcata.ranger(...)`` work after an import has bound ``falcata.ranger`` to this module."""

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return ranger(*args, **kwargs)


sys.modules[__name__].__class__ = _CallableModule
