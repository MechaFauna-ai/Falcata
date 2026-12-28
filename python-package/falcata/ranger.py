# coding: utf-8
"""Native CPU/CUDA ranger-parity Random Forests (probability, quantreg, AIR, 7 split rules, SEs)."""

import ctypes
import math
import weakref
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .basic import _LIB, _safe_call
from .compat import (
    FalcataNotFittedError,
    _FalcataClassifierBase,
    _FalcataModelBase,
    _FalcataRegressorBase,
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


def _as_float32_2d(X: Any) -> Tuple[np.ndarray, Optional[List[str]], Optional[np.ndarray]]:
    """Convert X (ndarray / DataFrame / sparse) to C-contiguous float32 2-D array + feature names + cat flags."""
    feat_names: Optional[List[str]] = None
    cat_flags: Optional[np.ndarray] = None
    if hasattr(X, "columns") and hasattr(X, "dtypes"):
        feat_names = [str(c) for c in X.columns]
        cols = []
        cats = []
        for c in X.columns:
            s = X[c]
            dt = s.dtype
            if str(dt) == "category" or dt.kind == "O" or str(dt).startswith("string"):
                codes = s.astype("category").cat.codes.to_numpy(dtype=np.float32)
                codes = np.where(codes < 0, np.nan, codes).astype(np.float32)
                cols.append(codes)
                cats.append(1)
            else:
                cols.append(s.to_numpy(dtype=np.float32))
                cats.append(0)
        arr = (
            np.ascontiguousarray(np.column_stack(cols), dtype=np.float32)
            if cols
            else np.empty((len(X), 0), dtype=np.float32)
        )
        cat_flags = np.asarray(cats, dtype=np.uint8)
        return arr, feat_names, cat_flags
    if hasattr(X, "toarray") and hasattr(X, "nnz"):
        arr = np.ascontiguousarray(X.toarray(), dtype=np.float32)
    else:
        raw = np.asarray(X)
        if np.iscomplexobj(raw):
            raise ValueError("Complex data is not supported.")
        if raw.ndim != 2:
            raise ValueError(f"Expected 2-D array, got shape {raw.shape}.")
        arr = np.ascontiguousarray(raw, dtype=np.float32)
    return arr, feat_names, cat_flags


def _resolve_mtry(mtry: Optional[Union[int, float, str]], n_features: int, is_reg: bool) -> int:
    if mtry is None or mtry == "sqrt":
        return max(1, int(math.floor(math.sqrt(n_features))))
    if mtry == "log2":
        return max(1, int(math.floor(math.log2(max(2, n_features)))))
    if isinstance(mtry, float):
        if not (0.0 < mtry <= 1.0):
            raise ValueError(f"Float mtry must be in (0, 1], got {mtry}.")
        return max(1, min(n_features, int(math.floor(mtry * n_features))))
    iv = int(mtry)
    if iv <= 0:
        return max(1, int(math.floor(math.sqrt(n_features))))
    return min(n_features, iv)


class _RangerBase(_FalcataModelBase):
    """Shared base wrapper around the native CPU/CUDA ranger-parity random forest."""

    def _init_handle_state(self) -> None:
        self._handle_box: list = [None]
        self._finalizer: Optional[weakref.finalize] = None

    def _close_handle(self) -> None:
        if hasattr(self, "_finalizer") and self._finalizer is not None:
            self._finalizer()
            self._finalizer = None

    def _fit_core(
        self,
        X: Any,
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
    ) -> "_RangerBase":
        self._close_handle()
        self._init_handle_state()

        X_f32, feat_names, df_cat_flags = _as_float32_2d(X)
        n_rows, n_features = X_f32.shape
        if n_rows <= 0 or n_features <= 0:
            raise ValueError(f"X must be non-empty 2-D array, got shape {X_f32.shape}.")
        if np.isinf(X_f32).any():
            raise ValueError("Input X contains infinity.")

        y_arr = np.asarray(y, dtype=np.float32).ravel()
        if y_arr.shape[0] != n_rows:
            raise ValueError(f"X has {n_rows} rows but y has {y_arr.shape[0]}.")
        if not np.isfinite(y_arr).all():
            raise ValueError("y contains NaN or infinity.")

        is_reg = task_type == "regression"
        num_classes = 1 if is_reg else int(len(classes)) if classes is not None else int(np.max(y_arr)) + 1
        if not is_reg and num_classes < 2:
            raise ValueError("Classification/probability forest requires at least 2 classes.")

        task_code = _TASK_MAP[task_type]
        if split_rule not in _SPLIT_RULE_MAP:
            raise ValueError(f"Unknown split_rule {split_rule!r}; expected one of {sorted(_SPLIT_RULE_MAP)}.")
        sr_code = _SPLIT_RULE_MAP[split_rule]
        imp_code = _IMP_MAP[importance]
        fac_code = _FACTOR_MAP[respect_unordered_factors]
        dev_code = _DEVICE_MAP[device]

        eff_mtry = _resolve_mtry(mtry, n_features, is_reg)
        eff_max_depth = 0 if (max_depth is None or int(max_depth) <= 0) else int(max_depth)

        # Case weights.
        cw_ptr = None
        cw_arr = None
        if case_weights is not None:
            cw_arr = np.ascontiguousarray(case_weights, dtype=np.float32).ravel()
            if cw_arr.shape[0] != n_rows:
                raise ValueError(f"case_weights length {cw_arr.shape[0]} != n_rows {n_rows}.")
            if np.any(cw_arr < 0) or not np.isfinite(cw_arr).all():
                raise ValueError("case_weights must be finite and non-negative.")
            cw_ptr = cw_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        # Class weights.
        clw_ptr = None
        clw_arr = None
        if class_weights is not None and not is_reg:
            if isinstance(class_weights, dict) and classes is not None:
                clw_arr = np.array([float(class_weights.get(c, 1.0)) for c in classes], dtype=np.float64)
            else:
                clw_arr = np.ascontiguousarray(class_weights, dtype=np.float64).ravel()
                if clw_arr.shape[0] != num_classes:
                    raise ValueError(f"class_weights length {clw_arr.shape[0]} != num_classes {num_classes}.")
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
            if is_reg or pcsf_arr.shape[0] != num_classes:
                raise ValueError(
                    f"Vector sample_fraction is only valid for classification with length num_classes={num_classes}."
                )
            pcsf_ptr = pcsf_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            scalar_sf = float(np.mean(pcsf_arr))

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
        cat_arr = df_cat_flags.copy() if df_cat_flags is not None else np.zeros(n_features, dtype=np.uint8)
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
            _LIB.FLC_RangerForestFit(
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
        self._handle_box[0] = handle
        self._finalizer = weakref.finalize(self, _finalize_ranger, _LIB.FLC_RangerForestFree, self._handle_box)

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

        self.n_features_in_ = int(out_p.value)
        if feat_names is not None:
            self.feature_names_in_ = np.asarray(feat_names, dtype=object)
        self._n_rows_fit = int(out_n.value)
        self._num_classes_fit = int(out_c.value)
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

        self.oob_predictions_ = oob_preds.ravel() if is_reg else oob_preds
        self.variable_importance_ = imp_raw
        self.feature_importances_ = imp_norm
        self.local_importance_ = loc_imp
        self.inbag_counts_ = inbag
        return self

    def _require_fitted(self) -> ctypes.c_void_p:
        if not hasattr(self, "_handle_box") or self._handle_box[0] is None:
            raise FalcataNotFittedError("This forest instance is not fitted yet. Call 'fit' first.")
        return self._handle_box[0]

    def _predict_raw(
        self, X: Any, *, se: Optional[str] = None, num_threads: int = 0
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        handle = self._require_fitted()
        X_f32, _, _ = _as_float32_2d(X)
        if X_f32.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X_f32.shape[1]} features, expected {self.n_features_in_}.")
        if np.isinf(X_f32).any():
            raise ValueError("Input X contains infinity.")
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
        return preds, se_out

    def apply(self, X: Any, num_threads: int = 0) -> np.ndarray:
        """Return terminal node IDs of shape ``(n_samples, num_trees)`` (matches ``predict(..., type='terminalNodes')``)."""
        handle = self._require_fitted()
        X_f32, _, _ = _as_float32_2d(X)
        if X_f32.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X_f32.shape[1]} features, expected {self.n_features_in_}.")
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
            "prediction": vals.ravel() if is_reg else vals,
        }


class FalcataRandomForestRegressor(_RangerBase, _FalcataRegressorBase):
    """Scikit-learn-compatible Random Forest Regressor with full ``ranger`` feature parity (CPU & CUDA)."""

    def __init__(
        self,
        n_estimators: int = 500,
        *,
        split_rule: str = "variance",
        max_features: Optional[Union[int, float, str]] = "sqrt",
        min_samples_leaf: int = 5,
        max_depth: Optional[int] = None,
        max_bin: int = 254,
        bootstrap: bool = True,
        max_samples: float = 1.0,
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
        random_state: Optional[int] = 42,
        n_jobs: int = 0,
        device: str = "auto",
        gpu_device_id: int = 0,
    ) -> None:
        self.n_estimators = n_estimators
        self.split_rule = split_rule
        self.max_features = max_features
        self.min_samples_leaf = min_samples_leaf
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

    def fit(
        self,
        X: Any,
        y: Any,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "FalcataRandomForestRegressor":
        """Fit the random forest regressor on ``(X, y)``."""
        y_arr = np.asarray(y)
        if y_arr.ndim > 1 and not (y_arr.ndim == 2 and y_arr.shape[1] == 1):
            raise ValueError(f"Expected 1-D target y, got shape {y_arr.shape}.")
        seed = 42 if self.random_state is None else int(self.random_state)
        n_thr = 0 if (self.n_jobs is None or int(self.n_jobs) <= 0) else int(self.n_jobs)
        self._fit_core(
            X,
            y_arr.ravel(),
            task_type="regression",
            split_rule=self.split_rule,
            num_trees=self.n_estimators,
            mtry=self.max_features,
            min_node_size=self.min_samples_leaf,
            max_depth=self.max_depth,
            max_bin=self.max_bin,
            replace=self.bootstrap,
            sample_fraction=self.max_samples,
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
            seed=seed,
            num_threads=n_thr,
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
        n_thr = 0 if (self.n_jobs is None or int(self.n_jobs) <= 0) else int(self.n_jobs)
        preds, se_arr = self._predict_raw(X, se=se, num_threads=n_thr)
        if se is not None and se != "none":
            assert se_arr is not None
            return preds, se_arr
        return preds

    def predict_quantiles(self, X: Any, quantiles: Sequence[float] = (0.1, 0.5, 0.9)) -> np.ndarray:
        """Predict conditional quantiles of shape ``(n_samples, len(quantiles))`` (requires ``quantreg=True``)."""
        handle = self._require_fitted()
        X_f32, _, _ = _as_float32_2d(X)
        if X_f32.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X_f32.shape[1]} features, expected {self.n_features_in_}.")
        q_arr = np.ascontiguousarray(quantiles, dtype=np.float64).ravel()
        out = np.empty((X_f32.shape[0], q_arr.shape[0]), dtype=np.float64)
        n_thr = 0 if (self.n_jobs is None or int(self.n_jobs) <= 0) else int(self.n_jobs)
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


class FalcataRandomForestClassifier(_RangerBase, _FalcataClassifierBase):
    """Scikit-learn-compatible Random Forest & Probability Forest Classifier with ``ranger`` parity (CPU & CUDA)."""

    def __init__(
        self,
        n_estimators: int = 500,
        *,
        probability: bool = True,
        split_rule: str = "gini",
        max_features: Optional[Union[int, float, str]] = "sqrt",
        min_samples_leaf: int = 1,
        max_depth: Optional[int] = None,
        max_bin: int = 254,
        bootstrap: bool = True,
        max_samples: Union[float, Sequence[float]] = 1.0,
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
        random_state: Optional[int] = 42,
        n_jobs: int = 0,
        device: str = "auto",
        gpu_device_id: int = 0,
    ) -> None:
        self.n_estimators = n_estimators
        self.probability = probability
        self.split_rule = split_rule
        self.max_features = max_features
        self.min_samples_leaf = min_samples_leaf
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

    def fit(
        self,
        X: Any,
        y: Any,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "FalcataRandomForestClassifier":
        """Fit the random forest or probability forest classifier on ``(X, y)``."""
        y_raw = np.asarray(y)
        if y_raw.ndim > 1 and not (y_raw.ndim == 2 and y_raw.shape[1] == 1):
            raise ValueError(f"Expected 1-D target y, got shape {y_raw.shape}.")
        y_1d = y_raw.ravel()
        classes, y_idx = np.unique(y_1d, return_inverse=True)
        self.classes_ = classes
        self.n_classes_ = int(len(classes))

        eff_cw: Optional[Union[Sequence[float], Dict[Any, float]]] = None
        if isinstance(self.class_weight, str):
            if self.class_weight != "balanced":
                raise ValueError(f"Unsupported class_weight string {self.class_weight!r}; expected 'balanced'.")
            counts = np.bincount(y_idx, minlength=self.n_classes_).astype(np.float64)
            eff_cw = (float(len(y_idx)) / (float(self.n_classes_) * np.maximum(counts, 1.0))).tolist()
        elif self.class_weight is not None:
            eff_cw = self.class_weight

        seed = 42 if self.random_state is None else int(self.random_state)
        n_thr = 0 if (self.n_jobs is None or int(self.n_jobs) <= 0) else int(self.n_jobs)
        eff_min_leaf = max(1, int(self.min_samples_leaf))
        self._fit_core(
            X,
            y_idx.astype(np.float32),
            task_type="probability" if self.probability else "classification",
            split_rule=self.split_rule,
            num_trees=self.n_estimators,
            mtry=self.max_features,
            min_node_size=eff_min_leaf,
            max_depth=self.max_depth,
            max_bin=self.max_bin,
            replace=self.bootstrap,
            sample_fraction=self.max_samples,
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
            seed=seed,
            num_threads=n_thr,
            device=self.device,
            gpu_device_id=self.gpu_device_id,
            case_weights=sample_weight,
            class_weights=eff_cw,
            split_select_weights=self.split_select_weights,
            always_split_variables=self.always_split_variables,
            categorical_features=self.categorical_features,
            classes=classes,
        )
        return self

    def predict_proba(self, X: Any, *, se: Optional[str] = None) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Predict class probabilities (and optional jackknife/infjack standard errors)."""
        n_thr = 0 if (self.n_jobs is None or int(self.n_jobs) <= 0) else int(self.n_jobs)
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
    """Drop-in Python mirror of R's ``ranger::ranger()`` function backed by Falcata CPU/CUDA."""
    y_arr = np.asarray(y).ravel()
    if classification is None:
        is_cls = probability or (y_arr.dtype.kind in ("U", "S", "O", "b"))
    else:
        is_cls = bool(classification) or probability

    if is_cls:
        eff_sr = splitrule if splitrule is not None else "gini"
        eff_min = (10 if probability else 1) if min_node_size is None else int(min_node_size)
        est_c = FalcataRandomForestClassifier(
            n_estimators=num_trees,
            probability=probability,
            split_rule=eff_sr,
            max_features=mtry if mtry is not None else "sqrt",
            min_samples_leaf=eff_min,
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
        max_features=mtry if mtry is not None else "sqrt",
        min_samples_leaf=eff_min,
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
