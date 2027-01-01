# coding: utf-8
"""GPU-accelerated GRF-style Causal Forests and YDF-style Uplift Forests."""

import ctypes
import numbers
import os
import weakref
from os import environ
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

from ._sklearn_params import _SklearnParamsMixin
from .basic import FalcataError, _safe_call
from .libpath import _LIB

__all__ = [
    "CausalForest",
    "UpliftForest",
    "auuc_score",
    "qini_auc_score",
    "uplift_at_k",
]

_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1
_UINT64_MAX = (1 << 64) - 1

_CRITERION_MAP = {
    "grf": 0,
    "kl": 1,
    "euclidean": 2,
    "ed": 2,
    "chi_squared": 3,
    "chi2": 3,
}

_INV_CRITERION_MAP = {
    0: "grf",
    1: "kl",
    2: "euclidean",
    3: "chi_squared",
}

_AGG_MAP = {
    "grf": 0,
    "tree_mean": 1,
}

_INV_AGG_MAP = {
    0: "grf",
    1: "tree_mean",
}

_FLC_CAUSAL_FOREST_FIT: Any = None
_FLC_CAUSAL_FOREST_PREDICT: Any = None
_FLC_CAUSAL_FOREST_PREDICT_INTERVAL: Any = None
_FLC_CAUSAL_FOREST_ESTIMATE_ATE: Any = None
_FLC_UPLIFT_METRICS: Any = None
_FLC_CAUSAL_FOREST_GET_INFO: Any = None
_FLC_CAUSAL_FOREST_SAVE_TO_FILE: Any = None
_FLC_CAUSAL_FOREST_SAVE_TO_BUFFER: Any = None
_FLC_CAUSAL_FOREST_LOAD_FROM_FILE: Any = None
_FLC_CAUSAL_FOREST_LOAD_FROM_BUFFER: Any = None
_FLC_CAUSAL_FOREST_FREE: Any = None

if environ.get("FALCATA_BUILD_DOC", "False") != "True":
    _FLC_CAUSAL_FOREST_FIT = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # data_row_major
        ctypes.c_int64,  # nrow
        ctypes.c_int32,  # ncol
        ctypes.c_void_p,  # y
        ctypes.c_void_p,  # treatment
        ctypes.c_void_p,  # sample_weight
        ctypes.c_void_p,  # treatment_arm
        ctypes.c_void_p,  # y_hat
        ctypes.c_void_p,  # w_hat
        ctypes.c_int32,  # num_trees
        ctypes.c_int32,  # max_depth
        ctypes.c_int32,  # max_leaves
        ctypes.c_int32,  # max_bins
        ctypes.c_int32,  # min_samples_leaf
        ctypes.c_int32,  # min_treatment_leaf
        ctypes.c_int32,  # criterion
        ctypes.c_int32,  # honest
        ctypes.c_double,  # honest_fraction
        ctypes.c_double,  # subsample_fraction
        ctypes.c_double,  # colsample_fraction
        ctypes.c_double,  # alpha_imbalance
        ctypes.c_int32,  # stabilize_splits
        ctypes.c_int32,  # normalization_penalty
        ctypes.c_int32,  # ci_group_size
        ctypes.c_int32,  # default_aggregation
        ctypes.c_int32,  # orthogonalize
        ctypes.c_int32,  # nuisance_folds
        ctypes.c_char_p,  # nuisance_params
        ctypes.c_int32,  # use_cuda
        ctypes.c_int32,  # gpu_device_id
        ctypes.c_uint64,  # seed
        ctypes.c_int32,  # num_threads
        ctypes.c_void_p,  # out_y_hat
        ctypes.c_void_p,  # out_w_hat
        ctypes.POINTER(ctypes.c_void_p),  # out_handle
    )(("FLC_CausalForestFit", _LIB))
    _FLC_CAUSAL_FOREST_PREDICT = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # handle
        ctypes.c_void_p,  # data_row_major
        ctypes.c_int64,  # nrow
        ctypes.c_int32,  # ncol
        ctypes.c_int32,  # aggregation_mode
        ctypes.c_int32,  # use_cuda
        ctypes.c_int32,  # num_threads
        ctypes.c_void_p,  # out_cate
        ctypes.c_void_p,  # out_std
    )(("FLC_CausalForestPredict", _LIB))
    _FLC_CAUSAL_FOREST_PREDICT_INTERVAL = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # handle
        ctypes.c_void_p,  # data_row_major
        ctypes.c_int64,  # nrow
        ctypes.c_int32,  # ncol
        ctypes.c_int32,  # aggregation_mode
        ctypes.c_double,  # alpha
        ctypes.c_int32,  # use_cuda
        ctypes.c_int32,  # num_threads
        ctypes.c_void_p,  # out_cate
        ctypes.c_void_p,  # out_lower
        ctypes.c_void_p,  # out_upper
    )(("FLC_CausalForestPredictInterval", _LIB))
    _FLC_CAUSAL_FOREST_ESTIMATE_ATE = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # handle
        ctypes.c_void_p,  # data_row_major
        ctypes.c_int64,  # nrow
        ctypes.c_int32,  # ncol
        ctypes.c_int32,  # aggregation_mode
        ctypes.c_double,  # alpha
        ctypes.c_int32,  # use_cuda
        ctypes.c_int32,  # num_threads
        ctypes.POINTER(ctypes.c_double),  # out_ate
        ctypes.POINTER(ctypes.c_double),  # out_se
        ctypes.POINTER(ctypes.c_double),  # out_lower
        ctypes.POINTER(ctypes.c_double),  # out_upper
    )(("FLC_CausalForestEstimateATE", _LIB))
    _FLC_UPLIFT_METRICS = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # y_true
        ctypes.c_void_p,  # uplift_pred
        ctypes.c_void_p,  # treatment
        ctypes.c_int64,  # nrow
        ctypes.c_double,  # k_fraction
        ctypes.c_int32,  # normalize
        ctypes.POINTER(ctypes.c_double),  # out_qini
        ctypes.POINTER(ctypes.c_double),  # out_auuc
        ctypes.POINTER(ctypes.c_double),  # out_uplift_k
    )(("FLC_UpliftMetrics", _LIB))
    _FLC_CAUSAL_FOREST_GET_INFO = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),  # out_num_trees
        ctypes.POINTER(ctypes.c_int32),  # out_num_features
        ctypes.POINTER(ctypes.c_int32),  # out_max_depth
        ctypes.POINTER(ctypes.c_int32),  # out_max_leaves
        ctypes.POINTER(ctypes.c_int32),  # out_max_bins
        ctypes.POINTER(ctypes.c_int32),  # out_min_samples_leaf
        ctypes.POINTER(ctypes.c_int32),  # out_min_treatment_leaf
        ctypes.POINTER(ctypes.c_int32),  # out_criterion
        ctypes.POINTER(ctypes.c_int32),  # out_honest
        ctypes.POINTER(ctypes.c_int32),  # out_stabilize_splits
        ctypes.POINTER(ctypes.c_int32),  # out_norm_penalty
        ctypes.POINTER(ctypes.c_int32),  # out_ci_group_size
        ctypes.POINTER(ctypes.c_int32),  # out_default_agg
        ctypes.POINTER(ctypes.c_uint64),  # out_seed
        ctypes.POINTER(ctypes.c_double),  # out_honest_fraction
        ctypes.POINTER(ctypes.c_double),  # out_subsample_fraction
        ctypes.POINTER(ctypes.c_double),  # out_colsample_fraction
        ctypes.POINTER(ctypes.c_double),  # out_alpha_imbalance
        ctypes.c_void_p,  # out_feature_importances
    )(("FLC_CausalForestGetInfo", _LIB))
    _FLC_CAUSAL_FOREST_SAVE_TO_FILE = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_char_p,
    )(("FLC_CausalForestSaveToFile", _LIB))
    _FLC_CAUSAL_FOREST_SAVE_TO_BUFFER = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_char_p,
    )(("FLC_CausalForestSaveToBuffer", _LIB))
    _FLC_CAUSAL_FOREST_LOAD_FROM_FILE = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_void_p),
    )(("FLC_CausalForestLoadFromFile", _LIB))
    _FLC_CAUSAL_FOREST_LOAD_FROM_BUFFER = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_void_p),
    )(("FLC_CausalForestLoadFromBuffer", _LIB))
    _FLC_CAUSAL_FOREST_FREE = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
    )(("FLC_CausalForestFree", _LIB))


def _finalize_cf_handle(free_fn: Any, handle_box: list) -> None:
    handle = handle_box[0]
    if handle is not None:
        handle_box[0] = None
        try:
            free_fn(handle)
        except Exception:
            pass


def _check_int32(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, numbers.Integral):
        raise TypeError(f"{name} must be an integer, got {type(val).__name__}")
    iv = int(val)
    if iv < _INT32_MIN or iv > _INT32_MAX:
        raise ValueError(f"{name} ({iv}) is outside signed 32-bit integer range.")
    return iv


def _check_uint64(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, numbers.Integral):
        raise TypeError(f"{name} must be an integer, got {type(val).__name__}")
    iv = int(val)
    if iv < 0 or iv > _UINT64_MAX:
        raise ValueError(f"{name} ({iv}) must lie in [0, 2^64 - 1].")
    return iv


def _resolve_device(device_type: str, gpu_device_id: int) -> Tuple[int, int]:
    if not isinstance(device_type, str):
        raise ValueError(f"device_type must be 'auto', 'cpu', 'cuda', or 'metal', got {device_type!r}")
    dev = device_type.strip().lower()
    if dev == "gpu":
        dev = "cuda"
    if dev not in ("auto", "cpu", "cuda", "metal"):
        raise ValueError(f"device_type must be 'auto', 'cpu', 'cuda', or 'metal', got {device_type!r}")
    gid = _check_int32(gpu_device_id, "gpu_device_id")
    if gid < 0:
        raise ValueError(f"gpu_device_id must be >= 0, got {gid}")
    # Preserve gpu_device_id even when executing on CPU so later GPU prediction honors it.
    if dev == "cpu":
        return 0, gid
    if dev == "cuda":
        return 1, gid
    if dev == "metal":
        return 2, gid
    return 3, gid


def _as_float32_2d(X: Any) -> np.ndarray:
    if hasattr(X, "tocsr") and hasattr(X, "nnz"):
        raise TypeError(
            "CausalForest/UpliftForest requires a dense 2-D array; convert sparse matrices with .toarray()."
        )
    arr = np.asarray(X)
    if np.iscomplexobj(arr):
        raise TypeError(f"Complex input dtype {arr.dtype} is not supported.")
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D feature matrix, got shape {arr.shape}")
    return np.require(arr, dtype=np.float32, requirements=["C", "A"])


def _as_float64_1d(arr: Any, name: str, expected_len: Optional[int] = None) -> np.ndarray:
    raw = np.asarray(arr)
    if np.iscomplexobj(raw):
        raise TypeError(f"{name}: complex dtype {raw.dtype} is not supported.")
    if raw.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array, got shape {raw.shape}")
    out = np.require(raw, dtype=np.float64, requirements=["C", "A"])
    if expected_len is not None and out.shape[0] != expected_len:
        raise ValueError(f"{name} length ({out.shape[0]}) != X rows ({expected_len})")
    return out


def _serialize_params_dict(params: Optional[Dict[str, Any]]) -> Optional[bytes]:
    if not params:
        return None
    parts = []
    for k, v in params.items():
        ks = str(k).strip()
        if not ks or any(ch.isspace() for ch in ks) or "=" in ks:
            raise ValueError(f"Invalid nuisance_params key: {k!r}")
        vs = "true" if v is True else ("false" if v is False else str(v).strip())
        if not vs or any(ch.isspace() for ch in vs):
            raise ValueError(f"Invalid nuisance_params value for {k!r}: {v!r}")
        parts.append(f"{ks}={vs}")
    return " ".join(parts).encode("utf-8")


class CausalForest(_SklearnParamsMixin):
    r"""GPU-accelerated GRF-style Causal Forest (Athey, Tibshirani & Wager, 2019).

    Estimates Conditional Average Treatment Effects (CATE) :math:`\tau(x) = E[Y(1) - Y(0) \mid X = x]`
    (or local linear treatment slopes for continuous treatments) with strict honest structure/estimation
    splitting, native C++ stratified K-fold Robinson / R-learner orthogonalization, exact
    :math:`O(T \cdot D)` GRF forest-weighted inference, and Bayes-debiased influence-function
    Bootstrap-of-Little-Bags (BLB) half-sample confidence intervals.

    Note
    ----
    Under heterogeneous sample weights, Falcata normalizes observation weights within each leaf
    so each tree contributes unit total leaf weight to the forest-weighted ratio.

    Parameters
    ----------
    n_estimators : int, default=200
        Requested number of causal trees. When ``ci_group_size >= 2``, rounded up to a multiple of
        ``ci_group_size`` so every tree belongs to a complete half-sample BLB group.
    max_depth : int, default=8
        Maximum tree depth (1..20).
    max_leaves : int, default=64
        Maximum number of leaves per tree (>= 2; capped at ``2 ** max_depth``).
    max_bins : int, default=255
        Maximum quantile histogram bins per feature (2..255; bin 255 is reserved for NaN).
    min_samples_leaf : int, default=10
        Minimum weighted observations in each child leaf (>= 1).
    min_treatment_leaf : int, default=5
        Minimum treated and control weight in each child leaf for binary treatments (>= 1).
        Preserved across orthogonalization via the original binary treatment arm.
    criterion : {'grf', 'kl', 'euclidean', 'chi_squared'}, default='grf'
        Split criterion: ``'grf'`` for exact GRF heterogeneity gradient splitting, or uplift
        divergence criteria ``'kl'``, ``'euclidean'``, ``'chi_squared'``.
    honest : bool, default=True
        Use strictly disjoint structure and estimation subsamples per tree. Honest leaves never
        fall back to structure outcomes or global data.
    honest_fraction : float, default=0.5
        Fraction of each tree's subsample reserved for honest leaf estimation in ``(0, 1)``.
    subsample_fraction : float, default=0.5
        Subsample fraction per tree in ``(0, 1]``. Must be ``<= 0.5`` when ``ci_group_size >= 2``.
    colsample_fraction : float, default=1.0
        Fraction of features sampled per split node in ``(0, 1]``.
    alpha_imbalance : float, default=0.05
        Minimum child weight fraction (and stabilized treatment-variance fraction) of parent in ``[0, 0.5)``.
    stabilize_splits : bool, default=True
        Enforce GRF child treatment-variance balance (``var_child >= alpha_imbalance * var_parent``)
        while scoring splits with the exact GRF gradient objective.
    normalization_penalty : bool, default=False
        Apply Rzepakowski-Jaroszewicz split normalization penalty for uplift criteria.
    ci_group_size : int, default=2
        Number of trees sharing each half-sample cluster for BLB variance estimation (``>= 1``;
        values ``>= 2`` enable Bayes-debiased BLB standard errors).
    aggregation : {'grf', 'tree_mean'}, default='grf'
        Default forest aggregation mode persisted in FLCF serialization: ``'grf'`` for exact
        :math:`O(T \cdot D)` GRF forest-weighted CATE, or ``'tree_mean'`` for tree-averaged leaf CATE.
    orthogonalize : bool, default=True
        When ``True`` and ``criterion='grf'``, apply leak-free native C++ stratified K-fold
        Robinson/R-learner orthogonalization (centering ``Y - E[Y|X]`` and ``W - E[W|X]`` via
        Falcata GBDT unless ``y_hat`` / ``w_hat`` are supplied explicitly to :meth:`fit`).
    nuisance_folds : int, default=5
        Number of cross-fitting folds (>= 2) for nuisance orthogonalization.
    nuisance_params : dict, optional
        Optional parameter overrides for the internal Falcata GBDT nuisance models.
    device_type : {'auto', 'cuda', 'cpu'}, default='auto'
        Execution backend for fitting and prediction.
    gpu_device_id : int, default=0
        CUDA device ordinal (>= 0); stored in the model for subsequent CUDA prediction.
    seed : int, default=42
        Deterministic 64-bit Philox4x32-10 seed.
    num_threads : int, default=0
        OpenMP threads for CPU execution (0 = default).
    """

    _estimator_type = "regressor"

    def __init__(
        self,
        *,
        n_estimators: int = 200,
        max_depth: int = 8,
        max_leaves: int = 64,
        max_bins: int = 255,
        min_samples_leaf: int = 10,
        min_treatment_leaf: int = 5,
        criterion: str = "grf",
        honest: bool = True,
        honest_fraction: float = 0.5,
        subsample_fraction: float = 0.5,
        colsample_fraction: float = 1.0,
        alpha_imbalance: float = 0.05,
        stabilize_splits: bool = True,
        normalization_penalty: bool = False,
        ci_group_size: int = 2,
        aggregation: str = "grf",
        orthogonalize: bool = True,
        nuisance_folds: int = 5,
        nuisance_params: Optional[Dict[str, Any]] = None,
        device_type: str = "auto",
        gpu_device_id: int = 0,
        seed: int = 42,
        num_threads: int = 0,
    ) -> None:
        if criterion not in _CRITERION_MAP:
            raise ValueError(f"criterion must be one of {sorted(_CRITERION_MAP)}, got {criterion!r}")
        if aggregation not in _AGG_MAP:
            raise ValueError(f"aggregation must be one of {sorted(_AGG_MAP)}, got {aggregation!r}")
        _resolve_device(device_type, gpu_device_id)
        _check_int32(n_estimators, "n_estimators")
        _check_int32(max_depth, "max_depth")
        _check_int32(max_leaves, "max_leaves")
        _check_int32(max_bins, "max_bins")
        _check_int32(min_samples_leaf, "min_samples_leaf")
        _check_int32(min_treatment_leaf, "min_treatment_leaf")
        _check_int32(ci_group_size, "ci_group_size")
        _check_int32(nuisance_folds, "nuisance_folds")
        _check_uint64(seed, "seed")
        _check_int32(num_threads, "num_threads")

        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_leaves = max_leaves
        self.max_bins = max_bins
        self.min_samples_leaf = min_samples_leaf
        self.min_treatment_leaf = min_treatment_leaf
        self.criterion = criterion
        self.honest = honest
        self.honest_fraction = honest_fraction
        self.subsample_fraction = subsample_fraction
        self.colsample_fraction = colsample_fraction
        self.alpha_imbalance = alpha_imbalance
        self.stabilize_splits = stabilize_splits
        self.normalization_penalty = normalization_penalty
        self.ci_group_size = ci_group_size
        self.aggregation = aggregation
        self.orthogonalize = orthogonalize
        self.nuisance_folds = nuisance_folds
        self.nuisance_params = nuisance_params
        self.device_type = device_type
        self.gpu_device_id = gpu_device_id
        self.seed = seed
        self.num_threads = num_threads

        self._handle_box: list = [None]
        self._finalizer: Optional[weakref.finalize] = None
        self.n_features_in_: int = 0
        self.feature_importances_: Optional[np.ndarray] = None
        self.y_hat_: Optional[np.ndarray] = None
        self.w_hat_: Optional[np.ndarray] = None
        self._train_X_shape: Optional[Tuple[int, int]] = None

    def _set_handle(self, handle: Optional[ctypes.c_void_p]) -> None:
        if self._finalizer is not None:
            self._finalizer.detach()
            self._finalizer = None
        old = self._handle_box[0]
        self._handle_box[0] = None
        if old is not None and _FLC_CAUSAL_FOREST_FREE is not None:
            _FLC_CAUSAL_FOREST_FREE(old)
        self._handle_box[0] = handle
        if handle is not None and _FLC_CAUSAL_FOREST_FREE is not None:
            self._finalizer = weakref.finalize(self, _finalize_cf_handle, _FLC_CAUSAL_FOREST_FREE, self._handle_box)

    def _refresh_info(self) -> None:
        h = self._handle_box[0]
        if h is None:
            self.n_features_in_ = 0
            self.feature_importances_ = None
            return
        n_trees = ctypes.c_int32(0)
        n_feats = ctypes.c_int32(0)
        max_d = ctypes.c_int32(0)
        max_l = ctypes.c_int32(0)
        max_b = ctypes.c_int32(0)
        min_sl = ctypes.c_int32(0)
        min_tl = ctypes.c_int32(0)
        crit = ctypes.c_int32(0)
        hon = ctypes.c_int32(0)
        stab = ctypes.c_int32(0)
        norm_p = ctypes.c_int32(0)
        ci_g = ctypes.c_int32(0)
        def_agg = ctypes.c_int32(0)
        seed_u64 = ctypes.c_uint64(0)
        h_frac = ctypes.c_double(0.0)
        sub_frac = ctypes.c_double(0.0)
        col_frac = ctypes.c_double(0.0)
        alpha_imb = ctypes.c_double(0.0)
        _safe_call(
            _FLC_CAUSAL_FOREST_GET_INFO(
                h,
                ctypes.byref(n_trees),
                ctypes.byref(n_feats),
                ctypes.byref(max_d),
                ctypes.byref(max_l),
                ctypes.byref(max_b),
                ctypes.byref(min_sl),
                ctypes.byref(min_tl),
                ctypes.byref(crit),
                ctypes.byref(hon),
                ctypes.byref(stab),
                ctypes.byref(norm_p),
                ctypes.byref(ci_g),
                ctypes.byref(def_agg),
                ctypes.byref(seed_u64),
                ctypes.byref(h_frac),
                ctypes.byref(sub_frac),
                ctypes.byref(col_frac),
                ctypes.byref(alpha_imb),
                ctypes.c_void_p(0),
            )
        )
        self.n_estimators = int(n_trees.value)
        self.n_features_in_ = int(n_feats.value)
        self.max_depth = int(max_d.value)
        self.max_leaves = int(max_l.value)
        self.max_bins = int(max_b.value)
        self.min_samples_leaf = int(min_sl.value)
        self.min_treatment_leaf = int(min_tl.value)
        if int(crit.value) in _INV_CRITERION_MAP:
            self.criterion = _INV_CRITERION_MAP[int(crit.value)]
        self.honest = bool(hon.value)
        self.stabilize_splits = bool(stab.value)
        self.normalization_penalty = bool(norm_p.value)
        self.ci_group_size = int(ci_g.value)
        if int(def_agg.value) in _INV_AGG_MAP:
            self.aggregation = _INV_AGG_MAP[int(def_agg.value)]
        self.seed = int(seed_u64.value)
        self.honest_fraction = float(h_frac.value)
        self.subsample_fraction = float(sub_frac.value)
        self.colsample_fraction = float(col_frac.value)
        self.alpha_imbalance = float(alpha_imb.value)

        imp = np.zeros(self.n_features_in_, dtype=np.float64)
        _safe_call(
            _FLC_CAUSAL_FOREST_GET_INFO(
                h,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                ctypes.c_void_p(int(imp.ctypes.data)),
            )
        )
        total = float(imp.sum())
        self.feature_importances_ = (imp / total) if total > 0.0 else imp

    def fit(
        self,
        X: Any,
        y: Any,
        treatment: Any,
        *,
        sample_weight: Optional[Any] = None,
        y_hat: Optional[Any] = None,
        w_hat: Optional[Any] = None,
    ) -> "CausalForest":
        """Fit the causal / uplift forest on ``(X, y, treatment)`` natively in C++/CUDA."""
        X_f32 = _as_float32_2d(X)
        nrow, ncol = X_f32.shape
        y_arr = _as_float64_1d(y, "y", nrow)
        w_arr = _as_float64_1d(treatment, "treatment", nrow)

        sw_arr: Optional[np.ndarray] = None
        sw_ptr = ctypes.c_void_p(0)
        if sample_weight is not None:
            sw_arr = _as_float64_1d(sample_weight, "sample_weight", nrow)
            sw_ptr = ctypes.c_void_p(int(sw_arr.ctypes.data))

        yh_arr: Optional[np.ndarray] = None
        yh_ptr = ctypes.c_void_p(0)
        if y_hat is not None:
            yh_arr = _as_float64_1d(y_hat, "y_hat", nrow)
            yh_ptr = ctypes.c_void_p(int(yh_arr.ctypes.data))

        wh_arr: Optional[np.ndarray] = None
        wh_ptr = ctypes.c_void_p(0)
        if w_hat is not None:
            wh_arr = _as_float64_1d(w_hat, "w_hat", nrow)
            wh_ptr = ctypes.c_void_p(int(wh_arr.ctypes.data))

        use_cuda, gpu_id = _resolve_device(self.device_type, self.gpu_device_id)
        crit_id = _CRITERION_MAP[self.criterion]
        agg_id = _AGG_MAP[self.aggregation]
        do_orth = bool(self.orthogonalize and crit_id == 0)
        nuis_bytes = _serialize_params_dict(self.nuisance_params)

        out_yh: Optional[np.ndarray] = np.empty(nrow, dtype=np.float64) if do_orth else None
        out_wh: Optional[np.ndarray] = np.empty(nrow, dtype=np.float64) if do_orth else None

        new_handle = ctypes.c_void_p(0)
        _safe_call(
            _FLC_CAUSAL_FOREST_FIT(
                ctypes.c_void_p(int(X_f32.ctypes.data)) if nrow > 0 else ctypes.c_void_p(0),
                ctypes.c_int64(nrow),
                ctypes.c_int32(ncol),
                ctypes.c_void_p(int(y_arr.ctypes.data)) if nrow > 0 else ctypes.c_void_p(0),
                ctypes.c_void_p(int(w_arr.ctypes.data)) if nrow > 0 else ctypes.c_void_p(0),
                sw_ptr,
                ctypes.c_void_p(0),  # treatment_arm derived natively from original binary treatment
                yh_ptr,
                wh_ptr,
                ctypes.c_int32(_check_int32(self.n_estimators, "n_estimators")),
                ctypes.c_int32(_check_int32(self.max_depth, "max_depth")),
                ctypes.c_int32(_check_int32(self.max_leaves, "max_leaves")),
                ctypes.c_int32(_check_int32(self.max_bins, "max_bins")),
                ctypes.c_int32(_check_int32(self.min_samples_leaf, "min_samples_leaf")),
                ctypes.c_int32(_check_int32(self.min_treatment_leaf, "min_treatment_leaf")),
                ctypes.c_int32(crit_id),
                ctypes.c_int32(1 if self.honest else 0),
                ctypes.c_double(float(self.honest_fraction)),
                ctypes.c_double(float(self.subsample_fraction)),
                ctypes.c_double(float(self.colsample_fraction)),
                ctypes.c_double(float(self.alpha_imbalance)),
                ctypes.c_int32(1 if self.stabilize_splits else 0),
                ctypes.c_int32(1 if self.normalization_penalty else 0),
                ctypes.c_int32(_check_int32(self.ci_group_size, "ci_group_size")),
                ctypes.c_int32(agg_id),
                ctypes.c_int32(1 if do_orth else 0),
                ctypes.c_int32(_check_int32(self.nuisance_folds, "nuisance_folds")),
                nuis_bytes,
                ctypes.c_int32(use_cuda),
                ctypes.c_int32(gpu_id),
                ctypes.c_uint64(_check_uint64(self.seed, "seed")),
                ctypes.c_int32(_check_int32(self.num_threads, "num_threads")),
                ctypes.c_void_p(int(out_yh.ctypes.data)) if (out_yh is not None and nrow > 0) else ctypes.c_void_p(0),
                ctypes.c_void_p(int(out_wh.ctypes.data)) if (out_wh is not None and nrow > 0) else ctypes.c_void_p(0),
                ctypes.byref(new_handle),
            )
        )
        self._set_handle(new_handle)
        self.y_hat_ = out_yh
        self.w_hat_ = out_wh
        self._train_X_shape = (nrow, ncol)
        self._refresh_info()
        return self

    def predict(
        self,
        X: Any,
        *,
        return_std: bool = False,
        aggregation: Optional[str] = None,
        device: Optional[str] = None,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Predict CATE / uplift (and optionally Bayes-debiased BLB standard error)."""
        h = self._handle_box[0]
        if h is None:
            raise FalcataError("CausalForest/UpliftForest must be fitted before calling predict().")
        X_f32 = _as_float32_2d(X)
        nrow, ncol = X_f32.shape
        agg_id = -1
        if aggregation is not None:
            if aggregation not in _AGG_MAP:
                raise ValueError(f"aggregation must be one of {sorted(_AGG_MAP)}, got {aggregation!r}")
            agg_id = _AGG_MAP[aggregation]
        use_cuda, _ = _resolve_device(self.device_type if device is None else device, self.gpu_device_id)

        out_cate = np.empty(nrow, dtype=np.float64)
        out_std = np.empty(nrow, dtype=np.float64) if return_std else None
        _safe_call(
            _FLC_CAUSAL_FOREST_PREDICT(
                h,
                ctypes.c_void_p(int(X_f32.ctypes.data)) if nrow > 0 else ctypes.c_void_p(0),
                ctypes.c_int64(nrow),
                ctypes.c_int32(ncol),
                ctypes.c_int32(agg_id),
                ctypes.c_int32(use_cuda),
                ctypes.c_int32(int(self.num_threads)),
                ctypes.c_void_p(int(out_cate.ctypes.data)) if nrow > 0 else ctypes.c_void_p(0),
                ctypes.c_void_p(int(out_std.ctypes.data)) if (out_std is not None and nrow > 0) else ctypes.c_void_p(0),
            )
        )
        if return_std:
            assert out_std is not None
            return out_cate, out_std
        return out_cate

    def predict_interval(
        self,
        X: Any,
        *,
        alpha: float = 0.05,
        aggregation: Optional[str] = None,
        device: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict CATE with two-sided ``(1 - alpha)`` asymptotic confidence intervals natively."""
        h = self._handle_box[0]
        if h is None:
            raise FalcataError("CausalForest/UpliftForest must be fitted before calling predict_interval().")
        X_f32 = _as_float32_2d(X)
        nrow, ncol = X_f32.shape
        agg_id = -1
        if aggregation is not None:
            if aggregation not in _AGG_MAP:
                raise ValueError(f"aggregation must be one of {sorted(_AGG_MAP)}, got {aggregation!r}")
            agg_id = _AGG_MAP[aggregation]
        use_cuda, _ = _resolve_device(self.device_type if device is None else device, self.gpu_device_id)

        out_cate = np.empty(nrow, dtype=np.float64)
        out_lo = np.empty(nrow, dtype=np.float64)
        out_hi = np.empty(nrow, dtype=np.float64)
        _safe_call(
            _FLC_CAUSAL_FOREST_PREDICT_INTERVAL(
                h,
                ctypes.c_void_p(int(X_f32.ctypes.data)) if nrow > 0 else ctypes.c_void_p(0),
                ctypes.c_int64(nrow),
                ctypes.c_int32(ncol),
                ctypes.c_int32(agg_id),
                ctypes.c_double(float(alpha)),
                ctypes.c_int32(use_cuda),
                ctypes.c_int32(int(self.num_threads)),
                ctypes.c_void_p(int(out_cate.ctypes.data)) if nrow > 0 else ctypes.c_void_p(0),
                ctypes.c_void_p(int(out_lo.ctypes.data)) if nrow > 0 else ctypes.c_void_p(0),
                ctypes.c_void_p(int(out_hi.ctypes.data)) if nrow > 0 else ctypes.c_void_p(0),
            )
        )
        return out_cate, out_lo, out_hi

    def ate(
        self,
        X: Any,
        *,
        alpha: float = 0.05,
        aggregation: Optional[str] = None,
        device: Optional[str] = None,
    ) -> Tuple[float, float, float]:
        """Estimate Sample Average Treatment Effect (SATE) and its joint BLB confidence interval.

        Computes ``mean_{x in X} tau(x)`` and its two-sided ``(1 - alpha)`` confidence interval
        over fixed covariates ``X``. Unlike naive row-independent averages, cross-row correlations
        from shared trees and half-samples are accounted for exactly via joint per-tree influence
        functions.
        """
        h = self._handle_box[0]
        if h is None:
            raise FalcataError("CausalForest/UpliftForest must be fitted before calling ate().")
        X_f32 = _as_float32_2d(X)
        nrow, ncol = X_f32.shape
        agg_id = -1
        if aggregation is not None:
            if aggregation not in _AGG_MAP:
                raise ValueError(f"aggregation must be one of {sorted(_AGG_MAP)}, got {aggregation!r}")
            agg_id = _AGG_MAP[aggregation]
        use_cuda, _ = _resolve_device(self.device_type if device is None else device, self.gpu_device_id)

        out_ate = ctypes.c_double(0.0)
        out_se = ctypes.c_double(0.0)
        out_lo = ctypes.c_double(0.0)
        out_hi = ctypes.c_double(0.0)
        _safe_call(
            _FLC_CAUSAL_FOREST_ESTIMATE_ATE(
                h,
                ctypes.c_void_p(int(X_f32.ctypes.data)) if nrow > 0 else ctypes.c_void_p(0),
                ctypes.c_int64(nrow),
                ctypes.c_int32(ncol),
                ctypes.c_int32(agg_id),
                ctypes.c_double(float(alpha)),
                ctypes.c_int32(use_cuda),
                ctypes.c_int32(int(self.num_threads)),
                ctypes.byref(out_ate),
                ctypes.byref(out_se),
                ctypes.byref(out_lo),
                ctypes.byref(out_hi),
            )
        )
        return float(out_ate.value), float(out_lo.value), float(out_hi.value)

    def to_bytes(self) -> bytes:
        """Serialize this fitted forest to native FLCF binary bytes."""
        h = self._handle_box[0]
        if h is None:
            raise FalcataError("CausalForest/UpliftForest must be fitted before serialization.")
        req = ctypes.c_int64(0)
        _safe_call(_FLC_CAUSAL_FOREST_SAVE_TO_BUFFER(h, ctypes.c_int64(0), ctypes.byref(req), None))
        buf = ctypes.create_string_buffer(int(req.value))
        _safe_call(_FLC_CAUSAL_FOREST_SAVE_TO_BUFFER(h, ctypes.c_int64(req.value), ctypes.byref(req), buf))
        return buf.raw[: int(req.value)]

    @classmethod
    def from_bytes(cls, data: bytes, *, gpu_device_id: int = 0) -> "CausalForest":
        """Deserialize a forest from native FLCF binary bytes."""
        if not isinstance(data, (bytes, bytearray)):
            raise TypeError(f"Expected bytes, got {type(data).__name__}")
        gid = _check_int32(gpu_device_id, "gpu_device_id")
        if gid < 0:
            raise ValueError(f"gpu_device_id must be >= 0, got {gid}")
        obj = cls(gpu_device_id=gid)
        raw = bytes(data)
        new_handle = ctypes.c_void_p(0)
        _safe_call(
            _FLC_CAUSAL_FOREST_LOAD_FROM_BUFFER(
                raw,
                ctypes.c_int64(len(raw)),
                ctypes.c_int32(gid),
                ctypes.byref(new_handle),
            )
        )
        obj._set_handle(new_handle)
        obj._refresh_info()
        return obj

    def save(self, filename: Union[str, Path]) -> None:
        """Save this fitted forest to a native FLCF binary file."""
        h = self._handle_box[0]
        if h is None:
            raise FalcataError("CausalForest/UpliftForest must be fitted before saving.")
        path_bytes = os.fsencode(os.fspath(filename))
        if b"\x00" in path_bytes:
            raise ValueError("File path must not contain embedded NUL bytes.")
        _safe_call(_FLC_CAUSAL_FOREST_SAVE_TO_FILE(h, path_bytes))

    @classmethod
    def load(cls, filename: Union[str, Path], *, gpu_device_id: int = 0) -> "CausalForest":
        """Load a forest saved by :meth:`save`."""
        gid = _check_int32(gpu_device_id, "gpu_device_id")
        if gid < 0:
            raise ValueError(f"gpu_device_id must be >= 0, got {gid}")
        path_bytes = os.fsencode(os.fspath(filename))
        if b"\x00" in path_bytes:
            raise ValueError("File path must not contain embedded NUL bytes.")
        obj = cls(gpu_device_id=gid)
        new_handle = ctypes.c_void_p(0)
        _safe_call(
            _FLC_CAUSAL_FOREST_LOAD_FROM_FILE(
                path_bytes,
                ctypes.c_int32(gid),
                ctypes.byref(new_handle),
            )
        )
        obj._set_handle(new_handle)
        obj._refresh_info()
        return obj

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["_handle_box"] = [None]
        state["_finalizer"] = None
        state["_serialized_model"] = self.to_bytes() if self._handle_box[0] is not None else None
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        payload = state.pop("_serialized_model", None)
        self.__dict__.update(state)
        self._handle_box = [None]
        self._finalizer = None
        if payload is not None:
            new_handle = ctypes.c_void_p(0)
            _safe_call(
                _FLC_CAUSAL_FOREST_LOAD_FROM_BUFFER(
                    payload,
                    ctypes.c_int64(len(payload)),
                    ctypes.c_int32(int(self.gpu_device_id)),
                    ctypes.byref(new_handle),
                )
            )
            self._set_handle(new_handle)
            self._refresh_info()


class UpliftForest(CausalForest):
    """GPU-accelerated YDF-style Uplift Random Forest (KL, Euclidean, or Chi-Squared divergence).

    Convenience subclass of :class:`CausalForest` preconfigured with binary-treatment uplift
    divergence splitting (Rzepakowski & Jaroszewicz, 2012), ``orthogonalize=False``, and
    ``aggregation='tree_mean'``.
    """

    _estimator_type = "regressor"

    def __init__(
        self,
        *,
        n_estimators: int = 200,
        max_depth: int = 8,
        max_leaves: int = 64,
        max_bins: int = 255,
        min_samples_leaf: int = 10,
        min_treatment_leaf: int = 5,
        criterion: str = "kl",
        honest: bool = True,
        honest_fraction: float = 0.5,
        subsample_fraction: float = 0.5,
        colsample_fraction: float = 1.0,
        alpha_imbalance: float = 0.0,
        normalization_penalty: bool = False,
        ci_group_size: int = 2,
        aggregation: str = "tree_mean",
        device_type: str = "auto",
        gpu_device_id: int = 0,
        seed: int = 42,
        num_threads: int = 0,
    ) -> None:
        super().__init__(
            n_estimators=n_estimators,
            max_depth=max_depth,
            max_leaves=max_leaves,
            max_bins=max_bins,
            min_samples_leaf=min_samples_leaf,
            min_treatment_leaf=min_treatment_leaf,
            criterion=criterion,
            honest=honest,
            honest_fraction=honest_fraction,
            subsample_fraction=subsample_fraction,
            colsample_fraction=colsample_fraction,
            alpha_imbalance=alpha_imbalance,
            stabilize_splits=False,
            normalization_penalty=normalization_penalty,
            ci_group_size=ci_group_size,
            aggregation=aggregation,
            orthogonalize=False,
            device_type=device_type,
            gpu_device_id=gpu_device_id,
            seed=seed,
            num_threads=num_threads,
        )


def _compute_uplift_metrics_native(
    y_true: Any,
    uplift_pred: Any,
    treatment: Any,
    *,
    k: float = 0.3,
    normalize: bool = True,
    want_qini: bool = False,
    want_auuc: bool = False,
    want_uplift_k: bool = False,
) -> Tuple[float, float, float]:
    y = _as_float64_1d(y_true, "y_true")
    u = _as_float64_1d(uplift_pred, "uplift_pred")
    t = _as_float64_1d(treatment, "treatment")
    n = y.shape[0]
    if u.shape[0] != n or t.shape[0] != n:
        raise ValueError(f"Mismatched lengths: y={n}, uplift={u.shape[0]}, treatment={t.shape[0]}")
    if n == 0:
        raise ValueError("Inputs must be non-empty.")

    qini = ctypes.c_double(0.0)
    auuc = ctypes.c_double(0.0)
    uk = ctypes.c_double(0.0)
    _safe_call(
        _FLC_UPLIFT_METRICS(
            ctypes.c_void_p(int(y.ctypes.data)),
            ctypes.c_void_p(int(u.ctypes.data)),
            ctypes.c_void_p(int(t.ctypes.data)),
            ctypes.c_int64(n),
            ctypes.c_double(float(k)),
            ctypes.c_int32(1 if normalize else 0),
            ctypes.byref(qini) if want_qini else None,
            ctypes.byref(auuc) if want_auuc else None,
            ctypes.byref(uk) if want_uplift_k else None,
        )
    )
    return float(qini.value), float(auuc.value), float(uk.value)


def qini_auc_score(
    y_true: Any,
    uplift_pred: Any,
    treatment: Any,
    *,
    normalize: bool = True,
) -> float:
    """Compute the tie-invariant Qini score (area between the Qini curve and random baseline).

    Cumulative curves are evaluated at distinct predicted score thresholds so ties are strictly
    permutation-invariant and constant predictions score exactly ``0.0``. When ``normalize=True``
    (default), divides the excess Qini area by the total treated count ``N_t`` so the score is
    scale-invariant in sample size.
    """
    qini, _, _ = _compute_uplift_metrics_native(y_true, uplift_pred, treatment, normalize=normalize, want_qini=True)
    return qini


def auuc_score(
    y_true: Any,
    uplift_pred: Any,
    treatment: Any,
    *,
    normalize: bool = True,
) -> float:
    """Compute tie-invariant Area Under the Uplift Curve (AUUC).

    When ``normalize=True`` (default), subtracts the random-targeting baseline area so constant
    predictions score ``0.0`` and better-than-random targeting scores positively.
    """
    _, auuc, _ = _compute_uplift_metrics_native(y_true, uplift_pred, treatment, normalize=normalize, want_auuc=True)
    return auuc


def uplift_at_k(
    y_true: Any,
    uplift_pred: Any,
    treatment: Any,
    *,
    k: float = 0.3,
) -> float:
    """Compute tie-invariant empirical uplift ``E[Y|T=1] - E[Y|T=0]`` among the top ``k`` fraction.

    When the top-``k`` boundary falls inside a tie block, uses exact expected-value fractional
    inclusion across the tied rows for strict permutation invariance.
    """
    _, _, uk = _compute_uplift_metrics_native(y_true, uplift_pred, treatment, k=k, want_uplift_k=True)
    return uk
