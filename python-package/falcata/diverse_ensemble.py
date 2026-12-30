# coding: utf-8
"""Diverse-tree GPU ensembling, native C++ ensemble selection, and pruned single-Booster export."""

import copy
import ctypes
import dataclasses
import json
import operator
import os
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .basic import (
    Booster,
    Dataset,
    FalcataError,
    _add_link_offset,
    _c_str,
    _ConfigAliases,
    _device_values_to_numpy,
    _has_metal_predictor,
    _link_scale_offset,
    _log_info,
    _log_warning,
    _numpy_to_device_of,
    _offset_argument,
    _param_dict_to_str,
    _resolve_device_type,
    _safe_call,
    _validate_params_if_strict,
)
from .callback import early_stopping
from .cat_ctr import CatCTRPool, _encode_dataframe_for_ctr
from .compat import PANDAS_INSTALLED, _is_scipy_spmatrix, pd_DataFrame
from .engine import train as _train_booster
from .ensemble import (
    _FOCAL_OBJECTIVES,
    _MULTICLASS_OBJECTIVES,
    _VALID_METRIC_BINARY_AP,
    _VALID_METRIC_BINARY_FOCAL,
    _VALID_METRIC_BINARY_FOCAL_CALIBRATED,
    _VALID_METRIC_BINARY_LOGLOSS,
    _VALID_METRIC_BINARY_LOGLOSS_CALIBRATED,
    _VALID_METRIC_CROSS_ENTROPY,
    _VALID_METRIC_L2,
    GroupKFold,
    _select_multiclass_weights_or_shares,
    _stable_sigmoid,
    _validate_fold_ids_uint8,
    _validate_time_limit_sec,
    eval_oof_loss,
    merge_boosters,
    optimize_binary_threshold,
    rank_normalize_cols,
    select_and_merge_ensemble,
)
from .feature_pool import FeaturePool, parse_datetime_column_native
from .imbalance import (
    _POLICY_BALANCED_ROS,
    _POLICY_BALANCED_RUS,
    _POLICY_BALANCED_RUS_DYNAMIC,
    BalancedROS,
    BalancedRUS,
    Bootstrap,
    RowPolicy,
    Subsample,
    _row_policy_args,
    find_tomek_links_cv,
    imbalance_profile,
)
from .libpath import _LIB
from .neural_tabular import NeuralTabularModel
from .oblique import ObliquePool, compute_missing_summary
from .rff_kernel import RFFKernelModel
from .signed_magnitude import SignedMagnitude, train_signed_magnitude

__all__ = [
    "ModelSpec",
    "SelectionResult",
    "DiverseEnsemble",
    "default_diverse_specs",
    "imbalanced_diverse_specs",
    "select_ensemble_weights",
]

# the columns a parsed datetime column becomes, named __dt_<column>_<part>
_DATETIME_PARTS = ("days", "year", "month", "day", "dow", "doy")


@dataclass
class ModelSpec:
    """Configuration for one candidate model family in a :class:`DiverseEnsemble`.

    Parameters
    ----------
    name : str
        Family name reported in :meth:`DiverseEnsemble.selected_summary`.
    params : dict
        Parameter overrides on top of the ensemble's ``base_params`` (may set ``objective="focal"``).
    num_boost_round, early_stopping_rounds : int, optional
        Per-family overrides of the ensemble-wide defaults.
    oblique : bool
        Train on the ``ObliquePool``-augmented feature space.
    rows : BalancedRUS, BalancedROS, Subsample, Bootstrap, or None
        Row policy applied to this family's training rows inside every CV fold (binary only for
        RUS/ROS). Held-out rows are never resampled, so out-of-fold predictions, early stopping and
        the ensemble selector all see the original class distribution.
    tomek : bool
        Drop majority-class Tomek-link endpoints from this family's training rows
        (see :func:`falcata.find_tomek_links`).
    target_transform : str, optional
        Optional target transform for regression: ``"log1p"``, ``"asinh"``, ``"clip"``
        or ``"clip_excess"``.
        ``"asinh"`` fits ``asinh(y / scale)`` and ``"clip"`` fits ``min(max(y, lo), hi)``, both with
        L2 trees and for targets of any sign. Their predictions are not inverted. They are calibrated
        linearly against the original target on the out-of-fold rows of the other folds, so the
        selector, the merged model and :meth:`DiverseEnsemble.predict` all work in original units.
        ``"clip_excess"`` trains two models per fold, on ``a = min(max(y, -c), c)`` and on ``y - a``,
        and uses their sum as one candidate without calibration.
    target_transform_params : dict, optional
        Required parameters: ``{"scale": s}`` for ``"asinh"``, ``{"lo": a, "hi": b}`` for ``"clip"``
        and ``{"threshold": c}`` for ``"clip_excess"``.
    sparse_pruned : bool
        Mask out constant/trivial and ultra-sparse features (missing rate >=
        ``sparse_missing_threshold``) for this family only via native C++
        ``FLC_EnsembleSparseFeatureMask``.
    mask_interactions : bool
        Mask out synthetic pairwise ``FeaturePool`` interaction columns (retaining
        raw features, ``CatCTRPool``, group-by aggregations, frequency encodings,
        row summaries, and sparse SVD) on the shared ``Dataset`` for this family only.
    soft_labels : bool, optional
        Train this family with ``objective="cross_entropy"`` on labels that are probabilities in
        ``[0, 1]``. ``None`` (the default) follows ``DiverseEnsemble(soft_labels=...)``. The families
        of an ensemble share one target, so all of them must agree.
    signed_magnitude : SignedMagnitude or bool, optional
        Train a two-model signed regression candidate: an L2 model of ``|y|`` times a ``cross_entropy``
        model of the direction weighted by ``|y|``. ``True`` uses the default options.
    """

    name: str
    params: Dict[str, Any] = field(default_factory=dict)
    num_boost_round: Optional[int] = None
    oblique: bool = False
    early_stopping_rounds: Optional[int] = None
    rows: Optional[RowPolicy] = None
    tomek: bool = False
    target_transform: Optional[str] = None
    sparse_pruned: bool = False
    archetype: Optional[int] = None
    mask_interactions: bool = False
    soft_labels: Optional[bool] = None
    target_transform_params: Optional[Dict[str, float]] = None
    signed_magnitude: Union[SignedMagnitude, bool, None] = None

    def __post_init__(self) -> None:
        if self.signed_magnitude is True:
            self.signed_magnitude = SignedMagnitude()
        elif self.signed_magnitude is False:
            self.signed_magnitude = None
        if self.signed_magnitude is not None:
            if not isinstance(self.signed_magnitude, SignedMagnitude):
                raise TypeError(
                    "ModelSpec.signed_magnitude must be a SignedMagnitude, a bool or None, "
                    f"got {type(self.signed_magnitude).__name__}"
                )
            if self.rows is not None or self.tomek or self.target_transform is not None:
                raise ValueError("ModelSpec.signed_magnitude does not support rows, tomek or target_transform")
        if self.rows is not None and not isinstance(self.rows, (BalancedRUS, BalancedROS, Subsample, Bootstrap)):
            raise TypeError(
                f"ModelSpec.rows must be BalancedRUS, BalancedROS, Subsample, Bootstrap or None, "
                f"got {type(self.rows).__name__}"
            )
        if self.soft_labels is not None and not isinstance(self.soft_labels, (bool, np.bool_)):
            raise TypeError(f"ModelSpec.soft_labels must be True, False or None, got {self.soft_labels!r}")
        _target_transform_values(self)


# Parameters of the calibrated target transforms, in the order the C API expects them.
_TARGET_TRANSFORM_PARAM_NAMES: Dict[str, Tuple[str, ...]] = {
    "asinh": ("scale",),
    "clip": ("lo", "hi"),
    "clip_excess": ("threshold",),
}


def _target_transform_values(spec: ModelSpec) -> List[float]:
    """Return the transform parameters of ``spec`` in C API order, checked by ``FLC_EnsembleTransformTarget``."""
    if spec.target_transform not in (None, "log1p", *_TARGET_TRANSFORM_PARAM_NAMES):
        raise ValueError(
            f"ModelSpec.target_transform must be None or 'log1p', 'asinh', 'clip' or 'clip_excess', "
            f"got {spec.target_transform!r}"
        )
    names = _TARGET_TRANSFORM_PARAM_NAMES.get(spec.target_transform or "", ())
    given = dict(spec.target_transform_params or {})
    if set(given) != set(names):
        raise ValueError(
            f"ModelSpec.target_transform={spec.target_transform!r} takes target_transform_params {list(names)}, "
            f"got {sorted(given)}"
        )
    values = [float(given[k]) for k in names]
    if values:
        try:
            _safe_call(
                _LIB.FLC_EnsembleTransformTarget(
                    _c_str(str(spec.target_transform)),
                    (ctypes.c_double * len(values))(*values),
                    ctypes.c_int(len(values)),
                    None,
                    ctypes.c_int64(0),
                    None,
                )
            )
        except FalcataError as err:
            raise ValueError(str(err)) from err
    return values


@dataclass
class SelectionResult:
    """Result returned by :func:`select_ensemble_weights`."""

    method: str
    weights: np.ndarray
    intercept: float
    alpha: Optional[float]
    oof_metric: float
    prediction_space: str  # "raw" (margin/regression) or "prob" (probability space) or "rank"
    n_selected: int
    fit_time_s: float


def _build_fold_ids_native(
    n_rows: int,
    nfold: int,
    *,
    mode: int,
    shuffle: bool,
    seed: int,
    labels: Optional[np.ndarray] = None,
) -> np.ndarray:
    out_i32 = np.empty(n_rows, dtype=np.int32)
    lbl_ptr: Any = ctypes.c_void_p(0)
    if labels is not None:
        lbl_arr = np.ascontiguousarray(labels, dtype=np.float64).ravel()
        lbl_ptr = lbl_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    _safe_call(
        _LIB.FLC_BuildFoldIds(
            ctypes.c_int64(n_rows),
            ctypes.c_int32(nfold),
            ctypes.c_int(mode),
            ctypes.c_int(1 if shuffle else 0),
            ctypes.c_uint64(seed),
            lbl_ptr,
            ctypes.c_void_p(0),
            out_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
    )
    return out_i32


def _validate_l2_predict_kwargs(kwargs: Dict[str, Any]) -> None:
    unsupported = [
        k
        for k in ("pred_leaf", "pred_contrib", "pred_interactions", "num_iteration", "start_iteration")
        if kwargs.get(k) not in (None, False, 0)
    ]
    if unsupported:
        raise ValueError(f"predict() options {unsupported} are not supported when L2 residual stacking is active.")


class _CompressedL2Model:
    """Picklable wrapper when compress() runs on an L2-stacked DiverseEnsemble."""

    def __init__(
        self,
        *,
        task: str,
        sig_scale: float,
        l2_compressed: Any,
        l1_strided_booster: Booster,
        l2_surviving_weights: np.ndarray,
        l2_intercept: float,
        l2_top_col_indices: Sequence[int],
        n_surviving: int,
    ) -> None:
        self.task = task
        self.sig_scale = float(sig_scale)
        self.l2_compressed = l2_compressed
        self.l1_strided_booster = l1_strided_booster
        self.l2_surviving_weights = l2_surviving_weights
        self.l2_intercept = float(l2_intercept)
        self.l2_top_col_indices = list(l2_top_col_indices)
        self.n_surviving = int(n_surviving)

    def predict(self, X: Any, *, raw_score: bool = False, **kwargs: Any) -> np.ndarray:
        _validate_l2_predict_kwargs(kwargs)
        fam_raw = np.asarray(self.l1_strided_booster.predict(X, raw_score=True, **kwargs), dtype=np.float64).reshape(
            -1, self.n_surviving
        )
        fam_scaled = fam_raw * self.sig_scale if self.sig_scale != 1.0 else fam_raw
        z_l1 = fam_scaled @ self.l2_surviving_weights + self.l2_intercept
        x_top = (
            DiverseEnsemble._extract_l2_raw_cols(X, self.l2_top_col_indices)
            if self.l2_top_col_indices
            else np.empty((fam_scaled.shape[0], 0), dtype=np.float32)
        )
        m_test = DiverseEnsemble._assemble_l2_matrix(z_l1, fam_scaled, x_top)
        l2_kw = {k: v for k, v in kwargs.items() if k not in ("validate_features", "predict_disable_shape_check")}
        delta = np.asarray(self.l2_compressed.predict(m_test, raw_score=True, **l2_kw), dtype=np.float64).ravel()
        margin = (z_l1 / self.sig_scale if self.sig_scale != 1.0 else z_l1) + delta
        return _stable_sigmoid(self.sig_scale * margin) if (self.task == "binary" and not raw_score) else margin


def _eval_oof_loss(
    pred: np.ndarray,
    y: np.ndarray,
    *,
    task: str,
    space: str,
    metric: Optional[str] = None,
    sample_weight: Optional[np.ndarray] = None,
    soft_labels: bool = False,
) -> float:
    if soft_labels:
        metric = "cross_entropy"
    return eval_oof_loss(pred, y, task=task, space=space, metric=metric, sample_weight=sample_weight)


# Options that need two classes, or that objective="cross_entropy" ignores, with their neutral values.
_SOFT_LABEL_REFUSED_PARAMS: Dict[str, Tuple[Any, ...]] = {
    "is_unbalance": (False,),
    "scale_pos_weight": (1.0,),
    "focal_gamma": (0.0,),
    "focal_alpha": (-1.0,),
    "asl_gamma_neg": (0.0,),
    "binary_pos_margin": (0.0,),
    "rf_breiman_leaves": (False,),
    "sigmoid": (1.0,),
    "pos_bagging_fraction": (1.0,),
    "neg_bagging_fraction": (1.0,),
}
_SOFT_LABEL_OBJECTIVES = ("cross_entropy", "xentropy")
_SOFT_LABEL_SELECTORS = (
    "best",
    "mean",
    "prob_mean",
    "top_k",
    "caruana",
    "nn_ridge",
    "nn_ridge_simplex",
    "nn_logistic",
    "nn_logistic_simplex",
)


def _check_soft_label_params(params: Dict[str, Any], where: str) -> None:
    """Refuse the objectives and parameters that have no meaning for soft labels."""
    canon = _canonicalize_params(params)
    objective = canon.get("objective")
    if objective is not None and str(objective).strip().lower() not in _SOFT_LABEL_OBJECTIVES:
        raise ValueError(
            f"soft_labels=True trains objective='cross_entropy', but {where} sets objective={objective!r}; remove it."
        )
    if params.get("class_weight") is not None:
        raise ValueError(
            f"soft_labels=True does not support class_weight (set in {where}). Use sample weights instead."
        )
    metric = canon.get("metric") or ()
    names = metric.split(",") if isinstance(metric, str) else metric
    if any(str(m).strip().lower() not in ("", *_SOFT_LABEL_OBJECTIVES) for m in names):
        raise ValueError(f"soft_labels=True validates with metric='cross_entropy', but {where} sets metric={metric!r}.")
    for name, neutral in _SOFT_LABEL_REFUSED_PARAMS.items():
        value = canon.get(name)
        if value is None:
            continue
        if isinstance(value, str):
            value = _parse_bool_param(value) if isinstance(neutral[0], bool) else float(value)
        if (name == "focal_alpha" and float(value) < 0.0) or value in neutral:
            continue
        raise ValueError(
            f"soft_labels=True does not support {name} (set in {where}): it needs hard 0/1 classes, or "
            "objective='cross_entropy' ignores it. Use sample weights instead."
        )


def _check_soft_label_selector(method: str) -> None:
    if method not in _SOFT_LABEL_SELECTORS:
        reason = "is for regression" if method.startswith("pearson_") else "ranks hard 0/1 classes"
        raise ValueError(
            f"selector {method!r} {reason} and does not support soft labels; use one of {list(_SOFT_LABEL_SELECTORS)}."
        )


_ALIAS_TO_CANON_CACHE: Optional[Dict[str, str]] = None


def _canonicalize_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """Rewrite known Falcata/LightGBM parameter aliases to canonical keys (canonical key wins within a dict)."""
    global _ALIAS_TO_CANON_CACHE  # noqa: PLW0603
    if not params:
        return {}
    if _ALIAS_TO_CANON_CACHE is None:
        if _ConfigAliases.aliases is None:
            _ConfigAliases.aliases = _ConfigAliases._get_all_param_aliases()
        _ALIAS_TO_CANON_CACHE = {
            alias: canon for canon, alias_list in _ConfigAliases.aliases.items() for alias in alias_list
        }
    alias_to_canon = _ALIAS_TO_CANON_CACHE
    out: Dict[str, Any] = {}
    for k, v in params.items():
        canon = alias_to_canon.get(k, k)
        if k != canon:
            out[canon] = v
    for k, v in params.items():
        canon = alias_to_canon.get(k, k)
        if k == canon:
            out[canon] = v
    return out


_SPEC_IN_OBLIQUE = 1 << 0
_SPEC_IN_HAS_ROWS = 1 << 1
_SPEC_IN_TOMEK = 1 << 2
_SPEC_IN_SPARSE_PRUNED = 1 << 3
_SPEC_IN_MASK_INTERACTIONS = 1 << 4
_SPEC_IN_HAS_TARGET_TRANSFORM = 1 << 5
_SPEC_IN_LOG1P = 1 << 6
_SPEC_IN_SIGNED_MAGNITUDE = 1 << 7

_SPEC_OUT_IS_LINEAR = 1 << 0
_SPEC_OUT_IS_SPARSE_OBLIQUE = 1 << 1
_SPEC_OUT_HAS_ALT_REG_OBJ = 1 << 2
_SPEC_OUT_LINEAR_SPLIT_GAIN = 1 << 3
_SPEC_OUT_IS_OBLIVIOUS = 1 << 4
_SPEC_OUT_HAS_RF_BREIMAN_LEAVES = 1 << 5
_SPEC_OUT_FILTER_GBDT_PL = 1 << 6
_SPEC_OUT_FILTER_OBLIVIOUS = 1 << 7
_SPEC_OUT_GROUP_LOG1P = 1 << 8
_SPEC_OUT_GROUP_LINEAR = 1 << 9
_SPEC_OUT_GROUP_SPARSE_OBLIQUE = 1 << 10
_SPEC_OUT_GROUP_ALT_OBJ = 1 << 11
_SPEC_OUT_GROUP_NON_LINEAR = 1 << 12
_SPEC_OUT_SIGMOID_MISMATCH = 1 << 13
_SPEC_OUT_LOG1P_INVALID_REG_SQRT = 1 << 14
_SPEC_OUT_LOG1P_INVALID_OBJ = 1 << 15
_SPEC_OUT_GROUP_TRANSFORMED = 1 << 16
_SPEC_OUT_GROUP_SIGNED_MAGNITUDE = 1 << 17
_SPEC_OUT_UNSUPPORTED_PARAM = 1 << 18

_COMPAT_DISALLOW_GBDT_PL = 1 << 0
_COMPAT_DISALLOW_SPARSE_OBLIQUE = 1 << 1
_COMPAT_DISALLOW_OBLIVIOUS = 1 << 2
_COMPAT_HAS_MONOTONE_CONSTRAINTS = 1 << 3
_COMPAT_HAS_FIXED_WIDTH_PARAMS = 1 << 4

_MASK_IS_OBLIQUE = 1 << 0
_MASK_IS_SPARSE_PRUNED = 1 << 1
_MASK_IS_NO_INTERACTION = 1 << 2
_MASK_IS_SPARSE_OBLIQUE = 1 << 3
_MASK_IS_LINEAR = 1 << 4
_MASK_IS_LOG1P = 1 << 5
_MASK_INCLUDE_CTR = 1 << 6
_MASK_INCLUDE_FP = 1 << 7
_MASK_INCLUDE_NA = 1 << 8

_BOOSTING_KIND_NAMES = ("gbdt", "dart", "rf", "goss")


def _tri_state(val: Any) -> int:
    if isinstance(val, str) and val == "auto":
        return -1
    if val is True or (isinstance(val, np.bool_) and bool(val)):
        return 1
    return 0


def _planner_param_val(v: Any) -> Any:
    if v is None or isinstance(v, (str, bool)):
        out: Any = v
    elif isinstance(v, np.bool_):
        out = bool(v)
    elif isinstance(v, (int, np.integer)):
        out = int(v)
    elif isinstance(v, (float, np.floating)):
        fv = float(v)
        out = "nan" if np.isnan(fv) else ("inf" if fv > 0.0 else "-inf") if np.isinf(fv) else fv
    elif isinstance(v, np.ndarray):
        out = [1] if v.size > 0 else []
    elif isinstance(v, (list, tuple, set, frozenset)):
        out = [1] if len(v) > 0 else []
    elif isinstance(v, dict):
        out = {"_": 1} if len(v) > 0 else {}
    else:
        out = str(v)
    return out


def _planner_params_json(params: Optional[Dict[str, Any]]) -> str:
    if not params:
        return ""
    return json.dumps([[str(k), _planner_param_val(v)] for k, v in params.items()])


def _plan_auto_gating_native(request: Dict[str, Any], base_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Query native C++ ``FLC_EnsemblePlanAutoGating`` for auto-gating decisions and thresholds."""
    req_c = _c_str(json.dumps(request))
    base_c = _c_str(_planner_params_json(base_params)) if base_params else ctypes.c_void_p(0)
    buf_len = 4096
    out_len = ctypes.c_int64(0)
    buf = ctypes.create_string_buffer(buf_len)
    _safe_call(
        _LIB.FLC_EnsemblePlanAutoGating(
            req_c,
            base_c,
            ctypes.c_int64(buf_len),
            ctypes.byref(out_len),
            buf,
        )
    )
    if out_len.value > buf_len:
        buf_len = int(out_len.value)
        buf = ctypes.create_string_buffer(buf_len)
        _safe_call(
            _LIB.FLC_EnsemblePlanAutoGating(
                req_c,
                base_c,
                ctypes.c_int64(buf_len),
                ctypes.byref(out_len),
                buf,
            )
        )
    return json.loads(buf.value.decode("utf-8"))


def _classify_specs_native(
    specs: Sequence["ModelSpec"],
    base_params: Optional[Dict[str, Any]],
    *,
    task: str = "binary",
    default_device_type: str = "cpu",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Classify candidate specs and check base_params compatibility via native C++ ``FLC_EnsembleClassifySpecs``."""
    n = len(specs)
    base_c = _c_str(_planner_params_json(base_params)) if base_params else ctypes.c_void_p(0)
    out_arch = np.empty(n, dtype=np.int32)
    out_kind = np.empty(n, dtype=np.int32)
    out_sflags = np.empty(n, dtype=np.uint32)
    out_cflags = ctypes.c_uint32(0)
    if n > 0:
        name_bytes = [sp.name.encode("utf-8") for sp in specs]
        param_bytes = [_planner_params_json(sp.params).encode("utf-8") for sp in specs]
        names_arr = (ctypes.c_char_p * n)(*name_bytes)
        params_arr = (ctypes.c_char_p * n)(*param_bytes)
        exp_arch = np.array([-1 if sp.archetype is None else int(sp.archetype) for sp in specs], dtype=np.int32)
        in_flags = np.array(
            [
                (_SPEC_IN_OBLIQUE if sp.oblique else 0)
                | (_SPEC_IN_HAS_ROWS if sp.rows is not None else 0)
                | (_SPEC_IN_TOMEK if sp.tomek else 0)
                | (_SPEC_IN_SPARSE_PRUNED if sp.sparse_pruned else 0)
                | (_SPEC_IN_MASK_INTERACTIONS if sp.mask_interactions else 0)
                | (_SPEC_IN_HAS_TARGET_TRANSFORM if sp.target_transform is not None else 0)
                | (_SPEC_IN_LOG1P if sp.target_transform == "log1p" else 0)
                | (_SPEC_IN_SIGNED_MAGNITUDE if getattr(sp, "signed_magnitude", None) is not None else 0)
                for sp in specs
            ],
            dtype=np.uint32,
        )
        names_ptr: Any = names_arr
        params_ptr: Any = params_arr
        exp_ptr: Any = exp_arch.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        in_ptr: Any = in_flags.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
        arch_ptr: Any = out_arch.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        kind_ptr: Any = out_kind.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        sflags_ptr: Any = out_sflags.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
    else:
        names_ptr = ctypes.c_void_p(0)
        params_ptr = ctypes.c_void_p(0)
        exp_ptr = ctypes.c_void_p(0)
        in_ptr = ctypes.c_void_p(0)
        arch_ptr = ctypes.c_void_p(0)
        kind_ptr = ctypes.c_void_p(0)
        sflags_ptr = ctypes.c_void_p(0)
    _safe_call(
        _LIB.FLC_EnsembleClassifySpecs(
            _c_str(task),
            _c_str(default_device_type),
            base_c,
            ctypes.c_int(n),
            names_ptr,
            params_ptr,
            exp_ptr,
            in_ptr,
            arch_ptr,
            kind_ptr,
            sflags_ptr,
            ctypes.byref(out_cflags),
        )
    )
    return out_arch, out_kind, out_sflags, int(out_cflags.value)


def _build_spec_feature_masks_native(
    *,
    n_raw: int,
    n_after_ctr: int,
    n_after_fp_inter: int,
    n_after_fp: int,
    n_after_oblique: int,
    n_total_cols: int,
    spec_mask_flags: Sequence[int],
    sparse_mask: Optional[np.ndarray] = None,
    oblique_uses_orig_num: bool = False,
    fp_num_groupby: int = 0,
    fp_groupby_stride: int = 0,
) -> Tuple[np.ndarray, bool]:
    """Build the unified ``(num_specs, n_total_cols)`` uint8 feature mask matrix via C++."""
    num_specs = len(spec_mask_flags)
    flags_arr = np.ascontiguousarray(np.asarray(spec_mask_flags, dtype=np.uint32))
    out_i8 = np.empty((num_specs, n_total_cols), dtype=np.int8)
    any_masked = ctypes.c_int(0)
    sp_ptr: Any = ctypes.c_void_p(0)
    sp_len = 0
    sp_arr: Optional[np.ndarray] = None
    if sparse_mask is not None and sparse_mask.size > 0:
        sp_arr = np.ascontiguousarray(np.asarray(sparse_mask, dtype=np.int8).ravel()[:n_total_cols])
        sp_len = int(sp_arr.size)
        sp_ptr = sp_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))
    _safe_call(
        _LIB.FLC_EnsembleBuildSpecFeatureMasks(
            ctypes.c_int(int(n_raw)),
            ctypes.c_int(int(n_after_ctr)),
            ctypes.c_int(int(n_after_fp_inter)),
            ctypes.c_int(int(n_after_fp)),
            ctypes.c_int(int(n_after_oblique)),
            ctypes.c_int(int(n_total_cols)),
            sp_ptr,
            ctypes.c_int(sp_len),
            ctypes.c_int(1 if oblique_uses_orig_num else 0),
            ctypes.c_int(int(fp_num_groupby)),
            ctypes.c_int(int(fp_groupby_stride)),
            ctypes.c_int(num_specs),
            flags_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if num_specs > 0 else ctypes.c_void_p(0),
            out_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))
            if (num_specs > 0 and n_total_cols > 0)
            else ctypes.c_void_p(0),
            ctypes.byref(any_masked),
        )
    )
    return out_i8.view(np.uint8), bool(any_masked.value)


def _resolve_boosting_kind(base_params: Dict[str, Any], spec_params: Dict[str, Any]) -> str:
    """Resolve canonical boosting type via native C++ ``FLC_EnsembleClassifySpecs``."""
    _, kinds, _, _ = _classify_specs_native(
        [ModelSpec("", dict(spec_params))], base_params, task="binary", default_device_type="cpu"
    )
    k = int(kinds[0])
    if 0 <= k < len(_BOOSTING_KIND_NAMES):
        return _BOOSTING_KIND_NAMES[k]
    merged = _canonicalize_params(base_params)
    merged.update(_canonicalize_params(spec_params))
    return str(merged.get("boosting", "gbdt")).strip().lower()


def _rank_normalize_cols(mat: np.ndarray, *, num_threads: int = 0) -> np.ndarray:
    """Tie-aware average-rank normalization to [0, 1] per column via native C++ ``FLC_RankNormalizeCols``."""
    return rank_normalize_cols(mat, num_threads=num_threads)


def _score_stage1_oof_native(
    oof: np.ndarray,
    y: np.ndarray,
    *,
    task: str,
    selector: str,
    sigmoid: float = 1.0,
    num_threads: int = 0,
    class_shares: bool = False,
) -> np.ndarray:
    """Evaluate Stage-1 OOF losses across all M candidate families natively in OpenMP C++."""
    oof_arr = np.ascontiguousarray(oof, dtype=np.float64)
    y_arr = np.ascontiguousarray(y, dtype=np.float64).ravel()
    if task == "multiclass":
        if oof_arr.ndim != 3:
            raise ValueError(f"multiclass Stage-1 OOF must be 3-D, got {oof_arr.shape}")
        n_rows, n_models, n_classes = oof_arr.shape
        metric_kind = 6 if class_shares else 4
    else:
        if oof_arr.ndim != 2:
            raise ValueError(f"scalar Stage-1 OOF must be 2-D, got {oof_arr.shape}")
        n_rows, n_models = oof_arr.shape
        n_classes = 1
        if task == "regression":
            metric_kind = 0
        elif selector in ("pr_auc_blend", "caruana_pr_auc", "caruana_pr_auc_calibrated"):
            metric_kind = 3
        elif selector in ("best", "top_k", "mean", "prob_mean", "nn_logistic_simplex", "caruana"):
            metric_kind = 1
        else:
            # For binary calibrating/ranking selectors, score with exact tie-aware 1 - ROC-AUC so
            # shifted/miscalibrated families (RUS, ROS, ASL, LDAM, Focal, RF) compete fairly on
            # ranking quality before Stage-2 calibration / stacking.
            metric_kind = 2
    out_losses = np.empty(n_models, dtype=np.float64)
    _safe_call(
        _LIB.FLC_EnsembleScoreStage1OOF(
            oof_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            y_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_void_p(0),
            ctypes.c_int64(n_rows),
            ctypes.c_int(n_models),
            ctypes.c_int(n_classes),
            ctypes.c_int(metric_kind),
            ctypes.c_double(float(sigmoid)),
            ctypes.c_int(int(num_threads)),
            out_losses.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    )
    return out_losses


def _select_diverse_top_k_native(
    oof_losses: Union[Sequence[float], np.ndarray],
    archetype_ids: Optional[Union[Sequence[int], np.ndarray]],
    top_k: int,
    *,
    min_per_archetype: int = 1,
) -> np.ndarray:
    """Call native C++ ``FLC_EnsembleSelectDiverseTopK`` for Stage-1 -> Stage-2 successive halving."""
    losses_arr = np.ascontiguousarray(np.asarray(oof_losses, dtype=np.float64).ravel())
    n_fam = int(losses_arr.size)
    if n_fam < 1 or n_fam > _INT32_MAX:
        raise ValueError(f"oof_losses length must lie in [1, {_INT32_MAX}], got {n_fam}")
    top_k_i = operator.index(top_k)
    min_a_i = operator.index(min_per_archetype)
    if top_k_i < 1 or top_k_i > _INT32_MAX:
        raise ValueError(f"top_k must lie in [1, {_INT32_MAX}], got {top_k_i}")
    if min_a_i < 0 or min_a_i > _INT32_MAX:
        raise ValueError(f"min_per_archetype must lie in [0, {_INT32_MAX}], got {min_a_i}")
    arch_ptr: Any = ctypes.c_void_p(0)
    arch_arr: Optional[np.ndarray] = None
    if archetype_ids is not None:
        arch_arr = np.ascontiguousarray(np.asarray(archetype_ids, dtype=np.int32).ravel())
        if arch_arr.size != n_fam:
            raise ValueError(f"archetype_ids length ({arch_arr.size}) != n_families ({n_fam})")
        arch_ptr = arch_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    eff_k = min(top_k_i, n_fam)
    out_idx = np.empty(eff_k, dtype=np.int32)
    out_n = ctypes.c_int(0)
    _safe_call(
        _LIB.FLC_EnsembleSelectDiverseTopK(
            ctypes.c_int(n_fam),
            losses_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            arch_ptr,
            ctypes.c_int(eff_k),
            ctypes.c_int(min_a_i),
            out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(out_n),
        )
    )
    return out_idx[: int(out_n.value)].copy()


def _spec_archetype_id(sp: "ModelSpec", base_params: Dict[str, Any]) -> int:
    """Resolve structural archetype ID via native C++ ``FLC_EnsembleClassifySpecs``."""
    archs, _, _, _ = _classify_specs_native([sp], base_params)
    return int(archs[0])


def _specs_from_native_json(raw_json: str) -> List[ModelSpec]:
    """Decode the C++ family catalog JSON into :class:`ModelSpec` objects."""
    specs: List[ModelSpec] = []
    for fam in json.loads(raw_json):
        ratio: Union[float, str] = "auto" if fam["row_param"] <= 0 else float(fam["row_param"])
        rows: Optional[RowPolicy] = None
        if fam["row_policy"] == _POLICY_BALANCED_RUS:
            rows = BalancedRUS(ratio=ratio, dynamic=False)
        elif fam["row_policy"] == _POLICY_BALANCED_RUS_DYNAMIC:
            rows = BalancedRUS(ratio=ratio, dynamic=True)
        elif fam["row_policy"] == _POLICY_BALANCED_ROS:
            rows = BalancedROS(ratio=ratio, stochastic=bool(fam["row_stochastic"]))
        specs.append(
            ModelSpec(
                name=fam["name"],
                params=dict(fam["params"]),
                num_boost_round=None if fam["num_boost_round"] < 0 else int(fam["num_boost_round"]),
                oblique=bool(fam.get("oblique", False)),
                early_stopping_rounds=None if fam["early_stopping_rounds"] < 0 else int(fam["early_stopping_rounds"]),
                rows=rows,
                tomek=bool(fam["tomek"]),
                target_transform=fam.get("target_transform") or None,
                sparse_pruned=bool(fam.get("sparse_pruned", False)),
                mask_interactions=bool(fam.get("mask_interactions", False)),
                archetype=(int(fam["archetype"]) if "archetype" in fam else None),
            )
        )
    return specs


_REG_L2_OBJ_NAMES = frozenset(
    {"regression", "regression_l2", "l2", "mean_squared_error", "mse", "l2_root", "root_mean_squared_error", "rmse"}
)


def _canonical_reg_obj(obj: Any) -> str:
    s = str(obj).strip().lower()
    return "regression" if s in _REG_L2_OBJ_NAMES else s


def _has_alt_regression_objective(sp: "ModelSpec", base_params: Dict[str, Any], task: str) -> bool:
    """Return True if a regression ModelSpec overrides ``objective`` away from ``base_params`` (via C++)."""
    _, _, sflags, _ = _classify_specs_native([sp], base_params, task=task)
    return bool(int(sflags[0]) & _SPEC_OUT_HAS_ALT_REG_OBJ)


def _host_or_device_f64(pred: Any) -> Any:
    """Return a device array (the answer to a device input) as it is, anything else as float64 NumPy."""
    return pred if hasattr(pred, "__cuda_array_interface__") else np.asarray(pred, dtype=np.float64)


def _validate_hybrid_predict_kwargs(kwargs: Dict[str, Any], *, context: str) -> None:
    unsupported = [
        k
        for k in ("pred_leaf", "pred_contrib", "pred_interactions", "num_iteration", "start_iteration")
        if kwargs.get(k) not in (None, False, 0)
    ]
    if unsupported:
        raise ValueError(f"predict() options {unsupported} are not supported when {context} are active.")


def _parse_bool_param(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in ("1", "true", "yes", "on")
    return bool(val)


def _is_multiclass_forest_spec(spec: ModelSpec, base_params: Dict[str, Any]) -> bool:
    """Whether the raw outputs of a family are the class shares of a random forest."""
    own = {k: v for k, v in _canonicalize_params(spec.params).items() if v is not None}
    objective = {**_canonicalize_params(base_params), **own}.get("objective", "multiclass")
    return str(objective).strip().lower() in _MULTICLASS_OBJECTIVES and _resolve_boosting_kind(base_params, own) == "rf"


def _is_linear_spec(sp: "ModelSpec", base_params: Dict[str, Any]) -> bool:
    _, _, sflags, _ = _classify_specs_native([sp], base_params)
    return bool(int(sflags[0]) & _SPEC_OUT_IS_LINEAR)


def _is_sparse_oblique_spec(sp: "ModelSpec", base_params: Dict[str, Any]) -> bool:
    _, _, sflags, _ = _classify_specs_native([sp], base_params)
    return bool(int(sflags[0]) & _SPEC_OUT_IS_SPARSE_OBLIQUE)


def _has_nonfinite_inf(X: Any) -> bool:
    """Return True if X contains any +/-inf value (NaN is allowed and returns False)."""
    if PANDAS_INSTALLED and isinstance(X, pd_DataFrame):
        import pandas as pd  # noqa: PLC0415

        for col in X.columns:
            dt = X[col].dtype
            if pd.api.types.is_float_dtype(dt):
                arr = X[col].to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
                if np.isinf(arr).any():
                    return True
        return False
    if _is_scipy_spmatrix(X):
        data = X.data
        return bool(np.issubdtype(data.dtype, np.floating) and np.isinf(data).any())
    arr = np.asarray(X)
    return bool(np.issubdtype(arr.dtype, np.floating) and np.isinf(arr).any())


def _resolve_diverse_device_type(device_type: Any) -> str:
    """Resolve ``device_type`` via native C API ``FLC_ResolveDeviceType``."""
    return _resolve_device_type(device_type)


def _resolve_spec_device_native(requested_device: Any, spec_params: Dict[str, Any]) -> str:
    """Resolve effective device for a single family/spec via native C API ``FLC_EnsembleResolveSpecDevice``."""
    req = "" if requested_device is None else str(requested_device)
    pstr = _param_dict_to_str(spec_params)
    out_len = ctypes.c_int64(0)
    _safe_call(
        _LIB.FLC_EnsembleResolveSpecDevice(
            _c_str(req),
            _c_str(pstr),
            ctypes.c_int64(0),
            ctypes.byref(out_len),
            None,
        )
    )
    buf = ctypes.create_string_buffer(int(out_len.value))
    _safe_call(
        _LIB.FLC_EnsembleResolveSpecDevice(
            _c_str(req),
            _c_str(pstr),
            ctypes.c_int64(out_len.value),
            ctypes.byref(out_len),
            buf,
        )
    )
    return buf.value.decode("utf-8")


def _resolve_compat_device_args(
    canon_base: Dict[str, Any], default_device_type: Optional[str]
) -> Tuple[Dict[str, Any], str]:
    eff_default = _resolve_diverse_device_type(default_device_type)
    dev_aliases = _ConfigAliases.get("device_type")
    resolved_base = canon_base
    for k, v in canon_base.items():
        if k in dev_aliases and isinstance(v, str) and v.strip().lower() == "auto":
            if resolved_base is canon_base:
                resolved_base = dict(canon_base)
            resolved_base[k] = _resolve_diverse_device_type(v)
    return resolved_base, eff_default


def _base_params_disallow_gbdt_pl(canon_base: Dict[str, Any], default_device_type: Optional[str]) -> bool:
    """Return True when base_params set any option rejected by linear_split_gain=true in C++ Config."""
    resolved_base, eff_default = _resolve_compat_device_args(canon_base, default_device_type)
    _, _, _, cflags = _classify_specs_native([], resolved_base, default_device_type=eff_default)
    return bool(cflags & _COMPAT_DISALLOW_GBDT_PL)


def _base_params_disallow_sparse_oblique(canon_base: Dict[str, Any], default_device_type: Optional[str]) -> bool:
    """Return True when base_params set any option rejected by split_axis=sparse_oblique in C++ Config."""
    resolved_base, eff_default = _resolve_compat_device_args(canon_base, default_device_type)
    _, _, _, cflags = _classify_specs_native([], resolved_base, default_device_type=eff_default)
    return bool(cflags & _COMPAT_DISALLOW_SPARSE_OBLIQUE)


def _extract_numeric_for_rff(
    X: Any,
    num_cols: Sequence[Any],
    promoted_vocabs: Optional[Dict[Any, List[Any]]] = None,
    num_positions: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Extract contiguous float32 numeric matrix for RFFKernelModel from DataFrame, ndarray, or sparse matrix."""
    vocabs = promoted_vocabs or {}
    if PANDAS_INSTALLED and isinstance(X, pd_DataFrame):
        has_cat = any(str(X[c].dtype) == "category" for c in num_cols)
        if not has_cat:
            return np.ascontiguousarray(X[list(num_cols)].to_numpy(dtype=np.float32, na_value=np.nan))
        cols_out: List[np.ndarray] = []
        for c in num_cols:
            s = X[c]
            if str(s.dtype) == "category":
                if c not in vocabs:
                    raise FalcataError(f"Missing fitted category vocabulary for promoted column {c!r}.")
                if list(s.cat.categories) != vocabs[c]:
                    s = s.cat.set_categories(vocabs[c])
                codes = s.cat.codes.to_numpy()
                arr = codes.astype(np.float32, copy=True)
                if len(codes) > 0:
                    neg = codes < 0
                    if neg.any():
                        arr[neg] = np.nan
                cols_out.append(arr)
            else:
                cols_out.append(s.to_numpy(dtype=np.float32, na_value=np.nan))
        return np.ascontiguousarray(np.column_stack(cols_out), dtype=np.float32)
    idx_list = [int(i) for i in (num_positions if num_positions is not None else num_cols)]
    if _is_scipy_spmatrix(X):
        raise ValueError("RFFKernelModel requires dense numeric input; scipy.sparse matrices are not supported.")
    arr = np.asarray(X)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D input for RFF kernel prediction, got shape {arr.shape}")
    return np.ascontiguousarray(arr[:, idx_list], dtype=np.float32)


def _extract_neural_inputs(
    X: Any,
    num_cols: Sequence[Any],
    cat_cols: Sequence[Any],
    promoted_vocabs: Optional[Dict[Any, List[Any]]] = None,
    cat_vocabs: Optional[Dict[Any, List[Any]]] = None,
    num_positions: Optional[Sequence[int]] = None,
    cat_positions: Optional[Sequence[int]] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Extract contiguous (float32 X_num, int32 X_cat) matrices for NeuralTabularModel."""
    X_num: Optional[np.ndarray] = None
    if num_cols:
        X_num = _extract_numeric_for_rff(X, num_cols, promoted_vocabs, num_positions=num_positions)
    X_cat: Optional[np.ndarray] = None
    if cat_cols:
        vocabs = cat_vocabs or {}
        if PANDAS_INSTALLED and isinstance(X, pd_DataFrame):
            import pandas as _pd  # noqa: PLC0415

            c_out: List[np.ndarray] = []
            for c in cat_cols:
                s = X[c]
                if str(s.dtype) == "category":
                    if c in vocabs and list(s.cat.categories) != vocabs[c]:
                        s = s.cat.set_categories(vocabs[c])
                    codes = s.cat.codes.to_numpy(dtype=np.int32, copy=True)
                    c_out.append(codes)
                elif c in vocabs:
                    codes = _pd.Categorical(s, categories=vocabs[c]).codes.astype(np.int32, copy=True)
                    c_out.append(codes)
                else:
                    vals = _pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
                    codes = np.where(np.isfinite(vals) & (vals >= 0.0), np.rint(vals), -1.0).astype(np.int32)
                    c_out.append(codes)
            X_cat = np.ascontiguousarray(np.column_stack(c_out), dtype=np.int32)
        else:
            if _is_scipy_spmatrix(X):
                raise ValueError("NeuralTabularModel requires dense inputs; scipy.sparse matrices are not supported.")
            arr = np.asarray(X)
            if arr.ndim != 2:
                raise ValueError(f"Expected 2-D input for NeuralTabularModel, got shape {arr.shape}")
            c_idx = [int(i) for i in (cat_positions if cat_positions is not None else cat_cols)]
            sub = arr[:, c_idx].astype(np.float64, copy=False)
            X_cat = np.ascontiguousarray(np.where(np.isfinite(sub) & (sub >= 0.0), np.rint(sub), -1.0).astype(np.int32))
    return X_num, X_cat


def _predict_neural_models(
    models: Sequence[NeuralTabularModel],
    X_num: Optional[np.ndarray],
    X_cat: Optional[np.ndarray],
    *,
    raw_score: bool,
    num_threads: Optional[int],
) -> np.ndarray:
    """Average repeated-CV NeuralTabularModel margins (matching OOF aggregation), then transform if requested."""
    if len(models) == 1:
        return models[0].predict(X_num, X_cat, raw_score=raw_score, device_type="auto", num_threads=num_threads)
    acc = np.asarray(
        models[0].predict(X_num, X_cat, raw_score=True, device_type="auto", num_threads=num_threads),
        dtype=np.float64,
    ).copy()
    for m in models[1:]:
        acc += np.asarray(
            m.predict(X_num, X_cat, raw_score=True, device_type="auto", num_threads=num_threads),
            dtype=np.float64,
        )
    acc /= float(len(models))
    if not raw_score:
        if models[0].task == "binary":
            return _stable_sigmoid(acc)
        if models[0].task == "multiclass":
            return _softmax_rows_stable(acc)
    return acc


def _softmax_rows_stable(logits: Any) -> Any:
    mod = type(logits).__module__
    if mod.startswith("torch"):
        import torch  # noqa: PLC0415

        return torch.softmax(logits.to(dtype=torch.float64), dim=1)
    if mod.startswith("cupy"):
        import cupy  # noqa: PLC0415

        z = cupy.asarray(logits, dtype=cupy.float64)
        z_shift = z - cupy.max(z, axis=1, keepdims=True)
        ez = cupy.exp(z_shift)
        return ez / cupy.sum(ez, axis=1, keepdims=True)
    z = np.asarray(logits, dtype=np.float64)
    z_shift = z - np.max(z, axis=1, keepdims=True)
    ez = np.exp(z_shift)
    return ez / np.sum(ez, axis=1, keepdims=True)


class _CompressedLinearHybrid:
    """Picklable wrapper when compress() runs on a mixed linear_tree, log1p-target, RFF, and/or Neural ensemble."""

    def __init__(
        self,
        *,
        task: str,
        sig_scale: float,
        primary_compressed: Optional[Any],
        linear_booster: Optional[Booster] = None,
        linear_clip_bounds: Optional[Tuple[float, float]] = None,
        log_target_entries: Sequence[Tuple[Any, float, float, float, float]] = (),
        rff_model: Optional[RFFKernelModel] = None,
        rff_weight: float = 0.0,
        rff_num_cols: Optional[Sequence[Any]] = None,
        rff_num_positions: Optional[Sequence[int]] = None,
        rff_n_raw_features: Optional[int] = None,
        rff_promoted_vocabs: Optional[Dict[Any, List[Any]]] = None,
        neural_model: Optional[NeuralTabularModel] = None,
        neural_models: Optional[Sequence[NeuralTabularModel]] = None,
        neural_weight: float = 0.0,
        neural_entries: Optional[Sequence[Tuple[Sequence[NeuralTabularModel], float]]] = None,
        neural_num_cols: Optional[Sequence[Any]] = None,
        neural_num_positions: Optional[Sequence[int]] = None,
        neural_cat_cols: Optional[Sequence[Any]] = None,
        neural_cat_positions: Optional[Sequence[int]] = None,
        neural_cat_vocabs: Optional[Dict[Any, List[Any]]] = None,
        fallback_intercept: float = 0.0,
        class_intercepts: Optional[np.ndarray] = None,
    ) -> None:
        self.task = task
        self.sig_scale = float(sig_scale)
        self.primary_compressed = primary_compressed
        self.linear_booster = linear_booster
        self.linear_clip_bounds = linear_clip_bounds
        self.log_target_entries = list(log_target_entries)
        self.rff_model = rff_model
        self.rff_weight = float(rff_weight)
        self.rff_num_cols = list(rff_num_cols) if rff_num_cols is not None else None
        self.rff_num_positions = list(rff_num_positions) if rff_num_positions is not None else None
        self.rff_n_raw_features = rff_n_raw_features
        self.rff_promoted_vocabs = dict(rff_promoted_vocabs) if rff_promoted_vocabs is not None else {}
        self.neural_model = neural_model
        self.neural_models = (
            list(neural_models) if neural_models is not None else ([neural_model] if neural_model is not None else [])
        )
        self.neural_weight = float(neural_weight)
        if neural_entries is not None:
            self.neural_entries: List[Tuple[List[NeuralTabularModel], float]] = [
                (list(ms), float(w)) for ms, w in neural_entries if ms and float(w) != 0.0
            ]
        elif self.neural_models and self.neural_weight != 0.0:
            self.neural_entries = [(self.neural_models, self.neural_weight)]
        else:
            self.neural_entries = []
        self.neural_num_cols = list(neural_num_cols) if neural_num_cols is not None else []
        self.neural_num_positions = list(neural_num_positions) if neural_num_positions is not None else None
        self.neural_cat_cols = list(neural_cat_cols) if neural_cat_cols is not None else []
        self.neural_cat_positions = list(neural_cat_positions) if neural_cat_positions is not None else None
        self.neural_cat_vocabs = dict(neural_cat_vocabs) if neural_cat_vocabs is not None else {}
        self.fallback_intercept = float(fallback_intercept)
        self.class_intercepts = np.asarray(class_intercepts, dtype=np.float64) if class_intercepts is not None else None

    def predict(self, X: Any, *, raw_score: bool = False, **kwargs: Any) -> np.ndarray:
        log_entries = getattr(self, "log_target_entries", ())
        rff_m = getattr(self, "rff_model", None)
        rff_w = float(getattr(self, "rff_weight", 0.0))
        has_rff = rff_m is not None and rff_w != 0.0
        nt_entries: List[Tuple[List[NeuralTabularModel], float]] = list(getattr(self, "neural_entries", ()))
        if not nt_entries:
            nt_m = getattr(self, "neural_model", None)
            nt_w = float(getattr(self, "neural_weight", 0.0))
            if nt_m is not None and nt_w != 0.0:
                nt_entries = [(list(getattr(self, "neural_models", None) or [nt_m]), nt_w)]
        has_nt = bool(nt_entries)
        if log_entries or self.linear_booster is not None or has_rff or has_nt:
            ctx = (
                "RFF/Neural hybrid models"
                if (has_rff or has_nt) and self.linear_booster is None and not log_entries
                else (
                    "log1p-target regression models"
                    if log_entries and self.linear_booster is None and not has_rff and not has_nt
                    else "hybrid linear_tree/log1p/RFF/Neural models"
                )
            )
            _validate_hybrid_predict_kwargs(kwargs, context=ctx)
        lin_kw = {k: v for k, v in kwargs.items() if k in ("num_threads", "predict_disable_shape_check")}
        margin: Optional[np.ndarray] = None
        if self.primary_compressed is not None:
            margin = np.asarray(self.primary_compressed.predict(X, raw_score=True, **kwargs), dtype=np.float64)
        if self.linear_booster is not None:
            m_lin = np.asarray(self.linear_booster.predict(X, raw_score=True, **lin_kw), dtype=np.float64)
            clip_b = getattr(self, "linear_clip_bounds", None)
            if clip_b is not None:
                m_lin = np.clip(m_lin, clip_b[0], clip_b[1])
            margin = m_lin if margin is None else (margin + m_lin)
        for comp_log, w_log, smearing, z_lo, z_hi in log_entries:
            z_hat = np.asarray(comp_log.predict(X, raw_score=True, **kwargs), dtype=np.float64)
            y_log_inv = w_log * (np.exp(np.clip(z_hat, z_lo, z_hi)) * smearing - 1.0)
            margin = y_log_inv if margin is None else (margin + y_log_inv)
        if has_rff or has_nt:
            expected_raw = getattr(self, "rff_n_raw_features", None)
            if (
                expected_raw is not None
                and hasattr(X, "shape")
                and len(X.shape) == 2
                and int(X.shape[1]) != expected_raw
            ):
                raise ValueError(
                    f"The number of features in data ({int(X.shape[1])}) is not the same as it was in training data "
                    f"({expected_raw})."
                )
        if has_rff:
            rff_cols = getattr(self, "rff_num_cols", None)
            assert rff_cols is not None
            assert rff_m is not None
            X_rff = _extract_numeric_for_rff(
                X,
                rff_cols,
                getattr(self, "rff_promoted_vocabs", None),
                num_positions=getattr(self, "rff_num_positions", None),
            )
            rff_pred = rff_w * rff_m.predict(X_rff, raw_score=True, num_threads=kwargs.get("num_threads"))
            margin = rff_pred if margin is None else (margin + rff_pred)
        if has_nt:
            X_nt_num, X_nt_cat = _extract_neural_inputs(
                X,
                getattr(self, "neural_num_cols", ()),
                getattr(self, "neural_cat_cols", ()),
                getattr(self, "rff_promoted_vocabs", None),
                getattr(self, "neural_cat_vocabs", None),
                num_positions=getattr(self, "neural_num_positions", None),
                cat_positions=getattr(self, "neural_cat_positions", None),
            )
            for nt_list, nt_w_e in nt_entries:
                nt_pred = nt_w_e * _predict_neural_models(
                    nt_list, X_nt_num, X_nt_cat, raw_score=True, num_threads=kwargs.get("num_threads")
                )
                margin = nt_pred if margin is None else (margin + nt_pred)
        if margin is None:
            n_rows = X.shape[0] if hasattr(X, "shape") else len(X)
            cb_h = getattr(self, "class_intercepts", None)
            if self.task == "multiclass" and cb_h is not None:
                margin = np.broadcast_to(cb_h[None, :], (n_rows, cb_h.shape[0])).copy()
            else:
                margin = np.full(n_rows, float(getattr(self, "fallback_intercept", 0.0)), dtype=np.float64)
        elif self.primary_compressed is None and self.linear_booster is None:
            if self.task == "multiclass":
                cb_h = getattr(self, "class_intercepts", None)
                if cb_h is not None:
                    margin = margin + cb_h[None, :]
            else:
                margin = margin + float(getattr(self, "fallback_intercept", 0.0))
        if self.task == "multiclass" and not raw_score:
            return _softmax_rows_stable(margin)
        return _stable_sigmoid(self.sig_scale * margin) if (self.task == "binary" and not raw_score) else margin


def _linear_diverse_specs(
    *, task: str, preset: str, n_orig_num: int, n_rows: int, na_rate: float, force: bool
) -> List[ModelSpec]:
    out_len = ctypes.c_int64(0)
    _safe_call(
        _LIB.FLC_EnsembleLinearFamilies(
            _c_str(task),
            _c_str(preset),
            ctypes.c_int(int(n_orig_num)),
            ctypes.c_int64(int(n_rows)),
            ctypes.c_double(float(na_rate)),
            ctypes.c_int(1 if force else 0),
            ctypes.c_int64(0),
            ctypes.byref(out_len),
            None,
        )
    )
    buf = ctypes.create_string_buffer(int(out_len.value))
    _safe_call(
        _LIB.FLC_EnsembleLinearFamilies(
            _c_str(task),
            _c_str(preset),
            ctypes.c_int(int(n_orig_num)),
            ctypes.c_int64(int(n_rows)),
            ctypes.c_double(float(na_rate)),
            ctypes.c_int(1 if force else 0),
            ctypes.c_int64(out_len.value),
            ctypes.byref(out_len),
            buf,
        )
    )
    return _specs_from_native_json(buf.value.decode("utf-8"))


_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1


def _checked_c_int(val: int, name: str) -> ctypes.c_int:
    iv = operator.index(val)
    if iv < _INT32_MIN or iv > _INT32_MAX:
        raise OverflowError(f"{name} ({iv}) out of 32-bit signed integer range")
    return ctypes.c_int(iv)


def _checked_c_int64(val: int, name: str) -> ctypes.c_int64:
    iv = operator.index(val)
    if iv < _INT64_MIN or iv > _INT64_MAX:
        raise OverflowError(f"{name} ({iv}) out of 64-bit signed integer range")
    return ctypes.c_int64(iv)


def _auto_max_bin_native(
    n_rows: int, n_features: int, *, is_cuda: bool = False, device_type: Optional[str] = None
) -> int:
    """Query native C++ ``FLC_EnsembleAutoMaxBinEx`` / ``FLC_EnsembleAutoMaxBin`` for adaptive histogram bin count."""
    out = ctypes.c_int(255)
    if device_type is not None:
        _safe_call(
            _LIB.FLC_EnsembleAutoMaxBinEx(
                _checked_c_int64(n_rows, "n_rows"),
                _checked_c_int(n_features, "n_features"),
                _c_str(str(device_type)),
                ctypes.byref(out),
            )
        )
    else:
        _safe_call(
            _LIB.FLC_EnsembleAutoMaxBin(
                _checked_c_int64(n_rows, "n_rows"),
                _checked_c_int(n_features, "n_features"),
                ctypes.c_int(1 if is_cuda else 0),
                ctypes.byref(out),
            )
        )
    return int(out.value)


def _auto_nfold_native(preset: str, n_rows: int, min_class_count: int = 0) -> int:
    """Query native C++ ``FLC_EnsembleAutoNFold`` to resolve ``nfold='auto'``."""
    out = ctypes.c_int(5)
    _safe_call(
        _LIB.FLC_EnsembleAutoNFold(
            _c_str(preset),
            _checked_c_int64(n_rows, "n_rows"),
            _checked_c_int64(min_class_count, "min_class_count"),
            ctypes.byref(out),
        )
    )
    return int(out.value)


def _auto_n_repeats_native(preset: str, n_rows: int, nfold: int) -> int:
    """Query native C++ ``FLC_EnsembleAutoNRepeats`` to resolve ``n_repeats='auto'``."""
    out = ctypes.c_int(1)
    _safe_call(
        _LIB.FLC_EnsembleAutoNRepeats(
            _c_str(preset),
            _checked_c_int64(n_rows, "n_rows"),
            _checked_c_int(nfold, "nfold"),
            ctypes.byref(out),
        )
    )
    return int(out.value)


def _build_repeated_fold_ids_native(
    n_rows: int,
    nfold: int,
    n_repeats: int,
    *,
    mode: int,
    seed: int,
    labels: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build ``(n_repeats, n_rows)`` uint8 CV fold IDs natively via ``FLC_EnsembleRepeatedFoldIds``."""
    if nfold > 255:
        raise ValueError(f"nfold must be <= 255 for uint8 fold_ids, got {nfold}")
    out_i32 = np.empty((int(n_repeats), int(n_rows)), dtype=np.int32)
    lbl_ptr: Any = ctypes.c_void_p(0)
    if labels is not None:
        lbl_arr = np.ascontiguousarray(labels, dtype=np.float64).ravel()
        if lbl_arr.size != int(n_rows):
            raise ValueError(f"labels length ({lbl_arr.size}) != n_rows ({n_rows})")
        lbl_ptr = lbl_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    _safe_call(
        _LIB.FLC_EnsembleRepeatedFoldIds(
            _checked_c_int64(n_rows, "n_rows"),
            ctypes.c_int32(int(nfold)),
            ctypes.c_int32(int(n_repeats)),
            ctypes.c_int(int(mode)),
            ctypes.c_uint64(int(seed)),
            lbl_ptr,
            ctypes.c_void_p(0),
            out_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
    )
    return np.ascontiguousarray(out_i32, dtype=np.uint8)


def _sparse_feature_mask_ex_native(
    ds: Dataset,
    *,
    max_missing_rate: float = 0.95,
    gain_missing_threshold: float = 1.0,
    min_oof_gain: float = 0.0,
    labels: Optional[np.ndarray] = None,
    num_classes: int = 1,
    min_keep_features: int = 2,
    feature_limit: int = 0,
) -> Tuple[np.ndarray, int, float]:
    """Query native C++ ``FLC_EnsembleSparseFeatureMaskEx`` on a constructed Dataset."""
    n_feat = int(ds.num_feature())
    out_mask = np.ones(n_feat, dtype=np.uint8)
    if n_feat == 0:
        return out_mask, 0, 0.0
    n_pruned = ctypes.c_int(0)
    pruned_ratio = ctypes.c_double(0.0)
    lbl_ptr: Any = ctypes.c_void_p(0)
    lbl_arr: Optional[np.ndarray] = None
    if labels is not None:
        lbl_arr = np.ascontiguousarray(np.asarray(labels, dtype=np.float32).ravel())
        if lbl_arr.size != int(ds.num_data()):
            raise ValueError(f"labels length ({lbl_arr.size}) != Dataset rows ({int(ds.num_data())})")
        lbl_ptr = lbl_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    _safe_call(
        _LIB.FLC_EnsembleSparseFeatureMaskEx(
            ds._handle,
            ctypes.c_double(float(max_missing_rate)),
            ctypes.c_double(float(gain_missing_threshold)),
            ctypes.c_double(float(min_oof_gain)),
            lbl_ptr,
            _checked_c_int(num_classes, "num_classes"),
            _checked_c_int(min_keep_features, "min_keep_features"),
            _checked_c_int(feature_limit, "feature_limit"),
            out_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(n_pruned),
            ctypes.byref(pruned_ratio),
        )
    )
    return out_mask, int(n_pruned.value), float(pruned_ratio.value)


def _sparse_feature_mask_native(
    ds: Dataset,
    *,
    max_missing_rate: float = 0.95,
    min_keep_features: int = 2,
    feature_limit: int = 0,
) -> Tuple[np.ndarray, int, float]:
    """Query native C++ ``FLC_EnsembleSparseFeatureMask`` on a constructed Dataset."""
    n_feat = int(ds.num_feature())
    out_mask = np.ones(n_feat, dtype=np.uint8)
    if n_feat == 0:
        return out_mask, 0, 0.0
    n_pruned = ctypes.c_int(0)
    pruned_ratio = ctypes.c_double(0.0)
    _safe_call(
        _LIB.FLC_EnsembleSparseFeatureMask(
            ds._handle,
            ctypes.c_double(float(max_missing_rate)),
            _checked_c_int(min_keep_features, "min_keep_features"),
            _checked_c_int(feature_limit, "feature_limit"),
            out_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(n_pruned),
            ctypes.byref(pruned_ratio),
        )
    )
    return out_mask, int(n_pruned.value), float(pruned_ratio.value)


def _sparse_pruned_specs_native(
    task: str,
    preset: str,
    *,
    include_imbalanced: bool = False,
    n_rows: int = 0,
    nfold: int = 5,
    min_class_count: int = 0,
    num_boost_round: int = 500,
    early_stopping_rounds: int = 50,
    device_type: Optional[str] = None,
) -> List[ModelSpec]:
    """Query native C++ ``FLC_EnsembleSparsePrunedFamiliesEx`` for family-masked sparse-pruned specs."""
    dev_str = "" if device_type is None else str(device_type)
    out_len = ctypes.c_int64(0)
    _safe_call(
        _LIB.FLC_EnsembleSparsePrunedFamiliesEx(
            _c_str(task),
            _c_str(preset),
            ctypes.c_int(1 if include_imbalanced else 0),
            _checked_c_int64(n_rows, "n_rows"),
            _checked_c_int(nfold, "nfold"),
            _checked_c_int64(min_class_count, "min_class_count"),
            _checked_c_int(num_boost_round, "num_boost_round"),
            _checked_c_int(early_stopping_rounds, "early_stopping_rounds"),
            _c_str(dev_str),
            ctypes.c_int64(0),
            ctypes.byref(out_len),
            None,
        )
    )
    buf = ctypes.create_string_buffer(int(out_len.value))
    _safe_call(
        _LIB.FLC_EnsembleSparsePrunedFamiliesEx(
            _c_str(task),
            _c_str(preset),
            ctypes.c_int(1 if include_imbalanced else 0),
            _checked_c_int64(n_rows, "n_rows"),
            _checked_c_int(nfold, "nfold"),
            _checked_c_int64(min_class_count, "min_class_count"),
            _checked_c_int(num_boost_round, "num_boost_round"),
            _checked_c_int(early_stopping_rounds, "early_stopping_rounds"),
            _c_str(dev_str),
            ctypes.c_int64(out_len.value),
            ctypes.byref(out_len),
            buf,
        )
    )
    return _specs_from_native_json(buf.value.decode("utf-8"))


def _no_interaction_specs_native(
    task: str,
    preset: str,
    *,
    n_rows: int = 0,
    nfold: int = 5,
    min_class_count: int = 0,
    num_boost_round: int = 500,
    early_stopping_rounds: int = 50,
    device_type: Optional[str] = None,
) -> List[ModelSpec]:
    """Query native C++ ``FLC_EnsembleNoInteractionFamiliesEx`` for interaction-masked specs."""
    dev_str = "" if device_type is None else str(device_type)
    out_len = ctypes.c_int64(0)
    _safe_call(
        _LIB.FLC_EnsembleNoInteractionFamiliesEx(
            _c_str(task),
            _c_str(preset),
            _checked_c_int64(n_rows, "n_rows"),
            _checked_c_int(nfold, "nfold"),
            _checked_c_int64(min_class_count, "min_class_count"),
            _checked_c_int(num_boost_round, "num_boost_round"),
            _checked_c_int(early_stopping_rounds, "early_stopping_rounds"),
            _c_str(dev_str),
            ctypes.c_int64(0),
            ctypes.byref(out_len),
            None,
        )
    )
    buf = ctypes.create_string_buffer(int(out_len.value))
    _safe_call(
        _LIB.FLC_EnsembleNoInteractionFamiliesEx(
            _c_str(task),
            _c_str(preset),
            _checked_c_int64(n_rows, "n_rows"),
            _checked_c_int(nfold, "nfold"),
            _checked_c_int64(min_class_count, "min_class_count"),
            _checked_c_int(num_boost_round, "num_boost_round"),
            _checked_c_int(early_stopping_rounds, "early_stopping_rounds"),
            _c_str(dev_str),
            ctypes.c_int64(out_len.value),
            ctypes.byref(out_len),
            buf,
        )
    )
    return _specs_from_native_json(buf.value.decode("utf-8"))


def _sparse_oblique_specs_native(
    task: str,
    preset: str,
    *,
    has_categoricals: bool,
    n_orig_num: int,
    n_rows: int,
    num_class: int = 1,
    nfold: int = 5,
    min_class_count: int = 0,
    num_boost_round: int = 500,
    early_stopping_rounds: int = 50,
    force: bool = False,
) -> List[ModelSpec]:
    """Query native C++ ``FLC_EnsembleSparseObliqueFamilies`` for in-tree MHLD sparse oblique specs."""
    out_len = ctypes.c_int64(0)
    _safe_call(
        _LIB.FLC_EnsembleSparseObliqueFamilies(
            _c_str(task),
            _c_str(preset),
            ctypes.c_int(1 if has_categoricals else 0),
            _checked_c_int(n_orig_num, "n_orig_num"),
            _checked_c_int64(n_rows, "n_rows"),
            _checked_c_int(num_class, "num_class"),
            _checked_c_int(nfold, "nfold"),
            _checked_c_int64(min_class_count, "min_class_count"),
            _checked_c_int(num_boost_round, "num_boost_round"),
            _checked_c_int(early_stopping_rounds, "early_stopping_rounds"),
            ctypes.c_int(1 if force else 0),
            ctypes.c_int64(0),
            ctypes.byref(out_len),
            None,
        )
    )
    buf = ctypes.create_string_buffer(int(out_len.value))
    _safe_call(
        _LIB.FLC_EnsembleSparseObliqueFamilies(
            _c_str(task),
            _c_str(preset),
            ctypes.c_int(1 if has_categoricals else 0),
            _checked_c_int(n_orig_num, "n_orig_num"),
            _checked_c_int64(n_rows, "n_rows"),
            _checked_c_int(num_class, "num_class"),
            _checked_c_int(nfold, "nfold"),
            _checked_c_int64(min_class_count, "min_class_count"),
            _checked_c_int(num_boost_round, "num_boost_round"),
            _checked_c_int(early_stopping_rounds, "early_stopping_rounds"),
            ctypes.c_int(1 if force else 0),
            ctypes.c_int64(out_len.value),
            ctypes.byref(out_len),
            buf,
        )
    )
    return _specs_from_native_json(buf.value.decode("utf-8"))


def _neural_configs_native(
    task: str,
    preset: str,
    *,
    n_rows: int,
    n_num: int,
    n_cat: int,
    is_cuda: bool,
    default_k_members: int = 8,
    default_hidden_dim: int = 0,
    default_max_epochs: int = 120,
) -> List[Dict[str, Any]]:
    """Query native C++ ``FLC_EnsembleNeuralConfigs`` for the TabM-mini zoo configuration list."""
    out_len = ctypes.c_int64(0)
    _safe_call(
        _LIB.FLC_EnsembleNeuralConfigs(
            _c_str(task),
            _c_str(preset),
            _checked_c_int64(n_rows, "n_rows"),
            _checked_c_int(n_num, "n_num"),
            _checked_c_int(n_cat, "n_cat"),
            ctypes.c_int(1 if is_cuda else 0),
            _checked_c_int(default_k_members, "default_k_members"),
            _checked_c_int(default_hidden_dim, "default_hidden_dim"),
            _checked_c_int(default_max_epochs, "default_max_epochs"),
            ctypes.c_int64(0),
            ctypes.byref(out_len),
            None,
        )
    )
    buf = ctypes.create_string_buffer(int(out_len.value))
    _safe_call(
        _LIB.FLC_EnsembleNeuralConfigs(
            _c_str(task),
            _c_str(preset),
            _checked_c_int64(n_rows, "n_rows"),
            _checked_c_int(n_num, "n_num"),
            _checked_c_int(n_cat, "n_cat"),
            ctypes.c_int(1 if is_cuda else 0),
            _checked_c_int(default_k_members, "default_k_members"),
            _checked_c_int(default_hidden_dim, "default_hidden_dim"),
            _checked_c_int(default_max_epochs, "default_max_epochs"),
            ctypes.c_int64(out_len.value),
            ctypes.byref(out_len),
            buf,
        )
    )
    return list(json.loads(buf.value.decode("utf-8")))


def _regression_target_profile_native(y: np.ndarray) -> Tuple[float, float, float, bool, bool]:
    """Query native C++ ``FLC_RegressionTargetProfile`` for target skewness, Huber scale, and recommendations."""
    y_f32 = np.ascontiguousarray(y, dtype=np.float32).ravel()
    y_min = ctypes.c_double(0.0)
    skew = ctypes.c_double(0.0)
    huber_alpha = ctypes.c_double(1.0)
    rec_log1p = ctypes.c_int(0)
    rec_huber = ctypes.c_int(0)
    ptr = y_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if y_f32.size > 0 else None
    _safe_call(
        _LIB.FLC_RegressionTargetProfile(
            ptr,
            _checked_c_int64(int(y_f32.size), "n_rows"),
            ctypes.byref(y_min),
            ctypes.byref(skew),
            ctypes.byref(huber_alpha),
            ctypes.byref(rec_log1p),
            ctypes.byref(rec_huber),
        )
    )
    return float(y_min.value), float(skew.value), float(huber_alpha.value), bool(rec_log1p.value), bool(rec_huber.value)


def _skewed_regression_specs_native(
    preset: str,
    recommend_huber: bool,
    recommend_log1p: bool,
    include_oblique: bool = False,
    huber_alpha: float = 1.0,
    num_boost_round: int = 500,
    early_stopping_rounds: int = 50,
) -> List[ModelSpec]:
    """Query native C++ ``FLC_EnsembleSkewedRegressionFamilies`` for Huber and/or ``log1p`` families."""
    out_len = ctypes.c_int64(0)
    _safe_call(
        _LIB.FLC_EnsembleSkewedRegressionFamilies(
            _c_str(preset),
            ctypes.c_int(1 if recommend_huber else 0),
            ctypes.c_int(1 if recommend_log1p else 0),
            ctypes.c_int(1 if include_oblique else 0),
            ctypes.c_double(float(huber_alpha)),
            _checked_c_int(num_boost_round, "num_boost_round"),
            _checked_c_int(early_stopping_rounds, "early_stopping_rounds"),
            ctypes.c_int64(0),
            ctypes.byref(out_len),
            None,
        )
    )
    buf = ctypes.create_string_buffer(int(out_len.value))
    _safe_call(
        _LIB.FLC_EnsembleSkewedRegressionFamilies(
            _c_str(preset),
            ctypes.c_int(1 if recommend_huber else 0),
            ctypes.c_int(1 if recommend_log1p else 0),
            ctypes.c_int(1 if include_oblique else 0),
            ctypes.c_double(float(huber_alpha)),
            _checked_c_int(num_boost_round, "num_boost_round"),
            _checked_c_int(early_stopping_rounds, "early_stopping_rounds"),
            ctypes.c_int64(out_len.value),
            ctypes.byref(out_len),
            buf,
        )
    )
    return _specs_from_native_json(buf.value.decode("utf-8"))


def _duan_smearing_cv_native(
    y_log: np.ndarray,
    z_log_oof: np.ndarray,
    fold_ids: np.ndarray,
    nfold: int,
) -> Tuple[float, np.ndarray, float, float]:
    """Query native C++ ``FLC_ComputeDuanSmearing`` for CV-clean ``log1p`` inversion."""
    yl = np.ascontiguousarray(y_log, dtype=np.float64).ravel()
    zl = np.ascontiguousarray(z_log_oof, dtype=np.float64).ravel()
    fids_raw = np.asarray(fold_ids).ravel()
    if not np.issubdtype(fids_raw.dtype, np.integer):
        raise ValueError(f"fold_ids must have an integer dtype, got {fids_raw.dtype}")
    if fids_raw.size > 0 and (int(fids_raw.min()) < 0 or int(fids_raw.max()) > 255):
        raise ValueError("fold_ids values must lie in [0, 255]")
    fids = np.ascontiguousarray(fids_raw, dtype=np.uint8)
    if yl.shape[0] != zl.shape[0] or yl.shape[0] != fids.shape[0]:
        raise ValueError("y_log, z_log_oof, and fold_ids must have identical length")
    out_inv = np.empty(yl.shape[0], dtype=np.float64)
    g_smear = ctypes.c_double(1.0)
    z_lo = ctypes.c_double(0.0)
    z_hi = ctypes.c_double(80.0)
    _safe_call(
        _LIB.FLC_ComputeDuanSmearing(
            yl.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            zl.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            fids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            _checked_c_int64(int(yl.shape[0]), "n_rows"),
            _checked_c_int(nfold, "nfold"),
            ctypes.byref(g_smear),
            out_inv.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(z_lo),
            ctypes.byref(z_hi),
        )
    )
    return float(g_smear.value), out_inv, float(z_lo.value), float(z_hi.value)


def default_diverse_specs(
    task: str = "binary",
    *,
    has_categoricals: bool = False,
    include_oblique: bool = True,
    include_imbalanced: bool = False,
    preset: str = "standard",
    na_rate: float = 0.0,
    n_rows: int = 0,
    nfold: int = 5,
    min_class_count: int = 0,
    num_boost_round: int = 500,
    early_stopping_rounds: int = 50,
    selector: Optional[str] = None,
    device_type: Optional[str] = None,
) -> List[ModelSpec]:
    """Return a curated diverse zoo of Falcata tree families from the C++ catalog.

    When ``n_rows > 0`` and training fold size ``round(n_rows * (nfold - 1) / nfold) < 5000``,
    the C++ catalog (``FLC_EnsembleDiverseFamiliesAdaptiveEx2``) applies native small-N leaf and
    regularization scaling, appends ``gbdt_small_n_fine``, gates top-tail ASL families by ``selector``,
    and filters families unsupported by ``device_type`` (e.g., oblivious/local-imputation on ``"metal"``).

    Parameters
    ----------
    task : {"binary", "regression", "multiclass"}
        Task family.
    has_categoricals : bool, default=False
        Include TFDF-style ``cat_random_search`` categorical tree variants.
    include_oblique : bool, default=True
        Include ``ObliquePool`` sparse oblique tree variants (GBDT, Extra-Trees GBDT, ERT).
    include_imbalanced : bool, default=False
        Append imbalance-aware families (binary only).
    preset : {"fast", "standard", "automl", "max", "tabarena"}, default="standard"
        Size of the candidate zoo (8-10 for ``"fast"``, ~14 for ``"standard"``, ~24 for ``"automl"``,
        or ~38+ screening families for ``"max"``/``"tabarena"``).
    na_rate : float, default=0.0
        Observed missing-value fraction; when ``>= 0.01``, C++ appends ``missing_value_policy=local_imputation`` families.
    n_rows : int, default=0
        Dataset row count forwarded to C++ small-N scaling (``0`` disables scaling).
    nfold : int, default=5
        Number of CV folds for computing training fold size.
    min_class_count : int, default=0
        Smallest class count for capping leaf size on small classification datasets.
    num_boost_round : int, default=500
        Ensemble default boost rounds for small-N GBDT round scaling.
    early_stopping_rounds : int, default=50
        Ensemble default early stopping patience for small-N GBDT patience scaling.
    selector : str or None, default=None
        Selector name forwarded to native selector-aware ASL gating. ``None``, ``""``, or PR-AUC selectors
        (``"pr_auc_blend"``, ``"caruana_pr_auc"``, ``"caruana_pr_auc_calibrated"``) retain top-tail ASL
        families; ROC-AUC and LogLoss selectors omit them to preserve full-curve calibration.
    device_type : str or None, default=None
        Optional target device type forwarded to native C++ family filtering.
    """
    if task not in ("binary", "regression", "multiclass"):
        raise ValueError(f"task must be 'binary', 'regression', or 'multiclass', got {task!r}")
    if preset not in ("fast", "standard", "automl", "max", "tabarena"):
        raise ValueError(f"preset must be 'fast', 'standard', 'automl', 'max', or 'tabarena', got {preset!r}")
    sel_str = "" if selector is None else str(selector)
    dev_str = "" if device_type is None else str(device_type)
    out_len = ctypes.c_int64(0)
    _safe_call(
        _LIB.FLC_EnsembleDiverseFamiliesAdaptiveEx2(
            _c_str(task),
            _c_str(preset),
            ctypes.c_int(1 if has_categoricals else 0),
            ctypes.c_int(1 if include_oblique else 0),
            ctypes.c_int(1 if include_imbalanced else 0),
            ctypes.c_double(float(na_rate)),
            ctypes.c_int64(int(n_rows)),
            ctypes.c_int(int(nfold)),
            ctypes.c_int64(int(min_class_count)),
            ctypes.c_int(int(num_boost_round)),
            ctypes.c_int(int(early_stopping_rounds)),
            _c_str(sel_str),
            _c_str(dev_str),
            ctypes.c_int64(0),
            ctypes.byref(out_len),
            None,
        )
    )
    buf = ctypes.create_string_buffer(int(out_len.value))
    _safe_call(
        _LIB.FLC_EnsembleDiverseFamiliesAdaptiveEx2(
            _c_str(task),
            _c_str(preset),
            ctypes.c_int(1 if has_categoricals else 0),
            ctypes.c_int(1 if include_oblique else 0),
            ctypes.c_int(1 if include_imbalanced else 0),
            ctypes.c_double(float(na_rate)),
            ctypes.c_int64(int(n_rows)),
            ctypes.c_int(int(nfold)),
            ctypes.c_int64(int(min_class_count)),
            ctypes.c_int(int(num_boost_round)),
            ctypes.c_int(int(early_stopping_rounds)),
            _c_str(sel_str),
            _c_str(dev_str),
            ctypes.c_int64(out_len.value),
            ctypes.byref(out_len),
            buf,
        )
    )
    return _specs_from_native_json(buf.value.decode("utf-8"))


def imbalanced_diverse_specs(preset: str = "standard") -> List[ModelSpec]:
    """Return the imbalance-aware tree families for binary classification with a rare class.

    The catalog lives in the C++ core (``FLC_EnsembleImbalancedFamilies``). Each family pairs a tree type
    (GBDT, Extra-Trees GBDT, Random Forest, ERT) with one imbalance remedy: random undersampling
    (``BalancedRUS``, with dynamic per-tree RUS for Balanced RF/ERT), zero-copy random oversampling
    (``BalancedROS``), CV-clean Tomek-link cleaning, Focal Loss, or ``is_unbalance`` class weighting.
    Resampling ratios are ``"auto"``, resolved natively per CV member from that member's own training rows.
    The selector weighs these against the standard families, so a remedy that does not help on a given
    dataset receives zero weight and is pruned.

    Parameters
    ----------
    preset : {"fast", "standard", "automl", "max", "tabarena"}, default="standard"
        Number of imbalance-aware families: 7 (``"fast"``), 15 (``"standard"``), 18 (``"automl"``), or
        23 (``"max"``/``"tabarena"``, adding stronger ASL, LDAM, and low-LR shallow regularized families).
    """
    if preset not in ("fast", "standard", "automl", "max", "tabarena"):
        raise ValueError(f"preset must be 'fast', 'standard', 'automl', 'max', or 'tabarena', got {preset!r}")
    out_len = ctypes.c_int64(0)
    _safe_call(_LIB.FLC_EnsembleImbalancedFamilies(_c_str(preset), ctypes.c_int64(0), ctypes.byref(out_len), None))
    buf = ctypes.create_string_buffer(int(out_len.value))
    _safe_call(
        _LIB.FLC_EnsembleImbalancedFamilies(_c_str(preset), ctypes.c_int64(out_len.value), ctypes.byref(out_len), buf)
    )
    return _specs_from_native_json(buf.value.decode("utf-8"))


def _describe_imbalance(spec: ModelSpec, params: Dict[str, Any]) -> str:
    """Short label of the imbalance remedies a family uses (``""`` when none)."""
    parts: List[str] = []
    if spec.tomek:
        parts.append("tomek")
    if isinstance(spec.rows, BalancedRUS):
        tag = "rus_dyn" if spec.rows.dynamic else "rus"
        parts.append(f"{tag}({spec.rows.ratio})")
    elif isinstance(spec.rows, BalancedROS):
        parts.append(f"ros({spec.rows.ratio})")
    canon = _canonicalize_params(params)
    if (
        str(canon.get("objective", "")).lower() in ("focal", "binary_focal", "focal_loss")
        or float(canon.get("focal_gamma", 0.0) or 0.0) > 0.0
    ):
        parts.append(f"focal(gamma={float(canon.get('focal_gamma', 2.0)):g})")
    if float(canon.get("asl_gamma_neg", 0.0) or 0.0) > 0.0:
        parts.append(f"asl(gamma_neg={float(canon['asl_gamma_neg']):g})")
    if float(canon.get("binary_pos_margin", 0.0) or 0.0) > 0.0:
        parts.append(f"ldam(margin={float(canon['binary_pos_margin']):g})")
    if canon.get("is_unbalance") or canon.get("scale_pos_weight", 1.0) not in (1.0, None):
        parts.append("class_weight")
    return "+".join(parts)


def _member_valid_metric_kind(
    task: str,
    spec: ModelSpec,
    merged_params: Dict[str, Any],
    *,
    selector: str = "",
) -> int:
    """Resolve per-member validation metric kind for batched CV early stopping.

    When a PR-AUC selector is active on binary classification, early-stopping directly on exact
    tie-aware Average Precision (``_VALID_METRIC_BINARY_AP``) avoids truncating or overfitting
    rare-positive models based on easy-negative-dominated logloss.
    """
    if task != "binary":
        return _VALID_METRIC_L2
    canon = _canonicalize_params(merged_params)
    obj_str = str(canon.get("objective", "")).strip().lower()
    fa_raw = canon.get("focal_alpha", -1.0)
    focal_alpha = -1.0 if fa_raw is None else float(fa_raw)
    has_asym = (
        float(canon.get("asl_gamma_neg", 0.0) or 0.0) > 0.0 or float(canon.get("binary_pos_margin", 0.0) or 0.0) > 0.0
    )
    is_focal = obj_str in _FOCAL_OBJECTIVES or float(canon.get("focal_gamma", 0.0) or 0.0) > 0.0 or focal_alpha >= 0.0
    is_shifted = (
        isinstance(spec.rows, (BalancedRUS, BalancedROS))
        or bool(canon.get("is_unbalance", False))
        or (canon.get("scale_pos_weight", 1.0) not in (1.0, None) and float(canon.get("scale_pos_weight", 1.0)) != 1.0)
    )
    if selector in ("caruana_pr_auc", "caruana_pr_auc_calibrated"):
        return _VALID_METRIC_BINARY_AP
    if has_asym:
        return _VALID_METRIC_BINARY_LOGLOSS_CALIBRATED
    if is_focal:
        return _VALID_METRIC_BINARY_FOCAL_CALIBRATED if is_shifted else _VALID_METRIC_BINARY_FOCAL
    return _VALID_METRIC_BINARY_LOGLOSS_CALIBRATED if is_shifted else _VALID_METRIC_BINARY_LOGLOSS


def _numeric_matrix_for_tomek(X: Any) -> Optional[np.ndarray]:
    """Numeric float32 view of ``X`` for nearest-neighbour search (categorical columns dropped)."""
    if PANDAS_INSTALLED and isinstance(X, pd_DataFrame):
        num_cols = [c for c in X.columns if str(X[c].dtype) != "category"]
        if not num_cols:
            return None
        return np.ascontiguousarray(X[num_cols].to_numpy(dtype=np.float32))
    arr = np.asarray(X)
    if arr.ndim != 2 or arr.shape[1] == 0:
        return None
    return np.ascontiguousarray(arr, dtype=np.float32)


_BINARY_ONLY_SELECTOR_METHODS = frozenset(
    {
        "prob_mean",
        "rank_mean",
        "caruana_auc",
        "caruana_pr_auc",
        "nn_logistic",
        "nn_logistic_simplex",
        "caruana_pr_auc_calibrated",
        "caruana_auc_calibrated",
        "pr_auc_blend",
        "auc_blend",
        "roc_auc_optimal",
    }
)


def select_ensemble_weights(
    oof_raw: Any,
    y: Any,
    *,
    task: str = "binary",
    method: str = "nn_ridge",
    fold_ids: Optional[Any] = None,
    alphas: Optional[Sequence[float]] = None,
    top_k: int = 5,
    caruana_steps: int = 50,
    fit_intercept: bool = True,
    sample_weight: Optional[Any] = None,
    num_threads: int = 0,
    soft_labels: bool = False,
    device: Optional[str] = None,
    gpu_device_id: int = -1,
) -> SelectionResult:
    """Select non-negative ensemble weights and optional intercept from an ``(N, M)`` raw OOF matrix.

    Delegates all selection methods natively to C++ ``FLC_EnsembleSelectAndMergeEx2`` (``FLC_EnsembleSelectPearson`` for
    ``"pearson_*"``) with ``regression_guard=False`` and ``allow_non_finite=True`` (matching pre-#1166 direct-caller
    semantics except that ``best`` refuses non-finite losses instead of returning a NaN winner, and ``rank_mean``
    reports exact tie-aware losses; :meth:`DiverseEnsemble.select` keeps the regression guard enabled).

    Supported ``method`` values:
    - ``"best"``: keep single best candidate by OOF metric
    - ``"mean"``: uniform mean across all M candidates (margin space)
    - ``"prob_mean"``: uniform mean in probability space (binary only)
    - ``"rank_mean"``: uniform mean of tie-aware batch-normalized ranks (binary ranking diagnostic;
      batch-dependent, not calibrated probabilities and not suitable for single-row inference)
    - ``"top_k"``: uniform margin mean of top-K candidates by OOF metric
    - ``"caruana"``: Caruana et al. (2004) greedy forward selection (MSE / binary logloss)
    - ``"caruana_auc"``: Caruana greedy optimizing ROC-AUC (binary only)
    - ``"caruana_pr_auc"``: Caruana greedy optimizing PR-AUC (binary only)
    - ``"nn_ridge"``: native C++ Non-Negative Ridge (regression in raw space; binary in prob space)
    - ``"nn_ridge_simplex"``: native C++ simplex-constrained Non-Negative Ridge
    - ``"nn_logistic"``: native C++ Non-Negative L2 Logistic Regression in raw-margin space (binary)
    - ``"nn_logistic_simplex"``: native C++ simplex-constrained Non-Negative L2 Logistic (binary)
    - ``"caruana_pr_auc_calibrated"``, ``"caruana_auc_calibrated"``, ``"pr_auc_blend"``,
      ``"auc_blend"``, ``"roc_auc_optimal"``: binary ranking + Platt calibration selectors
    - ``"pearson_best"``, ``"pearson_top_k"``, ``"pearson_blend"`` (regression only): the best candidate, equal weights
      for the ``top_k`` best, or the nonnegative blend with the highest weighted Pearson correlation over all rows.
      Candidates are compared and averaged as standardized columns, so their scales do not matter.
      For ``"pearson_blend"``, ``alphas`` holds values in ``[0, 1]`` that shrink the standardized
      weights towards equal weights (default: no shrinkage); several values need ``fold_ids``. ``alpha`` is the value
      used. ``oof_metric`` is a correlation, so higher is better: held out by fold if ``fold_ids`` are given

    With ``soft_labels=True`` (``task="binary"`` only) ``y`` holds probabilities in ``[0, 1]``, the loss
    is the cross-entropy against them, and the ranking and AUC selectors are refused.

    When ``device="cuda"`` or any input array exposes ``__cuda_array_interface__``, selection runs on CUDA via
    ``FLC_EnsembleSelectAndMergeCUDA`` (or ``FLC_EnsembleSelectPearsonCUDA`` for ``"pearson_*"``) using
    ``gpu_device_id`` (``< 0`` infers from device inputs or uses the active CUDA device).
    """
    t0 = time.perf_counter()
    if task not in ("binary", "regression"):
        raise ValueError(f"task must be 'binary' or 'regression', got {task!r}")
    if method in _BINARY_ONLY_SELECTOR_METHODS and task != "binary":
        raise ValueError(f"method={method!r} is only valid for binary classification")
    if soft_labels:
        if task != "binary":
            raise ValueError(f"soft_labels=True requires task='binary', got {task!r}")
        _check_soft_label_selector(method)

    has_cuda_input = any(
        x is not None and hasattr(x, "__cuda_array_interface__") for x in (oof_raw, y, sample_weight, fold_ids)
    )
    if has_cuda_input:
        X_in: Any = oof_raw
        y_in: Any = y
        sw_in: Any = sample_weight
        fids_in: Any = fold_ids
        if hasattr(oof_raw, "__cuda_array_interface__"):
            shape_raw = tuple(int(s) for s in oof_raw.__cuda_array_interface__["shape"])
            if len(shape_raw) != 2:
                raise ValueError(f"oof_raw must be 2-D, got shape {shape_raw}")
            n_cols = shape_raw[1]
        else:
            x_arr_tmp = np.asarray(oof_raw)
            if x_arr_tmp.ndim != 2:
                raise ValueError(f"oof_raw must be 2-D, got shape {x_arr_tmp.shape}")
            n_cols = int(x_arr_tmp.shape[1])
    else:
        X_raw = np.ascontiguousarray(oof_raw, dtype=np.float64)
        y_arr = np.ascontiguousarray(y, dtype=np.float64).ravel()
        if X_raw.ndim != 2 or X_raw.shape[0] != y_arr.shape[0]:
            raise ValueError(f"oof_raw shape {X_raw.shape} incompatible with y shape {y_arr.shape}")
        if X_raw.shape[0] <= 0:
            raise ValueError("oof_raw must have at least 1 row")
        if X_raw.shape[1] <= 0:
            raise ValueError("oof_raw must have at least 1 candidate column")
        sw_arr: Optional[np.ndarray] = None
        if sample_weight is not None:
            sw_arr = np.ascontiguousarray(sample_weight, dtype=np.float64).ravel()
            if sw_arr.shape[0] != y_arr.shape[0]:
                raise ValueError(f"sample_weight length ({sw_arr.shape[0]}) != n_rows ({y_arr.shape[0]})")
            if not np.all(np.isfinite(sw_arr)) or np.any(sw_arr < 0.0) or not (float(np.sum(sw_arr)) > 0.0):
                raise ValueError("sample_weight must be finite, non-negative, and have positive sum")
        fids_u8: Optional[np.ndarray] = (
            _validate_fold_ids_uint8(fold_ids, y_arr.shape[0]) if fold_ids is not None else None
        )
        X_in = X_raw
        y_in = y_arr
        sw_in = sw_arr
        fids_in = fids_u8 if (fids_u8 is not None and fids_u8.size > 0) else None
        n_cols = int(X_raw.shape[1])

    native = select_and_merge_ensemble(
        X_in,
        y_in,
        task=task,
        method=method,
        fold_ids=fids_in,
        alphas=alphas,
        top_k=max(1, min(int(top_k), n_cols)),
        caruana_steps=caruana_steps,
        fit_intercept=fit_intercept,
        sample_weight=sw_in,
        num_threads=num_threads,
        soft_labels=soft_labels,
        regression_guard=False,
        allow_non_finite=True,
        device=device,
        gpu_device_id=gpu_device_id,
    )
    return SelectionResult(
        method=method,
        weights=native["weights"],
        intercept=float(native["intercept"]),
        alpha=native["alpha"],
        oof_metric=float(native["oof_metric"]),
        prediction_space=str(native["prediction_space"]),
        n_selected=int(np.sum(native["weights"] > 0.0)),
        fit_time_s=float(time.perf_counter() - t0),
    )


class DiverseEnsemble:
    """Fit a diverse zoo of GPU tree families, select an optimal sparse subset, and compile into a native Booster.

    Trains GBDT, Extra-Trees GBDT, DART, Random Forest (RF), Extremely Randomized Forest (ERT),
    ``cat_random_search``, and optional ``ObliquePool`` sparse oblique tree families across K CV folds
    sharing a single GPU Dataset per feature space. Out-of-fold predictions feed native C++ selectors
    (Non-Negative Ridge, Non-Negative L2 Logistic, Caruana Greedy, Top-K, Best, Mean), and surviving
    non-zero-weight families compile into pruned native ``Booster`` object(s) with zero-weight models
    dropped completely.

    Imbalanced binary problems are handled automatically: with ``imbalance="auto"`` (the default),
    when the minority class makes up less than ``imbalance_threshold`` of the training rows, the
    zoo is extended with :func:`imbalanced_diverse_specs` (RUS / ROS / Tomek-link / Focal Loss /
    ``is_unbalance`` variants of GBDT, Extra-Trees, RF and ERT). Resampling only touches each
    family's training rows, so the selector is fitted on out-of-fold predictions over the original
    class distribution and the compiled model's probabilities stay calibrated to the true prior.

    With ``promote_binary_cats=True`` (the default), unordered 2-level pandas ``category`` columns
    and explicit ``{0, 1}`` NumPy/integer categorical columns are promoted to numeric features for
    ``ObliquePool``, ``linear_tree``, and tree binning while preserving pandas category vocabularies
    in ``Booster.pandas_categorical``.

    ``soft_labels=True`` (``task="binary"`` only) accepts labels that are probabilities in ``[0, 1]``,
    such as teacher predictions or averaged annotator votes. Every family then trains
    ``objective="cross_entropy"``, folds are not stratified, and early stopping, stage-1 screening, the
    selector and the L2 stacker all use the cross-entropy against the soft labels. What needs two
    classes is refused (class weights, focal and asymmetric losses, RUS / ROS, Tomek links,
    ``imbalance=True``, the ranking and AUC selectors, :meth:`optimize_threshold`) or, for the
    ``"auto"`` options, off: imbalance families, linear trees, the RFF and the neural members.
    :meth:`predict_classes` uses a threshold of 0.5.
    """

    def __init__(
        self,
        *,
        task: str = "binary",
        num_class: Optional[int] = None,
        specs: Optional[Sequence[ModelSpec]] = None,
        preset: str = "standard",
        base_params: Optional[Dict[str, Any]] = None,
        nfold: Union[int, str] = 5,
        num_boost_round: int = 500,
        early_stopping_rounds: int = 50,
        selector: str = "nn_logistic",
        include_oblique: bool = True,
        oblique_projections: int = 128,
        oblique_density: Union[float, Sequence[float]] = (2.0, 3.0, 5.0),
        oblique_supervised_fraction: Union[str, float] = "auto",
        oblique_ridge_lambda: float = 10.0,
        missing_summary: Union[str, bool] = "auto",
        include_linear_trees: Union[str, bool] = "auto",
        meta_learner: Optional[str] = None,
        l2_eval_mode: str = "fast",
        batch_mode: str = "all_at_once",
        device_type: Optional[str] = None,
        seed: int = 42,
        compression: Optional[str] = None,
        compression_kwargs: Optional[Dict[str, Any]] = None,
        imbalance: Union[str, bool] = "auto",
        imbalance_threshold: float = 0.15,
        tomek_max_pairs: int = 500_000_000,
        threshold_metric: str = "f1",
        threshold_beta: float = 1.0,
        cat_ctr: Union[str, bool] = "auto",
        cat_ctr_max_order: Union[int, str] = "auto",
        cat_ctr_max_pairs: Union[int, str] = "auto",
        cat_ctr_priors: Union[str, Sequence[float]] = "auto",
        cat_ctr_nested: Union[str, bool] = "auto",
        cat_high_card_threshold: int = 255,
        small_n_scaling: bool = True,
        auto_max_bin: bool = True,
        skewed_target: Union[str, bool] = "auto",
        promote_binary_cats: bool = True,
        feature_interactions: Union[str, bool] = "auto",
        groupby_aggs: Union[str, bool] = "auto",
        freq_encoding: Union[str, bool] = "auto",
        row_stats: Union[str, bool] = "auto",
        parse_datetimes: Union[str, bool] = "auto",
        sparse_svd: Union[str, bool] = "auto",
        sparse_svd_rank: int = 16,
        cat_ctr_rsfc: Optional[Union[str, bool]] = None,
        oblique_rank_gauss: Optional[Union[str, bool]] = None,
        n_repeats: Optional[Union[int, str]] = None,
        sparse_pruning: Union[str, bool] = "auto",
        sparse_missing_threshold: float = 0.95,
        sparse_gain_threshold: float = 0.25,
        sparse_min_oof_gain: float = 1e-4,
        rff_kernel: Optional[Union[str, bool]] = None,
        rff_n_features: int = 256,
        neural_tabular: Optional[Union[str, bool]] = None,
        neural_k: int = 8,
        neural_hidden_dim: int = 0,
        neural_max_epochs: int = 120,
        multiclass_temperature: Union[str, bool] = "auto",
        successive_halving: Union[str, bool] = "auto",
        stage1_nfold: int = 3,
        stage1_rounds: int = 200,
        stage1_early_stopping: int = 30,
        stage2_top_k: int = 18,
        time_limit: Optional[float] = None,
        include_sparse_oblique: Optional[Union[str, bool]] = None,
        soft_labels: bool = False,
    ):
        if not isinstance(soft_labels, (bool, np.bool_)):
            raise ValueError(f"soft_labels must be True or False, got {soft_labels!r}")
        if task not in ("binary", "regression", "multiclass"):
            raise ValueError(f"task must be 'binary', 'regression', or 'multiclass', got {task!r}")
        if num_class is not None and int(num_class) < 2:
            raise ValueError(f"num_class must be >= 2 when specified, got {num_class}")
        if imbalance not in ("auto", True, False):
            raise ValueError(f"imbalance must be 'auto', True or False, got {imbalance!r}")
        if imbalance is True and task != "binary":
            raise ValueError("imbalance=True requires task='binary'")
        if skewed_target not in ("auto", True, False):
            raise ValueError(f"skewed_target must be 'auto', True or False, got {skewed_target!r}")
        if skewed_target is True and task != "regression":
            raise ValueError("skewed_target=True requires task='regression'")
        if cat_ctr not in ("auto", True, False):
            raise ValueError(f"cat_ctr must be 'auto', True or False, got {cat_ctr!r}")
        if isinstance(cat_ctr_max_order, str):
            if cat_ctr_max_order != "auto":
                raise ValueError(f"cat_ctr_max_order must be 'auto', 1 or 2, got {cat_ctr_max_order!r}")
        elif isinstance(cat_ctr_max_order, bool) or cat_ctr_max_order not in (1, 2):
            raise ValueError(f"cat_ctr_max_order must be 'auto', 1 or 2, got {cat_ctr_max_order!r}")
        if isinstance(cat_ctr_max_pairs, str):
            if cat_ctr_max_pairs != "auto":
                raise ValueError(f"cat_ctr_max_pairs must be 'auto' or an int >= 0, got {cat_ctr_max_pairs!r}")
        elif isinstance(cat_ctr_max_pairs, bool) or int(cat_ctr_max_pairs) < 0:
            raise ValueError(f"cat_ctr_max_pairs must be 'auto' or an int >= 0, got {cat_ctr_max_pairs!r}")
        if isinstance(cat_ctr_priors, str) and cat_ctr_priors != "auto":
            raise ValueError(f"cat_ctr_priors must be 'auto' or a sequence of floats, got {cat_ctr_priors!r}")
        if isinstance(cat_ctr_nested, (bool, np.bool_)):
            cat_ctr_nested_norm: Union[str, bool] = bool(cat_ctr_nested)
        elif isinstance(cat_ctr_nested, str) and cat_ctr_nested == "auto":
            cat_ctr_nested_norm = "auto"
        else:
            raise ValueError(f"cat_ctr_nested must be 'auto', True or False, got {cat_ctr_nested!r}")
        if oblique_supervised_fraction != "auto":
            if isinstance(oblique_supervised_fraction, bool) or not isinstance(
                oblique_supervised_fraction, (int, float)
            ):
                raise ValueError(
                    "oblique_supervised_fraction must be 'auto' or a float in [0.0, 1.0], "
                    f"got {oblique_supervised_fraction!r}"
                )
            if not 0.0 <= float(oblique_supervised_fraction) <= 1.0:
                raise ValueError(
                    f"oblique_supervised_fraction must lie in [0.0, 1.0], got {oblique_supervised_fraction}"
                )
        if not np.isfinite(float(oblique_ridge_lambda)) or float(oblique_ridge_lambda) <= 0.0:
            raise ValueError(f"oblique_ridge_lambda must be finite and > 0, got {oblique_ridge_lambda}")
        if missing_summary not in ("auto", True, False):
            raise ValueError(f"missing_summary must be 'auto', True or False, got {missing_summary!r}")
        if feature_interactions not in ("auto", True, False):
            raise ValueError(f"feature_interactions must be 'auto', True or False, got {feature_interactions!r}")
        if groupby_aggs not in ("auto", True, False):
            raise ValueError(f"groupby_aggs must be 'auto', True or False, got {groupby_aggs!r}")
        if freq_encoding not in ("auto", True, False):
            raise ValueError(f"freq_encoding must be 'auto', True or False, got {freq_encoding!r}")
        if row_stats not in ("auto", True, False):
            raise ValueError(f"row_stats must be 'auto', True or False, got {row_stats!r}")
        if parse_datetimes not in ("auto", True, False):
            raise ValueError(f"parse_datetimes must be 'auto', True or False, got {parse_datetimes!r}")
        if isinstance(sparse_svd, (bool, np.bool_)):
            sparse_svd_norm: Union[str, bool] = bool(sparse_svd)
        elif isinstance(sparse_svd, str) and sparse_svd == "auto":
            sparse_svd_norm = "auto"
        else:
            raise ValueError(f"sparse_svd must be 'auto', True or False, got {sparse_svd!r}")
        if isinstance(sparse_svd_rank, (bool, np.bool_)):
            raise ValueError(f"sparse_svd_rank must be an int in [0, 32], got {sparse_svd_rank!r}")
        try:
            parsed_svd_rank = operator.index(sparse_svd_rank)
        except TypeError as exc:
            raise ValueError(f"sparse_svd_rank must be an int in [0, 32], got {sparse_svd_rank!r}") from exc
        if not 0 <= parsed_svd_rank <= 32:
            raise ValueError(f"sparse_svd_rank must lie in [0, 32], got {parsed_svd_rank}")
        is_max_preset = preset in ("max", "tabarena")
        if cat_ctr_rsfc is None:
            cat_ctr_rsfc = False
        if cat_ctr_rsfc not in ("auto", True, False):
            raise ValueError(f"cat_ctr_rsfc must be 'auto', True or False, got {cat_ctr_rsfc!r}")
        if oblique_rank_gauss is None:
            oblique_rank_gauss = "auto" if is_max_preset else False
        if isinstance(oblique_rank_gauss, (bool, np.bool_)):
            oblique_rank_gauss_norm: Union[str, bool] = bool(oblique_rank_gauss)
        elif isinstance(oblique_rank_gauss, str) and oblique_rank_gauss == "auto":
            oblique_rank_gauss_norm = "auto"
        else:
            raise ValueError(f"oblique_rank_gauss must be 'auto', True or False, got {oblique_rank_gauss!r}")
        if meta_learner is None:
            meta_learner = "auto" if (is_max_preset and compression is None) else "linear"
        if n_repeats is None:
            n_repeats = "auto" if is_max_preset else 1
        if rff_kernel is None:
            rff_kernel = "auto" if (is_max_preset and compression is None) else False
        if neural_tabular is None:
            neural_tabular = "auto" if (is_max_preset and compression is None) else False
        if include_sparse_oblique is None:
            include_sparse_oblique = "auto" if (is_max_preset and compression is None) else False
        if isinstance(include_sparse_oblique, (bool, np.bool_)):
            include_sparse_oblique_norm: Union[str, bool] = bool(include_sparse_oblique)
        elif isinstance(include_sparse_oblique, str) and include_sparse_oblique == "auto":
            include_sparse_oblique_norm = "auto"
        else:
            raise ValueError(f"include_sparse_oblique must be 'auto', True or False, got {include_sparse_oblique!r}")
        if include_sparse_oblique_norm is True and compression is not None:
            raise ValueError(
                f"include_sparse_oblique=True is incompatible with compression={compression!r}; "
                "set compression=None or include_sparse_oblique=False."
            )
        if isinstance(n_repeats, str):
            if n_repeats != "auto":
                raise ValueError(f"n_repeats must be 'auto' or an int in [1, 100], got {n_repeats!r}")
            parsed_n_repeats: Union[int, str] = "auto"
        elif isinstance(n_repeats, (bool, np.bool_)):
            raise ValueError(f"n_repeats must be 'auto' or an int in [1, 100], got {n_repeats!r}")
        else:
            try:
                parsed_n_repeats = operator.index(n_repeats)
            except TypeError as exc:
                raise ValueError(f"n_repeats must be 'auto' or an int in [1, 100], got {n_repeats!r}") from exc
            if parsed_n_repeats < 1 or parsed_n_repeats > 100:
                raise ValueError(f"n_repeats must be 'auto' or an int in [1, 100], got {n_repeats!r}")
        if isinstance(sparse_pruning, (bool, np.bool_)):
            sparse_pruning_norm: Union[str, bool] = bool(sparse_pruning)
        elif isinstance(sparse_pruning, str) and sparse_pruning == "auto":
            sparse_pruning_norm = "auto"
        else:
            raise ValueError(f"sparse_pruning must be 'auto', True or False, got {sparse_pruning!r}")
        if isinstance(sparse_missing_threshold, (bool, np.bool_)) or not isinstance(
            sparse_missing_threshold, (int, float, np.floating, np.integer)
        ):
            raise ValueError(f"sparse_missing_threshold must be a float in (0, 1], got {sparse_missing_threshold!r}")
        sparse_thr_f = float(sparse_missing_threshold)
        if not np.isfinite(sparse_thr_f) or not (0.0 < sparse_thr_f <= 1.0):
            raise ValueError(f"sparse_missing_threshold must be finite and in (0, 1], got {sparse_missing_threshold!r}")
        if isinstance(sparse_gain_threshold, (bool, np.bool_)) or not isinstance(
            sparse_gain_threshold, (int, float, np.floating, np.integer)
        ):
            raise ValueError(f"sparse_gain_threshold must be a float in [0, 1], got {sparse_gain_threshold!r}")
        sparse_gain_thr_f = float(sparse_gain_threshold)
        if not np.isfinite(sparse_gain_thr_f) or not (0.0 <= sparse_gain_thr_f <= 1.0):
            raise ValueError(f"sparse_gain_threshold must be finite and in [0, 1], got {sparse_gain_threshold!r}")
        if isinstance(sparse_min_oof_gain, (bool, np.bool_)) or not isinstance(
            sparse_min_oof_gain, (int, float, np.floating, np.integer)
        ):
            raise ValueError(f"sparse_min_oof_gain must be a float >= 0, got {sparse_min_oof_gain!r}")
        sparse_min_gain_f = float(sparse_min_oof_gain)
        if not np.isfinite(sparse_min_gain_f) or sparse_min_gain_f < 0.0:
            raise ValueError(f"sparse_min_oof_gain must be finite and >= 0, got {sparse_min_oof_gain!r}")
        if isinstance(rff_kernel, (bool, np.bool_)):
            rff_kernel_norm: Union[str, bool] = bool(rff_kernel)
        elif isinstance(rff_kernel, str) and rff_kernel == "auto":
            rff_kernel_norm = "auto"
        else:
            raise ValueError(f"rff_kernel must be 'auto', True or False, got {rff_kernel!r}")
        if isinstance(neural_tabular, (bool, np.bool_)):
            neural_tabular_norm: Union[str, bool] = bool(neural_tabular)
        elif isinstance(neural_tabular, str) and neural_tabular == "auto":
            neural_tabular_norm = "auto"
        else:
            raise ValueError(f"neural_tabular must be 'auto', True or False, got {neural_tabular!r}")
        if isinstance(neural_k, (bool, np.bool_)):
            raise ValueError(f"neural_k must be an int in [1, 16], got {neural_k!r}")
        try:
            parsed_neural_k = operator.index(neural_k)
        except TypeError as exc:
            raise ValueError(f"neural_k must be an int in [1, 16], got {neural_k!r}") from exc
        if not 1 <= parsed_neural_k <= 16:
            raise ValueError(f"neural_k must lie in [1, 16], got {parsed_neural_k}")
        if isinstance(neural_hidden_dim, (bool, np.bool_)):
            raise ValueError(f"neural_hidden_dim must be 0 or an int in [16, 512], got {neural_hidden_dim!r}")
        try:
            parsed_neural_h = operator.index(neural_hidden_dim)
        except TypeError as exc:
            raise ValueError(f"neural_hidden_dim must be 0 or an int in [16, 512], got {neural_hidden_dim!r}") from exc
        if parsed_neural_h != 0 and not 16 <= parsed_neural_h <= 512:
            raise ValueError(f"neural_hidden_dim must be 0 or lie in [16, 512], got {parsed_neural_h}")
        if isinstance(neural_max_epochs, (bool, np.bool_)):
            raise ValueError(f"neural_max_epochs must be an int in [1, 1000], got {neural_max_epochs!r}")
        try:
            parsed_neural_ep = operator.index(neural_max_epochs)
        except TypeError as exc:
            raise ValueError(f"neural_max_epochs must be an int in [1, 1000], got {neural_max_epochs!r}") from exc
        if not 1 <= parsed_neural_ep <= 1000:
            raise ValueError(f"neural_max_epochs must lie in [1, 1000], got {parsed_neural_ep}")
        if isinstance(rff_n_features, (bool, np.bool_)):
            raise ValueError(f"rff_n_features must be an int in [8, 2048], got {rff_n_features!r}")
        try:
            parsed_rff_n = operator.index(rff_n_features)
        except TypeError as exc:
            raise ValueError(f"rff_n_features must be an int in [8, 2048], got {rff_n_features!r}") from exc
        if not 8 <= parsed_rff_n <= 2048:
            raise ValueError(f"rff_n_features must lie in [8, 2048], got {parsed_rff_n}")
        if isinstance(multiclass_temperature, (bool, np.bool_)):
            mc_temp_norm: Union[str, bool] = bool(multiclass_temperature)
        elif isinstance(multiclass_temperature, str) and multiclass_temperature == "auto":
            mc_temp_norm = "auto"
        else:
            raise ValueError(f"multiclass_temperature must be 'auto', True or False, got {multiclass_temperature!r}")
        if isinstance(successive_halving, (bool, np.bool_)):
            sh_norm: Union[str, bool] = bool(successive_halving)
        elif isinstance(successive_halving, str) and successive_halving == "auto":
            sh_norm = "auto"
        else:
            raise ValueError(f"successive_halving must be 'auto', True or False, got {successive_halving!r}")
        for pname, pval, pmin in (
            ("stage1_nfold", stage1_nfold, 2),
            ("stage1_rounds", stage1_rounds, 10),
            ("stage1_early_stopping", stage1_early_stopping, 0),
            ("stage2_top_k", stage2_top_k, 2),
        ):
            if isinstance(pval, (bool, np.bool_)):
                raise ValueError(f"{pname} must be an int >= {pmin}, got {pval!r}")
            try:
                ival = operator.index(pval)
            except TypeError as exc:
                raise ValueError(f"{pname} must be an int >= {pmin}, got {pval!r}") from exc
            if ival < pmin:
                raise ValueError(f"{pname} must be >= {pmin}, got {ival}")
        if include_linear_trees not in ("auto", True, False):
            raise ValueError(f"include_linear_trees must be 'auto', True or False, got {include_linear_trees!r}")
        if meta_learner not in ("linear", "gbdt_residual", "auto"):
            raise ValueError(f"meta_learner must be 'linear', 'gbdt_residual' or 'auto', got {meta_learner!r}")
        if l2_eval_mode not in ("fast", "nested"):
            raise ValueError(f"l2_eval_mode must be 'fast' or 'nested', got {l2_eval_mode!r}")
        if not 0.0 < float(imbalance_threshold) <= 0.5:
            raise ValueError(f"imbalance_threshold must lie in (0, 0.5], got {imbalance_threshold}")
        if batch_mode not in ("by_family", "all_at_once"):
            raise ValueError(f"batch_mode must be 'by_family' or 'all_at_once', got {batch_mode!r}")
        if isinstance(nfold, str):
            if nfold != "auto":
                raise ValueError(f"nfold must be 'auto' or an int >= 2, got {nfold!r}")
            parsed_nfold: Union[int, str] = "auto"
        elif isinstance(nfold, bool):
            raise ValueError(f"nfold must be 'auto' or an int >= 2, got {nfold!r}")
        else:
            try:
                parsed_nfold = operator.index(nfold)
            except TypeError as exc:
                raise ValueError(f"nfold must be 'auto' or an int >= 2, got {nfold!r}") from exc
            if parsed_nfold < 2:
                raise ValueError(f"nfold must be 'auto' or an int >= 2, got {nfold!r}")
        self.task = task
        self.num_class = int(num_class) if num_class is not None else None
        self.num_class_: int = int(num_class) if num_class is not None else 1
        self.class_intercepts_: Optional[np.ndarray] = None
        self.specs_input = list(specs) if specs is not None else None
        self.preset = preset
        self.base_params = dict(base_params) if base_params is not None else {}
        self.nfold: Union[int, str] = parsed_nfold
        self.nfold_: int = 5 if isinstance(parsed_nfold, str) else parsed_nfold
        self.num_boost_round = int(num_boost_round)
        self.early_stopping_rounds = int(early_stopping_rounds)
        self.selector = selector
        self.include_oblique = bool(include_oblique)
        self.oblique_projections = int(oblique_projections)
        self.oblique_supervised_fraction: Union[str, float] = (
            "auto" if oblique_supervised_fraction == "auto" else float(oblique_supervised_fraction)
        )
        self.oblique_ridge_lambda = float(oblique_ridge_lambda)
        self.missing_summary = missing_summary
        self.include_linear_trees = include_linear_trees
        self.include_sparse_oblique: Union[str, bool] = include_sparse_oblique_norm
        self.meta_learner = meta_learner
        self.l2_eval_mode = l2_eval_mode
        if isinstance(oblique_density, (int, float)) and not isinstance(oblique_density, bool):
            self.oblique_density: Union[float, Tuple[float, ...]] = float(oblique_density)
        elif isinstance(oblique_density, Sequence) and not isinstance(oblique_density, (str, bytes)):
            if len(oblique_density) == 0:
                raise ValueError("oblique_density sequence must be non-empty")
            self.oblique_density = tuple(float(d) for d in oblique_density)
        else:
            raise ValueError("oblique_density must be a number or a non-empty sequence of numbers")
        self.batch_mode = batch_mode
        self.device_type = device_type
        self.seed = int(seed)
        self.compression = compression
        self.compression_kwargs = dict(compression_kwargs) if compression_kwargs is not None else None
        self.compressed_model_: Optional[Any] = None
        self._compression_spec: Optional[Tuple[str, Dict[str, Any]]] = None
        self._compression_cleared_by_select_: bool = False
        self.imbalance = imbalance
        self.imbalance_threshold = float(imbalance_threshold)
        self.tomek_max_pairs = int(tomek_max_pairs)
        self.threshold_metric = str(threshold_metric)
        self.threshold_beta = float(threshold_beta)
        self.cat_ctr = cat_ctr
        self.cat_ctr_max_order: Union[int, str] = (
            "auto" if isinstance(cat_ctr_max_order, str) else int(cat_ctr_max_order)
        )
        self.cat_ctr_max_pairs: Union[int, str] = (
            "auto" if isinstance(cat_ctr_max_pairs, str) else int(cat_ctr_max_pairs)
        )
        self.cat_ctr_priors: Union[str, Tuple[float, ...]] = (
            "auto" if isinstance(cat_ctr_priors, str) else tuple(float(p) for p in cat_ctr_priors)
        )
        self.cat_ctr_nested: Union[str, bool] = cat_ctr_nested_norm
        self.cat_ctr_nested_applied_: bool = False
        self.cat_high_card_threshold = int(cat_high_card_threshold)
        self.small_n_scaling = bool(small_n_scaling)
        self.auto_max_bin = bool(auto_max_bin)
        self.skewed_target = skewed_target
        self.promote_binary_cats = bool(promote_binary_cats)
        self.feature_interactions = feature_interactions
        self.groupby_aggs = groupby_aggs
        self.freq_encoding = freq_encoding
        self.row_stats = row_stats
        self.parse_datetimes = parse_datetimes
        self._skip_cat_datetime_auto: bool = False
        self.sparse_svd: Union[str, bool] = sparse_svd_norm
        self.sparse_svd_rank: int = parsed_svd_rank
        self.cat_ctr_rsfc = cat_ctr_rsfc
        self.oblique_rank_gauss = oblique_rank_gauss_norm
        self.n_repeats: Union[int, str] = parsed_n_repeats
        self.sparse_pruning: Union[str, bool] = sparse_pruning_norm
        self.sparse_missing_threshold: float = sparse_thr_f
        self.sparse_gain_threshold: float = sparse_gain_thr_f
        self.sparse_min_oof_gain: float = sparse_min_gain_f
        self.rff_kernel: Union[str, bool] = rff_kernel_norm
        self.rff_n_features: int = parsed_rff_n
        self.neural_tabular: Union[str, bool] = neural_tabular_norm
        self.neural_k: int = parsed_neural_k
        self.neural_hidden_dim: int = parsed_neural_h
        self.neural_max_epochs: int = parsed_neural_ep
        self.multiclass_temperature: Union[str, bool] = mc_temp_norm
        self.successive_halving: Union[str, bool] = sh_norm
        self.stage1_nfold: int = int(stage1_nfold)
        self.stage1_rounds: int = int(stage1_rounds)
        self.stage1_early_stopping: int = int(stage1_early_stopping)
        self.stage2_top_k: int = int(stage2_top_k)
        self.time_limit: Optional[float] = (
            _validate_time_limit_sec(time_limit, "time_limit") if time_limit is not None else None
        )
        self.time_limit_reached_: bool = False
        self.soft_labels: bool = bool(soft_labels)
        self._soft_labels: bool = self._resolve_soft_labels()

        self.specs_: List[ModelSpec] = []
        self.successive_halving_applied_: bool = False
        self.stage1_n_candidates_: int = 0
        self.stage2_n_promoted_: int = 0
        self.stage1_screened_stats_: List[Dict[str, Any]] = []
        self.rff_model_: Optional[RFFKernelModel] = None
        self.rff_applied_: bool = False
        self.rff_weight_: float = 0.0
        self._rff_spec_idx_: Optional[int] = None
        self._rff_num_cols: Optional[List[Any]] = None
        self._rff_num_positions: Optional[List[int]] = None
        self._rff_only_intercept_: float = 0.0
        self.neural_model_: Optional[NeuralTabularModel] = None
        self.neural_models_: List[NeuralTabularModel] = []
        self.neural_zoo_models_: List[List[NeuralTabularModel]] = []
        self.neural_applied_: bool = False
        self.neural_weight_: float = 0.0
        self._neural_spec_idx_: Optional[int] = None
        self._neural_spec_indices_: List[int] = []
        self._neural_selected_entries_: List[Tuple[List[NeuralTabularModel], float]] = []
        self._neural_num_cols: List[Any] = []
        self._neural_num_positions: Optional[List[int]] = None
        self._neural_cat_cols: List[Any] = []
        self._neural_cat_positions: Optional[List[int]] = None
        self._neural_cat_vocabs: Dict[Any, List[Any]] = {}
        self._neural_only_intercept_: float = 0.0
        self._l2_neural_entries: List[Tuple[int, List[NeuralTabularModel]]] = []
        self.multiclass_temperature_: float = 1.0
        self.multiclass_temperature_applied_: bool = False
        # how the selector made probabilities from the blend: "softmax" or "class_shares" (forests only)
        self.multiclass_output_: Optional[str] = None
        self._candidates_only_forests_: Optional[bool] = None
        self.n_repeats_: int = 1
        self.repeated_cv_mode_: str = "single"
        self.repeated_fold_ids_: Optional[np.ndarray] = None
        self.sparse_pruning_applied_: bool = False
        self.sparse_features_pruned_: int = 0
        self.sparse_pruned_ratio_: float = 0.0
        self.small_n_applied_: bool = False
        self.auto_max_bin_: Optional[int] = None
        self.target_skewness_: Optional[float] = None
        self.skewed_target_applied_: bool = False
        self.promoted_binary_cat_indices_: List[int] = []
        self._promoted_binary_cat_vocabs: Dict[Any, List[Any]] = {}
        self.feature_pool_: Optional[FeaturePool] = None
        self.feature_pool_applied_: bool = False
        self.sparse_svd_rank_: int = 0
        self._n_after_fp_features: Optional[int] = None
        self._datetime_specs: List[Tuple[Any, int]] = []
        self._datetime_input_columns: List[Any] = []
        self.datetime_cols_parsed_: List[Any] = []
        self.log_target_boosters_: List[Tuple[Booster, float, float, float, float]] = []
        self._log_target_params: Dict[int, Any] = {}
        self.link_target_boosters_: List[Tuple[Booster, float, Optional[Tuple[float, float]]]] = []
        self._link_target_only_intercept: float = 0.0
        self._is_intercept_only_link_: bool = False
        # Signed magnitude candidates: one two-model composite Booster per spec index.
        self._signed_models_: Dict[int, Booster] = {}
        self.signed_magnitude_boosters_: List[Tuple[Booster, float]] = []
        self._signed_only_intercept_ = 0.0
        self._l2_signed_entries: List[Tuple[int, Booster]] = []
        self._hybrid_booster_: Optional[Booster] = None
        self._train_pandas_categorical_: Optional[List[List[Any]]] = None
        self.feature_names_: Optional[List[str]] = None
        self._log_target_only_intercept: float = 0.0
        self.minority_rate_: Optional[float] = None
        self.imbalance_applied_: bool = False
        self.cat_ctr_applied_: bool = False
        self.cat_ctr_pool_: Optional[CatCTRPool] = None
        self._n_after_ctr_features: Optional[int] = None
        self.na_summary_blocks_: int = 0
        self.na_rate_: float = 0.0
        self.tomek_rows_removed_: int = 0
        self.tomek_skipped_: bool = False
        self.optimal_threshold_: float = 0.5
        self.threshold_stats_: Optional[Dict[str, float]] = None
        self.family_boosters_: List[List[Booster]] = []
        self.oof_raw_: Optional[np.ndarray] = None
        self.fold_ids_: Optional[np.ndarray] = None
        self.y_train_: Optional[np.ndarray] = None
        self.selection_: Optional[SelectionResult] = None
        self.oblique_pool_: Optional[ObliquePool] = None
        self._oblique_num_cols: Optional[List[Any]] = None
        self._oblique_raw_col_indices: Optional[List[int]] = None
        self._n_raw_features: Optional[int] = None
        self._is_dataframe: bool = False
        self.unified_booster_: Optional[Booster] = None
        self.linear_booster_: Optional[Booster] = None
        self.selected_uses_oblique_: bool = False
        self.raw_booster_: Optional[Booster] = None
        self.oblique_booster_: Optional[Booster] = None
        self.raw_prob_boosters_: List[Tuple[Booster, float]] = []
        self.oblique_prob_boosters_: List[Tuple[Booster, float]] = []
        self.l2_applied_: bool = False
        self.l2_eval_mode_: Optional[str] = None
        self.l2_oof_metric_: Optional[float] = None
        self.l2_nested_l1_oof_: Optional[np.ndarray] = None
        self.l2_nested_l2_oof_: Optional[np.ndarray] = None
        self.l2_nested_l1_metric_: Optional[float] = None
        self.l2_nested_l2_metric_: Optional[float] = None
        self.l2_booster_: Optional[Booster] = None
        self.l1_strided_booster_: Optional[Booster] = None
        self._l2_surviving_indices: List[int] = []
        self._l2_top_col_indices: List[int] = []
        self._l2_surviving_weights: Optional[np.ndarray] = None
        self._l2_intercept: float = 0.0
        self._l2_is_hybrid_: bool = False
        self._l2_tree_positions: List[int] = []
        self._l2_linear_entries: List[Tuple[int, Booster, Optional[Tuple[float, float]]]] = []
        self._l2_log_entries: List[Tuple[int, List[Tuple[Booster, float, float, float]]]] = []
        self._l2_link_entries: List[Tuple[int, Booster, Optional[Tuple[float, float]]]] = []
        self._l2_rff_pos: Optional[int] = None
        self._l2_neural_pos: Optional[int] = None
        self.timings_: Dict[str, Any] = {}
        self.family_stats_: List[Dict[str, Any]] = []
        self.total_trees_trained_: int = 0
        self.selected_trees_: int = 0

    def _resolve_soft_labels(self) -> bool:
        """Resolve the ensemble and spec settings to one value, refusing every option soft labels rule out."""
        specs = self.specs_input or []
        votes = {bool(self.soft_labels if sp.soft_labels is None else sp.soft_labels) for sp in specs}
        if len(votes) > 1 or (self.soft_labels and votes == {False}):
            raise ValueError(
                "All families of a DiverseEnsemble share one target, so ModelSpec.soft_labels must agree: "
                "set DiverseEnsemble(soft_labels=True) and leave ModelSpec.soft_labels unset."
            )
        soft = votes.pop() if votes else self.soft_labels
        if not soft:
            for where, params in [("base_params", self.base_params)] + [(f"spec {s.name!r}", s.params) for s in specs]:
                objective = str(_canonicalize_params(params).get("objective", "")).strip().lower()
                if self.task == "binary" and objective in _SOFT_LABEL_OBJECTIVES:
                    raise ValueError(f"{where} sets objective={objective!r}; use DiverseEnsemble(soft_labels=True).")
            return False
        if self.task != "binary":
            raise ValueError(f"soft_labels=True requires task='binary', got task={self.task!r}")
        if self.imbalance is True:
            raise ValueError("soft_labels=True does not support imbalance=True: soft labels have no minority class.")
        _check_soft_label_selector(self.selector)
        _check_soft_label_params(self.base_params, "base_params")
        for sp in specs:
            _check_soft_label_params(sp.params, f"spec {sp.name!r}")
            if isinstance(sp.rows, (BalancedRUS, BalancedROS)) or sp.tomek:
                raise ValueError(
                    f"soft_labels=True does not support BalancedRUS / BalancedROS / tomek (spec {sp.name!r}): "
                    "they resample hard 0/1 classes."
                )
        return True

    def _resolved_oblique_density(self, n_num_cols: int) -> Union[float, Tuple[float, ...]]:
        cap = float(max(1, int(n_num_cols)))
        raw_dens = self.oblique_density if isinstance(self.oblique_density, tuple) else (self.oblique_density,)
        dens_in = [
            cap if np.isposinf(float(d)) else (1.0 if (np.isnan(float(d)) or np.isneginf(float(d))) else float(d))
            for d in raw_dens
        ]
        plan = _plan_auto_gating_native({"oblique_densities": dens_in, "oblique_n_num_cols": int(n_num_cols)})
        dedup = [float(d) for d in plan["oblique_densities"]]
        return dedup[0] if len(dedup) == 1 else tuple(dedup)

    def _resolve_categorical_schema(
        self, X: Any, base_params: Optional[Dict[str, Any]] = None
    ) -> Tuple[bool, List[int], List[int], List[int], bool]:
        """Resolve effective categorical columns, cardinalities, promotable binary indices, and parse status."""
        cf: Any = None
        if base_params is not None:
            for alias in _ConfigAliases.get("categorical_feature"):
                val = base_params.get(alias)
                if val is not None and val != "auto" and val != "":
                    cf = val
                    break

        is_df = PANDAS_INSTALLED and isinstance(X, pd_DataFrame)
        if cf is not None:
            ncol = int(X.shape[1]) if hasattr(X, "shape") and len(X.shape) == 2 else 0
            col_to_idx = {str(c): j for j, c in enumerate(X.columns)} if is_df else {}
            parsed_idx: List[int] = []
            unparsed = False
            if isinstance(cf, str):
                s = cf.strip()
                if s.startswith("name:"):
                    if not is_df:
                        unparsed = True
                    else:
                        toks = [t.strip() for t in s[5:].split(",") if t.strip()]
                        for tok in toks:
                            if tok in col_to_idx:
                                parsed_idx.append(col_to_idx[tok])
                            else:
                                unparsed = True
                else:
                    toks = [t.strip() for t in s.split(",") if t.strip()]
                    for tok in toks:
                        if tok.lstrip("-").isdigit() and 0 <= int(tok) < ncol:
                            parsed_idx.append(int(tok))
                        else:
                            unparsed = True
            elif isinstance(cf, Sequence) and not isinstance(cf, (bytes, bytearray)):
                for item in cf:
                    if isinstance(item, (int, np.integer)) and not isinstance(item, bool) and 0 <= int(item) < ncol:
                        parsed_idx.append(int(item))
                    elif is_df and isinstance(item, str) and item in col_to_idx:
                        parsed_idx.append(col_to_idx[item])
                    else:
                        unparsed = True
            else:
                unparsed = True
            cat_idx = sorted(set(parsed_idx))
            cards: List[int] = []
            promotable: List[int] = []
            raw_arr = None if is_df else np.asarray(X)
            for j in cat_idx:
                if is_df and str(X.iloc[:, j].dtype) == "category":
                    card = int(len(X.iloc[:, j].cat.categories))
                    cards.append(card)
                    if not unparsed and card == 2 and not X.iloc[:, j].cat.ordered:
                        promotable.append(j)
                else:
                    if is_df:
                        col = X.iloc[:, j].to_numpy(dtype=np.float64, na_value=np.nan)
                    else:
                        assert raw_arr is not None
                        col = raw_arr[:, j].astype(np.float64, copy=False)
                    fin = col[np.isfinite(col)]
                    valid = fin[fin >= 0.0]
                    uniq = np.unique(valid)
                    card = int(uniq.size)
                    cards.append(card)
                    if (
                        not unparsed
                        and card == 2
                        and bool(np.all(fin >= 0.0))
                        and set(uniq.tolist()).issubset({0.0, 1.0})
                    ):
                        promotable.append(j)
            return len(cat_idx) > 0, cat_idx, cards, promotable, unparsed

        if is_df:
            cat_idx = [j for j, c in enumerate(X.columns) if str(X[c].dtype) == "category"]
            cards = [int(len(X.iloc[:, j].cat.categories)) for j in cat_idx]
            promotable = [
                j for j, card in zip(cat_idx, cards, strict=True) if card == 2 and not X.iloc[:, j].cat.ordered
            ]
            return len(cat_idx) > 0, cat_idx, cards, promotable, False
        return False, [], [], [], False

    def _detect_categoricals(
        self, X: Any, base_params: Optional[Dict[str, Any]] = None
    ) -> Tuple[bool, List[int], List[int]]:
        has_cats, cat_idx, cards, _, _ = self._resolve_categorical_schema(X, base_params)
        return has_cats, cat_idx, cards

    def _effective_sparse_gain_threshold(self, n_rows: int) -> float:
        plan = _plan_auto_gating_native(
            {
                "n_rows": int(n_rows),
                "n_raw_features": int(self._n_raw_features or 0),
                "sparse_missing_threshold": float(self.sparse_missing_threshold),
                "sparse_gain_threshold": float(self.sparse_gain_threshold),
            }
        )
        return float(plan["effective_sparse_gain_threshold"])

    def _should_apply_cat_ctr(self, cat_idx: List[int], cards: List[int]) -> bool:
        if not cat_idx:
            return False
        plan = _plan_auto_gating_native({"ctr_cat_cards": [int(c) for c in cards], "cat_ctr": _tri_state(self.cat_ctr)})
        return bool(plan["should_apply_cat_ctr"])

    def _compute_na_summary_any(self, X: Any, na_blocks: int) -> np.ndarray:
        """Compute ``[total_na, blk_0_na, ..., blk_{B-1}_na]`` natively via C++ matching EmbeddedObliquePool."""
        if PANDAS_INSTALLED and isinstance(X, pd_DataFrame):
            expected_cats = (
                getattr(self.cat_ctr_pool_, "_pandas_categorical", None) if self.cat_ctr_pool_ is not None else None
            )
            mat_f64, _, _ = _encode_dataframe_for_ctr(X, pandas_categorical=expected_cats)
            return compute_missing_summary(mat_f64, na_blocks=na_blocks, dtype=np.float32)
        if _is_scipy_spmatrix(X):
            csr = X.tocsr()
            n_rows, n_cols = csr.shape
            out = np.zeros((n_rows, 1 + na_blocks), dtype=np.float32)
            if n_rows == 0 or n_cols == 0 or csr.nnz == 0:
                return out
            nan_mask = np.isnan(csr.data) if np.issubdtype(csr.data.dtype, np.floating) else None
            if nan_mask is None or not np.any(nan_mask):
                return out
            rows = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(csr.indptr))[nan_mask]
            cols = csr.indices[nan_mask].astype(np.int64)
            np.add.at(out[:, 0], rows, 1.0)
            blks = (cols * na_blocks) // n_cols
            np.add.at(out, (rows, 1 + blks), 1.0)
            return out
        return compute_missing_summary(np.asarray(X), na_blocks=na_blocks, dtype=np.float32)

    def _detect_missing_rate(self, X: Any) -> float:
        if PANDAS_INSTALLED and isinstance(X, pd_DataFrame):
            if X.size == 0:
                return 0.0
            return float(X.isna().to_numpy(dtype=np.bool_, copy=False).sum()) / float(X.size)
        if _is_scipy_spmatrix(X):
            n_rows, n_cols = X.shape
            total = int(n_rows) * int(n_cols)
            if total == 0 or X.nnz == 0 or not np.issubdtype(X.data.dtype, np.floating):
                return 0.0
            return float(np.isnan(X.data).sum()) / float(total)
        arr = np.asarray(X)
        if arr.size == 0 or not np.issubdtype(arr.dtype, np.floating):
            return 0.0
        return float(np.isnan(arr).sum()) / float(arr.size)

    def _extract_oblique_df_numeric(self, X: Any, num_cols: Sequence[Any]) -> np.ndarray:
        """Extract contiguous float32 numeric matrix from a DataFrame, converting promoted binary cats via codes."""
        vocabs = getattr(self, "_promoted_binary_cat_vocabs", {})
        has_cat = any(str(X[c].dtype) == "category" for c in num_cols)
        if not has_cat:
            return np.ascontiguousarray(X[list(num_cols)].to_numpy(dtype=np.float32, na_value=np.nan))
        cols_out: List[np.ndarray] = []
        for c in num_cols:
            s = X[c]
            if str(s.dtype) == "category":
                if c not in vocabs:
                    raise FalcataError(f"Missing fitted category vocabulary for promoted column {c!r}.")
                if list(s.cat.categories) != vocabs[c]:
                    s = s.cat.set_categories(vocabs[c])
                codes = s.cat.codes.to_numpy()
                arr = codes.astype(np.float32, copy=True)
                if len(codes) > 0:
                    neg = codes < 0
                    if neg.any():
                        arr[neg] = np.nan
                cols_out.append(arr)
            else:
                cols_out.append(s.to_numpy(dtype=np.float32, na_value=np.nan))
        return np.ascontiguousarray(np.column_stack(cols_out), dtype=np.float32)

    def _fit_transform_oblique(
        self,
        X: Any,
        *,
        preferred_num_cols: Optional[List[Any]] = None,
        y: Optional[np.ndarray] = None,
    ) -> Tuple[Any, Optional[ObliquePool], Optional[List[Any]]]:
        raw_sup = getattr(self, "oblique_supervised_fraction", 0.0)
        n_rows_ob = int(X.shape[0]) if hasattr(X, "shape") else 0
        if self.task == "multiclass":
            sup_frac = 0.0
        else:
            sup_frac = (0.5 if n_rows_ob >= 4000 else 0.0) if raw_sup == "auto" else float(raw_sup)
        ridge_lam = float(getattr(self, "oblique_ridge_lambda", 10.0))
        if PANDAS_INSTALLED and isinstance(X, pd_DataFrame):
            if preferred_num_cols is not None and len(preferred_num_cols) >= 2:
                num_cols = list(preferred_num_cols)
            else:
                num_cols = [c for c in X.columns if str(X[c].dtype) != "category"]
            if len(num_cols) < 2:
                return X, None, None
            X_num = self._extract_oblique_df_numeric(X, num_cols)
            pool = ObliquePool(
                num_projections=self.oblique_projections,
                density=self._resolved_oblique_density(len(num_cols)),
                seed=self.seed,
                rank_gauss=self.oblique_rank_gauss,
            )
            X_aug_num = pool.fit_transform(X_num, y=y, supervised_fraction=sup_frac, ridge_lambda=ridge_lam)
            z_mat = X_aug_num[:, X_num.shape[1] :]
            z_df = pd_DataFrame(
                z_mat,
                index=X.index,
                columns=[f"__oblique_{i}" for i in range(z_mat.shape[1])],
            )
            import pandas as pd  # noqa: PLC0415

            return pd.concat([X, z_df], axis=1), pool, num_cols
        raw_arr = np.asarray(X)
        if raw_arr.ndim != 2 or raw_arr.shape[1] < 2:
            return np.ascontiguousarray(raw_arr), None, None
        out_dtype = np.float64 if raw_arr.dtype in (np.float64, np.int64, np.uint64) else np.float32
        X_arr = np.ascontiguousarray(raw_arr, dtype=out_dtype)
        if preferred_num_cols is not None and len(preferred_num_cols) >= 2:
            idx_list = [int(i) for i in preferred_num_cols]
            X_sub = np.ascontiguousarray(X_arr[:, idx_list], dtype=out_dtype)
            pool = ObliquePool(
                num_projections=self.oblique_projections,
                density=self._resolved_oblique_density(X_sub.shape[1]),
                seed=self.seed,
                rank_gauss=self.oblique_rank_gauss,
            )
            z_mat = pool.fit_transform(
                X_sub, dtype=out_dtype, y=y, supervised_fraction=sup_frac, ridge_lambda=ridge_lam
            )[:, X_sub.shape[1] :]
            return np.ascontiguousarray(np.hstack([X_arr, z_mat]), dtype=out_dtype), pool, idx_list
        pool = ObliquePool(
            num_projections=self.oblique_projections,
            density=self._resolved_oblique_density(X_arr.shape[1]),
            seed=self.seed,
            rank_gauss=self.oblique_rank_gauss,
        )
        return (
            pool.fit_transform(X_arr, dtype=out_dtype, y=y, supervised_fraction=sup_frac, ridge_lambda=ridge_lam),
            pool,
            None,
        )

    @staticmethod
    def _expand_datetime_frame(
        X: Any,
        col_order: Sequence[Any],
        parsed_map: Dict[Any, np.ndarray],
    ) -> Any:
        """Expand fitted datetime columns in exact fitted schema order with float64 pairwise diffs."""
        import pandas as pd  # noqa: PLC0415

        parts: List[Any] = []
        days_cols_f64: List[Tuple[str, np.ndarray]] = []
        for col in col_order:
            if col in parsed_map:
                feats_f64 = parsed_map[col]
                cname = str(col)
                dt_df = pd.DataFrame(
                    feats_f64.astype(np.float32),
                    index=X.index,
                    columns=[f"__dt_{cname}_{part}" for part in _DATETIME_PARTS],
                )
                parts.append(dt_df)
                days_cols_f64.append((cname, feats_f64[:, 0]))
            else:
                parts.append(X[[col]])
        if len(days_cols_f64) >= 2:
            diff_data: Dict[str, np.ndarray] = {}
            for i in range(len(days_cols_f64)):
                for j in range(i + 1, len(days_cols_f64)):
                    diff_data[f"__dt_diff_{days_cols_f64[i][0]}_{days_cols_f64[j][0]}"] = (
                        days_cols_f64[i][1] - days_cols_f64[j][1]
                    ).astype(np.float32)
            parts.append(pd.DataFrame(diff_data, index=X.index))
        return pd.concat(parts, axis=1)

    @staticmethod
    def _datetime_sources(col_order: Sequence[Any], parsed: Any) -> List[Tuple[Any, Any]]:
        """Return the two input columns behind each column of :meth:`_expand_datetime_frame` (twice the same for one)."""
        sources: List[Tuple[Any, Any]] = []
        for col in col_order:
            sources.extend([(col, col)] * (len(_DATETIME_PARTS) if col in parsed else 1))
        dates = [col for col in col_order if col in parsed]
        # keyed by name as there: a difference whose name repeats replaces the earlier one
        diffs = {f"__dt_diff_{a}_{b}": (a, b) for i, a in enumerate(dates) for b in dates[i + 1 :]}
        return sources + list(diffs.values())

    def _fit_parse_datetimes(self, X: Any, base_params: Dict[str, Any]) -> Any:
        """Detect string/categorical datetime columns via native C++ FLC_ParseDatetimeStrings and expand to numerics."""
        self._datetime_specs = []
        self._datetime_input_columns = []
        self.datetime_cols_parsed_ = []
        if self.parse_datetimes is False:
            return X
        skip_cat_auto = bool(
            getattr(self, "_skip_cat_datetime_auto", False)
            or (self.parse_datetimes == "auto" and self.compression is not None)
        )
        if not (PANDAS_INSTALLED and isinstance(X, pd_DataFrame)):
            return X
        if X.shape[0] < 4:
            return X

        # Collect any columns explicitly pinned as categorical_feature so datetime expansion never
        # silently hijacks them or shifts explicit integer indices.
        explicit_cf_key: Optional[str] = None
        explicit_cf_val: Any = None
        for alias in _ConfigAliases.get("categorical_feature"):
            if alias in base_params and base_params[alias] not in (None, "auto", ""):
                explicit_cf_key = alias
                explicit_cf_val = base_params[alias]
                break
        pinned_cat_cols: set[Any] = set()
        if explicit_cf_val is not None:
            raw_items: List[Any] = (
                [s.strip() for s in explicit_cf_val.split(",") if s.strip()]
                if isinstance(explicit_cf_val, str)
                else list(explicit_cf_val)
                if isinstance(explicit_cf_val, Sequence)
                else []
            )
            for item in raw_items:
                if isinstance(item, (int, np.integer)) and 0 <= int(item) < X.shape[1]:
                    pinned_cat_cols.add(X.columns[int(item)])
                elif isinstance(item, str):
                    if item.startswith("name:"):
                        pinned_cat_cols.add(item[5:])
                    elif item.isdigit() and 0 <= int(item) < X.shape[1]:
                        pinned_cat_cols.add(X.columns[int(item)])
                    else:
                        pinned_cat_cols.add(item)

        detected: List[Tuple[Any, int, np.ndarray]] = []
        for col in X.columns:
            if col in pinned_cat_cols and self.parse_datetimes == "auto":
                continue
            s = X[col]
            dt_str = str(s.dtype)
            is_str_like = dt_str in ("object", "string", "str") or dt_str.startswith("string[")
            if dt_str == "category":
                if skip_cat_auto:
                    continue
                cats = s.cat.categories
                is_str_like = len(cats) >= 4 and (
                    str(cats.dtype) in ("object", "string", "str") or str(cats.dtype).startswith("string[")
                )
            if not is_str_like:
                continue
            vals = s.tolist()
            fmt, feats = parse_datetime_column_native(vals, format_hint=0, dtype=np.float64)
            if fmt > 0 and feats is not None:
                detected.append((col, fmt, feats))
        if not detected:
            return X

        self._datetime_specs = [(col, fmt) for col, fmt, _ in detected]
        self._datetime_input_columns = list(X.columns)
        self.datetime_cols_parsed_ = [col for col, _, _ in detected]
        parsed_map = {col: feats for col, _, feats in detected}

        # Remap any explicit integer categorical_feature indices after datetime columns expand (1 -> 6 cols).
        if explicit_cf_key is not None and explicit_cf_val is not None:
            old_to_new: Dict[int, int] = {}
            new_pos = 0
            for old_idx, col in enumerate(X.columns):
                if col in parsed_map:
                    new_pos += 6
                else:
                    old_to_new[old_idx] = new_pos
                    new_pos += 1
            if isinstance(explicit_cf_val, str):
                remapped_parts: List[str] = []
                for tok in (t.strip() for t in explicit_cf_val.split(",") if t.strip()):
                    if tok.isdigit():
                        oi = int(tok)
                        if oi in old_to_new:
                            remapped_parts.append(str(old_to_new[oi]))
                    elif tok.startswith("name:"):
                        if tok[5:] not in parsed_map:
                            remapped_parts.append(tok)
                    elif tok not in parsed_map:
                        remapped_parts.append(tok)
                base_params[explicit_cf_key] = ",".join(remapped_parts) if remapped_parts else "auto"
            elif isinstance(explicit_cf_val, Sequence):
                remapped_list: List[Any] = []
                for item in explicit_cf_val:
                    if isinstance(item, (int, np.integer)):
                        oi = int(item)
                        if oi in old_to_new:
                            remapped_list.append(old_to_new[oi])
                    elif item not in parsed_map:
                        remapped_list.append(item)
                base_params[explicit_cf_key] = remapped_list if remapped_list else "auto"

        return self._expand_datetime_frame(X, self._datetime_input_columns, parsed_map)

    def _apply_parse_datetimes(self, X: Any) -> Any:
        """Apply fitted native C++ datetime-string parsing in exact fitted column order."""
        specs = getattr(self, "_datetime_specs", None)
        if not specs or not (PANDAS_INSTALLED and isinstance(X, pd_DataFrame)):
            return X
        spec_map = dict(specs)
        fitted_cols = getattr(self, "_datetime_input_columns", None) or list(X.columns)
        missing_dt = [c for c in spec_map if c not in X.columns]
        if missing_dt:
            # Input may already be datetime-expanded (e.g. from transform_features).
            if all(f"__dt_{c}_days" in X.columns for c in spec_map):
                return X
            raise ValueError(f"Missing fitted datetime columns at prediction time: {missing_dt!r}")
        missing_other = [c for c in fitted_cols if c not in X.columns]
        if missing_other:
            raise ValueError(f"Missing fitted input columns at prediction time: {missing_other!r}")
        parsed_map: Dict[Any, np.ndarray] = {}
        for col, fmt in specs:
            _, feats = parse_datetime_column_native(X[col].tolist(), format_hint=int(fmt), dtype=np.float64)
            assert feats is not None
            parsed_map[col] = feats
        return self._expand_datetime_frame(X, fitted_cols, parsed_map)

    def expand_datetimes(self, X: Any) -> Any:
        """Replace the date columns that ``parse_datetimes`` found during ``fit`` by their numeric features.

        The Booster of :meth:`to_booster` expects these columns instead of the date columns:
        ``ens.to_booster().predict(ens.expand_datetimes(X))``. Returns ``X`` unchanged if ``fit`` found none.
        """
        return self._apply_parse_datetimes(X)

    def transform_features(self, X: Any, *, device: Optional[str] = None) -> Any:
        """Transform raw input ``X`` into the unified feature space expected by :meth:`to_booster`."""
        return self._transform_features(self._in_training_column_order(self._apply_parse_datetimes(X)), device=device)

    def _transform_features(self, X: Any, *, device: Optional[str] = None) -> Any:
        if device is not None:
            pool_dev: Optional[str] = "metal" if str(device).strip().lower() == "metal" else "cpu"
        elif getattr(self, "effective_device_type_", "cpu") == "metal" and _has_metal_predictor():
            pool_dev = "metal"
        else:
            pool_dev = "cpu"
        X_cur = (
            self.cat_ctr_pool_.transform(X, copy_orig=True, dtype=np.float32, device=pool_dev)
            if self.cat_ctr_pool_ is not None
            else X
        )
        fp_pool = getattr(self, "feature_pool_", None)
        if fp_pool is not None:
            X_cur = fp_pool.transform(X_cur, copy_orig=True, dtype=np.float32, device=pool_dev)
        if self.oblique_pool_ is not None:
            X_cur = self._transform_oblique(X_cur)
        na_blocks = int(getattr(self, "na_summary_blocks_", 0))
        if na_blocks > 0:
            na_mat = self._compute_na_summary_any(X, na_blocks)
            if PANDAS_INSTALLED and isinstance(X_cur, pd_DataFrame):
                import pandas as pd  # noqa: PLC0415

                na_cols = ["__na_total"] + [f"__na_blk_{b}" for b in range(na_blocks)]
                na_df = pd_DataFrame(na_mat, index=X_cur.index, columns=na_cols)
                X_cur = pd.concat([X_cur, na_df], axis=1)
            else:
                X_arr = np.asarray(X_cur)
                X_cur = np.ascontiguousarray(np.hstack([X_arr, na_mat.astype(X_arr.dtype, copy=False)]))
        return X_cur

    def _transform_oblique(self, X: Any) -> Any:
        if self.oblique_pool_ is None:
            raise FalcataError("ObliquePool was not fitted.")
        if PANDAS_INSTALLED and isinstance(X, pd_DataFrame):
            assert self._oblique_num_cols is not None
            X_num = self._extract_oblique_df_numeric(X, self._oblique_num_cols)
            X_aug_num = self.oblique_pool_.transform(X_num)
            z_mat = X_aug_num[:, X_num.shape[1] :]
            z_df = pd_DataFrame(
                z_mat,
                index=X.index,
                columns=[f"__oblique_{i}" for i in range(z_mat.shape[1])],
            )
            import pandas as pd  # noqa: PLC0415

            return pd.concat([X, z_df], axis=1)
        raw_arr = np.asarray(X)
        out_dtype = np.float64 if raw_arr.dtype in (np.float64, np.int64, np.uint64) else np.float32
        X_arr = np.ascontiguousarray(raw_arr, dtype=out_dtype)
        if self._oblique_raw_col_indices is not None:
            X_sub = np.ascontiguousarray(X_arr[:, self._oblique_raw_col_indices], dtype=out_dtype)
            z_mat = self.oblique_pool_.transform(X_sub, dtype=out_dtype)[:, X_sub.shape[1] :]
            return np.ascontiguousarray(np.hstack([X_arr, z_mat]), dtype=out_dtype)
        return self.oblique_pool_.transform(X_arr, dtype=out_dtype)

    def _apply_interaction_masks(
        self,
        spec_feature_masks: Optional[Dict[int, np.ndarray]],
        n_total_feats: int,
        n_fp_inter: int,
        spec_indices: Sequence[int],
    ) -> Optional[Dict[int, np.ndarray]]:
        """Zero out synthetic FeaturePool pairwise interaction columns for ``mask_interactions=True`` specs."""
        if n_fp_inter <= 0 or self._n_after_ctr_features is None:
            return spec_feature_masks
        ctr_start = int(self._n_after_ctr_features)
        inter_end = min(n_total_feats, ctr_start + n_fp_inter)
        if ctr_start >= inter_end:
            return spec_feature_masks
        ones_all = np.ones(n_total_feats, dtype=np.uint8)
        out_masks: Dict[int, np.ndarray] = (
            dict(spec_feature_masks)
            if spec_feature_masks is not None
            else dict.fromkeys(range(len(self.specs_)), ones_all)
        )
        for i in spec_indices:
            if self.specs_[i].mask_interactions:
                base_m = np.array(out_masks.get(i, ones_all), dtype=np.uint8, copy=True)
                base_m[ctr_start:inter_end] = 0
                if int(base_m.sum()) > 0:
                    out_masks[i] = np.ascontiguousarray(base_m, dtype=np.uint8)
        return out_masks

    def _tomek_keep_mask(
        self, X: Any, y_arr: np.ndarray, fold_ids: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """CV-clean native Tomek-link keep mask + partner-fold exemption mask when any spec sets ``tomek=True``."""
        self.tomek_rows_removed_ = 0
        self.tomek_skipped_ = False
        if not any(sp.tomek for sp in self.specs_):
            return None, None
        n_rows = int(y_arr.shape[0])
        n_pos = int(np.sum(y_arr > 0.5))
        n_min = min(n_pos, n_rows - n_pos)
        if self.specs_input is None and self.tomek_max_pairs > 0 and n_min * n_rows > self.tomek_max_pairs:
            self.tomek_skipped_ = True
            warnings.warn(
                f"DiverseEnsemble: skipping automatic Tomek-link cleaning because n_min * n_rows "
                f"({n_min} * {n_rows} = {n_min * n_rows:,}) exceeds tomek_max_pairs={self.tomek_max_pairs:,}.",
                stacklevel=3,
            )
            return None, None
        X_num = _numeric_matrix_for_tomek(X)
        if X_num is None:
            warnings.warn(
                "DiverseEnsemble: Tomek-link cleaning needs at least one numeric feature; "
                "tomek=True specs train on all rows.",
                stacklevel=3,
            )
            return None, None
        dev = "cpu" if _resolve_diverse_device_type(self.device_type) == "cpu" else "auto"
        keep, exempt, _, _ = find_tomek_links_cv(
            X_num, y_arr, fold_ids, standardize=True, remove="majority", device=dev
        )
        self.tomek_rows_removed_ = int(np.sum(keep == 0))
        return keep, exempt

    def _attach_feature_pools(self, bst: Booster, *, zero_oblique: bool) -> None:
        """Embed the fitted feature pools, so that ``bst`` accepts raw input columns."""
        na_blocks = int(self.na_summary_blocks_)
        if self.oblique_pool_ is not None or na_blocks > 0:
            bst.set_oblique_pool(
                self.oblique_pool_,
                num_raw_features=self._n_after_fp_features,
                raw_col_indices=self._oblique_raw_col_indices,
                zero_terms=(self.oblique_pool_ is not None and zero_oblique),
                na_summary_blocks=na_blocks,
                na_raw_limit=int(self._n_raw_features or 0) if na_blocks > 0 else 0,
            )
        if self.feature_pool_ is not None:
            bst.set_feature_pool(self.feature_pool_)
        if self.cat_ctr_pool_ is not None:
            bst.set_cat_ctr_pool(self.cat_ctr_pool_)

    def _prepare_group_c_arrays(
        self,
        group_indices: List[int],
        ds: Dataset,
        base_params: Dict[str, Any],
        *,
        spec_feature_masks: Optional[Dict[int, np.ndarray]] = None,
        use_fold_members: bool = False,
        tomek_available: bool = False,
    ) -> Dict[str, Any]:
        """Pack per-family metadata arrays for FLC_EnsembleTrainGroup / FLC_EnsembleRunStage1Halving."""
        n_grp = len(group_indices)
        n_feat = ds.num_feature()
        strict = _validate_params_if_strict(base_params)
        ov_bytes: List[ctypes.c_char_p] = []
        fam_iters: List[int] = []
        fam_es: List[int] = []
        fam_archs: List[int] = []
        fam_deferred: List[int] = []
        row_policies: List[int] = []
        row_params: List[float] = []
        row_stoch: List[int] = []
        apply_base: List[int] = []
        vmks: List[int] = []
        mask_rows: List[np.ndarray] = []
        any_mask_active = False
        ones_mask = np.ones(n_feat, dtype=np.uint8) if spec_feature_masks is not None else None

        for si in group_indices:
            sp = self.specs_[si]
            _validate_params_if_strict(sp.params, inherited_strict=strict)
            canon_sp = _canonicalize_params(sp.params)
            ov_bytes.append(_c_str(_param_dict_to_str(canon_sp)))
            fam_iters.append(int(sp.num_boost_round) if sp.num_boost_round is not None else -1)
            fam_es.append(max(0, int(sp.early_stopping_rounds)) if sp.early_stopping_rounds is not None else -1)
            fam_archs.append(_spec_archetype_id(sp, base_params))
            fam_deferred.append(1 if _resolve_boosting_kind(base_params, sp.params) == "dart" else 0)
            rp, rparam, rstoch = _row_policy_args(sp.rows)
            row_policies.append(int(rp))
            row_params.append(float(rparam))
            row_stoch.append(int(rstoch))
            if not use_fold_members:
                apply_base.append(1 if (sp.tomek and tomek_available) else 0)
                fam_params = dict(base_params)
                fam_params.update(canon_sp)
                vmks.append(
                    _VALID_METRIC_CROSS_ENTROPY
                    if self._soft_labels
                    else int(_member_valid_metric_kind(self.task, sp, fam_params, selector=self.selector))
                )
            if spec_feature_masks is not None:
                assert ones_mask is not None
                m_row = spec_feature_masks.get(si, ones_mask)
                if int(m_row.sum()) < n_feat:
                    any_mask_active = True
                mask_rows.append(m_row)

        feat_masks_arr = (
            np.ascontiguousarray(np.vstack(mask_rows) != 0, dtype=np.uint8) if (any_mask_active and mask_rows) else None
        )
        dev_str = _resolve_diverse_device_type(_canonicalize_params(base_params).get("device_type", self.device_type))
        return {
            "base_str": _c_str(_param_dict_to_str(base_params)),
            "ov_arr": (ctypes.c_char_p * n_grp)(*ov_bytes),
            "ov_bytes": ov_bytes,
            "spec_indices_arr": (ctypes.c_int * n_grp)(*[int(si) for si in group_indices]),
            "iters_arr": (ctypes.c_int * n_grp)(*fam_iters),
            "es_arr": (ctypes.c_int * n_grp)(*fam_es),
            "archs_arr": np.ascontiguousarray(fam_archs, dtype=np.int32),
            "deferred_arr": np.ascontiguousarray(fam_deferred, dtype=np.uint8),
            "row_policies_arr": (ctypes.c_int * n_grp)(*row_policies),
            "row_params_arr": (ctypes.c_double * n_grp)(*row_params),
            "row_stoch_arr": (ctypes.c_int * n_grp)(*row_stoch),
            "apply_base_arr": (np.ascontiguousarray(apply_base, dtype=np.uint8) if not use_fold_members else None),
            "vmks_arr": (ctypes.c_int * n_grp)(*vmks) if not use_fold_members else None,
            "feat_masks_arr": feat_masks_arr,
            "mask_cols": n_feat if feat_masks_arr is not None else 0,
            "is_cuda": 1 if dev_str in ("cuda", "gpu") else 0,
            "batch_mode": 1 if self.batch_mode == "by_family" else 0,
        }

    def _target_transform_c_args(self, group_indices: List[int], n_repeats: int) -> Tuple[Tuple[Any, ...], np.ndarray]:
        """Pack the trailing ``FLC_EnsembleTrainGroupEx`` arguments; ``log1p`` groups use Duan smearing instead."""
        out_calib = np.zeros((len(group_indices), n_repeats, 2), dtype=np.float64)
        names = [self.specs_[si].target_transform for si in group_indices]
        if not any(nm in _TARGET_TRANSFORM_PARAM_NAMES for nm in names):
            return (None, None, None), out_calib
        params = np.zeros((len(group_indices), 2), dtype=np.float64)
        for pos, si in enumerate(group_indices):
            values = _target_transform_values(self.specs_[si])
            params[pos, : len(values)] = values
        return (
            (ctypes.c_char_p * len(names))(*[(nm or "").encode("utf-8") for nm in names]),
            params.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_calib.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ), out_calib

    def _train_group_repeated_native(
        self,
        group_indices: List[int],
        ds: Dataset,
        fids_list: Sequence[np.ndarray],
        base_params: Dict[str, Any],
        *,
        spec_feature_masks: Optional[Dict[int, np.ndarray]] = None,
        tomek_keeps: Optional[Sequence[Optional[np.ndarray]]] = None,
        tomek_exempts: Optional[Sequence[Optional[np.ndarray]]] = None,
        tomek_x: Optional[np.ndarray] = None,
        tomek_device_type: int = 0,
        seed_offset: int = 0,
        seed_mode: int = 0,
        use_fold_members: bool = False,
        num_class: int = 1,
        time_limit: Optional[float] = None,
        min_repeat_remaining_s: float = 1.0,
        fold_datasets: Optional[Sequence[Dataset]] = None,
        repeat_use_nested: Optional[Sequence[bool]] = None,
        apply_duan_smearing: bool = False,
        y_log: Optional[np.ndarray] = None,
        stats_kind: str = "standard",
    ) -> Tuple[List[List[Booster]], np.ndarray, List[Dict[str, Any]], Dict[int, List[Tuple[float, float, float]]]]:
        """Train a homogeneous group of families across repeated CV natively via ``FLC_EnsembleTrainGroup``."""
        ds = ds.construct()
        n_rows = int(ds.num_data())
        n_grp = len(group_indices)
        n_rep = len(fids_list)
        nfold = int(self.nfold_)
        eff_nc = max(1, int(num_class))
        tl_sec = _validate_time_limit_sec(time_limit) if time_limit is not None else 0.0

        fids_mat = np.ascontiguousarray(
            np.vstack([_validate_fold_ids_uint8(f, n_rows) for f in fids_list]), dtype=np.uint8
        )

        # Pack optional per-repeat or shared Tomek masks
        tomek_keep_arr: Optional[np.ndarray] = None
        tomek_exempt_arr: Optional[np.ndarray] = None
        num_tomek_masks = 0
        if tomek_keeps is not None and any(tk is not None for tk in tomek_keeps):
            if len(tomek_keeps) == 1 and tomek_keeps[0] is not None:
                tomek_keep_arr = np.ascontiguousarray(tomek_keeps[0], dtype=np.uint8)
                num_tomek_masks = 1
                if tomek_exempts is not None and len(tomek_exempts) == 1 and tomek_exempts[0] is not None:
                    tomek_exempt_arr = np.ascontiguousarray(tomek_exempts[0], dtype=np.uint8)
            elif all(tk is not None for tk in tomek_keeps):
                tomek_keep_arr = np.ascontiguousarray(
                    np.vstack([np.asarray(tk, dtype=np.uint8) for tk in tomek_keeps]), dtype=np.uint8
                )
                num_tomek_masks = len(tomek_keeps)
                if tomek_exempts is not None and all(te is not None for te in tomek_exempts):
                    tomek_exempt_arr = np.ascontiguousarray(
                        np.vstack([np.asarray(te, dtype=np.uint8) for te in tomek_exempts]), dtype=np.uint8
                    )
        tomek_x_arr = (
            np.ascontiguousarray(tomek_x, dtype=np.float32)
            if (tomek_x is not None and tomek_x.ndim == 2 and tomek_x.shape[1] > 0)
            else None
        )
        tomek_nfeat = int(tomek_x_arr.shape[1]) if tomek_x_arr is not None else 0

        nested_arr: Any = None
        nested_cnt = 0
        rep_nested_arr: Optional[np.ndarray] = None
        if fold_datasets is not None:
            constructed_nested = [d.construct() for d in fold_datasets]
            nested_cnt = len(constructed_nested)
            nested_arr = (ctypes.c_void_p * nested_cnt)(*[d._handle for d in constructed_nested])
            if repeat_use_nested is not None:
                rep_nested_arr = np.ascontiguousarray([1 if v else 0 for v in repeat_use_nested], dtype=np.uint8)

        cargs = self._prepare_group_c_arrays(
            group_indices,
            ds,
            base_params,
            spec_feature_masks=spec_feature_masks,
            use_fold_members=use_fold_members,
            tomek_available=(tomek_keep_arr is not None or tomek_x_arr is not None),
        )

        y_log_arr = (
            np.ascontiguousarray(y_log, dtype=np.float64).ravel()
            if (apply_duan_smearing and y_log is not None)
            else None
        )
        per_fam_stride = n_rep * nfold
        total_slots = n_grp * per_fam_stride
        out_handles = (ctypes.c_void_p * total_slots)()
        out_best = (ctypes.c_int * total_slots)()
        out_member_trees = (ctypes.c_int * total_slots)()
        out_fam_nb = (ctypes.c_int * n_grp)()
        oof_shape: Tuple[int, ...] = (n_rows, n_grp, eff_nc) if eff_nc > 1 else (n_rows, n_grp)
        out_oof = np.empty(oof_shape, dtype=np.float64)
        out_comp_reps = ctypes.c_int(0)
        out_tl_reached = ctypes.c_int(0)
        out_train_s = np.zeros(n_grp, dtype=np.float64)
        out_trees = np.zeros(n_grp, dtype=np.int64)
        out_eff_trees = np.zeros(n_grp, dtype=np.int64)
        out_vram = np.zeros(n_grp, dtype=np.float64)
        out_batch_wall = ctypes.c_double(0.0)
        out_duan = np.zeros((n_grp, n_rep, 3), dtype=np.float64) if apply_duan_smearing else None
        out_duan_cnt = np.zeros(n_grp, dtype=np.int32) if apply_duan_smearing else None

        transform_args, out_calib = self._target_transform_c_args(group_indices, n_rep)
        _safe_call(
            _LIB.FLC_EnsembleTrainGroupEx2(
                ds._handle,
                nested_arr,
                ctypes.c_int(nested_cnt),
                rep_nested_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if rep_nested_arr is not None else None,
                cargs["base_str"],
                ctypes.c_int(n_grp),
                cargs["ov_arr"],
                cargs["spec_indices_arr"],
                cargs["iters_arr"],
                cargs["es_arr"],
                cargs["archs_arr"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                cargs["deferred_arr"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                cargs["row_policies_arr"],
                cargs["row_params_arr"],
                cargs["row_stoch_arr"],
                (
                    cargs["apply_base_arr"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
                    if cargs["apply_base_arr"] is not None
                    else None
                ),
                cargs["vmks_arr"],
                (
                    cargs["feat_masks_arr"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
                    if cargs["feat_masks_arr"] is not None
                    else None
                ),
                ctypes.c_int(cargs["mask_cols"]),
                ctypes.c_int(nfold),
                ctypes.c_int(n_rep),
                fids_mat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_int64(n_rows),
                tomek_keep_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if tomek_keep_arr is not None else None,
                (
                    tomek_exempt_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
                    if tomek_exempt_arr is not None
                    else None
                ),
                ctypes.c_int(num_tomek_masks),
                tomek_x_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if tomek_x_arr is not None else None,
                ctypes.c_int32(tomek_nfeat),
                ctypes.c_int(int(tomek_device_type)),
                ctypes.c_int(cargs["batch_mode"]),
                ctypes.c_int(cargs["is_cuda"]),
                ctypes.c_int(1 if use_fold_members else 0),
                ctypes.c_int(eff_nc),
                ctypes.c_int(int(self.num_boost_round)),
                ctypes.c_int(max(0, int(self.early_stopping_rounds))),
                ctypes.c_int(int(self.seed)),
                ctypes.c_int(int(seed_offset)),
                ctypes.c_int(int(seed_mode)),
                ctypes.c_double(tl_sec),
                ctypes.c_double(float(min_repeat_remaining_s)),
                ctypes.c_int(1 if apply_duan_smearing else 0),
                y_log_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if y_log_arr is not None else None,
                out_handles,
                out_best,
                out_fam_nb,
                out_oof.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int64(int(out_oof.size)),
                ctypes.byref(out_comp_reps),
                ctypes.byref(out_tl_reached),
                out_train_s.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out_trees.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                out_eff_trees.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                out_vram.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(out_batch_wall),
                out_duan.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if out_duan is not None else None,
                out_duan_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if out_duan_cnt is not None else None,
                *transform_args,
                out_member_trees,
            )
        )

        if out_tl_reached.value != 0:
            self.time_limit_reached_ = True

        pandas_categorical = getattr(ds, "pandas_categorical", None)
        boosters_grp: List[List[Booster]] = [[] for _ in range(n_grp)]
        member_trees_grp: List[List[int]] = [[] for _ in range(n_grp)]
        # Take ownership of all non-null handles safely; free any remaining unowned handles on error.
        owned_mask = [False] * total_slots
        try:
            for pos in range(n_grp):
                cnt = int(out_fam_nb[pos])
                base_slot = pos * per_fam_stride
                fam_bsts: List[Booster] = []
                fam_mt: List[int] = []
                for k in range(cnt):
                    slot = base_slot + k
                    raw_h = out_handles[slot]
                    if raw_h:
                        owned_mask[slot] = True
                        bst = Booster._from_handle(ctypes.c_void_p(raw_h))
                        if pandas_categorical is not None:
                            bst.pandas_categorical = copy.deepcopy(pandas_categorical)
                        if out_best[slot] > 0:
                            bst.best_iteration = int(out_best[slot])
                        fam_bsts.append(bst)
                        fam_mt.append(int(out_member_trees[slot]))
                boosters_grp[pos] = fam_bsts
                member_trees_grp[pos] = fam_mt
        except Exception:
            for slot in range(total_slots):
                if not owned_mask[slot] and out_handles[slot]:
                    _LIB.FLC_BoosterFree(ctypes.c_void_p(out_handles[slot]))
            raise

        batch_wall_s = float(out_batch_wall.value)
        is_batched_stats = (not use_fold_members and self.batch_mode != "by_family" and n_grp > 1) or (
            stats_kind == "multiclass"
        )
        total_trees_grp = int(np.sum(out_trees))
        stats_grp: List[Dict[str, Any]] = []
        duan_map: Dict[int, List[Tuple[float, float, float]]] = {}
        for pos, si in enumerate(group_indices):
            sp = self.specs_[si]
            canon_sp = _canonicalize_params(sp.params)
            fam_params = dict(base_params)
            fam_params.update(canon_sp)
            t_s = float(out_train_s[pos])
            n_tr = int(out_trees[pos])
            n_eff = int(out_eff_trees[pos])
            vram = float(out_vram[pos])
            if is_batched_stats and batch_wall_s > 0.0:
                tps_num = total_trees_grp if (not use_fold_members and total_trees_grp > 0) else n_tr
                tps = float(tps_num / max(batch_wall_s, 1e-9))
            elif use_fold_members and batch_wall_s > 0.0:
                tps = float(n_tr / max(batch_wall_s, 1e-9))
            else:
                tps = float(n_tr / max(t_s, 1e-9))
            st: Dict[str, Any] = {
                "name": sp.name,
                "imbalance": (
                    _describe_imbalance(sp, fam_params) if stats_kind in ("standard", "log1p") else "standard"
                ),
                "boosting": (
                    "gbdt" if stats_kind in ("sparse_oblique", "linear") else str(fam_params.get("boosting", "gbdt"))
                ),
                "extra_trees": (
                    False if stats_kind in ("sparse_oblique", "linear") else bool(fam_params.get("extra_trees", False))
                ),
                "oblique": (
                    True if stats_kind == "sparse_oblique" else (False if stats_kind == "linear" else bool(sp.oblique))
                ),
                "train_s": t_s,
                "trees_trained": n_tr,
                "effective_trees": n_eff,
                "trees_per_sec": tps,
                "peak_vram_mb": vram,
                "_member_trees_trained": member_trees_grp[pos],
            }
            if is_batched_stats:
                st["batch_wall_s"] = batch_wall_s
                st["oof_predict_s"] = 0.0
            if stats_kind == "sparse_oblique":
                st["linear_tree"] = False
            elif stats_kind == "linear":
                st["linear_tree"] = True
            elif stats_kind == "log1p":
                st["target_transform"] = "log1p"
                assert out_duan is not None
                assert out_duan_cnt is not None
                d_cnt = int(out_duan_cnt[pos])
                if d_cnt > 0:
                    entries = [
                        (float(out_duan[pos, r, 0]), float(out_duan[pos, r, 1]), float(out_duan[pos, r, 2]))
                        for r in range(d_cnt)
                    ]
                    duan_map[si] = entries
                    st["duan_smearing"] = float(np.mean([e[0] for e in entries]))
            elif sp.target_transform is not None:
                st["target_transform"] = sp.target_transform
                st["target_transform_params"] = dict(sp.target_transform_params or {})
                n_calib = int(out_fam_nb[pos]) // nfold
                st["target_calibration"] = [(float(a), float(b)) for a, b in out_calib[pos, :n_calib]]
            stats_grp.append(st)

        return boosters_grp, out_oof, stats_grp, duan_map

    def fit(
        self,
        X: Any,
        y: Any,
        *,
        fold_ids: Optional[np.ndarray] = None,
        alphas: Optional[Sequence[float]] = None,
        groups: Optional[np.ndarray] = None,
    ) -> "DiverseEnsemble":
        """Train all diverse tree families, fit the ensemble selector, and compile the winning model."""
        t_total = time.perf_counter()
        X_nested_input = X
        self.time_limit_reached_ = False
        eff_time_limit: Optional[float] = getattr(self, "time_limit", None)
        fit_deadline: Optional[float] = (t_total + eff_time_limit) if eff_time_limit is not None else None
        self._soft_labels = self._resolve_soft_labels()
        if self._soft_labels:
            y_raw = np.asarray(y, dtype=np.float64)
            if y_raw.ndim != 1 and y_raw.shape != (y_raw.size, 1):
                raise ValueError(f"soft_labels=True requires one label per row, but y has shape {y_raw.shape}")
            if not np.all((y_raw >= 0.0) & (y_raw <= 1.0)):  # also refuses NaN
                raise ValueError("soft_labels=True requires every label to be a probability in [0, 1]")
        y_arr = np.asarray(y, dtype=np.float32).ravel()
        n_rows = y_arr.shape[0]
        if self.task == "binary" and not self._soft_labels:
            n_soft = int(np.count_nonzero((y_arr > 0.0) & (y_arr < 1.0)))
            if n_soft > 0:
                warnings.warn(
                    f"{n_soft} of {n_rows} labels lie strictly between 0 and 1, and task='binary' does not use them "
                    "as probabilities. Pass soft_labels=True to train on them as probabilities.",
                    UserWarning,
                    stacklevel=2,
                )
        groups_arr: Optional[np.ndarray] = None
        if groups is not None:
            groups_arr = np.asarray(groups).ravel()
            if groups_arr.shape[0] != n_rows:
                raise ValueError(f"groups length ({groups_arr.shape[0]}) != n_rows ({n_rows})")
        if eff_time_limit is not None:
            tail_reserve_s = min(12.0, 0.06 * eff_time_limit)
            if (
                eff_time_limit >= 60.0
                and n_rows >= 200_000
                and self.selector in ("pr_auc_blend", "auc_blend", "roc_auc_optimal")
            ):
                tail_reserve_s = min(
                    0.30 * eff_time_limit,
                    tail_reserve_s + 45.0 * (float(n_rows) / 800_000.0),
                )
        else:
            tail_reserve_s = 0.0

        def _rem_budget(reserve_s: float = 0.0) -> Optional[float]:
            if fit_deadline is None:
                return None
            return max(0.0, fit_deadline - time.perf_counter() - reserve_s)

        base_params = _canonicalize_params(dict(self.base_params))
        X = self._fit_parse_datetimes(X, base_params)
        self._is_dataframe = PANDAS_INSTALLED and isinstance(X, pd_DataFrame)
        if self.task == "multiclass":
            y_int = np.rint(y_arr).astype(np.int64)
            if y_int.size > 0 and int(y_int.min()) < 0:
                raise ValueError(f"multiclass labels must be non-negative integers 0..C-1, got min={int(y_int.min())}")
            inferred_c = (int(y_int.max()) + 1) if y_int.size > 0 else 2
            self.num_class_ = self.num_class if self.num_class is not None else inferred_c
            if self.num_class_ < 2:
                raise ValueError(f"multiclass requires at least 2 classes, got {self.num_class_}")
            if y_int.size > 0 and int(y_int.max()) >= self.num_class_:
                raise ValueError(f"multiclass label {int(y_int.max())} out of range for num_class={self.num_class_}")
            base_params.setdefault("objective", "multiclass")
            base_params["num_class"] = self.num_class_
        else:
            self.num_class_ = 1
            default_obj = "binary" if self.task == "binary" else "regression"
            if self._soft_labels and base_params.get("objective") is None:
                base_params.pop("objective", None)
            base_params.setdefault("objective", "cross_entropy" if self._soft_labels else default_obj)
        # an unset device_type means auto, as in train()
        if base_params.get("device_type") is None:
            base_params.pop("device_type", None)
        device_unset = self.device_type is None and "device_type" not in base_params
        eff_device = _resolve_diverse_device_type(self.device_type)
        if "device_type" in base_params and str(base_params["device_type"]).strip().lower() == "auto":
            base_params["device_type"] = eff_device
        base_params.setdefault("device_type", eff_device)
        self.effective_device_type_ = _resolve_diverse_device_type(base_params["device_type"])
        if device_unset and int(base_params.get("verbosity", 1)) >= 1:
            _log_info(f"device_type is unset: training the ensemble on {self.effective_device_type_}")
        base_params["device_type"] = self.effective_device_type_
        base_params.setdefault("feature_pre_filter", False)
        base_params.setdefault("verbose", -1)
        raw_has_cats, raw_cat_indices, raw_cat_cards, promotable_bin_indices, cat_spec_unparsed = (
            self._resolve_categorical_schema(X, base_params)
        )
        self.promoted_binary_cat_indices_ = []
        self._promoted_binary_cat_vocabs = {}
        ctr_cat_indices = raw_cat_indices
        ctr_cat_cards = raw_cat_cards
        if self.promote_binary_cats and promotable_bin_indices and not cat_spec_unparsed:
            promoted_set: set[int] = set(promotable_bin_indices)
            self.promoted_binary_cat_indices_ = list(promotable_bin_indices)
            multi_cat_indices: List[int] = []
            multi_cat_cards: List[int] = []
            for idx, card in zip(raw_cat_indices, raw_cat_cards, strict=True):
                if idx not in promoted_set:
                    multi_cat_indices.append(idx)
                    multi_cat_cards.append(card)
            if self.promoted_binary_cat_indices_ and PANDAS_INSTALLED and isinstance(X, pd_DataFrame):
                for idx in self.promoted_binary_cat_indices_:
                    if str(X.iloc[:, idx].dtype) == "category":
                        cname = X.columns[idx]
                        self._promoted_binary_cat_vocabs[cname] = list(X.iloc[:, idx].cat.categories)
            cat_indices = multi_cat_indices
            has_cats = len(cat_indices) > 0
            # On pure-binary tables (no multi-level cats) or wide categorical tables (> 12 cats),
            # exclude binary indicators from CatCTRPool so they don't add noisy 1-way CTR or crowd out
            # multi-level pair slots; on compact mixed tables (e.g. churn), keep them in CatCTRPool for
            # valuable 2-way (multi_cat x binary_cat) interactions.
            if not multi_cat_indices or len(raw_cat_indices) > 12:
                ctr_cat_indices = multi_cat_indices
                ctr_cat_cards = multi_cat_cards
        else:
            promoted_set = set()
            cat_indices = raw_cat_indices
            has_cats = raw_has_cats

        self.na_rate_ = self._detect_missing_rate(X)
        self._n_raw_features = int(X.shape[1]) if hasattr(X, "shape") and len(X.shape) == 2 else None
        if PANDAS_INSTALLED and isinstance(X, pd_DataFrame):
            self.feature_names_ = [str(c) for c in X.columns]
            self._train_pandas_categorical_ = [
                list(X[c].cat.categories) for c in X.columns if str(X[c].dtype) == "category"
            ]
        else:
            self.feature_names_ = None
            self._train_pandas_categorical_ = None
        orig_num_cols: Optional[List[Any]] = None
        orig_num_positions: Optional[List[int]] = None
        cat_set = set(cat_indices)
        if PANDAS_INSTALLED and isinstance(X, pd_DataFrame):
            orig_num_pairs = [
                (j, c)
                for j, c in enumerate(X.columns)
                if (str(X[c].dtype) != "category" and j not in cat_set) or j in promoted_set
            ]
            orig_num_positions = [j for j, _ in orig_num_pairs]
            orig_num_cols = [c for _, c in orig_num_pairs]
            n_orig_num = len(orig_num_cols)
        elif self._n_raw_features is not None:
            orig_num_positions = [j for j in range(self._n_raw_features) if j not in cat_set]
            orig_num_cols = list(orig_num_positions)
            n_orig_num = len(orig_num_cols)
        else:
            n_orig_num = 0

        # Upfront validation for explicit rff_kernel=True / neural_tabular=True before training any tree families.
        rff_default_obj = (
            "binary" if self.task == "binary" else ("multiclass" if self.task == "multiclass" else "regression")
        )
        rff_canon_obj_upfront = str(base_params.get("objective", rff_default_obj)).strip().lower()
        rff_obj_ok_upfront = (
            rff_canon_obj_upfront in ("binary", "binary_logloss")
            if self.task == "binary"
            else (
                rff_canon_obj_upfront in ("multiclass", "softmax") and self.num_class_ <= 64
                if self.task == "multiclass"
                else (
                    _canonical_reg_obj(rff_canon_obj_upfront) == "regression"
                    and not _parse_bool_param(base_params.get("reg_sqrt", False))
                )
            )
        )
        if self.rff_kernel is True:
            if not rff_obj_ok_upfront:
                raise ValueError(
                    "rff_kernel=True requires an identity-scale L2 regression objective (without reg_sqrt=True), "
                    f"binary logloss, or multiclass (<=64 classes), got task={self.task!r}, "
                    f"objective={rff_canon_obj_upfront!r}."
                )
            if _is_scipy_spmatrix(X):
                raise ValueError(
                    "rff_kernel=True requires dense numeric features; scipy.sparse input is not supported."
                )
            if 1 + n_orig_num + self.rff_n_features > 4096:
                raise ValueError(
                    f"rff_kernel=True requires 1 + n_orig_num ({n_orig_num}) + rff_n_features "
                    f"({self.rff_n_features}) <= 4096; reduce rff_n_features or set rff_kernel='auto'."
                )
        if self.neural_tabular is True:
            if not rff_obj_ok_upfront:
                raise ValueError(
                    "neural_tabular=True requires standard regression, binary logloss, or multiclass (<=64 classes), "
                    f"got task={self.task!r}, objective={rff_canon_obj_upfront!r}."
                )
            if _is_scipy_spmatrix(X) or (n_orig_num + len(cat_indices)) < 1:
                raise ValueError("neural_tabular=True requires dense input with at least 1 feature.")

        profile = (
            imbalance_profile(y_arr, threshold=self.imbalance_threshold)
            if self.task == "binary" and n_rows > 0 and not self._soft_labels
            else None
        )
        self.minority_rate_ = profile.minority_rate if profile is not None else None

        if self.task == "binary" and profile is not None and n_rows > 0:
            min_cls_n = int(round(profile.minority_rate * n_rows))
        elif self.task == "multiclass" and n_rows > 0:
            mc_counts = np.bincount(y_arr.astype(np.int64))
            nz_counts = mc_counts[mc_counts > 0]
            min_cls_n = int(nz_counts.min()) if nz_counts.size > 0 else 0
        else:
            min_cls_n = 0

        if isinstance(self.nfold, str):
            if fold_ids is not None:
                fids_tmp = np.asarray(fold_ids).ravel()
                if fids_tmp.size == 0 or not np.issubdtype(fids_tmp.dtype, np.integer):
                    raise ValueError("fold_ids must be a non-empty integer array when nfold='auto'")
                resolved_nfold = int(fids_tmp.max()) + 1
                if resolved_nfold < 2:
                    raise ValueError(f"fold_ids must define at least 2 folds, got {resolved_nfold}")
                self.nfold_ = resolved_nfold
            else:
                self.nfold_ = _auto_nfold_native(self.preset, n_rows, min_cls_n)
                if groups_arr is not None:
                    n_uniq_groups = int(np.unique(groups_arr).size)
                    if n_uniq_groups < 2:
                        raise ValueError(f"groups must contain at least 2 unique groups, got {n_uniq_groups}")
                    self.nfold_ = min(self.nfold_, n_uniq_groups)
        else:
            self.nfold_ = int(self.nfold)

        self.target_skewness_ = None
        self.skewed_target_applied_ = False
        self._log_target_params = {}
        self._signed_models_ = {}
        reg_y_min = 0.0
        reg_huber_alpha = 1.0
        reg_rec_log1p = False
        reg_rec_huber = False
        needs_reg_profile = (
            self.task == "regression"
            and n_rows > 0
            and (
                self.skewed_target is not False
                or (self.specs_input is not None and any(sp.target_transform is not None for sp in self.specs_input))
            )
        )
        if needs_reg_profile:
            reg_y_min, reg_skew, reg_huber_alpha, reg_rec_log1p, reg_rec_huber = _regression_target_profile_native(
                y_arr
            )
            self.target_skewness_ = reg_skew

        so_mode = getattr(self, "include_sparse_oblique", False)
        is_sparse_x = bool(_is_scipy_spmatrix(X))
        so_has_inf = _has_nonfinite_inf(X) if (self.specs_input is None and so_mode is not False) else False
        plan = _plan_auto_gating_native(
            {
                "task": self.task,
                "preset": self.preset,
                "default_device_type": self.effective_device_type_,
                "n_rows": int(n_rows),
                "n_raw_features": int(self._n_raw_features or 0),
                "num_class": int(self.num_class_),
                "nfold": int(self.nfold_),
                "min_class_count": int(min_cls_n),
                "minority_rate": (-1.0 if self.minority_rate_ is None else float(self.minority_rate_)),
                "imbalance_threshold": float(self.imbalance_threshold),
                "na_rate": float(self.na_rate_),
                "n_orig_num": int(n_orig_num),
                "n_cat": int(len(cat_indices)),
                "n_promoted_bin": int(len(promoted_set)),
                "ctr_cat_cards": [int(c) for c in ctr_cat_cards],
                "is_sparse": is_sparse_x,
                "has_inf": bool(so_has_inf),
                "has_custom_specs": self.specs_input is not None,
                "has_compression": self.compression is not None,
                "small_n_scaling": bool(self.small_n_scaling),
                "include_oblique": bool(self.include_oblique),
                "reg_rec_huber": bool(reg_rec_huber),
                "reg_rec_log1p": bool(reg_rec_log1p),
                "reg_y_min": float(reg_y_min),
                "imbalance": _tri_state(self.imbalance),
                "skewed_target": _tri_state(self.skewed_target),
                "include_linear_trees": _tri_state(self.include_linear_trees),
                "include_sparse_oblique": _tri_state(so_mode),
                "cat_ctr": _tri_state(self.cat_ctr),
                "cat_ctr_rsfc": _tri_state(self.cat_ctr_rsfc),
                "cat_ctr_nested": _tri_state(self.cat_ctr_nested),
                "feature_interactions": _tri_state(self.feature_interactions),
                "groupby_aggs": _tri_state(self.groupby_aggs),
                "freq_encoding": _tri_state(self.freq_encoding),
                "row_stats": _tri_state(self.row_stats),
                "sparse_svd": _tri_state(self.sparse_svd),
                "missing_summary": _tri_state(self.missing_summary),
                "sparse_pruning": _tri_state(self.sparse_pruning),
                "rff_kernel": _tri_state(self.rff_kernel),
                "neural_tabular": _tri_state(self.neural_tabular),
                "sparse_svd_rank": int(self.sparse_svd_rank),
                "cat_high_card_threshold": int(self.cat_high_card_threshold),
                "sparse_missing_threshold": float(self.sparse_missing_threshold),
                "sparse_gain_threshold": float(self.sparse_gain_threshold),
                "rff_n_features": int(self.rff_n_features),
            },
            base_params,
        )
        self.imbalance_applied_ = bool(plan["imbalance_applied"])
        if float(plan["effective_tail_bin_fraction"]) >= 0.0:
            base_params["tail_bin_fraction"] = float(plan["effective_tail_bin_fraction"])

        self.small_n_applied_ = False
        if self.specs_input is not None:
            self.specs_ = list(self.specs_input)
        else:
            catalog_na_rate = 0.0 if plan["base_has_missing_value_policy"] else self.na_rate_
            eff_nfold = (
                int(np.unique(np.asarray(fold_ids).ravel()).size)
                if (fold_ids is not None and np.asarray(fold_ids).size > 0)
                else self.nfold_
            )
            use_small_n = bool(plan["use_small_n"])
            self.specs_ = default_diverse_specs(
                task=self.task,
                has_categoricals=has_cats,
                include_oblique=self.include_oblique,
                include_imbalanced=self.imbalance_applied_,
                preset=self.preset,
                na_rate=catalog_na_rate,
                n_rows=n_rows if use_small_n else 0,
                nfold=eff_nfold,
                min_class_count=min_cls_n,
                num_boost_round=self.num_boost_round,
                early_stopping_rounds=self.early_stopping_rounds,
                selector=self.selector,
                device_type=self.effective_device_type_,
            )
            self.small_n_applied_ = any(sp.name == "gbdt_small_n_fine" for sp in self.specs_)
            if int(plan["skew_error_code"]) == 1:
                lin_obj = str(base_params.get("objective", "regression")).strip().lower()
                has_reg_sqrt = _parse_bool_param(base_params.get("reg_sqrt", False))
                raise ValueError(
                    "skewed_target=True requires an identity-scale L2 regression objective without reg_sqrt=True "
                    f"(got objective={lin_obj!r}, reg_sqrt={has_reg_sqrt!r})."
                )
            if plan["apply_skewed_regression"]:
                skew_specs = _skewed_regression_specs_native(
                    self.preset,
                    recommend_huber=bool(plan["want_huber"]),
                    recommend_log1p=bool(plan["want_log1p"]),
                    include_oblique=self.include_oblique,
                    huber_alpha=reg_huber_alpha,
                    num_boost_round=self.num_boost_round,
                    early_stopping_rounds=self.early_stopping_rounds,
                )
                if skew_specs:
                    self.specs_.extend(skew_specs)
                    self.skewed_target_applied_ = True
            if plan["base_has_min_sum_hessian_in_leaf"]:
                for sp in self.specs_:
                    sp.params.pop("min_sum_hessian_in_leaf", None)
            if plan["apply_linear_trees"]:
                lin_specs = _linear_diverse_specs(
                    task=self.task,
                    preset=self.preset,
                    n_orig_num=n_orig_num,
                    n_rows=n_rows,
                    na_rate=self.na_rate_,
                    force=(self.include_linear_trees is True),
                )
                if plan["disallow_gbdt_pl"] and lin_specs:
                    _, _, lin_sflags, _ = _classify_specs_native(
                        lin_specs, base_params, task=self.task, default_device_type=self.effective_device_type_
                    )
                    lin_specs = [
                        sp
                        for sp, sf in zip(lin_specs, lin_sflags, strict=True)
                        if not (int(sf) & _SPEC_OUT_FILTER_GBDT_PL)
                    ]
                self.specs_.extend(lin_specs)
            so_err = int(plan["sparse_oblique_error_code"])
            if so_err == 1:
                raise ValueError("include_sparse_oblique=True requires numeric-only features (no categoricals).")
            if so_err == 2:
                raise ValueError("include_sparse_oblique=True does not support scipy sparse inputs.")
            if so_err == 3:
                raise ValueError("include_sparse_oblique=True does not support infinite (+/-inf) feature values.")
            if so_err == 4:
                raise ValueError("include_sparse_oblique=True is incompatible with one or more options in base_params.")
            if plan["apply_sparse_oblique"]:
                so_specs = _sparse_oblique_specs_native(
                    task=self.task,
                    preset=self.preset,
                    has_categoricals=has_cats,
                    n_orig_num=n_orig_num,
                    n_rows=n_rows,
                    num_class=(self.num_class_ if self.task == "multiclass" else 1),
                    nfold=(eff_nfold if use_small_n else 0),
                    min_class_count=min_cls_n,
                    num_boost_round=self.num_boost_round,
                    early_stopping_rounds=self.early_stopping_rounds,
                    force=(so_mode is True),
                )
                if plan["base_has_min_sum_hessian_in_leaf"]:
                    for sp_so in so_specs:
                        sp_so.params.pop("min_sum_hessian_in_leaf", None)
                self.specs_.extend(so_specs)

            def _filter_catalog_specs(specs: List[ModelSpec]) -> List[ModelSpec]:
                if not (plan["disallow_oblivious"] or plan["strip_rf_breiman_leaves"]) or not specs:
                    return specs
                _, _, filt_sflags, _ = _classify_specs_native(
                    specs, base_params, task=self.task, default_device_type=self.effective_device_type_
                )
                cleaned: List[ModelSpec] = []
                for sp_item, sf in zip(specs, filt_sflags, strict=True):
                    sfi = int(sf)
                    if sfi & _SPEC_OUT_FILTER_OBLIVIOUS:
                        continue
                    if plan["strip_rf_breiman_leaves"] and (sfi & _SPEC_OUT_HAS_RF_BREIMAN_LEAVES):
                        new_p = {k: v for k, v in sp_item.params.items() if k != "rf_breiman_leaves"}
                        cleaned.append(dataclasses.replace(sp_item, params=new_p))
                    else:
                        cleaned.append(sp_item)
                return cleaned

            self.specs_ = _filter_catalog_specs(self.specs_)
        if self.task != "binary" and any(
            isinstance(sp.rows, (BalancedRUS, BalancedROS)) or sp.tomek for sp in self.specs_
        ):
            raise ValueError("BalancedRUS / BalancedROS / tomek specs require task='binary'")
        for sp in self.specs_:
            sp.__post_init__()  # specs are mutable, so check them again
        _, _, spec_flags_all, _ = _classify_specs_native(
            self.specs_, base_params, task=self.task, default_device_type=self.effective_device_type_
        )
        for sp, sf in zip(self.specs_, spec_flags_all, strict=True):
            if sp.signed_magnitude is not None:
                if self.task != "regression":
                    raise ValueError(f"Spec {sp.name!r} with signed_magnitude requires task='regression'")
                if int(sf) & (_SPEC_OUT_IS_LINEAR | _SPEC_OUT_IS_SPARSE_OBLIQUE | _SPEC_OUT_LOG1P_INVALID_OBJ):
                    raise ValueError(
                        f"Spec {sp.name!r} with signed_magnitude needs the L2 regression objective and does not "
                        "support linear_tree or split_axis='sparse_oblique'."
                    )
                if int(sf) & _SPEC_OUT_UNSUPPORTED_PARAM:
                    raise ValueError(
                        f"Spec {sp.name!r} with signed_magnitude does not support model_shrink_rate, nesterov, reg_sqrt, "
                        "monotone_constraints, boosting='rf' or tree_mode='vector_leaf'."
                    )
            if sp.target_transform is not None:
                sfi = int(sf)
                if self.task != "regression":
                    raise ValueError(
                        f"Spec {sp.name!r} target_transform={sp.target_transform!r} requires task='regression'"
                    )
                if sp.target_transform == "log1p" and n_rows > 0 and reg_y_min < 0.0:
                    raise ValueError(
                        f"Spec {sp.name!r} target_transform='log1p' requires non-negative targets (min={reg_y_min:g})"
                    )
                if (sfi & (_SPEC_OUT_IS_LINEAR | _SPEC_OUT_IS_SPARSE_OBLIQUE)) or sp.tomek or sp.rows is not None:
                    raise ValueError(
                        f"Spec {sp.name!r} with target_transform={sp.target_transform!r} does not support "
                        "linear_tree, split_axis='sparse_oblique', tomek, or custom row policies."
                    )
                if sfi & _SPEC_OUT_UNSUPPORTED_PARAM:
                    raise ValueError(
                        f"Spec {sp.name!r} with target_transform={sp.target_transform!r} does not support "
                        "model_shrink_rate or nesterov."
                    )
                if sfi & _SPEC_OUT_LOG1P_INVALID_REG_SQRT:
                    raise ValueError(
                        f"Spec {sp.name!r} with target_transform={sp.target_transform!r} does not support reg_sqrt=True."
                    )
                if sfi & _SPEC_OUT_LOG1P_INVALID_OBJ:
                    sp_canon = _canonicalize_params(sp.params)
                    raise ValueError(
                        f"Spec {sp.name!r} with target_transform={sp.target_transform!r} requires an L2 regression objective, "
                        f"got {sp_canon.get('objective', base_params.get('objective'))!r}."
                    )

        # Build deterministic GroupKFold (when groups is given), stratified (binary/multiclass),
        # or KFold (regression) fold_ids natively in C++.
        if fold_ids is None:
            if self.nfold_ > 255:
                raise ValueError(f"nfold must be <= 255 for uint8 fold_ids, got {self.nfold_}")
            if groups_arr is not None:
                fids = GroupKFold(groups_arr, k=self.nfold_).fold_ids().astype(np.uint8)
            else:
                is_cls = self.task in ("binary", "multiclass") and not self._soft_labels
                mode = 1 if is_cls else 0
                fids = _build_fold_ids_native(
                    n_rows,
                    self.nfold_,
                    mode=mode,
                    shuffle=True,
                    seed=self.seed,
                    labels=y_arr.astype(np.float64) if is_cls else None,
                ).astype(np.uint8)
        else:
            fids_i64 = np.asarray(fold_ids).ravel()
            if fids_i64.shape[0] != n_rows:
                raise ValueError(f"fold_ids length ({fids_i64.shape[0]}) != n_rows ({n_rows})")
            if not np.issubdtype(fids_i64.dtype, np.integer):
                raise ValueError(f"fold_ids must have an integer dtype, got {fids_i64.dtype}")
            if fids_i64.size > 0 and (int(fids_i64.min()) < 0 or int(fids_i64.max()) > 255):
                raise ValueError("fold_ids values must lie in [0, 255]")
            fids = fids_i64.astype(np.uint8)
            n_supplied = int(fids.max()) + 1 if fids.size > 0 else 0
            if n_supplied != self.nfold_:
                raise ValueError(
                    f"fold_ids defines {n_supplied} folds (0..{n_supplied - 1}), expected nfold={self.nfold_}"
                )
            counts = np.bincount(fids, minlength=self.nfold_)
            if np.any(counts <= 0) or np.any(counts >= n_rows):
                raise ValueError("Every fold in fold_ids must have at least one validation and one training row.")
            if groups_arr is not None and n_rows > 0:
                _, g_inv = np.unique(groups_arr, return_inverse=True)
                n_g = int(g_inv.max()) + 1
                g_min_f = np.full(n_g, 256, dtype=np.int32)
                g_max_f = np.full(n_g, -1, dtype=np.int32)
                np.minimum.at(g_min_f, g_inv, fids.astype(np.int32))
                np.maximum.at(g_max_f, g_inv, fids.astype(np.int32))
                if np.any(g_min_f != g_max_f):
                    raise ValueError(
                        "Supplied fold_ids splits at least one group in groups across multiple folds; "
                        "pass group-clean fold_ids or omit fold_ids to build GroupKFold partitions automatically."
                    )
        self.fold_ids_ = fids
        self.y_train_ = y_arr.astype(np.float64)
        self._l2_fit_base_params_: Dict[str, Any] = dict(base_params)
        self._l2_fit_cat_indices_: List[int] = list(raw_cat_indices)

        base_sigmoid = float(base_params.get("sigmoid", 1.0))
        for sp, sf in zip(self.specs_, spec_flags_all, strict=True):
            if int(sf) & _SPEC_OUT_SIGMOID_MISMATCH:
                canon_sp = _canonicalize_params(sp.params)
                raise ValueError(
                    f"Spec {sp.name!r} sets sigmoid={canon_sp['sigmoid']!r}, differing from "
                    f"base_params sigmoid={base_sigmoid!r}; configure a shared 'sigmoid' in base_params instead."
                )

        raw_indices = [i for i, sp in enumerate(self.specs_) if not sp.oblique]
        oblique_indices = [i for i, sp in enumerate(self.specs_) if sp.oblique]

        self.oblique_pool_ = None
        self._oblique_num_cols = None
        self._oblique_raw_col_indices = None
        self.cat_ctr_pool_ = None
        self.cat_ctr_applied_ = False
        self.cat_ctr_nested_applied_ = False
        self._n_after_ctr_features = self._n_raw_features
        self.feature_pool_ = None
        self.feature_pool_applied_ = False
        self.sparse_svd_rank_ = 0
        self._n_after_fp_features = self._n_raw_features
        self._unified_feature_space_ = True
        self.sparse_pruning_applied_ = False
        self.sparse_features_pruned_ = 0
        self.sparse_pruned_ratio_ = 0.0

        # Fit optional native CatBoost-style 1-way + 2-way fold-clean CTR pool once
        # (decisions planned natively in C++ via FLC_EnsemblePlanAutoGating).
        cat_ctr_fit_s = 0.0
        X_after_ctr: Any = X
        if int(plan["cat_ctr_error_code"]) == 1:
            raise ValueError(
                f"cat_ctr=True supports at most 64 classes for multiclass, got num_class={self.num_class_}"
            )
        use_cat_ctr = bool(plan["apply_cat_ctr"])
        use_rsfc = bool(plan["apply_cat_ctr_rsfc"])
        rsfc_discrete_num_cols = sorted(promoted_set)
        pool_device = "cuda" if self.effective_device_type_ == "cuda" else "cpu"
        pool_gpu_device_id = int(base_params["gpu_device_id"]) if base_params.get("gpu_device_id") is not None else 0
        if use_cat_ctr or use_rsfc:
            t_ctr = time.perf_counter()
            eff_max_rsfc = int(plan["eff_max_rsfc"])
            eff_rsfc_gain = float(plan["eff_rsfc_min_gain"])
            eff_cat_cols = ctr_cat_indices if use_cat_ctr else cat_indices
            eff_max_order: Union[int, str] = self.cat_ctr_max_order if use_cat_ctr else 0
            if use_rsfc and self._n_raw_features is not None:
                if _tri_state(self.cat_ctr_rsfc) == 1:
                    rsfc_num_cols = [j for j in range(self._n_raw_features) if j not in cat_set]
                else:
                    rsfc_num_cols = rsfc_discrete_num_cols
            else:
                rsfc_num_cols = []
            ctr_pool = CatCTRPool(
                max_order=eff_max_order,
                max_pairs=self.cat_ctr_max_pairs,
                priors=self.cat_ctr_priors,
                seed=self.seed,
                max_rsfc_specs=eff_max_rsfc,
                rsfc_min_gain=eff_rsfc_gain,
                device=pool_device,
                gpu_device_id=pool_gpu_device_id,
            )
            X_ctr_cand = ctr_pool.fit_transform(
                X,
                y_arr,
                categorical_cols=eff_cat_cols,
                numeric_cols=rsfc_num_cols if use_rsfc else None,
                fold_ids=fids,
                copy_orig=True,
                dtype=np.float32,
                num_classes=(self.num_class_ if self.task == "multiclass" else 1),
            )
            cat_ctr_fit_s = time.perf_counter() - t_ctr
            if ctr_pool.is_fitted_:
                X_after_ctr = X_ctr_cand
                self.cat_ctr_pool_ = ctr_pool
                self.cat_ctr_applied_ = True
                self._n_after_ctr_features = (
                    int(X_after_ctr.shape[1])
                    if hasattr(X_after_ctr, "shape") and len(X_after_ctr.shape) == 2
                    else self._n_raw_features
                )

        # Fit optional native C++ FeaturePool (pairwise numeric interactions + fold-clean OOF group-by aggs).
        feature_pool_fit_s = 0.0
        X_after_fp: Any = X_after_ctr
        self._n_after_fp_features = self._n_after_ctr_features
        if int(plan["fp_error_code"]) == 1:
            raise ValueError(
                f"FeaturePool supports at most 1024 classes for multiclass, got num_class={self.num_class_}"
            )
        if plan["apply_feature_pool"] and self._n_raw_features is not None and not is_sparse_x:
            fp_num_cols = list(orig_num_positions) if orig_num_positions is not None else []
            fp_cat_cols = list(cat_indices)
            t_fp = time.perf_counter()
            fp_pool = FeaturePool(
                max_interactions=int(plan["eff_max_inter"]),
                max_groupby_pairs=int(plan["eff_max_gb"]),
                groupby_prior=5.0,
                min_interaction_gain=float(plan["eff_min_inter_gain"]),
                max_freq_cols=int(plan["eff_max_freq"]),
                min_freq_cardinality=int(plan["eff_min_freq_card"]),
                enable_row_stats=int(plan["eff_row_stats"]),
                enable_low_card_int_groupby=bool(plan["eff_low_card_gb"]),
                svd_rank=int(plan["eff_svd_rank"]),
                svd_seed=(int(self.seed) & 0xFFFFFFFFFFFFFFFF),
                device=pool_device,
                gpu_device_id=pool_gpu_device_id,
            )
            X_fp_cand = fp_pool.fit_transform(
                X_after_ctr,
                y_arr,
                numeric_cols=fp_num_cols,
                categorical_cols=fp_cat_cols,
                num_classes=(self.num_class_ if self.task == "multiclass" else 1),
                fold_ids=fids,
                copy_orig=True,
                dtype=np.float32,
            )
            feature_pool_fit_s = time.perf_counter() - t_fp
            if fp_pool.is_fitted_:
                X_after_fp = X_fp_cand
                self.feature_pool_ = fp_pool
                self.feature_pool_applied_ = True
                self.sparse_svd_rank_ = int(fp_pool.svd_rank_)
                self._n_after_fp_features = (
                    int(X_after_fp.shape[1])
                    if hasattr(X_after_fp, "shape") and len(X_after_fp.shape) == 2
                    else self._n_after_ctr_features
                )

        # Fit optional multi-scale ObliquePool once and build ONE unified Dataset shared by BOTH raw
        # (masked to raw + CTR + FeaturePool columns only) and oblique families via per-member feature masks.
        oblique_fit_s = 0.0
        ds_oblique_s = 0.0
        X_train_unified: Any = X_after_fp
        spec_feature_masks: Optional[Dict[int, np.ndarray]] = None
        oblique_uses_orig_num = bool(plan["oblique_uses_orig_num"])
        expect_nested_ctr_ob = bool(
            self.cat_ctr_applied_ and self.cat_ctr_pool_ is not None and plan["expect_nested_ctr_ob_policy"]
        )

        if oblique_indices:
            t_ob = time.perf_counter()
            ob_pref_cols: Optional[List[Any]] = None
            if oblique_uses_orig_num:
                ob_pref_cols = orig_num_cols
            elif (
                self.cat_ctr_pool_ is not None
                and not self._is_dataframe
                and self._n_raw_features is not None
                and self._n_after_ctr_features is not None
                and (self._n_after_ctr_features - self._n_raw_features) >= 2
            ):
                # For pure-categorical NumPy inputs, project only the numeric CTR columns (never raw integer codes).
                ob_pref_cols = list(range(self._n_raw_features, self._n_after_ctr_features))
            if self._is_dataframe or ob_pref_cols is not None:
                # When nested CatCTR will overwrite CTR columns per fold, keep oblique projections
                # strictly unsupervised (y=None) so projection directions never read held-out labels.
                X_ob, pool, num_cols = self._fit_transform_oblique(
                    X_after_fp,
                    preferred_num_cols=ob_pref_cols,
                    y=None if expect_nested_ctr_ob else y_arr,
                )
            else:
                X_ob, pool, num_cols = X_after_fp, None, None
            oblique_fit_s = time.perf_counter() - t_ob
            self.oblique_pool_ = pool
            self._oblique_num_cols = num_cols
            if pool is not None and num_cols is not None:
                if PANDAS_INSTALLED and isinstance(X_after_fp, pd_DataFrame):
                    col_pos = {c: idx for idx, c in enumerate(X_after_fp.columns)}
                    self._oblique_raw_col_indices = [col_pos[c] for c in num_cols]
                else:
                    self._oblique_raw_col_indices = [int(c) for c in num_cols]
            if pool is not None:
                X_train_unified = X_ob
            else:
                # Dataset had < 2 numeric columns; fall back to axis-aligned features for all specs.
                for si in oblique_indices:
                    self.specs_[si] = dataclasses.replace(self.specs_[si], oblique=False)
                oblique_indices = []
                raw_indices = list(range(len(self.specs_)))

        # Optional native row-missingness summary columns appended after oblique projections
        # (visible to BOTH raw/CTR and oblique families, and computed natively inside EmbeddedObliquePool).
        self.na_summary_blocks_ = 0
        if plan["apply_na_summary"]:
            na_blocks = int(plan["na_summary_blocks"])
            na_mat = self._compute_na_summary_any(X, na_blocks)
            if PANDAS_INSTALLED and isinstance(X_train_unified, pd_DataFrame):
                import pandas as pd  # noqa: PLC0415

                na_cols = ["__na_total"] + [f"__na_blk_{b}" for b in range(na_blocks)]
                na_df = pd_DataFrame(na_mat, index=X_train_unified.index, columns=na_cols)
                X_train_unified = pd.concat([X_train_unified, na_df], axis=1)
            else:
                arr_u = np.asarray(X_train_unified)
                X_train_unified = np.ascontiguousarray(np.hstack([arr_u, na_mat.astype(arr_u.dtype, copy=False)]))
            self.na_summary_blocks_ = na_blocks

        log1p_indices = [i for i, sf in enumerate(spec_flags_all) if int(sf) & _SPEC_OUT_GROUP_LOG1P]
        linear_indices = [i for i, sf in enumerate(spec_flags_all) if int(sf) & _SPEC_OUT_GROUP_LINEAR]
        sparse_oblique_indices = [i for i, sf in enumerate(spec_flags_all) if int(sf) & _SPEC_OUT_GROUP_SPARSE_OBLIQUE]
        alt_obj_indices = [i for i, sf in enumerate(spec_flags_all) if int(sf) & _SPEC_OUT_GROUP_ALT_OBJ]
        non_linear_indices = [i for i, sf in enumerate(spec_flags_all) if int(sf) & _SPEC_OUT_GROUP_NON_LINEAR]
        transformed_indices = [i for i, sf in enumerate(spec_flags_all) if int(sf) & _SPEC_OUT_GROUP_TRANSFORMED]
        signed_indices = [i for i, sf in enumerate(spec_flags_all) if int(sf) & _SPEC_OUT_GROUP_SIGNED_MAGNITUDE]

        ds_params = dict(base_params)
        ds_cat_feature: Any = "auto"
        if self.promoted_binary_cat_indices_:
            has_explicit_cf = any(
                base_params.get(alias) not in (None, "auto", "") for alias in _ConfigAliases.get("categorical_feature")
            )
            for alias in _ConfigAliases.get("categorical_feature"):
                ds_params.pop(alias, None)
                base_params.pop(alias, None)
            if self._is_dataframe and not has_explicit_cf:
                # Match Dataset("auto") semantics: ordered pandas categories stay ordinal numeric splits
                # even when an unrelated unordered binary category triggers promotion.
                ds_cat_feature = [
                    j for j in cat_indices if not (str(X.iloc[:, j].dtype) == "category" and X.iloc[:, j].cat.ordered)
                ]
            else:
                ds_cat_feature = list(cat_indices)
        if self.cat_ctr_applied_ and int(plan["effective_cat_high_card_threshold"]) > 0:
            ds_params["max_cat_bins"] = int(plan["effective_cat_high_card_threshold"])
        self.auto_max_bin_ = None
        if self.auto_max_bin and not plan["base_has_max_bin"] and self._n_raw_features is not None:
            eff_dev = _resolve_diverse_device_type(plan["effective_device_type"])
            is_cuda_dev = bool(plan["is_cuda_dev"])
            auto_mb = _auto_max_bin_native(n_rows, self._n_raw_features, device_type=eff_dev)
            if is_cuda_dev and auto_mb > 255 and cat_indices:
                # Raising max_bin above 255 also raises categorical retention in BinMapper unless
                # max_cat_bins caps categoricals to <= 255 (keeping 8-bit CUDARowData and <=256-bin
                # CUDA shared-memory categorical histograms).
                eff_cat_cap = 0
                for cap_alias in _ConfigAliases.get("max_cat_bins"):
                    if cap_alias in ds_params and ds_params[cap_alias] is not None:
                        eff_cat_cap = int(ds_params[cap_alias])
                        break
                if eff_cat_cap <= 0 or eff_cat_cap > 255:
                    check_cats = ds_cat_feature if isinstance(ds_cat_feature, list) else cat_indices
                    has_high_card_cat = False
                    for cj in check_cats:
                        if isinstance(X_train_unified, np.ndarray):
                            col_vals = X_train_unified[:, int(cj)]
                            finite = col_vals[np.isfinite(col_vals)]
                            if finite.size > 255 and int(np.unique(finite).size) > 255:
                                has_high_card_cat = True
                                break
                        elif hasattr(X_train_unified, "iloc"):
                            if int(X_train_unified.iloc[:, int(cj)].nunique(dropna=True)) > 255:
                                has_high_card_cat = True
                                break
                    if has_high_card_cat:
                        auto_mb = 255
            self.auto_max_bin_ = auto_mb
            if auto_mb != 255:
                base_params["max_bin"] = auto_mb
                ds_params["max_bin"] = auto_mb

        ds_raw_s = 0.0
        t_train_all = time.perf_counter()
        raw_mask: Optional[np.ndarray] = None
        ob_mask: Optional[np.ndarray] = None
        ds_unified: Optional[Dataset] = None
        sparse_mask: Optional[np.ndarray] = None

        if non_linear_indices or alt_obj_indices or transformed_indices or signed_indices:
            t_ds = time.perf_counter()
            ds_unified = Dataset(
                X_train_unified,
                label=y_arr,
                categorical_feature=ds_cat_feature,
                params=ds_params,
                free_raw_data=True,
            ).construct()
            ds_raw_s = time.perf_counter() - t_ds

            # Native C++ constant / ultra-sparse + 2-fold OOF gain feature mask (family-masked).
            any_user_sparse_spec = any(sp.sparse_pruned for sp in self.specs_)
            eff_gain_thr = float(plan["effective_sparse_gain_threshold"])
            if (self.sparse_pruning is not False or any_user_sparse_spec) and ds_unified.num_feature() > 0:
                sp_feat_limit = int(self._n_raw_features) if self._n_raw_features is not None else 0
                sparse_mask, n_pruned, pruned_ratio = _sparse_feature_mask_ex_native(
                    ds_unified,
                    max_missing_rate=self.sparse_missing_threshold,
                    gain_missing_threshold=eff_gain_thr,
                    min_oof_gain=self.sparse_min_oof_gain,
                    labels=y_arr,
                    num_classes=(self.num_class_ if self.task == "multiclass" else 1),
                    min_keep_features=2,
                    feature_limit=sp_feat_limit,
                )
                self.sparse_features_pruned_ = n_pruned
                self.sparse_pruned_ratio_ = pruned_ratio
                want_auto_sparse = (
                    self.specs_input is None
                    and not plan["base_linear_tree"]
                    and (
                        (self.sparse_pruning is True and n_pruned >= 1)
                        or (self.sparse_pruning == "auto" and pruned_ratio >= 0.15 and n_pruned >= 2)
                    )
                )
                if want_auto_sparse:
                    eff_nfold_sp = (
                        int(np.unique(fids).size) if (fold_ids is not None and fids.size > 0) else self.nfold_
                    )
                    sp_specs = _sparse_pruned_specs_native(
                        self.task,
                        self.preset,
                        include_imbalanced=(self.imbalance_applied_ and self.task == "binary"),
                        n_rows=n_rows if self.small_n_scaling else 0,
                        nfold=eff_nfold_sp,
                        min_class_count=min_cls_n,
                        num_boost_round=self.num_boost_round,
                        early_stopping_rounds=self.early_stopping_rounds,
                        device_type=self.effective_device_type_,
                    )
                    if plan["base_has_min_sum_hessian_in_leaf"]:
                        for sp_s in sp_specs:
                            sp_s.params.pop("min_sum_hessian_in_leaf", None)
                    sp_specs = _filter_catalog_specs(sp_specs)
                    for sp_s in sp_specs:
                        new_idx = len(self.specs_)
                        self.specs_.append(sp_s)
                        raw_indices.append(new_idx)
                        if self.task == "regression" and not plan["reg_l2_ok"]:
                            alt_obj_indices.append(new_idx)
                        else:
                            non_linear_indices.append(new_idx)
                if any(sp.sparse_pruned for sp in self.specs_) and n_pruned > 0:
                    self.sparse_pruning_applied_ = True

            # When FeaturePool generated synthetic pairwise interactions, append lightweight
            # interaction-masked families on the exact same shared Dataset so the OOF selector
            # can cleanly drop noisy pairwise interactions while keeping raw + CTR + group-by features.
            n_fp_inter = int(self.feature_pool_.num_interactions_) if self.feature_pool_ is not None else 0
            if self.specs_input is None and n_fp_inter > 0 and self._n_after_ctr_features is not None and raw_indices:
                eff_nfold_ni = self.nfold_ if self.nfold_ >= 2 else 5
                no_fi_specs = _no_interaction_specs_native(
                    self.task,
                    self.preset,
                    n_rows=n_rows if self.small_n_scaling else 0,
                    nfold=eff_nfold_ni,
                    min_class_count=min_cls_n,
                    num_boost_round=self.num_boost_round,
                    early_stopping_rounds=self.early_stopping_rounds,
                    device_type=self.effective_device_type_,
                )
                if plan["base_has_min_sum_hessian_in_leaf"]:
                    for sp_ni in no_fi_specs:
                        sp_ni.params.pop("min_sum_hessian_in_leaf", None)
                for sp_ni in no_fi_specs:
                    new_idx = len(self.specs_)
                    self.specs_.append(sp_ni)
                    raw_indices.append(new_idx)
                    if self.task == "regression" and not plan["reg_l2_ok"]:
                        alt_obj_indices.append(new_idx)
                    else:
                        non_linear_indices.append(new_idx)

            # Build unified per-spec feature mask matrix natively in C++ only when at least one exclusion applies.
            want_raw_template = self.oblique_pool_ is not None and bool(raw_indices)
            sp_mask_arg = sparse_mask if (sparse_mask is not None and self.sparse_features_pruned_ > 0) else None
            eff_fp_inter = n_fp_inter if (n_fp_inter > 0 and self._n_after_ctr_features is not None) else 0
            need_any_mask = (
                want_raw_template
                or (sp_mask_arg is not None and any(sp.sparse_pruned for sp in self.specs_))
                or (eff_fp_inter > 0 and any(sp.mask_interactions for sp in self.specs_))
            )
            if need_any_mask:
                n_total_feats = ds_unified.num_feature()
                n_na_feats = (1 + self.na_summary_blocks_) if self.na_summary_blocks_ > 0 else 0
                n_ob_proj = int(self.oblique_pool_.num_projections) if self.oblique_pool_ is not None else 0
                n_after_ob = max(0, n_total_feats - n_na_feats)
                n_after_fp_u = max(0, n_after_ob - n_ob_proj)
                n_raw_u = min(int(self._n_raw_features or 0), n_after_fp_u)
                n_after_ctr_u = (
                    min(max(n_raw_u, int(self._n_after_ctr_features)), n_after_fp_u)
                    if self._n_after_ctr_features is not None
                    else n_raw_u
                )
                n_after_fpi_u = min(n_after_fp_u, n_after_ctr_u + eff_fp_inter)
                inc_all = _MASK_INCLUDE_CTR | _MASK_INCLUDE_FP | _MASK_INCLUDE_NA
                mask_flags = [
                    inc_all
                    | (_MASK_IS_OBLIQUE if sp.oblique else 0)
                    | (_MASK_IS_SPARSE_PRUNED if sp.sparse_pruned else 0)
                    | (_MASK_IS_NO_INTERACTION if sp.mask_interactions else 0)
                    | (_MASK_IS_LOG1P if sp.target_transform == "log1p" else 0)
                    for sp in self.specs_
                ]
                if want_raw_template:
                    mask_flags.append(inc_all)
                mask_mat, any_masked = _build_spec_feature_masks_native(
                    n_raw=n_raw_u,
                    n_after_ctr=n_after_ctr_u,
                    n_after_fp_inter=n_after_fpi_u,
                    n_after_fp=n_after_fp_u,
                    n_after_oblique=n_after_ob,
                    n_total_cols=n_total_feats,
                    spec_mask_flags=mask_flags,
                    sparse_mask=sp_mask_arg,
                    oblique_uses_orig_num=bool(self.cat_ctr_pool_ is not None and oblique_uses_orig_num),
                )
                if want_raw_template:
                    raw_mask = np.ascontiguousarray(mask_mat[-1], dtype=np.uint8)
                if any_masked:
                    spec_feature_masks = {
                        i: np.ascontiguousarray(mask_mat[i], dtype=np.uint8) for i in range(len(self.specs_))
                    }

        # Optional schema-aligned strictly nested per-fold CatCTR Datasets (eliminates outer-fold
        # CTR label leakage on high-cardinality categorical tables while keeping pool_full schema!).
        nested_fold_datasets: Optional[List[Dataset]] = None
        nested_fold_X: Optional[List[Any]] = None
        max_ctr_card = max(ctr_cat_cards) if ctr_cat_cards else 0
        min_tr_n_nc = (
            int(n_rows - int(np.bincount(fids, minlength=self.nfold_).max()))
            if (self.nfold_ >= 2 and n_rows >= 2)
            else 0
        )
        if self.cat_ctr_nested is True:
            if not (self.cat_ctr_applied_ and self.cat_ctr_pool_ is not None):
                raise ValueError("cat_ctr_nested=True requires CatCTRPool to be active (cat_ctr must apply).")
            if min_tr_n_nc < 2:
                raise ValueError(
                    f"cat_ctr_nested=True requires at least 2 outer training rows per fold (got {min_tr_n_nc})."
                )
        rem_before_nc = _rem_budget(tail_reserve_s)
        nested_ctr_eligible = (
            self.cat_ctr_applied_
            and self.cat_ctr_pool_ is not None
            and self._n_raw_features is not None
            and self._n_after_ctr_features is not None
            and self._n_after_ctr_features > self._n_raw_features
            and self.nfold_ >= 2
            and min_tr_n_nc >= 2
            and (
                non_linear_indices
                or alt_obj_indices
                or transformed_indices
                or signed_indices
                or log1p_indices
                or linear_indices
            )
        )
        want_nested_ctr = nested_ctr_eligible and (
            self.cat_ctr_nested is True
            or (
                self.cat_ctr_nested == "auto"
                and max_ctr_card >= 64
                and 400 <= n_rows <= 150_000
                and self.nfold_ <= 10
                and (rem_before_nc is None or rem_before_nc >= 2.0)
            )
        )
        if want_nested_ctr:
            assert self.cat_ctr_pool_ is not None
            assert self._n_raw_features is not None
            assert self._n_after_ctr_features is not None
            n_raw_nc = int(self._n_raw_features)
            n_ctr_end = int(self._n_after_ctr_features)
            eff_inner_k = min(8, max(2, min_tr_n_nc // 2))
            need_fold_X_for_extra = bool(log1p_indices or linear_indices)
            need_fold_ds_unified = bool(non_linear_indices or alt_obj_indices or transformed_indices or signed_indices)
            nested_fold_datasets = [] if need_fold_ds_unified else None
            nested_fold_X = [] if need_fold_X_for_extra else None
            ctr_cols_names = self.cat_ctr_pool_.ctr_feature_names_
            recompute_ob_from_ctr = (
                self.oblique_pool_ is not None and not oblique_uses_orig_num and self._oblique_num_cols is not None
            )
            ob_n_proj = int(self.oblique_pool_.num_projections) if self.oblique_pool_ is not None else 0
            ob_start_col = int(self._n_after_fp_features) if self._n_after_fp_features is not None else n_ctr_end
            for f_nc in range(self.nfold_):
                ctr_f = self.cat_ctr_pool_.transform_nested_fold(
                    X,
                    y_arr,
                    fold_ids=fids,
                    target_fold=f_nc,
                    inner_nfold=eff_inner_k,
                    seed=self.seed,
                    copy_orig=False,
                    dtype=np.float32,
                )
                if PANDAS_INSTALLED and isinstance(X_train_unified, pd_DataFrame):
                    X_fold_f = X_train_unified.copy(deep=False)
                    for j_c, cname in enumerate(ctr_cols_names):
                        X_fold_f[cname] = ctr_f.iloc[:, j_c]
                    if recompute_ob_from_ctr:
                        assert self.oblique_pool_ is not None
                        assert self._oblique_num_cols is not None
                        X_ob_in = self._extract_oblique_df_numeric(X_fold_f, self._oblique_num_cols)
                        z_f = self.oblique_pool_.transform(X_ob_in)[:, X_ob_in.shape[1] :]
                        for j_o in range(ob_n_proj):
                            X_fold_f[f"__oblique_{j_o}"] = z_f[:, j_o]
                else:
                    X_fold_f = np.array(X_train_unified, copy=True)
                    X_fold_f[:, n_raw_nc:n_ctr_end] = ctr_f
                    if recompute_ob_from_ctr:
                        assert self.oblique_pool_ is not None
                        assert self._oblique_num_cols is not None
                        ob_idx_list = [int(c) for c in self._oblique_num_cols]
                        X_ob_in_np = np.ascontiguousarray(X_fold_f[:, ob_idx_list], dtype=X_fold_f.dtype)
                        z_f_np = self.oblique_pool_.transform(X_ob_in_np, dtype=X_fold_f.dtype)[
                            :, X_ob_in_np.shape[1] :
                        ]
                        X_fold_f[:, ob_start_col : ob_start_col + ob_n_proj] = z_f_np
                if nested_fold_X is not None:
                    nested_fold_X.append(X_fold_f)
                if nested_fold_datasets is not None:
                    ds_f = Dataset(
                        X_fold_f,
                        label=y_arr,
                        categorical_feature=ds_cat_feature,
                        params=ds_params,
                        free_raw_data=True,
                    ).construct()
                    nested_fold_datasets.append(ds_f)
            self.cat_ctr_nested_applied_ = True

        rff_cand_eligible = (
            self.rff_kernel is True
            and rff_obj_ok_upfront
            and not _is_scipy_spmatrix(X)
            and orig_num_cols is not None
            and len(orig_num_cols) >= 1
            and 1 + len(orig_num_cols) + self.rff_n_features <= 4096
            and n_rows >= max(2, self.nfold_)
        )
        nt_cand_eligible = (
            self.neural_tabular is True
            and rff_obj_ok_upfront
            and not _is_scipy_spmatrix(X)
            and ((len(orig_num_cols) if orig_num_cols is not None else 0) + len(cat_indices)) >= 1
            and n_rows >= max(4, self.nfold_)
        )
        self._candidates_only_forests_ = (
            self.task == "multiclass"
            and bool(self.specs_)
            and not rff_cand_eligible
            and not nt_cand_eligible
            and all(_is_multiclass_forest_spec(sp, base_params) for sp in self.specs_)
        )

        # Optional Stage-1 GPU batched successive-halving screening wave (preset="max"/"tabarena" or opt-in).
        has_fold_oof_encoder = self.cat_ctr_applied_ or (
            self.feature_pool_ is not None
            and (
                self.feature_pool_.num_groupby_ > 0
                or self.feature_pool_.num_freq_ > 0
                or self.feature_pool_.num_row_stats_ > 0
            )
        )
        self.successive_halving_applied_ = False
        self.stage1_n_candidates_ = 0
        self.stage2_n_promoted_ = 0
        self.stage1_screened_stats_ = []
        stage1_screen_s = 0.0
        cached_s1_tomek: Optional[Tuple[Optional[np.ndarray], Optional[np.ndarray]]] = None
        want_sh = self.successive_halving is True or (
            self.successive_halving == "auto" and self.preset in ("max", "tabarena") and self.specs_input is None
        )
        if self.successive_halving is True and not non_linear_indices and alt_obj_indices:
            warnings.warn(
                "DiverseEnsemble: successive_halving=True only screens batched standard-objective families "
                "and is skipped for non-L2 / reg_sqrt regression ensembles.",
                UserWarning,
                stacklevel=2,
            )
        rem_before_s1 = _rem_budget(tail_reserve_s)
        if (
            want_sh
            and ds_unified is not None
            and len(non_linear_indices) > self.stage2_top_k
            and n_rows >= 4
            and (rem_before_s1 is None or rem_before_s1 >= 5.0)
        ):
            t_s1 = time.perf_counter()
            s1_time_limit: Optional[float] = (
                min(rem_before_s1 * 0.25, max(5.0, rem_before_s1 - 5.0)) if rem_before_s1 is not None else None
            )
            if fold_ids is not None or groups_arr is not None or has_fold_oof_encoder:
                # Reuse final CV folds whenever explicit folds, groups, or fold-OOF target encoders
                # (CatCTR / GroupBy) are active so Stage-1 validation rows never leak across folds/groups.
                fids_s1 = fids
                s1_nfold = self.nfold_
            else:
                cap_s1 = min(self.stage1_nfold, self.nfold_)
                if min_cls_n > 0:
                    cap_s1 = min(cap_s1, min_cls_n)
                s1_nfold = max(2, cap_s1)
                # Draw an independent Stage-1 fold split when no fold-OOF encoder pins folds
                # to reduce Stage-1 -> Stage-2 fold-boundary coupling.
                is_cls_s1 = self.task in ("binary", "multiclass") and not self._soft_labels
                fids_s1 = _build_fold_ids_native(
                    n_rows,
                    s1_nfold,
                    mode=(1 if is_cls_s1 else 0),
                    shuffle=True,
                    seed=self.seed + 1337,
                    labels=y_arr.astype(np.float64) if is_cls_s1 else None,
                ).astype(np.uint8)
            s1_tomek_keep: Optional[np.ndarray] = None
            s1_tomek_exempt: Optional[np.ndarray] = None
            if self.task == "binary" and any(self.specs_[si].tomek for si in non_linear_indices):
                s1_tomek_keep, s1_tomek_exempt = self._tomek_keep_mask(X, y_arr, fids_s1)
                if fids_s1 is fids:
                    cached_s1_tomek = (s1_tomek_keep, s1_tomek_exempt)

            s1_use_fm = self.task == "multiclass"
            s1_nc = self.num_class_ if s1_use_fm else 1
            if s1_use_fm:
                s1_metric_kind = 6 if self._candidates_only_forests_ else 4
            elif self._soft_labels:
                s1_metric_kind = 5
            elif self.task == "regression":
                s1_metric_kind = 0
            elif self.selector in ("pr_auc_blend", "caruana_pr_auc", "caruana_pr_auc_calibrated"):
                s1_metric_kind = 3
            elif self.selector in ("best", "top_k", "mean", "prob_mean", "nn_logistic_simplex", "caruana"):
                s1_metric_kind = 1
            else:
                s1_metric_kind = 2
            s1_sig = float(base_params.get("sigmoid", 1.0)) if self.task == "binary" else 1.0
            s1_nt = int(base_params.get("num_threads", 0) or 0)
            s1_n_cand = len(non_linear_indices)
            s1_cargs = self._prepare_group_c_arrays(
                non_linear_indices,
                ds_unified,
                base_params,
                spec_feature_masks=spec_feature_masks,
                use_fold_members=s1_use_fm,
                tomek_available=(s1_tomek_keep is not None),
            )
            s1_fids_u8 = np.ascontiguousarray(fids_s1, dtype=np.uint8)
            s1_y_f64 = np.ascontiguousarray(self.y_train_, dtype=np.float64).ravel()
            s1_nested_arr: Any = None
            s1_nested_cnt = 0
            if nested_fold_datasets is not None and fids_s1 is fids:
                s1_nested_cnt = len(nested_fold_datasets)
                s1_nested_arr = (ctypes.c_void_p * s1_nested_cnt)(*[d._handle for d in nested_fold_datasets])
            s1_tk_arr = np.ascontiguousarray(s1_tomek_keep, dtype=np.uint8) if s1_tomek_keep is not None else None
            s1_te_arr = np.ascontiguousarray(s1_tomek_exempt, dtype=np.uint8) if s1_tomek_exempt is not None else None
            s1_losses_arr = np.empty(s1_n_cand, dtype=np.float64)
            s1_eff_k = min(int(self.stage2_top_k), s1_n_cand)
            s1_sel_arr = np.empty(s1_eff_k, dtype=np.int32)
            s1_n_sel = ctypes.c_int(0)
            s1_wall_c = ctypes.c_double(0.0)
            s1_tl_c = ctypes.c_int(0)
            _safe_call(
                _LIB.FLC_EnsembleRunStage1Halving(
                    ds_unified._handle,
                    s1_nested_arr,
                    ctypes.c_int(s1_nested_cnt),
                    s1_cargs["base_str"],
                    ctypes.c_int(s1_n_cand),
                    s1_cargs["ov_arr"],
                    s1_cargs["spec_indices_arr"],
                    s1_cargs["iters_arr"],
                    s1_cargs["es_arr"],
                    s1_cargs["archs_arr"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    s1_cargs["deferred_arr"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    s1_cargs["row_policies_arr"],
                    s1_cargs["row_params_arr"],
                    s1_cargs["row_stoch_arr"],
                    (
                        s1_cargs["apply_base_arr"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
                        if s1_cargs["apply_base_arr"] is not None
                        else None
                    ),
                    s1_cargs["vmks_arr"],
                    (
                        s1_cargs["feat_masks_arr"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
                        if s1_cargs["feat_masks_arr"] is not None
                        else None
                    ),
                    ctypes.c_int(s1_cargs["mask_cols"]),
                    ctypes.c_int(int(s1_nfold)),
                    s1_fids_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    ctypes.c_int64(int(n_rows)),
                    s1_y_f64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    s1_tk_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if s1_tk_arr is not None else None,
                    s1_te_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if s1_te_arr is not None else None,
                    ctypes.c_int(s1_cargs["batch_mode"]),
                    ctypes.c_int(s1_cargs["is_cuda"]),
                    ctypes.c_int(1 if s1_use_fm else 0),
                    ctypes.c_int(int(s1_nc)),
                    ctypes.c_int(int(self.num_boost_round)),
                    ctypes.c_int(max(0, int(self.early_stopping_rounds))),
                    ctypes.c_int(int(self.stage1_rounds)),
                    ctypes.c_int(max(0, int(self.stage1_early_stopping))),
                    ctypes.c_int(int(self.seed)),
                    ctypes.c_int(20011),
                    ctypes.c_int(1 if s1_use_fm else 0),
                    ctypes.c_double(float(s1_time_limit) if s1_time_limit is not None else 0.0),
                    ctypes.c_int(s1_metric_kind),
                    ctypes.c_double(s1_sig),
                    ctypes.c_int(s1_eff_k),
                    ctypes.c_int(1),
                    ctypes.c_int(s1_nt),
                    s1_losses_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    s1_sel_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    ctypes.byref(s1_n_sel),
                    ctypes.byref(s1_wall_c),
                    ctypes.byref(s1_tl_c),
                )
            )
            if int(s1_n_sel.value) > 0:
                promoted_pos = s1_sel_arr[: int(s1_n_sel.value)]
                promoted_pos_set = {int(p) for p in promoted_pos.tolist()}
                promoted_spec_set = {non_linear_indices[p] for p in promoted_pos_set}
                s1_archs = s1_cargs["archs_arr"]
                for pos, si in enumerate(non_linear_indices):
                    self.stage1_screened_stats_.append(
                        {
                            "name": self.specs_[si].name,
                            "archetype": int(s1_archs[pos]),
                            "stage1_loss": float(s1_losses_arr[pos]),
                            "promoted": bool(pos in promoted_pos_set),
                        }
                    )
                self.successive_halving_applied_ = True
                self.stage1_n_candidates_ = len(non_linear_indices)
                self.stage2_n_promoted_ = len(promoted_pos_set)

                # Filter specs & index lists down to promoted non-linear families + special families.
                non_linear_set = set(non_linear_indices)
                kept_old_indices = [
                    i for i in range(len(self.specs_)) if (i not in non_linear_set or i in promoted_spec_set)
                ]
                old_to_new = {old_i: new_i for new_i, old_i in enumerate(kept_old_indices)}
                self.specs_ = [self.specs_[old_i] for old_i in kept_old_indices]
                raw_indices = [old_to_new[i] for i in raw_indices if i in old_to_new]
                oblique_indices = [old_to_new[i] for i in oblique_indices if i in old_to_new]
                non_linear_indices = [old_to_new[i] for i in non_linear_indices if i in old_to_new]
                alt_obj_indices = [old_to_new[i] for i in alt_obj_indices if i in old_to_new]
                sparse_oblique_indices = [old_to_new[i] for i in sparse_oblique_indices if i in old_to_new]
                transformed_indices = [old_to_new[i] for i in transformed_indices if i in old_to_new]
                log1p_indices = [old_to_new[i] for i in log1p_indices if i in old_to_new]
                linear_indices = [old_to_new[i] for i in linear_indices if i in old_to_new]
                signed_indices = [old_to_new[i] for i in signed_indices if i in old_to_new]
                if spec_feature_masks is not None:
                    spec_feature_masks = {
                        old_to_new[old_i]: mask for old_i, mask in spec_feature_masks.items() if old_i in old_to_new
                    }
                self.sparse_pruning_applied_ = bool(
                    self.sparse_features_pruned_ > 0 and any(sp.sparse_pruned for sp in self.specs_)
                )
            stage1_screen_s = float(time.perf_counter() - t_s1)

        # Allocate final OOF & per-family containers after all specs (including sparse-pruned / Stage 1) are finalized.
        m_total = len(self.specs_)
        oof_raw = (
            np.zeros((n_rows, m_total, self.num_class_), dtype=np.float64)
            if self.task == "multiclass"
            else np.zeros((n_rows, m_total), dtype=np.float64)
        )
        self.family_boosters_ = [[] for _ in range(m_total)]
        family_member_trees_trained: List[List[int]] = [[] for _ in range(m_total)]
        self.family_stats_ = [{} for _ in range(m_total)]

        # Resolve native repeated CV (small-N variance reduction with zero-leakage guard for fold-OOF encoders / groups).
        if isinstance(self.n_repeats, str):
            self.n_repeats_ = (
                1
                if (fold_ids is not None or groups_arr is not None or n_rows < 2)
                else _auto_n_repeats_native(self.preset, n_rows, self.nfold_)
            )
        else:
            self.n_repeats_ = int(self.n_repeats)

        use_seed_bagging_for_explicit_l2 = self.n_repeats == "auto" and self.meta_learner == "gbdt_residual"
        if self.n_repeats_ <= 1:
            self.n_repeats_ = 1
            self.repeated_cv_mode_ = "single"
            self.repeated_fold_ids_ = None
            fids_list: List[np.ndarray] = [fids]
        elif (
            fold_ids is None
            and groups_arr is None
            and not has_fold_oof_encoder
            and not use_seed_bagging_for_explicit_l2
        ):
            is_cls_rep = self.task in ("binary", "multiclass") and not self._soft_labels
            fids_mat = _build_repeated_fold_ids_native(
                n_rows,
                self.nfold_,
                self.n_repeats_,
                mode=(1 if is_cls_rep else 0),
                seed=self.seed,
                labels=(y_arr.astype(np.float64) if is_cls_rep else None),
            )
            self.repeated_cv_mode_ = "true_repeated"
            self.repeated_fold_ids_ = fids_mat
            fids_list = [fids_mat[r] for r in range(self.n_repeats_)]
        else:
            self.repeated_cv_mode_ = "seed_bagging"
            self.repeated_fold_ids_ = None
            fids_list = [fids] * self.n_repeats_

        inv_n_repeats = 1.0 / float(self.n_repeats_)
        nt_reserve_s = 0.0
        if fit_deadline is not None and eff_time_limit is not None:
            if self.neural_tabular is True or (
                self.neural_tabular == "auto"
                and self.preset != "fast"
                and self.specs_input is None
                and not self._soft_labels  # no neural members then
            ):
                nt_res_cap = 45.0 if self.preset in ("max", "tabarena") else 25.0
                nt_res_frac = 0.20 if self.preset in ("max", "tabarena") else 0.12
                nt_reserve_s = min(nt_res_cap, nt_res_frac * eff_time_limit)
        downstream_reserve_s = tail_reserve_s
        if fit_deadline is not None and eff_time_limit is not None:
            if (
                alt_obj_indices
                or transformed_indices
                or signed_indices
                or log1p_indices
                or linear_indices
                or sparse_oblique_indices
            ):
                downstream_reserve_s += min(15.0, 0.08 * eff_time_limit)
            downstream_reserve_s += nt_reserve_s
            downstream_reserve_s = min(downstream_reserve_s, 0.40 * eff_time_limit)

        def _has_any_trained_family() -> bool:
            return bool(self._signed_models_) or any(
                len(bsts) >= self.nfold_ and all(b.num_trees() > 0 for b in bsts) for bsts in self.family_boosters_
            )

        def _resolve_group_budget(
            reserve_s: float, min_rep_s: float, *, skip_if_has_any: bool
        ) -> Optional[Tuple[Optional[float], List[np.ndarray], bool]]:
            if fit_deadline is None:
                return None, fids_list, False
            rem = _rem_budget(reserve_s)
            assert rem is not None
            if skip_if_has_any and rem < min_rep_s and _has_any_trained_family():
                self.time_limit_reached_ = True
                return None
            if rem > 0.0:
                return rem, fids_list, False
            rem_zero = float(_rem_budget(0.0) or 0.0)
            return max(1e-3, rem_zero), fids_list[:1], len(fids_list) > 1

        def _store_group_result(
            indices: List[int],
            bsts: List[List[Booster]],
            oof_g: np.ndarray,
            stats_g: List[Dict[str, Any]],
            *,
            multiclass_out: bool = False,
        ) -> None:
            for pos, si in enumerate(indices):
                self.family_boosters_[si] = bsts[pos]
                st_copy = dict(stats_g[pos])
                mt_list = st_copy.pop("_member_trees_trained", None)
                family_member_trees_trained[si] = (
                    list(mt_list) if mt_list is not None else [int(b.num_trees()) for b in bsts[pos]]
                )
                if multiclass_out:
                    oof_raw[:, si, :] = oof_g[:, pos, :]
                else:
                    oof_raw[:, si] = oof_g[:, pos]
                self.family_stats_[si] = st_copy

        if non_linear_indices:
            assert ds_unified is not None
            if self.task == "multiclass":
                nl_budget = _resolve_group_budget(downstream_reserve_s, 1.0, skip_if_has_any=False)
                assert nl_budget is not None
                nl_tl, nl_fids_list, nl_truncated = nl_budget
                nl_rep_nested = [f_r is fids for f_r in nl_fids_list] if nested_fold_datasets is not None else None
                bst_nl, oof_nl, st_nl, _ = self._train_group_repeated_native(
                    non_linear_indices,
                    ds_unified,
                    nl_fids_list,
                    base_params,
                    spec_feature_masks=spec_feature_masks,
                    seed_mode=1,
                    use_fold_members=True,
                    num_class=self.num_class_,
                    time_limit=nl_tl,
                    min_repeat_remaining_s=1.0,
                    fold_datasets=nested_fold_datasets,
                    repeat_use_nested=nl_rep_nested,
                    stats_kind="multiclass",
                )
                _store_group_result(non_linear_indices, bst_nl, oof_nl, st_nl, multiclass_out=True)
            else:
                nl_tomek_keeps: Optional[List[Optional[np.ndarray]]] = None
                nl_tomek_exempts: Optional[List[Optional[np.ndarray]]] = None
                nl_tomek_x: Optional[np.ndarray] = None
                nl_tomek_dev = 1 if _resolve_diverse_device_type(self.device_type) == "cpu" else 0
                if any(self.specs_[si].tomek for si in non_linear_indices):
                    if fids_list[0] is fids and cached_s1_tomek is not None:
                        tk0, te0 = cached_s1_tomek
                    else:
                        tk0, te0 = self._tomek_keep_mask(X, y_arr, fids_list[0])
                    if tk0 is not None:
                        nl_tomek_keeps = [tk0]
                        nl_tomek_exempts = [te0] if te0 is not None else None
                        if len(fids_list) > 1 and not all(f_r is fids_list[0] for f_r in fids_list):
                            # Pass numeric X for lazy deadline-aware per-repeat Tomek in C++ (repeats >= 1).
                            nl_tomek_x = _numeric_matrix_for_tomek(X)
                nl_budget = _resolve_group_budget(downstream_reserve_s, 1.0, skip_if_has_any=False)
                assert nl_budget is not None
                nl_tl, nl_fids_list, nl_truncated = nl_budget
                nl_rep_nested = [f_r is fids for f_r in nl_fids_list] if nested_fold_datasets is not None else None
                bst_nl, oof_nl, st_nl, _ = self._train_group_repeated_native(
                    non_linear_indices,
                    ds_unified,
                    nl_fids_list,
                    base_params,
                    spec_feature_masks=spec_feature_masks,
                    tomek_keeps=nl_tomek_keeps,
                    tomek_exempts=nl_tomek_exempts,
                    tomek_x=nl_tomek_x,
                    tomek_device_type=nl_tomek_dev,
                    seed_mode=0,
                    use_fold_members=False,
                    num_class=1,
                    time_limit=nl_tl,
                    min_repeat_remaining_s=1.0,
                    fold_datasets=nested_fold_datasets,
                    repeat_use_nested=nl_rep_nested,
                    stats_kind="standard",
                )
                _store_group_result(non_linear_indices, bst_nl, oof_nl, st_nl, multiclass_out=False)
            if nl_truncated:
                self.time_limit_reached_ = True

        if alt_obj_indices:
            for si in alt_obj_indices:
                sp_alt = self.specs_[si]
                if sp_alt.rows is not None or sp_alt.tomek:
                    raise ValueError(
                        f"Alternative-objective regression spec {sp_alt.name!r} does not support "
                        "tomek or custom row policies (rows=...)."
                    )
            alt_budget = _resolve_group_budget(tail_reserve_s, 0.5, skip_if_has_any=True)
            if alt_budget is None:
                alt_obj_indices = []
            else:
                assert ds_unified is not None
                alt_tl, alt_fids_list, alt_truncated = alt_budget
                alt_rep_nested = [f_r is fids for f_r in alt_fids_list] if nested_fold_datasets is not None else None
                bst_alt, oof_alt, st_alt, _ = self._train_group_repeated_native(
                    alt_obj_indices,
                    ds_unified,
                    alt_fids_list,
                    base_params,
                    spec_feature_masks=spec_feature_masks,
                    seed_mode=2,
                    use_fold_members=True,
                    num_class=1,
                    time_limit=alt_tl,
                    min_repeat_remaining_s=0.5,
                    fold_datasets=nested_fold_datasets,
                    repeat_use_nested=alt_rep_nested,
                    stats_kind="alt_obj",
                )
                _store_group_result(alt_obj_indices, bst_alt, oof_alt, st_alt, multiclass_out=False)
                if alt_truncated:
                    self.time_limit_reached_ = True

        if transformed_indices:
            tt_budget = _resolve_group_budget(tail_reserve_s, 0.5, skip_if_has_any=True)
            if tt_budget is not None:
                assert ds_unified is not None
                tt_tl, tt_fids_list, tt_truncated = tt_budget
                bst_tt, oof_tt, st_tt, _ = self._train_group_repeated_native(
                    transformed_indices,
                    ds_unified,
                    tt_fids_list,
                    base_params,
                    spec_feature_masks=spec_feature_masks,
                    time_limit=tt_tl,
                    min_repeat_remaining_s=0.5,
                    fold_datasets=nested_fold_datasets,
                    repeat_use_nested=(
                        [f_r is fids for f_r in tt_fids_list] if nested_fold_datasets is not None else None
                    ),
                )
                _store_group_result(transformed_indices, bst_tt, oof_tt, st_tt)
                if tt_truncated:
                    self.time_limit_reached_ = True

        if log1p_indices:
            rem_log_check = _rem_budget(tail_reserve_s)
            if rem_log_check is not None and rem_log_check < 0.5 and _has_any_trained_family():
                self.time_limit_reached_ = True
                log1p_indices = []
        if log1p_indices:
            y_log_f64 = np.log1p(y_arr.astype(np.float64))
            y_log_f32 = y_log_f64.astype(np.float32)
            ds_log = Dataset(
                X_train_unified,
                label=y_log_f32,
                reference=ds_unified,
                categorical_feature=ds_cat_feature,
                params=ds_params,
                free_raw_data=True,
            ).construct()
            nested_log_datasets: Optional[List[Dataset]] = None
            if nested_fold_X is not None:
                nested_log_datasets = [
                    Dataset(
                        Xf,
                        label=y_log_f32,
                        categorical_feature=ds_cat_feature,
                        params=ds_params,
                        free_raw_data=True,
                    ).construct()
                    for Xf in nested_fold_X
                ]
            if spec_feature_masks is None and self.oblique_pool_ is not None and raw_indices:
                n_total_feats = ds_log.num_feature()
                n_na_feats = (1 + self.na_summary_blocks_) if self.na_summary_blocks_ > 0 else 0
                n_after_ctr = n_total_feats - self.oblique_pool_.num_projections - n_na_feats
                raw_mask = np.zeros(n_total_feats, dtype=np.uint8)
                raw_mask[:n_after_ctr] = 1
                if n_na_feats > 0:
                    raw_mask[n_total_feats - n_na_feats :] = 1
                ob_mask = np.ones(n_total_feats, dtype=np.uint8)
                if self.cat_ctr_pool_ is not None and oblique_uses_orig_num and self._n_raw_features is not None:
                    ctr_end = int(self._n_after_ctr_features or n_after_ctr)
                    ob_mask[self._n_raw_features : ctr_end] = 0
                spec_feature_masks = {i: (ob_mask if sp.oblique else raw_mask) for i, sp in enumerate(self.specs_)}
            log_spec_masks: Optional[Dict[int, np.ndarray]] = spec_feature_masks
            if any(self.specs_[si].sparse_pruned for si in log1p_indices):
                sp_feat_limit = int(self._n_raw_features) if self._n_raw_features is not None else 0
                eff_gain_thr_l = self._effective_sparse_gain_threshold(n_rows)
                log_sparse_mask, n_pruned_l, pruned_ratio_l = _sparse_feature_mask_ex_native(
                    ds_log,
                    max_missing_rate=self.sparse_missing_threshold,
                    gain_missing_threshold=eff_gain_thr_l,
                    min_oof_gain=self.sparse_min_oof_gain,
                    labels=y_log_f64,
                    num_classes=1,
                    min_keep_features=2,
                    feature_limit=sp_feat_limit,
                )
                if sparse_mask is None:
                    self.sparse_features_pruned_ = n_pruned_l
                    self.sparse_pruned_ratio_ = pruned_ratio_l
                if log_sparse_mask is not None and n_pruned_l > 0:
                    self.sparse_pruning_applied_ = True
                    ones_l = np.ones(ds_log.num_feature(), dtype=np.uint8)
                    log_spec_masks = (
                        dict(spec_feature_masks)
                        if spec_feature_masks is not None
                        else dict.fromkeys(range(len(self.specs_)), ones_l)
                    )
                    for i in log1p_indices:
                        if self.specs_[i].sparse_pruned:
                            log_spec_masks[i] = np.ascontiguousarray(
                                log_spec_masks.get(i, ones_l) & log_sparse_mask, dtype=np.uint8
                            )
            if (
                self.feature_pool_ is not None
                and int(self.feature_pool_.num_interactions_) > 0
                and self._n_after_ctr_features is not None
                and any(self.specs_[i].mask_interactions for i in log1p_indices)
            ):
                log_spec_masks = self._apply_interaction_masks(
                    log_spec_masks,
                    ds_log.num_feature(),
                    int(self.feature_pool_.num_interactions_),
                    log1p_indices,
                )
            log_base_params = dict(base_params)
            log_base_params["objective"] = "regression"
            log_base_params.pop("reg_sqrt", None)
            log_budget = _resolve_group_budget(tail_reserve_s, 0.5, skip_if_has_any=True)
            if log_budget is not None:
                log_tl, log_fids_list, log_truncated = log_budget
                log_rep_nested = [f_r is fids for f_r in log_fids_list] if nested_log_datasets is not None else None
                bst_log, oof_log, st_log, duan_map = self._train_group_repeated_native(
                    log1p_indices,
                    ds_log,
                    log_fids_list,
                    log_base_params,
                    spec_feature_masks=log_spec_masks,
                    seed_mode=0,
                    use_fold_members=False,
                    num_class=1,
                    time_limit=log_tl,
                    min_repeat_remaining_s=0.5,
                    fold_datasets=nested_log_datasets,
                    repeat_use_nested=log_rep_nested,
                    apply_duan_smearing=True,
                    y_log=y_log_f64,
                    stats_kind="log1p",
                )
                _store_group_result(log1p_indices, bst_log, oof_log, st_log, multiclass_out=False)
                self._log_target_params.update(duan_map)
                if log_truncated:
                    self.time_limit_reached_ = True

        for pos_sm, si in enumerate(signed_indices):
            sm_budget = _resolve_group_budget(tail_reserve_s, 0.5, skip_if_has_any=True)
            if sm_budget is None:
                break
            assert ds_unified is not None
            sm_opts = self.specs_[si].signed_magnitude
            assert isinstance(sm_opts, SignedMagnitude)
            sm_tl, sm_fids_list, sm_truncated = sm_budget
            sm_heads, sm_oof, sm_stats = train_signed_magnitude(
                ds_unified,
                sm_fids_list,
                sm_opts,
                self._prepare_group_c_arrays([si], ds_unified, base_params, spec_feature_masks=spec_feature_masks),
                nfold=int(self.nfold_),
                num_boost_round=self.num_boost_round,
                early_stopping_rounds=self.early_stopping_rounds,
                seed=self.seed,
                time_limit=(sm_tl / (len(signed_indices) - pos_sm)) if sm_tl is not None else None,
                fold_datasets=nested_fold_datasets,
                repeat_use_nested=[f_r is fids for f_r in sm_fids_list] if nested_fold_datasets is not None else None,
            )
            if sm_truncated or sm_stats.pop("time_limit_reached"):
                self.time_limit_reached_ = True
            sm_stats.pop("time_limit_reached", None)
            oof_raw[:, si] = sm_oof
            self.family_stats_[si] = {
                "name": self.specs_[si].name,
                "signed_magnitude": True,
                "oblique": bool(self.specs_[si].oblique),
                **sm_stats,
            }
            if sm_heads is not None:
                for head in sm_heads:
                    self._attach_feature_pools(head, zero_oblique=not self.specs_[si].oblique)
                self._signed_models_[si] = Booster.create_signed_magnitude(*sm_heads, magnitude_cap=sm_opts.cap)

        if sparse_oblique_indices:
            if has_cats:
                raise ValueError("split_axis='sparse_oblique' specs require numeric-only features (no categoricals).")
            if _is_scipy_spmatrix(X_train_unified):
                raise ValueError("split_axis='sparse_oblique' specs do not support scipy sparse inputs.")
            if _has_nonfinite_inf(X_train_unified):
                raise ValueError("split_axis='sparse_oblique' specs do not support infinite (+/-inf) feature values.")
            for si in sparse_oblique_indices:
                sp_so = self.specs_[si]
                if sp_so.oblique or sp_so.tomek or sp_so.rows is not None:
                    raise ValueError(
                        f"Sparse-oblique spec {sp_so.name!r} does not support ObliquePool, tomek, or custom row policies."
                    )
            so_reserve_s = tail_reserve_s
            if fit_deadline is not None and eff_time_limit is not None:
                if linear_indices:
                    so_reserve_s += min(10.0, 0.05 * eff_time_limit)
                so_reserve_s += nt_reserve_s
                so_reserve_s = min(so_reserve_s, 0.40 * eff_time_limit)
            rem_so_check = _rem_budget(so_reserve_s)
            if rem_so_check is not None and rem_so_check < 1.0 and _has_any_trained_family():
                self.time_limit_reached_ = True
                sparse_oblique_indices = []
        if sparse_oblique_indices:
            so_ds_params = dict(ds_params)
            so_ds_params["split_axis"] = "sparse_oblique"
            so_ds_params["device_type"] = _resolve_spec_device_native(
                so_ds_params.get("device_type", self.device_type), {"split_axis": "sparse_oblique"}
            )
            ds_so = Dataset(
                X_train_unified,
                label=y_arr,
                categorical_feature=[],
                params=so_ds_params,
                free_raw_data=False,
            ).construct()
            if raw_mask is None and self.oblique_pool_ is not None:
                n_total_feats = ds_so.num_feature()
                n_na_feats = (1 + self.na_summary_blocks_) if self.na_summary_blocks_ > 0 else 0
                n_after_ctr = n_total_feats - self.oblique_pool_.num_projections - n_na_feats
                raw_mask = np.zeros(n_total_feats, dtype=np.uint8)
                raw_mask[:n_after_ctr] = 1
                if n_na_feats > 0:
                    raw_mask[n_total_feats - n_na_feats :] = 1
            so_base_mask = raw_mask.copy() if raw_mask is not None else np.ones(ds_so.num_feature(), dtype=np.uint8)
            if self.feature_pool_ is not None and self._n_after_ctr_features is not None:
                i_lo = int(self._n_after_ctr_features)
                n_inter_fp = int(self.feature_pool_.num_interactions_)
                if n_inter_fp > 0:
                    i_hi = min(int(ds_so.num_feature()), i_lo + n_inter_fp)
                    if i_hi > i_lo:
                        so_base_mask[i_lo:i_hi] = 0
            so_sparse_mask: Optional[np.ndarray] = None
            so_n_pruned = 0
            if any(self.specs_[si].sparse_pruned for si in sparse_oblique_indices):
                sp_feat_limit = int(self._n_raw_features) if self._n_raw_features is not None else 0
                eff_gain_thr_so = self._effective_sparse_gain_threshold(n_rows)
                so_sparse_mask, so_n_pruned, pruned_ratio_so = _sparse_feature_mask_ex_native(
                    ds_so,
                    max_missing_rate=self.sparse_missing_threshold,
                    gain_missing_threshold=eff_gain_thr_so,
                    min_oof_gain=self.sparse_min_oof_gain,
                    labels=y_arr,
                    num_classes=(self.num_class_ if self.task == "multiclass" else 1),
                    min_keep_features=2,
                    feature_limit=sp_feat_limit,
                )
                if sparse_mask is None:
                    self.sparse_features_pruned_ = so_n_pruned
                    self.sparse_pruned_ratio_ = pruned_ratio_so
                if so_n_pruned > 0:
                    self.sparse_pruning_applied_ = True
            so_spec_masks: Dict[int, np.ndarray] = {
                si: (
                    np.ascontiguousarray(so_base_mask & so_sparse_mask, dtype=np.uint8)
                    if (self.specs_[si].sparse_pruned and so_sparse_mask is not None and so_n_pruned > 0)
                    else so_base_mask
                )
                for si in sparse_oblique_indices
            }
            so_budget = _resolve_group_budget(so_reserve_s, 1.0, skip_if_has_any=True)
            if so_budget is not None:
                so_tl, so_fids_list, so_truncated = so_budget
                so_is_mc = self.task == "multiclass"
                bst_so, oof_so, st_so, _ = self._train_group_repeated_native(
                    sparse_oblique_indices,
                    ds_so,
                    so_fids_list,
                    so_ds_params,
                    spec_feature_masks=so_spec_masks,
                    seed_mode=3,
                    use_fold_members=True,
                    num_class=(self.num_class_ if so_is_mc else 1),
                    time_limit=so_tl,
                    min_repeat_remaining_s=1.0,
                    stats_kind="sparse_oblique",
                )
                _store_group_result(sparse_oblique_indices, bst_so, oof_so, st_so, multiclass_out=so_is_mc)
                if so_truncated:
                    self.time_limit_reached_ = True

        if linear_indices:
            rem_lin_check = _rem_budget(tail_reserve_s)
            if rem_lin_check is not None and rem_lin_check < 0.5 and _has_any_trained_family():
                self.time_limit_reached_ = True
                linear_indices = []
        if linear_indices:
            for si in linear_indices:
                sp_lin = self.specs_[si]
                if sp_lin.oblique or sp_lin.tomek or sp_lin.rows is not None:
                    raise ValueError(
                        f"Linear-tree spec {sp_lin.name!r} does not support oblique, tomek, or custom row policies."
                    )
            lin_ds_params = dict(ds_params)
            lin_ds_params["linear_tree"] = True
            lin_ds_params["device_type"] = _resolve_spec_device_native(
                lin_ds_params.get("device_type", self.device_type), {"linear_tree": True}
            )
            ds_lin = Dataset(
                X_train_unified,
                label=y_arr,
                categorical_feature=ds_cat_feature,
                params=lin_ds_params,
                free_raw_data=False,
            ).construct()
            nested_lin_datasets: Optional[List[Dataset]] = None
            if nested_fold_X is not None:
                nested_lin_datasets = [
                    Dataset(
                        Xf,
                        label=y_arr,
                        categorical_feature=ds_cat_feature,
                        params=lin_ds_params,
                        free_raw_data=False,
                    ).construct()
                    for Xf in nested_fold_X
                ]
            if raw_mask is None and self.oblique_pool_ is not None:
                n_total_feats = ds_lin.num_feature()
                n_na_feats = (1 + self.na_summary_blocks_) if self.na_summary_blocks_ > 0 else 0
                n_after_ctr = n_total_feats - self.oblique_pool_.num_projections - n_na_feats
                raw_mask = np.zeros(n_total_feats, dtype=np.uint8)
                raw_mask[:n_after_ctr] = 1
                if n_na_feats > 0:
                    raw_mask[n_total_feats - n_na_feats :] = 1
            lin_sparse_mask: Optional[np.ndarray] = None
            lin_n_pruned = 0
            if any(self.specs_[si].sparse_pruned for si in linear_indices):
                sp_feat_limit = int(self._n_raw_features) if self._n_raw_features is not None else 0
                eff_gain_thr_lin = self._effective_sparse_gain_threshold(n_rows)
                lin_sparse_mask, lin_n_pruned, pruned_ratio_lin = _sparse_feature_mask_ex_native(
                    ds_lin,
                    max_missing_rate=self.sparse_missing_threshold,
                    gain_missing_threshold=eff_gain_thr_lin,
                    min_oof_gain=self.sparse_min_oof_gain,
                    labels=y_arr,
                    num_classes=(self.num_class_ if self.task == "multiclass" else 1),
                    min_keep_features=2,
                    feature_limit=sp_feat_limit,
                )
                if sparse_mask is None:
                    self.sparse_features_pruned_ = lin_n_pruned
                    self.sparse_pruned_ratio_ = pruned_ratio_lin
                if lin_n_pruned > 0:
                    self.sparse_pruning_applied_ = True
            # Exclude FeaturePool pairwise interaction columns and v2 GroupBy relative-ratio columns
            # (ratios/products can spike and destabilize leaf OLS) while keeping raw, CatCTR, and
            # bounded group-by features (mean, std, z-score, rel_diff).
            lin_base_mask = raw_mask.copy() if raw_mask is not None else np.ones(ds_lin.num_feature(), dtype=np.uint8)
            if self.feature_pool_ is not None and self._n_after_ctr_features is not None:
                i_lo = int(self._n_after_ctr_features)
                n_inter_fp = int(self.feature_pool_.num_interactions_)
                if n_inter_fp > 0:
                    i_hi = min(int(ds_lin.num_feature()), i_lo + n_inter_fp)
                    if i_hi > i_lo:
                        lin_base_mask[i_lo:i_hi] = 0
                gb_n_fp = int(self.feature_pool_.num_groupby_)
                if gb_n_fp > 0:
                    gb_total = (
                        int(self.feature_pool_.num_generated_features_)
                        - n_inter_fp
                        - int(self.feature_pool_.num_freq_)
                        - int(self.feature_pool_.num_row_stats_)
                        - int(self.feature_pool_.svd_rank_)
                    )
                    gb_fps = gb_total // gb_n_fp
                    if gb_fps == 5:
                        gb_start = i_lo + n_inter_fp
                        for g in range(gb_n_fp):
                            rr_col = gb_start + g * 5 + 4
                            if rr_col < int(ds_lin.num_feature()):
                                lin_base_mask[rr_col] = 0
            lin_spec_masks: Dict[int, np.ndarray] = {
                si: (
                    np.ascontiguousarray(lin_base_mask & lin_sparse_mask, dtype=np.uint8)
                    if (self.specs_[si].sparse_pruned and lin_sparse_mask is not None and lin_n_pruned > 0)
                    else lin_base_mask
                )
                for si in linear_indices
            }
            lin_budget = _resolve_group_budget(tail_reserve_s, 0.5, skip_if_has_any=True)
            if lin_budget is not None:
                lin_tl, lin_fids_list, lin_truncated = lin_budget
                lin_rep_nested = [f_r is fids for f_r in lin_fids_list] if nested_lin_datasets is not None else None
                lin_is_mc = self.task == "multiclass"
                bst_lin, oof_lin, st_lin, _ = self._train_group_repeated_native(
                    linear_indices,
                    ds_lin,
                    lin_fids_list,
                    lin_ds_params,
                    spec_feature_masks=lin_spec_masks,
                    seed_mode=2,
                    use_fold_members=True,
                    num_class=(self.num_class_ if lin_is_mc else 1),
                    time_limit=lin_tl,
                    min_repeat_remaining_s=0.5,
                    fold_datasets=nested_lin_datasets,
                    repeat_use_nested=lin_rep_nested,
                    stats_kind="linear",
                )
                _store_group_result(linear_indices, bst_lin, oof_lin, st_lin, multiclass_out=lin_is_mc)
                if lin_truncated:
                    self.time_limit_reached_ = True
        self.rff_model_ = None
        self.rff_applied_ = False
        self.rff_weight_ = 0.0
        self._rff_spec_idx_ = None
        self._rff_num_cols = None
        self._rff_num_positions = None
        self._rff_only_intercept_ = 0.0
        self.neural_model_ = None
        self.neural_models_ = []
        self.neural_zoo_models_ = []
        self.neural_applied_ = False
        self.neural_weight_ = 0.0
        self._neural_spec_idx_ = None
        self._neural_spec_indices_ = []
        self._neural_selected_entries_ = []
        self._neural_num_cols = []
        self._neural_num_positions = None
        self._neural_cat_cols = []
        self._neural_cat_positions = None
        self._neural_cat_vocabs = {}
        self._neural_only_intercept_ = 0.0
        self._l2_neural_entries = []
        self.multiclass_temperature_ = 1.0
        self.multiclass_temperature_applied_ = False

        train_total_s = time.perf_counter() - t_train_all
        train_raw_s = sum(float(self.family_stats_[si].get("train_s", 0.0)) for si in raw_indices)
        train_oblique_s = sum(float(self.family_stats_[si].get("train_s", 0.0)) for si in oblique_indices)

        sig_scale = float(self.base_params.get("sigmoid", 1.0)) if self.task == "binary" else 1.0
        rff_fit_s = 0.0
        rff_obj_ok = rff_obj_ok_upfront
        if self.rff_kernel is True:
            want_rff = (
                rff_obj_ok
                and not _is_scipy_spmatrix(X)
                and orig_num_cols is not None
                and len(orig_num_cols) >= 1
                and 1 + len(orig_num_cols) + self.rff_n_features <= 4096
                and n_rows >= max(2, self.nfold_)
            )
        elif self.rff_kernel == "auto":
            rff_max_rows = 25_000 if self.task in ("binary", "multiclass") else 50_000
            want_rff = (
                self.specs_input is None
                and self.preset != "fast"
                and not _is_scipy_spmatrix(X)
                and orig_num_cols is not None
                and 2 <= len(orig_num_cols) <= 256
                and 50 <= n_rows <= rff_max_rows
                and self.na_rate_ < 0.30
                and (self.task != "multiclass" or self.num_class_ <= 16)
                and rff_obj_ok
            )
        else:
            want_rff = False

        if want_rff and orig_num_cols is not None:
            rem_rff_check = _rem_budget(tail_reserve_s)
            if rem_rff_check is not None and rem_rff_check < 0.5:
                self.time_limit_reached_ = True
                want_rff = False
        if want_rff and orig_num_cols is not None:
            t_rff = time.perf_counter()
            X_rff = _extract_numeric_for_rff(X, orig_num_cols, self._promoted_binary_cat_vocabs)
            k_rff = (
                min(self.rff_n_features, 128)
                if (
                    self.rff_kernel == "auto"
                    and self.task in ("binary", "multiclass")
                    and (n_rows > 10_000 or len(orig_num_cols) > 64)
                )
                else self.rff_n_features
            )
            rff_nt = int(base_params.get("num_threads", 0) or 0)
            rff_seed = self.seed + 31337
            rff_nc = self.num_class_ if self.task == "multiclass" else 1
            if self.repeated_cv_mode_ == "true_repeated" and len(fids_list) > 1:
                rff_oof_acc = (
                    np.zeros((n_rows, rff_nc), dtype=np.float64)
                    if self.task == "multiclass"
                    else np.zeros(n_rows, dtype=np.float64)
                )
                rff_w_acc: Optional[np.ndarray] = None
                rff_model_last: Optional[RFFKernelModel] = None
                rff_rep_lams: List[float] = []
                for fids_r in fids_list:
                    m_r = RFFKernelModel(
                        task=self.task, num_class=rff_nc, n_rff=k_rff, seed=rff_seed, num_threads=rff_nt
                    ).fit_cv(X_rff, y_arr, fids_r)
                    assert m_r.oof_ is not None
                    assert m_r.weights_ is not None
                    rff_oof_acc += m_r.oof_ * inv_n_repeats
                    rff_w_acc = (
                        (m_r.weights_ * inv_n_repeats)
                        if rff_w_acc is None
                        else (rff_w_acc + m_r.weights_ * inv_n_repeats)
                    )
                    rff_rep_lams.append(float(m_r.best_lambda_))
                    rff_model_last = m_r
                assert rff_model_last is not None
                assert rff_w_acc is not None
                rff_model = rff_model_last
                rff_model.weights_ = rff_w_acc
                rff_model.oof_ = rff_oof_acc
                rff_model.best_lambda_ = float(np.median(rff_rep_lams))
                rff_model.cv_loss_ = _eval_oof_loss(
                    rff_oof_acc, self.y_train_, task=self.task, space="raw", soft_labels=self._soft_labels
                )
            else:
                rff_model = RFFKernelModel(
                    task=self.task, num_class=rff_nc, n_rff=k_rff, seed=rff_seed, num_threads=rff_nt
                ).fit_cv(X_rff, y_arr, fids)
            rff_fit_s = float(time.perf_counter() - t_rff)
            assert rff_model.oof_ is not None
            assert rff_model.weights_ is not None
            if np.all(np.isfinite(rff_model.oof_)) and np.all(np.isfinite(rff_model.weights_)):
                if self.task == "multiclass":
                    oof_raw = np.ascontiguousarray(
                        np.concatenate([oof_raw, rff_model.oof_[:, None, :]], axis=1), dtype=np.float64
                    )
                else:
                    rff_col = (
                        (rff_model.oof_ / sig_scale) if (self.task == "binary" and sig_scale != 1.0) else rff_model.oof_
                    )
                    oof_raw = np.ascontiguousarray(np.column_stack([oof_raw, rff_col]), dtype=np.float64)
                self._rff_spec_idx_ = m_total
                self._rff_num_cols = list(orig_num_cols)
                self._rff_num_positions = list(orig_num_positions) if orig_num_positions is not None else None
                self.rff_model_ = rff_model
                self.rff_applied_ = True
                self.specs_.append(ModelSpec(name="rff_kernel", params={"model_type": "rff_kernel"}))
                self.family_boosters_.append([])
                self.family_stats_.append(
                    {
                        "name": "rff_kernel",
                        "imbalance": "standard",
                        "boosting": "rff_kernel",
                        "extra_trees": False,
                        "oblique": False,
                        "linear_tree": False,
                        "train_s": rff_fit_s,
                        "trees_trained": 0,
                        "effective_trees": 0,
                        "trees_per_sec": 0.0,
                        "peak_vram_mb": 0.0,
                        "rff_n_features": int(k_rff),
                        "rff_best_lambda": float(rff_model.best_lambda_),
                    }
                )
                m_total += 1

        # Optional native C++/CUDA TabM-mini Periodic-Embedding BatchEnsemble MLP candidate.
        neural_fit_s = 0.0
        nt_num_cols: List[Any] = list(orig_num_cols) if orig_num_cols is not None else []
        nt_num_positions: List[int] = list(orig_num_positions) if orig_num_positions is not None else []
        nt_cat_cols: List[Any] = []
        nt_cat_positions: List[int] = [int(j) for j in cat_indices]
        nt_cat_vocabs: Dict[Any, List[Any]] = {}
        if PANDAS_INSTALLED and isinstance(X, pd_DataFrame):
            nt_cat_cols = [X.columns[j] for j in cat_indices]
            for cname in nt_cat_cols:
                if str(X[cname].dtype) == "category":
                    nt_cat_vocabs[cname] = list(X[cname].cat.categories)
        else:
            nt_cat_cols = list(nt_cat_positions)

        n_nt_total = len(nt_num_cols) + len(nt_cat_cols)
        eff_nt_dev = str(_canonicalize_params(base_params).get("device_type", self.device_type)).strip().lower()
        is_cuda_dev = eff_nt_dev in ("cuda", "gpu")
        is_metal_dev = eff_nt_dev == "metal"
        is_gpu_dev = is_cuda_dev or is_metal_dev
        if self.neural_tabular is True:
            want_neural = rff_obj_ok and not _is_scipy_spmatrix(X) and n_nt_total >= 1 and n_rows >= max(4, self.nfold_)
        elif self.neural_tabular == "auto":
            # Scalar CPU GEMM is intended for compact tables; GPU (CUDA/Metal) handles up to 100k rows x 500 cols.
            max_nt_rows = 100_000 if is_gpu_dev else 3_000
            max_nt_cols = 500 if is_gpu_dev else 40
            want_neural = (
                self.specs_input is None
                and self.preset != "fast"
                and not _is_scipy_spmatrix(X)
                and 1 <= n_nt_total <= max_nt_cols
                and 40 <= n_rows <= max_nt_rows
                and (self.task != "multiclass" or self.num_class_ <= 32)
                and rff_obj_ok
            )
        else:
            want_neural = False

        if want_neural:
            rem_nt_check = _rem_budget(tail_reserve_s)
            if rem_nt_check is not None and rem_nt_check < 0.5:
                self.time_limit_reached_ = True
                want_neural = False
        if want_neural:
            t_nt = time.perf_counter()
            X_nt_num, X_nt_cat = _extract_neural_inputs(
                X,
                nt_num_cols,
                nt_cat_cols,
                self._promoted_binary_cat_vocabs,
                nt_cat_vocabs,
                num_positions=nt_num_positions,
                cat_positions=nt_cat_positions,
            )
            nt_nc = self.num_class_ if self.task == "multiclass" else 1
            nt_threads = int(base_params.get("num_threads", 0) or 0)
            nt_dev = "cuda" if is_cuda_dev else ("metal" if is_metal_dev else "cpu")
            nt_fids_runs = (
                list(fids_list) if (self.repeated_cv_mode_ == "true_repeated" and len(fids_list) > 1) else [fids]
            )
            nt_cfgs = _neural_configs_native(
                self.task,
                self.preset,
                n_rows=n_rows,
                n_num=len(nt_num_cols),
                n_cat=len(nt_cat_cols),
                is_cuda=is_gpu_dev,
                default_k_members=self.neural_k,
                default_hidden_dim=self.neural_hidden_dim,
                default_max_epochs=self.neural_max_epochs,
            )
            n_nt_cfgs = len(nt_cfgs)
            for cfg_idx, nt_cfg in enumerate(nt_cfgs):
                if fit_deadline is not None:
                    rem_before_cfg = _rem_budget(tail_reserve_s)
                    assert rem_before_cfg is not None
                    if rem_before_cfg < 0.5:
                        self.time_limit_reached_ = True
                        break
                t_cfg = time.perf_counter()
                nt_models_c: List[NeuralTabularModel] = []
                nt_oof_acc = (
                    np.zeros((n_rows, nt_nc), dtype=np.float64)
                    if self.task == "multiclass"
                    else np.zeros(n_rows, dtype=np.float64)
                )
                nt_cv_losses: List[float] = []
                for rep_i, fids_r in enumerate(nt_fids_runs):
                    nt_tl: Optional[float] = None
                    if fit_deadline is not None:
                        rem_nt = _rem_budget(tail_reserve_s)
                        assert rem_nt is not None
                        if rem_nt < 0.5:
                            self.time_limit_reached_ = True
                            break
                        rem_slots = (n_nt_cfgs - cfg_idx - 1) * len(nt_fids_runs) + (len(nt_fids_runs) - rep_i)
                        nt_tl = rem_nt / float(max(1, rem_slots))
                    nt_r = NeuralTabularModel(
                        task=self.task,
                        num_class=nt_nc,
                        k_members=int(nt_cfg["k_members"]),
                        hidden_dim=int(nt_cfg["hidden_dim"]),
                        max_epochs=int(nt_cfg["max_epochs"]),
                        patience=int(nt_cfg["patience"]),
                        learning_rate=float(nt_cfg["learning_rate"]),
                        weight_decay=float(nt_cfg["weight_decay"]),
                        dropout=float(nt_cfg["dropout"]),
                        device_type=nt_dev,
                        seed=self.seed + 71717 + cfg_idx * 7919 + rep_i * 1009,
                        num_threads=nt_threads,
                        time_limit=nt_tl,
                    ).fit_cv(X_nt_num, X_nt_cat, y_arr, fids_r)
                    if nt_r.time_limit_reached_:
                        self.time_limit_reached_ = True
                    assert nt_r.oof_ is not None
                    nt_oof_acc += nt_r.oof_
                    nt_cv_losses.append(float(nt_r.cv_loss_))
                    nt_models_c.append(nt_r)
                    if nt_r.time_limit_reached_:
                        break
                cfg_fit_s = float(time.perf_counter() - t_cfg)
                if nt_models_c:
                    nt_oof_acc /= float(len(nt_models_c))
                if nt_models_c and np.all(np.isfinite(nt_oof_acc)):
                    if self.task == "multiclass":
                        oof_raw = np.ascontiguousarray(
                            np.concatenate([oof_raw, nt_oof_acc[:, None, :]], axis=1), dtype=np.float64
                        )
                    else:
                        nt_col = (
                            (nt_oof_acc / sig_scale) if (self.task == "binary" and sig_scale != 1.0) else nt_oof_acc
                        )
                        oof_raw = np.ascontiguousarray(np.column_stack([oof_raw, nt_col]), dtype=np.float64)
                    cfg_name = str(nt_cfg["name"])
                    if self._neural_spec_idx_ is None:
                        self._neural_spec_idx_ = m_total
                        self.neural_model_ = nt_models_c[0]
                        self.neural_models_ = nt_models_c
                    self._neural_spec_indices_.append(m_total)
                    self.neural_zoo_models_.append(nt_models_c)
                    self._neural_num_cols = nt_num_cols
                    self._neural_num_positions = nt_num_positions
                    self._neural_cat_cols = nt_cat_cols
                    self._neural_cat_positions = nt_cat_positions
                    self._neural_cat_vocabs = nt_cat_vocabs
                    self.neural_applied_ = True
                    self.specs_.append(
                        ModelSpec(
                            name=cfg_name,
                            params={
                                "model_type": "neural_tabular",
                                "k_members": int(nt_cfg["k_members"]),
                                "hidden_dim": int(nt_cfg["hidden_dim"]),
                                "dropout": float(nt_cfg["dropout"]),
                            },
                        )
                    )
                    self.family_boosters_.append([])
                    self.family_stats_.append(
                        {
                            "name": cfg_name,
                            "imbalance": "standard",
                            "boosting": "neural_tabular",
                            "extra_trees": False,
                            "oblique": False,
                            "linear_tree": False,
                            "train_s": cfg_fit_s,
                            "trees_trained": 0,
                            "effective_trees": 0,
                            "trees_per_sec": 0.0,
                            "peak_vram_mb": 0.0,
                            "neural_k": int(nt_cfg["k_members"]),
                            "neural_hidden_dim": int(nt_cfg["hidden_dim"]),
                            "neural_dropout": float(nt_cfg["dropout"]),
                            "neural_cv_loss": float(np.mean(nt_cv_losses)),
                        }
                    )
                    m_total += 1
            neural_fit_s = float(time.perf_counter() - t_nt)

        # When time_limit is set, prune unstarted/incomplete tree families before selection
        # natively in C++ so zero-tree or partially populated folds never corrupt the OOF matrix.
        if eff_time_limit is not None and m_total > 0:
            nt_idx_set = set(self._neural_spec_indices_)
            is_non_tree_arr = np.ascontiguousarray(
                [
                    1 if (si == self._rff_spec_idx_ or si in nt_idx_set or si in self._signed_models_) else 0
                    for si in range(m_total)
                ],
                dtype=np.uint8,
            )
            offsets_list = [0]
            tree_cnts_flat: List[int] = []
            for si in range(m_total):
                if is_non_tree_arr[si] == 0:
                    trained_cnts = (
                        family_member_trees_trained[si]
                        if si < len(family_member_trees_trained)
                        and len(family_member_trees_trained[si]) == len(self.family_boosters_[si])
                        else [int(b.num_trees()) for b in self.family_boosters_[si]]
                    )
                    tree_cnts_flat.extend(trained_cnts)
                offsets_list.append(len(tree_cnts_flat))
            offsets_arr = np.ascontiguousarray(offsets_list, dtype=np.int32)
            tree_cnts_arr = (
                np.ascontiguousarray(tree_cnts_flat, dtype=np.int32) if tree_cnts_flat else np.empty(0, dtype=np.int32)
            )
            oof_c = np.ascontiguousarray(oof_raw, dtype=np.float64)
            prune_nc = self.num_class_ if self.task == "multiclass" else 1
            prune_nt = int(base_params.get("num_threads", 0) or 0)
            out_kept_arr = np.empty(m_total, dtype=np.int32)
            out_num_kept = ctypes.c_int(0)
            oof_ptr = oof_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            _safe_call(
                _LIB.FLC_EnsemblePruneIncompleteFamilies(
                    oof_ptr,
                    ctypes.c_int64(int(n_rows)),
                    ctypes.c_int(m_total),
                    ctypes.c_int(prune_nc),
                    ctypes.c_int(int(self.nfold_)),
                    is_non_tree_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    offsets_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    (tree_cnts_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if tree_cnts_arr.size > 0 else None),
                    ctypes.c_double(0.25),
                    ctypes.c_int(prune_nt),
                    out_kept_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    ctypes.byref(out_num_kept),
                    oof_ptr,
                )
            )
            n_kept = int(out_num_kept.value)
            if n_kept == 0:
                raise FalcataError(
                    f"DiverseEnsemble time_limit={eff_time_limit:g}s expired before any complete "
                    f"{self.nfold_}-fold family finished training; increase time_limit or use preset='fast'."
                )
            if n_kept < m_total:
                valid_specs = [int(x) for x in out_kept_arr[:n_kept].tolist()]
                old_to_compact = {old_i: new_i for new_i, old_i in enumerate(valid_specs)}
                self.specs_ = [self.specs_[i] for i in valid_specs]
                self.family_boosters_ = [self.family_boosters_[i] for i in valid_specs]
                self.family_stats_ = [self.family_stats_[i] for i in valid_specs]
                new_shape: Tuple[int, ...] = (
                    (n_rows, n_kept, prune_nc) if self.task == "multiclass" else (n_rows, n_kept)
                )
                oof_raw = np.array(
                    oof_c.ravel()[: int(n_rows) * n_kept * prune_nc].reshape(new_shape),
                    dtype=np.float64,
                    copy=True,
                )
                self._log_target_params = {
                    old_to_compact[k]: v for k, v in self._log_target_params.items() if k in old_to_compact
                }
                self._signed_models_ = {
                    old_to_compact[k]: v for k, v in self._signed_models_.items() if k in old_to_compact
                }
                self._rff_spec_idx_ = (
                    old_to_compact[self._rff_spec_idx_]
                    if self._rff_spec_idx_ is not None and self._rff_spec_idx_ in old_to_compact
                    else None
                )
                compacted_nt_idxs: List[int] = []
                compacted_nt_zoo: List[List[NeuralTabularModel]] = []
                for old_ni, ms_ni in zip(self._neural_spec_indices_, self.neural_zoo_models_, strict=True):
                    if old_ni in old_to_compact:
                        compacted_nt_idxs.append(old_to_compact[old_ni])
                        compacted_nt_zoo.append(ms_ni)
                self._neural_spec_indices_ = compacted_nt_idxs
                self.neural_zoo_models_ = compacted_nt_zoo
                if compacted_nt_idxs:
                    self._neural_spec_idx_ = compacted_nt_idxs[0]
                    self.neural_models_ = compacted_nt_zoo[0]
                    self.neural_model_ = compacted_nt_zoo[0][0]
                else:
                    self._neural_spec_idx_ = None
                    self.neural_models_ = []
                    self.neural_model_ = None
                    self.neural_applied_ = False
                m_total = n_kept

        self.oof_raw_ = oof_raw
        oof_eval = self._regression_selection_oof() if self.task == "regression" else oof_raw
        mc_metric = "class_share_logloss" if self.task == "multiclass" and self._has_only_forests() else None
        for si in range(m_total):
            fam_oof = oof_eval[:, si, :] if self.task == "multiclass" else (oof_eval[:, si] * sig_scale)
            self.family_stats_[si]["oof_metric"] = _eval_oof_loss(
                fam_oof, self.y_train_, task=self.task, space="raw", metric=mc_metric, soft_labels=self._soft_labels
            )
        self.total_trees_trained_ = sum(int(st.get("trees_trained", 0)) for st in self.family_stats_)

        # 3. Fit selector & compile winning sparse subset into ONE pruned native Booster.
        sel_method = self.selector
        if self.task == "regression" and sel_method in (
            "nn_logistic",
            "nn_logistic_simplex",
            "caruana_pr_auc_calibrated",
            "caruana_auc_calibrated",
            "pr_auc_blend",
            "auc_blend",
            "roc_auc_optimal",
        ):
            sel_method = "nn_ridge"
        self.select(method=sel_method, alphas=alphas)

        # 4. Optional native pure-tree L2 residual stacker (CV-gated against L1 OOF loss, scalar tasks).
        l2_fit_s = 0.0
        canon_obj = (
            str(base_params.get("objective", "binary" if self.task == "binary" else "regression")).strip().lower()
        )
        l2_obj_ok = (
            canon_obj in (_SOFT_LABEL_OBJECTIVES if self._soft_labels else ("binary", "binary_logloss"))
            if self.task == "binary"
            else (
                canon_obj in ("regression", "regression_l2", "l2", "rmse", "l2_root")
                and not _parse_bool_param(base_params.get("reg_sqrt", False))
                if self.task == "regression"
                else False
            )
        )
        rem_l2 = _rem_budget(1.0)
        l1_elapsed_s = float(time.perf_counter() - t_total)
        if self.l2_eval_mode == "nested":
            l2_budget_ok = (not self.time_limit_reached_) and (rem_l2 is None or rem_l2 >= max(2.0, l1_elapsed_s))
        else:
            l2_budget_ok = rem_l2 is None or rem_l2 >= 2.0
        has_hybrid_l1 = (
            self.linear_booster_ is not None
            or bool(self.log_target_boosters_)
            or bool(self.link_target_boosters_)
            or bool(self._is_intercept_only_link_)
            or bool(self.signed_magnitude_boosters_)
            or self.rff_weight_ != 0.0
            or self.neural_weight_ != 0.0
        )
        l2_eligible_common = (
            self.meta_learner in ("gbdt_residual", "auto")
            and (self.compression is None or (self.meta_learner == "gbdt_residual" and not has_hybrid_l1))
            and self.repeated_cv_mode_ != "true_repeated"
            and l2_obj_ok
            and self.selection_ is not None
            and self.selection_.prediction_space == "raw"
            and n_rows >= 200
        )
        l2_can_run = l2_eligible_common and (
            (self.l2_eval_mode == "nested" and len(self.specs_) >= 2)
            or (self.l2_eval_mode == "fast" and self.selection_ is not None and self.selection_.n_selected >= 2)
        )
        if l2_can_run:
            if not l2_budget_ok:
                self.time_limit_reached_ = True
            else:
                t_l2 = time.perf_counter()
                if self.l2_eval_mode == "nested":
                    self._fit_l2_residual_stacker_nested(
                        X_nested_input,
                        X,
                        y_arr,
                        fids,
                        base_params,
                        raw_cat_indices,
                        alphas=alphas,
                        groups=groups_arr,
                        deadline=fit_deadline,
                    )
                else:
                    self._fit_l2_residual_stacker(
                        X,
                        y_arr,
                        fids,
                        base_params,
                        raw_cat_indices,
                        groups=groups_arr,
                        deadline=fit_deadline,
                    )
                l2_fit_s = time.perf_counter() - t_l2
        elif self.l2_eval_mode == "nested" and self.meta_learner in ("gbdt_residual", "auto"):
            warnings.warn(
                "DiverseEnsemble(l2_eval_mode='nested') was skipped because L2 residual stacking is "
                "not eligible for this fit (e.g. true_repeated CV, n_rows < 200, non-raw selector, "
                "fewer than 2 specs, or unsupported objective/compression).",
                UserWarning,
                stacklevel=2,
            )

        self.compressed_model_ = None
        if self.compression is not None:
            comp_kw = dict(self.compression_kwargs or {})
            canon = self.compression.strip().lower().replace("_", "-")
            if canon in ("dynamic", "auto") and "X_sample" not in comp_kw:
                comp_kw["X_sample"] = X
            self.compress(self.compression, **comp_kw)

        self.timings_ = {
            "cat_ctr_fit_s": float(cat_ctr_fit_s),
            "feature_pool_fit_s": float(feature_pool_fit_s),
            "dataset_build_s": float(ds_raw_s),
            "oblique_fit_s": float(oblique_fit_s),
            "oblique_dataset_build_s": float(ds_oblique_s),
            "train_raw_s": float(train_raw_s),
            "train_oblique_s": float(train_oblique_s),
            "stage1_screen_s": float(stage1_screen_s),
            "train_total_s": float(train_total_s),
            "rff_fit_s": float(rff_fit_s),
            "neural_fit_s": float(neural_fit_s),
            "selector_s": float(self.selection_.fit_time_s) if self.selection_ is not None else 0.0,
            "l2_stacker_s": float(l2_fit_s),
            "compile_s": float(self.timings_.get("compile_s", 0.0)),
            "total_s": float(time.perf_counter() - t_total),
        }
        return self

    @staticmethod
    def _extract_l2_raw_cols(X: Any, col_indices: Sequence[int]) -> np.ndarray:
        n_rows = int(X.shape[0]) if hasattr(X, "shape") else len(X)
        if not col_indices or n_rows == 0:
            return np.empty((n_rows, len(col_indices)), dtype=np.float32)
        if PANDAS_INSTALLED and isinstance(X, pd_DataFrame):
            return np.ascontiguousarray(X.iloc[:, list(col_indices)].to_numpy(dtype=np.float32, na_value=np.nan))
        if _is_scipy_spmatrix(X):
            X_sub = X.tocsc() if getattr(X, "format", None) not in ("csr", "csc") else X
            try:
                return np.ascontiguousarray(X_sub[:, list(col_indices)].toarray(), dtype=np.float32)
            except (TypeError, NotImplementedError):
                return np.ascontiguousarray(X.tocsc()[:, list(col_indices)].toarray(), dtype=np.float32)
        return np.ascontiguousarray(np.asarray(X)[:, list(col_indices)], dtype=np.float32)

    @staticmethod
    def _assemble_l2_matrix(
        z_l1: np.ndarray,
        fam_margins: np.ndarray,
        x_top: np.ndarray,
        *,
        num_threads: int = 1,
    ) -> np.ndarray:
        fam_arr = np.ascontiguousarray(fam_margins, dtype=np.float64)
        n_rows = int(fam_arr.shape[0])
        n_fam = int(fam_arr.shape[1])
        n_raw = int(x_top.shape[1])
        if n_rows == 0:
            return np.empty((0, 5 + n_fam + n_raw), dtype=np.float32)
        z_arr = np.ascontiguousarray(z_l1, dtype=np.float64).ravel()
        if z_arr.shape[0] != n_rows:
            raise ValueError(f"z_l1 length ({z_arr.shape[0]}) != fam_margins rows ({n_rows})")
        if x_top.shape[0] != n_rows:
            raise ValueError(f"x_top rows ({x_top.shape[0]}) != fam_margins rows ({n_rows})")
        raw_arr: Optional[np.ndarray] = None
        if n_raw > 0:
            if x_top.dtype == np.float64:
                raw_arr = np.ascontiguousarray(x_top, dtype=np.float64)
                raw_dtype = 1  # C_API_DTYPE_FLOAT64
            else:
                raw_arr = np.ascontiguousarray(x_top, dtype=np.float32)
                raw_dtype = 0  # C_API_DTYPE_FLOAT32
            raw_ptr: Any = raw_arr.ctypes.data_as(ctypes.c_void_p)
        else:
            raw_dtype = 0
            raw_ptr = ctypes.c_void_p(0)
        out = np.empty((n_rows, 5 + n_fam + n_raw), dtype=np.float32)
        _safe_call(
            _LIB.FLC_EnsembleBuildL2Matrix(
                fam_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int64(n_rows),
                ctypes.c_int(n_fam),
                ctypes.c_void_p(0),
                ctypes.c_double(0.0),
                ctypes.c_double(1.0),
                z_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                raw_ptr,
                ctypes.c_int(raw_dtype),
                ctypes.c_int(n_raw),
                ctypes.c_void_p(0),
                ctypes.c_int(n_raw),
                ctypes.c_int(int(num_threads)),
                out.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_int(0),  # C_API_DTYPE_FLOAT32
                ctypes.c_void_p(0),
            )
        )
        return out

    @staticmethod
    def _slice_rows(X: Any, idx: np.ndarray) -> Any:
        if PANDAS_INSTALLED and isinstance(X, pd_DataFrame):
            return X.iloc[idx].reset_index(drop=True)
        if _is_scipy_spmatrix(X):
            if getattr(X, "format", None) == "coo" or not hasattr(X, "__getitem__"):
                return X.tocsr()[idx]
            try:
                return X[idx]
            except TypeError:
                return X.tocsr()[idx]
        return np.asarray(X)[idx]

    @staticmethod
    def _build_nested_inner_folds(
        fold_ids: np.ndarray,
        y_arr: np.ndarray,
        groups: Optional[np.ndarray],
        tr_idx: np.ndarray,
        task: str,
        seed: int,
        *,
        outer_fold: int,
    ) -> Optional[Tuple[np.ndarray, int]]:
        """Build inner CV fold IDs on ``tr_idx`` without touching held-out outer rows.

        Delegates to native C++ ``FLC_BuildNestedInnerFolds``: when >= 2 outer folds remain
        in ``tr_idx``, remaps them to ``0..(K-2)`` preserving group/time/stratified boundaries
        without inspecting held-out outer rows; for 2-fold outer CV, uses native ``GroupKFold``
        when ``groups`` is provided (returning ``None`` if fewer than 2 groups exist in ``tr_idx``),
        else native stratified binary 2-fold or deterministic modulo 2-fold.
        """
        n_tr = int(tr_idx.shape[0])
        if n_tr < 2:
            return None
        is_cls = 1 if task == "binary" else 0
        out_inner = np.empty(n_tr, dtype=np.uint8)
        out_nfold = ctypes.c_int(0)
        fids_u8 = np.ascontiguousarray(fold_ids, dtype=np.uint8).ravel()
        n_total = int(fids_u8.shape[0])
        y_f64 = np.ascontiguousarray(y_arr, dtype=np.float64).ravel()
        g64: Optional[np.ndarray] = None
        if groups is not None:
            if np.issubdtype(groups.dtype, np.integer) and groups.dtype != np.uint64:
                g64 = np.ascontiguousarray(groups, dtype=np.int64).ravel()
            else:
                g64 = np.zeros(n_total, dtype=np.int64)
                _, g64[tr_idx] = np.unique(groups[tr_idx], return_inverse=True)
            g_ptr: Any = g64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
        else:
            g_ptr = ctypes.c_void_p(0)
        _safe_call(
            _LIB.FLC_BuildNestedInnerFolds(
                fids_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_int64(n_total),
                ctypes.c_int(int(outer_fold)),
                ctypes.c_int(0),  # auto inner_nfold
                y_f64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                g_ptr,
                ctypes.c_int(is_cls),
                ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF),
                out_inner.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.byref(out_nfold),
            )
        )
        if int(out_nfold.value) < 2:
            return None
        return out_inner, int(out_nfold.value)

    def _clone_for_nested_l2(self, *, inner_nfold: int, tr_idx: np.ndarray) -> "DiverseEnsemble":
        """Build an unfitted inner DiverseEnsemble for one outer fold of nested L2 evaluation.

        Intentionally uses ``time_limit=None`` so inner fold F's pipeline (including
        successive halving, family pruning, and stopping) never depends on how long
        outer training or earlier folds took under fold F's labels.
        """
        specs_copy = copy.deepcopy(self.specs_input) if self.specs_input is not None else None
        for sp in specs_copy or ():
            if isinstance(sp.signed_magnitude, SignedMagnitude):
                sp.signed_magnitude = sp.signed_magnitude.take(tr_idx)
        inner = DiverseEnsemble(
            task=self.task,
            num_class=self.num_class,
            specs=specs_copy,
            preset=self.preset,
            base_params=dict(self.base_params),
            nfold=inner_nfold,
            num_boost_round=self.num_boost_round,
            early_stopping_rounds=self.early_stopping_rounds,
            selector=self.selector,
            include_oblique=self.include_oblique,
            oblique_projections=self.oblique_projections,
            oblique_density=self.oblique_density,
            oblique_supervised_fraction=self.oblique_supervised_fraction,
            oblique_ridge_lambda=self.oblique_ridge_lambda,
            missing_summary=self.missing_summary,
            include_linear_trees=self.include_linear_trees,
            meta_learner="linear",
            l2_eval_mode="fast",
            batch_mode=self.batch_mode,
            device_type=self.device_type,
            seed=self.seed,
            compression=None,
            compression_kwargs=None,
            imbalance=self.imbalance,
            imbalance_threshold=self.imbalance_threshold,
            tomek_max_pairs=self.tomek_max_pairs,
            threshold_metric=self.threshold_metric,
            threshold_beta=self.threshold_beta,
            cat_ctr=self.cat_ctr,
            cat_ctr_max_order=self.cat_ctr_max_order,
            cat_ctr_max_pairs=self.cat_ctr_max_pairs,
            cat_ctr_priors=self.cat_ctr_priors,
            cat_ctr_nested=self.cat_ctr_nested,
            cat_high_card_threshold=self.cat_high_card_threshold,
            small_n_scaling=self.small_n_scaling,
            auto_max_bin=self.auto_max_bin,
            skewed_target=self.skewed_target,
            promote_binary_cats=self.promote_binary_cats,
            feature_interactions=self.feature_interactions,
            groupby_aggs=self.groupby_aggs,
            freq_encoding=self.freq_encoding,
            row_stats=self.row_stats,
            parse_datetimes=self.parse_datetimes,
            sparse_svd=self.sparse_svd,
            sparse_svd_rank=self.sparse_svd_rank,
            cat_ctr_rsfc=self.cat_ctr_rsfc,
            oblique_rank_gauss=self.oblique_rank_gauss,
            n_repeats=self.n_repeats_,
            sparse_pruning=self.sparse_pruning,
            sparse_missing_threshold=self.sparse_missing_threshold,
            sparse_gain_threshold=self.sparse_gain_threshold,
            sparse_min_oof_gain=self.sparse_min_oof_gain,
            rff_kernel=self.rff_kernel,
            rff_n_features=self.rff_n_features,
            neural_tabular=self.neural_tabular,
            neural_k=self.neural_k,
            neural_hidden_dim=self.neural_hidden_dim,
            neural_max_epochs=self.neural_max_epochs,
            multiclass_temperature=self.multiclass_temperature,
            successive_halving=self.successive_halving,
            stage1_nfold=self.stage1_nfold,
            stage1_rounds=self.stage1_rounds,
            stage1_early_stopping=self.stage1_early_stopping,
            stage2_top_k=self.stage2_top_k,
            time_limit=None,
            include_sparse_oblique=self.include_sparse_oblique,
            soft_labels=self.soft_labels,
        )
        if self.parse_datetimes == "auto" and self.compression is not None:
            inner._skip_cat_datetime_auto = True
        return inner

    def _fit_l2_residual_stacker_nested(
        self,
        X_raw_input: Any,
        X_parsed: Any,
        y_arr: np.ndarray,
        fold_ids: np.ndarray,
        base_params: Dict[str, Any],
        cat_indices: Sequence[int],
        *,
        alphas: Optional[Sequence[float]] = None,
        groups: Optional[np.ndarray] = None,
        deadline: Optional[float] = None,
    ) -> None:
        """Strictly nested outer-fold evaluation for the scalar L2 residual stacker.

        For each outer fold ``F``, fits an isolated inner :class:`DiverseEnsemble`
        exclusively on ``fold_ids != F`` (including all supervised transforms, L1 family
        training, selection weights/intercept, gain-ranked L2 features, and L2 residual
        boosters) and predicts both pure L1 and L1+L2 margins on ``fold_ids == F``.
        Compares L1 and L2 on identical outer rows; if accepted, refits the deployment
        L2 residual stacker separately on the full outer L1 model.
        """
        assert self.y_train_ is not None
        n_rows = int(y_arr.shape[0])
        sig_scale = float(self.base_params.get("sigmoid", 1.0)) if self.task == "binary" else 1.0
        z_l1_nested = np.empty(n_rows, dtype=np.float64)
        z_l2_nested = np.empty(n_rows, dtype=np.float64)

        for k in range(self.nfold_):
            if deadline is not None and time.perf_counter() >= deadline:
                self.time_limit_reached_ = True
                return
            tr_idx = np.flatnonzero(fold_ids != k)
            va_idx = np.flatnonzero(fold_ids == k)
            X_tr = self._slice_rows(X_raw_input, tr_idx)
            X_va = self._slice_rows(X_raw_input, va_idx)
            y_tr = y_arr[tr_idx]
            groups_tr = groups[tr_idx] if groups is not None else None
            inner_split = self._build_nested_inner_folds(
                fold_ids,
                y_arr,
                groups,
                tr_idx,
                ("regression" if self._soft_labels else self.task),
                self.seed + k * 97,
                outer_fold=k,
            )
            if inner_split is None:
                warnings.warn(
                    f"Skipping nested L2 evaluation: outer fold {k} training split has fewer than 2 unique groups.",
                    UserWarning,
                    stacklevel=2,
                )
                return
            inner_fids, inner_nfold = inner_split
            inner = self._clone_for_nested_l2(inner_nfold=inner_nfold, tr_idx=tr_idx)
            try:
                inner.fit(X_tr, y_tr, fold_ids=inner_fids, alphas=alphas, groups=groups_tr)
            except (FalcataError, ValueError) as exc:
                warnings.warn(
                    f"Skipping nested L2 evaluation because inner fit for outer fold {k} failed: {exc}",
                    UserWarning,
                    stacklevel=2,
                )
                return
            if deadline is not None and time.perf_counter() >= deadline:
                self.time_limit_reached_ = True
                return

            pred_raw_nested = self.task != "regression"
            m_l1_va = np.asarray(inner.predict(X_va, raw_score=pred_raw_nested), dtype=np.float64).ravel()
            z_l1_va = m_l1_va * sig_scale if (self.task == "binary" and sig_scale != 1.0) else m_l1_va
            z_l1_nested[va_idx] = z_l1_va

            if (
                inner.selection_ is not None
                and inner.selection_.prediction_space == "raw"
                and inner.selection_.n_selected >= 2
                and inner.fold_ids_ is not None
            ):
                inner_bp = dict(getattr(inner, "_l2_fit_base_params_", {}))
                inner_cat_indices = list(getattr(inner, "_l2_fit_cat_indices_", ()))
                X_tr_parsed = inner._apply_parse_datetimes(X_tr)
                try:
                    inner._fit_l2_residual_stacker(
                        X_tr_parsed,
                        y_tr,
                        inner.fold_ids_,
                        inner_bp,
                        inner_cat_indices,
                        groups=groups_tr,
                        deadline=None,
                        force_accept=True,
                    )
                except (FalcataError, ValueError) as exc:
                    warnings.warn(
                        f"Skipping nested L2 evaluation because inner L2 fit for outer fold {k} failed: {exc}",
                        UserWarning,
                        stacklevel=2,
                    )
                    return
                if inner.l2_applied_:
                    m_l2_va = np.asarray(inner.predict(X_va, raw_score=pred_raw_nested), dtype=np.float64).ravel()
                    z_l2_va = m_l2_va * sig_scale if (self.task == "binary" and sig_scale != 1.0) else m_l2_va
                    z_l2_nested[va_idx] = z_l2_va
                else:
                    z_l2_nested[va_idx] = z_l1_va
            else:
                z_l2_nested[va_idx] = z_l1_va

        nested_l1_loss = float(
            _eval_oof_loss(z_l1_nested, self.y_train_, task=self.task, space="raw", soft_labels=self._soft_labels)
        )
        nested_l2_loss = float(
            _eval_oof_loss(z_l2_nested, self.y_train_, task=self.task, space="raw", soft_labels=self._soft_labels)
        )
        self.l2_eval_mode_ = "nested"
        self.l2_nested_l1_oof_ = z_l1_nested
        self.l2_nested_l2_oof_ = z_l2_nested
        self.l2_nested_l1_metric_ = nested_l1_loss
        self.l2_nested_l2_metric_ = nested_l2_loss
        self.l2_oof_metric_ = nested_l2_loss

        rel_improve = (nested_l1_loss - nested_l2_loss) / max(abs(nested_l1_loss), 1e-12)
        min_rel = 5e-4 if self.meta_learner == "auto" else 1e-4
        if (
            not (np.isfinite(nested_l2_loss) and nested_l2_loss < nested_l1_loss and rel_improve >= min_rel)
            or self.selection_ is None
            or self.selection_.prediction_space != "raw"
            or self.selection_.n_selected < 2
        ):
            return

        # Deployment refit on full outer L1 OOF matrix, keeping strictly nested OOF diagnostics.
        self._fit_l2_residual_stacker(
            X_parsed,
            y_arr,
            fold_ids,
            base_params,
            cat_indices,
            groups=groups,
            deadline=deadline,
            force_accept=True,
            eval_oof_override=z_l2_nested,
        )

    def _fit_l2_residual_stacker(
        self,
        X: Any,
        y_arr: np.ndarray,
        fold_ids: np.ndarray,
        base_params: Dict[str, Any],
        cat_indices: Sequence[int],
        *,
        groups: Optional[np.ndarray] = None,
        deadline: Optional[float] = None,
        force_accept: bool = False,
        eval_oof_override: Optional[np.ndarray] = None,
    ) -> None:
        assert self.selection_ is not None
        assert self.oof_raw_ is not None
        assert self.y_train_ is not None
        res = self.selection_
        sig_scale = float(self.base_params.get("sigmoid", 1.0)) if self.task == "binary" else 1.0
        surv = [i for i in range(len(self.specs_)) if float(res.weights[i]) > 0.0]
        if len(surv) < 2:
            return

        lin_clip_single: Optional[Tuple[float, float]] = None
        if self.task == "regression" and self.y_train_ is not None and self.y_train_.size > 0:
            y_fin = self.y_train_[np.isfinite(self.y_train_)]
            if y_fin.size > 0:
                y_lo = float(np.min(y_fin))
                y_hi = float(np.max(y_fin))
                y_span = y_hi - y_lo
                if y_span > 0.0:
                    lin_clip_single = (y_lo - 0.5 * y_span, y_hi + 0.5 * y_span)

        oof_base = self._regression_selection_oof() if self.task == "regression" else self.oof_raw_
        oof_scaled = oof_base * sig_scale if sig_scale != 1.0 else oof_base
        w_surv = np.asarray([float(res.weights[i]) for i in surv], dtype=np.float64)
        fam_oof = np.array(oof_scaled[:, surv], dtype=np.float64, copy=True)
        # Apply the exact same per-family regression linear-tree clip envelope to OOF as to inference.
        if lin_clip_single is not None:
            for pos, idx in enumerate(surv):
                sp_i = self.specs_[idx]
                if sp_i.target_transform is None and _is_linear_spec(sp_i, self.base_params):
                    fam_oof[:, pos] = np.clip(fam_oof[:, pos], lin_clip_single[0], lin_clip_single[1])
        # Select up to 12 top original raw numeric columns by L1 booster gain importance (native C++).
        top_cols: List[int] = []
        gain_bst = self.unified_booster_
        if gain_bst is None:
            gain_bst = self.linear_booster_
        if gain_bst is None and self.log_target_boosters_:
            gain_bst = self.log_target_boosters_[0][0]
        if gain_bst is None and self.link_target_boosters_:
            gain_bst = self.link_target_boosters_[0][0]
        if gain_bst is None and self.signed_magnitude_boosters_:
            gain_bst = self.signed_magnitude_boosters_[0][0]
        if gain_bst is not None and self._n_raw_features is not None and self._n_raw_features > 0:
            cat_set = {int(c) for c in cat_indices if int(c) >= 0}
            if PANDAS_INSTALLED and isinstance(X, pd_DataFrame):
                for j in range(min(self._n_raw_features, X.shape[1])):
                    if str(X.iloc[:, j].dtype) == "category":
                        cat_set.add(j)
            excl_arr = np.asarray(sorted(cat_set), dtype=np.int32)
            excl_ptr: Any = (
                excl_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if excl_arr.size > 0 else ctypes.c_void_p(0)
            )
            bst_handles = (ctypes.c_void_p * 1)(gain_bst._handle)
            out_cols = np.empty(12, dtype=np.int32)
            out_num_cols = ctypes.c_int32(0)
            _safe_call(
                _LIB.FLC_EnsembleSelectTopRawColsByGain(
                    bst_handles,
                    ctypes.c_int(1),
                    ctypes.c_int(int(self._n_raw_features)),
                    excl_ptr,
                    ctypes.c_int(int(excl_arr.size)),
                    ctypes.c_int(12),
                    out_cols.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    ctypes.byref(out_num_cols),
                )
            )
            top_cols = [int(c) for c in out_cols[: int(out_num_cols.value)]]

        # Compute z_l1 and L2 meta-feature matrix in one native C++ pass using the exact
        # CompositeBoosting::ComputeL2Row dot-then-intercept order.
        x_top = self._extract_l2_raw_cols(X, top_cols)
        l2_nthreads = int(base_params.get("num_threads", 0) or 0)
        fam_oof_c = np.ascontiguousarray(fam_oof, dtype=np.float64)
        w_surv_c = np.ascontiguousarray(w_surv, dtype=np.float64)
        n_oof_rows, n_surv_fam = int(fam_oof_c.shape[0]), int(fam_oof_c.shape[1])
        n_top_raw = int(x_top.shape[1])
        z_l1 = np.empty(n_oof_rows, dtype=np.float64)
        m_oof = np.empty((n_oof_rows, 5 + n_surv_fam + n_top_raw), dtype=np.float32)
        if n_oof_rows > 0:
            x_top_c = np.ascontiguousarray(x_top, dtype=np.float32) if n_top_raw > 0 else None
            _safe_call(
                _LIB.FLC_EnsembleBuildL2Matrix(
                    fam_oof_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ctypes.c_int64(n_oof_rows),
                    ctypes.c_int(n_surv_fam),
                    w_surv_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ctypes.c_double(float(res.intercept)),
                    ctypes.c_double(1.0),
                    ctypes.c_void_p(0),
                    x_top_c.ctypes.data_as(ctypes.c_void_p) if x_top_c is not None else ctypes.c_void_p(0),
                    ctypes.c_int(0),  # C_API_DTYPE_FLOAT32
                    ctypes.c_int(n_top_raw),
                    ctypes.c_void_p(0),
                    ctypes.c_int(n_top_raw),
                    ctypes.c_int(l2_nthreads),
                    m_oof.ctypes.data_as(ctypes.c_void_p),
                    ctypes.c_int(0),  # C_API_DTYPE_FLOAT32
                    z_l1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
            )
        l1_loss = _eval_oof_loss(z_l1, self.y_train_, task=self.task, space="raw", soft_labels=self._soft_labels)
        l1_init = z_l1 / sig_scale if sig_scale != 1.0 else z_l1

        n_rows = int(y_arr.shape[0])
        if self.task == "binary" and self.imbalance_applied_:
            n_pos_all = int(np.sum(y_arr > 0.5))
            n_min_all = min(n_pos_all, n_rows - n_pos_all)
            n_min_fold = max(1, int(round(n_min_all * (self.nfold_ - 1) / self.nfold_)))
            l2_mdl = max(10, min(50, int(n_min_fold * 0.15)))
        else:
            l2_mdl = max(50, n_rows // 200)
        l2_params: Dict[str, Any] = {
            "objective": "cross_entropy"
            if self._soft_labels
            else ("binary" if self.task == "binary" else "regression"),
            "boosting": "gbdt",
            "max_depth": 3,
            "num_leaves": 7,
            "learning_rate": 0.03,
            "lambda_l2": 25.0,
            "min_data_in_leaf": l2_mdl,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "boost_from_average": False,
            "device_type": _resolve_diverse_device_type(base_params.get("device_type", self.device_type)),
            "seed": self.seed + 7919,
            "verbose": -1,
        }
        if self.task == "binary" and self.imbalance_applied_:
            l2_params["min_sum_hessian_in_leaf"] = 1e-4
            l2_params["tail_bin_fraction"] = 0.2
        if self.task == "binary" and sig_scale != 1.0:
            l2_params["sigmoid"] = sig_scale
        for passthrough_key in ("cuda_plan", "num_threads", "deterministic"):
            if passthrough_key in base_params:
                l2_params[passthrough_key] = base_params[passthrough_key]

        l2_oof_delta = np.zeros(n_rows, dtype=np.float64)
        l2_boosters: List[Booster] = []
        for k in range(self.nfold_):
            if deadline is not None and time.perf_counter() >= deadline:
                self.time_limit_reached_ = True
                return
            tr_idx = np.flatnonzero(fold_ids != k)
            va = fold_ids == k
            # Early-stop on an inner ~15% holdout of tr_idx (group-aware when groups are provided,
            # stratified for binary) natively in C++ so outer fold va stays untouched.
            n_tr_k = int(tr_idx.size)
            y_tr_k = np.ascontiguousarray(y_arr[tr_idx], dtype=np.float64).ravel()
            g_tr_k64: Optional[np.ndarray] = None
            if groups is not None:
                tr_groups = groups[tr_idx]
                if np.issubdtype(tr_groups.dtype, np.integer) and tr_groups.dtype != np.uint64:
                    g_tr_k64 = np.ascontiguousarray(tr_groups, dtype=np.int64).ravel()
                else:
                    _, g_inv_k = np.unique(tr_groups, return_inverse=True)
                    g_tr_k64 = np.ascontiguousarray(g_inv_k, dtype=np.int64)
                g_tr_ptr: Any = g_tr_k64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
            else:
                g_tr_ptr = ctypes.c_void_p(0)
            es_mask_u8 = np.empty(n_tr_k, dtype=np.uint8)
            n_es_c = ctypes.c_int64(0)
            _safe_call(
                _LIB.FLC_BuildL2InnerEarlyStopSplit(
                    ctypes.c_int64(n_tr_k),
                    y_tr_k.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    g_tr_ptr,
                    ctypes.c_int(1 if (self.task == "binary" and not self._soft_labels) else 0),
                    ctypes.c_double(0.15),
                    ctypes.c_uint64(int(self.seed + 7919 + k * 97) & 0xFFFFFFFFFFFFFFFF),
                    es_mask_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    ctypes.byref(n_es_c),
                )
            )
            if int(n_es_c.value) <= 0 or int(n_es_c.value) >= n_tr_k:
                # Never split a single group (or < 2 rows) across L2 training and early stopping.
                return
            es_mask_b = es_mask_u8 != 0
            es_idx = tr_idx[es_mask_b]
            fit_idx = tr_idx[~es_mask_b]
            dtr = Dataset(
                m_oof[fit_idx], label=y_arr[fit_idx], init_score=l1_init[fit_idx], params=l2_params, free_raw_data=True
            )
            des = Dataset(
                m_oof[es_idx],
                label=y_arr[es_idx],
                init_score=l1_init[es_idx],
                reference=dtr,
                params=l2_params,
                free_raw_data=True,
            )
            fold_params = dict(l2_params)
            fold_params["seed"] = self.seed + 7919 + k * 97
            bst_k = _train_booster(
                fold_params,
                dtr,
                num_boost_round=150,
                valid_sets=[des],
                callbacks=[early_stopping(25, verbose=False)],
            )
            best_it = bst_k.best_iteration if bst_k.best_iteration > 0 else bst_k.current_iteration()
            l2_oof_delta[va] = np.asarray(
                bst_k.predict(m_oof[va], raw_score=True, num_iteration=best_it), dtype=np.float64
            )
            l2_boosters.append(bst_k)

        z_l2 = z_l1 + l2_oof_delta * sig_scale
        l2_loss = _eval_oof_loss(z_l2, self.y_train_, task=self.task, space="raw", soft_labels=self._soft_labels)
        if eval_oof_override is None:
            self.l2_eval_mode_ = "fast"
            self.l2_nested_l1_oof_ = None
            self.l2_nested_l2_oof_ = None
            self.l2_nested_l1_metric_ = None
            self.l2_nested_l2_metric_ = None
            self.l2_oof_metric_ = float(l2_loss)

        if not force_accept:
            rel_improve = (l1_loss - l2_loss) / max(abs(l1_loss), 1e-12)
            min_rel = 5e-4 if self.meta_learner == "auto" else 1e-4
            if not (np.isfinite(l2_loss) and l2_loss < l1_loss and rel_improve >= min_rel):
                return

        # Compile surviving L1 families: pure-tree families pack into ONE strided multi-output
        # native Booster; optional surviving linear_tree / log1p / RFF / TabM-mini members are
        # stored alongside it so hybrid L1 + L2 residual stacking works seamlessly on preset="max".
        rff_idx = getattr(self, "_rff_spec_idx_", None)
        nt_zoo_map = self._get_neural_zoo_map()
        na_blocks = int(getattr(self, "na_summary_blocks_", 0))

        def _attach_l2_pools(bst: Booster) -> None:
            if self.oblique_pool_ is not None or na_blocks > 0:
                bst.set_oblique_pool(
                    self.oblique_pool_,
                    num_raw_features=self._n_after_fp_features,
                    raw_col_indices=getattr(self, "_oblique_raw_col_indices", None),
                    zero_terms=(self.oblique_pool_ is not None and not self.selected_uses_oblique_),
                    na_summary_blocks=na_blocks,
                    na_raw_limit=int(self._n_raw_features or 0) if na_blocks > 0 else 0,
                )
            if self.feature_pool_ is not None:
                bst.set_feature_pool(self.feature_pool_)
            if self.cat_ctr_pool_ is not None:
                bst.set_cat_ctr_pool(self.cat_ctr_pool_)

        fam_merged_list: List[Booster] = []
        tree_positions: List[int] = []
        linear_entries: List[Tuple[int, Booster, Optional[Tuple[float, float]]]] = []
        log_entries: List[Tuple[int, List[Tuple[Booster, float, float, float]]]] = []
        link_l2_entries: List[Tuple[int, Booster, Optional[Tuple[float, float]]]] = []
        signed_l2_entries: List[Tuple[int, Booster]] = []
        rff_pos: Optional[int] = None
        neural_pos: Optional[int] = None
        neural_l2_entries: List[Tuple[int, List[NeuralTabularModel]]] = []
        total_l1_trees = 0

        for pos, idx in enumerate(surv):
            if rff_idx is not None and idx == rff_idx:
                rff_pos = pos
                continue
            if idx in nt_zoo_map:
                if neural_pos is None:
                    neural_pos = pos
                neural_l2_entries.append((pos, nt_zoo_map[idx]))
                continue
            if idx in self._signed_models_:
                signed_l2_entries.append((pos, self._signed_models_[idx]))
                total_l1_trees += int(self.family_stats_[idx]["effective_trees"])
                continue
            sp_i = self.specs_[idx]
            folds_b = self.family_boosters_[idx]
            if not folds_b:
                return
            if sp_i.target_transform == "log1p":
                raw_ltp = self._log_target_params[idx]
                rep_params: List[Tuple[float, float, float]] = (
                    list(raw_ltp) if (isinstance(raw_ltp, list) and len(raw_ltp) > 0) else [tuple(raw_ltp)]  # type: ignore[list-item]
                )
                n_rep_lt = len(rep_params)
                rep_b_list: List[Tuple[Booster, float, float, float]] = []
                if n_rep_lt > 1 and len(folds_b) % n_rep_lt == 0:
                    k_per_rep = len(folds_b) // n_rep_lt
                    for r_i, (smear_r, z_lo_r, z_hi_r) in enumerate(rep_params):
                        rb = folds_b[r_i * k_per_rep : (r_i + 1) * k_per_rep]
                        lm = merge_boosters(
                            rb,
                            weights=[1.0 / len(rb)] * len(rb),
                            use_best_iteration=True,
                            strided_members=False,
                            intercept=0.0,
                        )
                        _attach_l2_pools(lm)
                        total_l1_trees += lm.num_trees()
                        rep_b_list.append((lm, smear_r, z_lo_r, z_hi_r))
                else:
                    lm = merge_boosters(
                        folds_b,
                        weights=[1.0 / len(folds_b)] * len(folds_b),
                        use_best_iteration=True,
                        strided_members=False,
                        intercept=0.0,
                    )
                    _attach_l2_pools(lm)
                    total_l1_trees += lm.num_trees()
                    smear_g, z_lo, z_hi = rep_params[0]
                    rep_b_list.append((lm, smear_g, z_lo, z_hi))
                log_entries.append((pos, rep_b_list))
                continue
            if self._is_link_regression_family(idx):
                link_m = merge_boosters(
                    folds_b,
                    weights=[1.0 / len(folds_b)] * len(folds_b),
                    use_best_iteration=True,
                    strided_members=False,
                    intercept=0.0,
                )
                _attach_l2_pools(link_m)
                total_l1_trees += link_m.num_trees()
                link_clip = (
                    lin_clip_single
                    if (lin_clip_single is not None and _is_linear_spec(sp_i, self.base_params))
                    else None
                )
                link_l2_entries.append((pos, link_m, link_clip))
                continue
            # Only separate linear_tree families when regression clipping is active; unclipped binary
            # linear trees stay inside l1_strided_booster_ so single-booster export/compression works.
            if lin_clip_single is not None and _is_linear_spec(sp_i, self.base_params):
                lin_m = merge_boosters(
                    folds_b,
                    weights=[1.0 / len(folds_b)] * len(folds_b),
                    use_best_iteration=True,
                    strided_members=False,
                )
                _attach_l2_pools(lin_m)
                total_l1_trees += lin_m.num_trees()
                linear_entries.append((pos, lin_m, lin_clip_single))
                continue
            fam_b = merge_boosters(
                folds_b,
                weights=[1.0 / len(folds_b)] * len(folds_b),
                use_best_iteration=True,
                strided_members=False,
            )
            fam_merged_list.append(fam_b)
            tree_positions.append(pos)

        l1_strided: Optional[Booster] = None
        if fam_merged_list:
            l1_strided = merge_boosters(
                fam_merged_list,
                weights=[1.0] * len(fam_merged_list),
                use_best_iteration=False,
                strided_members=True,
            )
            _attach_l2_pools(l1_strided)
            total_l1_trees += l1_strided.num_trees()

        l2_merged = merge_boosters(
            l2_boosters,
            weights=[1.0 / len(l2_boosters)] * len(l2_boosters),
            use_best_iteration=True,
            strided_members=False,
        )
        is_hybrid_l2 = bool(
            linear_entries
            or log_entries
            or link_l2_entries
            or rff_pos is not None
            or neural_l2_entries
            or signed_l2_entries
        )
        self.l1_strided_booster_ = l1_strided
        self.l2_booster_ = l2_merged
        self._l2_surviving_indices = surv
        self._l2_top_col_indices = top_cols
        self._l2_surviving_weights = w_surv
        self._l2_intercept = float(res.intercept)
        self._l2_is_hybrid_ = is_hybrid_l2
        self._l2_tree_positions = tree_positions
        self._l2_linear_entries = linear_entries
        self._l2_log_entries = log_entries
        self._l2_link_entries = link_l2_entries
        self._l2_signed_entries = signed_l2_entries
        self._l2_rff_pos = rff_pos
        self._l2_neural_pos = neural_pos
        self._l2_neural_entries = neural_l2_entries
        self.l2_applied_ = True
        self.selected_trees_ = int(total_l1_trees + l2_merged.num_trees())

        if self.task == "binary" and not self._soft_labels and self.y_train_.size > 0:
            z_for_thresh = eval_oof_override if eval_oof_override is not None else z_l2
            oof_probs_l2 = _stable_sigmoid(z_for_thresh)
            stats = optimize_binary_threshold(
                oof_probs_l2, self.y_train_, metric=self.threshold_metric, beta=self.threshold_beta
            )
            self.optimal_threshold_ = float(stats["threshold"])
            self.threshold_stats_ = dict(stats)

    def _get_neural_zoo_map(self) -> Dict[int, List[NeuralTabularModel]]:
        """Map each neural zoo spec index to its fitted repeated-CV NeuralTabularModel list."""
        spec_idxs = list(getattr(self, "_neural_spec_indices_", ()))
        zoo_models = list(getattr(self, "neural_zoo_models_", ()))
        if spec_idxs and len(spec_idxs) == len(zoo_models):
            return {int(si): list(ms) for si, ms in zip(spec_idxs, zoo_models, strict=True) if ms}
        nt_idx = getattr(self, "_neural_spec_idx_", None)
        nt_m = getattr(self, "neural_model_", None)
        if nt_idx is not None and nt_m is not None:
            return {int(nt_idx): list(getattr(self, "neural_models_", None) or [nt_m])}
        return {}

    def _get_selected_neural_entries(self) -> List[Tuple[List[NeuralTabularModel], float]]:
        """Return surviving ``(models, weight)`` pairs across the TabM-mini zoo (legacy-pickle safe)."""
        entries = [(list(ms), float(w)) for ms, w in getattr(self, "_neural_selected_entries_", ()) if ms and w != 0.0]
        if entries:
            return entries
        nt_m = getattr(self, "neural_model_", None)
        nt_w = float(getattr(self, "neural_weight_", 0.0))
        if nt_m is not None and nt_w != 0.0:
            return [(list(getattr(self, "neural_models_", None) or [nt_m]), nt_w)]
        return []

    def _finalize_selected_neural_entries(self, entries: List[Tuple[int, List[NeuralTabularModel], float]]) -> None:
        self._neural_selected_entries_ = [(ms, w) for _, ms, w in entries]
        self.neural_weight_ = float(sum(w for _, _, w in entries))
        if entries:
            best_idx, best_ms, _ = max(entries, key=lambda triple: abs(triple[2]))
            self._neural_spec_idx_ = int(best_idx)
            self.neural_models_ = list(best_ms)
            self.neural_model_ = best_ms[0]

    def _is_link_regression_family(self, idx: int) -> bool:
        """Return True if regression family ``idx`` uses a non-identity objective link (e.g. poisson/gamma/tweedie/reg_sqrt)."""
        if self.task != "regression":
            return False
        if idx < 0 or idx >= len(self.specs_) or idx >= len(self.family_boosters_):
            return False
        if self.specs_[idx].target_transform is not None:
            return False
        fold_bsts = self.family_boosters_[idx]
        if not fold_bsts:
            return False
        return fold_bsts[0]._has_output_transform()

    def _regression_selection_oof(self) -> np.ndarray:
        """Return response-scale OOF matrix for regression selection (zero-copy when all families are identity-link)."""
        assert self.oof_raw_ is not None
        if self.task != "regression" or self.oof_raw_.ndim != 2:
            return self.oof_raw_
        link_indices = [idx for idx in range(self.oof_raw_.shape[1]) if self._is_link_regression_family(idx)]
        if not link_indices:
            return self.oof_raw_
        oof_resp = np.array(self.oof_raw_, dtype=np.float64, copy=True)
        for idx in link_indices:
            oof_resp[:, idx] = self.family_boosters_[idx][0]._convert_output_scores(oof_resp[:, idx])
        return oof_resp

    def _has_only_forests(self) -> bool:
        """Whether every candidate is a multiclass random forest, whose raw outputs are class shares.

        Only then can a selection predict the normalized shares. With other candidates it always uses the softmax, also
        if it keeps only forests.
        """
        if getattr(self, "_candidates_only_forests_", None) is False:
            return False
        # RFF and neural candidates have no boosters
        n_forests = sum(boosters[0]._outputs_class_shares() for boosters in self.family_boosters_ if boosters)
        return 0 < n_forests == len(self.specs_)

    def select(
        self,
        method: str = "nn_ridge",
        *,
        alphas: Optional[Sequence[float]] = None,
        top_k: int = 5,
        caruana_steps: int = 50,
    ) -> SelectionResult:
        """Select weights with ``method`` on the cached OOF matrix and recompile pruned Booster(s)."""
        if self.oof_raw_ is None or self.y_train_ is None:
            raise FalcataError("DiverseEnsemble must be fitted before calling select().")
        if self._soft_labels:
            _check_soft_label_selector(method)
        if method.startswith("pearson_") and self.task != "regression":
            raise ValueError(f"method={method!r} is only valid for regression")
        sig_scale = float(self.base_params.get("sigmoid", 1.0)) if self.task == "binary" else 1.0
        fitted_state = dict(self.__dict__)

        self.compressed_model_ = None
        self._compression_spec = None
        self._compression_cleared_by_select_ = True
        self.unified_booster_ = None
        self.linear_booster_ = None
        self._linear_clip_bounds_: Optional[Tuple[float, float]] = None
        self.selected_uses_oblique_ = False
        self.raw_booster_ = None
        self.oblique_booster_ = None
        self.raw_prob_boosters_ = []
        self.oblique_prob_boosters_ = []
        self.l2_applied_ = False
        self.l2_eval_mode_ = None
        self.l2_oof_metric_ = None
        self.l2_nested_l1_oof_ = None
        self.l2_nested_l2_oof_ = None
        self.l2_nested_l1_metric_ = None
        self.l2_nested_l2_metric_ = None
        self.l2_booster_ = None
        self.optimal_threshold_ = 0.5
        self.threshold_stats_ = None
        self.l1_strided_booster_ = None
        self._l2_surviving_indices = []
        self._l2_top_col_indices = []
        self._l2_surviving_weights = None
        self._l2_intercept = 0.0
        self._l2_is_hybrid_ = False
        self._l2_tree_positions = []
        self._l2_linear_entries = []
        self._l2_log_entries = []
        self._l2_link_entries = []
        self._l2_signed_entries = []
        self._l2_rff_pos = None
        self._l2_neural_pos = None
        self._l2_neural_entries = []
        self.class_intercepts_ = None
        self.log_target_boosters_ = []
        self._log_target_only_intercept = 0.0
        self.link_target_boosters_ = []
        self._link_target_only_intercept = 0.0
        self._is_intercept_only_link_ = False
        self.signed_magnitude_boosters_ = []
        self._signed_only_intercept_ = 0.0
        self.rff_weight_ = 0.0
        self._rff_only_intercept_ = 0.0
        self.neural_weight_ = 0.0
        self._neural_selected_entries_ = []
        self._neural_only_intercept_ = 0.0
        self.multiclass_temperature_ = 1.0
        self.multiclass_temperature_applied_ = False
        self.multiclass_output_ = None
        self._hybrid_booster_ = None
        selected_trees = 0

        if self.task == "multiclass":
            if method not in ("nn_logistic", "nn_logistic_simplex"):
                raise ValueError(
                    f"Multiclass DiverseEnsemble supports selector='nn_logistic' or 'nn_logistic_simplex', got {method!r}"
                )
            t0 = time.perf_counter()
            alpha_grid = tuple(alphas) if alphas is not None else (0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
            use_mc_temp = self.multiclass_temperature is not False
            mc_min_rel = 0.0 if self.multiclass_temperature is True else 1e-4
            w_mc, cb_mc, best_alpha_mc, cv_loss_mc, mc_temp, mc_temp_applied, class_shares = (
                _select_multiclass_weights_or_shares(
                    self.oof_raw_,
                    self.y_train_,
                    simplex=(method == "nn_logistic_simplex"),
                    alphas=alpha_grid,
                    fold_ids=self.fold_ids_,
                    fit_intercept=True,
                    calibrate_temperature=use_mc_temp,
                    min_rel_improve=mc_min_rel,
                    forest_shares=self._has_only_forests(),
                )
            )
            self.multiclass_output_ = "class_shares" if class_shares else "softmax"
            self.multiclass_temperature_ = float(mc_temp)
            self.multiclass_temperature_applied_ = bool(mc_temp_applied)
            dt_sel = float(time.perf_counter() - t0)
            res = SelectionResult(
                method=method,
                weights=w_mc,
                intercept=0.0,
                alpha=best_alpha_mc,
                oof_metric=cv_loss_mc,
                prediction_space="raw",
                n_selected=int(np.sum(w_mc > 0.0)),
                fit_time_s=dt_sel,
            )
            self.selection_ = res
            self.class_intercepts_ = cb_mc

            t_comp = time.perf_counter()
            sel_bsts: List[Booster] = []
            sel_ws: List[float] = []
            any_oblique = False
            mc_rff_idx = getattr(self, "_rff_spec_idx_", None)
            mc_nt_map = self._get_neural_zoo_map()
            mc_nt_entries: List[Tuple[int, List[NeuralTabularModel], float]] = []
            for idx, sp in enumerate(self.specs_):
                w_fam = float(w_mc[idx])
                if mc_rff_idx is not None and idx == mc_rff_idx:
                    self.rff_weight_ = w_fam
                    continue
                if idx in mc_nt_map:
                    if w_fam != 0.0:
                        mc_nt_entries.append((idx, mc_nt_map[idx], w_fam))
                    continue
                if w_fam <= 0.0:
                    continue
                fold_bsts = self.family_boosters_[idx]
                if not fold_bsts:
                    continue
                w_each = w_fam / float(len(fold_bsts))
                for b in fold_bsts:
                    sel_bsts.append(b)
                    sel_ws.append(w_each)
                if sp.oblique:
                    any_oblique = True
            self._finalize_selected_neural_entries(mc_nt_entries)
            if not sel_bsts:
                tmpl_mc = next((fb[0] for fb in self.family_boosters_ if fb), None)
                if tmpl_mc is not None:
                    sel_bsts = [tmpl_mc]
                    sel_ws = [0.0]
            self.selected_uses_oblique_ = any_oblique and self.oblique_pool_ is not None
            if sel_bsts:
                self.unified_booster_ = merge_boosters(
                    sel_bsts,
                    weights=sel_ws,
                    use_best_iteration=True,
                    strided_members=False,
                    class_intercepts=cb_mc,
                    # When the selector chose softmax (all non-class_shares multiclass ensembles),
                    # emit objective=multiclass so multiclassova and mixed forest/OVA blends predict
                    # the exact softmax formula scored during selection.
                    softmax_output=not class_shares,
                )
                selected_trees += self.unified_booster_.num_trees()
                na_blocks = int(getattr(self, "na_summary_blocks_", 0))
                if self.oblique_pool_ is not None or na_blocks > 0:
                    self.unified_booster_.set_oblique_pool(
                        self.oblique_pool_,
                        num_raw_features=self._n_after_fp_features,
                        raw_col_indices=getattr(self, "_oblique_raw_col_indices", None),
                        zero_terms=(self.oblique_pool_ is not None and not self.selected_uses_oblique_),
                        na_summary_blocks=na_blocks,
                        na_raw_limit=int(self._n_raw_features or 0) if na_blocks > 0 else 0,
                    )
                if self.feature_pool_ is not None:
                    self.unified_booster_.set_feature_pool(self.feature_pool_)
                if self.cat_ctr_pool_ is not None:
                    self.unified_booster_.set_cat_ctr_pool(self.cat_ctr_pool_)
                if self.selected_uses_oblique_:
                    self.oblique_booster_ = self.unified_booster_
                else:
                    self.raw_booster_ = self.unified_booster_
            self._hybrid_booster_ = self._build_hybrid_booster()
            self.selected_trees_ = int(selected_trees)
            self.timings_["compile_s"] = float(time.perf_counter() - t_comp)
            return res

        has_linear_spec = any(_is_linear_spec(sp, self.base_params) for sp in self.specs_)
        has_mixed_linear = has_linear_spec and any(not _is_linear_spec(sp, self.base_params) for sp in self.specs_)
        has_log_target = any(sp.target_transform == "log1p" for sp in self.specs_)
        has_link_spec = (self.task == "regression") and any(
            self._is_link_regression_family(i) for i in range(len(self.specs_))
        )
        rff_idx = getattr(self, "_rff_spec_idx_", None)
        has_rff_candidate = self.rff_model_ is not None and rff_idx is not None
        nt_zoo_map = self._get_neural_zoo_map()
        has_neural_candidate = bool(nt_zoo_map)
        # On regression, always split-merge when any linear_tree spec or non-identity link family exists
        # so linear-only selections receive the regression clip envelope and link families blend in response space.
        needs_split_merge = (
            has_mixed_linear
            or has_log_target
            or has_link_spec
            or (self.task == "regression" and has_linear_spec)
            or has_rff_candidate
            or has_neural_candidate
            or bool(self._signed_models_)
        )

        # Single-launch native C++ selection + binary threshold optimization + pruned Booster merge
        # (covers all 17 scalar/binary selectors including rank_mean, plus C++ response-scale conversion
        # for regression families with non-identity objective links).
        t0 = time.perf_counter()
        flat_bsts: Optional[List[Booster]] = None
        flat_fids: Optional[List[int]] = None
        merge_in_native = not needs_split_merge and method != "rank_mean"
        if merge_in_native:
            flat_bsts = []
            flat_fids = []
            for fam_idx, fold_bsts in enumerate(self.family_boosters_):
                for b in fold_bsts:
                    flat_bsts.append(b)
                    flat_fids.append(fam_idx)
        elif has_link_spec:
            # Pass one representative Booster per tree family so C++ FLC_EnsembleSelectAndMergeEx
            # converts non-identity link columns natively on response scale before selection.
            flat_bsts = []
            flat_fids = []
            for fam_idx, fold_bsts in enumerate(self.family_boosters_):
                if fold_bsts:
                    flat_bsts.append(fold_bsts[0])
                    flat_fids.append(fam_idx)
        try:
            native = select_and_merge_ensemble(
                self.oof_raw_,
                self.y_train_,
                task=self.task,
                method=method,
                sigmoid=sig_scale,
                fold_ids=self.fold_ids_,
                alphas=alphas,
                top_k=top_k,
                caruana_steps=caruana_steps,
                fit_intercept=True,
                threshold_metric=(
                    self.threshold_metric
                    if (
                        self.task == "binary"
                        and not self._soft_labels
                        and self.y_train_.size > 0
                        and method != "rank_mean"
                    )
                    else None
                ),
                threshold_beta=self.threshold_beta,
                member_boosters=flat_bsts,
                member_family_ids=flat_fids,
                use_best_iteration=True,
                merge=merge_in_native,
                soft_labels=self._soft_labels,
            )
        except Exception:
            self.__dict__ = fitted_state  # keep predicting with the previous selection
            raise
        dt_all = float(time.perf_counter() - t0)
        res = SelectionResult(
            method=method,
            weights=native["weights"],
            intercept=native["intercept"],
            alpha=native["alpha"],
            oof_metric=native["oof_metric"],
            prediction_space=native["prediction_space"],
            n_selected=int(np.sum(native["weights"] > 0.0)),
            fit_time_s=dt_all,
        )
        self.selection_ = res
        if native["threshold_stats"] is not None:
            self.optimal_threshold_ = float(native["threshold_stats"]["threshold"])
            self.threshold_stats_ = dict(native["threshold_stats"])

        def _attach_pools(bst: Booster) -> None:
            na_blocks = int(getattr(self, "na_summary_blocks_", 0))
            if self.oblique_pool_ is not None or na_blocks > 0:
                bst.set_oblique_pool(
                    self.oblique_pool_,
                    num_raw_features=self._n_after_fp_features,
                    raw_col_indices=getattr(self, "_oblique_raw_col_indices", None),
                    zero_terms=(self.oblique_pool_ is not None and not self.selected_uses_oblique_),
                    na_summary_blocks=na_blocks,
                    na_raw_limit=int(self._n_raw_features or 0) if na_blocks > 0 else 0,
                )
            if self.feature_pool_ is not None:
                bst.set_feature_pool(self.feature_pool_)
            if self.cat_ctr_pool_ is not None:
                bst.set_cat_ctr_pool(self.cat_ctr_pool_)

        t_comp = time.perf_counter()
        if res.prediction_space == "raw":
            any_oblique = any(sp.oblique and float(res.weights[idx]) != 0.0 for idx, sp in enumerate(self.specs_))
            self.selected_uses_oblique_ = any_oblique and self.oblique_pool_ is not None
            if not needs_split_merge:
                self.unified_booster_ = native["merged_booster"]
                if self.unified_booster_ is not None:
                    selected_trees += self.unified_booster_.num_trees()
                    _attach_pools(self.unified_booster_)
            else:
                folded_b = (
                    float(res.intercept) / sig_scale
                    if (self.task == "binary" and sig_scale != 1.0)
                    else float(res.intercept)
                )
                nl_bsts: List[Booster] = []
                nl_ws: List[float] = []
                lin_bsts: List[Booster] = []
                lin_ws: List[float] = []
                log_entries: List[Tuple[Booster, float, float, float, float]] = []
                link_entries: List[Tuple[Booster, float, Optional[Tuple[float, float]]]] = []
                link_lin_clip_single: Optional[Tuple[float, float]] = None
                if has_link_spec and self.y_train_ is not None and self.y_train_.size > 0:
                    y_fin_l = self.y_train_[np.isfinite(self.y_train_)]
                    if y_fin_l.size > 0:
                        y_lo_l = float(np.min(y_fin_l))
                        y_hi_l = float(np.max(y_fin_l))
                        y_span_l = y_hi_l - y_lo_l
                        if y_span_l > 0.0:
                            link_lin_clip_single = (y_lo_l - 0.5 * y_span_l, y_hi_l + 0.5 * y_span_l)
                raw_nt_entries: List[Tuple[int, List[NeuralTabularModel], float]] = []
                for idx, sp in enumerate(self.specs_):
                    wf = float(res.weights[idx])
                    if has_rff_candidate and idx == rff_idx:
                        if wf != 0.0:
                            self.rff_weight_ = (wf / sig_scale) if (self.task == "binary" and sig_scale != 1.0) else wf
                        continue
                    if idx in nt_zoo_map:
                        if wf != 0.0:
                            w_nt = (wf / sig_scale) if (self.task == "binary" and sig_scale != 1.0) else wf
                            raw_nt_entries.append((idx, nt_zoo_map[idx], w_nt))
                        continue
                    if idx in self._signed_models_:
                        if wf != 0.0:
                            self.signed_magnitude_boosters_.append((self._signed_models_[idx], wf))
                            selected_trees += int(self.family_stats_[idx]["effective_trees"])
                        continue
                    if wf == 0.0 or not self.family_boosters_[idx]:
                        continue
                    if sp.target_transform == "log1p":
                        fold_bsts = self.family_boosters_[idx]
                        raw_ltp = self._log_target_params[idx]
                        # Support both per-repeat list of (smear, z_lo, z_hi) and legacy single 3-tuple.
                        rep_params: List[Tuple[float, float, float]] = (
                            list(raw_ltp) if (isinstance(raw_ltp, list) and len(raw_ltp) > 0) else [tuple(raw_ltp)]  # type: ignore[list-item]
                        )
                        n_rep_lt = len(rep_params)
                        if n_rep_lt > 1 and len(fold_bsts) % n_rep_lt == 0:
                            k_per_rep = len(fold_bsts) // n_rep_lt
                            w_rep = wf / float(n_rep_lt)
                            for r_i, (smear_r, z_lo_r, z_hi_r) in enumerate(rep_params):
                                rep_bsts = fold_bsts[r_i * k_per_rep : (r_i + 1) * k_per_rep]
                                log_merged = merge_boosters(
                                    rep_bsts,
                                    weights=[1.0 / len(rep_bsts)] * len(rep_bsts),
                                    use_best_iteration=True,
                                    strided_members=False,
                                    intercept=0.0,
                                )
                                _attach_pools(log_merged)
                                selected_trees += log_merged.num_trees()
                                log_entries.append((log_merged, w_rep, smear_r, z_lo_r, z_hi_r))
                        else:
                            log_merged = merge_boosters(
                                fold_bsts,
                                weights=[1.0 / len(fold_bsts)] * len(fold_bsts),
                                use_best_iteration=True,
                                strided_members=False,
                                intercept=0.0,
                            )
                            _attach_pools(log_merged)
                            selected_trees += log_merged.num_trees()
                            smear_g, z_lo, z_hi = rep_params[0]
                            log_entries.append((log_merged, wf, smear_g, z_lo, z_hi))
                        continue
                    if has_link_spec and self._is_link_regression_family(idx):
                        fold_bsts = self.family_boosters_[idx]
                        link_merged = merge_boosters(
                            fold_bsts,
                            weights=[1.0 / len(fold_bsts)] * len(fold_bsts),
                            use_best_iteration=True,
                            strided_members=False,
                            intercept=0.0,
                        )
                        _attach_pools(link_merged)
                        selected_trees += link_merged.num_trees()
                        clip_k = link_lin_clip_single if _is_linear_spec(sp, self.base_params) else None
                        link_entries.append((link_merged, wf, clip_k))
                        continue
                    is_lin_sp = _is_linear_spec(sp, self.base_params)
                    per_f = wf / len(self.family_boosters_[idx])
                    if is_lin_sp:
                        for b in self.family_boosters_[idx]:
                            lin_bsts.append(b)
                            lin_ws.append(per_f)
                    else:
                        for b in self.family_boosters_[idx]:
                            nl_bsts.append(b)
                            nl_ws.append(per_f)
                self._finalize_selected_neural_entries(raw_nt_entries)
                self.log_target_boosters_ = log_entries
                self.link_target_boosters_ = link_entries
                self._linear_clip_bounds_ = None

                def _compute_lin_clip(w_sum: float, bias: float) -> Optional[Tuple[float, float]]:
                    if self.task != "regression" or w_sum <= 0.0 or self.y_train_ is None or self.y_train_.size == 0:
                        return None
                    y_fin = self.y_train_[np.isfinite(self.y_train_)]
                    if y_fin.size == 0:
                        return None
                    y_lo = float(np.min(y_fin))
                    y_hi = float(np.max(y_fin))
                    y_span = y_hi - y_lo
                    if y_span <= 0.0:
                        return None
                    return (w_sum * (y_lo - 0.5 * y_span) + bias, w_sum * (y_hi + 0.5 * y_span) + bias)

                lin_weight_sum = float(sum(lin_ws))
                if nl_bsts:
                    self.unified_booster_ = merge_boosters(
                        nl_bsts, weights=nl_ws, use_best_iteration=True, strided_members=False, intercept=folded_b
                    )
                    _attach_pools(self.unified_booster_)
                    selected_trees += self.unified_booster_.num_trees()
                    if lin_bsts:
                        self.linear_booster_ = merge_boosters(
                            lin_bsts, weights=lin_ws, use_best_iteration=True, strided_members=False, intercept=0.0
                        )
                        _attach_pools(self.linear_booster_)
                        self._linear_clip_bounds_ = _compute_lin_clip(lin_weight_sum, 0.0)
                        selected_trees += self.linear_booster_.num_trees()
                elif lin_bsts:
                    if log_entries or link_entries or self.task == "regression":
                        # Keep linear trees in linear_booster_ on regression or alongside log1p/link
                        # so the regression clip envelope and hybrid compress() path always apply.
                        self.linear_booster_ = merge_boosters(
                            lin_bsts,
                            weights=lin_ws,
                            use_best_iteration=True,
                            strided_members=False,
                            intercept=folded_b,
                        )
                        _attach_pools(self.linear_booster_)
                        self._linear_clip_bounds_ = _compute_lin_clip(lin_weight_sum, folded_b)
                        selected_trees += self.linear_booster_.num_trees()
                    else:
                        self.unified_booster_ = merge_boosters(
                            lin_bsts,
                            weights=lin_ws,
                            use_best_iteration=True,
                            strided_members=False,
                            intercept=folded_b,
                        )
                        _attach_pools(self.unified_booster_)
                        selected_trees += self.unified_booster_.num_trees()
                elif log_entries:
                    self._log_target_only_intercept = folded_b
                elif link_entries:
                    if (
                        len(link_entries) == 1
                        and link_entries[0][1] == 1.0
                        and link_entries[0][2] is None
                        and folded_b == 0.0
                        and self.rff_weight_ == 0.0
                        and self.neural_weight_ == 0.0
                        and not self.signed_magnitude_boosters_
                    ):
                        # Exact single-family non-linear link Booster (e.g. selector='best'):
                        # keep single-Booster fast path.
                        self.unified_booster_ = link_entries[0][0]
                        self.link_target_boosters_ = []
                    else:
                        self._link_target_only_intercept = folded_b
                elif self.rff_weight_ != 0.0:
                    self._rff_only_intercept_ = folded_b
                elif self.neural_weight_ != 0.0:
                    self._neural_only_intercept_ = folded_b
                elif self.signed_magnitude_boosters_:
                    self._signed_only_intercept_ = folded_b
                else:
                    # Intercept-only constant Booster (e.g., constant labels with split-merge families).
                    tmpl_bst = next(
                        (
                            fb[0]
                            for i_fb, fb in enumerate(self.family_boosters_)
                            if fb and not (has_link_spec and self._is_link_regression_family(i_fb))
                        ),
                        None,
                    )
                    if tmpl_bst is not None:
                        self.unified_booster_ = merge_boosters(
                            [tmpl_bst],
                            weights=[0.0],
                            use_best_iteration=False,
                            strided_members=False,
                            intercept=folded_b,
                        )
                        _attach_pools(self.unified_booster_)
                        selected_trees += self.unified_booster_.num_trees()
                    elif has_link_spec:
                        # Never fold a response-scale constant intercept into a non-identity link Booster.
                        self._link_target_only_intercept = folded_b
                        self._is_intercept_only_link_ = True
                    elif self._signed_models_:
                        # Only signed members exist: keep one at weight 0 for its feature schema.
                        tmpl = next(iter(self._signed_models_.values()))
                        constant = Booster._add_signed_magnitude_terms(None, [(tmpl, 0.0)], 0.0, None)
                        self.signed_magnitude_boosters_ = [(constant, 0.0)]
                        self._signed_only_intercept_ = folded_b
            if self.selected_uses_oblique_:
                self.oblique_booster_ = self.unified_booster_
            else:
                self.raw_booster_ = self.unified_booster_
            self._hybrid_booster_ = self._build_hybrid_booster()
            self.selected_trees_ = int(selected_trees)
            self.timings_["compile_s"] = float(time.perf_counter() - t_comp)
            return res

        # Probability or rank space: merge each surviving family's K folds into 1 family Booster.
        any_oblique = False
        nonraw_nt_entries: List[Tuple[int, List[NeuralTabularModel], float]] = []
        for idx, sp in enumerate(self.specs_):
            w = float(res.weights[idx])
            if has_rff_candidate and idx == rff_idx:
                self.rff_weight_ = w
                continue
            if idx in nt_zoo_map:
                if w != 0.0:
                    nonraw_nt_entries.append((idx, nt_zoo_map[idx], w))
                continue
            if idx in self._signed_models_:
                if w != 0.0:
                    self.signed_magnitude_boosters_.append((self._signed_models_[idx], w))
                    selected_trees += int(self.family_stats_[idx]["effective_trees"])
                continue
            if w == 0.0 or not self.family_boosters_[idx]:
                continue
            fam_merged = merge_boosters(
                self.family_boosters_[idx],
                weights=[1.0 / len(self.family_boosters_[idx])] * len(self.family_boosters_[idx]),
                use_best_iteration=True,
                strided_members=False,
            )
            selected_trees += fam_merged.num_trees()
            if sp.oblique:
                any_oblique = True
                self.oblique_prob_boosters_.append((fam_merged, w))
            else:
                self.raw_prob_boosters_.append((fam_merged, w))
        self._finalize_selected_neural_entries(nonraw_nt_entries)
        self.selected_uses_oblique_ = any_oblique and self.oblique_pool_ is not None
        self.selected_trees_ = int(selected_trees)
        self.timings_["compile_s"] = float(time.perf_counter() - t_comp)
        return res

    def optimize_threshold(self, metric: str = "f1", *, beta: float = 1.0) -> Dict[str, float]:
        """Optimize the binary classification decision threshold natively on calibrated OOF predictions."""
        if self.task != "binary":
            raise ValueError("optimize_threshold() is only valid for task='binary'")
        if self._soft_labels:
            raise ValueError(
                "optimize_threshold() needs hard 0/1 labels, not soft labels; call "
                "falcata.optimize_binary_threshold(probabilities, hard_labels) on labelled data instead."
            )
        if self.selection_ is None or self.oof_raw_ is None or self.y_train_ is None:
            raise FalcataError("DiverseEnsemble must be fitted before calling optimize_threshold().")
        sig_scale = float(self.base_params.get("sigmoid", 1.0))
        oof_scaled = self.oof_raw_ * sig_scale if sig_scale != 1.0 else self.oof_raw_
        res = self.selection_
        if res.prediction_space == "rank":
            raise ValueError(
                "optimize_threshold() is not supported for rank-space selections ('rank_mean') because "
                "batch-normalized ranks are not on the same probability scale as predict(raw_score=False)."
            )
        if res.prediction_space == "prob":
            oof_probs = np.clip(_stable_sigmoid(oof_scaled) @ res.weights + res.intercept, 1e-15, 1.0 - 1e-15)
        elif getattr(self, "l2_applied_", False) and getattr(self, "l2_nested_l2_oof_", None) is not None:
            assert self.l2_nested_l2_oof_ is not None
            oof_probs = _stable_sigmoid(self.l2_nested_l2_oof_)
        else:
            oof_probs = _stable_sigmoid(oof_scaled @ res.weights + res.intercept)
        stats = optimize_binary_threshold(oof_probs, self.y_train_, metric=metric, beta=beta)
        self.optimal_threshold_ = float(stats["threshold"])
        self.threshold_stats_ = dict(stats)
        return stats

    def predict_proba(self, X: Any, **kwargs: Any) -> np.ndarray:
        """Predict class probabilities (``(N, 2)`` for binary, ``(N, C)`` for multiclass)."""
        if self.task == "multiclass":
            return self.predict(X, raw_score=False, **kwargs)
        if self.task == "binary":
            p = self.predict(X, raw_score=False, **kwargs).ravel()
            return np.column_stack([1.0 - p, p])
        raise ValueError("predict_proba() is only valid for task='binary' or task='multiclass'")

    def predict_classes(self, X: Any, *, threshold: Optional[float] = None, **kwargs: Any) -> np.ndarray:
        """Predict class labels (binary thresholded ``{0, 1}`` or multiclass argmax ``0..C-1``)."""
        if self.task == "multiclass":
            return np.argmax(self.predict(X, raw_score=False, **kwargs), axis=1).astype(np.int32)
        if self.task != "binary":
            raise ValueError("predict_classes() is only valid for task='binary' or task='multiclass'")
        probs = self.predict(X, raw_score=False, **kwargs)
        thr = float(self.optimal_threshold_ if threshold is None else threshold)
        return (probs >= thr).astype(np.int32)

    def _validate_raw_input_width(self, X: Any) -> None:
        expected = getattr(self, "_n_raw_features", None)
        if expected is None:
            return
        if hasattr(X, "shape") and len(X.shape) == 2:
            got = int(X.shape[1])
            if got != expected:
                raise ValueError(
                    f"The number of features in data ({got}) is not the same as it was in training data ({expected})."
                )

    def _build_hybrid_booster(self) -> Optional[Booster]:  # noqa: PLR0911
        """Compile selected raw-space hybrid members (log1p, RFF, TabM neural, clipped linear) into one native C++ CompositeBoosting Booster."""
        if self.selection_ is None or self.selection_.prediction_space != "raw":
            return None
        if getattr(self, "l2_applied_", False):
            return None
        if getattr(self, "link_target_boosters_", ()) or getattr(self, "_is_intercept_only_link_", False):
            return None
        unified = getattr(self, "unified_booster_", None)
        lin_bst = getattr(self, "linear_booster_", None)
        log_bsts = list(getattr(self, "log_target_boosters_", ()))
        rff_m = getattr(self, "rff_model_", None)
        rff_w = float(getattr(self, "rff_weight_", 0.0))
        has_rff = rff_m is not None and rff_w != 0.0
        nt_entries = self._get_selected_neural_entries()
        has_nt = bool(nt_entries)
        signed_bsts = self.signed_magnitude_boosters_
        if not log_bsts and not has_rff and not has_nt and not signed_bsts:
            return None

        n_raw = getattr(self, "_n_raw_features", None)
        if n_raw is None:
            if unified is not None:
                n_raw = int(unified.num_feature())
            elif lin_bst is not None:
                n_raw = int(lin_bst.num_feature())
            elif log_bsts:
                n_raw = int(log_bsts[0][0].num_feature())
            elif signed_bsts:
                n_raw = int(signed_bsts[0][0].num_feature())
            else:
                return None

        rff_pos: Optional[List[int]] = None
        if has_rff:
            pos_raw = getattr(self, "_rff_num_positions", None)
            if pos_raw is not None:
                rff_pos = [int(i) for i in pos_raw]
            else:
                rff_cols = getattr(self, "_rff_num_cols", None)
                if rff_cols is not None and all(isinstance(c, (int, np.integer)) for c in rff_cols):
                    rff_pos = [int(c) for c in rff_cols]
                else:
                    return None

        neural_terms: List[Tuple[NeuralTabularModel, float, List[int], List[int]]] = []
        neural_group_ids: List[int] = []
        if has_nt:
            num_pos_raw = getattr(self, "_neural_num_positions", None)
            cat_pos_raw = getattr(self, "_neural_cat_positions", None)
            if num_pos_raw is not None:
                nt_num_pos = [int(i) for i in num_pos_raw]
            else:
                nt_num_cols = getattr(self, "_neural_num_cols", ())
                if not nt_num_cols:
                    nt_num_pos = []
                elif all(isinstance(c, (int, np.integer)) for c in nt_num_cols):
                    nt_num_pos = [int(c) for c in nt_num_cols]
                else:
                    return None
            if cat_pos_raw is not None:
                nt_cat_pos = [int(i) for i in cat_pos_raw]
            else:
                nt_cat_cols = getattr(self, "_neural_cat_cols", ())
                if not nt_cat_cols:
                    nt_cat_pos = []
                elif all(isinstance(c, (int, np.integer)) for c in nt_cat_cols):
                    nt_cat_pos = [int(c) for c in nt_cat_cols]
                else:
                    return None
            for grp_idx, (nt_list, nt_w_e) in enumerate(nt_entries):
                if not nt_list or float(nt_w_e) == 0.0:
                    continue
                for m_nt in nt_list:
                    neural_terms.append((m_nt, float(nt_w_e), nt_num_pos, nt_cat_pos))
                    neural_group_ids.append(grp_idx)

        # Do not fail fit()/select() when term/class counts exceed the FLCC v2 export caps;
        # leave _hybrid_booster_ = None so Python fallback remains usable.
        nc_eff = int(getattr(self, "num_class_", 1)) if self.task == "multiclass" else 1
        if len(log_bsts) > 256 or len(neural_terms) > 256 or len(signed_bsts) > 256 or nc_eff > 64:
            return None

        sig_scale = float(self.base_params.get("sigmoid", 1.0)) if self.task == "binary" else 1.0
        scalar_intercept = 0.0
        class_intercepts: Optional[np.ndarray] = None
        if unified is None and lin_bst is None:
            if self.task == "multiclass":
                class_intercepts = self.class_intercepts_
            elif not log_bsts and not has_rff and not has_nt:
                scalar_intercept = float(self._signed_only_intercept_)
            else:
                scalar_intercept = (
                    float(getattr(self, "_log_target_only_intercept", 0.0))
                    if log_bsts
                    else (
                        float(getattr(self, "_rff_only_intercept_", 0.0))
                        if has_rff
                        else float(getattr(self, "_neural_only_intercept_", 0.0))
                    )
                )

        if self.task == "multiclass":
            nc = nc_eff
            obj_str: Optional[str] = f"multiclass num_class:{nc}"
            is_bin = False
        elif self.task == "binary":
            nc = 1
            obj_str = f"binary sigmoid:{sig_scale:.17g}"
            is_bin = True
        else:
            nc = 1
            obj_str = "regression"
            is_bin = False

        pcat_fallback = getattr(self, "_train_pandas_categorical_", None)
        if unified is not None or lin_bst is not None or log_bsts or signed_bsts:
            pcat_arg = None
        else:
            if pcat_fallback is None:
                # Older pickles without _train_pandas_categorical_: recover only if no ambiguous categorical vocabs exist.
                nt_vocabs = getattr(self, "_neural_cat_vocabs", None) or {}
                prom_vocabs = getattr(self, "_promoted_binary_cat_vocabs", None) or {}
                if nt_vocabs or prom_vocabs:
                    pos_to_vocab: Dict[int, List[Any]] = {}
                    for cname, pos in zip(
                        getattr(self, "_rff_num_cols", None) or (),
                        getattr(self, "_rff_num_positions", None) or (),
                        strict=False,
                    ):
                        if cname in prom_vocabs:
                            pos_to_vocab[int(pos)] = list(prom_vocabs[cname])
                    for cname, pos in zip(
                        getattr(self, "_neural_num_cols", None) or (),
                        getattr(self, "_neural_num_positions", None) or (),
                        strict=False,
                    ):
                        if cname in prom_vocabs:
                            pos_to_vocab[int(pos)] = list(prom_vocabs[cname])
                    for cname, pos in zip(
                        getattr(self, "_neural_cat_cols", None) or (),
                        getattr(self, "_neural_cat_positions", None) or (),
                        strict=False,
                    ):
                        if cname in nt_vocabs:
                            pos_to_vocab[int(pos)] = list(nt_vocabs[cname])
                    if len(pos_to_vocab) != len(set(nt_vocabs) | set(prom_vocabs)):
                        return None
                    pcat_fallback = [pos_to_vocab[p] for p in sorted(pos_to_vocab)]
            pcat_arg = pcat_fallback if pcat_fallback else None

        return Booster.create_composite_hybrid(
            num_raw_features=int(n_raw),
            primary=unified,
            linear=lin_bst,
            linear_weight=1.0,
            linear_clip_bounds=getattr(self, "_linear_clip_bounds_", None),
            log1p_terms=log_bsts,
            rff_model=rff_m if has_rff else None,
            rff_weight=rff_w if has_rff else 0.0,
            rff_col_indices=rff_pos if has_rff else None,
            neural_terms=neural_terms,
            neural_group_ids=neural_group_ids if neural_terms else None,
            signed_magnitude_terms=signed_bsts,
            scalar_intercept=scalar_intercept,
            class_intercepts=class_intercepts,
            temperature=1.0,
            is_binary=is_bin,
            num_classes=nc,
            objective=obj_str,
            pandas_categorical=pcat_arg,
        )

    def _has_cuda_hybrid_preference(self, X: Any, kwargs: Dict[str, Any]) -> bool:
        """Whether this predict call should use the CUDA-capable path instead of CPU-only CompositeBoosting."""
        req_dev = kwargs.get("device") or kwargs.get("device_type")
        if isinstance(req_dev, str) and req_dev.strip().lower() in ("cuda", "gpu"):
            return True
        n_rows = int(X.shape[0]) if hasattr(X, "shape") else len(X)
        if n_rows >= 256:
            for nt_list, _ in self._get_selected_neural_entries():
                if any(getattr(m, "device_type", "cpu") in ("cuda", "gpu") for m in nt_list):
                    return True
        return False

    def _can_use_native_hybrid_predict(self, X: Any, kwargs: Optional[Dict[str, Any]] = None) -> bool:
        """Check whether X can be passed directly to the native C++ CompositeBoosting hybrid Booster."""
        if _is_scipy_spmatrix(X):
            # Tree terms take sparse rows; RFF and neural terms do not.
            return bool(self.signed_magnitude_boosters_) and self.rff_weight_ == 0.0 and self.neural_weight_ == 0.0
        kw = kwargs or {}
        # The composite runs on CUDA too; older kinds of hybrids keep the path they had.
        if self._has_cuda_hybrid_preference(X, kw) and not self.signed_magnitude_boosters_:
            return False
        if PANDAS_INSTALLED and isinstance(X, pd_DataFrame):
            # If DataFrame columns are reordered relative to training (and validate_features is False),
            # fall back to name-based extraction so RFF/neural column lookup remains name-aligned.
            expected_names = getattr(self, "feature_names_", None)
            if expected_names is not None and not kw.get("validate_features"):
                if [str(c) for c in X.columns] != list(expected_names):
                    return False
            # If any neural categorical or promoted binary categorical column is passed as non-category
            # (e.g. object strings or plain 0/1 ints), fall back to the vocabulary-coercing extractor.
            nt_cat_vocabs = getattr(self, "_neural_cat_vocabs", None) or {}
            for cname in nt_cat_vocabs:
                if cname in X.columns and str(X[cname].dtype) != "category":
                    return False
            prom_vocabs = getattr(self, "_promoted_binary_cat_vocabs", None) or {}
            for cname in prom_vocabs:
                if cname in X.columns and str(X[cname].dtype) != "category":
                    return False
        return True

    def _in_training_column_order(self, X: Any) -> Any:
        """Put the columns of a DataFrame that has exactly the training columns in the order of ``fit``."""
        expected_names = getattr(self, "feature_names_", None)
        if expected_names is None or not (PANDAS_INSTALLED and isinstance(X, pd_DataFrame)):
            return X
        got_names = [str(c) for c in X.columns]
        if got_names == list(expected_names) or sorted(got_names) != sorted(expected_names):
            return X
        str_to_col = {str(c): c for c in X.columns}
        return X[[str_to_col[n] for n in expected_names]] if len(str_to_col) == len(got_names) else X

    def _prepare_df_for_compressed_hybrid(self, X: Any, *, validate_features: bool = False) -> Any:
        """Align DataFrame column order and coerce string/non-category vocab columns for compressed native hybrids."""
        if not (PANDAS_INSTALLED and isinstance(X, pd_DataFrame)):
            return X
        import pandas as _pd  # noqa: PLC0415

        df = X if validate_features else self._in_training_column_order(X)
        nt_cat_vocabs = getattr(self, "_neural_cat_vocabs", None) or {}
        prom_vocabs = getattr(self, "_promoted_binary_cat_vocabs", None) or {}
        all_vocabs = {**prom_vocabs, **nt_cat_vocabs}
        needs_coerce = any(c in df.columns and str(df[c].dtype) != "category" for c in all_vocabs)
        if needs_coerce:
            df = df.copy(deep=False)
            for cname, cats in all_vocabs.items():
                if cname in df.columns and str(df[cname].dtype) != "category":
                    df[cname] = _pd.Categorical(df[cname], categories=cats)
        return df

    def to_booster(self) -> Booster:
        """Return the single compiled pruned native ``Booster``.

        Flat pure-tree ensembles (including mixed ``linear_tree`` + piecewise-constant merges
        without clipping) export as a flat ``GBDT`` ``Booster`` supporting CPU and CUDA inference
        plus ``.falb`` / text persistence. Clipped linear-tree hybrids, pure-tree L2 residual
        stacked ensembles, and raw-space ``log1p`` / RFF / TabM neural hybrids export as a native
        C++ ``CompositeBoosting`` ``Booster`` supporting CPU inference, ``FLCC``/``.falb`` and text
        persistence, and ``compress("auto")``.

        If ``fit`` found date columns (see ``parse_datetimes`` and ``datetime_cols_parsed_``), the Booster expects
        them replaced by their numeric features: pass it ``ens.expand_datetimes(X)``.
        """
        booster = self._to_booster()
        if getattr(self, "_datetime_specs", None):
            _log_warning(
                f"The Booster expects the date columns {self.datetime_cols_parsed_} replaced by numeric features. Pass it "
                "ens.expand_datetimes(X), or fit with parse_datetimes=False."
            )
        return booster

    def _to_booster(self) -> Booster:
        if self.selection_ is None:
            raise FalcataError("DiverseEnsemble has not been fitted yet.")
        if self.selection_.prediction_space != "raw":
            raise FalcataError(
                f"Selection method {self.selection_.method!r} operates in {self.selection_.prediction_space!r} "
                "space and cannot be collapsed into a single additive Booster; use nn_ridge (regression) or "
                "nn_logistic / caruana / best / mean / top_k (binary) for single-Booster export."
            )
        l2_bst = getattr(self, "l2_booster_", None)
        if getattr(self, "l2_applied_", False) and l2_bst is not None:
            if getattr(self, "_l2_is_hybrid_", False):
                raise FalcataError(
                    "Hybrid L2 residual stacker includes linear_tree, log1p, signed_magnitude, RFF, or TabM neural members "
                    "and cannot be collapsed into a single pure-tree Booster; use DiverseEnsemble.predict(X)."
                )
            assert self.l1_strided_booster_ is not None
            assert self._l2_surviving_weights is not None
            sig_scale = float(self.base_params.get("sigmoid", 1.0)) if self.task == "binary" else 1.0
            l2_obj: str = f"binary sigmoid:{sig_scale:.17g}" if self.task == "binary" else "regression"
            return Booster.create_composite_l2_stack(
                self.l1_strided_booster_,
                l2_bst,
                weights=self._l2_surviving_weights,
                intercept=float(self._l2_intercept),
                sig_scale=sig_scale,
                top_col_indices=self._l2_top_col_indices,
                objective=l2_obj,
            )
        hybrid_bst = getattr(self, "_hybrid_booster_", None)
        if hybrid_bst is None:
            hybrid_bst = self._build_hybrid_booster()
            if hybrid_bst is not None:
                self._hybrid_booster_ = hybrid_bst
        if hybrid_bst is not None:
            return hybrid_bst
        if getattr(self, "link_target_boosters_", None) or getattr(self, "_is_intercept_only_link_", False):
            raise FalcataError(
                "DiverseEnsemble blends regression families with non-identity link functions (e.g. poisson/gamma/tweedie) "
                "in response space and cannot be collapsed into a single additive Booster; "
                "use DiverseEnsemble.predict(X) or selector='best'."
            )
        if getattr(self, "log_target_boosters_", None):
            raise FalcataError(
                "DiverseEnsemble selected log1p-target Boosters (log_target_boosters_) that could not be compiled "
                "into a native CompositeBoosting Booster."
            )
        if getattr(self, "rff_model_", None) is not None and float(getattr(self, "rff_weight_", 0.0)) != 0.0:
            raise FalcataError(
                "DiverseEnsemble selected the native RFF kernel candidate (rff_model_) without column positions "
                "needed for native CompositeBoosting export."
            )
        if self._get_selected_neural_entries():
            raise FalcataError(
                "DiverseEnsemble selected native TabM neural candidates without column positions "
                "needed for native CompositeBoosting export."
            )
        if self.signed_magnitude_boosters_:
            raise FalcataError(
                "DiverseEnsemble selected signed_magnitude members that could not be compiled into a native "
                "CompositeBoosting Booster (at most 256 are supported)."
            )
        lin_bst = getattr(self, "linear_booster_", None)
        if lin_bst is not None:
            sig_scale = float(self.base_params.get("sigmoid", 1.0)) if self.task == "binary" else 1.0
            lin_obj: Optional[str] = (
                f"binary sigmoid:{sig_scale:.17g}"
                if self.task == "binary"
                else ("regression" if self.task == "regression" else None)
            )
            return Booster.create_composite_additive(
                self.unified_booster_,
                lin_bst,
                clip_bounds=getattr(self, "_linear_clip_bounds_", None),
                fallback_intercept=0.0,
                objective=lin_obj,
            )
        unified = getattr(self, "unified_booster_", None)
        if unified is None:
            if self.oblique_booster_ is not None:
                raise FalcataError(
                    "Legacy DiverseEnsemble includes oblique models (which require ObliquePool transform); "
                    "use DiverseEnsemble.predict(X) or refit to export a single unified Booster."
                )
            unified = self.raw_booster_
        if unified is None:
            raise FalcataError("No models were selected.")
        return unified

    def shap_explanation(self, X: Any, **kwargs: Any) -> Any:
        """Explain predictions as a ``shap.Explanation`` over the columns of ``X`` (needs the ``shap`` package).

        Explains the Booster :meth:`to_booster` returns; see :meth:`falcata.Booster.shap_explanation` for how the
        contributions of computed features are divided over the input columns. A parsed datetime column gets the sum
        of the columns derived from it, and half of its differences with other datetime columns.

        Raises ``FalcataError`` when the ensemble has no exact contributions: it selected linear-tree, log1p-target,
        signed-magnitude, RFF or neural members, applied L2 stacking, or averages probabilities or ranks.
        """
        if getattr(self, "compressed_model_", None) is not None:
            raise FalcataError(
                "This ensemble predicts with a compressed model, for which there are no feature contributions. Use "
                "to_booster().shap_explanation(X) to explain the full model."
            )
        booster = self._to_booster()
        from .explain import _shap_explanation  # noqa: PLC0415

        X_model = self._apply_parse_datetimes(X)
        has_dates = X_model is not X
        if not kwargs.get("validate_features"):
            X_model = self._in_training_column_order(X_model)
        if has_dates:
            order = getattr(self, "_datetime_input_columns", None) or list(X.columns)
            sources = self._datetime_sources(order, {col for col, _ in self._datetime_specs})
            position = {col: i for i, col in enumerate(X.columns)}
            derived_from = np.array([[position[a], position[b]] for a, b in sources], dtype=np.int32)
            kwargs.update(derived_from=derived_from, display_X=X)
        return _shap_explanation(booster, X_model, predict=booster.predict, **kwargs)

    def compress(self, method: str, **kwargs: Any) -> Any:
        """Losslessly compress the compiled ensemble Booster using the specified compressor."""
        from .compressor import compress as _compress  # noqa: PLC0415

        if self.selection_ is not None and self.selection_.prediction_space != "raw":
            raise FalcataError(
                f"Selection method {self.selection_.method!r} operates in {self.selection_.prediction_space!r} "
                "space and cannot be compressed into a single additive Booster."
            )
        if getattr(self, "link_target_boosters_", None) or getattr(self, "_is_intercept_only_link_", False):
            raise FalcataError(
                "DiverseEnsemble blends regression families with non-identity link functions (e.g. poisson/gamma/tweedie) "
                "in response space and cannot be compressed into a single additive Booster; "
                "use DiverseEnsemble.predict(X) or selector='best'."
            )
        if "X_sample" in kwargs and kwargs["X_sample"] is not None:
            x_sample = self._apply_parse_datetimes(kwargs["X_sample"])
            if _is_scipy_spmatrix(x_sample):
                x_sparse = x_sample.tocsr()
                x_sample = x_sparse[: min(x_sparse.shape[0], 4096)].toarray()
            kwargs = {**kwargs, "X_sample": x_sample}
        lin_bst = getattr(self, "linear_booster_", None)
        log_bsts = list(getattr(self, "log_target_boosters_", ()))
        rff_m = getattr(self, "rff_model_", None)
        rff_w = float(getattr(self, "rff_weight_", 0.0))
        has_rff = rff_m is not None and rff_w != 0.0
        has_signed = bool(self.signed_magnitude_boosters_)
        nt_entries_comp = self._get_selected_neural_entries()
        nt_m = getattr(self, "neural_model_", None)
        nt_w = float(getattr(self, "neural_weight_", 0.0))
        has_nt = bool(nt_entries_comp)
        if getattr(self, "l2_applied_", False) and getattr(self, "l2_booster_", None) is not None:
            if getattr(self, "_l2_is_hybrid_", False):
                raise FalcataError(
                    "Hybrid L2 residual stacker includes linear_tree, log1p, signed_magnitude, RFF, or TabM neural members "
                    "and does not support Booster compression; use DiverseEnsemble.predict(X) or meta_learner='linear'."
                )
            assert self.l1_strided_booster_ is not None
            assert self._l2_surviving_weights is not None
            l2_kw = {k: v for k, v in kwargs.items() if k != "X_sample"}
            if method == "auto":
                self.compressed_model_ = _compress(self._to_booster(), method="auto", **l2_kw)
            else:
                comp_l2 = _compress(self.l2_booster_, method=method, **l2_kw)
                sig_scale = float(self.base_params.get("sigmoid", 1.0)) if self.task == "binary" else 1.0
                self.compressed_model_ = _CompressedL2Model(
                    task=self.task,
                    sig_scale=sig_scale,
                    l2_compressed=comp_l2,
                    l1_strided_booster=self.l1_strided_booster_,
                    l2_surviving_weights=self._l2_surviving_weights,
                    l2_intercept=self._l2_intercept,
                    l2_top_col_indices=self._l2_top_col_indices,
                    n_surviving=len(self._l2_surviving_indices),
                )
        elif (
            (lin_bst is not None or log_bsts or has_rff or has_nt or has_signed)
            and method == "auto"
            and self.selection_ is not None
            and self.selection_.prediction_space == "raw"
            and (
                (lin_bst is not None and not log_bsts and not has_rff and not has_nt and not has_signed)
                or getattr(self, "_hybrid_booster_", None) is not None
                or self._build_hybrid_booster() is not None
            )
        ):
            auto_kw = {k: v for k, v in kwargs.items() if k != "X_sample"}
            self.compressed_model_ = _compress(self._to_booster(), method="auto", **auto_kw)
        elif has_signed:
            raise FalcataError(
                f"Models with signed_magnitude members can only be compressed with method='auto', got {method!r}."
            )
        elif (
            lin_bst is not None
            or log_bsts
            or ((has_rff or has_nt) and self.selection_ is not None and self.selection_.prediction_space == "raw")
        ):
            comp_primary = (
                _compress(self.unified_booster_, method=method, **kwargs) if self.unified_booster_ is not None else None
            )
            comp_log_entries = [
                (_compress(lb, method=method, **kwargs), w_l, smear_l, zlo_l, zhi_l)
                for lb, w_l, smear_l, zlo_l, zhi_l in log_bsts
            ]
            sig_scale = float(self.base_params.get("sigmoid", 1.0)) if self.task == "binary" else 1.0
            fb_int = (
                float(getattr(self, "_log_target_only_intercept", 0.0))
                if log_bsts
                else (
                    float(getattr(self, "_rff_only_intercept_", 0.0))
                    if has_rff
                    else float(getattr(self, "_neural_only_intercept_", 0.0))
                )
            )
            self.compressed_model_ = _CompressedLinearHybrid(
                task=self.task,
                sig_scale=sig_scale,
                primary_compressed=comp_primary,
                linear_booster=lin_bst,
                linear_clip_bounds=getattr(self, "_linear_clip_bounds_", None),
                log_target_entries=comp_log_entries,
                rff_model=rff_m if has_rff else None,
                rff_weight=rff_w if has_rff else 0.0,
                rff_num_cols=getattr(self, "_rff_num_cols", None) if has_rff else None,
                rff_num_positions=getattr(self, "_rff_num_positions", None) if has_rff else None,
                rff_n_raw_features=getattr(self, "_n_raw_features", None) if (has_rff or has_nt) else None,
                rff_promoted_vocabs=getattr(self, "_promoted_binary_cat_vocabs", None) if (has_rff or has_nt) else None,
                neural_model=nt_m if has_nt else None,
                neural_models=(getattr(self, "neural_models_", None) or ([nt_m] if nt_m is not None else None))
                if has_nt
                else None,
                neural_weight=nt_w if has_nt else 0.0,
                neural_entries=nt_entries_comp if has_nt else None,
                neural_num_cols=getattr(self, "_neural_num_cols", None) if has_nt else None,
                neural_num_positions=getattr(self, "_neural_num_positions", None) if has_nt else None,
                neural_cat_cols=getattr(self, "_neural_cat_cols", None) if has_nt else None,
                neural_cat_positions=getattr(self, "_neural_cat_positions", None) if has_nt else None,
                neural_cat_vocabs=getattr(self, "_neural_cat_vocabs", None) if has_nt else None,
                fallback_intercept=fb_int,
                class_intercepts=self.class_intercepts_ if self.task == "multiclass" else None,
            )
        else:
            self.compressed_model_ = _compress(self, method=method, **kwargs)
        saved_kw = {k: v for k, v in kwargs.items() if k != "X_sample"}
        self._compression_spec = (method, saved_kw)
        self._compression_cleared_by_select_ = False
        return self.compressed_model_

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["_hybrid_booster_"] = None
        cm = state.get("compressed_model_")
        if cm is not None:
            from .compressor.add import AddModel  # noqa: PLC0415
            from .compressor.auto import AutoCompressedModel  # noqa: PLC0415
            from .compressor.born_again import BornAgainModel  # noqa: PLC0415
            from .compressor.lossless_encoding import LosslessEncodedModel  # noqa: PLC0415

            picklable_types = (AutoCompressedModel, AddModel, LosslessEncodedModel, BornAgainModel)
            if isinstance(cm, _CompressedL2Model):
                natively_picklable = isinstance(cm.l2_compressed, picklable_types)
            elif isinstance(cm, _CompressedLinearHybrid):
                prim_ok = cm.primary_compressed is None or isinstance(cm.primary_compressed, picklable_types)
                logs_ok = all(isinstance(entry[0], picklable_types) for entry in getattr(cm, "log_target_entries", ()))
                natively_picklable = prim_ok and logs_ok
            else:
                natively_picklable = isinstance(cm, picklable_types)
            if not natively_picklable:
                state["compressed_model_"] = None
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        state.setdefault("soft_labels", False)
        state.setdefault("_soft_labels", False)
        state.setdefault("auto_max_bin", True)
        state.setdefault("include_sparse_oblique", False)
        state.setdefault("auto_max_bin_", None)
        state.setdefault("nfold_", state.get("nfold", 5) if isinstance(state.get("nfold", 5), int) else 5)
        state.setdefault("skewed_target", "auto")
        state.setdefault("target_skewness_", None)
        state.setdefault("skewed_target_applied_", False)
        state.setdefault("promote_binary_cats", True)
        state.setdefault("promoted_binary_cat_indices_", [])
        state.setdefault("_promoted_binary_cat_vocabs", {})
        state.setdefault("feature_interactions", "auto")
        state.setdefault("groupby_aggs", "auto")
        state.setdefault("freq_encoding", "auto")
        state.setdefault("row_stats", "auto")
        state.setdefault("parse_datetimes", "auto")
        state.setdefault("sparse_svd", "auto")
        state.setdefault("sparse_svd_rank", 16)
        state.setdefault("sparse_svd_rank_", 0)
        state.setdefault("_datetime_specs", [])
        state.setdefault("datetime_cols_parsed_", [])
        state.setdefault("cat_ctr_rsfc", False)
        state.setdefault("cat_ctr_nested", False)
        state.setdefault("cat_ctr_nested_applied_", False)
        state.setdefault("oblique_rank_gauss", False)
        state.setdefault("n_repeats", 1)
        state.setdefault("sparse_pruning", "auto")
        state.setdefault("sparse_missing_threshold", 0.95)
        state.setdefault("sparse_gain_threshold", 0.25)
        state.setdefault("sparse_min_oof_gain", 1e-4)
        state.setdefault("n_repeats_", 1)
        state.setdefault("repeated_cv_mode_", "single")
        state.setdefault("repeated_fold_ids_", None)
        state.setdefault("sparse_pruning_applied_", False)
        state.setdefault("sparse_features_pruned_", 0)
        state.setdefault("sparse_pruned_ratio_", 0.0)
        state.setdefault("feature_pool_", None)
        state.setdefault("feature_pool_applied_", False)
        state.setdefault("_linear_clip_bounds_", None)
        state.setdefault("_n_after_fp_features", state.get("_n_after_ctr_features"))
        for name in ("raw_booster_", "oblique_booster_", "linear_booster_"):
            state.setdefault(name, None)
        state.setdefault("l2_applied_", False)
        state.setdefault("log_target_boosters_", [])
        state.setdefault("_log_target_params", {})
        state.setdefault("_signed_models_", {})
        state.setdefault("signed_magnitude_boosters_", [])
        state.setdefault("_signed_only_intercept_", 0.0)
        state.setdefault("_l2_signed_entries", [])
        state.setdefault("_log_target_only_intercept", 0.0)
        state.setdefault("link_target_boosters_", [])
        state.setdefault("_link_target_only_intercept", 0.0)
        state.setdefault("_is_intercept_only_link_", False)
        state.setdefault("rff_kernel", False)
        state.setdefault("rff_n_features", 256)
        state.setdefault("rff_model_", None)
        state.setdefault("rff_applied_", False)
        state.setdefault("rff_weight_", 0.0)
        state.setdefault("_rff_spec_idx_", None)
        state.setdefault("_rff_num_cols", None)
        state.setdefault("_rff_num_positions", None)
        state.setdefault("_rff_only_intercept_", 0.0)
        state.setdefault("neural_tabular", False)
        state.setdefault("neural_k", 8)
        state.setdefault("neural_hidden_dim", 0)
        state.setdefault("neural_max_epochs", 120)
        state.setdefault("neural_model_", None)
        state.setdefault("neural_models_", [])
        state.setdefault(
            "neural_zoo_models_",
            [list(state["neural_models_"])]
            if state.get("neural_models_")
            else ([([state["neural_model_"]])] if state.get("neural_model_") is not None else []),
        )
        state.setdefault("neural_applied_", False)
        state.setdefault("neural_weight_", 0.0)
        state.setdefault("_neural_spec_idx_", None)
        state.setdefault(
            "_neural_spec_indices_",
            [int(state["_neural_spec_idx_"])] if state.get("_neural_spec_idx_") is not None else [],
        )
        state.setdefault("_neural_selected_entries_", [])
        state.setdefault("_l2_neural_entries", [])
        state.setdefault("_neural_num_cols", [])
        state.setdefault("_neural_num_positions", None)
        state.setdefault("_neural_cat_cols", [])
        state.setdefault("_neural_cat_positions", None)
        state.setdefault("_neural_cat_vocabs", {})
        state.setdefault("_neural_only_intercept_", 0.0)
        state.setdefault("multiclass_temperature", "auto")
        state.setdefault("multiclass_temperature_", 1.0)
        state.setdefault("multiclass_temperature_applied_", False)
        state.setdefault("multiclass_output_", None)
        state.setdefault("_candidates_only_forests_", None)
        state.setdefault("successive_halving", "auto")
        state.setdefault("stage1_nfold", 3)
        state.setdefault("stage1_rounds", 200)
        state.setdefault("stage1_early_stopping", 30)
        state.setdefault("stage2_top_k", 18)
        state.setdefault("successive_halving_applied_", False)
        state.setdefault("stage1_n_candidates_", 0)
        state.setdefault("stage2_n_promoted_", 0)
        state.setdefault("stage1_screened_stats_", [])
        state.setdefault("time_limit", None)
        state.setdefault("time_limit_reached_", False)
        state.setdefault("l2_eval_mode", "fast")
        state.setdefault("l2_eval_mode_", "fast" if state.get("l2_oof_metric_") is not None else None)
        state.setdefault("l2_nested_l1_oof_", None)
        state.setdefault("l2_nested_l2_oof_", None)
        state.setdefault("l2_nested_l1_metric_", None)
        state.setdefault("l2_nested_l2_metric_", None)
        state.setdefault("_l2_is_hybrid_", False)
        state.setdefault("_l2_tree_positions", [])
        state.setdefault("_l2_linear_entries", [])
        state.setdefault("_l2_log_entries", [])
        state.setdefault("_l2_link_entries", [])
        state.setdefault("_l2_rff_pos", None)
        state.setdefault("_l2_neural_pos", None)
        state.setdefault("_hybrid_booster_", None)
        state.setdefault("_compression_cleared_by_select_", False)
        state.setdefault("_train_pandas_categorical_", None)
        state.setdefault("feature_names_", None)
        self.__dict__.update(state)
        if self._hybrid_booster_ is None and self.selection_ is not None:
            self._hybrid_booster_ = self._build_hybrid_booster()
        if self.compressed_model_ is None and self.selection_ is not None:
            spec = getattr(self, "_compression_spec", None)
            if spec is not None:
                method, comp_kw = spec
                self.compress(method, **dict(comp_kw))
            elif (
                self.compression is not None
                and not getattr(self, "_compression_cleared_by_select_", False)
                and not getattr(self, "link_target_boosters_", None)
                and not getattr(self, "_is_intercept_only_link_", False)
            ):
                comp_kw = {k: v for k, v in (self.compression_kwargs or {}).items() if k != "X_sample"}
                self.compress(self.compression, **comp_kw)

    def _predict_legacy_raw(self, X: Any, *, raw_score: bool, sig_scale: float, **kwargs: Any) -> np.ndarray:
        """Predict for older pickled DiverseEnsemble instances lacking unified_booster_."""
        if self.raw_booster_ is not None and self.oblique_booster_ is None:
            return np.asarray(self.raw_booster_.predict(X, raw_score=raw_score, **kwargs), dtype=np.float64)
        margin: Optional[np.ndarray] = None
        if self.raw_booster_ is not None:
            margin = np.asarray(self.raw_booster_.predict(X, raw_score=True, **kwargs), dtype=np.float64)
        if self.oblique_booster_ is not None:
            X_ob = X if self.oblique_booster_.has_oblique_pool else self._transform_oblique(X)
            ob_margin = np.asarray(self.oblique_booster_.predict(X_ob, raw_score=True, **kwargs), dtype=np.float64)
            margin = ob_margin if margin is None else (margin + ob_margin)
        if margin is None:
            assert self.selection_ is not None
            margin = np.full(len(X), self.selection_.intercept / sig_scale, dtype=np.float64)
        return _stable_sigmoid(sig_scale * margin) if (self.task == "binary" and not raw_score) else margin

    def _one_link_member(self) -> Optional[Booster]:
        """Return a member whose link all members share if they are blended on the target scale, None if they are not."""
        members = [entry[0] for entry in self.link_target_boosters_]
        members += [entry[1] for entry in self._l2_link_entries]
        if self._is_intercept_only_link_:
            members = [fb[0] for i, fb in enumerate(self.family_boosters_) if self._is_link_regression_family(i)]
        if not members:
            return None
        probe = np.array([-1.0, 0.0, 0.5, 2.0])
        links = {tuple(bst._convert_output_scores(probe)) for bst in members}
        alone = (
            getattr(self, "unified_booster_", None) is None
            and not self.l2_applied_
            and not self._has_non_tree_members()
        )
        if not alone or len(links) != 1:
            raise ValueError(
                "offset/exposure is not supported for a blend of families with different link functions "
                "(e.g. poisson next to reg_sqrt or plain L2 regression): the members have different link scales."
            )
        return members[0]

    def _predict_with_offset(
        self, X: Any, offset: Any, is_exposure: bool, raw_score: bool, kwargs: Dict[str, Any]
    ) -> np.ndarray:
        """Predict without the offset, then add it once on the link scale of the ensemble."""
        if any(kwargs.get(k) for k in ("pred_leaf", "pred_contrib", "pred_interactions")):
            raise ValueError("offset/exposure cannot be combined with pred_leaf, pred_contrib, or pred_interactions.")
        assert self.selection_ is not None
        space = self.selection_.prediction_space
        if space == "rank":
            raise ValueError("offset/exposure is not supported for a blend of ranks, which has no link scale.")
        deterministic = bool(kwargs.get("deterministic"))
        link_member = self._one_link_member() if space == "raw" else None
        if link_member is not None:
            return link_member._apply_offset(
                self.predict(X, **kwargs), offset, is_exposure, False, from_prediction=True, deterministic=deterministic
            )
        margin = self.predict(X, raw_score=True, **kwargs)
        # The Booster that makes the whole prediction also converts it.
        whole = self._hybrid_booster_ if space == "raw" else None
        if whole is None and self._is_tree_only_raw():
            whole = self.unified_booster_
        if (
            whole is None
            and space == "raw"
            and getattr(self, "unified_booster_", None) is None
            and self.oblique_booster_ is None
            and not self.l2_applied_
            and not self._has_non_tree_members()
        ):
            whole = self.raw_booster_  # ensembles pickled by old versions
        if whole is not None:
            iterations = {k: kwargs[k] for k in ("start_iteration", "num_iteration") if kwargs.get(k) is not None}
            return whole._apply_offset(
                margin, offset, is_exposure, raw_score, **iterations, deterministic=deterministic
            )
        # signed magnitude families have no boosters here
        member = next((boosters[0] for boosters in self.family_boosters_ if boosters), None)
        if hasattr(margin, "__cuda_array_interface__") and member is not None:
            # any member adds the offset on the device; one iteration, because the margin is not a sum of trees
            shifted = member._apply_offset(margin, offset, is_exposure, True, 0, 1, deterministic=deterministic)
        else:
            shifted = _add_link_offset(margin, _link_scale_offset(offset, is_exposure))
        if raw_score or self.task == "regression":
            return shifted
        if self.task == "multiclass":
            return (
                _numpy_to_device_of(_softmax_rows_stable(_device_values_to_numpy(margin)), margin)
                if deterministic and hasattr(margin, "__cuda_array_interface__")
                else _softmax_rows_stable(margin)
            )
        sig_scale = float(self.base_params.get("sigmoid", 1.0))
        return (
            _numpy_to_device_of(_stable_sigmoid(sig_scale * _device_values_to_numpy(shifted)), shifted)
            if deterministic and hasattr(shifted, "__cuda_array_interface__")
            else _stable_sigmoid(sig_scale * shifted)
        )

    def _is_tree_only_raw(self) -> bool:
        """Whether ``unified_booster_`` alone makes the prediction."""
        return (
            self.selection_ is not None
            and self.selection_.prediction_space == "raw"
            and getattr(self, "unified_booster_", None) is not None  # missing in ensembles pickled by old versions
            and not self.l2_applied_
            and not self.link_target_boosters_
            and not self._has_non_tree_members()
        )

    def _has_non_tree_members(self) -> bool:
        """Whether linear, log1p, signed magnitude, RFF or neural members are added to the trees' prediction."""
        return (
            self.linear_booster_ is not None
            or bool(self.log_target_boosters_)
            or bool(self.signed_magnitude_boosters_)
            or (self.rff_model_ is not None and self.rff_weight_ != 0.0)
            or bool(self._get_selected_neural_entries())
        )

    def predict(self, X: Any, *, raw_score: bool = False, **kwargs: Any) -> np.ndarray:  # noqa: PLR0911
        """Predict using the compiled, pruned native Booster(s).

        ``offset`` (one value or one per row) or ``exposure`` (``offset=log(exposure)``) is added once to the
        prediction of the whole ensemble on its link scale: the margin of binary and multiclass tasks, the target of
        L2 regression, the link scale that all members share otherwise (e.g. the logarithm for ``poisson``).
        """
        if self.selection_ is None:
            raise FalcataError("DiverseEnsemble has not been fitted yet.")
        offset, exposure = kwargs.pop("offset", None), kwargs.pop("exposure", None)
        if offset is not None or exposure is not None:
            return self._predict_with_offset(X, *_offset_argument(offset, exposure), raw_score, kwargs)
        X = self._apply_parse_datetimes(X)
        if not kwargs.get("validate_features"):
            # trees read columns by position, RFF and neural members by name
            X = self._in_training_column_order(X)
        if self.compressed_model_ is not None:
            has_comp_hybrid = bool(
                getattr(self, "linear_booster_", None) is not None
                or getattr(self, "log_target_boosters_", ())
                or self.signed_magnitude_boosters_
                or (getattr(self, "rff_model_", None) is not None and float(getattr(self, "rff_weight_", 0.0)) != 0.0)
                or self._get_selected_neural_entries()
            )
            if getattr(self, "l2_applied_", False):
                _validate_l2_predict_kwargs(kwargs)
            elif has_comp_hybrid:
                _validate_hybrid_predict_kwargs(kwargs, context="hybrid linear_tree/log1p/RFF/Neural models")
            if kwargs.get("validate_features") and PANDAS_INSTALLED and isinstance(X, pd_DataFrame):
                expected_names = getattr(self, "feature_names_", None)
                if expected_names is not None:
                    got_names = [str(c) for c in X.columns]
                    if got_names != list(expected_names):
                        raise FalcataError(
                            "The feature names in data do not match training feature names: "
                            f"expected {list(expected_names)!r}, got {got_names!r}."
                        )
            from .compressor.auto import AutoCompressedModel  # noqa: PLC0415

            if isinstance(self.compressed_model_, AutoCompressedModel):
                wants_gpu = str(kwargs.get("device") or kwargs.get("device_type")).lower() in ("cuda", "gpu", "metal")
                wants_gpu = wants_gpu or hasattr(X, "__cuda_array_interface__")
                if self.signed_magnitude_boosters_ and wants_gpu:
                    # A compressed composite runs on the CPU only.
                    X = self._prepare_df_for_compressed_hybrid(X)
                    return _host_or_device_f64(self._to_booster().predict(X, raw_score=raw_score, **kwargs))
                if _is_scipy_spmatrix(X):
                    return np.asarray(
                        self._to_booster().predict(X, raw_score=raw_score, **kwargs),
                        dtype=np.float64,
                    )
                if has_comp_hybrid:
                    X = self._prepare_df_for_compressed_hybrid(
                        X, validate_features=bool(kwargs.get("validate_features", False))
                    )
            return np.asarray(self.compressed_model_.predict(X, raw_score=raw_score, **kwargs), dtype=np.float64)
        if self.signed_magnitude_boosters_ or self._l2_signed_entries:
            # Boosters read columns by position, so put them in training order first.
            X = self._prepare_df_for_compressed_hybrid(X, validate_features=bool(kwargs.get("validate_features")))
        res = self.selection_
        sig_scale = float(self.base_params.get("sigmoid", 1.0)) if self.task == "binary" else 1.0
        if res.prediction_space == "raw":
            l2_bst = getattr(self, "l2_booster_", None)
            if getattr(self, "l2_applied_", False) and l2_bst is not None:
                _validate_l2_predict_kwargs(kwargs)
                assert self._l2_surviving_weights is not None
                n_surv = len(self._l2_surviving_indices)
                n_pred = int(X.shape[0]) if hasattr(X, "shape") else len(X)
                if not getattr(self, "_l2_is_hybrid_", False):
                    assert self.l1_strided_booster_ is not None
                    fam_raw = np.asarray(
                        self.l1_strided_booster_.predict(X, raw_score=True, **kwargs), dtype=np.float64
                    ).reshape(-1, n_surv)
                    fam_scaled = fam_raw * sig_scale if sig_scale != 1.0 else fam_raw
                else:
                    fam_scaled = np.empty((n_pred, n_surv), dtype=np.float64)
                    tree_pos = getattr(self, "_l2_tree_positions", [])
                    if self.l1_strided_booster_ is not None and tree_pos:
                        t_raw = np.asarray(
                            self.l1_strided_booster_.predict(X, raw_score=True, **kwargs), dtype=np.float64
                        ).reshape(n_pred, len(tree_pos))
                        if sig_scale != 1.0:
                            t_raw = t_raw * sig_scale
                        for k_t, col_pos in enumerate(tree_pos):
                            fam_scaled[:, col_pos] = t_raw[:, k_t]
                    for col_pos, lin_m, clip_b in getattr(self, "_l2_linear_entries", ()):
                        m_lin = np.asarray(lin_m.predict(X, raw_score=True, **kwargs), dtype=np.float64).ravel()
                        if clip_b is not None:
                            m_lin = np.clip(m_lin, clip_b[0], clip_b[1])
                        fam_scaled[:, col_pos] = m_lin * sig_scale if sig_scale != 1.0 else m_lin
                    for col_pos, rep_b_list in getattr(self, "_l2_log_entries", ()):
                        acc_log = np.zeros(n_pred, dtype=np.float64)
                        inv_n_rep = 1.0 / float(len(rep_b_list))
                        for lm, smear_r, zlo_r, zhi_r in rep_b_list:
                            z_hat = np.asarray(lm.predict(X, raw_score=True, **kwargs), dtype=np.float64).ravel()
                            acc_log += (np.exp(np.clip(z_hat, zlo_r, zhi_r)) * smear_r - 1.0) * inv_n_rep
                        fam_scaled[:, col_pos] = acc_log
                    for entry_link in getattr(self, "_l2_link_entries", ()):
                        if len(entry_link) == 3:
                            col_pos, link_m, clip_l = entry_link
                        else:
                            col_pos, link_m = entry_link  # type: ignore[misc]
                            clip_l = None
                        m_link = np.asarray(link_m.predict(X, raw_score=False, **kwargs), dtype=np.float64).ravel()
                        if clip_l is not None:
                            m_link = np.clip(m_link, clip_l[0], clip_l[1])
                        fam_scaled[:, col_pos] = m_link
                    for col_pos, signed_b in self._l2_signed_entries:
                        fam_scaled[:, col_pos] = signed_b.predict(X, raw_score=True, **kwargs)
                    rff_pos_l2 = getattr(self, "_l2_rff_pos", None)
                    if rff_pos_l2 is not None:
                        self._validate_raw_input_width(X)
                        rff_m_l2 = getattr(self, "rff_model_", None)
                        rff_cols_l2 = getattr(self, "_rff_num_cols", None)
                        assert rff_m_l2 is not None
                        assert rff_cols_l2 is not None
                        X_rff_l2 = _extract_numeric_for_rff(
                            X,
                            rff_cols_l2,
                            getattr(self, "_promoted_binary_cat_vocabs", None),
                            num_positions=getattr(self, "_rff_num_positions", None),
                        )
                        fam_scaled[:, rff_pos_l2] = rff_m_l2.predict(
                            X_rff_l2, raw_score=True, num_threads=kwargs.get("num_threads")
                        )
                    nt_l2_entries = list(getattr(self, "_l2_neural_entries", ()))
                    if not nt_l2_entries:
                        nt_pos_l2 = getattr(self, "_l2_neural_pos", None)
                        if nt_pos_l2 is not None:
                            nt_m_l2 = getattr(self, "neural_model_", None)
                            assert nt_m_l2 is not None
                            nt_list_l2 = list(getattr(self, "neural_models_", None) or [nt_m_l2])
                            nt_l2_entries = [(int(nt_pos_l2), nt_list_l2)]
                    if nt_l2_entries:
                        self._validate_raw_input_width(X)
                        X_nt_num_l2, X_nt_cat_l2 = _extract_neural_inputs(
                            X,
                            getattr(self, "_neural_num_cols", ()),
                            getattr(self, "_neural_cat_cols", ()),
                            getattr(self, "_promoted_binary_cat_vocabs", None),
                            getattr(self, "_neural_cat_vocabs", None),
                            num_positions=getattr(self, "_neural_num_positions", None),
                            cat_positions=getattr(self, "_neural_cat_positions", None),
                        )
                        for col_pos_nt, nt_list_l2 in nt_l2_entries:
                            fam_scaled[:, col_pos_nt] = _predict_neural_models(
                                nt_list_l2,
                                X_nt_num_l2,
                                X_nt_cat_l2,
                                raw_score=True,
                                num_threads=kwargs.get("num_threads"),
                            )
                z_l1 = fam_scaled @ self._l2_surviving_weights + float(self._l2_intercept)
                x_top = self._extract_l2_raw_cols(X, self._l2_top_col_indices)
                m_test = self._assemble_l2_matrix(z_l1, fam_scaled, x_top)
                l2_kw = {
                    k: v for k, v in kwargs.items() if k not in ("validate_features", "predict_disable_shape_check")
                }
                delta = np.asarray(l2_bst.predict(m_test, raw_score=True, **l2_kw), dtype=np.float64).ravel()
                margin = (z_l1 / sig_scale if sig_scale != 1.0 else z_l1) + delta
                return _stable_sigmoid(sig_scale * margin) if (self.task == "binary" and not raw_score) else margin
            if getattr(self, "_is_intercept_only_link_", False):
                _validate_hybrid_predict_kwargs(kwargs, context="intercept-only link-regression models")
                if isinstance(X, (str, os.PathLike)):
                    raise ValueError(
                        "Intercept-only link-regression prediction does not support file paths; "
                        "load the dataset into a NumPy array, DataFrame, or sparse matrix."
                    )
                self._validate_raw_input_width(X)
                if kwargs.get("validate_features") and PANDAS_INSTALLED and isinstance(X, pd_DataFrame):
                    expected_names = getattr(self, "feature_names_", None)
                    if expected_names is not None:
                        got_names = [str(c) for c in X.columns]
                        if got_names != list(expected_names):
                            raise FalcataError(
                                "The feature names in data do not match training feature names: "
                                f"expected {list(expected_names)!r}, got {got_names!r}."
                            )
                n_pred = int(X.shape[0]) if hasattr(X, "shape") else len(X)
                return np.full(n_pred, float(getattr(self, "_link_target_only_intercept", 0.0)), dtype=np.float64)
            unified = getattr(self, "unified_booster_", None)
            lin_bst = getattr(self, "linear_booster_", None)
            log_bsts = list(getattr(self, "log_target_boosters_", ()))
            link_bsts = list(getattr(self, "link_target_boosters_", ()))
            rff_m = getattr(self, "rff_model_", None)
            rff_w = float(getattr(self, "rff_weight_", 0.0))
            has_rff = rff_m is not None and rff_w != 0.0
            nt_entries_raw = self._get_selected_neural_entries()
            has_nt = bool(nt_entries_raw)
            signed_bsts = self.signed_magnitude_boosters_
            if (
                unified is None
                and lin_bst is None
                and not log_bsts
                and not link_bsts
                and not has_rff
                and not has_nt
                and not signed_bsts
            ):
                return self._predict_legacy_raw(X, raw_score=raw_score, sig_scale=sig_scale, **kwargs)
            if lin_bst is not None or log_bsts or link_bsts or has_rff or has_nt or signed_bsts:
                ctx = (
                    "RFF/Neural hybrid models"
                    if (has_rff or has_nt) and lin_bst is None and not log_bsts and not link_bsts
                    else (
                        "response-space link-regression models"
                        if link_bsts and lin_bst is None and not log_bsts and not has_rff and not has_nt
                        else (
                            "log1p-target regression models"
                            if log_bsts and lin_bst is None and not link_bsts and not has_rff and not has_nt
                            else "hybrid linear_tree/log1p/link/RFF/Neural models"
                        )
                    )
                )
                _validate_hybrid_predict_kwargs(kwargs, context=ctx)
                hybrid_bst = getattr(self, "_hybrid_booster_", None)
                if hybrid_bst is not None and self._can_use_native_hybrid_predict(X, kwargs):
                    if kwargs.get("validate_features") and PANDAS_INSTALLED and isinstance(X, pd_DataFrame):
                        expected_names = getattr(self, "feature_names_", None)
                        if expected_names is not None:
                            got_names = [str(c) for c in X.columns]
                            if got_names != list(expected_names):
                                raise FalcataError(
                                    "The feature names in data do not match training feature names: "
                                    f"expected {list(expected_names)!r}, got {got_names!r}."
                                )
                    h_kw = {k: v for k, v in kwargs.items() if k != "validate_features"}
                    return _host_or_device_f64(hybrid_bst.predict(X, raw_score=raw_score, **h_kw))
                margin_acc: Any = None

                def _to_acc_array(arr: Any) -> Any:
                    if hasattr(arr, "__cuda_array_interface__"):
                        return arr
                    return np.asarray(arr, dtype=np.float64)

                def _clip_acc_array(arr: Any, lo: float, hi: float) -> Any:
                    if hasattr(arr, "__cuda_array_interface__"):
                        return arr.clip(lo, hi) if hasattr(arr, "clip") else arr.clamp(lo, hi)
                    return np.clip(arr, lo, hi)

                if unified is not None:
                    margin_acc = _to_acc_array(unified.predict(X, raw_score=True, **kwargs))
                if lin_bst is not None:
                    m2 = _to_acc_array(lin_bst.predict(X, raw_score=True, **kwargs))
                    clip_b = getattr(self, "_linear_clip_bounds_", None)
                    if clip_b is not None:
                        m2 = _clip_acc_array(m2, clip_b[0], clip_b[1])
                    margin_acc = m2 if margin_acc is None else (margin_acc + m2)
                for log_bst, w_l, smear_l, zlo_l, zhi_l in log_bsts:
                    z_hat = np.asarray(log_bst.predict(X, raw_score=True, **kwargs), dtype=np.float64)
                    y_inv = w_l * (np.exp(np.clip(z_hat, zlo_l, zhi_l)) * smear_l - 1.0)
                    margin_acc = y_inv if margin_acc is None else (margin_acc + y_inv)
                for link_entry in link_bsts:
                    if len(link_entry) == 3:
                        link_bst, w_k, clip_k = link_entry
                    else:
                        link_bst, w_k = link_entry  # type: ignore[misc]
                        clip_k = None
                    p_k = _to_acc_array(link_bst.predict(X, raw_score=False, **kwargs))
                    if clip_k is not None:
                        p_k = _clip_acc_array(p_k, clip_k[0], clip_k[1])
                    y_k = w_k * p_k
                    margin_acc = y_k if margin_acc is None else (margin_acc + y_k)
                for signed_b, w_s in signed_bsts:
                    signed_p = w_s * _to_acc_array(signed_b.predict(X, raw_score=True, **kwargs))
                    margin_acc = signed_p if margin_acc is None else (margin_acc + signed_p)
                if has_rff:
                    self._validate_raw_input_width(X)
                    rff_cols = getattr(self, "_rff_num_cols", None)
                    assert rff_cols is not None
                    assert rff_m is not None
                    X_rff = _extract_numeric_for_rff(
                        X,
                        rff_cols,
                        getattr(self, "_promoted_binary_cat_vocabs", None),
                        num_positions=getattr(self, "_rff_num_positions", None),
                    )
                    rff_p = rff_w * rff_m.predict(X_rff, raw_score=True, num_threads=kwargs.get("num_threads"))
                    margin_acc = rff_p if margin_acc is None else (margin_acc + rff_p)
                if has_nt:
                    self._validate_raw_input_width(X)
                    X_nt_num, X_nt_cat = _extract_neural_inputs(
                        X,
                        getattr(self, "_neural_num_cols", ()),
                        getattr(self, "_neural_cat_cols", ()),
                        getattr(self, "_promoted_binary_cat_vocabs", None),
                        getattr(self, "_neural_cat_vocabs", None),
                        num_positions=getattr(self, "_neural_num_positions", None),
                        cat_positions=getattr(self, "_neural_cat_positions", None),
                    )
                    for nt_list, nt_w_e in nt_entries_raw:
                        nt_p = nt_w_e * _predict_neural_models(
                            nt_list, X_nt_num, X_nt_cat, raw_score=True, num_threads=kwargs.get("num_threads")
                        )
                        margin_acc = nt_p if margin_acc is None else (margin_acc + nt_p)
                fb_int = (
                    float(getattr(self, "_log_target_only_intercept", 0.0))
                    if log_bsts
                    else (
                        float(getattr(self, "_link_target_only_intercept", 0.0))
                        if link_bsts
                        else (
                            float(getattr(self, "_rff_only_intercept_", 0.0))
                            if has_rff
                            else float(self._neural_only_intercept_ if has_nt else self._signed_only_intercept_)
                        )
                    )
                )
                if margin_acc is None:
                    n_pred = X.shape[0] if hasattr(X, "shape") else len(X)
                    if self.task == "multiclass" and self.class_intercepts_ is not None:
                        margin_acc = np.broadcast_to(
                            self.class_intercepts_[None, :], (n_pred, self.class_intercepts_.shape[0])
                        ).copy()
                    else:
                        margin_acc = np.full(n_pred, fb_int, dtype=np.float64)
                elif unified is None and lin_bst is None:
                    if self.task == "multiclass":
                        if self.class_intercepts_ is not None:
                            margin_acc = margin_acc + self.class_intercepts_[None, :]
                    else:
                        margin_acc = margin_acc + fb_int
                if self.task == "multiclass" and not raw_score:
                    return _softmax_rows_stable(margin_acc)
                return (
                    _stable_sigmoid(sig_scale * margin_acc) if (self.task == "binary" and not raw_score) else margin_acc
                )
            assert unified is not None
            if unified.has_cat_ctr_pool or unified.has_feature_pool or unified.has_oblique_pool:
                return _host_or_device_f64(unified.predict(X, raw_score=raw_score, **kwargs))
            ctr_pool = getattr(self, "cat_ctr_pool_", None)
            X_base = ctr_pool.transform(X, copy_orig=True, dtype=np.float32) if ctr_pool is not None else X
            fp_pool = getattr(self, "feature_pool_", None)
            if fp_pool is not None:
                X_base = fp_pool.transform(X_base, copy_orig=True, dtype=np.float32)
            need_ob_input = getattr(self, "selected_uses_oblique_", False) or (
                self.oblique_pool_ is not None and bool(kwargs.get("validate_features", False))
            )
            if need_ob_input:
                X_in = self._transform_oblique(X_base)
                pred_kwargs = kwargs
            else:
                # Only axis-aligned trees survived: validate original raw width before skipping ObliquePool transform!
                X_in = X_base
                pred_kwargs = dict(kwargs)
                if self.oblique_pool_ is not None:
                    self._validate_raw_input_width(X)
                    pred_kwargs.setdefault("predict_disable_shape_check", True)
            return _host_or_device_f64(unified.predict(X_in, raw_score=raw_score, **pred_kwargs))

        # Probability or rank space
        rff_m_prob = getattr(self, "rff_model_", None)
        rff_w_prob = float(getattr(self, "rff_weight_", 0.0))
        nt_entries_prob = self._get_selected_neural_entries()
        if (rff_m_prob is not None and rff_w_prob != 0.0) or nt_entries_prob:
            _validate_hybrid_predict_kwargs(kwargs, context="non-raw RFF/Neural hybrid models")
        cols: List[np.ndarray] = []
        ws: List[float] = []
        unified_space = getattr(self, "_unified_feature_space_", False)
        na_blocks_prob = int(getattr(self, "na_summary_blocks_", 0))
        if na_blocks_prob > 0:
            X_full_prob = self._transform_features(X)
            for bst, w in self.raw_prob_boosters_:
                cols.append(
                    np.asarray(
                        bst.predict(X_full_prob, raw_score=(res.prediction_space == "rank"), **kwargs), dtype=np.float64
                    )
                )
                ws.append(w)
            for bst, w in self.oblique_prob_boosters_:
                cols.append(
                    np.asarray(
                        bst.predict(X_full_prob, raw_score=(res.prediction_space == "rank"), **kwargs), dtype=np.float64
                    )
                )
                ws.append(w)
        else:
            ctr_pool_prob = getattr(self, "cat_ctr_pool_", None)
            X_base_prob: Any = (
                ctr_pool_prob.transform(X, copy_orig=True, dtype=np.float32) if ctr_pool_prob is not None else X
            )
            fp_pool_prob = getattr(self, "feature_pool_", None)
            if fp_pool_prob is not None:
                X_base_prob = fp_pool_prob.transform(X_base_prob, copy_orig=True, dtype=np.float32)
            need_ob_for_raw = (
                unified_space
                and self.oblique_pool_ is not None
                and (bool(self.oblique_prob_boosters_) or bool(kwargs.get("validate_features", False)))
            )
            X_ob: Any = (
                self._transform_oblique(X_base_prob) if (self.oblique_prob_boosters_ or need_ob_for_raw) else None
            )
            raw_pred_kwargs = dict(kwargs)
            if unified_space and self.oblique_pool_ is not None and not need_ob_for_raw:
                self._validate_raw_input_width(X)
                raw_pred_kwargs.setdefault("predict_disable_shape_check", True)
            for bst, w in self.raw_prob_boosters_:
                X_use = X_ob if need_ob_for_raw else X_base_prob
                kw_use = kwargs if need_ob_for_raw else raw_pred_kwargs
                cols.append(
                    np.asarray(
                        bst.predict(X_use, raw_score=(res.prediction_space == "rank"), **kw_use), dtype=np.float64
                    )
                )
                ws.append(w)
            if self.oblique_prob_boosters_:
                for bst, w in self.oblique_prob_boosters_:
                    cols.append(
                        np.asarray(
                            bst.predict(X_ob, raw_score=(res.prediction_space == "rank"), **kwargs), dtype=np.float64
                        )
                    )
                    ws.append(w)
        for signed_b, w_s in self.signed_magnitude_boosters_:
            cols.append(np.asarray(signed_b.predict(X, raw_score=True, **kwargs), dtype=np.float64))
            ws.append(w_s)
        if rff_m_prob is not None and rff_w_prob != 0.0:
            self._validate_raw_input_width(X)
            rff_cols_prob = getattr(self, "_rff_num_cols", None)
            assert rff_cols_prob is not None
            X_rff_prob = _extract_numeric_for_rff(
                X,
                rff_cols_prob,
                getattr(self, "_promoted_binary_cat_vocabs", None),
                num_positions=getattr(self, "_rff_num_positions", None),
            )
            cols.append(
                rff_m_prob.predict(
                    X_rff_prob,
                    raw_score=(res.prediction_space == "rank"),
                    num_threads=kwargs.get("num_threads"),
                )
            )
            ws.append(rff_w_prob)
        if nt_entries_prob:
            self._validate_raw_input_width(X)
            X_nt_num_p, X_nt_cat_p = _extract_neural_inputs(
                X,
                getattr(self, "_neural_num_cols", ()),
                getattr(self, "_neural_cat_cols", ()),
                getattr(self, "_promoted_binary_cat_vocabs", None),
                getattr(self, "_neural_cat_vocabs", None),
                num_positions=getattr(self, "_neural_num_positions", None),
                cat_positions=getattr(self, "_neural_cat_positions", None),
            )
            for nt_list_prob, nt_w_prob_e in nt_entries_prob:
                cols.append(
                    _predict_neural_models(
                        nt_list_prob,
                        X_nt_num_p,
                        X_nt_cat_p,
                        raw_score=(res.prediction_space == "rank"),
                        num_threads=kwargs.get("num_threads"),
                    )
                )
                ws.append(nt_w_prob_e)
        if not cols:
            if res.prediction_space == "rank":
                return np.full(len(X), 0.5, dtype=np.float64)
            probs = np.full(len(X), float(np.clip(res.intercept, 1e-15, 1.0 - 1e-15)), dtype=np.float64)
        elif res.prediction_space == "rank":
            return _rank_normalize_cols(
                np.column_stack(cols), num_threads=int(kwargs.get("num_threads") or 0)
            ) @ np.asarray(ws, dtype=np.float64)
        else:
            probs = np.clip(
                np.column_stack(cols) @ np.asarray(ws, dtype=np.float64) + res.intercept, 1e-15, 1.0 - 1e-15
            )
        return (np.log(probs / (1.0 - probs)) / sig_scale) if raw_score else probs

    def selected_summary(self) -> List[Dict[str, Any]]:
        """Return per-family OOF metrics, weights, tree counts, and training timings sorted by weight."""
        if self.selection_ is None:
            return []
        rows: List[Dict[str, Any]] = []
        for idx, st in enumerate(self.family_stats_):
            row = dict(st)
            row["weight"] = float(self.selection_.weights[idx])
            rows.append(row)
        rows.sort(key=lambda r: (-r["weight"], r.get("oof_metric", float("inf"))))
        return rows
