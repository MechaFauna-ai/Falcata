# coding: utf-8
"""Diverse-tree GPU ensembling, native C++ ensemble selection, and pruned single-Booster export."""

import copy
import ctypes
import dataclasses
import json
import operator
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .basic import (
    Booster,
    Dataset,
    FalcataError,
    _c_str,
    _ConfigAliases,
    _param_dict_to_str,
    _resolve_device_type,
    _safe_call,
)
from .callback import early_stopping
from .cat_ctr import CatCTRPool, _encode_dataframe_for_ctr
from .compat import PANDAS_INSTALLED, _is_scipy_spmatrix, pd_DataFrame
from .engine import train as _train_booster
from .ensemble import (
    _FOCAL_OBJECTIVES,
    _VALID_METRIC_BINARY_AP,
    _VALID_METRIC_BINARY_FOCAL,
    _VALID_METRIC_BINARY_FOCAL_CALIBRATED,
    _VALID_METRIC_BINARY_LOGLOSS,
    _VALID_METRIC_BINARY_LOGLOSS_CALIBRATED,
    _VALID_METRIC_L2,
    Bags,
    Ensemble,
    GroupKFold,
    _stable_sigmoid,
    _validate_fold_ids_uint8,
    _validate_time_limit_sec,
    eval_oof_loss,
    interleave_by_archetype,
    merge_boosters,
    optimize_binary_threshold,
    rank_normalize_cols,
    select_and_merge_ensemble,
    select_multiclass_ensemble_weights_cv_calibrated,
    train_fold_members,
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
    find_tomek_links_cv,
    imbalance_profile,
)
from .libpath import _LIB
from .neural_tabular import NeuralTabularModel
from .oblique import ObliquePool, compute_missing_summary
from .rff_kernel import RFFKernelModel

__all__ = [
    "ModelSpec",
    "SelectionResult",
    "DiverseEnsemble",
    "default_diverse_specs",
    "imbalanced_diverse_specs",
    "select_ensemble_weights",
]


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
        Optional target transform for regression (``"log1p"``).
    sparse_pruned : bool
        Mask out constant/trivial and ultra-sparse features (missing rate >=
        ``sparse_missing_threshold``) for this family only via native C++
        ``FLC_EnsembleSparseFeatureMask``.
    mask_interactions : bool
        Mask out synthetic pairwise ``FeaturePool`` interaction columns (retaining
        raw features, ``CatCTRPool``, group-by aggregations, frequency encodings,
        row summaries, and sparse SVD) on the shared ``Dataset`` for this family only.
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

    def __post_init__(self) -> None:
        if self.rows is not None and not isinstance(self.rows, (BalancedRUS, BalancedROS, Subsample, Bootstrap)):
            raise TypeError(
                f"ModelSpec.rows must be BalancedRUS, BalancedROS, Subsample, Bootstrap or None, "
                f"got {type(self.rows).__name__}"
            )
        if self.target_transform is not None and self.target_transform not in ("log1p",):
            raise ValueError(f"ModelSpec.target_transform must be None or 'log1p', got {self.target_transform!r}")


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
        for k in ("pred_leaf", "pred_contrib", "num_iteration", "start_iteration")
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
        n_rows = fam_scaled.shape[0]
        if self.l2_top_col_indices and n_rows > 0:
            if PANDAS_INSTALLED and isinstance(X, pd_DataFrame):
                x_top = np.ascontiguousarray(
                    X.iloc[:, self.l2_top_col_indices].to_numpy(dtype=np.float32, na_value=np.nan)
                )
            else:
                x_top = np.ascontiguousarray(np.asarray(X)[:, self.l2_top_col_indices], dtype=np.float32)
        else:
            x_top = np.empty((n_rows, len(self.l2_top_col_indices)), dtype=np.float32)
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
    sample_weight: Optional[np.ndarray] = None,
) -> float:
    return eval_oof_loss(pred, y, task=task, space=space, sample_weight=sample_weight)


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


def _resolve_boosting_kind(base_params: Dict[str, Any], spec_params: Dict[str, Any]) -> str:
    """Resolve canonical boosting type from canonicalized base and spec params."""
    merged = _canonicalize_params(base_params)
    merged.update(_canonicalize_params(spec_params))
    kind = str(merged.get("boosting", "gbdt")).strip().lower()
    if kind == "random_forest":
        return "rf"
    return kind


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
) -> np.ndarray:
    """Evaluate Stage-1 OOF losses across all M candidate families natively in OpenMP C++."""
    oof_arr = np.ascontiguousarray(oof, dtype=np.float64)
    y_arr = np.ascontiguousarray(y, dtype=np.float64).ravel()
    if task == "multiclass":
        if oof_arr.ndim != 3:
            raise ValueError(f"multiclass Stage-1 OOF must be 3-D, got {oof_arr.shape}")
        n_rows, n_models, n_classes = oof_arr.shape
        metric_kind = 4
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


_SPARSE_OBLIQUE_AXIS_ALIASES = frozenset({"sparse_oblique", "sparse-oblique", "oblique"})


def _spec_archetype_id(sp: "ModelSpec", base_params: Dict[str, Any]) -> int:
    """Resolve structural archetype ID from C++ catalog metadata or merged effective config."""
    if sp.archetype is not None:
        return int(sp.archetype)
    merged = _canonicalize_params(base_params)
    merged.update(_canonicalize_params(sp.params))
    aid = 0
    if sp.oblique:
        aid = 5
    elif str(merged.get("split_axis", "")).strip().lower() in _SPARSE_OBLIQUE_AXIS_ALIASES:
        aid = 11
    elif sp.rows is not None or sp.tomek:
        aid = 6
    elif float(merged.get("asl_gamma_neg", 0.0) or 0.0) > 0.0:
        aid = 8
    elif (
        _parse_bool_param(merged.get("is_unbalance", False))
        or float(merged.get("binary_pos_margin", 0.0) or 0.0) > 0.0
        or str(merged.get("objective", "")).strip().lower() in _FOCAL_OBJECTIVES
    ):
        aid = 6
    elif sp.sparse_pruned:
        aid = 7
    elif sp.mask_interactions:
        aid = 10
    elif sp.name.startswith("gbdt_imb_"):
        aid = 9
    elif str(merged.get("tree_growth", "leaf_wise")).strip().lower() == "oblivious":
        aid = 2
    else:
        kind = _resolve_boosting_kind(base_params, sp.params)
        if kind == "dart":
            aid = 3
        elif kind == "rf":
            aid = 4
        elif _parse_bool_param(merged.get("extra_trees", False)):
            aid = 1
    return aid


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
    """Return True if a regression ModelSpec overrides ``objective`` away from ``base_params`` (e.g. ``huber``)."""
    if task != "regression":
        return False
    canon = _canonicalize_params(sp.params)
    if "objective" not in canon or canon["objective"] is None:
        return False
    return _canonical_reg_obj(canon["objective"]) != _canonical_reg_obj(base_params.get("objective", "regression"))


def _validate_hybrid_predict_kwargs(kwargs: Dict[str, Any], *, context: str) -> None:
    unsupported = [
        k
        for k in ("pred_leaf", "pred_contrib", "num_iteration", "start_iteration")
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


def _is_linear_spec(sp: "ModelSpec", base_params: Dict[str, Any]) -> bool:
    canon = _canonicalize_params(sp.params)
    if "linear_tree" in canon and canon["linear_tree"] is not None:
        return _parse_bool_param(canon["linear_tree"])
    canon_base = _canonicalize_params(base_params)
    if "linear_tree" in canon_base and canon_base["linear_tree"] is not None:
        return _parse_bool_param(canon_base["linear_tree"])
    return False


def _is_sparse_oblique_spec(sp: "ModelSpec", base_params: Dict[str, Any]) -> bool:
    canon = _canonicalize_params(sp.params)
    if "split_axis" in canon and canon["split_axis"] is not None:
        return str(canon["split_axis"]).strip().lower() in _SPARSE_OBLIQUE_AXIS_ALIASES
    canon_base = _canonicalize_params(base_params)
    if "split_axis" in canon_base and canon_base["split_axis"] is not None:
        return str(canon_base["split_axis"]).strip().lower() in _SPARSE_OBLIQUE_AXIS_ALIASES
    return False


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


def _base_params_disallow_gbdt_pl(canon_base: Dict[str, Any], default_device_type: str) -> bool:
    """Return True when base_params set any option rejected by linear_split_gain=true in C++ Config."""
    dev = _resolve_diverse_device_type(canon_base.get("device_type", default_device_type))
    mvp = str(canon_base.get("missing_value_policy", "default_direction")).strip().lower()
    dss = str(canon_base.get("data_sample_strategy", "bagging")).strip().lower()
    return (
        int(canon_base.get("num_gpu", 1) or 1) > 1
        or int(canon_base.get("num_machines", 1) or 1) > 1
        or bool(canon_base.get("forcedsplits_filename"))
        or bool(canon_base.get("monotone_constraints"))
        or bool(canon_base.get("interaction_constraints"))
        or _parse_bool_param(canon_base.get("honest", False))
        or int(canon_base.get("trees_per_gradient", 1) or 1) > 1
        or float(canon_base.get("lambda_l1", 0.0) or 0.0) > 0.0
        or float(canon_base.get("path_smooth", 0.0) or 0.0) > 0.0
        or _parse_bool_param(canon_base.get("extra_trees", False))
        or float(canon_base.get("cegb_penalty_split", 0.0) or 0.0) > 0.0
        or bool(canon_base.get("cegb_penalty_feature_lazy"))
        or bool(canon_base.get("cegb_penalty_feature_coupled"))
        or bool(canon_base.get("feature_contri"))
        or (mvp not in ("", "default_direction"))
        or (dev == "cuda" and dss == "goss")
    )


def _base_params_disallow_sparse_oblique(canon_base: Dict[str, Any], default_device_type: str) -> bool:
    """Return True when base_params set any option rejected by split_axis=sparse_oblique in C++ Config."""
    dev = _resolve_diverse_device_type(canon_base.get("device_type", default_device_type))
    mvp = str(canon_base.get("missing_value_policy", "default_direction")).strip().lower()
    era = str(canon_base.get("era_split_mode", "none")).strip().lower()
    qmode = str(canon_base.get("quant_mode", "none")).strip().lower()
    return (
        _parse_bool_param(canon_base.get("linear_tree", False))
        or _parse_bool_param(canon_base.get("zero_as_missing", False))
        or _parse_bool_param(canon_base.get("reg_sqrt", False))
        or str(canon_base.get("tree_mode", "")).strip().lower() == "vector_leaf"
        or str(canon_base.get("tree_growth", "")).strip().lower() == "oblivious"
        or (era not in ("", "none"))
        or bool(canon_base.get("forcedsplits_filename"))
        or bool(canon_base.get("interaction_constraints"))
        or bool(canon_base.get("monotone_constraints"))
        or int(canon_base.get("num_gpu", 1) or 1) > 1
        or int(canon_base.get("num_machines", 1) or 1) > 1
        or bool(canon_base.get("missing_sentinel"))
        or bool(canon_base.get("feature_contri"))
        or float(canon_base.get("cegb_tradeoff", 1.0) or 1.0) != 1.0
        or float(canon_base.get("cegb_penalty_split", 0.0) or 0.0) > 0.0
        or bool(canon_base.get("cegb_penalty_feature_lazy"))
        or bool(canon_base.get("cegb_penalty_feature_coupled"))
        or _parse_bool_param(canon_base.get("extra_trees", False))
        or (_parse_bool_param(canon_base.get("deterministic", False)) and dev not in ("cpu", "metal"))
        or _parse_bool_param(canon_base.get("use_quantized_grad", False))
        or (qmode not in ("", "none"))
        or (mvp not in ("", "default_direction"))
        or _parse_bool_param(canon_base.get("honest", False))
    )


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
        return models[0].predict(X_num, X_cat, raw_score=raw_score, num_threads=num_threads)
    acc = np.asarray(models[0].predict(X_num, X_cat, raw_score=True, num_threads=num_threads), dtype=np.float64).copy()
    for m in models[1:]:
        acc += np.asarray(m.predict(X_num, X_cat, raw_score=True, num_threads=num_threads), dtype=np.float64)
    acc /= float(len(models))
    if not raw_score:
        if models[0].task == "binary":
            return _stable_sigmoid(acc)
        if models[0].task == "multiclass":
            return _softmax_rows_stable(acc)
    return acc


def _softmax_rows_stable(logits: np.ndarray) -> np.ndarray:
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
    oof_raw: np.ndarray,
    y: np.ndarray,
    *,
    task: str = "binary",
    method: str = "nn_ridge",
    fold_ids: Optional[np.ndarray] = None,
    alphas: Optional[Sequence[float]] = None,
    top_k: int = 5,
    caruana_steps: int = 50,
    fit_intercept: bool = True,
    sample_weight: Optional[np.ndarray] = None,
    num_threads: int = 0,
) -> SelectionResult:
    """Select non-negative ensemble weights and optional intercept from an ``(N, M)`` raw OOF matrix.

    Delegates all selection methods natively to C++ ``FLC_EnsembleSelectAndMerge``. For regression
    selectors other than ``"mean"``, candidate columns whose positive-weight OOF predictions
    extrapolate beyond ``[y_min - 1.5 * span, y_max + 1.5 * span]`` are excluded whenever at least
    one well-behaved candidate remains (matching :meth:`DiverseEnsemble.select`).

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
    """
    t0 = time.perf_counter()
    X_raw = np.ascontiguousarray(oof_raw, dtype=np.float64)
    y_arr = np.ascontiguousarray(y, dtype=np.float64).ravel()
    if X_raw.ndim != 2 or X_raw.shape[0] != y_arr.shape[0]:
        raise ValueError(f"oof_raw shape {X_raw.shape} incompatible with y shape {y_arr.shape}")
    if X_raw.shape[0] <= 0:
        raise ValueError("oof_raw must have at least 1 row")
    if X_raw.shape[1] <= 0:
        raise ValueError("oof_raw must have at least 1 candidate column")
    if task not in ("binary", "regression"):
        raise ValueError(f"task must be 'binary' or 'regression', got {task!r}")
    if method in _BINARY_ONLY_SELECTOR_METHODS and task != "binary":
        raise ValueError(f"method={method!r} is only valid for binary classification")

    sw_arr: Optional[np.ndarray] = None
    if sample_weight is not None:
        sw_arr = np.ascontiguousarray(sample_weight, dtype=np.float64).ravel()
        if sw_arr.shape[0] != y_arr.shape[0]:
            raise ValueError(f"sample_weight length ({sw_arr.shape[0]}) != n_rows ({y_arr.shape[0]})")
        if not np.all(np.isfinite(sw_arr)) or np.any(sw_arr < 0.0) or not (float(np.sum(sw_arr)) > 0.0):
            raise ValueError("sample_weight must be finite, non-negative, and have positive sum")

    fids_u8: Optional[np.ndarray] = _validate_fold_ids_uint8(fold_ids, y_arr.shape[0]) if fold_ids is not None else None
    fids_arg: Optional[np.ndarray] = fids_u8 if (fids_u8 is not None and fids_u8.size > 0) else None

    native = select_and_merge_ensemble(
        X_raw,
        y_arr,
        task=task,
        method=method,
        fold_ids=fids_arg,
        alphas=alphas,
        top_k=max(1, min(int(top_k), int(X_raw.shape[1]))),
        caruana_steps=caruana_steps,
        fit_intercept=fit_intercept,
        sample_weight=sw_arr,
        num_threads=num_threads,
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
        device_type: str = "cuda",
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
    ):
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
        self._l2_rff_pos: Optional[int] = None
        self._l2_neural_pos: Optional[int] = None
        self.timings_: Dict[str, Any] = {}
        self.family_stats_: List[Dict[str, Any]] = []
        self.total_trees_trained_: int = 0
        self.selected_trees_: int = 0

    def _resolved_oblique_density(self, n_num_cols: int) -> Union[float, Tuple[float, ...]]:
        cap = float(n_num_cols)
        if isinstance(self.oblique_density, tuple):
            clamped = tuple(max(1.0, min(d, cap)) for d in self.oblique_density)
            # Collapse duplicates if n_num_cols is tiny (e.g. 2 numeric columns).
            dedup: List[float] = []
            for d in clamped:
                if d not in dedup:
                    dedup.append(d)
            return dedup[0] if len(dedup) == 1 else tuple(dedup)
        return max(1.0, min(float(self.oblique_density), cap))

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
        if (
            n_rows >= 500
            and (self._n_raw_features or 0) >= 30
            and self.sparse_gain_threshold < self.sparse_missing_threshold
        ):
            return self.sparse_gain_threshold
        return 1.0

    def _should_apply_cat_ctr(self, cat_idx: List[int], cards: List[int]) -> bool:
        if not cat_idx or self.cat_ctr is False:
            return False
        if self.cat_ctr is True:
            return True
        max_card = max(cards) if cards else 0
        sum_card = sum(cards)
        return max_card >= 16 or (len(cat_idx) >= 2 and sum_card >= 32)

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
                    columns=[
                        f"__dt_{cname}_days",
                        f"__dt_{cname}_year",
                        f"__dt_{cname}_month",
                        f"__dt_{cname}_day",
                        f"__dt_{cname}_dow",
                        f"__dt_{cname}_doy",
                    ],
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

    def _fit_parse_datetimes(self, X: Any, base_params: Dict[str, Any]) -> Any:
        """Detect string/categorical datetime columns via native C++ FLC_ParseDatetimeStrings and expand to numerics."""
        self._datetime_specs = []
        self._datetime_input_columns = []
        self.datetime_cols_parsed_ = []
        if self.parse_datetimes is False or (self.parse_datetimes == "auto" and self.compression is not None):
            return X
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

    def transform_features(self, X: Any) -> Any:
        """Transform raw input ``X`` into the unified feature space expected by :meth:`to_booster`."""
        X = self._apply_parse_datetimes(X)
        X_cur = (
            self.cat_ctr_pool_.transform(X, copy_orig=True, dtype=np.float32) if self.cat_ctr_pool_ is not None else X
        )
        fp_pool = getattr(self, "feature_pool_", None)
        if fp_pool is not None:
            X_cur = fp_pool.transform(X_cur, copy_orig=True, dtype=np.float32)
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
        dev = "cpu" if _resolve_diverse_device_type(self.device_type) in ("cpu", "metal") else "auto"
        keep, exempt, _, _ = find_tomek_links_cv(
            X_num, y_arr, fold_ids, standardize=True, remove="majority", device=dev
        )
        self.tomek_rows_removed_ = int(np.sum(keep == 0))
        return keep, exempt

    def _interleave_positions_by_archetype(self, spec_indices: List[int], base_params: Dict[str, Any]) -> List[int]:
        """Round-robin interleave spec positions across model archetypes (placing slow DART last) via C++."""
        if not spec_indices:
            return []
        arch_ids = [_spec_archetype_id(self.specs_[si], base_params) for si in spec_indices]
        is_dart = [_resolve_boosting_kind(base_params, self.specs_[si].params) == "dart" for si in spec_indices]
        return interleave_by_archetype(arch_ids, is_deferred=is_dart)

    def _train_group(
        self,
        group_indices: List[int],
        ds: Dataset,
        X_raw_data: Any,
        fold_ids: np.ndarray,
        base_params: Dict[str, Any],
        spec_feature_masks: Optional[Dict[int, np.ndarray]] = None,
        tomek_keep: Optional[np.ndarray] = None,
        tomek_exempt: Optional[np.ndarray] = None,
        seed_offset: int = 0,
        time_limit: Optional[float] = None,
        fold_datasets: Optional[Sequence[Dataset]] = None,
    ) -> Tuple[List[List[Booster]], np.ndarray, List[Dict[str, Any]]]:
        """Train all ModelSpecs sharing ONE constructed GPU Dataset (or per-fold nested CatCTR Datasets).

        In ``batch_mode="all_at_once"`` (default), all standard, oblique, RF/ERT/DART, Focal, Tomek,
        RUS/ROS, and ``is_unbalance`` families pack into a SINGLE native ``Ensemble.fit`` call with
        per-member early-stopping patience, per-member calibrated validation metrics, and per-member
        CV-clean Tomek gating — zero redundant ``CUDARowData`` rebuilds and full GPU slot saturation.
        When ``fold_datasets`` is provided (strictly nested fold-clean CatCTR), each outer fold ``f``
        batches all families in ONE native ``Ensemble.fit`` call on ``fold_datasets[f]``.
        """
        n_rows = ds.num_data()
        n_grp = len(group_indices)
        oof_grp = np.full((n_rows, n_grp), np.nan, dtype=np.float64)
        boosters_grp: List[List[Booster]] = [[] for _ in range(n_grp)]
        stats_grp: List[Dict[str, Any]] = [
            {"name": self.specs_[si].name, "train_s": 0.0, "trees_trained": 0, "effective_trees": 0}
            for si in group_indices
        ]
        grp_deadline: Optional[float] = (time.perf_counter() + float(time_limit)) if time_limit is not None else None

        if fold_datasets is not None:
            if self.batch_mode == "by_family" or n_grp == 1:
                for pos, spec_idx in enumerate(group_indices):
                    sp = self.specs_[spec_idx]
                    t0 = time.perf_counter()
                    fam_params = dict(base_params)
                    fam_params.update(_canonicalize_params(sp.params))
                    rounds = sp.num_boost_round if sp.num_boost_round is not None else self.num_boost_round
                    es = (
                        sp.early_stopping_rounds if sp.early_stopping_rounds is not None else self.early_stopping_rounds
                    )
                    if _resolve_boosting_kind(base_params, sp.params) in ("rf", "dart"):
                        es = 0
                    fam_mask_row: Optional[np.ndarray] = (
                        spec_feature_masks[spec_idx][None, :]
                        if (spec_feature_masks is not None and spec_idx in spec_feature_masks)
                        else None
                    )
                    vmk = _member_valid_metric_kind(self.task, sp, fam_params, selector=self.selector)
                    use_tomek = bool(sp.tomek and tomek_keep is not None)
                    fam_bsts: List[Booster] = []
                    trees_trained_fam = 0
                    peak_vram_fam = 0.0
                    for f in range(self.nfold_):
                        rem_f_bf: Optional[float] = None
                        if grp_deadline is not None:
                            rem_left_bf = grp_deadline - time.perf_counter()
                            if rem_left_bf <= 0.0:
                                self.time_limit_reached_ = True
                                break
                            rem_f_bf = rem_left_bf / float(max(1, self.nfold_ - f))
                        mem_seed = self.seed + seed_offset + spec_idx * 100 + f
                        ov_bf = {
                            "num_iterations": rounds,
                            "bagging_seed": mem_seed,
                            "extra_seed": mem_seed,
                            "feature_fraction_seed": mem_seed,
                            "drop_seed": mem_seed,
                        }
                        ens_bf = Ensemble(
                            params=fam_params,
                            members=[ov_bf],
                            num_boost_round=rounds,
                        ).fit(
                            fold_datasets[f],
                            fold_ids=fold_ids,
                            member_fold_ids=[f],
                            member_feature_masks=fam_mask_row,
                            member_oof_groups=[0],
                            member_rows=[sp.rows],
                            member_seeds=[mem_seed],
                            member_apply_base_row_mult=[1] if use_tomek else None,
                            member_early_stopping_rounds=[es],
                            member_valid_metric_kinds=[vmk],
                            base_row_mult=tomek_keep if use_tomek else None,
                            base_row_mult_exempt_fold=tomek_exempt if use_tomek else None,
                            early_stopping_rounds=0,
                            early_stopping_mode="per_fold",
                            return_oof=True,
                            oof_raw_score=True,
                            collect_valid_metrics=False,
                            time_limit=rem_f_bf,
                        )
                        if ens_bf.time_limit_reached_:
                            self.time_limit_reached_ = True
                        assert ens_bf.oof_predictions_ is not None
                        oof_bf = ens_bf.oof_predictions_
                        va_mask_bf = fold_ids == f
                        oof_grp[va_mask_bf, pos] = oof_bf[va_mask_bf] if oof_bf.ndim == 1 else oof_bf[0, va_mask_bf]
                        fam_bsts.append(ens_bf.boosters_[0])
                        trees_trained_fam += int(ens_bf.cost_report().get("total_trees_trained", 0))
                        peak_vram_fam = max(peak_vram_fam, float(ens_bf.cost_report().get("peak_vram_mb", 0.0)))
                    dt_bf = time.perf_counter() - t0
                    boosters_grp[pos] = fam_bsts
                    n_trees_eff_bf = sum(b.best_iteration if b.best_iteration > 0 else b.num_trees() for b in fam_bsts)
                    stats_grp[pos] = {
                        "name": sp.name,
                        "imbalance": _describe_imbalance(sp, fam_params),
                        "boosting": fam_params.get("boosting", "gbdt"),
                        "extra_trees": bool(fam_params.get("extra_trees", False)),
                        "oblique": sp.oblique,
                        "train_s": float(dt_bf),
                        "trees_trained": int(trees_trained_fam or n_trees_eff_bf),
                        "effective_trees": int(n_trees_eff_bf),
                        "trees_per_sec": float((trees_trained_fam or n_trees_eff_bf) / max(dt_bf, 1e-9)),
                        "peak_vram_mb": peak_vram_fam,
                    }
                return boosters_grp, oof_grp, stats_grp
            if time_limit is not None and n_grp > 2:
                exec_pos_order = self._interleave_positions_by_archetype(group_indices, base_params)
            else:
                exec_pos_order = list(range(n_grp))
            total_wall_s = 0.0
            total_trees_acc = 0
            peak_vram_acc = 0.0
            for f in range(self.nfold_):
                rem_f: Optional[float] = None
                if grp_deadline is not None:
                    rem_left = grp_deadline - time.perf_counter()
                    if rem_left <= 0.0:
                        self.time_limit_reached_ = True
                        break
                    rem_f = rem_left / float(max(1, self.nfold_ - f))
                member_dicts_f: List[Dict[str, Any]] = []
                member_fids_f: List[int] = []
                member_oof_grps_f: List[int] = []
                member_rows_f: List[Optional[RowPolicy]] = []
                member_row_seeds_f: List[int] = []
                member_apply_base_f: List[int] = []
                member_es_rounds_f: List[int] = []
                member_vmks_f: List[int] = []
                member_masks_f: List[np.ndarray] = []
                max_rounds_f = 1
                any_tomek_f = False
                for pos in exec_pos_order:
                    si = group_indices[pos]
                    sp = self.specs_[si]
                    boosting_kind = _resolve_boosting_kind(base_params, sp.params)
                    if boosting_kind in ("rf", "dart"):
                        eff_es = 0
                    else:
                        sp_es = sp.early_stopping_rounds
                        eff_es = max(0, int(sp_es if sp_es is not None else self.early_stopping_rounds))
                    fam_params = dict(base_params)
                    fam_params.update(_canonicalize_params(sp.params))
                    vmk = _member_valid_metric_kind(self.task, sp, fam_params, selector=self.selector)
                    use_tomek = bool(sp.tomek and tomek_keep is not None)
                    if use_tomek:
                        any_tomek_f = True
                    r_sp = sp.num_boost_round if sp.num_boost_round is not None else self.num_boost_round
                    max_rounds_f = max(max_rounds_f, r_sp)
                    ov = _canonicalize_params(sp.params)
                    ov["num_iterations"] = r_sp
                    mem_seed = self.seed + seed_offset + si * 100 + f
                    ov.setdefault("bagging_seed", mem_seed)
                    ov.setdefault("extra_seed", mem_seed)
                    ov.setdefault("feature_fraction_seed", mem_seed)
                    ov.setdefault("drop_seed", mem_seed)
                    member_dicts_f.append(ov)
                    member_fids_f.append(f)
                    member_oof_grps_f.append(pos)
                    member_rows_f.append(sp.rows)
                    member_row_seeds_f.append(mem_seed)
                    member_apply_base_f.append(1 if use_tomek else 0)
                    member_es_rounds_f.append(eff_es)
                    member_vmks_f.append(vmk)
                    if spec_feature_masks is not None and si in spec_feature_masks:
                        member_masks_f.append(spec_feature_masks[si])
                wave_masks_f = (
                    np.ascontiguousarray(np.vstack(member_masks_f), dtype=np.uint8)
                    if member_masks_f and len(member_masks_f) == len(member_dicts_f)
                    else None
                )
                t_f = time.perf_counter()
                ens_f = Ensemble(
                    params=dict(base_params),
                    members=member_dicts_f,
                    pack="bucketed",
                    num_boost_round=max_rounds_f,
                ).fit(
                    fold_datasets[f],
                    fold_ids=fold_ids,
                    member_fold_ids=member_fids_f,
                    member_feature_masks=wave_masks_f,
                    member_oof_groups=member_oof_grps_f,
                    member_rows=member_rows_f,
                    member_seeds=member_row_seeds_f,
                    member_apply_base_row_mult=member_apply_base_f if any_tomek_f else None,
                    member_early_stopping_rounds=member_es_rounds_f,
                    member_valid_metric_kinds=member_vmks_f,
                    base_row_mult=tomek_keep if any_tomek_f else None,
                    base_row_mult_exempt_fold=tomek_exempt if any_tomek_f else None,
                    early_stopping_rounds=0,
                    early_stopping_mode="per_fold",
                    return_oof=True,
                    oof_raw_score=True,
                    collect_valid_metrics=False,
                    time_limit=rem_f,
                )
                if ens_f.time_limit_reached_:
                    self.time_limit_reached_ = True
                total_wall_s += time.perf_counter() - t_f
                if ens_f.oof_predictions_ is None:
                    raise FalcataError("Expected native OOF predictions from Ensemble.fit(return_oof=True).")
                oof_f = ens_f.oof_predictions_
                va_mask = fold_ids == f
                total_trees_acc += int(ens_f.cost_report().get("total_trees_trained", 0))
                peak_vram_acc = max(peak_vram_acc, float(ens_f.cost_report().get("peak_vram_mb", 0.0)))
                for exec_idx, pos in enumerate(exec_pos_order):
                    boosters_grp[pos].append(ens_f.boosters_[exec_idx])
                    if oof_f.ndim == 1:
                        oof_grp[va_mask, pos] = oof_f[va_mask]
                    else:
                        oof_grp[va_mask, pos] = oof_f[pos, va_mask]
            for pos in exec_pos_order:
                si = group_indices[pos]
                sp = self.specs_[si]
                fam_params = dict(base_params)
                fam_params.update(_canonicalize_params(sp.params))
                fam_bsts = boosters_grp[pos]
                n_trees_eff = sum(b.best_iteration if b.best_iteration > 0 else b.num_trees() for b in fam_bsts)
                n_trees_all = sum(b.num_trees() for b in fam_bsts)
                stats_grp[pos] = {
                    "name": sp.name,
                    "imbalance": _describe_imbalance(sp, fam_params),
                    "boosting": fam_params.get("boosting", "gbdt"),
                    "extra_trees": bool(fam_params.get("extra_trees", False)),
                    "oblique": sp.oblique,
                    "train_s": float(total_wall_s / max(1, n_grp)),
                    "batch_wall_s": float(total_wall_s),
                    "oof_predict_s": 0.0,
                    "trees_trained": int(n_trees_all),
                    "effective_trees": int(n_trees_eff),
                    "trees_per_sec": float((total_trees_acc or n_trees_all) / max(total_wall_s, 1e-9)),
                    "peak_vram_mb": peak_vram_acc,
                }
            return boosters_grp, oof_grp, stats_grp

        if self.batch_mode == "by_family" or n_grp == 1:
            for pos, spec_idx in enumerate(group_indices):
                sp = self.specs_[spec_idx]
                rem_fam: Optional[float] = None
                if grp_deadline is not None:
                    rem_fam = grp_deadline - time.perf_counter()
                    if rem_fam <= 0.0:
                        self.time_limit_reached_ = True
                        break
                t0 = time.perf_counter()
                fam_params = dict(base_params)
                fam_params.update(_canonicalize_params(sp.params))
                rounds = sp.num_boost_round if sp.num_boost_round is not None else self.num_boost_round
                es = sp.early_stopping_rounds if sp.early_stopping_rounds is not None else self.early_stopping_rounds
                if _resolve_boosting_kind(base_params, sp.params) in ("rf", "dart"):
                    es = 0
                fam_masks: Optional[np.ndarray] = None
                if spec_feature_masks is not None and spec_idx in spec_feature_masks:
                    fam_masks = np.broadcast_to(
                        spec_feature_masks[spec_idx][None, :],
                        (self.nfold_, spec_feature_masks[spec_idx].shape[0]),
                    )
                vmk = _member_valid_metric_kind(self.task, sp, fam_params, selector=self.selector)
                use_tomek = bool(sp.tomek and tomek_keep is not None)
                ens = Ensemble(
                    params=fam_params,
                    members=Bags(k=self.nfold_, base_seed=self.seed + seed_offset + spec_idx * 100),
                    num_boost_round=rounds,
                ).fit(
                    ds,
                    fold_ids=fold_ids,
                    member_feature_masks=fam_masks,
                    member_rows=[sp.rows] * self.nfold_,
                    member_valid_metric_kinds=[vmk] * self.nfold_,
                    base_row_mult=tomek_keep if use_tomek else None,
                    base_row_mult_exempt_fold=tomek_exempt if use_tomek else None,
                    early_stopping_rounds=es,
                    early_stopping_mode="per_fold",
                    return_oof=True,
                    oof_raw_score=True,
                    collect_valid_metrics=False,
                    time_limit=rem_fam,
                )
                if ens.time_limit_reached_:
                    self.time_limit_reached_ = True
                dt = time.perf_counter() - t0
                assert ens.oof_predictions_ is not None
                oof_grp[:, pos] = ens.oof_predictions_
                boosters_grp[pos] = ens.boosters_
                n_trees_fam = sum(b.best_iteration if b.best_iteration > 0 else b.num_trees() for b in ens.boosters_)
                stats_grp[pos] = {
                    "name": sp.name,
                    "imbalance": _describe_imbalance(sp, fam_params),
                    "boosting": fam_params.get("boosting", "gbdt"),
                    "extra_trees": bool(fam_params.get("extra_trees", False)),
                    "oblique": sp.oblique,
                    "train_s": float(dt),
                    "trees_trained": int(ens.cost_report().get("total_trees_trained", n_trees_fam)),
                    "effective_trees": int(n_trees_fam),
                    "trees_per_sec": float(ens.cost_report().get("total_trees_trained", n_trees_fam) / max(dt, 1e-9)),
                    "peak_vram_mb": float(ens.cost_report().get("peak_vram_mb", 0.0)),
                }
            return boosters_grp, oof_grp, stats_grp

        # batch_mode == "all_at_once": pack EVERY family x nfold into ONE SINGLE native Ensemble call!
        # When time_limit is set, round-robin interleave execution order across family archetypes while
        # preserving exact per-spec RNG seeds so any mid-run deadline leaves a diverse trained subset.
        if time_limit is not None and n_grp > 2:
            exec_pos_order = self._interleave_positions_by_archetype(group_indices, base_params)
        else:
            exec_pos_order = list(range(n_grp))

        member_dicts: List[Dict[str, Any]] = []
        member_fids: List[int] = []
        member_oof_grps: List[int] = []
        member_rows: List[Optional[RowPolicy]] = []
        member_row_seeds: List[int] = []
        member_apply_base: List[int] = []
        member_es_rounds: List[int] = []
        member_vmks: List[int] = []
        member_masks_list: List[np.ndarray] = []
        max_rounds = 1
        any_tomek_used = False

        for pos in exec_pos_order:
            si = group_indices[pos]
            sp = self.specs_[si]
            boosting_kind = _resolve_boosting_kind(base_params, sp.params)
            if boosting_kind in ("rf", "dart"):
                eff_es = 0
            else:
                sp_es = sp.early_stopping_rounds
                eff_es = max(0, int(sp_es if sp_es is not None else self.early_stopping_rounds))
            fam_params = dict(base_params)
            fam_params.update(_canonicalize_params(sp.params))
            vmk = _member_valid_metric_kind(self.task, sp, fam_params, selector=self.selector)
            use_tomek = bool(sp.tomek and tomek_keep is not None)
            if use_tomek:
                any_tomek_used = True
            r_sp = sp.num_boost_round if sp.num_boost_round is not None else self.num_boost_round
            max_rounds = max(max_rounds, r_sp)
            for f in range(self.nfold_):
                ov = _canonicalize_params(sp.params)
                ov["num_iterations"] = r_sp
                mem_seed = self.seed + seed_offset + si * 100 + f
                ov.setdefault("bagging_seed", mem_seed)
                ov.setdefault("extra_seed", mem_seed)
                ov.setdefault("feature_fraction_seed", mem_seed)
                ov.setdefault("drop_seed", mem_seed)
                member_dicts.append(ov)
                member_fids.append(f)
                member_oof_grps.append(pos)
                member_rows.append(sp.rows)
                # Same row-sampling seed as by_family mode (Bags(base_seed=seed + seed_offset + 100 * spec) member f).
                member_row_seeds.append(mem_seed)
                member_apply_base.append(1 if use_tomek else 0)
                member_es_rounds.append(eff_es)
                member_vmks.append(vmk)
                if spec_feature_masks is not None and si in spec_feature_masks:
                    member_masks_list.append(spec_feature_masks[si])

        wave_feature_masks = (
            np.ascontiguousarray(np.vstack(member_masks_list), dtype=np.uint8)
            if member_masks_list and len(member_masks_list) == len(member_dicts)
            else None
        )

        t0 = time.perf_counter()
        ens = Ensemble(
            params=dict(base_params),
            members=member_dicts,
            pack="bucketed",
            num_boost_round=max_rounds,
        ).fit(
            ds,
            fold_ids=fold_ids,
            member_fold_ids=member_fids,
            member_feature_masks=wave_feature_masks,
            member_oof_groups=member_oof_grps,
            member_rows=member_rows,
            member_seeds=member_row_seeds,
            member_apply_base_row_mult=member_apply_base if any_tomek_used else None,
            member_early_stopping_rounds=member_es_rounds,
            member_valid_metric_kinds=member_vmks,
            base_row_mult=tomek_keep if any_tomek_used else None,
            base_row_mult_exempt_fold=tomek_exempt if any_tomek_used else None,
            early_stopping_rounds=0,
            early_stopping_mode="per_fold",
            return_oof=True,
            oof_raw_score=True,
            collect_valid_metrics=False,
            time_limit=time_limit,
        )
        if ens.time_limit_reached_:
            self.time_limit_reached_ = True
        dt_train = time.perf_counter() - t0
        if ens.oof_predictions_ is None:
            raise FalcataError("Expected native 2-D OOF predictions from Ensemble.fit(return_oof=True).")
        oof_2d = ens.oof_predictions_
        total_trees_report = ens.cost_report().get("total_trees_trained", 0)
        peak_vram_mb = float(ens.cost_report().get("peak_vram_mb", 0.0))
        for exec_idx, pos in enumerate(exec_pos_order):
            si = group_indices[pos]
            sp = self.specs_[si]
            fam_params = dict(base_params)
            fam_params.update(_canonicalize_params(sp.params))
            fam_bsts = ens.boosters_[exec_idx * self.nfold_ : (exec_idx + 1) * self.nfold_]
            boosters_grp[pos] = fam_bsts
            oof_grp[:, pos] = oof_2d[pos]
            n_trees_eff = sum(b.best_iteration if b.best_iteration > 0 else b.num_trees() for b in fam_bsts)
            n_trees_all = sum(b.num_trees() for b in fam_bsts)
            stats_grp[pos] = {
                "name": sp.name,
                "imbalance": _describe_imbalance(sp, fam_params),
                "boosting": fam_params.get("boosting", "gbdt"),
                "extra_trees": bool(fam_params.get("extra_trees", False)),
                "oblique": sp.oblique,
                "train_s": float(dt_train / max(1, n_grp)),
                "batch_wall_s": float(dt_train),
                "oof_predict_s": 0.0,
                "trees_trained": int(n_trees_all),
                "effective_trees": int(n_trees_eff),
                "trees_per_sec": float((total_trees_report or n_trees_all) / max(dt_train, 1e-9)),
                "peak_vram_mb": peak_vram_mb,
            }

        return boosters_grp, oof_grp, stats_grp

    def _train_multiclass_native(
        self,
        spec_indices: List[int],
        ds_unified: Dataset,
        fids: np.ndarray,
        base_params: Dict[str, Any],
        *,
        spec_feature_masks: Optional[Dict[int, np.ndarray]] = None,
        seed_offset: int = 0,
        time_limit: Optional[float] = None,
        fold_datasets: Optional[Sequence[Dataset]] = None,
    ) -> Tuple[List[List[Booster]], np.ndarray, List[Dict[str, Any]]]:
        """Train all multiclass families across all CV folds via native C++ ``FLC_EnsembleTrainFoldMembersEx2``."""
        n_grp = len(spec_indices)
        n_feat = ds_unified.num_feature()
        has_masks = spec_feature_masks is not None
        ones_mask = np.ones(n_feat, dtype=np.uint8) if has_masks else None

        if time_limit is not None and n_grp > 2:
            mc_exec_order = self._interleave_positions_by_archetype(spec_indices, base_params)
        else:
            mc_exec_order = list(range(n_grp))

        if fold_datasets is not None:
            n_rows_mc = ds_unified.num_data()
            oof_mc = np.full((n_rows_mc, n_grp, self.num_class_), np.nan, dtype=np.float64)
            boosters_mc: List[List[Booster]] = [[] for _ in range(n_grp)]
            mc_deadline = (time.perf_counter() + float(time_limit)) if time_limit is not None else None
            total_mc_s = 0.0
            for fold in range(self.nfold_):
                rem_mc_f: Optional[float] = None
                if mc_deadline is not None:
                    rem_left_mc = mc_deadline - time.perf_counter()
                    if rem_left_mc <= 0.0:
                        self.time_limit_reached_ = True
                        break
                    rem_mc_f = rem_left_mc / float(max(1, self.nfold_ - fold))
                ovs_f: List[Dict[str, Any]] = []
                fids_f: List[int] = []
                iters_f: List[int] = []
                es_f: List[int] = []
                grps_f: List[int] = []
                masks_f: List[np.ndarray] = []
                for grp_pos in mc_exec_order:
                    si = spec_indices[grp_pos]
                    sp = self.specs_[si]
                    ov = _canonicalize_params(dict(sp.params))
                    ov.setdefault("seed", self.seed + seed_offset + si * 1009 + fold * 31)
                    ovs_f.append(ov)
                    fids_f.append(fold)
                    iters_f.append(self.num_boost_round if sp.num_boost_round is None else int(sp.num_boost_round))
                    es_f.append(
                        self.early_stopping_rounds
                        if sp.early_stopping_rounds is None
                        else int(sp.early_stopping_rounds)
                    )
                    grps_f.append(grp_pos)
                    if has_masks:
                        assert spec_feature_masks is not None
                        assert ones_mask is not None
                        masks_f.append(spec_feature_masks.get(si, ones_mask))
                t_f_mc = time.perf_counter()
                out_f = train_fold_members(
                    train_set=fold_datasets[fold],
                    base_params=base_params,
                    member_overrides=ovs_f,
                    member_fold_ids=fids_f,
                    member_max_iterations=iters_f,
                    member_early_stopping_rounds=es_f,
                    member_feature_masks=(
                        np.ascontiguousarray(np.vstack(masks_f), dtype=np.uint8) if has_masks else None
                    ),
                    member_oof_groups=grps_f,
                    num_oof_groups=n_grp,
                    fold_ids=fids,
                    num_boost_round=max(iters_f) if iters_f else self.num_boost_round,
                    early_stopping_rounds=self.early_stopping_rounds,
                    return_oof=True,
                    time_limit=rem_mc_f,
                )
                total_mc_s += time.perf_counter() - t_f_mc
                if out_f.get("time_limit_reached", False):
                    self.time_limit_reached_ = True
                va_mask_mc = fids == fold
                oof_f_mc = out_f["oof_predictions"]
                assert oof_f_mc is not None
                for exec_i, grp_pos in enumerate(mc_exec_order):
                    boosters_mc[grp_pos].append(out_f["boosters"][exec_i])
                    oof_mc[va_mask_mc, grp_pos, :] = oof_f_mc[va_mask_mc, grp_pos, :]
            stats_mc: List[Dict[str, Any]] = []
            for grp_pos in range(n_grp):
                si = spec_indices[grp_pos]
                sp = self.specs_[si]
                fam_bsts = boosters_mc[grp_pos]
                n_all = sum(b.num_trees() for b in fam_bsts)
                n_eff = sum(b.best_iteration if b.best_iteration > 0 else b.num_trees() for b in fam_bsts)
                fam_p = dict(base_params)
                fam_p.update(_canonicalize_params(sp.params))
                stats_mc.append(
                    {
                        "name": sp.name,
                        "imbalance": "standard",
                        "boosting": fam_p.get("boosting", "gbdt"),
                        "extra_trees": bool(fam_p.get("extra_trees", False)),
                        "oblique": sp.oblique,
                        "train_s": float(total_mc_s / max(1, n_grp)),
                        "batch_wall_s": float(total_mc_s),
                        "trees_trained": int(n_all),
                        "effective_trees": int(n_eff),
                        "trees_per_sec": float(n_all / max(total_mc_s, 1e-9)),
                        "peak_vram_mb": 0.0,
                    }
                )
            return boosters_mc, oof_mc, stats_mc

        overrides: List[Dict[str, Any]] = []
        m_fids: List[int] = []
        m_iters: List[int] = []
        m_es: List[int] = []
        m_groups: List[int] = []
        mask_rows: List[np.ndarray] = []

        for grp_pos in mc_exec_order:
            si = spec_indices[grp_pos]
            sp = self.specs_[si]
            sp_params = _canonicalize_params(dict(sp.params))
            sp_iters = self.num_boost_round if sp.num_boost_round is None else int(sp.num_boost_round)
            sp_es = self.early_stopping_rounds if sp.early_stopping_rounds is None else int(sp.early_stopping_rounds)
            for fold in range(self.nfold_):
                ov = dict(sp_params)
                ov.setdefault("seed", self.seed + seed_offset + si * 1009 + fold * 31)
                overrides.append(ov)
                m_fids.append(fold)
                m_iters.append(sp_iters)
                m_es.append(sp_es)
                m_groups.append(grp_pos)
                if has_masks:
                    assert spec_feature_masks is not None
                    assert ones_mask is not None
                    mask_rows.append(spec_feature_masks.get(si, ones_mask))

        t0 = time.perf_counter()
        out = train_fold_members(
            train_set=ds_unified,
            base_params=base_params,
            member_overrides=overrides,
            member_fold_ids=m_fids,
            member_max_iterations=m_iters,
            member_early_stopping_rounds=m_es,
            member_oof_groups=m_groups,
            num_oof_groups=n_grp,
            fold_ids=fids,
            num_boost_round=self.num_boost_round,
            early_stopping_rounds=self.early_stopping_rounds,
            num_classes=self.num_class_,
            member_feature_masks=np.vstack(mask_rows) if has_masks else None,
            return_oof=True,
            time_limit=time_limit,
        )
        if out.get("time_limit_reached", False):
            self.time_limit_reached_ = True
        dt_train = float(time.perf_counter() - t0)
        all_bsts: List[Booster] = out["boosters"]
        oof_grp = out["oof_predictions"]
        assert oof_grp is not None

        boosters_grp: List[List[Booster]] = [[] for _ in range(n_grp)]
        stats_grp: List[Dict[str, Any]] = [{} for _ in range(n_grp)]
        k_off = 0
        for grp_pos in mc_exec_order:
            si = spec_indices[grp_pos]
            sp = self.specs_[si]
            fam_bsts = all_bsts[k_off : k_off + self.nfold_]
            k_off += self.nfold_
            boosters_grp[grp_pos] = fam_bsts
            n_trees_all = sum(b.num_trees() for b in fam_bsts)
            n_trees_eff = sum(
                (b.best_iteration * self.num_class_) if b.best_iteration > 0 else b.num_trees() for b in fam_bsts
            )
            stats_grp[grp_pos] = {
                "name": sp.name,
                "oblique": bool(sp.oblique),
                "train_s": float(dt_train / max(1, n_grp)),
                "batch_wall_s": float(dt_train),
                "oof_predict_s": 0.0,
                "trees_trained": int(n_trees_all),
                "effective_trees": int(n_trees_eff),
                "trees_per_sec": float(n_trees_all / max(dt_train, 1e-9)),
                "peak_vram_mb": 0.0,
            }
        return boosters_grp, oof_grp, stats_grp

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
        y_arr = np.asarray(y, dtype=np.float32).ravel()
        n_rows = y_arr.shape[0]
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
            base_params.setdefault("objective", "binary" if self.task == "binary" else "regression")
        eff_device = _resolve_diverse_device_type(self.device_type)
        if "device_type" in base_params and str(base_params["device_type"]).strip().lower() == "auto":
            base_params["device_type"] = eff_device
        base_params.setdefault("device_type", eff_device)
        self.effective_device_type_ = _resolve_diverse_device_type(base_params["device_type"])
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
            if self.task == "binary" and n_rows > 0
            else None
        )
        self.minority_rate_ = profile.minority_rate if profile is not None else None
        self.imbalance_applied_ = self.task == "binary" and (
            self.imbalance is True or (self.imbalance == "auto" and profile is not None and profile.is_imbalanced)
        )
        if self.imbalance_applied_ and "tail_bin_fraction" not in base_params:
            base_params["tail_bin_fraction"] = 0.2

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

        self.small_n_applied_ = False
        if self.specs_input is not None:
            self.specs_ = list(self.specs_input)
        else:
            catalog_na_rate = 0.0 if "missing_value_policy" in base_params else self.na_rate_
            eff_nfold = (
                int(np.unique(np.asarray(fold_ids).ravel()).size)
                if (fold_ids is not None and np.asarray(fold_ids).size > 0)
                else self.nfold_
            )
            use_small_n = self.small_n_scaling and not _parse_bool_param(base_params.get("linear_tree", False))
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
            lin_obj = (
                str(base_params.get("objective", "binary" if self.task == "binary" else "regression")).strip().lower()
            )
            has_reg_sqrt = _parse_bool_param(base_params.get("reg_sqrt", False))
            reg_l2_ok = _canonical_reg_obj(lin_obj) == "regression" and not has_reg_sqrt
            if self.task == "regression" and self.skewed_target is True and not reg_l2_ok:
                raise ValueError(
                    "skewed_target=True requires an identity-scale L2 regression objective without reg_sqrt=True "
                    f"(got objective={lin_obj!r}, reg_sqrt={has_reg_sqrt!r})."
                )
            if (
                self.task == "regression"
                and self.skewed_target is not False
                and reg_l2_ok
                and not _parse_bool_param(base_params.get("linear_tree", False))
            ):
                want_huber = True if self.skewed_target is True else reg_rec_huber
                want_log1p = (reg_y_min >= 0.0) if self.skewed_target is True else reg_rec_log1p
                if want_huber or want_log1p:
                    skew_specs = _skewed_regression_specs_native(
                        self.preset,
                        recommend_huber=want_huber,
                        recommend_log1p=want_log1p,
                        include_oblique=self.include_oblique,
                        huber_alpha=reg_huber_alpha,
                        num_boost_round=self.num_boost_round,
                        early_stopping_rounds=self.early_stopping_rounds,
                    )
                    if skew_specs:
                        self.specs_.extend(skew_specs)
                        self.skewed_target_applied_ = True
            if "min_sum_hessian_in_leaf" in base_params:
                for sp in self.specs_:
                    sp.params.pop("min_sum_hessian_in_leaf", None)
            lin_compat_ok = not _parse_bool_param(base_params.get("zero_as_missing", False)) and (
                lin_obj in ("binary", "binary_logloss", "regression", "regression_l2", "l2", "rmse", "l2_root")
            )
            canon_base = _canonicalize_params(base_params)
            if (
                self.task != "multiclass"
                and self.include_linear_trees is not False
                and not _parse_bool_param(base_params.get("linear_tree", False))
                and (self.include_linear_trees is True or lin_compat_ok)
            ):
                lin_specs = _linear_diverse_specs(
                    task=self.task,
                    preset=self.preset,
                    n_orig_num=n_orig_num,
                    n_rows=n_rows,
                    na_rate=self.na_rate_,
                    force=(self.include_linear_trees is True),
                )
                if _base_params_disallow_gbdt_pl(canon_base, self.device_type):
                    lin_specs = [
                        sp
                        for sp in lin_specs
                        if not _parse_bool_param(_canonicalize_params(sp.params).get("linear_split_gain", False))
                    ]
                self.specs_.extend(lin_specs)
            so_disallow = _base_params_disallow_sparse_oblique(canon_base, self.device_type)
            so_mode = getattr(self, "include_sparse_oblique", False)
            so_has_inf = _has_nonfinite_inf(X)
            if so_mode is True:
                if has_cats:
                    raise ValueError("include_sparse_oblique=True requires numeric-only features (no categoricals).")
                if _is_scipy_spmatrix(X):
                    raise ValueError("include_sparse_oblique=True does not support scipy sparse inputs.")
                if so_has_inf:
                    raise ValueError("include_sparse_oblique=True does not support infinite (+/-inf) feature values.")
                if so_disallow:
                    raise ValueError(
                        "include_sparse_oblique=True is incompatible with one or more options in base_params."
                    )
            so_auto_ok = (
                so_mode == "auto"
                and self.compression is None
                and not has_cats
                and not _is_scipy_spmatrix(X)
                and not so_has_inf
                and not so_disallow
                and str(canon_base.get("split_axis", "")).strip().lower() not in _SPARSE_OBLIQUE_AXIS_ALIASES
            )
            if so_mode is True or so_auto_ok:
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
                if "min_sum_hessian_in_leaf" in base_params:
                    for sp_so in so_specs:
                        sp_so.params.pop("min_sum_hessian_in_leaf", None)
                self.specs_.extend(so_specs)
            dev_str = _resolve_diverse_device_type(canon_base.get("device_type", self.device_type))
            qmode_str = str(canon_base.get("quant_mode", "")).strip().lower()
            det_flag = _parse_bool_param(canon_base.get("deterministic", False))
            disallow_oblivious = (
                _parse_bool_param(canon_base.get("linear_tree", False))
                or str(canon_base.get("tree_mode", "")).strip().lower() == "vector_leaf"
                or bool(canon_base.get("monotone_constraints"))
                or bool(canon_base.get("interaction_constraints"))
                or bool(canon_base.get("feature_contri"))
                or bool(canon_base.get("forcedsplits_filename"))
                or float(canon_base.get("post_prune_gamma", 0.0) or 0.0) > 0.0
                or (det_flag and dev_str != "cpu" and qmode_str == "none")
            )
            if disallow_oblivious:
                self.specs_ = [
                    sp
                    for sp in self.specs_
                    if str(_canonicalize_params(sp.params).get("tree_growth", "leaf_wise")).strip().lower()
                    != "oblivious"
                ]
            if bool(canon_base.get("monotone_constraints")):
                # rf_breiman_leaves=true is rejected by Config when monotone_constraints is active; strip it from
                # auto-catalog RF/ERT families so monotone_constraints works end-to-end across all presets.
                cleaned_specs: List[ModelSpec] = []
                for sp in self.specs_:
                    if _parse_bool_param(_canonicalize_params(sp.params).get("rf_breiman_leaves", False)):
                        new_p = {k: v for k, v in sp.params.items() if k != "rf_breiman_leaves"}
                        cleaned_specs.append(dataclasses.replace(sp, params=new_p))
                    else:
                        cleaned_specs.append(sp)
                self.specs_ = cleaned_specs
        if self.task != "binary" and any(
            isinstance(sp.rows, (BalancedRUS, BalancedROS)) or sp.tomek for sp in self.specs_
        ):
            raise ValueError("BalancedRUS / BalancedROS / tomek specs require task='binary'")
        for sp in self.specs_:
            if sp.target_transform is not None:
                if self.task != "regression":
                    raise ValueError(
                        f"Spec {sp.name!r} target_transform={sp.target_transform!r} requires task='regression'"
                    )
                if sp.target_transform == "log1p" and n_rows > 0 and reg_y_min < 0.0:
                    raise ValueError(
                        f"Spec {sp.name!r} target_transform='log1p' requires non-negative targets (min={reg_y_min:g})"
                    )
                if (
                    _is_linear_spec(sp, base_params)
                    or _is_sparse_oblique_spec(sp, base_params)
                    or sp.tomek
                    or sp.rows is not None
                ):
                    raise ValueError(
                        f"Spec {sp.name!r} with target_transform={sp.target_transform!r} does not support "
                        "linear_tree, split_axis='sparse_oblique', tomek, or custom row policies."
                    )
                sp_canon = _canonicalize_params(sp.params)
                if _parse_bool_param(sp_canon.get("reg_sqrt", False)) or _parse_bool_param(
                    base_params.get("reg_sqrt", False)
                ):
                    raise ValueError(f"Spec {sp.name!r} with target_transform='log1p' does not support reg_sqrt=True.")
                if "objective" in sp_canon and _canonical_reg_obj(sp_canon["objective"]) != "regression":
                    raise ValueError(
                        f"Spec {sp.name!r} with target_transform='log1p' requires an L2 regression objective, "
                        f"got {sp_canon['objective']!r}."
                    )

        # Build deterministic GroupKFold (when groups is given), stratified (binary/multiclass),
        # or KFold (regression) fold_ids natively in C++.
        if fold_ids is None:
            if self.nfold_ > 255:
                raise ValueError(f"nfold must be <= 255 for uint8 fold_ids, got {self.nfold_}")
            if groups_arr is not None:
                fids = GroupKFold(groups_arr, k=self.nfold_).fold_ids().astype(np.uint8)
            else:
                is_cls = self.task in ("binary", "multiclass")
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
        for sp in self.specs_:
            canon_sp = _canonicalize_params(sp.params)
            if "sigmoid" in canon_sp and canon_sp["sigmoid"] is not None:
                if float(canon_sp["sigmoid"]) != base_sigmoid:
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
        # (scalar tasks and multiclass tasks with 2 < num_class <= 12).
        canon_base_auto = _canonicalize_params(base_params)
        has_fixed_width_params = (
            bool(canon_base_auto.get("monotone_constraints"))
            or bool(canon_base_auto.get("feature_contri"))
            or bool(canon_base_auto.get("max_bin_by_feature"))
            or bool(canon_base_auto.get("cegb_penalty_feature_coupled"))
            or bool(canon_base_auto.get("cegb_penalty_feature_lazy"))
            or bool(canon_base_auto.get("interaction_constraints"))
        )
        cat_ctr_fit_s = 0.0
        X_after_ctr: Any = X
        cat_ctr_is_true = isinstance(self.cat_ctr, (bool, np.bool_)) and bool(self.cat_ctr)
        if self.task == "multiclass" and cat_ctr_is_true and self.num_class_ > 64:
            raise ValueError(
                f"cat_ctr=True supports at most 64 classes for multiclass, got num_class={self.num_class_}"
            )
        # On multiclass tables in "auto" mode, avoid flooding wide low-cardinality tables (e.g. >25 low-card
        # categoricals with max_card < 16 like splice/MIC) where native categorical splits are optimal and
        # C-channel CTR would multiply feature width by (1 + C).
        mc_max_card = max(ctr_cat_cards) if ctr_cat_cards else 0
        mc_auto_ok = 2 < self.num_class_ <= 12 and (len(ctr_cat_indices) <= 25 or mc_max_card >= 16)
        ctr_task_ok = self.task != "multiclass" or (
            (cat_ctr_is_true and 2 <= self.num_class_ <= 64) or (self.cat_ctr == "auto" and mc_auto_ok)
        )
        use_cat_ctr = (
            ctr_task_ok
            and self._should_apply_cat_ctr(ctr_cat_indices, ctr_cat_cards)
            and (cat_ctr_is_true or not has_fixed_width_params)
        )
        rsfc_task_ok = self.task != "multiclass" or (
            (self.cat_ctr_rsfc is True and 2 <= self.num_class_ <= 64)
            or (self.cat_ctr_rsfc == "auto" and 2 < self.num_class_ <= 12)
        )
        # Skip automatic k-way RSFC on rare-positive high-dimensional mixed tables (matching auto CatCTR's
        # 1-way guard against rare-cell target-encoding overfitting).
        rsfc_rare_mixed = (
            self.task == "binary"
            and self.minority_rate_ is not None
            and self.minority_rate_ < 0.05
            and n_orig_num >= 10
        )
        rsfc_discrete_num_cols = sorted(promoted_set)
        use_rsfc = (
            rsfc_task_ok
            and not _is_scipy_spmatrix(X)
            and (
                self.cat_ctr_rsfc is True
                or (
                    self.cat_ctr_rsfc == "auto"
                    and self.cat_ctr is not False
                    and self.specs_input is None
                    and not has_fixed_width_params
                    and not rsfc_rare_mixed
                    and n_rows >= 250
                    and (self._n_raw_features or 0) <= 250
                    and (len(cat_indices) + len(rsfc_discrete_num_cols)) >= 3
                )
            )
        )
        if use_cat_ctr or use_rsfc:
            t_ctr = time.perf_counter()
            eff_max_rsfc = (6 if self.preset in ("standard", "automl", "max", "tabarena") else 4) if use_rsfc else 0
            eff_rsfc_gain = max(0.025, 0.75 / float(np.sqrt(max(n_rows, 1))))
            eff_cat_cols = ctr_cat_indices if use_cat_ctr else cat_indices
            eff_max_order: Union[int, str] = self.cat_ctr_max_order if use_cat_ctr else 0
            if use_rsfc and self._n_raw_features is not None:
                if self.cat_ctr_rsfc is True:
                    # Explicit opt-in includes all true numeric + promoted binary columns (quantile-binned
                    # continuous columns require super-additive CV gain in C++). Unordered multi-level
                    # categoricals always stay in eff_cat_cols so they are hashed by exact category code.
                    rsfc_num_cols = [j for j in range(self._n_raw_features) if j not in cat_set]
                else:
                    # Auto mode restricts RSFC to unordered categoricals + promoted binary 0/1 flags,
                    # avoiding coarse 4-bin quantization on continuous features and keeping all-numeric
                    # saved models backward-compatible with pre-v1.5 loaders.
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
        fp_mc_ok = self.task != "multiclass" or self.num_class_ <= 1024
        if (self.feature_interactions is True or self.groupby_aggs is True) and not fp_mc_ok:
            raise ValueError(
                f"FeaturePool supports at most 1024 classes for multiclass, got num_class={self.num_class_}"
            )
        # Skip noisy auto pairwise interactions & group-by aggs on symmetric rare-minority (<5%),
        # high-missingness (>=30% NaN), wide (>=100 raw features) binary tables; explicit True overrides.
        rare_minority_noisy_wide = (
            self.task == "binary"
            and self.minority_rate_ is not None
            and self.minority_rate_ < 0.05
            and self.na_rate_ >= 0.30
            and (self._n_raw_features or 0) >= 100
        )
        use_fi = self.feature_interactions is True or (
            self.feature_interactions == "auto"
            and self.specs_input is None
            and not has_fixed_width_params
            and fp_mc_ok
            and n_rows >= 100
            and (self._n_raw_features or 0) <= 250
            and not rare_minority_noisy_wide
        )
        use_gb = self.groupby_aggs is True or (
            self.groupby_aggs == "auto"
            and self.specs_input is None
            and not has_fixed_width_params
            and fp_mc_ok
            and n_rows >= 100
            and (self._n_raw_features or 0) <= 250
            and not rare_minority_noisy_wide
        )
        is_hi_preset = self.preset in ("standard", "automl", "max", "tabarena")
        is_max_fp = self.preset in ("max", "tabarena")
        fp_max_cat_card = max(ctr_cat_cards, default=0)
        use_freq = self.freq_encoding is True or (
            self.freq_encoding == "auto"
            and self.specs_input is None
            and not has_fixed_width_params
            and fp_mc_ok
            and n_rows >= 250
            and (self._n_raw_features or 0) <= 250
            and fp_max_cat_card >= 16
        )
        use_rs = self.row_stats is True or (
            self.row_stats == "auto"
            and self.specs_input is None
            and not has_fixed_width_params
            and fp_mc_ok
            and n_rows >= 2500
            and (self._n_raw_features or 0) <= 500
        )
        use_svd = self.sparse_svd_rank > 0 and (
            self.sparse_svd is True
            or (
                self.sparse_svd == "auto"
                and is_hi_preset
                and self.specs_input is None
                and not has_fixed_width_params
                and self.task != "multiclass"
                and n_rows >= 2500
                and (self._n_raw_features or 0) <= 500
                and len(cat_indices) >= 12
            )
        )
        if (
            (use_fi or use_gb or use_freq or use_rs or use_svd)
            and self._n_raw_features is not None
            and not _is_scipy_spmatrix(X)
        ):
            raw_cat_set_fp = set(raw_cat_indices)
            promoted_set_fp = set(self.promoted_binary_cat_indices_)
            if PANDAS_INSTALLED and isinstance(X, pd_DataFrame):
                fp_num_cols = [
                    j
                    for j in range(self._n_raw_features)
                    if (str(X.iloc[:, j].dtype) != "category" and j not in raw_cat_set_fp) or j in promoted_set_fp
                ]
            else:
                fp_num_cols = [
                    j for j in range(self._n_raw_features) if j not in raw_cat_set_fp or j in promoted_set_fp
                ]
            fp_cat_cols = list(cat_indices)
            # Continuous (non-promoted-binary) numeric count for auto row-wise z-score summaries
            fp_cont_num_count = sum(1 for j in fp_num_cols if j not in promoted_set_fp)
            small_n_fp = n_rows < 2500
            eff_max_inter = (
                (32 if is_max_fp else (24 if is_hi_preset else 16)) if (use_fi and len(fp_num_cols) >= 2) else 0
            )
            if small_n_fp and self.feature_interactions == "auto":
                eff_max_inter = min(eff_max_inter, 16)
            eff_low_card_gb = bool(use_gb and is_hi_preset)
            if use_gb and len(fp_cat_cols) >= 1 and len(fp_num_cols) >= 1:
                eff_max_gb = 8 if is_hi_preset else 6
            elif (
                use_gb
                and len(fp_cat_cols) == 0
                and len(fp_num_cols) >= 2
                and (eff_low_card_gb or (3 <= len(fp_num_cols) <= 32 and n_rows >= 1500))
            ):
                eff_max_gb = 6 if eff_low_card_gb else 4
            else:
                eff_max_gb = 0
            if small_n_fp and self.groupby_aggs == "auto":
                eff_max_gb = min(eff_max_gb, 4)
            eff_max_freq = (
                (16 if is_max_fp else 12) if (use_freq and (len(fp_cat_cols) >= 1 or len(fp_num_cols) >= 1)) else 0
            )
            eff_min_freq_card = 16 if self.freq_encoding == "auto" else 2
            if self.row_stats is True:
                eff_row_stats = 1 if len(fp_num_cols) >= 6 else 0
            elif use_rs and fp_cont_num_count >= 20:
                eff_row_stats = 2
            else:
                eff_row_stats = 0
            eff_svd_rank = self.sparse_svd_rank if use_svd else 0
            if eff_max_inter > 0 or eff_max_gb > 0 or eff_max_freq > 0 or eff_row_stats or eff_svd_rank > 0:
                t_fp = time.perf_counter()
                eff_min_gain = (
                    max(0.02, 0.5 / float(np.sqrt(max(n_rows, 1)))) if self.feature_interactions == "auto" else 0.015
                )
                fp_pool = FeaturePool(
                    max_interactions=eff_max_inter,
                    max_groupby_pairs=eff_max_gb,
                    groupby_prior=5.0,
                    min_interaction_gain=eff_min_gain,
                    max_freq_cols=eff_max_freq,
                    min_freq_cardinality=eff_min_freq_card,
                    enable_row_stats=eff_row_stats,
                    enable_low_card_int_groupby=eff_low_card_gb,
                    svd_rank=eff_svd_rank,
                    svd_seed=(int(self.seed) & 0xFFFFFFFFFFFFFFFF),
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
        oblique_uses_orig_num = n_orig_num >= 2
        max_ctr_card_early = max(ctr_cat_cards) if ctr_cat_cards else 0
        expect_nested_ctr_ob = (
            self.cat_ctr_applied_
            and self.cat_ctr_pool_ is not None
            and not oblique_uses_orig_num
            and (
                self.cat_ctr_nested is True
                or (
                    self.cat_ctr_nested == "auto"
                    and max_ctr_card_early >= 64
                    and 400 <= n_rows <= 150_000
                    and self.nfold_ <= 10
                )
            )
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
        if self._n_raw_features is not None and self._n_raw_features >= 1:
            want_na = self.missing_summary is True or (
                self.missing_summary == "auto"
                and not has_fixed_width_params
                and self.na_rate_ >= 0.01
                and self._n_raw_features >= 4
            )
            if want_na:
                na_blocks = min(4, int(self._n_raw_features))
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

        log1p_indices = [i for i, sp in enumerate(self.specs_) if sp.target_transform == "log1p"]
        linear_indices = [
            i for i, sp in enumerate(self.specs_) if sp.target_transform is None and _is_linear_spec(sp, base_params)
        ]
        sparse_oblique_indices = [
            i
            for i, sp in enumerate(self.specs_)
            if sp.target_transform is None
            and not _is_linear_spec(sp, base_params)
            and _is_sparse_oblique_spec(sp, base_params)
        ]
        alt_obj_indices = [
            i
            for i, sp in enumerate(self.specs_)
            if sp.target_transform is None
            and not _is_linear_spec(sp, base_params)
            and not _is_sparse_oblique_spec(sp, base_params)
            and _has_alt_regression_objective(sp, base_params, self.task)
        ]
        non_linear_indices = [
            i
            for i, sp in enumerate(self.specs_)
            if sp.target_transform is None
            and not _is_linear_spec(sp, base_params)
            and not _is_sparse_oblique_spec(sp, base_params)
            and not _has_alt_regression_objective(sp, base_params, self.task)
        ]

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
        has_explicit_cat_cap = any(alias in ds_params for alias in _ConfigAliases.get("max_cat_bins"))
        if self.cat_ctr_applied_ and self.cat_high_card_threshold > 0 and not has_explicit_cat_cap:
            ds_params["max_cat_bins"] = self.cat_high_card_threshold
        has_explicit_max_bin = any(alias in ds_params for alias in _ConfigAliases.get("max_bin"))
        self.auto_max_bin_ = None
        if self.auto_max_bin and not has_explicit_max_bin and self._n_raw_features is not None:
            eff_dev = _resolve_diverse_device_type(self.device_type)
            for dev_alias in _ConfigAliases.get("device_type"):
                if dev_alias in ds_params and ds_params[dev_alias] is not None:
                    eff_dev = _resolve_diverse_device_type(ds_params[dev_alias])
                    break
            is_cuda_dev = eff_dev in ("cuda", "gpu")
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

        if non_linear_indices or alt_obj_indices:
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
            eff_gain_thr = self._effective_sparse_gain_threshold(n_rows)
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
                    and not _parse_bool_param(base_params.get("linear_tree", False))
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
                    if "min_sum_hessian_in_leaf" in base_params:
                        for sp_s in sp_specs:
                            sp_s.params.pop("min_sum_hessian_in_leaf", None)
                    for sp_s in sp_specs:
                        new_idx = len(self.specs_)
                        self.specs_.append(sp_s)
                        raw_indices.append(new_idx)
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
                if "min_sum_hessian_in_leaf" in base_params:
                    for sp_ni in no_fi_specs:
                        sp_ni.params.pop("min_sum_hessian_in_leaf", None)
                for sp_ni in no_fi_specs:
                    new_idx = len(self.specs_)
                    self.specs_.append(sp_ni)
                    raw_indices.append(new_idx)
                    non_linear_indices.append(new_idx)

            if self.oblique_pool_ is not None and raw_indices:
                n_total_feats = ds_unified.num_feature()
                n_na_feats = (1 + self.na_summary_blocks_) if self.na_summary_blocks_ > 0 else 0
                n_after_ctr = n_total_feats - self.oblique_pool_.num_projections - n_na_feats
                raw_mask = np.zeros(n_total_feats, dtype=np.uint8)
                raw_mask[:n_after_ctr] = 1
                if n_na_feats > 0:
                    # Non-oblique families see raw + CTR + NA summary features (only oblique projections masked).
                    raw_mask[n_total_feats - n_na_feats :] = 1
                ob_mask = np.ones(n_total_feats, dtype=np.uint8)
                if self.cat_ctr_pool_ is not None and oblique_uses_orig_num and self._n_raw_features is not None:
                    # Keep oblique families focused on [raw | fp | orig_numeric_oblique | na_summary] so the selector
                    # can freely blend pure-numeric oblique trees with CTR-augmented trees!
                    ctr_end = int(self._n_after_ctr_features or n_after_ctr)
                    ob_mask[self._n_raw_features : ctr_end] = 0
                spec_feature_masks = {i: (ob_mask if sp.oblique else raw_mask) for i, sp in enumerate(self.specs_)}

            if (
                sparse_mask is not None
                and self.sparse_features_pruned_ > 0
                and any(sp.sparse_pruned for sp in self.specs_)
            ):
                n_total_feats = ds_unified.num_feature()
                ones_all = np.ones(n_total_feats, dtype=np.uint8)
                if spec_feature_masks is None:
                    spec_feature_masks = dict.fromkeys(range(len(self.specs_)), ones_all)
                for i, sp in enumerate(self.specs_):
                    if sp.sparse_pruned:
                        base_m = spec_feature_masks.get(i, ones_all)
                        spec_feature_masks[i] = np.ascontiguousarray(base_m & sparse_mask, dtype=np.uint8)

            if (
                n_fp_inter > 0
                and self._n_after_ctr_features is not None
                and any(sp.mask_interactions for sp in self.specs_)
            ):
                spec_feature_masks = self._apply_interaction_masks(
                    spec_feature_masks, ds_unified.num_feature(), n_fp_inter, range(len(self.specs_))
                )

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
            and (non_linear_indices or alt_obj_indices or log1p_indices or linear_indices)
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
            need_fold_ds_unified = bool(non_linear_indices or alt_obj_indices)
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
                is_cls_s1 = self.task in ("binary", "multiclass")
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

            orig_specs_saved = list(self.specs_)
            orig_nfold_saved = self.nfold_
            orig_rounds_saved = self.num_boost_round
            orig_es_saved = self.early_stopping_rounds
            orig_tl_reached = self.time_limit_reached_
            try:
                s1_specs = list(orig_specs_saved)
                for si in non_linear_indices:
                    sp = orig_specs_saved[si]
                    kind = _resolve_boosting_kind(base_params, sp.params)
                    sp_r = sp.num_boost_round if sp.num_boost_round is not None else orig_rounds_saved
                    sp_es = sp.early_stopping_rounds if sp.early_stopping_rounds is not None else orig_es_saved
                    if kind in ("rf", "dart"):
                        cap_r = min(sp_r, self.stage1_rounds, max(50, self.stage1_rounds // 2))
                        cap_es = 0
                    else:
                        is_asl_sp = float(_canonicalize_params(sp.params).get("asl_gamma_neg", 0.0) or 0.0) > 0.0
                        s1_cap = 350 if (is_asl_sp and self.stage1_rounds == 200) else self.stage1_rounds
                        cap_r = min(sp_r, s1_cap)
                        cap_es = (
                            min(sp_es, self.stage1_early_stopping)
                            if (sp_es > 0 and self.stage1_early_stopping > 0)
                            else 0
                        )
                    s1_specs[si] = dataclasses.replace(
                        sp,
                        num_boost_round=cap_r,
                        early_stopping_rounds=cap_es,
                        tomek=(sp.tomek and s1_tomek_keep is not None),
                    )
                self.specs_ = s1_specs
                self.nfold_ = s1_nfold
                self.num_boost_round = min(orig_rounds_saved, self.stage1_rounds)
                self.early_stopping_rounds = (
                    min(orig_es_saved, self.stage1_early_stopping)
                    if (orig_es_saved > 0 and self.stage1_early_stopping > 0)
                    else 0
                )
                if self.task == "multiclass":
                    s1_bsts, s1_oof, _ = self._train_multiclass_native(
                        non_linear_indices,
                        ds_unified,
                        fids_s1,
                        base_params,
                        spec_feature_masks=spec_feature_masks,
                        seed_offset=20011,
                        time_limit=s1_time_limit,
                        fold_datasets=(nested_fold_datasets if fids_s1 is fids else None),
                    )
                else:
                    s1_bsts, s1_oof, _ = self._train_group(
                        non_linear_indices,
                        ds_unified,
                        X_train_unified,
                        fids_s1,
                        base_params,
                        spec_feature_masks=spec_feature_masks,
                        tomek_keep=s1_tomek_keep,
                        tomek_exempt=s1_tomek_exempt,
                        seed_offset=20011,
                        time_limit=s1_time_limit,
                        fold_datasets=(nested_fold_datasets if fids_s1 is fids else None),
                    )
            finally:
                self.specs_ = orig_specs_saved
                self.nfold_ = orig_nfold_saved
                self.num_boost_round = orig_rounds_saved
                self.early_stopping_rounds = orig_es_saved
                # Only the Stage-1 sub-budget may have triggered; overall fit_deadline has not necessarily been hit.
                self.time_limit_reached_ = orig_tl_reached

            s1_sig = float(base_params.get("sigmoid", 1.0)) if self.task == "binary" else 1.0
            s1_nt = int(base_params.get("num_threads", 0) or 0)
            s1_losses_arr = _score_stage1_oof_native(
                s1_oof,
                self.y_train_,
                task=self.task,
                selector=self.selector,
                sigmoid=s1_sig,
                num_threads=s1_nt,
            )
            if s1_time_limit is not None:
                for pos in range(len(non_linear_indices)):
                    fam_s1 = s1_bsts[pos]
                    if not fam_s1 or any(b.num_trees() == 0 for b in fam_s1):
                        s1_losses_arr[pos] = np.inf
            if np.any(np.isfinite(s1_losses_arr)):
                s1_archs = [_spec_archetype_id(self.specs_[si], base_params) for si in non_linear_indices]
                promoted_pos = _select_diverse_top_k_native(
                    s1_losses_arr, s1_archs, top_k=self.stage2_top_k, min_per_archetype=1
                )
                promoted_pos_set = {int(p) for p in promoted_pos.tolist()}
                promoted_spec_set = {non_linear_indices[p] for p in promoted_pos_set}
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
                log1p_indices = [old_to_new[i] for i in log1p_indices if i in old_to_new]
                linear_indices = [old_to_new[i] for i in linear_indices if i in old_to_new]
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
            is_cls_rep = self.task in ("binary", "multiclass")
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
                self.neural_tabular == "auto" and self.preset != "fast" and self.specs_input is None
            ):
                nt_res_cap = 45.0 if self.preset in ("max", "tabarena") else 25.0
                nt_res_frac = 0.20 if self.preset in ("max", "tabarena") else 0.12
                nt_reserve_s = min(nt_res_cap, nt_res_frac * eff_time_limit)
        downstream_reserve_s = tail_reserve_s
        if fit_deadline is not None and eff_time_limit is not None:
            if alt_obj_indices or log1p_indices or linear_indices or sparse_oblique_indices:
                downstream_reserve_s += min(15.0, 0.08 * eff_time_limit)
            downstream_reserve_s += nt_reserve_s
            downstream_reserve_s = min(downstream_reserve_s, 0.40 * eff_time_limit)

        def _has_any_trained_family() -> bool:
            return any(
                len(bsts) >= self.nfold_ and all(b.num_trees() > 0 for b in bsts) for bsts in self.family_boosters_
            )

        def _accum_family_stats(si: int, st_new: Dict[str, Any], rep_idx: int) -> None:
            if rep_idx == 0:
                self.family_stats_[si] = dict(st_new)
                return
            cur = self.family_stats_[si]
            cur["train_s"] = float(cur.get("train_s", 0.0)) + float(st_new.get("train_s", 0.0))
            if "batch_wall_s" in st_new or "batch_wall_s" in cur:
                cur["batch_wall_s"] = float(cur.get("batch_wall_s", 0.0)) + float(st_new.get("batch_wall_s", 0.0))
            cur["trees_trained"] = int(cur.get("trees_trained", 0)) + int(st_new.get("trees_trained", 0))
            cur["effective_trees"] = int(cur.get("effective_trees", 0)) + int(st_new.get("effective_trees", 0))
            cur["peak_vram_mb"] = max(float(cur.get("peak_vram_mb", 0.0)), float(st_new.get("peak_vram_mb", 0.0)))
            denom = float(cur.get("batch_wall_s", cur["train_s"]))
            cur["trees_per_sec"] = float(cur["trees_trained"] / max(denom, 1e-9))

        if non_linear_indices:
            assert ds_unified is not None
            tomek_cache: Optional[Tuple[Optional[np.ndarray], Optional[np.ndarray]]] = None
            nl_completed_reps = 0
            for rep_idx, fids_r in enumerate(fids_list):
                nl_tl: Optional[float] = None
                if fit_deadline is not None:
                    rem_nl = _rem_budget(downstream_reserve_s)
                    assert rem_nl is not None
                    if rep_idx > 0 and rem_nl < 1.0:
                        self.time_limit_reached_ = True
                        break
                    nl_tl = max(1e-3, rem_nl if rem_nl > 0.0 else float(_rem_budget(0.0) or 0.0))
                rep_seed_off = rep_idx * 10007
                if self.task == "multiclass":
                    bst_nl, oof_nl, st_nl = self._train_multiclass_native(
                        non_linear_indices,
                        ds_unified,
                        fids_r,
                        base_params,
                        spec_feature_masks=spec_feature_masks,
                        seed_offset=rep_seed_off,
                        time_limit=nl_tl,
                        fold_datasets=(nested_fold_datasets if fids_r is fids else None),
                    )
                    if rep_idx > 0 and any(
                        len(bst_nl[p]) < self.nfold_
                        or any(b.num_trees() == 0 for b in bst_nl[p])
                        or not np.all(np.isfinite(oof_nl[:, p, :]))
                        for p in range(len(non_linear_indices))
                    ):
                        self.time_limit_reached_ = True
                        break
                    for pos, si in enumerate(non_linear_indices):
                        self.family_boosters_[si].extend(bst_nl[pos])
                        oof_raw[:, si, :] += oof_nl[:, pos, :] * inv_n_repeats
                        _accum_family_stats(si, st_nl[pos], rep_idx)
                    nl_completed_reps += 1
                else:
                    if rep_idx > 0 and fids_r is fids_list[0] and tomek_cache is not None:
                        tomek_keep, tomek_exempt = tomek_cache
                    elif (
                        fids_r is fids
                        and cached_s1_tomek is not None
                        and any(self.specs_[si].tomek for si in non_linear_indices)
                    ):
                        tomek_keep, tomek_exempt = cached_s1_tomek
                        if rep_idx == 0:
                            tomek_cache = cached_s1_tomek
                    else:
                        tomek_keep, tomek_exempt = self._tomek_keep_mask(X, y_arr, fids_r)
                        if rep_idx == 0:
                            tomek_cache = (tomek_keep, tomek_exempt)
                    bst_nl, oof_nl, st_nl = self._train_group(
                        non_linear_indices,
                        ds_unified,
                        X_train_unified,
                        fids_r,
                        base_params,
                        spec_feature_masks=spec_feature_masks,
                        tomek_keep=tomek_keep,
                        tomek_exempt=tomek_exempt,
                        seed_offset=rep_seed_off,
                        time_limit=nl_tl,
                        fold_datasets=(nested_fold_datasets if fids_r is fids else None),
                    )
                    if rep_idx > 0 and any(
                        len(bst_nl[p]) < self.nfold_
                        or any(b.num_trees() == 0 for b in bst_nl[p])
                        or not np.all(np.isfinite(oof_nl[:, p]))
                        for p in range(len(non_linear_indices))
                    ):
                        self.time_limit_reached_ = True
                        break
                    for pos, si in enumerate(non_linear_indices):
                        self.family_boosters_[si].extend(bst_nl[pos])
                        oof_raw[:, si] += oof_nl[:, pos] * inv_n_repeats
                        _accum_family_stats(si, st_nl[pos], rep_idx)
                    nl_completed_reps += 1
            if 0 < nl_completed_reps < len(fids_list):
                rep_rescale = float(len(fids_list)) / float(nl_completed_reps)
                for si in non_linear_indices:
                    if self.task == "multiclass":
                        oof_raw[:, si, :] *= rep_rescale
                    else:
                        oof_raw[:, si] *= rep_rescale

        if alt_obj_indices:
            rem_alt_check = _rem_budget(tail_reserve_s)
            if rem_alt_check is not None and rem_alt_check < 0.5 and _has_any_trained_family():
                self.time_limit_reached_ = True
                alt_obj_indices = []
        if alt_obj_indices:
            assert ds_unified is not None
            ones_mask_alt = (
                np.ones(ds_unified.num_feature(), dtype=np.uint8) if spec_feature_masks is not None else None
            )
            alt_completed_reps = 0
            for rep_idx, fids_r in enumerate(fids_list):
                alt_tl: Optional[float] = None
                if fit_deadline is not None:
                    rem_alt = _rem_budget(tail_reserve_s)
                    assert rem_alt is not None
                    if (rep_idx > 0 or _has_any_trained_family()) and rem_alt < 0.5:
                        self.time_limit_reached_ = True
                        break
                    alt_tl = max(1e-3, rem_alt if rem_alt > 0.0 else float(_rem_budget(0.0) or 0.0))
                rep_seed_off = rep_idx * 10007
                alt_ovs: List[Dict[str, Any]] = []
                alt_fids: List[int] = []
                alt_iters: List[int] = []
                alt_es: List[int] = []
                alt_grps: List[int] = []
                alt_mask_rows: List[np.ndarray] = []
                for pos, si in enumerate(alt_obj_indices):
                    sp = self.specs_[si]
                    r_sp = sp.num_boost_round if sp.num_boost_round is not None else self.num_boost_round
                    es_sp = (
                        sp.early_stopping_rounds if sp.early_stopping_rounds is not None else self.early_stopping_rounds
                    )
                    for f in range(self.nfold_):
                        ov = _canonicalize_params(sp.params)
                        ov["seed"] = self.seed + rep_seed_off + si * 100 + f
                        alt_ovs.append(ov)
                        alt_fids.append(f)
                        alt_iters.append(r_sp)
                        alt_es.append(es_sp)
                        alt_grps.append(pos)
                        if spec_feature_masks is not None:
                            assert ones_mask_alt is not None
                            alt_mask_rows.append(spec_feature_masks.get(si, ones_mask_alt))
                if nested_fold_datasets is not None and fids_r is fids:
                    alt_bsts_per_pos: List[List[Booster]] = [[] for _ in range(len(alt_obj_indices))]
                    oof_alt = np.full((n_rows, len(alt_obj_indices)), np.nan, dtype=np.float64)
                    dt_alt = 0.0
                    alt_deadline_f = (time.perf_counter() + alt_tl) if alt_tl is not None else None
                    for f in range(self.nfold_):
                        rem_alt_f: Optional[float] = None
                        if alt_deadline_f is not None:
                            rem_left_af = alt_deadline_f - time.perf_counter()
                            if rem_left_af <= 0.0:
                                self.time_limit_reached_ = True
                                break
                            rem_alt_f = rem_left_af / float(max(1, self.nfold_ - f))
                        f_ovs: List[Dict[str, Any]] = []
                        f_iters: List[int] = []
                        f_es: List[int] = []
                        f_grps: List[int] = []
                        f_masks: List[np.ndarray] = []
                        for pos, si in enumerate(alt_obj_indices):
                            sp = self.specs_[si]
                            r_sp = sp.num_boost_round if sp.num_boost_round is not None else self.num_boost_round
                            es_sp = (
                                sp.early_stopping_rounds
                                if sp.early_stopping_rounds is not None
                                else self.early_stopping_rounds
                            )
                            ov = _canonicalize_params(sp.params)
                            ov["seed"] = self.seed + rep_seed_off + si * 100 + f
                            f_ovs.append(ov)
                            f_iters.append(r_sp)
                            f_es.append(es_sp)
                            f_grps.append(pos)
                            if spec_feature_masks is not None:
                                assert ones_mask_alt is not None
                                f_masks.append(spec_feature_masks.get(si, ones_mask_alt))
                        res_af = train_fold_members(
                            train_set=nested_fold_datasets[f],
                            base_params=base_params,
                            member_overrides=f_ovs,
                            member_fold_ids=[f] * len(alt_obj_indices),
                            member_max_iterations=f_iters,
                            member_early_stopping_rounds=f_es,
                            member_oof_groups=f_grps,
                            num_oof_groups=len(alt_obj_indices),
                            fold_ids=fids_r,
                            num_boost_round=max(f_iters),
                            early_stopping_rounds=self.early_stopping_rounds,
                            member_feature_masks=np.vstack(f_masks) if f_masks else None,
                            return_oof=True,
                            time_limit=rem_alt_f,
                        )
                        if res_af.get("time_limit_reached", False):
                            self.time_limit_reached_ = True
                        dt_alt += float(res_af["train_ms"]) / 1000.0
                        va_m_af = fids_r == f
                        oof_af = res_af["oof_predictions"]
                        assert oof_af is not None
                        for pos in range(len(alt_obj_indices)):
                            alt_bsts_per_pos[pos].append(res_af["boosters"][pos])
                            oof_alt[va_m_af, pos] = oof_af[va_m_af, pos]
                    if rep_idx > 0 and any(
                        len(alt_bsts_per_pos[p]) < self.nfold_
                        or any(b.num_trees() == 0 for b in alt_bsts_per_pos[p])
                        or not np.all(np.isfinite(oof_alt[:, p]))
                        for p in range(len(alt_obj_indices))
                    ):
                        self.time_limit_reached_ = True
                        break
                    for pos, si in enumerate(alt_obj_indices):
                        sp = self.specs_[si]
                        fam_bsts = alt_bsts_per_pos[pos]
                        self.family_boosters_[si].extend(fam_bsts)
                        oof_raw[:, si] += oof_alt[:, pos] * inv_n_repeats
                        n_all = sum(b.num_trees() for b in fam_bsts)
                        n_eff = sum(b.best_iteration if b.best_iteration > 0 else b.num_trees() for b in fam_bsts)
                        _accum_family_stats(
                            si,
                            {
                                "name": sp.name,
                                "imbalance": "standard",
                                "boosting": str(_canonicalize_params(sp.params).get("boosting", "gbdt")),
                                "extra_trees": bool(_canonicalize_params(sp.params).get("extra_trees", False)),
                                "oblique": sp.oblique,
                                "train_s": dt_alt / max(1, len(alt_obj_indices)),
                                "trees_trained": int(n_all),
                                "effective_trees": int(n_eff),
                                "trees_per_sec": float(n_all / max(dt_alt, 1e-9)),
                                "peak_vram_mb": 0.0,
                            },
                            rep_idx,
                        )
                    alt_completed_reps += 1
                    continue
                res_alt = train_fold_members(
                    train_set=ds_unified,
                    base_params=base_params,
                    member_overrides=alt_ovs,
                    member_fold_ids=alt_fids,
                    member_max_iterations=alt_iters,
                    member_early_stopping_rounds=alt_es,
                    member_oof_groups=alt_grps,
                    num_oof_groups=len(alt_obj_indices),
                    fold_ids=fids_r,
                    num_boost_round=max(alt_iters),
                    early_stopping_rounds=self.early_stopping_rounds,
                    member_feature_masks=np.vstack(alt_mask_rows) if alt_mask_rows else None,
                    return_oof=True,
                    time_limit=alt_tl,
                )
                if res_alt.get("time_limit_reached", False):
                    self.time_limit_reached_ = True
                if rep_idx > 0 and any(b.num_trees() == 0 for b in res_alt["boosters"]):
                    self.time_limit_reached_ = True
                    break
                oof_alt = res_alt["oof_predictions"]
                assert oof_alt is not None
                dt_alt = float(res_alt["train_ms"]) / 1000.0
                for pos, si in enumerate(alt_obj_indices):
                    sp = self.specs_[si]
                    fam_bsts = res_alt["boosters"][pos * self.nfold_ : (pos + 1) * self.nfold_]
                    self.family_boosters_[si].extend(fam_bsts)
                    oof_raw[:, si] += oof_alt[:, pos] * inv_n_repeats
                    n_all = sum(b.num_trees() for b in fam_bsts)
                    n_eff = sum(b.best_iteration if b.best_iteration > 0 else b.num_trees() for b in fam_bsts)
                    _accum_family_stats(
                        si,
                        {
                            "name": sp.name,
                            "imbalance": "standard",
                            "boosting": str(_canonicalize_params(sp.params).get("boosting", "gbdt")),
                            "extra_trees": bool(_canonicalize_params(sp.params).get("extra_trees", False)),
                            "oblique": sp.oblique,
                            "train_s": dt_alt / max(1, len(alt_obj_indices)),
                            "trees_trained": int(n_all),
                            "effective_trees": int(n_eff),
                            "trees_per_sec": float(n_all / max(dt_alt, 1e-9)),
                            "peak_vram_mb": 0.0,
                        },
                        rep_idx,
                    )
                alt_completed_reps += 1
            if 0 < alt_completed_reps < len(fids_list):
                rep_rescale = float(len(fids_list)) / float(alt_completed_reps)
                for si in alt_obj_indices:
                    oof_raw[:, si] *= rep_rescale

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
            smear_per_rep: Dict[int, List[Tuple[float, float, float]]] = {si: [] for si in log1p_indices}
            log_completed_reps = 0
            for rep_idx, fids_r in enumerate(fids_list):
                log_tl: Optional[float] = None
                if fit_deadline is not None:
                    rem_log = _rem_budget(tail_reserve_s)
                    assert rem_log is not None
                    if (rep_idx > 0 or _has_any_trained_family()) and rem_log < 0.5:
                        self.time_limit_reached_ = True
                        break
                    log_tl = max(1e-3, rem_log if rem_log > 0.0 else float(_rem_budget(0.0) or 0.0))
                rep_seed_off = rep_idx * 10007
                bst_log, oof_log, st_log = self._train_group(
                    log1p_indices,
                    ds_log,
                    X_train_unified,
                    fids_r,
                    log_base_params,
                    spec_feature_masks=log_spec_masks,
                    seed_offset=rep_seed_off,
                    time_limit=log_tl,
                    fold_datasets=(nested_log_datasets if fids_r is fids else None),
                )
                if rep_idx > 0 and any(
                    len(bst_log[p]) < self.nfold_
                    or any(b.num_trees() == 0 for b in bst_log[p])
                    or not np.all(np.isfinite(oof_log[:, p]))
                    for p in range(len(log1p_indices))
                ):
                    self.time_limit_reached_ = True
                    break
                any_log_valid = False
                for pos, si in enumerate(log1p_indices):
                    if (
                        not bst_log[pos]
                        or any(b.num_trees() == 0 for b in bst_log[pos])
                        or not np.all(np.isfinite(oof_log[:, pos]))
                    ):
                        oof_raw[:, si] = np.nan
                        continue
                    smear_g, oof_inv, z_lo, z_hi = _duan_smearing_cv_native(
                        y_log_f64, oof_log[:, pos], fids_r, self.nfold_
                    )
                    self.family_boosters_[si].extend(bst_log[pos])
                    oof_raw[:, si] += oof_inv * inv_n_repeats
                    smear_per_rep[si].append((smear_g, z_lo, z_hi))
                    st_entry = dict(st_log[pos])
                    st_entry["target_transform"] = "log1p"
                    _accum_family_stats(si, st_entry, rep_idx)
                    any_log_valid = True
                if any_log_valid:
                    log_completed_reps += 1
            if 0 < log_completed_reps < len(fids_list):
                rep_rescale = float(len(fids_list)) / float(log_completed_reps)
                for si in log1p_indices:
                    if smear_per_rep[si]:
                        oof_raw[:, si] *= rep_rescale
            for si in log1p_indices:
                if smear_per_rep[si]:
                    self._log_target_params[si] = smear_per_rep[si]
                    self.family_stats_[si]["duan_smearing"] = float(np.mean([p[0] for p in smear_per_rep[si]]))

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
            so_completed_reps = 0
            for rep_idx, fids_r in enumerate(fids_list):
                so_tl: Optional[float] = None
                if fit_deadline is not None:
                    rem_so = _rem_budget(so_reserve_s)
                    assert rem_so is not None
                    if (rep_idx > 0 or _has_any_trained_family()) and rem_so < 1.0:
                        self.time_limit_reached_ = True
                        break
                    so_tl = max(1e-3, rem_so if rem_so > 0.0 else float(_rem_budget(0.0) or 0.0))
                rep_seed_off = rep_idx * 10007
                so_ovs: List[Dict[str, Any]] = []
                so_fids: List[int] = []
                so_iters: List[int] = []
                so_es: List[int] = []
                so_grps: List[int] = []
                so_mask_rows: List[np.ndarray] = []
                any_so_mask_active = False
                for pos, si in enumerate(sparse_oblique_indices):
                    sp = self.specs_[si]
                    r_sp = int(sp.num_boost_round if sp.num_boost_round is not None else self.num_boost_round)
                    es_sp = int(
                        sp.early_stopping_rounds if sp.early_stopping_rounds is not None else self.early_stopping_rounds
                    )
                    sp_so_mask = (
                        np.ascontiguousarray(so_base_mask & so_sparse_mask, dtype=np.uint8)
                        if (sp.sparse_pruned and so_sparse_mask is not None and so_n_pruned > 0)
                        else so_base_mask
                    )
                    if int(sp_so_mask.sum()) < sp_so_mask.shape[0]:
                        any_so_mask_active = True
                    for f in range(self.nfold_):
                        ov = _canonicalize_params(sp.params)
                        ov["split_axis"] = "sparse_oblique"
                        mem_seed = self.seed + rep_seed_off + si * 100 + f
                        ov["seed"] = mem_seed
                        ov["sparse_oblique_seed"] = mem_seed
                        so_ovs.append(ov)
                        so_fids.append(f)
                        so_iters.append(r_sp)
                        so_es.append(es_sp)
                        so_grps.append(pos)
                        so_mask_rows.append(sp_so_mask)
                so_masks = np.ascontiguousarray(np.vstack(so_mask_rows), dtype=np.uint8) if any_so_mask_active else None
                res_so = train_fold_members(
                    train_set=ds_so,
                    base_params=so_ds_params,
                    member_overrides=so_ovs,
                    member_fold_ids=so_fids,
                    member_max_iterations=so_iters,
                    member_early_stopping_rounds=so_es,
                    member_oof_groups=so_grps,
                    num_oof_groups=len(sparse_oblique_indices),
                    fold_ids=fids_r,
                    num_boost_round=max(so_iters),
                    early_stopping_rounds=self.early_stopping_rounds,
                    member_feature_masks=so_masks,
                    return_oof=True,
                    time_limit=so_tl,
                )
                if res_so.get("time_limit_reached", False):
                    self.time_limit_reached_ = True
                if rep_idx > 0 and any(b.num_trees() == 0 for b in res_so["boosters"]):
                    self.time_limit_reached_ = True
                    break
                oof_so = res_so["oof_predictions"]
                assert oof_so is not None
                dt_so = float(res_so["train_ms"]) / 1000.0
                for pos, si in enumerate(sparse_oblique_indices):
                    sp = self.specs_[si]
                    fam_bsts = res_so["boosters"][pos * self.nfold_ : (pos + 1) * self.nfold_]
                    self.family_boosters_[si].extend(fam_bsts)
                    if self.task == "multiclass":
                        oof_raw[:, si, :] += oof_so[:, pos, :] * inv_n_repeats
                    else:
                        oof_raw[:, si] += oof_so[:, pos] * inv_n_repeats
                    n_all = sum(b.num_trees() for b in fam_bsts)
                    n_eff = sum(b.best_iteration if b.best_iteration > 0 else b.num_trees() for b in fam_bsts)
                    _accum_family_stats(
                        si,
                        {
                            "name": sp.name,
                            "imbalance": "standard",
                            "boosting": "gbdt",
                            "extra_trees": False,
                            "oblique": True,
                            "linear_tree": False,
                            "train_s": dt_so / max(1, len(sparse_oblique_indices)),
                            "trees_trained": int(n_all),
                            "effective_trees": int(n_eff),
                            "trees_per_sec": float(n_all / max(dt_so, 1e-9)),
                            "peak_vram_mb": 0.0,
                        },
                        rep_idx,
                    )
                so_completed_reps += 1
            if 0 < so_completed_reps < len(fids_list):
                rep_rescale = float(len(fids_list)) / float(so_completed_reps)
                for si in sparse_oblique_indices:
                    if self.task == "multiclass":
                        oof_raw[:, si, :] *= rep_rescale
                    else:
                        oof_raw[:, si] *= rep_rescale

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
            lin_completed_reps = 0
            for rep_idx, fids_r in enumerate(fids_list):
                lin_tl: Optional[float] = None
                if fit_deadline is not None:
                    rem_lin = _rem_budget(tail_reserve_s)
                    assert rem_lin is not None
                    if (rep_idx > 0 or _has_any_trained_family()) and rem_lin < 0.5:
                        self.time_limit_reached_ = True
                        break
                    lin_tl = max(1e-3, rem_lin if rem_lin > 0.0 else float(_rem_budget(0.0) or 0.0))
                rep_seed_off = rep_idx * 10007
                mem_ovs: List[Dict[str, Any]] = []
                mem_fids: List[int] = []
                mem_iters: List[int] = []
                mem_es: List[int] = []
                mem_grps: List[int] = []
                lin_mask_rows: List[np.ndarray] = []
                any_lin_mask_active = int(lin_base_mask.sum()) < lin_base_mask.shape[0]
                for pos, si in enumerate(linear_indices):
                    sp = self.specs_[si]
                    r_sp = sp.num_boost_round if sp.num_boost_round is not None else self.num_boost_round
                    es_sp = (
                        sp.early_stopping_rounds if sp.early_stopping_rounds is not None else self.early_stopping_rounds
                    )
                    sp_lin_mask = (
                        np.ascontiguousarray(lin_base_mask & lin_sparse_mask, dtype=np.uint8)
                        if (sp.sparse_pruned and lin_sparse_mask is not None and lin_n_pruned > 0)
                        else lin_base_mask
                    )
                    if int(sp_lin_mask.sum()) < sp_lin_mask.shape[0]:
                        any_lin_mask_active = True
                    for f in range(self.nfold_):
                        ov = _canonicalize_params(sp.params)
                        ov["linear_tree"] = True
                        ov["seed"] = self.seed + rep_seed_off + si * 100 + f
                        mem_ovs.append(ov)
                        mem_fids.append(f)
                        mem_iters.append(r_sp)
                        mem_es.append(es_sp)
                        mem_grps.append(pos)
                        lin_mask_rows.append(sp_lin_mask)
                lin_masks = (
                    np.ascontiguousarray(np.vstack(lin_mask_rows), dtype=np.uint8) if any_lin_mask_active else None
                )
                if nested_lin_datasets is not None and fids_r is fids:
                    lin_bsts_per_pos: List[List[Booster]] = [[] for _ in range(len(linear_indices))]
                    oof_lin = np.full((n_rows, len(linear_indices)), np.nan, dtype=np.float64)
                    dt_lin = 0.0
                    lin_deadline_f = (time.perf_counter() + lin_tl) if lin_tl is not None else None
                    for f in range(self.nfold_):
                        rem_lin_f: Optional[float] = None
                        if lin_deadline_f is not None:
                            rem_left_lf = lin_deadline_f - time.perf_counter()
                            if rem_left_lf <= 0.0:
                                self.time_limit_reached_ = True
                                break
                            rem_lin_f = rem_left_lf / float(max(1, self.nfold_ - f))
                        f_ovs_l: List[Dict[str, Any]] = []
                        f_iters_l: List[int] = []
                        f_es_l: List[int] = []
                        f_grps_l: List[int] = []
                        f_masks_l: List[np.ndarray] = []
                        for pos, si in enumerate(linear_indices):
                            sp = self.specs_[si]
                            r_sp = int(sp.num_boost_round if sp.num_boost_round is not None else self.num_boost_round)
                            es_sp = int(
                                sp.early_stopping_rounds
                                if sp.early_stopping_rounds is not None
                                else self.early_stopping_rounds
                            )
                            sp_lin_mask = (
                                np.ascontiguousarray(lin_base_mask & lin_sparse_mask, dtype=np.uint8)
                                if (sp.sparse_pruned and lin_sparse_mask is not None and lin_n_pruned > 0)
                                else lin_base_mask
                            )
                            ov = _canonicalize_params(sp.params)
                            ov["linear_tree"] = True
                            ov["seed"] = self.seed + rep_seed_off + si * 100 + f
                            f_ovs_l.append(ov)
                            f_iters_l.append(r_sp)
                            f_es_l.append(es_sp)
                            f_grps_l.append(pos)
                            f_masks_l.append(sp_lin_mask)
                        res_lf = train_fold_members(
                            train_set=nested_lin_datasets[f],
                            base_params=lin_ds_params,
                            member_overrides=f_ovs_l,
                            member_fold_ids=[f] * len(linear_indices),
                            member_max_iterations=f_iters_l,
                            member_early_stopping_rounds=f_es_l,
                            member_oof_groups=f_grps_l,
                            num_oof_groups=len(linear_indices),
                            fold_ids=fids_r,
                            num_boost_round=max(f_iters_l),
                            early_stopping_rounds=self.early_stopping_rounds,
                            member_feature_masks=(
                                np.ascontiguousarray(np.vstack(f_masks_l), dtype=np.uint8)
                                if any_lin_mask_active
                                else None
                            ),
                            return_oof=True,
                            time_limit=rem_lin_f,
                        )
                        if res_lf.get("time_limit_reached", False):
                            self.time_limit_reached_ = True
                        dt_lin += float(res_lf["train_ms"]) / 1000.0
                        va_m_lf = fids_r == f
                        oof_lf = res_lf["oof_predictions"]
                        assert oof_lf is not None
                        for pos in range(len(linear_indices)):
                            lin_bsts_per_pos[pos].append(res_lf["boosters"][pos])
                            oof_lin[va_m_lf, pos] = oof_lf[va_m_lf, pos]
                    if rep_idx > 0 and any(
                        len(lin_bsts_per_pos[p]) < self.nfold_
                        or any(b.num_trees() == 0 for b in lin_bsts_per_pos[p])
                        or not np.all(np.isfinite(oof_lin[:, p]))
                        for p in range(len(linear_indices))
                    ):
                        self.time_limit_reached_ = True
                        break
                    for pos, si in enumerate(linear_indices):
                        sp = self.specs_[si]
                        fam_bsts = lin_bsts_per_pos[pos]
                        self.family_boosters_[si].extend(fam_bsts)
                        oof_raw[:, si] += oof_lin[:, pos] * inv_n_repeats
                        n_all = sum(b.num_trees() for b in fam_bsts)
                        n_eff = sum(b.best_iteration if b.best_iteration > 0 else b.num_trees() for b in fam_bsts)
                        _accum_family_stats(
                            si,
                            {
                                "name": sp.name,
                                "imbalance": "standard",
                                "boosting": "gbdt",
                                "extra_trees": False,
                                "oblique": False,
                                "linear_tree": True,
                                "train_s": dt_lin / max(1, len(linear_indices)),
                                "trees_trained": int(n_all),
                                "effective_trees": int(n_eff),
                                "trees_per_sec": float(n_all / max(dt_lin, 1e-9)),
                                "peak_vram_mb": 0.0,
                            },
                            rep_idx,
                        )
                    lin_completed_reps += 1
                    continue
                res_lin = train_fold_members(
                    train_set=ds_lin,
                    base_params=lin_ds_params,
                    member_overrides=mem_ovs,
                    member_fold_ids=mem_fids,
                    member_max_iterations=mem_iters,
                    member_early_stopping_rounds=mem_es,
                    member_oof_groups=mem_grps,
                    num_oof_groups=len(linear_indices),
                    fold_ids=fids_r,
                    num_boost_round=max(mem_iters),
                    early_stopping_rounds=self.early_stopping_rounds,
                    member_feature_masks=lin_masks,
                    return_oof=True,
                    time_limit=lin_tl,
                )
                if res_lin.get("time_limit_reached", False):
                    self.time_limit_reached_ = True
                if rep_idx > 0 and any(b.num_trees() == 0 for b in res_lin["boosters"]):
                    self.time_limit_reached_ = True
                    break
                oof_lin = res_lin["oof_predictions"]
                assert oof_lin is not None
                dt_lin = float(res_lin["train_ms"]) / 1000.0
                for pos, si in enumerate(linear_indices):
                    sp = self.specs_[si]
                    fam_bsts = res_lin["boosters"][pos * self.nfold_ : (pos + 1) * self.nfold_]
                    self.family_boosters_[si].extend(fam_bsts)
                    oof_raw[:, si] += oof_lin[:, pos] * inv_n_repeats
                    n_all = sum(b.num_trees() for b in fam_bsts)
                    n_eff = sum(b.best_iteration if b.best_iteration > 0 else b.num_trees() for b in fam_bsts)
                    _accum_family_stats(
                        si,
                        {
                            "name": sp.name,
                            "imbalance": "standard",
                            "boosting": "gbdt",
                            "extra_trees": False,
                            "oblique": False,
                            "linear_tree": True,
                            "train_s": dt_lin / max(1, len(linear_indices)),
                            "trees_trained": int(n_all),
                            "effective_trees": int(n_eff),
                            "trees_per_sec": float(n_all / max(dt_lin, 1e-9)),
                            "peak_vram_mb": 0.0,
                        },
                        rep_idx,
                    )
                lin_completed_reps += 1
            if 0 < lin_completed_reps < len(fids_list):
                rep_rescale = float(len(fids_list)) / float(lin_completed_reps)
                for si in linear_indices:
                    oof_raw[:, si] *= rep_rescale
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
                rff_model.cv_loss_ = _eval_oof_loss(rff_oof_acc, self.y_train_, task=self.task, space="raw")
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
        if self.neural_tabular is True:
            want_neural = rff_obj_ok and not _is_scipy_spmatrix(X) and n_nt_total >= 1 and n_rows >= max(4, self.nfold_)
        elif self.neural_tabular == "auto":
            # Scalar CPU GEMM is intended for compact tables; GPU handles up to 100k rows x 500 cols.
            max_nt_rows = 100_000 if is_cuda_dev else 3_000
            max_nt_cols = 500 if is_cuda_dev else 40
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
            nt_dev = "cuda" if is_cuda_dev else "cpu"
            nt_fids_runs = (
                list(fids_list) if (self.repeated_cv_mode_ == "true_repeated" and len(fids_list) > 1) else [fids]
            )
            nt_cfgs = _neural_configs_native(
                self.task,
                self.preset,
                n_rows=n_rows,
                n_num=len(nt_num_cols),
                n_cat=len(nt_cat_cols),
                is_cuda=is_cuda_dev,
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
        # so zero-tree or partially populated folds never corrupt the OOF matrix.
        if eff_time_limit is not None and m_total > 0:
            nt_idx_set = set(self._neural_spec_indices_)
            complete_specs: List[int] = []
            balanced_specs: List[int] = []
            for si in range(m_total):
                col_oof = oof_raw[:, si, :] if self.task == "multiclass" else oof_raw[:, si]
                if not np.all(np.isfinite(col_oof)):
                    continue
                if si == self._rff_spec_idx_ or si in nt_idx_set:
                    complete_specs.append(si)
                    balanced_specs.append(si)
                    continue
                bsts_si = self.family_boosters_[si]
                if len(bsts_si) >= self.nfold_ and all(b.num_trees() > 0 for b in bsts_si):
                    complete_specs.append(si)
                    tree_cnts = [b.num_trees() for b in bsts_si]
                    med_trees = float(np.median(tree_cnts))
                    if min(tree_cnts) >= max(1, int(0.25 * med_trees)):
                        balanced_specs.append(si)
            valid_specs = balanced_specs if balanced_specs else complete_specs
            if not valid_specs:
                raise FalcataError(
                    f"DiverseEnsemble time_limit={eff_time_limit:g}s expired before any complete "
                    f"{self.nfold_}-fold family finished training; increase time_limit or use preset='fast'."
                )
            if len(valid_specs) < m_total:
                old_to_compact = {old_i: new_i for new_i, old_i in enumerate(valid_specs)}
                self.specs_ = [self.specs_[i] for i in valid_specs]
                self.family_boosters_ = [self.family_boosters_[i] for i in valid_specs]
                self.family_stats_ = [self.family_stats_[i] for i in valid_specs]
                oof_raw = (
                    np.ascontiguousarray(oof_raw[:, valid_specs, :], dtype=np.float64)
                    if self.task == "multiclass"
                    else np.ascontiguousarray(oof_raw[:, valid_specs], dtype=np.float64)
                )
                self._log_target_params = {
                    old_to_compact[k]: v for k, v in self._log_target_params.items() if k in old_to_compact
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
                m_total = len(valid_specs)

        self.oof_raw_ = oof_raw
        for si in range(m_total):
            fam_oof = oof_raw[:, si, :] if self.task == "multiclass" else (oof_raw[:, si] * sig_scale)
            self.family_stats_[si]["oof_metric"] = _eval_oof_loss(fam_oof, self.y_train_, task=self.task, space="raw")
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
            canon_obj in ("binary", "binary_logloss")
            if self.task == "binary"
            else (
                canon_obj in ("regression", "regression_l2", "l2", "rmse", "l2_root")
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

    def _extract_l2_raw_cols(self, X: Any, col_indices: Sequence[int]) -> np.ndarray:
        n_rows = int(X.shape[0]) if hasattr(X, "shape") else len(X)
        if not col_indices or n_rows == 0:
            return np.empty((n_rows, len(col_indices)), dtype=np.float32)
        if PANDAS_INSTALLED and isinstance(X, pd_DataFrame):
            return np.ascontiguousarray(X.iloc[:, list(col_indices)].to_numpy(dtype=np.float32, na_value=np.nan))
        if _is_scipy_spmatrix(X):
            X_sub = X.tocsc() if getattr(X, "format", None) == "coo" else X
            try:
                return np.ascontiguousarray(X_sub[:, list(col_indices)].toarray(), dtype=np.float32)
            except TypeError:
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

    def _clone_for_nested_l2(self, *, inner_nfold: int) -> "DiverseEnsemble":
        """Build an unfitted inner DiverseEnsemble for one outer fold of nested L2 evaluation.

        Intentionally uses ``time_limit=None`` so inner fold F's pipeline (including
        successive halving, family pruning, and stopping) never depends on how long
        outer training or earlier folds took under fold F's labels.
        """
        specs_copy = copy.deepcopy(self.specs_input) if self.specs_input is not None else None
        inner_parse_dt: Union[str, bool] = (
            False if (self.parse_datetimes == "auto" and self.compression is not None) else self.parse_datetimes
        )
        return DiverseEnsemble(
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
            parse_datetimes=inner_parse_dt,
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
        )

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
                fold_ids, y_arr, groups, tr_idx, self.task, self.seed + k * 97, outer_fold=k
            )
            if inner_split is None:
                warnings.warn(
                    f"Skipping nested L2 evaluation: outer fold {k} training split has fewer than 2 unique groups.",
                    UserWarning,
                    stacklevel=2,
                )
                return
            inner_fids, inner_nfold = inner_split
            inner = self._clone_for_nested_l2(inner_nfold=inner_nfold)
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

            m_l1_va = np.asarray(inner.predict(X_va, raw_score=True), dtype=np.float64).ravel()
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
                    m_l2_va = np.asarray(inner.predict(X_va, raw_score=True), dtype=np.float64).ravel()
                    z_l2_va = m_l2_va * sig_scale if (self.task == "binary" and sig_scale != 1.0) else m_l2_va
                    z_l2_nested[va_idx] = z_l2_va
                else:
                    z_l2_nested[va_idx] = z_l1_va
            else:
                z_l2_nested[va_idx] = z_l1_va

        nested_l1_loss = float(_eval_oof_loss(z_l1_nested, self.y_train_, task=self.task, space="raw"))
        nested_l2_loss = float(_eval_oof_loss(z_l2_nested, self.y_train_, task=self.task, space="raw"))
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

        oof_scaled = self.oof_raw_ * sig_scale if sig_scale != 1.0 else self.oof_raw_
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
        l1_loss = _eval_oof_loss(z_l1, self.y_train_, task=self.task, space="raw")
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
            "objective": "binary" if self.task == "binary" else "regression",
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
                    ctypes.c_int(1 if self.task == "binary" else 0),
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
        l2_loss = _eval_oof_loss(z_l2, self.y_train_, task=self.task, space="raw")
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
        is_hybrid_l2 = bool(linear_entries or log_entries or rff_pos is not None or neural_l2_entries)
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
        self._l2_rff_pos = rff_pos
        self._l2_neural_pos = neural_pos
        self._l2_neural_entries = neural_l2_entries
        self.l2_applied_ = True
        self.selected_trees_ = int(total_l1_trees + l2_merged.num_trees())

        if self.task == "binary" and self.y_train_.size > 0:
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
        sig_scale = float(self.base_params.get("sigmoid", 1.0)) if self.task == "binary" else 1.0

        self.compressed_model_ = None
        self._compression_spec = None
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
        self._l2_rff_pos = None
        self._l2_neural_pos = None
        self._l2_neural_entries = []
        self.class_intercepts_ = None
        self.log_target_boosters_ = []
        self._log_target_only_intercept = 0.0
        self.rff_weight_ = 0.0
        self._rff_only_intercept_ = 0.0
        self.neural_weight_ = 0.0
        self._neural_selected_entries_ = []
        self._neural_only_intercept_ = 0.0
        self.multiclass_temperature_ = 1.0
        self.multiclass_temperature_applied_ = False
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
            w_mc, cb_mc, best_alpha_mc, cv_loss_mc, mc_temp, mc_temp_applied = (
                select_multiclass_ensemble_weights_cv_calibrated(
                    self.oof_raw_,
                    self.y_train_,
                    simplex=(method == "nn_logistic_simplex"),
                    alphas=alpha_grid,
                    fold_ids=self.fold_ids_,
                    fit_intercept=True,
                    calibrate_temperature=use_mc_temp,
                    min_rel_improve=mc_min_rel,
                )
            )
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
        rff_idx = getattr(self, "_rff_spec_idx_", None)
        has_rff_candidate = self.rff_model_ is not None and rff_idx is not None
        nt_zoo_map = self._get_neural_zoo_map()
        has_neural_candidate = bool(nt_zoo_map)
        # On regression, always split-merge when any linear_tree spec exists so linear-only
        # selections also receive the regression clip envelope and hybrid compress() path.
        needs_split_merge = (
            has_mixed_linear
            or has_log_target
            or (self.task == "regression" and has_linear_spec)
            or has_rff_candidate
            or has_neural_candidate
        )

        # Single-launch native C++ selection + binary threshold optimization + pruned Booster merge
        # (covers all 17 scalar/binary selectors including rank_mean).
        t0 = time.perf_counter()
        flat_bsts: Optional[List[Booster]] = None
        flat_fids: Optional[List[int]] = None
        if not needs_split_merge and method != "rank_mean":
            flat_bsts = []
            flat_fids = []
            for fam_idx, fold_bsts in enumerate(self.family_boosters_):
                for b in fold_bsts:
                    flat_bsts.append(b)
                    flat_fids.append(fam_idx)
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
                if (self.task == "binary" and self.y_train_.size > 0 and method != "rank_mean")
                else None
            ),
            threshold_beta=self.threshold_beta,
            member_boosters=flat_bsts,
            member_family_ids=flat_fids,
            use_best_iteration=True,
        )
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
                    if log_entries or self.task == "regression":
                        # Keep linear trees in linear_booster_ on regression or alongside log1p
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
                elif self.rff_weight_ != 0.0:
                    self._rff_only_intercept_ = folded_b
                elif self.neural_weight_ != 0.0:
                    self._neural_only_intercept_ = folded_b
                else:
                    # Intercept-only constant Booster (e.g., constant labels with split-merge families).
                    tmpl_bst = next((fb[0] for fb in self.family_boosters_ if fb), None)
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
        unified = getattr(self, "unified_booster_", None)
        lin_bst = getattr(self, "linear_booster_", None)
        log_bsts = list(getattr(self, "log_target_boosters_", ()))
        rff_m = getattr(self, "rff_model_", None)
        rff_w = float(getattr(self, "rff_weight_", 0.0))
        has_rff = rff_m is not None and rff_w != 0.0
        nt_entries = self._get_selected_neural_entries()
        has_nt = bool(nt_entries)
        if not log_bsts and not has_rff and not has_nt:
            return None

        n_raw = getattr(self, "_n_raw_features", None)
        if n_raw is None:
            if unified is not None:
                n_raw = int(unified.num_feature())
            elif lin_bst is not None:
                n_raw = int(lin_bst.num_feature())
            elif log_bsts:
                n_raw = int(log_bsts[0][0].num_feature())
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
        if len(log_bsts) > 256 or len(neural_terms) > 256 or nc_eff > 64:
            return None

        sig_scale = float(self.base_params.get("sigmoid", 1.0)) if self.task == "binary" else 1.0
        scalar_intercept = 0.0
        class_intercepts: Optional[np.ndarray] = None
        if unified is None and lin_bst is None:
            if self.task == "multiclass":
                class_intercepts = self.class_intercepts_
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
        if unified is not None or lin_bst is not None or log_bsts:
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
            return False
        kw = kwargs or {}
        if self._has_cuda_hybrid_preference(X, kw):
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

    def _prepare_df_for_compressed_hybrid(self, X: Any, *, validate_features: bool = False) -> Any:
        """Align DataFrame column order and coerce string/non-category vocab columns for compressed native hybrids."""
        if not (PANDAS_INSTALLED and isinstance(X, pd_DataFrame)):
            return X
        import pandas as _pd  # noqa: PLC0415

        df = X
        expected_names = getattr(self, "feature_names_", None)
        if expected_names is not None and not validate_features:
            got_names = [str(c) for c in df.columns]
            if got_names != list(expected_names) and set(got_names) == set(expected_names):
                str_to_col = {str(c): c for c in df.columns}
                df = df[[str_to_col[n] for n in expected_names]]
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
        """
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
                    "Hybrid L2 residual stacker includes linear_tree, log1p, RFF, or TabM neural members "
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

    def compress(self, method: str, **kwargs: Any) -> Any:
        """Losslessly compress the compiled ensemble Booster using the specified compressor."""
        from .compressor import compress as _compress  # noqa: PLC0415

        if self.selection_ is not None and self.selection_.prediction_space != "raw":
            raise FalcataError(
                f"Selection method {self.selection_.method!r} operates in {self.selection_.prediction_space!r} "
                "space and cannot be compressed into a single additive Booster."
            )
        lin_bst = getattr(self, "linear_booster_", None)
        log_bsts = list(getattr(self, "log_target_boosters_", ()))
        rff_m = getattr(self, "rff_model_", None)
        rff_w = float(getattr(self, "rff_weight_", 0.0))
        has_rff = rff_m is not None and rff_w != 0.0
        nt_entries_comp = self._get_selected_neural_entries()
        nt_m = getattr(self, "neural_model_", None)
        nt_w = float(getattr(self, "neural_weight_", 0.0))
        has_nt = bool(nt_entries_comp)
        if getattr(self, "l2_applied_", False) and getattr(self, "l2_booster_", None) is not None:
            if getattr(self, "_l2_is_hybrid_", False):
                raise FalcataError(
                    "Hybrid L2 residual stacker includes linear_tree, log1p, RFF, or TabM neural members "
                    "and does not support Booster compression; use DiverseEnsemble.predict(X) or meta_learner='linear'."
                )
            assert self.l1_strided_booster_ is not None
            assert self._l2_surviving_weights is not None
            l2_kw = {k: v for k, v in kwargs.items() if k != "X_sample"}
            if method == "auto":
                self.compressed_model_ = _compress(self.to_booster(), method="auto", **l2_kw)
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
            (lin_bst is not None or log_bsts or has_rff or has_nt)
            and method == "auto"
            and self.selection_ is not None
            and self.selection_.prediction_space == "raw"
            and (
                (lin_bst is not None and not log_bsts and not has_rff and not has_nt)
                or getattr(self, "_hybrid_booster_", None) is not None
                or self._build_hybrid_booster() is not None
            )
        ):
            auto_kw = {k: v for k, v in kwargs.items() if k != "X_sample"}
            self.compressed_model_ = _compress(self.to_booster(), method="auto", **auto_kw)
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
        state.setdefault("log_target_boosters_", [])
        state.setdefault("_log_target_params", {})
        state.setdefault("_log_target_only_intercept", 0.0)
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
        state.setdefault("_l2_rff_pos", None)
        state.setdefault("_l2_neural_pos", None)
        state.setdefault("_hybrid_booster_", None)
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
            elif self.compression is not None:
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

    def predict(self, X: Any, *, raw_score: bool = False, **kwargs: Any) -> np.ndarray:  # noqa: PLR0911
        """Predict using the compiled, pruned native Booster(s)."""
        if self.selection_ is None:
            raise FalcataError("DiverseEnsemble has not been fitted yet.")
        X = self._apply_parse_datetimes(X)
        if self.compressed_model_ is not None:
            has_comp_hybrid = bool(
                getattr(self, "linear_booster_", None) is not None
                or getattr(self, "log_target_boosters_", ())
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
                if _is_scipy_spmatrix(X):
                    return np.asarray(
                        self.to_booster().predict(X, raw_score=raw_score, **kwargs),
                        dtype=np.float64,
                    )
                if has_comp_hybrid:
                    X = self._prepare_df_for_compressed_hybrid(
                        X, validate_features=bool(kwargs.get("validate_features", False))
                    )
            return np.asarray(self.compressed_model_.predict(X, raw_score=raw_score, **kwargs), dtype=np.float64)
        res = self.selection_
        sig_scale = float(self.base_params.get("sigmoid", 1.0)) if self.task == "binary" else 1.0
        if res.prediction_space == "raw":
            l2_bst = getattr(self, "l2_booster_", None)
            if getattr(self, "l2_applied_", False) and l2_bst is not None:
                unsupported = [
                    k
                    for k in ("pred_leaf", "pred_contrib", "num_iteration", "start_iteration")
                    if kwargs.get(k) not in (None, False, 0)
                ]
                if unsupported:
                    raise ValueError(
                        f"predict() options {unsupported} are not supported when L2 residual stacking is active."
                    )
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
            unified = getattr(self, "unified_booster_", None)
            lin_bst = getattr(self, "linear_booster_", None)
            log_bsts = list(getattr(self, "log_target_boosters_", ()))
            rff_m = getattr(self, "rff_model_", None)
            rff_w = float(getattr(self, "rff_weight_", 0.0))
            has_rff = rff_m is not None and rff_w != 0.0
            nt_entries_raw = self._get_selected_neural_entries()
            has_nt = bool(nt_entries_raw)
            if unified is None and lin_bst is None and not log_bsts and not has_rff and not has_nt:
                return self._predict_legacy_raw(X, raw_score=raw_score, sig_scale=sig_scale, **kwargs)
            if lin_bst is not None or log_bsts or has_rff or has_nt:
                ctx = (
                    "RFF/Neural hybrid models"
                    if (has_rff or has_nt) and lin_bst is None and not log_bsts
                    else (
                        "log1p-target regression models"
                        if log_bsts and lin_bst is None and not has_rff and not has_nt
                        else "hybrid linear_tree/log1p/RFF/Neural models"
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
                    return np.asarray(hybrid_bst.predict(X, raw_score=raw_score, **h_kw), dtype=np.float64)
                margin_acc: Optional[np.ndarray] = None
                if unified is not None:
                    margin_acc = np.asarray(unified.predict(X, raw_score=True, **kwargs), dtype=np.float64)
                if lin_bst is not None:
                    m2 = np.asarray(lin_bst.predict(X, raw_score=True, **kwargs), dtype=np.float64)
                    clip_b = getattr(self, "_linear_clip_bounds_", None)
                    if clip_b is not None:
                        m2 = np.clip(m2, clip_b[0], clip_b[1])
                    margin_acc = m2 if margin_acc is None else (margin_acc + m2)
                for log_bst, w_l, smear_l, zlo_l, zhi_l in log_bsts:
                    z_hat = np.asarray(log_bst.predict(X, raw_score=True, **kwargs), dtype=np.float64)
                    y_inv = w_l * (np.exp(np.clip(z_hat, zlo_l, zhi_l)) * smear_l - 1.0)
                    margin_acc = y_inv if margin_acc is None else (margin_acc + y_inv)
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
                        float(getattr(self, "_rff_only_intercept_", 0.0))
                        if has_rff
                        else float(getattr(self, "_neural_only_intercept_", 0.0))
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
                return np.asarray(unified.predict(X, raw_score=raw_score, **kwargs), dtype=np.float64)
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
            return np.asarray(unified.predict(X_in, raw_score=raw_score, **pred_kwargs), dtype=np.float64)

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
            X_full_prob = self.transform_features(X)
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
