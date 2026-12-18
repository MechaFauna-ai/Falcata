# coding: utf-8
"""Diverse-tree GPU ensembling, native C++ ensemble selection, and pruned single-Booster export."""

import ctypes
import dataclasses
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .basic import Booster, Dataset, FalcataError, _ConfigAliases, _safe_call
from .compat import PANDAS_INSTALLED, pd_DataFrame
from .ensemble import (
    Bags,
    Ensemble,
    _stable_sigmoid,
    fit_caruana_greedy,
    fit_non_negative_logistic,
    fit_non_negative_ridge,
    merge_boosters,
)
from .imbalance import (
    BalancedROS,
    BalancedRUS,
    Bootstrap,
    RowPolicy,
    Subsample,
    build_row_mult,
    find_tomek_links,
)
from .libpath import _LIB
from .oblique import ObliquePool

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
    """

    name: str
    params: Dict[str, Any] = field(default_factory=dict)
    num_boost_round: Optional[int] = None
    oblique: bool = False
    early_stopping_rounds: Optional[int] = None
    rows: Optional[RowPolicy] = None
    tomek: bool = False

    def __post_init__(self) -> None:
        if self.rows is not None and not isinstance(self.rows, (BalancedRUS, BalancedROS, Subsample, Bootstrap)):
            raise TypeError(
                f"ModelSpec.rows must be BalancedRUS, BalancedROS, Subsample, Bootstrap or None, "
                f"got {type(self.rows).__name__}"
            )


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


def _weighted_mean(values: np.ndarray, sample_weight: Optional[np.ndarray]) -> float:
    if sample_weight is None:
        return float(np.mean(values))
    w_sum = float(np.sum(sample_weight))
    if not (w_sum > 0.0):
        raise ValueError("sample_weight must have positive sum")
    return float(np.sum(values * sample_weight) / w_sum)


def _binary_logloss_raw(raw: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None) -> float:
    z = np.asarray(raw, dtype=np.float64)
    yb = (np.asarray(y, dtype=np.float64) > 0.0).astype(np.float64)
    sp = np.where(z >= 0.0, z + np.log1p(np.exp(-np.abs(z))), np.log1p(np.exp(-np.abs(z))))
    return _weighted_mean(sp - yb * z, sample_weight)


def _binary_logloss_prob(prob: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None) -> float:
    p = np.clip(np.asarray(prob, dtype=np.float64), 1e-15, 1.0 - 1e-15)
    yb = (np.asarray(y, dtype=np.float64) > 0.0).astype(np.float64)
    return _weighted_mean(-(yb * np.log(p) + (1.0 - yb) * np.log(1.0 - p)), sample_weight)


def _rmse(pred: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None) -> float:
    diff = np.asarray(pred, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    return float(np.sqrt(_weighted_mean(diff * diff, sample_weight)))


def _eval_oof_loss(
    pred: np.ndarray,
    y: np.ndarray,
    *,
    task: str,
    space: str,
    sample_weight: Optional[np.ndarray] = None,
) -> float:
    if task == "regression":
        return _rmse(pred, y, sample_weight=sample_weight)
    if space == "prob":
        return _binary_logloss_prob(pred, y, sample_weight=sample_weight)
    return _binary_logloss_raw(pred, y, sample_weight=sample_weight)


def _canonicalize_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """Rewrite known Falcata/LightGBM parameter aliases to canonical keys (canonical key wins within a dict)."""
    if not params:
        return {}
    if _ConfigAliases.aliases is None:
        _ConfigAliases.aliases = _ConfigAliases._get_all_param_aliases()
    alias_to_canon: Dict[str, str] = {}
    for canon, alias_list in _ConfigAliases.aliases.items():
        for alias in alias_list:
            alias_to_canon[alias] = canon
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


def _rank_normalize_cols(mat: np.ndarray) -> np.ndarray:
    """Tie-aware average-rank normalization to [0, 1] per column (batch ranking; not calibrated probabilities)."""
    n, m = mat.shape
    if n <= 1:
        return np.full_like(mat, 0.5, dtype=np.float64)
    out = np.empty_like(mat, dtype=np.float64)
    denom = float(n - 1)
    for j in range(m):
        col = mat[:, j]
        order = np.argsort(col, kind="mergesort")
        sorted_vals = col[order]
        change = np.empty(n + 1, dtype=bool)
        change[0] = True
        change[-1] = True
        change[1:-1] = sorted_vals[1:] != sorted_vals[:-1]
        bounds = np.flatnonzero(change)
        starts = bounds[:-1]
        ends = bounds[1:]
        avg_ranks = 0.5 * (starts + ends - 1) / denom
        sorted_ranks = np.repeat(avg_ranks, ends - starts)
        ranks = np.empty(n, dtype=np.float64)
        ranks[order] = sorted_ranks
        out[:, j] = ranks
    return out


def _neg_roc_auc(scores: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None) -> float:
    """Tie-aware (optionally weighted) 1 - ROC-AUC for ranking diagnostics."""
    sc = np.asarray(scores, dtype=np.float64).ravel()
    yb = (np.asarray(y, dtype=np.float64).ravel() > 0.0).astype(np.float64)
    sw = (
        np.ones_like(yb, dtype=np.float64)
        if sample_weight is None
        else np.asarray(sample_weight, dtype=np.float64).ravel()
    )
    pos_w = float(np.sum(sw * yb))
    neg_w = float(np.sum(sw * (1.0 - yb)))
    if pos_w <= 0.0 or neg_w <= 0.0:
        return 0.5
    order = np.argsort(-sc, kind="mergesort")
    sorted_sc = sc[order]
    sorted_y = yb[order]
    sorted_w = sw[order]
    n = len(sc)
    change = np.empty(n + 1, dtype=bool)
    change[0] = True
    change[-1] = True
    change[1:-1] = sorted_sc[1:] != sorted_sc[:-1]
    bounds = np.flatnonzero(change)
    starts = bounds[:-1]
    ends = bounds[1:]
    # Trapezoidal integration over equal-score tie groups (matches C++ ComputeNegROCAUC).
    tp_prev = 0.0
    fp_prev = 0.0
    area = 0.0
    for s, e in zip(starts, ends, strict=True):
        w_grp = sorted_w[s:e]
        y_grp = sorted_y[s:e]
        tp_cur = tp_prev + float(np.sum(w_grp * y_grp))
        fp_cur = fp_prev + float(np.sum(w_grp * (1.0 - y_grp)))
        area += (fp_cur - fp_prev) * 0.5 * (tp_cur + tp_prev)
        tp_prev = tp_cur
        fp_prev = fp_cur
    return float(1.0 - area / (pos_w * neg_w))


def default_diverse_specs(
    task: str = "binary",
    *,
    has_categoricals: bool = False,
    include_oblique: bool = True,
    preset: str = "standard",
) -> List[ModelSpec]:
    """Return a curated diverse zoo of Falcata tree families (GBDT, Extra-Trees, DART, RF, ERT, Oblique).

    Parameters
    ----------
    task : {"binary", "regression"}
        Task family.
    has_categoricals : bool, default=False
        Include TFDF-style ``cat_random_search`` categorical tree variants.
    include_oblique : bool, default=True
        Include ``ObliquePool`` sparse oblique tree variants (GBDT, Extra-Trees GBDT, ERT).
    preset : {"fast", "standard", "automl"}, default="standard"
        Size of the candidate zoo (8, ~14, or ~24 distinct tree families).
    """
    if task not in ("binary", "regression"):
        raise ValueError(f"task must be 'binary' or 'regression', got {task!r}")
    if preset not in ("fast", "standard", "automl"):
        raise ValueError(f"preset must be 'fast', 'standard', or 'automl', got {preset!r}")

    specs: List[ModelSpec] = [
        # 1. Core GBDT spectrum (shallow -> balanced -> deep)
        ModelSpec(
            name="gbdt_shallow",
            params={
                "boosting": "gbdt",
                "max_depth": 4,
                "num_leaves": 15,
                "learning_rate": 0.08,
                "feature_fraction": 0.8,
                "min_data_in_leaf": 20,
                "lambda_l2": 1.0,
            },
        ),
        ModelSpec(
            name="gbdt_balanced",
            params={
                "boosting": "gbdt",
                "max_depth": 6,
                "num_leaves": 63,
                "learning_rate": 0.05,
                "feature_fraction": 0.75,
                "min_data_in_leaf": 20,
                "lambda_l2": 1.0,
            },
        ),
        ModelSpec(
            name="gbdt_deep",
            params={
                "boosting": "gbdt",
                "max_depth": 10,
                "num_leaves": 255,
                "learning_rate": 0.03,
                "feature_fraction": 0.65,
                "min_data_in_leaf": 30,
                "lambda_l2": 5.0,
            },
        ),
        # 2. Extra-Trees GBDT (TFDF randomized split thresholds on GPU)
        ModelSpec(
            name="et_gbdt_med",
            params={
                "boosting": "gbdt",
                "extra_trees": True,
                "max_depth": 7,
                "num_leaves": 63,
                "learning_rate": 0.05,
                "feature_fraction": 0.8,
                "feature_fraction_bynode": 0.7,
                "min_data_in_leaf": 15,
                "lambda_l2": 1.0,
            },
        ),
        # 3. GPU-native DART
        ModelSpec(
            name="dart_med",
            params={
                "boosting": "dart",
                "max_depth": 6,
                "num_leaves": 63,
                "learning_rate": 0.1,
                "drop_rate": 0.1,
                "feature_fraction": 0.75,
                "min_data_in_leaf": 20,
                "lambda_l2": 1.0,
            },
            num_boost_round=250,
            early_stopping_rounds=0,
        ),
        # 4. Random Forest (RF) inside CUDAEnsembleTrainer (deep unconstrained + Breiman log-odds leaves on binary)
        ModelSpec(
            name="rf_deep",
            params={
                "boosting": "rf",
                "max_depth": -1,
                "num_leaves": 1024,
                "bagging_fraction": 0.75,
                "bagging_freq": 1,
                "feature_fraction": 0.7,
                "feature_fraction_bynode": 0.5,
                "min_data_in_leaf": 5,
                "lambda_l2": 0.1,
                **({"rf_breiman_leaves": True, "rf_leaf_smoothing": 2.0} if task == "binary" else {}),
            },
            num_boost_round=250,
            early_stopping_rounds=0,
        ),
        # 5. Extremely Randomized Forest (ERT: RF + extra_trees)
        ModelSpec(
            name="ert_deep",
            params={
                "boosting": "rf",
                "extra_trees": True,
                "max_depth": -1,
                "num_leaves": 1024,
                "bagging_fraction": 0.85,
                "bagging_freq": 1,
                "feature_fraction": 0.8,
                "feature_fraction_bynode": 0.6,
                "min_data_in_leaf": 3,
                "lambda_l2": 0.1,
                **({"rf_breiman_leaves": True, "rf_leaf_smoothing": 2.0} if task == "binary" else {}),
            },
            num_boost_round=300,
            early_stopping_rounds=0,
        ),
    ]

    if preset in ("standard", "automl"):
        specs.extend(
            [
                ModelSpec(
                    name="gbdt_path_smooth_pruned",
                    params={
                        "boosting": "gbdt",
                        "max_depth": 8,
                        "num_leaves": 127,
                        "learning_rate": 0.04,
                        "feature_fraction": 0.7,
                        "feature_fraction_bynode": 0.7,
                        "path_smoothing": 10.0,
                        "post_prune_gamma": 0.5,
                        "min_data_in_leaf": 15,
                        "lambda_l2": 2.0,
                    },
                ),
                ModelSpec(
                    name="gbdt_heavy_reg",
                    params={
                        "boosting": "gbdt",
                        "max_depth": 7,
                        "num_leaves": 63,
                        "learning_rate": 0.03,
                        "feature_fraction": 0.6,
                        "bagging_fraction": 0.8,
                        "bagging_freq": 1,
                        "lambda_l1": 1.0,
                        "lambda_l2": 10.0,
                        "min_data_in_leaf": 40,
                    },
                ),
                ModelSpec(
                    name="et_gbdt_deep",
                    params={
                        "boosting": "gbdt",
                        "extra_trees": True,
                        "max_depth": 10,
                        "num_leaves": 255,
                        "learning_rate": 0.04,
                        "feature_fraction": 0.75,
                        "feature_fraction_bynode": 0.6,
                        "min_data_in_leaf": 10,
                        "lambda_l2": 2.0,
                    },
                ),
                ModelSpec(
                    name="dart_et",
                    params={
                        "boosting": "dart",
                        "extra_trees": True,
                        "max_depth": 7,
                        "num_leaves": 63,
                        "learning_rate": 0.12,
                        "drop_rate": 0.1,
                        "feature_fraction": 0.8,
                        "min_data_in_leaf": 15,
                        "lambda_l2": 1.0,
                    },
                    num_boost_round=250,
                    early_stopping_rounds=0,
                ),
            ]
        )
        if has_categoricals:
            specs.append(
                ModelSpec(
                    name="gbdt_cat_rand",
                    params={
                        "boosting": "gbdt",
                        "cat_random_search": 16,
                        "max_depth": 7,
                        "num_leaves": 63,
                        "learning_rate": 0.05,
                        "feature_fraction": 0.75,
                        "min_data_in_leaf": 20,
                        "lambda_l2": 2.0,
                    },
                )
            )

    if preset == "automl":
        specs.extend(
            [
                ModelSpec(
                    name="gbdt_lr02_leaves127",
                    params={
                        "boosting": "gbdt",
                        "max_depth": 8,
                        "num_leaves": 127,
                        "learning_rate": 0.02,
                        "feature_fraction": 0.7,
                        "bagging_fraction": 0.85,
                        "bagging_freq": 1,
                        "min_data_in_leaf": 20,
                        "lambda_l2": 3.0,
                    },
                ),
                ModelSpec(
                    name="gbdt_wide_leaves255",
                    params={
                        "boosting": "gbdt",
                        "max_depth": 11,
                        "num_leaves": 255,
                        "learning_rate": 0.025,
                        "feature_fraction": 0.55,
                        "feature_fraction_bynode": 0.7,
                        "min_data_in_leaf": 25,
                        "lambda_l2": 8.0,
                    },
                ),
                ModelSpec(
                    name="gbdt_stumps_d3",
                    params={
                        "boosting": "gbdt",
                        "max_depth": 3,
                        "num_leaves": 7,
                        "learning_rate": 0.1,
                        "feature_fraction": 0.85,
                        "min_data_in_leaf": 20,
                        "lambda_l2": 0.5,
                    },
                ),
                ModelSpec(
                    name="et_gbdt_shallow",
                    params={
                        "boosting": "gbdt",
                        "extra_trees": True,
                        "max_depth": 5,
                        "num_leaves": 31,
                        "learning_rate": 0.07,
                        "feature_fraction": 0.85,
                        "min_data_in_leaf": 15,
                        "lambda_l2": 0.5,
                    },
                ),
                ModelSpec(
                    name="et_gbdt_bagged",
                    params={
                        "boosting": "gbdt",
                        "extra_trees": True,
                        "max_depth": 8,
                        "num_leaves": 127,
                        "learning_rate": 0.035,
                        "bagging_fraction": 0.75,
                        "bagging_freq": 1,
                        "feature_fraction": 0.7,
                        "path_smoothing": 5.0,
                        "min_data_in_leaf": 10,
                        "lambda_l2": 2.0,
                    },
                ),
                ModelSpec(
                    name="dart_deep",
                    params={
                        "boosting": "dart",
                        "max_depth": 8,
                        "num_leaves": 127,
                        "learning_rate": 0.08,
                        "drop_rate": 0.12,
                        "feature_fraction": 0.65,
                        "min_data_in_leaf": 20,
                        "lambda_l2": 3.0,
                    },
                    num_boost_round=300,
                    early_stopping_rounds=0,
                ),
                ModelSpec(
                    name="rf_wide",
                    params={
                        "boosting": "rf",
                        "max_depth": -1,
                        "num_leaves": 2048,
                        "bagging_fraction": 0.7,
                        "bagging_freq": 1,
                        "feature_fraction": 0.5,
                        "feature_fraction_bynode": 0.4,
                        "min_data_in_leaf": 3,
                        "lambda_l2": 0.05,
                        **({"rf_breiman_leaves": True, "rf_leaf_smoothing": 2.0} if task == "binary" else {}),
                    },
                    num_boost_round=300,
                    early_stopping_rounds=0,
                ),
                ModelSpec(
                    name="ert_med",
                    params={
                        "boosting": "rf",
                        "extra_trees": True,
                        "max_depth": 12,
                        "num_leaves": 512,
                        "bagging_fraction": 0.8,
                        "bagging_freq": 1,
                        "feature_fraction": 0.75,
                        "feature_fraction_bynode": 0.5,
                        "min_data_in_leaf": 5,
                        "lambda_l2": 0.2,
                        **({"rf_breiman_leaves": True, "rf_leaf_smoothing": 3.0} if task == "binary" else {}),
                    },
                    num_boost_round=300,
                    early_stopping_rounds=0,
                ),
            ]
        )
        if has_categoricals:
            specs.append(
                ModelSpec(
                    name="et_gbdt_cat_rand",
                    params={
                        "boosting": "gbdt",
                        "extra_trees": True,
                        "cat_random_search": 24,
                        "max_depth": 8,
                        "num_leaves": 127,
                        "learning_rate": 0.04,
                        "feature_fraction": 0.75,
                        "min_data_in_leaf": 15,
                        "lambda_l2": 3.0,
                    },
                )
            )

    if include_oblique:
        specs.append(
            ModelSpec(
                name="oblique_gbdt",
                params={
                    "boosting": "gbdt",
                    "max_depth": 6,
                    "num_leaves": 63,
                    "learning_rate": 0.05,
                    "feature_fraction": 0.65,
                    "min_data_in_leaf": 20,
                    "lambda_l2": 2.0,
                },
                oblique=True,
            )
        )
        if preset in ("standard", "automl"):
            specs.extend(
                [
                    ModelSpec(
                        name="oblique_et_gbdt",
                        params={
                            "boosting": "gbdt",
                            "extra_trees": True,
                            "max_depth": 8,
                            "num_leaves": 127,
                            "learning_rate": 0.04,
                            "feature_fraction": 0.7,
                            "min_data_in_leaf": 15,
                            "lambda_l2": 2.0,
                        },
                        oblique=True,
                    ),
                    ModelSpec(
                        name="oblique_ert",
                        params={
                            "boosting": "rf",
                            "extra_trees": True,
                            "max_depth": -1,
                            "num_leaves": 1024,
                            "bagging_fraction": 0.85,
                            "bagging_freq": 1,
                            "feature_fraction": 0.7,
                            "feature_fraction_bynode": 0.5,
                            "min_data_in_leaf": 5,
                            "lambda_l2": 0.1,
                            **({"rf_breiman_leaves": True, "rf_leaf_smoothing": 2.0} if task == "binary" else {}),
                        },
                        num_boost_round=250,
                        oblique=True,
                        early_stopping_rounds=0,
                    ),
                ]
            )
        if preset == "automl":
            specs.extend(
                [
                    ModelSpec(
                        name="oblique_gbdt_deep",
                        params={
                            "boosting": "gbdt",
                            "max_depth": 9,
                            "num_leaves": 255,
                            "learning_rate": 0.03,
                            "feature_fraction": 0.55,
                            "min_data_in_leaf": 25,
                            "lambda_l2": 5.0,
                        },
                        oblique=True,
                    ),
                    ModelSpec(
                        name="oblique_dart",
                        params={
                            "boosting": "dart",
                            "max_depth": 7,
                            "num_leaves": 63,
                            "learning_rate": 0.1,
                            "drop_rate": 0.1,
                            "feature_fraction": 0.65,
                            "min_data_in_leaf": 20,
                            "lambda_l2": 2.0,
                        },
                        num_boost_round=250,
                        oblique=True,
                        early_stopping_rounds=0,
                    ),
                ]
            )

    return specs


def imbalanced_diverse_specs(preset: str = "standard") -> List[ModelSpec]:
    """Return imbalance-aware tree families for binary classification with a rare class.

    Each family pairs a tree type (GBDT, Extra-Trees GBDT, Random Forest, ERT) with one imbalance
    remedy: random undersampling (``BalancedRUS``), zero-copy random oversampling (``BalancedROS``),
    Tomek-link cleaning, Focal Loss, or ``is_unbalance`` class weighting. The selector then weighs
    these against the standard families, so a remedy that does not help on a given dataset simply
    receives zero weight. Resampling ratios use ``"auto"``
    (``min(0.5, max(0.05, 5 * minority_rate))``).

    Parameters
    ----------
    preset : {"fast", "standard", "automl"}, default="standard"
        Number of imbalance-aware families: 4, 8, or 11.
    """
    if preset not in ("fast", "standard", "automl"):
        raise ValueError(f"preset must be 'fast', 'standard', or 'automl', got {preset!r}")
    gbdt_bal = {
        "boosting": "gbdt",
        "max_depth": 6,
        "num_leaves": 63,
        "learning_rate": 0.05,
        "feature_fraction": 0.75,
        "min_data_in_leaf": 20,
        "lambda_l2": 1.0,
    }
    rf = {
        "boosting": "rf",
        "max_depth": -1,
        "num_leaves": 1024,
        "bagging_fraction": 0.75,
        "bagging_freq": 1,
        "feature_fraction": 0.7,
        "feature_fraction_bynode": 0.5,
        "min_data_in_leaf": 5,
        "lambda_l2": 0.1,
        "rf_breiman_leaves": True,
        "rf_leaf_smoothing": 2.0,
    }
    rus = BalancedRUS(ratio="auto")
    ros = BalancedROS(ratio="auto")
    specs = [
        ModelSpec(name="gbdt_rus", params=dict(gbdt_bal), rows=rus),
        ModelSpec(name="gbdt_ros", params=dict(gbdt_bal), rows=ros),
        ModelSpec(name="gbdt_focal", params={**gbdt_bal, "objective": "focal", "focal_gamma": 2.0}),
        # "Balanced Random Forest" (Chen, Liaw & Breiman 2004): RF on undersampled majority rows.
        ModelSpec(name="rf_rus", params=dict(rf), rows=rus, num_boost_round=250, early_stopping_rounds=0),
    ]
    if preset in ("standard", "automl"):
        specs.extend(
            [
                ModelSpec(
                    name="et_gbdt_rus",
                    params={
                        "boosting": "gbdt",
                        "extra_trees": True,
                        "max_depth": 7,
                        "num_leaves": 63,
                        "learning_rate": 0.05,
                        "feature_fraction": 0.8,
                        "feature_fraction_bynode": 0.7,
                        "min_data_in_leaf": 15,
                        "lambda_l2": 1.0,
                    },
                    rows=rus,
                ),
                ModelSpec(
                    name="ert_rus",
                    params={**rf, "extra_trees": True, "bagging_fraction": 0.85, "min_data_in_leaf": 3},
                    rows=rus,
                    num_boost_round=300,
                    early_stopping_rounds=0,
                ),
                ModelSpec(
                    name="gbdt_tomek_focal",
                    params={**gbdt_bal, "objective": "focal", "focal_gamma": 1.0},
                    tomek=True,
                ),
                ModelSpec(name="gbdt_is_unbalance", params={**gbdt_bal, "is_unbalance": True}),
            ]
        )
    if preset == "automl":
        specs.extend(
            [
                ModelSpec(
                    name="gbdt_deep_rus",
                    params={
                        "boosting": "gbdt",
                        "max_depth": 10,
                        "num_leaves": 255,
                        "learning_rate": 0.03,
                        "feature_fraction": 0.65,
                        "min_data_in_leaf": 30,
                        "lambda_l2": 5.0,
                    },
                    rows=rus,
                ),
                ModelSpec(
                    name="gbdt_shallow_focal_rus",
                    params={
                        "boosting": "gbdt",
                        "objective": "focal",
                        "focal_gamma": 1.0,
                        "max_depth": 4,
                        "num_leaves": 15,
                        "learning_rate": 0.08,
                        "feature_fraction": 0.8,
                        "min_data_in_leaf": 20,
                        "lambda_l2": 1.0,
                    },
                    rows=rus,
                ),
                ModelSpec(name="rf_ros", params=dict(rf), rows=ros, num_boost_round=250, early_stopping_rounds=0),
            ]
        )
    return specs


def _describe_imbalance(spec: ModelSpec, params: Dict[str, Any]) -> str:
    """Short label of the imbalance remedies a family uses (``""`` when none)."""
    parts: List[str] = []
    if spec.tomek:
        parts.append("tomek")
    if isinstance(spec.rows, BalancedRUS):
        parts.append(f"rus({spec.rows.ratio})")
    elif isinstance(spec.rows, BalancedROS):
        parts.append(f"ros({spec.rows.ratio})")
    canon = _canonicalize_params(params)
    if (
        str(canon.get("objective", "")).lower() in ("focal", "binary_focal", "focal_loss")
        or float(canon.get("focal_gamma", 0.0) or 0.0) > 0.0
    ):
        parts.append(f"focal(gamma={canon.get('focal_gamma', 2.0)})")
    if canon.get("is_unbalance") or canon.get("scale_pos_weight", 1.0) not in (1.0, None):
        parts.append("class_weight")
    return "+".join(parts)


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

    Supported ``method`` values:
    - ``"best"``: keep single best candidate by OOF metric
    - ``"mean"``: uniform mean across all M candidates (margin space)
    - ``"prob_mean"``: uniform mean in probability space (binary only)
    - ``"rank_mean"``: uniform mean of tie-aware batch-normalized ranks (binary ranking diagnostic;
      batch-dependent, not calibrated probabilities and not suitable for single-row inference)
    - ``"top_k"``: uniform margin mean of top-K candidates by OOF metric
    - ``"caruana"``: Caruana et al. (2004) greedy forward selection (MSE / binary logloss)
    - ``"caruana_auc"``: Caruana greedy optimizing ROC-AUC (binary only)
    - ``"nn_ridge"``: native C++ Non-Negative Ridge (regression in raw space; binary in prob space)
    - ``"nn_ridge_simplex"``: native C++ simplex-constrained Non-Negative Ridge
    - ``"nn_logistic"``: native C++ Non-Negative L2 Logistic Regression in raw-margin space (binary)
    - ``"nn_logistic_simplex"``: native C++ simplex-constrained Non-Negative L2 Logistic (binary)
    """
    t0 = time.perf_counter()
    X_raw = np.ascontiguousarray(oof_raw, dtype=np.float64)
    y_arr = np.ascontiguousarray(y, dtype=np.float64).ravel()
    if X_raw.ndim != 2 or X_raw.shape[0] != y_arr.shape[0]:
        raise ValueError(f"oof_raw shape {X_raw.shape} incompatible with y shape {y_arr.shape}")
    _, m = X_raw.shape
    if m <= 0:
        raise ValueError("oof_raw must have at least 1 candidate column")
    if task not in ("binary", "regression"):
        raise ValueError(f"task must be 'binary' or 'regression', got {task!r}")

    sw_arr: Optional[np.ndarray] = None
    if sample_weight is not None:
        sw_arr = np.ascontiguousarray(sample_weight, dtype=np.float64).ravel()
        if sw_arr.shape[0] != y_arr.shape[0]:
            raise ValueError(f"sample_weight length ({sw_arr.shape[0]}) != n_rows ({y_arr.shape[0]})")
        if not np.all(np.isfinite(sw_arr)) or np.any(sw_arr < 0.0) or not (float(np.sum(sw_arr)) > 0.0):
            raise ValueError("sample_weight must be finite, non-negative, and have positive sum")

    fids = np.asarray(fold_ids, dtype=np.int32).ravel() if fold_ids is not None else None
    alpha_grid = (
        [float(a) for a in alphas]
        if alphas is not None
        else (
            [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
            if "ridge" in method
            else [0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
        )
    )

    single_losses = np.array(
        [_eval_oof_loss(X_raw[:, j], y_arr, task=task, space="raw", sample_weight=sw_arr) for j in range(m)],
        dtype=np.float64,
    )

    weights = np.zeros(m, dtype=np.float64)
    intercept = 0.0
    chosen_alpha: Optional[float] = None
    pred_space = "raw"

    if method == "best":
        best_j = int(np.argmin(single_losses))
        weights[best_j] = 1.0
    elif method == "mean":
        weights[:] = 1.0 / m
    elif method == "prob_mean":
        if task != "binary":
            raise ValueError("method='prob_mean' is only valid for binary classification")
        weights[:] = 1.0 / m
        pred_space = "prob"
    elif method == "rank_mean":
        if task != "binary":
            raise ValueError("method='rank_mean' is only valid for binary classification")
        weights[:] = 1.0 / m
        pred_space = "rank"
    elif method == "top_k":
        k_use = max(1, min(int(top_k), m))
        top_idx = np.argsort(single_losses)[:k_use]
        weights[top_idx] = 1.0 / k_use
    elif method in ("caruana", "caruana_auc"):
        if method == "caruana_auc" and task != "binary":
            raise ValueError("method='caruana_auc' is only valid for binary classification")
        c_metric = "roc_auc" if method == "caruana_auc" else ("logloss" if task == "binary" else "mse")
        weights, _ = fit_caruana_greedy(
            X_raw,
            y_arr,
            metric=c_metric,
            max_steps=caruana_steps,
            init_top_k=0,
            sample_weight=sample_weight,
            num_threads=num_threads,
        )
    elif method in ("nn_ridge", "nn_ridge_simplex"):
        simplex = method == "nn_ridge_simplex"
        if task == "binary":
            # In binary classification, Ridge minimizes Brier score in probability space.
            X_fit = _stable_sigmoid(X_raw)
            y_fit = (y_arr > 0.0).astype(np.float64)
            pred_space = "prob"
        else:
            X_fit = X_raw
            y_fit = y_arr
            pred_space = "raw"
        use_intercept = fit_intercept and not (task == "binary" and simplex)
        if fids is not None and len(alpha_grid) > 1:
            uniq_folds = np.unique(fids)
            best_cv = np.inf
            best_a = alpha_grid[0]
            for a in alpha_grid:
                cv_preds = np.empty_like(y_fit)
                for f in uniq_folds:
                    val_mask = fids == f
                    tr_mask = ~val_mask
                    sw_tr = sw_arr[tr_mask] if sw_arr is not None else None
                    w_f, b_f = fit_non_negative_ridge(
                        X_fit[tr_mask],
                        y_fit[tr_mask],
                        alpha=a,
                        fit_intercept=use_intercept,
                        simplex=simplex,
                        sample_weight=sw_tr,
                        num_threads=num_threads,
                    )
                    cv_preds[val_mask] = X_fit[val_mask] @ w_f + b_f
                loss_a = _eval_oof_loss(cv_preds, y_arr, task=task, space=pred_space, sample_weight=sw_arr)
                if loss_a < best_cv:
                    best_cv = loss_a
                    best_a = a
            chosen_alpha = best_a
        else:
            chosen_alpha = alpha_grid[0]
        weights, intercept = fit_non_negative_ridge(
            X_fit,
            y_fit,
            alpha=chosen_alpha,
            fit_intercept=use_intercept,
            simplex=simplex,
            sample_weight=sample_weight,
            num_threads=num_threads,
        )
    elif method in ("nn_logistic", "nn_logistic_simplex"):
        if task != "binary":
            raise ValueError(f"method={method!r} is only valid for binary classification")
        simplex = method == "nn_logistic_simplex"
        pred_space = "raw"
        if fids is not None and len(alpha_grid) > 1:
            uniq_folds = np.unique(fids)
            best_cv = np.inf
            best_a = alpha_grid[0]
            for a in alpha_grid:
                cv_preds = np.empty_like(y_arr)
                for f in uniq_folds:
                    val_mask = fids == f
                    tr_mask = ~val_mask
                    sw_tr = sw_arr[tr_mask] if sw_arr is not None else None
                    w_f, b_f = fit_non_negative_logistic(
                        X_raw[tr_mask],
                        y_arr[tr_mask],
                        alpha=a,
                        fit_intercept=fit_intercept,
                        simplex=simplex,
                        sample_weight=sw_tr,
                        num_threads=num_threads,
                    )
                    cv_preds[val_mask] = X_raw[val_mask] @ w_f + b_f
                loss_a = _binary_logloss_raw(cv_preds, y_arr, sample_weight=sw_arr)
                if loss_a < best_cv:
                    best_cv = loss_a
                    best_a = a
            chosen_alpha = best_a
        else:
            chosen_alpha = alpha_grid[0]
        weights, intercept = fit_non_negative_logistic(
            X_raw,
            y_arr,
            alpha=chosen_alpha,
            fit_intercept=fit_intercept,
            simplex=simplex,
            sample_weight=sample_weight,
            num_threads=num_threads,
        )
    else:
        raise ValueError(f"Unknown selector method={method!r}")

    if pred_space == "prob":
        oof_comb = _stable_sigmoid(X_raw) @ weights + intercept
        oof_metric = _binary_logloss_prob(oof_comb, y_arr, sample_weight=sw_arr)
    elif pred_space == "rank":
        oof_comb = _rank_normalize_cols(X_raw) @ weights
        oof_metric = _neg_roc_auc(oof_comb, y_arr, sample_weight=sw_arr)
    else:
        oof_comb = X_raw @ weights + intercept
        oof_metric = _eval_oof_loss(oof_comb, y_arr, task=task, space="raw", sample_weight=sw_arr)

    return SelectionResult(
        method=method,
        weights=weights,
        intercept=float(intercept),
        alpha=chosen_alpha,
        oof_metric=float(oof_metric),
        prediction_space=pred_space,
        n_selected=int(np.sum(weights > 0.0)),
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
    """

    def __init__(
        self,
        *,
        task: str = "binary",
        specs: Optional[Sequence[ModelSpec]] = None,
        preset: str = "standard",
        base_params: Optional[Dict[str, Any]] = None,
        nfold: int = 5,
        num_boost_round: int = 500,
        early_stopping_rounds: int = 50,
        selector: str = "nn_logistic",
        include_oblique: bool = True,
        oblique_projections: int = 128,
        oblique_density: Union[float, Sequence[float]] = (2.0, 3.0, 5.0),
        batch_mode: str = "by_family",
        device_type: str = "cuda",
        seed: int = 42,
        compression: Optional[str] = None,
        compression_kwargs: Optional[Dict[str, Any]] = None,
        imbalance: Union[str, bool] = "auto",
        imbalance_threshold: float = 0.15,
    ):
        if task not in ("binary", "regression"):
            raise ValueError(f"task must be 'binary' or 'regression', got {task!r}")
        if imbalance not in ("auto", True, False):
            raise ValueError(f"imbalance must be 'auto', True or False, got {imbalance!r}")
        if imbalance is True and task != "binary":
            raise ValueError("imbalance=True requires task='binary'")
        if not 0.0 < float(imbalance_threshold) <= 0.5:
            raise ValueError(f"imbalance_threshold must lie in (0, 0.5], got {imbalance_threshold}")
        if batch_mode not in ("by_family", "all_at_once"):
            raise ValueError(f"batch_mode must be 'by_family' or 'all_at_once', got {batch_mode!r}")
        if nfold < 2:
            raise ValueError(f"nfold must be >= 2, got {nfold}")
        self.task = task
        self.specs_input = list(specs) if specs is not None else None
        self.preset = preset
        self.base_params = dict(base_params) if base_params is not None else {}
        self.nfold = int(nfold)
        self.num_boost_round = int(num_boost_round)
        self.early_stopping_rounds = int(early_stopping_rounds)
        self.selector = selector
        self.include_oblique = bool(include_oblique)
        self.oblique_projections = int(oblique_projections)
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

        self.specs_: List[ModelSpec] = []
        self.minority_rate_: Optional[float] = None
        self.imbalance_applied_: bool = False
        self.tomek_rows_removed_: int = 0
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
        self.selected_uses_oblique_: bool = False
        self.raw_booster_: Optional[Booster] = None
        self.oblique_booster_: Optional[Booster] = None
        self.raw_prob_boosters_: List[Tuple[Booster, float]] = []
        self.oblique_prob_boosters_: List[Tuple[Booster, float]] = []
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

    def _detect_categoricals(self, X: Any) -> Tuple[bool, Optional[List[Any]]]:
        if PANDAS_INSTALLED and isinstance(X, pd_DataFrame):
            cat_cols = [c for c in X.columns if str(X[c].dtype) == "category"]
            num_cols = [c for c in X.columns if str(X[c].dtype) != "category"]
            return len(cat_cols) > 0, num_cols
        return False, None

    def _fit_transform_oblique(self, X: Any) -> Tuple[Any, Optional[ObliquePool], Optional[List[Any]]]:
        if PANDAS_INSTALLED and isinstance(X, pd_DataFrame):
            num_cols = [c for c in X.columns if str(X[c].dtype) != "category"]
            if len(num_cols) < 2:
                return X, None, None
            X_num = np.ascontiguousarray(X[num_cols].to_numpy(dtype=np.float32, copy=False))
            pool = ObliquePool(
                num_projections=self.oblique_projections,
                density=self._resolved_oblique_density(len(num_cols)),
                seed=self.seed,
            )
            X_aug_num = pool.fit_transform(X_num)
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
        pool = ObliquePool(
            num_projections=self.oblique_projections,
            density=self._resolved_oblique_density(X_arr.shape[1]),
            seed=self.seed,
        )
        return pool.fit_transform(X_arr, dtype=out_dtype), pool, None

    def transform_features(self, X: Any) -> Any:
        """Transform raw input ``X`` into the unified feature space expected by :meth:`to_booster`."""
        if self.oblique_pool_ is None:
            return X
        return self._transform_oblique(X)

    def _transform_oblique(self, X: Any) -> Any:
        if self.oblique_pool_ is None:
            raise FalcataError("ObliquePool was not fitted.")
        if PANDAS_INSTALLED and isinstance(X, pd_DataFrame):
            assert self._oblique_num_cols is not None
            X_num = np.ascontiguousarray(X[self._oblique_num_cols].to_numpy(dtype=np.float32, copy=False))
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
        return self.oblique_pool_.transform(X_arr, dtype=out_dtype)

    def _build_spec_row_mults(self, X: Any, y_arr: np.ndarray) -> Dict[int, np.ndarray]:
        """Build each resampled spec's training-row ``uint8`` mask (composed under the CV fold masks)."""
        out: Dict[int, np.ndarray] = {}
        self.tomek_rows_removed_ = 0
        if not any(sp.rows is not None or sp.tomek for sp in self.specs_):
            return out
        tomek_keep: Optional[np.ndarray] = None
        if any(sp.tomek for sp in self.specs_):
            X_num = _numeric_matrix_for_tomek(X)
            if X_num is None:
                warnings.warn(
                    "DiverseEnsemble: Tomek-link cleaning needs at least one numeric feature; "
                    "tomek=True specs train on all rows.",
                    stacklevel=3,
                )
            else:
                tomek_keep, _, _ = find_tomek_links(X_num, y_arr, standardize=True, remove="majority")
                self.tomek_rows_removed_ = int(np.sum(tomek_keep == 0))
        for si, sp in enumerate(self.specs_):
            if sp.rows is None and not (sp.tomek and tomek_keep is not None):
                continue
            base = tomek_keep if sp.tomek else None
            if sp.rows is None:
                out[si] = np.ascontiguousarray(base, dtype=np.uint8)
            else:
                out[si] = build_row_mult(y_arr, rows=sp.rows, base_mask=base, seed=self.seed + 7919 * (si + 1))
        return out

    def _train_group(
        self,
        group_indices: List[int],
        ds: Dataset,
        X_raw_data: Any,
        fold_ids: np.ndarray,
        base_params: Dict[str, Any],
        spec_feature_masks: Optional[Dict[int, np.ndarray]] = None,
        spec_row_mults: Optional[Dict[int, np.ndarray]] = None,
    ) -> Tuple[List[List[Booster]], np.ndarray, List[Dict[str, Any]]]:
        """Train a group of ModelSpecs sharing one constructed Dataset."""
        spec_row_mults = spec_row_mults or {}
        n_rows = ds.num_data()
        n_grp = len(group_indices)
        oof_grp = np.empty((n_rows, n_grp), dtype=np.float64)
        boosters_grp: List[List[Booster]] = []
        stats_grp: List[Dict[str, Any]] = []

        if self.batch_mode == "by_family" or n_grp == 1:
            for pos, spec_idx in enumerate(group_indices):
                sp = self.specs_[spec_idx]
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
                        (self.nfold, spec_feature_masks[spec_idx].shape[0]),
                    )
                ens = Ensemble(
                    params=fam_params,
                    members=Bags(k=self.nfold, base_seed=self.seed + spec_idx * 100),
                    num_boost_round=rounds,
                ).fit(
                    ds,
                    fold_ids=fold_ids,
                    member_feature_masks=fam_masks,
                    base_row_mult=spec_row_mults.get(spec_idx),
                    early_stopping_rounds=es,
                    early_stopping_mode="per_fold",
                    return_oof=True,
                    oof_raw_score=True,
                )
                dt = time.perf_counter() - t0
                assert ens.oof_predictions_ is not None
                oof_grp[:, pos] = ens.oof_predictions_
                boosters_grp.append(ens.boosters_)
                n_trees_fam = sum(b.best_iteration if b.best_iteration > 0 else b.num_trees() for b in ens.boosters_)
                stats_grp.append(
                    {
                        "name": sp.name,
                        "imbalance": _describe_imbalance(sp, fam_params),
                        "boosting": fam_params.get("boosting", "gbdt"),
                        "extra_trees": bool(fam_params.get("extra_trees", False)),
                        "oblique": sp.oblique,
                        "train_s": float(dt),
                        "trees_trained": int(ens.cost_report().get("total_trees_trained", n_trees_fam)),
                        "effective_trees": int(n_trees_fam),
                        "trees_per_sec": float(
                            ens.cost_report().get("total_trees_trained", n_trees_fam) / max(dt, 1e-9)
                        ),
                        "peak_vram_mb": float(ens.cost_report().get("peak_vram_mb", 0.0)),
                    }
                )
            return boosters_grp, oof_grp, stats_grp

        # batch_mode == "all_at_once": pack compatible families x nfold into batched GPU Ensemble calls.
        # Group by exact effective early_stopping_rounds (with RF/DART always in patience=0) so per-spec
        # patience matches by_family mode identically.
        # Members of one batched Ensemble share the objective (dataset-immutable) and one base_row_mult,
        # so also key waves by the spec's objective and by its row-policy mask.
        waves_by_es: Dict[Tuple[int, str, int], List[int]] = {}
        for pos, si in enumerate(group_indices):
            sp = self.specs_[si]
            boosting_kind = _resolve_boosting_kind(base_params, sp.params)
            if boosting_kind in ("rf", "dart"):
                eff_es = 0
            else:
                sp_es = sp.early_stopping_rounds
                eff_es = int(sp_es if sp_es is not None else self.early_stopping_rounds)
                eff_es = max(0, eff_es)
            sp_obj = str(_canonicalize_params(sp.params).get("objective", base_params.get("objective", "")))
            mult_key = si if si in spec_row_mults else -1
            waves_by_es.setdefault((eff_es, sp_obj, mult_key), []).append(pos)
        boosters_grp = [[] for _ in range(n_grp)]
        stats_grp = [{} for _ in range(n_grp)]

        for (wave_es, wave_obj, wave_mult_key), sub_positions in waves_by_es.items():
            if not sub_positions:
                continue
            member_dicts: List[Dict[str, Any]] = []
            member_fids: List[int] = []
            member_oof_grps: List[int] = []
            member_masks_list: List[np.ndarray] = []
            max_rounds = 1
            for local_idx, pos in enumerate(sub_positions):
                si = group_indices[pos]
                sp = self.specs_[si]
                r_sp = sp.num_boost_round if sp.num_boost_round is not None else self.num_boost_round
                max_rounds = max(max_rounds, r_sp)
                for f in range(self.nfold):
                    ov = _canonicalize_params(sp.params)
                    ov.pop("objective", None)
                    ov["num_iterations"] = r_sp
                    ov.setdefault("bagging_seed", self.seed + si * 100 + f)
                    ov.setdefault("extra_seed", self.seed + si * 100 + f)
                    ov.setdefault("feature_fraction_seed", self.seed + si * 100 + f)
                    ov.setdefault("drop_seed", self.seed + si * 100 + f)
                    member_dicts.append(ov)
                    member_fids.append(f)
                    member_oof_grps.append(local_idx)
                    if spec_feature_masks is not None and si in spec_feature_masks:
                        member_masks_list.append(spec_feature_masks[si])

            wave_feature_masks = (
                np.ascontiguousarray(np.vstack(member_masks_list), dtype=np.uint8)
                if member_masks_list and len(member_masks_list) == len(member_dicts)
                else None
            )

            t0 = time.perf_counter()
            wave_params = dict(base_params)
            if wave_obj:
                wave_params["objective"] = wave_obj
            ens = Ensemble(
                params=wave_params,
                members=member_dicts,
                pack="bucketed",
                num_boost_round=max_rounds,
            ).fit(
                ds,
                fold_ids=fold_ids,
                member_fold_ids=member_fids,
                member_feature_masks=wave_feature_masks,
                member_oof_groups=member_oof_grps,
                base_row_mult=spec_row_mults.get(wave_mult_key),
                early_stopping_rounds=wave_es,
                early_stopping_mode="per_fold",
                return_oof=True,
                oof_raw_score=True,
            )
            dt_train = time.perf_counter() - t0
            if ens.oof_predictions_ is None:
                raise FalcataError("Expected native 2-D OOF predictions from Ensemble.fit(return_oof=True).")
            oof_2d = ens.oof_predictions_
            for local_idx, pos in enumerate(sub_positions):
                si = group_indices[pos]
                sp = self.specs_[si]
                fam_bsts = ens.boosters_[local_idx * self.nfold : (local_idx + 1) * self.nfold]
                boosters_grp[pos] = fam_bsts
                oof_grp[:, pos] = oof_2d[local_idx]
                n_trees_eff = sum(b.best_iteration if b.best_iteration > 0 else b.num_trees() for b in fam_bsts)
                n_trees_all = sum(b.num_trees() for b in fam_bsts)
                stats_grp[pos] = {
                    "name": sp.name,
                    "imbalance": _describe_imbalance(sp, sp.params),
                    "boosting": sp.params.get("boosting", "gbdt"),
                    "extra_trees": bool(sp.params.get("extra_trees", False)),
                    "oblique": sp.oblique,
                    "train_s": float(dt_train / len(sub_positions)),
                    "batch_wall_s": float(dt_train),
                    "oof_predict_s": 0.0,
                    "trees_trained": int(n_trees_all),
                    "effective_trees": int(n_trees_eff),
                    "trees_per_sec": float(
                        ens.cost_report().get("total_trees_trained", n_trees_all) / max(dt_train, 1e-9)
                    ),
                    "peak_vram_mb": float(ens.cost_report().get("peak_vram_mb", 0.0)),
                }

        return boosters_grp, oof_grp, stats_grp

    def fit(
        self,
        X: Any,
        y: Any,
        *,
        fold_ids: Optional[np.ndarray] = None,
        alphas: Optional[Sequence[float]] = None,
    ) -> "DiverseEnsemble":
        """Train all diverse tree families, fit the ensemble selector, and compile the winning model."""
        t_total = time.perf_counter()
        y_arr = np.asarray(y, dtype=np.float32).ravel()
        n_rows = y_arr.shape[0]
        self._is_dataframe = PANDAS_INSTALLED and isinstance(X, pd_DataFrame)
        has_cats, _ = self._detect_categoricals(X)

        if self.task == "binary" and n_rows > 0:
            pos_rate = float(np.mean(y_arr > 0.5))
            self.minority_rate_ = min(pos_rate, 1.0 - pos_rate)
        else:
            self.minority_rate_ = None
        self.imbalance_applied_ = self.task == "binary" and (
            self.imbalance is True
            or (
                self.imbalance == "auto"
                and self.minority_rate_ is not None
                and self.minority_rate_ < self.imbalance_threshold
            )
        )

        if self.specs_input is not None:
            self.specs_ = list(self.specs_input)
        else:
            self.specs_ = default_diverse_specs(
                task=self.task,
                has_categoricals=has_cats,
                include_oblique=self.include_oblique,
                preset=self.preset,
            )
            if self.imbalance_applied_:
                self.specs_.extend(imbalanced_diverse_specs(preset=self.preset))
        if self.task != "binary" and any(
            isinstance(sp.rows, (BalancedRUS, BalancedROS)) or sp.tomek for sp in self.specs_
        ):
            raise ValueError("BalancedRUS / BalancedROS / tomek specs require task='binary'")

        # Build deterministic stratified (binary) or KFold (regression) fold_ids natively in C++.
        if fold_ids is None:
            if self.nfold > 255:
                raise ValueError(f"nfold must be <= 255 for uint8 fold_ids, got {self.nfold}")
            mode = 1 if self.task == "binary" else 0
            fids = _build_fold_ids_native(
                n_rows,
                self.nfold,
                mode=mode,
                shuffle=True,
                seed=self.seed,
                labels=y_arr.astype(np.float64) if self.task == "binary" else None,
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
            if n_supplied != self.nfold:
                raise ValueError(
                    f"fold_ids defines {n_supplied} folds (0..{n_supplied - 1}), expected nfold={self.nfold}"
                )
            counts = np.bincount(fids, minlength=self.nfold)
            if np.any(counts <= 0) or np.any(counts >= n_rows):
                raise ValueError("Every fold in fold_ids must have at least one validation and one training row.")
        self.fold_ids_ = fids
        self.y_train_ = y_arr.astype(np.float64)

        base_params = _canonicalize_params(dict(self.base_params))
        base_params.setdefault("objective", "binary" if self.task == "binary" else "regression")
        base_params.setdefault("device_type", self.device_type)
        base_params.setdefault("feature_pre_filter", False)
        base_params.setdefault("verbose", -1)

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

        m_total = len(self.specs_)
        oof_raw = np.empty((n_rows, m_total), dtype=np.float64)
        self.family_boosters_ = [[] for _ in range(m_total)]
        self.family_stats_ = [{} for _ in range(m_total)]
        self.oblique_pool_ = None
        self._oblique_num_cols = None
        self._oblique_raw_col_indices = None
        self._n_raw_features = int(X.shape[1]) if hasattr(X, "shape") and len(X.shape) == 2 else None
        self._unified_feature_space_ = True

        # Fit optional multi-scale ObliquePool once and build ONE unified Dataset shared by BOTH raw
        # (masked to raw columns only) and oblique families via per-member feature masks.
        oblique_fit_s = 0.0
        ds_oblique_s = 0.0
        X_train_unified: Any = X
        spec_feature_masks: Optional[Dict[int, np.ndarray]] = None

        if oblique_indices:
            t_ob = time.perf_counter()
            X_ob, pool, num_cols = self._fit_transform_oblique(X)
            oblique_fit_s = time.perf_counter() - t_ob
            self.oblique_pool_ = pool
            self._oblique_num_cols = num_cols
            if pool is not None and num_cols is not None and PANDAS_INSTALLED and isinstance(X, pd_DataFrame):
                col_pos = {c: idx for idx, c in enumerate(X.columns)}
                self._oblique_raw_col_indices = [col_pos[c] for c in num_cols]
            if pool is not None:
                X_train_unified = X_ob
            else:
                # Dataset had < 2 numeric columns; fall back to axis-aligned features for all specs.
                for si in oblique_indices:
                    self.specs_[si] = dataclasses.replace(self.specs_[si], oblique=False)
                oblique_indices = []
                raw_indices = list(range(m_total))

        t_ds = time.perf_counter()
        ds_unified = Dataset(X_train_unified, label=y_arr, params=base_params, free_raw_data=True).construct()
        ds_raw_s = time.perf_counter() - t_ds

        if self.oblique_pool_ is not None and raw_indices:
            n_total_feats = ds_unified.num_feature()
            n_raw_feats = n_total_feats - self.oblique_pool_.num_projections
            raw_mask = np.zeros(n_total_feats, dtype=np.uint8)
            raw_mask[:n_raw_feats] = 1
            ob_mask = np.ones(n_total_feats, dtype=np.uint8)
            spec_feature_masks = {i: (ob_mask if sp.oblique else raw_mask) for i, sp in enumerate(self.specs_)}

        spec_row_mults = self._build_spec_row_mults(X, y_arr)

        t_train_all = time.perf_counter()
        all_indices = list(range(m_total))
        if all_indices:
            bst_all, oof_all, st_all = self._train_group(
                all_indices,
                ds_unified,
                X_train_unified,
                fids,
                base_params,
                spec_feature_masks=spec_feature_masks,
                spec_row_mults=spec_row_mults,
            )
            for pos, si in enumerate(all_indices):
                self.family_boosters_[si] = bst_all[pos]
                oof_raw[:, si] = oof_all[:, pos]
                self.family_stats_[si] = st_all[pos]
        train_total_s = time.perf_counter() - t_train_all
        train_raw_s = sum(float(self.family_stats_[si].get("train_s", 0.0)) for si in raw_indices)
        train_oblique_s = sum(float(self.family_stats_[si].get("train_s", 0.0)) for si in oblique_indices)

        self.oof_raw_ = oof_raw
        sig_scale = float(self.base_params.get("sigmoid", 1.0)) if self.task == "binary" else 1.0
        for si in range(m_total):
            self.family_stats_[si]["oof_metric"] = _eval_oof_loss(
                oof_raw[:, si] * sig_scale, self.y_train_, task=self.task, space="raw"
            )
        self.total_trees_trained_ = sum(int(st.get("trees_trained", 0)) for st in self.family_stats_)

        # 3. Fit selector & compile winning sparse subset into ONE pruned native Booster.
        sel_method = self.selector
        if self.task == "regression" and sel_method in ("nn_logistic", "nn_logistic_simplex"):
            sel_method = "nn_ridge"
        self.select(method=sel_method, alphas=alphas)

        self.compressed_model_ = None
        if self.compression is not None:
            comp_kw = dict(self.compression_kwargs or {})
            canon = self.compression.strip().lower().replace("_", "-")
            if canon in ("dynamic", "auto") and "X_sample" not in comp_kw:
                comp_kw["X_sample"] = X
            self.compress(self.compression, **comp_kw)

        self.timings_ = {
            "dataset_build_s": float(ds_raw_s),
            "oblique_fit_s": float(oblique_fit_s),
            "oblique_dataset_build_s": float(ds_oblique_s),
            "train_raw_s": float(train_raw_s),
            "train_oblique_s": float(train_oblique_s),
            "train_total_s": float(train_total_s),
            "selector_s": float(self.selection_.fit_time_s) if self.selection_ is not None else 0.0,
            "compile_s": float(self.timings_.get("compile_s", 0.0)),
            "total_s": float(time.perf_counter() - t_total),
        }
        return self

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
        oof_for_sel = self.oof_raw_ * sig_scale if sig_scale != 1.0 else self.oof_raw_
        res = select_ensemble_weights(
            oof_for_sel,
            self.y_train_,
            task=self.task,
            method=method,
            fold_ids=self.fold_ids_,
            alphas=alphas,
            top_k=top_k,
            caruana_steps=caruana_steps,
        )
        self.selection_ = res
        folded_intercept = (
            (res.intercept / sig_scale) if (sig_scale != 1.0 and res.prediction_space == "raw") else res.intercept
        )

        t_comp = time.perf_counter()
        self.compressed_model_ = None
        self._compression_spec = None
        self.unified_booster_ = None
        self.selected_uses_oblique_ = False
        self.raw_booster_ = None
        self.oblique_booster_ = None
        self.raw_prob_boosters_ = []
        self.oblique_prob_boosters_ = []
        selected_trees = 0

        if res.prediction_space == "raw":
            # Because raw and oblique families share ONE unified Dataset schema, all surviving
            # families compile into ONE unified pruned native Booster.
            all_bsts: List[Booster] = []
            all_ws: List[float] = []
            any_oblique = False
            for idx, sp in enumerate(self.specs_):
                w = float(res.weights[idx])
                if w == 0.0:
                    continue
                if sp.oblique:
                    any_oblique = True
                fold_bsts = self.family_boosters_[idx]
                per_fold_w = w / float(len(fold_bsts))
                for b in fold_bsts:
                    all_bsts.append(b)
                    all_ws.append(per_fold_w)
            self.selected_uses_oblique_ = any_oblique and self.oblique_pool_ is not None
            if all_bsts:
                self.unified_booster_ = merge_boosters(
                    all_bsts,
                    weights=all_ws,
                    use_best_iteration=True,
                    strided_members=False,
                    intercept=folded_intercept,
                )
                selected_trees += self.unified_booster_.num_trees()
            else:
                # All weights are zero: compile an intercept-only 1-tree constant Booster so to_booster() succeeds.
                template = next((bsts[0] for bsts in self.family_boosters_ if bsts), None)
                if template is not None:
                    self.unified_booster_ = merge_boosters(
                        [template],
                        weights=[0.0],
                        use_best_iteration=False,
                        strided_members=False,
                        intercept=folded_intercept,
                    )
                    selected_trees += self.unified_booster_.num_trees()
            if self.unified_booster_ is not None and self.oblique_pool_ is not None:
                self.unified_booster_.set_oblique_pool(
                    self.oblique_pool_,
                    num_raw_features=self._n_raw_features,
                    raw_col_indices=getattr(self, "_oblique_raw_col_indices", None),
                    zero_terms=not self.selected_uses_oblique_,
                )
            if self.selected_uses_oblique_:
                self.oblique_booster_ = self.unified_booster_
            else:
                self.raw_booster_ = self.unified_booster_
        else:
            # Probability/rank space: merge each surviving family's K folds into 1 family Booster.
            any_oblique = False
            for idx, sp in enumerate(self.specs_):
                w = float(res.weights[idx])
                if w == 0.0:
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
            self.selected_uses_oblique_ = any_oblique and self.oblique_pool_ is not None

        self.selected_trees_ = int(selected_trees)
        self.timings_["compile_s"] = float(time.perf_counter() - t_comp)
        return res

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

    def to_booster(self) -> Booster:
        """Return the single compiled pruned native ``Booster`` (unified across raw and oblique families).

        When oblique features were enabled during training, the ``ObliquePool`` is embedded
        natively inside the returned C++ ``Booster`` (with zero-term overhead when all oblique
        families were pruned), so ``booster.predict(X_raw)`` works directly on raw inputs across
        CPU and CUDA and persists through ``save_model()`` (text and ``.falb``) without sidecars.
        """
        if self.selection_ is None:
            raise FalcataError("DiverseEnsemble has not been fitted yet.")
        if self.selection_.prediction_space != "raw":
            raise FalcataError(
                f"Selection method {self.selection_.method!r} operates in {self.selection_.prediction_space!r} "
                "space and cannot be collapsed into a single additive Booster; use nn_ridge (regression) or "
                "nn_logistic / caruana / best / mean / top_k (binary) for single-Booster export."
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

        self.compressed_model_ = _compress(self, method=method, **kwargs)
        saved_kw = {k: v for k, v in kwargs.items() if k != "X_sample"}
        self._compression_spec = (method, saved_kw)
        return self.compressed_model_

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        cm = state.get("compressed_model_")
        if cm is not None:
            from .compressor.add import AddModel  # noqa: PLC0415
            from .compressor.auto import AutoCompressedModel  # noqa: PLC0415
            from .compressor.born_again import BornAgainModel  # noqa: PLC0415
            from .compressor.lossless_encoding import LosslessEncodedModel  # noqa: PLC0415

            natively_picklable = isinstance(cm, (AutoCompressedModel, AddModel, LosslessEncodedModel, BornAgainModel))
            if not natively_picklable:
                state["compressed_model_"] = None
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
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
        if self.compressed_model_ is not None:
            return np.asarray(self.compressed_model_.predict(X, raw_score=raw_score, **kwargs), dtype=np.float64)
        res = self.selection_
        sig_scale = float(self.base_params.get("sigmoid", 1.0)) if self.task == "binary" else 1.0
        if res.prediction_space == "raw":
            unified = getattr(self, "unified_booster_", None)
            if unified is None:
                return self._predict_legacy_raw(X, raw_score=raw_score, sig_scale=sig_scale, **kwargs)
            if unified.has_oblique_pool:
                return np.asarray(unified.predict(X, raw_score=raw_score, **kwargs), dtype=np.float64)
            need_ob_input = getattr(self, "selected_uses_oblique_", False) or (
                self.oblique_pool_ is not None and bool(kwargs.get("validate_features", False))
            )
            if need_ob_input:
                X_in = self._transform_oblique(X)
                pred_kwargs = kwargs
            else:
                # Only axis-aligned trees survived: validate original raw width before skipping ObliquePool transform!
                X_in = X
                pred_kwargs = dict(kwargs)
                if self.oblique_pool_ is not None:
                    self._validate_raw_input_width(X)
                    pred_kwargs.setdefault("predict_disable_shape_check", True)
            return np.asarray(unified.predict(X_in, raw_score=raw_score, **pred_kwargs), dtype=np.float64)

        # Probability or rank space
        cols: List[np.ndarray] = []
        ws: List[float] = []
        unified_space = getattr(self, "_unified_feature_space_", False)
        need_ob_for_raw = (
            unified_space
            and self.oblique_pool_ is not None
            and (bool(self.oblique_prob_boosters_) or bool(kwargs.get("validate_features", False)))
        )
        X_ob: Any = self._transform_oblique(X) if (self.oblique_prob_boosters_ or need_ob_for_raw) else None
        raw_pred_kwargs = dict(kwargs)
        if unified_space and self.oblique_pool_ is not None and not need_ob_for_raw:
            self._validate_raw_input_width(X)
            raw_pred_kwargs.setdefault("predict_disable_shape_check", True)
        for bst, w in self.raw_prob_boosters_:
            X_use = X_ob if need_ob_for_raw else X
            kw_use = kwargs if need_ob_for_raw else raw_pred_kwargs
            cols.append(
                np.asarray(bst.predict(X_use, raw_score=(res.prediction_space == "rank"), **kw_use), dtype=np.float64)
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
        if not cols:
            if res.prediction_space == "rank":
                return np.full(len(X), 0.5, dtype=np.float64)
            probs = np.full(len(X), float(np.clip(res.intercept, 1e-15, 1.0 - 1e-15)), dtype=np.float64)
        elif res.prediction_space == "rank":
            return _rank_normalize_cols(np.column_stack(cols)) @ np.asarray(ws, dtype=np.float64)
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
