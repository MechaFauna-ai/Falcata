# coding: utf-8
"""Diverse-tree GPU ensembling, native C++ ensemble selection, and pruned single-Booster export."""

import ctypes
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple, Union, runtime_checkable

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
from .libpath import _LIB
from .oblique import ObliquePool

__all__ = [
    "ModelSpec",
    "ExternalEstimator",
    "ExternalModelSpec",
    "SelectionResult",
    "DiverseEnsemble",
    "default_diverse_specs",
    "select_ensemble_weights",
]


@dataclass
class ModelSpec:
    """Configuration for one candidate model family in a :class:`DiverseEnsemble`."""

    name: str
    params: Dict[str, Any] = field(default_factory=dict)
    num_boost_round: Optional[int] = None
    oblique: bool = False
    early_stopping_rounds: Optional[int] = None


@runtime_checkable
class ExternalEstimator(Protocol):
    """Protocol implemented by pluggable non-tree candidates passed via :class:`ExternalModelSpec`."""

    def fit(
        self,
        X_train: Any,
        y_train: np.ndarray,
        *,
        X_val: Optional[Any] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> Any:
        """Fit estimator on ``(X_train, y_train)`` using optional ``(X_val, y_val)`` for early stopping only."""
        ...

    def predict_raw(self, X: Any) -> np.ndarray:
        """Return 1-D raw log-odds margins (binary) or target-scale predictions (regression)."""
        ...


@dataclass
class ExternalModelSpec:
    """Configuration for a pluggable non-tree candidate (e.g., TabM neural net or custom estimator).

    ``factory`` is invoked once per CV fold as ``factory(task=task, seed=fold_seed)`` and must return
    an :class:`ExternalEstimator` implementing ``fit(X_train, y_train, X_val=..., y_val=...)`` (where
    ``X_val`` is an internal early-stopping split carved strictly from the training fold) and
    ``predict_raw(X) -> np.ndarray`` (raw log-odds margins for binary, target scale for regression).
    """

    name: str
    factory: Callable[..., ExternalEstimator]
    family_type: str = "external"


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
                    name="gbdt_slow_lr015",
                    params={
                        "boosting": "gbdt",
                        "max_depth": 8,
                        "num_leaves": 63,
                        "learning_rate": 0.015,
                        "feature_fraction": 0.7,
                        "bagging_fraction": 0.85,
                        "bagging_freq": 1,
                        "min_data_in_leaf": 20,
                        "lambda_l2": 3.0,
                    },
                    num_boost_round=4000,
                    early_stopping_rounds=120,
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


def _fit_nan_medians(X: np.ndarray) -> np.ndarray:
    """Compute per-column finite medians (0.0 fallback for all-non-finite columns)."""
    X64 = np.asarray(X, dtype=np.float64)
    d = X64.shape[1]
    medians = np.zeros(d, dtype=np.float64)
    for j in range(d):
        col = X64[:, j]
        fin = col[np.isfinite(col)]
        if fin.size > 0:
            medians[j] = float(np.median(fin))
    return medians


def _apply_nan_medians(X: np.ndarray, medians: np.ndarray) -> np.ndarray:
    X64 = np.asarray(X, dtype=np.float64)
    bad = ~np.isfinite(X64)
    if np.any(bad):
        X64 = np.where(bad, medians[None, :], X64)
    return X64


def _fit_l2_ridge_linear(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float,
) -> Tuple[np.ndarray, float]:
    """Closed-form standardized L2 ridge regression with unpenalized intercept in pure NumPy."""
    X64 = np.asarray(X, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64).ravel()
    n, d = X64.shape
    x_mean = np.mean(X64, axis=0)
    x_std = np.std(X64, axis=0)
    x_std = np.where(x_std > 1e-8, x_std, 1.0)
    y_mean = float(np.mean(y64))
    Xs = (X64 - x_mean[None, :]) / x_std[None, :]
    yc = y64 - y_mean
    gram = (Xs.T @ Xs) / float(max(n, 1))
    gram[np.diag_indices(d)] += max(float(alpha), 1e-10)
    rhs = (Xs.T @ yc) / float(max(n, 1))
    w_s = np.linalg.solve(gram, rhs)
    w = w_s / x_std
    b = y_mean - float(x_mean @ w)
    return w, b


def _fit_l2_logistic_linear(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float,
    *,
    max_iter: int = 50,
    tol: float = 1e-7,
) -> Tuple[np.ndarray, float]:
    """Damped Newton / IRLS L2-regularized logistic regression with unpenalized intercept in pure NumPy."""
    X64 = np.asarray(X, dtype=np.float64)
    y64 = (np.asarray(y, dtype=np.float64).ravel() > 0.0).astype(np.float64)
    n, d = X64.shape
    x_mean = np.mean(X64, axis=0)
    x_std = np.std(X64, axis=0)
    x_std = np.where(x_std > 1e-8, x_std, 1.0)
    Xs = (X64 - x_mean[None, :]) / x_std[None, :]
    Xa = np.column_stack([Xs, np.ones(n, dtype=np.float64)])

    p0 = float(np.clip(np.mean(y64), 1e-6, 1.0 - 1e-6))
    theta = np.zeros(d + 1, dtype=np.float64)
    theta[d] = float(np.log(p0 / (1.0 - p0)))
    lam = max(float(alpha), 1e-10)

    def _obj(th: np.ndarray) -> float:
        z = Xa @ th
        sp = np.where(z >= 0.0, z + np.log1p(np.exp(-np.abs(z))), np.log1p(np.exp(-np.abs(z))))
        return float(np.mean(sp - y64 * z) + 0.5 * lam * np.sum(th[:d] ** 2))

    cur_loss = _obj(theta)
    reg = np.full(d + 1, lam, dtype=np.float64)
    reg[d] = 1e-10
    for _ in range(max_iter):
        z = Xa @ theta
        p = _stable_sigmoid(z)
        grad = (Xa.T @ (p - y64)) / float(n)
        grad[:d] += lam * theta[:d]
        if float(np.max(np.abs(grad))) < tol:
            break
        w_diag = np.maximum(p * (1.0 - p), 1e-7)
        H = (Xa.T * w_diag[None, :]) @ Xa / float(n)
        H[np.diag_indices(d + 1)] += reg
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            break
        # Backtracking line search for guaranteed descent.
        eta = 1.0
        for _ in range(15):
            cand = theta - eta * step
            cand_loss = _obj(cand)
            if cand_loss <= cur_loss + 1e-12:
                theta = cand
                cur_loss = cand_loss
                break
            eta *= 0.5
        else:
            break
        if float(np.max(np.abs(eta * step))) < tol:
            break

    w = theta[:d] / x_std
    b = float(theta[d] - np.dot(x_mean, w))
    return w, b


def _slice_rows(X: Any, mask: np.ndarray) -> Any:
    if PANDAS_INSTALLED and isinstance(X, pd_DataFrame):
        return X.iloc[mask]
    return X[mask]


def _build_holdout_mask(
    n_rows: int,
    frac: float,
    y: np.ndarray,
    *,
    task: str,
    seed: int,
) -> np.ndarray:
    """Build a deterministic boolean holdout mask (stratified for binary when feasible)."""
    rng = np.random.default_rng(seed)
    n_val = max(1, int(round(n_rows * frac)))
    n_val = min(n_val, max(1, n_rows - 2))
    mask = np.zeros(n_rows, dtype=bool)
    if task == "binary":
        pos = np.flatnonzero(y > 0.5)
        neg = np.flatnonzero(y <= 0.5)
        if pos.size >= 2 and neg.size >= 2:
            n_pos_val = max(1, min(pos.size - 1, int(round(pos.size * frac))))
            n_neg_val = max(1, min(neg.size - 1, int(round(neg.size * frac))))
            mask[rng.choice(pos, size=n_pos_val, replace=False)] = True
            mask[rng.choice(neg, size=n_neg_val, replace=False)] = True
            return mask
    mask[rng.choice(n_rows, size=n_val, replace=False)] = True
    return mask


def _default_rounds_for_preset(preset: str) -> Tuple[int, int]:
    if preset == "automl":
        return 2500, 100
    if preset == "standard":
        return 1500, 75
    if preset == "fast":
        return 500, 50
    raise ValueError(f"Unknown preset={preset!r}; expected 'fast', 'standard', or 'automl'.")


_L2_SAFE_BASE_PARAMS = (
    "objective",
    "sigmoid",
    "device_type",
    "gpu_device_id",
    "gpu_platform_id",
    "num_gpu",
    "num_threads",
    "verbosity",
    "seed",
    "deterministic",
    "cuda_plan",
)


class DiverseEnsemble:
    """Fit a diverse zoo of GPU tree families (plus optional neural/external models and Layer-2 stacker).

    Trains GBDT, Extra-Trees GBDT, DART, Random Forest (RF), Extremely Randomized Forest (ERT),
    ``cat_random_search``, and optional ``ObliquePool`` sparse oblique tree families across K CV folds
    sharing a single GPU Dataset. Optionally fits pluggable non-tree candidates (``external_models`` or
    the built-in GPU ``TabularTabM`` via ``include_neural=True``) using inner early-stopping splits so
    OOF validation folds remain untouched, selects an optimal sparse subset via native C++ selectors
    (Non-Negative Ridge, Non-Negative L2 Logistic, Caruana Greedy, Top-K, Best, Mean), and optionally
    trains a Layer-2 stacker (``stack_layer2=True``).

    When ``stack_layer2=True``, ``layer2_holdout_frac`` (default ``0.15``) reserves a strictly
    disjoint outer meta-validation split unseen by both Layer-1 and Layer-2 for unbiased Layer-2
    evaluation, linear alpha tuning, and L1/L2 blending. Set ``layer2_holdout_frac=0.0`` for
    AutoGluon-style same-fold K-fold stacking on 100% of rows (which shares outer folds across levels).
    """

    def __init__(
        self,
        *,
        task: str = "binary",
        specs: Optional[Sequence[ModelSpec]] = None,
        preset: str = "standard",
        base_params: Optional[Dict[str, Any]] = None,
        nfold: int = 5,
        num_boost_round: Optional[int] = None,
        early_stopping_rounds: Optional[int] = None,
        selector: str = "nn_logistic",
        include_oblique: bool = True,
        oblique_projections: int = 128,
        oblique_density: Union[float, Sequence[float]] = (2.0, 3.0, 5.0),
        batch_mode: str = "by_family",
        device_type: str = "cuda",
        seed: int = 42,
        external_models: Optional[Sequence[ExternalModelSpec]] = None,
        include_neural: bool = False,
        neural_params: Optional[Dict[str, Any]] = None,
        stack_layer2: bool = False,
        layer2_model: str = "gbdt",
        layer2_passthrough: bool = False,
        layer2_blend: bool = True,
        layer2_holdout_frac: float = 0.15,
        layer2_params: Optional[Dict[str, Any]] = None,
    ):
        if task not in ("binary", "regression"):
            raise ValueError(f"task must be 'binary' or 'regression', got {task!r}")
        if batch_mode not in ("by_family", "all_at_once"):
            raise ValueError(f"batch_mode must be 'by_family' or 'all_at_once', got {batch_mode!r}")
        if nfold < 2:
            raise ValueError(f"nfold must be >= 2, got {nfold}")
        if layer2_model not in ("gbdt", "logistic", "ridge"):
            raise ValueError(f"layer2_model must be 'gbdt', 'logistic', or 'ridge', got {layer2_model!r}")
        if task == "regression" and layer2_model == "logistic":
            raise ValueError("layer2_model='logistic' is only valid for task='binary'; use 'gbdt' or 'ridge'.")
        if task == "binary" and layer2_model == "ridge":
            raise ValueError("layer2_model='ridge' is only valid for task='regression'; use 'gbdt' or 'logistic'.")
        if not (0.0 <= float(layer2_holdout_frac) < 0.5):
            raise ValueError(f"layer2_holdout_frac must lie in [0.0, 0.5), got {layer2_holdout_frac}")
        def_rounds, def_es = _default_rounds_for_preset(preset)
        self.task = task
        self.specs_input = list(specs) if specs is not None else None
        self.preset = preset
        self.base_params = dict(base_params) if base_params is not None else {}
        self.nfold = int(nfold)
        self.num_boost_round = int(num_boost_round) if num_boost_round is not None else def_rounds
        self.early_stopping_rounds = int(early_stopping_rounds) if early_stopping_rounds is not None else def_es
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
        self.external_models_input: List[ExternalModelSpec] = (
            list(external_models) if external_models is not None else []
        )
        self.include_neural = bool(include_neural)
        self.neural_params: Dict[str, Any] = dict(neural_params) if neural_params is not None else {}
        self.stack_layer2 = bool(stack_layer2)
        self.layer2_model = layer2_model
        self.layer2_passthrough = bool(layer2_passthrough)
        self.layer2_blend = bool(layer2_blend)
        self.layer2_holdout_frac = float(layer2_holdout_frac)
        self.layer2_params: Dict[str, Any] = dict(layer2_params) if layer2_params is not None else {}

        self.specs_: List[ModelSpec] = []
        self.external_specs_: List[ExternalModelSpec] = []
        self._external_names_: List[str] = []
        self._external_types_: List[str] = []
        self.family_boosters_: List[List[Booster]] = []
        self.external_models_: List[List[Any]] = []
        self.selected_external_models_: List[Tuple[List[Any], float]] = []
        self._external_only_intercept_: float = 0.0
        self.oof_raw_: Optional[np.ndarray] = None
        self.fold_ids_: Optional[np.ndarray] = None
        self.y_train_: Optional[np.ndarray] = None
        self._l1_fit_mask_: Optional[np.ndarray] = None
        self.layer2_eval_mask_: Optional[np.ndarray] = None
        self.selection_: Optional[SelectionResult] = None
        self.oblique_pool_: Optional[ObliquePool] = None
        self._oblique_num_cols: Optional[List[Any]] = None
        self._n_raw_features: Optional[int] = None
        self._is_dataframe: bool = False
        self._unified_feature_space_: bool = False
        self.unified_booster_: Optional[Booster] = None
        self.selected_uses_oblique_: bool = False
        self.raw_booster_: Optional[Booster] = None
        self.oblique_booster_: Optional[Booster] = None
        self.raw_prob_boosters_: List[Tuple[Booster, float]] = []
        self.oblique_prob_boosters_: List[Tuple[Booster, float]] = []
        self._l1_family_boosters_: List[Booster] = []
        self._layer2_fitted_: bool = False
        self.layer2_booster_: Optional[Booster] = None
        self.layer2_linear_: Optional[Tuple[np.ndarray, float]] = None
        self.layer2_imputer_medians_: Optional[np.ndarray] = None
        self.layer2_oof_: Optional[np.ndarray] = None
        self.layer2_oof_metric_: Optional[float] = None
        self.layer2_blend_selection_: Optional[SelectionResult] = None
        self.layer2_blend_oof_metric_: Optional[float] = None
        self.timings_: Dict[str, Any] = {}
        self.family_stats_: List[Dict[str, Any]] = []
        self.total_trees_trained_: int = 0
        self.selected_trees_: int = 0

    def __getstate__(self) -> Dict[str, Any]:
        """Strip unpicklable external factory closures/lambdas while preserving all fitted models."""
        state = dict(self.__dict__)
        state["external_models_input"] = []
        state["external_specs_"] = []
        return state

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

    def _train_group(
        self,
        group_indices: List[int],
        ds: Dataset,
        X_raw_data: Any,
        fold_ids: np.ndarray,
        base_params: Dict[str, Any],
        spec_feature_masks: Optional[Dict[int, np.ndarray]] = None,
    ) -> Tuple[List[List[Booster]], np.ndarray, List[Dict[str, Any]]]:
        """Train a group of ModelSpecs sharing one constructed Dataset."""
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
        waves_by_es: Dict[int, List[int]] = {}
        for pos, si in enumerate(group_indices):
            sp = self.specs_[si]
            boosting_kind = _resolve_boosting_kind(base_params, sp.params)
            if boosting_kind in ("rf", "dart"):
                eff_es = 0
            else:
                sp_es = sp.early_stopping_rounds
                eff_es = int(sp_es if sp_es is not None else self.early_stopping_rounds)
                eff_es = max(0, eff_es)
            waves_by_es.setdefault(eff_es, []).append(pos)
        boosters_grp = [[] for _ in range(n_grp)]
        stats_grp = [{} for _ in range(n_grp)]

        for wave_es, sub_positions in waves_by_es.items():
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
            ens = Ensemble(
                params=base_params,
                members=member_dicts,
                pack="bucketed",
                num_boost_round=max_rounds,
            ).fit(
                ds,
                fold_ids=fold_ids,
                member_fold_ids=member_fids,
                member_feature_masks=wave_feature_masks,
                member_oof_groups=member_oof_grps,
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
        """Train all diverse tree families, optional external/neural models, selector, and optional Layer-2 stacker."""
        t_total = time.perf_counter()
        if self.include_neural:
            # Fail fast before spending GPU time on tree families if PyTorch is not installed.
            from .neural_tabular import _require_torch  # noqa: PLC0415

            _require_torch()

        y_arr = np.asarray(y, dtype=np.float32).ravel()
        n_rows = y_arr.shape[0]
        self._is_dataframe = PANDAS_INSTALLED and isinstance(X, pd_DataFrame)
        has_cats, _ = self._detect_categoricals(X)

        if self.specs_input is not None:
            self.specs_ = list(self.specs_input)
        else:
            self.specs_ = default_diverse_specs(
                task=self.task,
                has_categoricals=has_cats,
                include_oblique=self.include_oblique,
                preset=self.preset,
            )

        # Build external/neural candidate specs (validated up front before training).
        ext_specs: List[ExternalModelSpec] = list(self.external_models_input)
        prev_custom_names = [n for n in getattr(self, "_external_names_", []) if n != "tabm_neural"]
        if prev_custom_names and not ext_specs:
            raise FalcataError(
                f"Cannot refit an unpickled DiverseEnsemble that previously used custom external models "
                f"({prev_custom_names}); pass external_models=[...] to a new DiverseEnsemble instance."
            )
        if self.include_neural:
            if any(sp.name == "tabm_neural" for sp in ext_specs):
                raise ValueError(
                    "ExternalModelSpec name 'tabm_neural' conflicts with built-in TabularTabM (include_neural=True); "
                    "rename the custom ExternalModelSpec or set include_neural=False."
                )
            neural_cfg = dict(self.neural_params)
            neural_cfg.setdefault("device", "cuda" if self.device_type == "cuda" else "cpu")

            def _make_tabm(*, task: str, seed: int, _cfg: Dict[str, Any] = neural_cfg) -> Any:
                from .neural_tabular import TabularTabM  # noqa: PLC0415

                return TabularTabM(task=task, seed=seed, **_cfg)

            ext_specs.append(ExternalModelSpec(name="tabm_neural", factory=_make_tabm, family_type="neural"))
        self.external_specs_ = ext_specs
        self._external_names_ = [sp.name for sp in ext_specs]
        self._external_types_ = [sp.family_type for sp in ext_specs]

        m_tree = len(self.specs_)
        m_ext = len(self.external_specs_)
        m_total = m_tree + m_ext
        if m_total == 0:
            raise ValueError("DiverseEnsemble requires at least one tree ModelSpec or external/neural model.")

        # Optional strictly disjoint outer meta-holdout split for unbiased Layer-2 evaluation & blending.
        use_l2_holdout = self.stack_layer2 and self.layer2_holdout_frac > 0.0
        if use_l2_holdout and fold_ids is not None:
            raise ValueError(
                "Cannot combine explicit fold_ids with stack_layer2=True and layer2_holdout_frac > 0; "
                "pass layer2_holdout_frac=0.0 for same-fold stacking or omit fold_ids."
            )

        meta_mask: Optional[np.ndarray] = None
        base_mask: Optional[np.ndarray] = None
        if use_l2_holdout:
            meta_mask = _build_holdout_mask(
                n_rows, self.layer2_holdout_frac, y_arr, task=self.task, seed=self.seed + 9999
            )
            base_mask = ~meta_mask
            X_base = _slice_rows(X, base_mask)
            y_base = y_arr[base_mask]
            n_base = int(y_base.shape[0])
            if n_base < self.nfold * 2:
                raise ValueError(
                    f"Not enough rows ({n_base}) remaining after layer2_holdout_frac={self.layer2_holdout_frac} "
                    f"for nfold={self.nfold}."
                )
        else:
            X_base = X
            y_base = y_arr
            n_base = n_rows

        # Build deterministic stratified (binary) or KFold (regression) fold_ids natively in C++.
        if fold_ids is None:
            if self.nfold > 255:
                raise ValueError(f"nfold must be <= 255 for uint8 fold_ids, got {self.nfold}")
            mode = 1 if self.task == "binary" else 0
            fids = _build_fold_ids_native(
                n_base,
                self.nfold,
                mode=mode,
                shuffle=True,
                seed=self.seed,
                labels=y_base.astype(np.float64) if self.task == "binary" else None,
            ).astype(np.uint8)
        else:
            fids_i64 = np.asarray(fold_ids).ravel()
            if fids_i64.shape[0] != n_base:
                raise ValueError(f"fold_ids length ({fids_i64.shape[0]}) != n_rows ({n_base})")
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
            if np.any(counts <= 0) or np.any(counts >= n_base):
                raise ValueError("Every fold in fold_ids must have at least one validation and one training row.")
        self.fold_ids_ = fids
        self.y_train_ = y_arr.astype(np.float64)
        self._l1_fit_mask_ = base_mask
        self.layer2_eval_mask_ = meta_mask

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

        oof_base = np.empty((n_base, m_total), dtype=np.float64)
        self.family_boosters_ = [[] for _ in range(m_tree)]
        self.external_models_ = [[] for _ in range(m_ext)]
        self.family_stats_ = [{} for _ in range(m_total)]
        self.oblique_pool_ = None
        self._oblique_num_cols = None
        self._n_raw_features = int(X.shape[1]) if hasattr(X, "shape") and len(X.shape) == 2 else None
        self._unified_feature_space_ = True
        self._l1_family_boosters_ = []
        self._layer2_fitted_ = False
        self.layer2_booster_ = None
        self.layer2_linear_ = None
        self.layer2_imputer_medians_ = None
        self.layer2_oof_ = None
        self.layer2_oof_metric_ = None
        self.layer2_blend_selection_ = None
        self.layer2_blend_oof_metric_ = None

        # Fit optional multi-scale ObliquePool on X_base only (never touching meta_mask) and build ONE unified Dataset.
        oblique_fit_s = 0.0
        ds_oblique_s = 0.0
        X_train_unified: Any = X_base
        spec_feature_masks: Optional[Dict[int, np.ndarray]] = None

        if oblique_indices:
            t_ob = time.perf_counter()
            X_ob, pool, num_cols = self._fit_transform_oblique(X_base)
            oblique_fit_s = time.perf_counter() - t_ob
            self.oblique_pool_ = pool
            self._oblique_num_cols = num_cols
            if pool is not None:
                X_train_unified = X_ob
            else:
                for si in oblique_indices:
                    self.specs_[si] = ModelSpec(
                        name=self.specs_[si].name,
                        params=self.specs_[si].params,
                        num_boost_round=self.specs_[si].num_boost_round,
                        oblique=False,
                        early_stopping_rounds=self.specs_[si].early_stopping_rounds,
                    )
                oblique_indices = []
                raw_indices = list(range(m_tree))

        ds_raw_s = 0.0
        train_total_s = 0.0
        if m_tree > 0:
            t_ds = time.perf_counter()
            ds_unified = Dataset(X_train_unified, label=y_base, params=base_params, free_raw_data=True).construct()
            ds_raw_s = time.perf_counter() - t_ds

            if self.oblique_pool_ is not None and raw_indices:
                n_total_feats = ds_unified.num_feature()
                n_raw_feats = n_total_feats - self.oblique_pool_.num_projections
                raw_mask = np.zeros(n_total_feats, dtype=np.uint8)
                raw_mask[:n_raw_feats] = 1
                ob_mask = np.ones(n_total_feats, dtype=np.uint8)
                spec_feature_masks = {i: (ob_mask if sp.oblique else raw_mask) for i, sp in enumerate(self.specs_)}

            t_train_all = time.perf_counter()
            all_indices = list(range(m_tree))
            bst_all, oof_all, st_all = self._train_group(
                all_indices,
                ds_unified,
                X_train_unified,
                fids,
                base_params,
                spec_feature_masks=spec_feature_masks,
            )
            for pos, si in enumerate(all_indices):
                self.family_boosters_[si] = bst_all[pos]
                oof_base[:, si] = oof_all[:, pos]
                self.family_stats_[si] = st_all[pos]
            train_total_s = time.perf_counter() - t_train_all

        # 2. Train optional external / neural candidates on X_base using an internal early-stopping split
        #    carved strictly from each fold's training rows so OOF validation rows remain completely untouched.
        train_external_s = 0.0
        if m_ext > 0:
            t_ext_all = time.perf_counter()
            fold_masks = [fids == f for f in range(self.nfold)]
            seed_stride = max(100, self.nfold)
            for ext_i, ext_sp in enumerate(self.external_specs_):
                t_e = time.perf_counter()
                ext_oof = np.empty(n_base, dtype=np.float64)
                fold_models: List[Any] = []
                for f in range(self.nfold):
                    val_mask = fold_masks[f]
                    tr_indices = np.flatnonzero(~val_mask)
                    fold_seed = self.seed + 5000 + ext_i * seed_stride + f
                    model = ext_sp.factory(task=self.task, seed=fold_seed)
                    if not isinstance(model, ExternalEstimator):
                        raise TypeError(
                            f"External model factory for {ext_sp.name!r} returned {type(model).__name__}, "
                            "which does not implement ExternalEstimator (fit + predict_raw)."
                        )
                    # Carve an internal 10% early-stopping split strictly from tr_indices (never val_mask).
                    y_tr_fold = y_base[tr_indices]
                    if tr_indices.size >= 20:
                        es_local = _build_holdout_mask(
                            tr_indices.size, 0.1, y_tr_fold, task=self.task, seed=fold_seed + 17
                        )
                        fit_idx = tr_indices[~es_local]
                        es_idx = tr_indices[es_local]
                        model.fit(
                            _slice_rows(X_base, fit_idx),
                            y_base[fit_idx],
                            X_val=_slice_rows(X_base, es_idx),
                            y_val=y_base[es_idx],
                        )
                    else:
                        model.fit(_slice_rows(X_base, tr_indices), y_tr_fold)
                    pred_val = np.asarray(model.predict_raw(_slice_rows(X_base, val_mask)), dtype=np.float64).ravel()
                    if pred_val.shape[0] != int(np.sum(val_mask)):
                        raise ValueError(
                            f"External model {ext_sp.name!r} returned {pred_val.shape[0]} predictions "
                            f"for validation fold {f} with {int(np.sum(val_mask))} rows."
                        )
                    if not np.all(np.isfinite(pred_val)):
                        raise ValueError(
                            f"External model {ext_sp.name!r} produced non-finite (NaN/Inf) predictions on fold {f}."
                        )
                    if self.task == "binary" and base_sigmoid != 1.0:
                        pred_val = pred_val / base_sigmoid
                    ext_oof[val_mask] = pred_val
                    fold_models.append(model)
                dt_e = time.perf_counter() - t_e
                col_idx = m_tree + ext_i
                self.external_models_[ext_i] = fold_models
                oof_base[:, col_idx] = ext_oof
                self.family_stats_[col_idx] = {
                    "name": ext_sp.name,
                    "boosting": ext_sp.family_type,
                    "extra_trees": False,
                    "oblique": False,
                    "train_s": float(dt_e),
                    "trees_trained": 0,
                    "effective_trees": 0,
                    "trees_per_sec": 0.0,
                    "peak_vram_mb": 0.0,
                }
            train_external_s = time.perf_counter() - t_ext_all

        train_raw_s = sum(float(self.family_stats_[si].get("train_s", 0.0)) for si in raw_indices)
        train_oblique_s = sum(float(self.family_stats_[si].get("train_s", 0.0)) for si in oblique_indices)

        sig_scale = float(self.base_params.get("sigmoid", 1.0)) if self.task == "binary" else 1.0
        if self.stack_layer2:
            # Compile 1 merged K-fold Booster per tree family for fast Layer-1 feature generation.
            self._l1_family_boosters_ = [
                merge_boosters(
                    bsts,
                    weights=[1.0 / len(bsts)] * len(bsts),
                    use_best_iteration=True,
                    strided_members=False,
                )
                for bsts in self.family_boosters_
            ]

        if meta_mask is not None and base_mask is not None:
            oof_raw = np.empty((n_rows, m_total), dtype=np.float64)
            oof_raw[base_mask] = oof_base
            oof_raw[meta_mask] = self._predict_layer1_matrix(_slice_rows(X, meta_mask), sig_scale)
        else:
            oof_raw = oof_base

        self.oof_raw_ = oof_raw
        eval_y_l1 = self.y_train_[base_mask] if base_mask is not None else self.y_train_
        eval_oof_l1 = oof_raw[base_mask] if base_mask is not None else oof_raw
        for si in range(m_total):
            self.family_stats_[si]["oof_metric"] = _eval_oof_loss(
                eval_oof_l1[:, si] * sig_scale, eval_y_l1, task=self.task, space="raw"
            )
        self.total_trees_trained_ = sum(int(st.get("trees_trained", 0)) for st in self.family_stats_)

        # 3. Fit Layer-1 selector on base_mask (never touching meta_mask) & compile winning sparse subset.
        sel_method = self.selector
        if self.task == "regression" and sel_method in ("nn_logistic", "nn_logistic_simplex"):
            sel_method = "nn_ridge"
        self.select(method=sel_method, alphas=alphas)

        # 4. Optional Layer-2 stacker over Layer-1 OOF (+ optional raw feature passthrough).
        layer2_s = 0.0
        if self.stack_layer2:
            t_l2 = time.perf_counter()
            self._fit_layer2(X, fids, base_params, alphas=alphas)
            layer2_s = time.perf_counter() - t_l2

        self.timings_ = {
            "dataset_build_s": float(ds_raw_s),
            "oblique_fit_s": float(oblique_fit_s),
            "oblique_dataset_build_s": float(ds_oblique_s),
            "train_raw_s": float(train_raw_s),
            "train_oblique_s": float(train_oblique_s),
            "train_external_s": float(train_external_s),
            "train_total_s": float(train_total_s + train_external_s),
            "selector_s": float(self.selection_.fit_time_s) if self.selection_ is not None else 0.0,
            "layer2_s": float(layer2_s),
            "compile_s": float(self.timings_.get("compile_s", 0.0)),
            "total_s": float(time.perf_counter() - t_total),
        }
        return self

    def _combine_l1_scaled_margin(self, Z_l1: np.ndarray, sig_scale: float) -> np.ndarray:
        """Compute Layer-1 selected predictions on the sig_scale-scaled margin (or target) scale from ``Z_l1``."""
        assert self.selection_ is not None
        res = self.selection_
        if res.prediction_space == "raw":
            return (Z_l1 * sig_scale) @ res.weights + res.intercept
        if res.prediction_space == "prob":
            probs = np.clip(_stable_sigmoid(Z_l1 * sig_scale) @ res.weights + res.intercept, 1e-7, 1.0 - 1e-7)
            return np.log(probs / (1.0 - probs))
        ranks = _rank_normalize_cols(Z_l1) @ res.weights
        p_r = np.clip(ranks, 1e-6, 1.0 - 1e-6)
        return np.log(p_r / (1.0 - p_r))

    def _build_layer2_features(self, Z_l1: np.ndarray, X_raw: Any) -> Any:
        Z64 = np.ascontiguousarray(Z_l1, dtype=np.float64)
        if not self.layer2_passthrough:
            return Z64
        if PANDAS_INSTALLED and isinstance(X_raw, pd_DataFrame):
            if self.layer2_model in ("logistic", "ridge"):
                cat_cols = [c for c in X_raw.columns if str(X_raw[c].dtype) in ("category", "object", "string")]
                if cat_cols:
                    raise ValueError(
                        f"layer2_model={self.layer2_model!r} with layer2_passthrough=True does not support "
                        f"categorical columns ({cat_cols[:3]}); use layer2_model='gbdt' instead."
                    )
                return np.hstack([Z64, X_raw.to_numpy(dtype=np.float64, copy=False, na_value=np.nan)])
            import pandas as pd  # noqa: PLC0415

            l1_cols = [f"__l1_oof_{j}" for j in range(Z64.shape[1])]
            z_df = pd_DataFrame(Z64, index=X_raw.index, columns=l1_cols)
            return pd.concat([z_df, X_raw], axis=1)
        return np.hstack([Z64, np.asarray(X_raw, dtype=np.float64)])

    def _fit_layer2_blend(self, *, alphas: Optional[Sequence[float]] = None) -> None:
        assert self.oof_raw_ is not None
        assert self.layer2_oof_ is not None
        assert self.y_train_ is not None
        sig_scale = float(self.base_params.get("sigmoid", 1.0)) if self.task == "binary" else 1.0
        eval_mask = getattr(self, "layer2_eval_mask_", None)
        if eval_mask is not None:
            Z_ev = self.oof_raw_[eval_mask]
            l2_ev = self.layer2_oof_[eval_mask]
            y_ev = self.y_train_[eval_mask]
            n_ev = int(y_ev.shape[0])
            ev_folds = min(self.nfold, max(2, n_ev // 4)) if n_ev >= 4 else 0
            fids_ev: Optional[np.ndarray] = None
            if ev_folds >= 2:
                mode = 1 if self.task == "binary" else 0
                if self.task == "binary":
                    pos_cnt = int(np.sum(y_ev > 0.5))
                    neg_cnt = n_ev - pos_cnt
                    ev_folds = min(ev_folds, pos_cnt, neg_cnt)
                if ev_folds >= 2:
                    fids_ev = _build_fold_ids_native(
                        n_ev,
                        ev_folds,
                        mode=mode,
                        shuffle=True,
                        seed=self.seed + 8888,
                        labels=y_ev.astype(np.float64) if self.task == "binary" else None,
                    )
        else:
            Z_ev = self.oof_raw_
            l2_ev = self.layer2_oof_
            y_ev = self.y_train_
            fids_ev = self.fold_ids_

        l1_ev_scaled = self._combine_l1_scaled_margin(Z_ev, sig_scale)
        l2_ev_scaled = l2_ev * sig_scale if self.task == "binary" else l2_ev
        blend_mat = np.column_stack([l1_ev_scaled, l2_ev_scaled])
        blend_method = "nn_logistic" if self.task == "binary" else "nn_ridge"
        self.layer2_blend_selection_ = select_ensemble_weights(
            blend_mat,
            y_ev,
            task=self.task,
            method=blend_method,
            fold_ids=fids_ev,
            alphas=alphas,
        )
        self.layer2_blend_oof_metric_ = float(self.layer2_blend_selection_.oof_metric)

    def _fit_layer2(
        self,
        X_raw: Any,
        fids: np.ndarray,
        base_params: Dict[str, Any],
        *,
        alphas: Optional[Sequence[float]] = None,
    ) -> None:
        assert self.oof_raw_ is not None
        assert self.y_train_ is not None
        sig_scale = float(self.base_params.get("sigmoid", 1.0)) if self.task == "binary" else 1.0

        base_mask = getattr(self, "_l1_fit_mask_", None)
        meta_mask = getattr(self, "layer2_eval_mask_", None)
        X_l2_all = self._build_layer2_features(self.oof_raw_, X_raw)
        if base_mask is not None and meta_mask is not None:
            X_l2_fit = _slice_rows(X_l2_all, base_mask)
            y_fit64 = self.y_train_[base_mask]
            X_l2_meta = _slice_rows(X_l2_all, meta_mask)
            y_meta64 = self.y_train_[meta_mask]
        else:
            X_l2_fit = X_l2_all
            y_fit64 = self.y_train_
            X_l2_meta = None
            y_meta64 = None

        y_fit32 = y_fit64.astype(np.float32)

        if self.layer2_model == "gbdt":
            # Allow-list safe base params so feature-indexed settings (categorical_feature, monotone_constraints, etc.)
            # and Layer-1 iteration limits never leak into the Layer-2 feature space.
            l2_params: Dict[str, Any] = {k: base_params[k] for k in _L2_SAFE_BASE_PARAMS if k in base_params}
            l2_params.update(
                {
                    "boosting": "gbdt",
                    "feature_pre_filter": False,
                    "max_depth": 3,
                    "num_leaves": 7,
                    "learning_rate": 0.03,
                    "feature_fraction": 0.85,
                    "bagging_fraction": 0.85,
                    "bagging_freq": 1,
                    "min_data_in_leaf": max(15, min(50, len(y_fit32) // 50)),
                    "lambda_l2": 10.0,
                    "verbose": -1,
                }
            )
            l2_params.update(_canonicalize_params(self.layer2_params))
            l2_rounds = int(l2_params.pop("num_iterations", 400))
            l2_es = int(l2_params.pop("early_stopping_round", 40))
            ds_l2 = Dataset(X_l2_fit, label=y_fit32, params=l2_params, free_raw_data=True).construct()
            ens_l2 = Ensemble(
                params=l2_params,
                members=Bags(k=self.nfold, base_seed=self.seed + 7777),
                num_boost_round=l2_rounds,
            ).fit(
                ds_l2,
                fold_ids=fids,
                early_stopping_rounds=l2_es,
                early_stopping_mode="per_fold",
                return_oof=True,
                oof_raw_score=True,
            )
            assert ens_l2.oof_predictions_ is not None
            l2_fit_oof = np.asarray(ens_l2.oof_predictions_, dtype=np.float64)
            self.layer2_booster_ = merge_boosters(
                ens_l2.boosters_,
                weights=[1.0 / len(ens_l2.boosters_)] * len(ens_l2.boosters_),
                use_best_iteration=True,
                strided_members=False,
            )
            self.layer2_linear_ = None
            self.layer2_imputer_medians_ = None
            if base_mask is not None and meta_mask is not None and X_l2_meta is not None:
                l2_full = np.empty(len(self.y_train_), dtype=np.float64)
                l2_full[base_mask] = l2_fit_oof
                l2_full[meta_mask] = np.asarray(
                    self.layer2_booster_.predict(X_l2_meta, raw_score=True), dtype=np.float64
                )
                self.layer2_oof_ = l2_full
            else:
                self.layer2_oof_ = l2_fit_oof
        else:
            X_fit_mat = np.asarray(X_l2_fit, dtype=np.float64)
            X_meta_mat = np.asarray(X_l2_meta, dtype=np.float64) if X_l2_meta is not None else None
            alpha_grid = (
                [float(a) for a in alphas] if alphas is not None else [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
            )
            best_loss = float("inf")
            best_fit_oof: Optional[np.ndarray] = None
            best_meta_pred: Optional[np.ndarray] = None
            best_wb: Optional[Tuple[np.ndarray, float]] = None
            fit_medians = _fit_nan_medians(X_fit_mat)
            X_meta_imp = _apply_nan_medians(X_meta_mat, fit_medians) if X_meta_mat is not None else None
            for a in alpha_grid:
                oof_a = np.empty(len(y_fit64), dtype=np.float64)
                fold_ws: List[np.ndarray] = []
                fold_bs: List[float] = []
                for f in range(self.nfold):
                    va = fids == f
                    tr = ~va
                    med_f = _fit_nan_medians(X_fit_mat[tr])
                    X_tr_f = _apply_nan_medians(X_fit_mat[tr], med_f)
                    X_va_f = _apply_nan_medians(X_fit_mat[va], med_f)
                    if self.layer2_model == "logistic":
                        wf, bf = _fit_l2_logistic_linear(X_tr_f, y_fit64[tr], alpha=a)
                    else:
                        wf, bf = _fit_l2_ridge_linear(X_tr_f, y_fit64[tr], alpha=a)
                    oof_a[va] = X_va_f @ wf + bf
                    fold_ws.append(wf)
                    fold_bs.append(bf)
                w_avg = np.mean(fold_ws, axis=0)
                b_avg = float(np.mean(fold_bs))
                if X_meta_imp is not None and y_meta64 is not None:
                    meta_pred_a = X_meta_imp @ w_avg + b_avg
                    loss_a = _eval_oof_loss(meta_pred_a, y_meta64, task=self.task, space="raw")
                else:
                    meta_pred_a = None
                    loss_a = _eval_oof_loss(oof_a, y_fit64, task=self.task, space="raw")
                if np.isfinite(loss_a) and loss_a < best_loss:
                    best_loss = loss_a
                    best_fit_oof = oof_a
                    best_meta_pred = meta_pred_a
                    best_wb = (w_avg, b_avg)
            assert best_fit_oof is not None
            assert best_wb is not None
            self.layer2_imputer_medians_ = fit_medians
            if base_mask is not None and meta_mask is not None and best_meta_pred is not None:
                l2_full = np.empty(len(self.y_train_), dtype=np.float64)
                l2_full[base_mask] = best_fit_oof
                l2_full[meta_mask] = best_meta_pred
            else:
                l2_full = best_fit_oof
            if self.task == "binary" and sig_scale != 1.0:
                self.layer2_oof_ = l2_full / sig_scale
                self.layer2_linear_ = (best_wb[0] / sig_scale, best_wb[1] / sig_scale)
            else:
                self.layer2_oof_ = l2_full
                self.layer2_linear_ = best_wb
            self.layer2_booster_ = None

        assert self.layer2_oof_ is not None
        if meta_mask is not None and y_meta64 is not None:
            self.layer2_oof_metric_ = _eval_oof_loss(
                self.layer2_oof_[meta_mask] * sig_scale, y_meta64, task=self.task, space="raw"
            )
        else:
            self.layer2_oof_metric_ = _eval_oof_loss(
                self.layer2_oof_ * sig_scale, self.y_train_, task=self.task, space="raw"
            )
        self._layer2_fitted_ = True
        if self.layer2_blend:
            self._fit_layer2_blend(alphas=alphas)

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
        base_mask = getattr(self, "_l1_fit_mask_", None)
        oof_src = self.oof_raw_[base_mask] if base_mask is not None else self.oof_raw_
        y_src = self.y_train_[base_mask] if base_mask is not None else self.y_train_
        oof_for_sel = oof_src * sig_scale if sig_scale != 1.0 else oof_src
        res = select_ensemble_weights(
            oof_for_sel,
            y_src,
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
        self.unified_booster_ = None
        self.selected_uses_oblique_ = False
        self.raw_booster_ = None
        self.oblique_booster_ = None
        self.raw_prob_boosters_ = []
        self.oblique_prob_boosters_ = []
        self.selected_external_models_ = []
        self._external_only_intercept_ = 0.0
        selected_trees = 0
        m_tree = len(self.specs_)
        ext_models = getattr(self, "external_models_", [])

        if res.prediction_space == "raw":
            # Because raw and oblique families share ONE unified Dataset schema, all surviving
            # tree families compile into ONE unified pruned native Booster.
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
            for ext_i, fold_models in enumerate(ext_models):
                w = float(res.weights[m_tree + ext_i])
                if w != 0.0:
                    self.selected_external_models_.append((fold_models, w))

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
            elif not self.selected_external_models_:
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
                else:
                    self._external_only_intercept_ = folded_intercept
            else:
                self._external_only_intercept_ = folded_intercept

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
            for ext_i, fold_models in enumerate(ext_models):
                w = float(res.weights[m_tree + ext_i])
                if w != 0.0:
                    self.selected_external_models_.append((fold_models, w))
            self.selected_uses_oblique_ = any_oblique and self.oblique_pool_ is not None

        self.selected_trees_ = int(selected_trees)
        self.timings_["compile_s"] = float(time.perf_counter() - t_comp)
        if getattr(self, "_layer2_fitted_", False) and self.layer2_blend:
            self._fit_layer2_blend(alphas=alphas)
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

        When oblique features were enabled during training (``self.oblique_pool_ is not None``), pass
        ``ens.transform_features(X)`` to ``booster.predict(...)`` (or call ``ens.predict(X)`` directly).
        """
        if self.selection_ is None:
            raise FalcataError("DiverseEnsemble has not been fitted yet.")
        if getattr(self, "_layer2_fitted_", False):
            raise FalcataError(
                "DiverseEnsemble with stack_layer2=True uses two-stage stacking and cannot be collapsed into "
                "a single additive Booster; call DiverseEnsemble.predict(X) instead."
            )
        if getattr(self, "selected_external_models_", []):
            raise FalcataError(
                "Selected ensemble includes non-tree external/neural models with non-zero weight and cannot "
                "be collapsed into a single native Booster; call DiverseEnsemble.predict(X) instead."
            )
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

    def _predict_legacy_raw(self, X: Any, *, raw_score: bool, sig_scale: float, **kwargs: Any) -> np.ndarray:
        """Predict for older pickled DiverseEnsemble instances lacking unified_booster_."""
        if self.raw_booster_ is not None and self.oblique_booster_ is None:
            return np.asarray(self.raw_booster_.predict(X, raw_score=raw_score, **kwargs), dtype=np.float64)
        margin: Optional[np.ndarray] = None
        if self.raw_booster_ is not None:
            margin = np.asarray(self.raw_booster_.predict(X, raw_score=True, **kwargs), dtype=np.float64)
        if self.oblique_booster_ is not None:
            X_ob = self._transform_oblique(X)
            ob_margin = np.asarray(self.oblique_booster_.predict(X_ob, raw_score=True, **kwargs), dtype=np.float64)
            margin = ob_margin if margin is None else (margin + ob_margin)
        if margin is None:
            assert self.selection_ is not None
            margin = np.full(len(X), self.selection_.intercept / sig_scale, dtype=np.float64)
        return _stable_sigmoid(sig_scale * margin) if (self.task == "binary" and not raw_score) else margin

    def _predict_external_family_raw(self, fold_models: List[Any], X: Any, sig_scale: float) -> np.ndarray:
        preds = [np.asarray(m.predict_raw(X), dtype=np.float64).ravel() for m in fold_models]
        mean_raw = np.mean(preds, axis=0)
        if self.task == "binary" and sig_scale != 1.0:
            mean_raw = mean_raw / sig_scale
        return mean_raw

    def _predict_layer1_matrix(self, X: Any, sig_scale: float, **kwargs: Any) -> np.ndarray:
        """Predict raw margins for every Layer-1 family (tree + external) to feed the Layer-2 stacker."""
        cols: List[np.ndarray] = []
        any_oblique = any(sp.oblique for sp in self.specs_) and self.oblique_pool_ is not None
        need_ob_input = any_oblique or (self.oblique_pool_ is not None and bool(kwargs.get("validate_features", False)))
        X_tree = self._transform_oblique(X) if need_ob_input else X
        tree_kwargs = kwargs
        if not need_ob_input and self.oblique_pool_ is not None:
            self._validate_raw_input_width(X)
            tree_kwargs = dict(kwargs)
            tree_kwargs.setdefault("predict_disable_shape_check", True)
        for bst in self._l1_family_boosters_:
            cols.append(np.asarray(bst.predict(X_tree, raw_score=True, **tree_kwargs), dtype=np.float64))
        for fold_models in getattr(self, "external_models_", []):
            cols.append(self._predict_external_family_raw(fold_models, X, sig_scale))
        return np.column_stack(cols)

    def _predict_layer1_raw(
        self, X: Any, *, raw_score: bool, sig_scale: float, sel_ext: List[Tuple[List[Any], float]], **kwargs: Any
    ) -> np.ndarray:
        unified = getattr(self, "unified_booster_", None)
        if unified is None and not sel_ext:
            if self.raw_booster_ is not None or self.oblique_booster_ is not None:
                return self._predict_legacy_raw(X, raw_score=raw_score, sig_scale=sig_scale, **kwargs)
            margin = np.full(len(X), getattr(self, "_external_only_intercept_", 0.0), dtype=np.float64)
            return _stable_sigmoid(sig_scale * margin) if (self.task == "binary" and not raw_score) else margin
        if unified is not None:
            need_ob_input = getattr(self, "selected_uses_oblique_", False) or (
                self.oblique_pool_ is not None and bool(kwargs.get("validate_features", False))
            )
            if need_ob_input:
                X_in = self._transform_oblique(X)
                pred_kwargs = kwargs
            else:
                X_in = X
                pred_kwargs = dict(kwargs)
                if self.oblique_pool_ is not None:
                    self._validate_raw_input_width(X)
                    pred_kwargs.setdefault("predict_disable_shape_check", True)
            if not sel_ext:
                return np.asarray(unified.predict(X_in, raw_score=raw_score, **pred_kwargs), dtype=np.float64)
            margin = np.asarray(unified.predict(X_in, raw_score=True, **pred_kwargs), dtype=np.float64)
        else:
            margin = np.full(len(X), getattr(self, "_external_only_intercept_", 0.0), dtype=np.float64)

        for fold_models, w in sel_ext:
            margin = margin + w * self._predict_external_family_raw(fold_models, X, sig_scale)
        return _stable_sigmoid(sig_scale * margin) if (self.task == "binary" and not raw_score) else margin

    def _predict_layer1(self, X: Any, *, raw_score: bool = False, **kwargs: Any) -> np.ndarray:
        assert self.selection_ is not None
        res = self.selection_
        sig_scale = float(self.base_params.get("sigmoid", 1.0)) if self.task == "binary" else 1.0
        sel_ext = getattr(self, "selected_external_models_", [])

        if res.prediction_space == "raw":
            return self._predict_layer1_raw(X, raw_score=raw_score, sig_scale=sig_scale, sel_ext=sel_ext, **kwargs)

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
        for fold_models, w in sel_ext:
            ext_raw = self._predict_external_family_raw(fold_models, X, sig_scale)
            cols.append(ext_raw if res.prediction_space == "rank" else _stable_sigmoid(sig_scale * ext_raw))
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

    def predict(self, X: Any, *, raw_score: bool = False, **kwargs: Any) -> np.ndarray:
        """Predict using the compiled pruned native Booster(s), external models, and optional Layer-2 stacker."""
        if self.selection_ is None:
            raise FalcataError("DiverseEnsemble has not been fitted yet.")
        if not getattr(self, "_layer2_fitted_", False):
            return self._predict_layer1(X, raw_score=raw_score, **kwargs)

        sig_scale = float(self.base_params.get("sigmoid", 1.0)) if self.task == "binary" else 1.0
        Z_l1 = self._predict_layer1_matrix(X, sig_scale, **kwargs)
        X_l2 = self._build_layer2_features(Z_l1, X)
        if self.layer2_booster_ is not None:
            l2_raw = np.asarray(self.layer2_booster_.predict(X_l2, raw_score=True), dtype=np.float64)
        else:
            assert self.layer2_linear_ is not None
            w_l2, b_l2 = self.layer2_linear_
            X_l2_mat = np.asarray(X_l2, dtype=np.float64)
            medians = getattr(self, "layer2_imputer_medians_", None)
            if medians is not None:
                X_l2_mat = _apply_nan_medians(X_l2_mat, medians)
            l2_raw = X_l2_mat @ w_l2 + b_l2

        if self.layer2_blend and self.layer2_blend_selection_ is not None:
            # Reuse Z_l1 directly (avoids double Layer-1 inference and keeps raw/prob/rank conventions identical to fit).
            l1_scaled = self._combine_l1_scaled_margin(Z_l1, sig_scale)
            b_res = self.layer2_blend_selection_
            comb_scaled = b_res.weights[0] * l1_scaled + b_res.weights[1] * (l2_raw * sig_scale) + b_res.intercept
            if self.task == "binary":
                return (comb_scaled / sig_scale) if raw_score else _stable_sigmoid(comb_scaled)
            return comb_scaled

        if self.task == "binary" and not raw_score:
            return _stable_sigmoid(sig_scale * l2_raw)
        return l2_raw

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
