# coding: utf-8
"""Batched single-GPU GBDT ensembles and all-folds-at-once GPU cross-validation."""

from __future__ import annotations

import ctypes
import math
import re
from copy import deepcopy
from dataclasses import dataclass
from os import environ
from pathlib import Path
from typing import AbstractSet, Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .basic import (
    _C_API_DTYPE_FLOAT32,
    _C_API_DTYPE_FLOAT64,
    _LIB,
    _NUMERIC_TYPES,
    Booster,
    Dataset,
    FalcataError,
    _c_str,
    _ConfigAliases,
    _is_numeric,
    _is_numpy_1d_array,
    _log_info,
    _param_dict_to_str,
    _resolve_device_type,
    _safe_call,
    _to_string,
    _validate_params_if_strict,
)
from .compat import PANDAS_INSTALLED, pd_DataFrame
from .imbalance import (
    _POLICY_ALL,
    _POLICY_BALANCED_RUS,
    _POLICY_BALANCED_RUS_DYNAMIC,
    _POLICY_BOOTSTRAP,
    _POLICY_FOLD_MASK,
    _POLICY_SUBSAMPLE,
    BalancedROS,
    BalancedRUS,
    Bootstrap,
    RowPolicy,
    Subsample,
    _as_uint8_mult,
    _row_policy_args,
    compose_row_mult,
    find_tomek_links,
    prior_odds_shift,
)

_FLC_ENSEMBLE_TRAIN_FOLD_MEMBERS_EX2: Any = None
if environ.get("FALCATA_BUILD_DOC", "False") != "True":
    _FLC_ENSEMBLE_TRAIN_FOLD_MEMBERS_EX2 = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # train_data
        ctypes.c_char_p,  # base_parameters
        ctypes.c_int,  # num_members
        ctypes.POINTER(ctypes.c_char_p),  # member_param_overrides
        ctypes.POINTER(ctypes.c_int),  # member_fold_ids
        ctypes.POINTER(ctypes.c_int),  # member_max_iterations
        ctypes.POINTER(ctypes.c_int),  # member_early_stopping_rounds
        ctypes.POINTER(ctypes.c_uint8),  # member_feature_masks
        ctypes.c_int,  # mask_cols
        ctypes.POINTER(ctypes.c_int),  # member_oof_groups
        ctypes.c_int,  # num_oof_groups
        ctypes.POINTER(ctypes.c_uint8),  # fold_ids
        ctypes.c_int64,  # fold_ids_len
        ctypes.c_int,  # num_iterations
        ctypes.c_int,  # early_stopping_rounds
        ctypes.c_int,  # return_oof
        ctypes.c_void_p,  # raw_data
        ctypes.c_int,  # raw_data_type
        ctypes.c_int64,  # raw_nrow
        ctypes.c_int32,  # raw_ncol
        ctypes.c_int,  # raw_is_row_major
        ctypes.c_void_p,  # cat_cols
        ctypes.c_int32,  # num_cat_cols
        ctypes.c_int,  # ctr_max_order
        ctypes.c_int,  # ctr_max_pairs
        ctypes.c_int,  # ctr_pair_selection_mode
        ctypes.c_void_p,  # ctr_priors
        ctypes.c_int,  # ctr_num_priors
        ctypes.c_int,  # ctr_inner_nfold
        ctypes.c_int,  # ctr_n_perms
        ctypes.c_uint64,  # ctr_seed
        ctypes.c_int,  # ctr_use_cuda
        ctypes.c_int,  # ctr_gpu_device_id
        ctypes.c_double,  # time_limit_sec
        ctypes.POINTER(ctypes.c_void_p),  # out_boosters
        ctypes.POINTER(ctypes.c_int),  # out_best_iterations
        ctypes.POINTER(ctypes.c_double),  # out_oof_preds
        ctypes.c_int64,  # oof_capacity
        ctypes.POINTER(ctypes.c_int64),  # out_total_trees
        ctypes.POINTER(ctypes.c_double),  # out_train_ms
        ctypes.POINTER(ctypes.c_int),  # out_time_limit_reached
    )(("FLC_EnsembleTrainFoldMembersEx2", _LIB))


def _validate_time_limit_sec(time_limit: Optional[float], name: str = "time_limit") -> float:
    """Validate optional wall-clock time limit in seconds (None -> 0.0 unlimited)."""
    if time_limit is None:
        return 0.0
    if isinstance(time_limit, (bool, np.bool_)) or not isinstance(time_limit, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be None or a positive finite float (seconds), got {time_limit!r}")
    val = float(time_limit)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be a positive finite float (seconds), got {time_limit!r}")
    return val


def _require_int_in_range(val: Any, name: str, lo: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}], got {val!r}")
    iv = int(val)
    if iv < lo or iv > hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {iv}")
    return iv


__all__ = [
    "Bags",
    "LogUniform",
    "GroupKFold",
    "TimeSeriesSplit",
    "Ensemble",
    "merge_boosters",
    "GroupBlendResult",
    "fit_group_balanced_blend",
]

# Early stopping mode constants matching C++ Falcata::EnsembleEarlyStoppingMode
_ES_NONE = 0
_ES_MEAN = 1
_ES_PER_FOLD = 2

# Validation metric constants matching C++ Falcata::EnsembleValidMetricKind
_VALID_METRIC_L2 = 0
_VALID_METRIC_RMSE = 1
_VALID_METRIC_BINARY_LOGLOSS = 2
_VALID_METRIC_BINARY_FOCAL = 3
_VALID_METRIC_BINARY_LOGLOSS_CALIBRATED = 4
_VALID_METRIC_BINARY_FOCAL_CALIBRATED = 5
_VALID_METRIC_MULTI_LOGLOSS = 6
_VALID_METRIC_MULTI_ERROR = 7
_VALID_METRIC_NDCG = 8
_VALID_METRIC_BINARY_AP = 9
_VALID_METRIC_BINARY_AUC = 10
_VALID_METRIC_CROSS_ENTROPY = 11

_BINARY_OBJECTIVES = frozenset({"binary", "binary_logloss", "focal", "binary_focal", "focal_loss"})
_SOFT_LABEL_OBJECTIVES = frozenset({"cross_entropy", "xentropy"})
_FOCAL_OBJECTIVES = frozenset({"focal", "binary_focal", "focal_loss"})
_MULTICLASS_OBJECTIVES = frozenset({"multiclass", "softmax"})
_RANKING_OBJECTIVES = frozenset(
    {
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
)

# Aggregation mode constants matching C++ Falcata::kEnsembleAgg*
_AGG_MARGIN_MEAN = 0
_AGG_PROB_MEAN = 1
_AGG_RANK_MEAN = 2
_AGG_MEMBERS = 3

_AGG_MODE_MAP = {
    "margin_mean": _AGG_MARGIN_MEAN,
    "prob_mean": _AGG_PROB_MEAN,
    "rank_mean": _AGG_RANK_MEAN,
}

_OVERRIDE_CLASS_NAMES = {
    0: "free",
    1: "work",
    2: "shape",
    3: "immutable",
}


@dataclass(frozen=True)
class Bags:
    """Generator for K ensemble members with unified uint8 row_mult sampling and seed policy."""

    k: int
    rows: Union[Bootstrap, Subsample, BalancedRUS, BalancedROS, None] = None
    seeds: str = "per_member"  # "per_member" | "shared"
    base_seed: int = 42
    tomek_links: bool = False
    tomek_remove: str = "majority"  # "majority" | "both"
    tomek_standardize: bool = True

    def __post_init__(self) -> None:
        if int(self.k) < 1:
            raise ValueError(f"Bags.k must be >= 1, got {self.k}")
        if self.seeds not in ("per_member", "shared"):
            raise ValueError(f"Bags.seeds must be 'per_member' or 'shared', got {self.seeds!r}")
        if self.tomek_remove not in ("majority", "both"):
            raise ValueError(f"Bags.tomek_remove must be 'majority' or 'both', got {self.tomek_remove!r}")


@dataclass(frozen=True)
class LogUniform:
    """Log-uniform continuous sampler over [low, high] for per-member float hyperparameter overrides."""

    low: float
    high: float

    def __post_init__(self) -> None:
        if not (float(self.low) > 0.0 and float(self.high) > float(self.low)):
            raise ValueError(f"LogUniform requires 0 < low < high, got low={self.low}, high={self.high}")

    def sample(self, k: int, rng: np.random.Generator) -> List[float]:
        """Draw ``k`` log-uniform samples using ``rng``."""
        log_vals = rng.uniform(math.log(self.low), math.log(self.high), size=k)
        return [float(math.exp(v)) for v in log_vals]


class GroupKFold:
    """Lightweight GroupKFold splitter producing balanced contiguous/group fold assignments."""

    def __init__(self, groups: np.ndarray, k: int = 5):
        self.groups = np.asarray(groups)
        self.k = int(k)
        if self.k < 2 or self.k > 255:
            raise ValueError(f"k must be in [2, 255], got {self.k}")

    def fold_ids(self) -> np.ndarray:
        """Return a 1-D ``uint8`` array mapping each row to its assigned fold in ``0..k-1``."""
        groups_1d = self.groups.ravel()
        num_data = int(groups_1d.shape[0])
        if np.issubdtype(groups_1d.dtype, np.integer) and groups_1d.dtype != np.uint64:
            g64 = np.ascontiguousarray(groups_1d, dtype=np.int64)
        else:
            _, inv = np.unique(groups_1d, return_inverse=True)
            g64 = np.ascontiguousarray(inv, dtype=np.int64)
        out_i32 = np.empty(num_data, dtype=np.int32)
        try:
            _safe_call(
                _LIB.FLC_BuildFoldIds(
                    ctypes.c_int64(num_data),
                    ctypes.c_int32(self.k),
                    ctypes.c_int(2),  # C_API_CV_FOLD_GROUP
                    ctypes.c_int(0),
                    ctypes.c_uint64(0),
                    ctypes.c_void_p(0),
                    g64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    out_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                )
            )
        except FalcataError as exc:
            if "unique groups" in str(exc):
                raise ValueError(str(exc)) from exc
            raise
        return out_i32.astype(np.uint8, copy=False)

    def split(self, X: Any = None, y: Any = None, groups: Any = None) -> Iterable[Tuple[np.ndarray, np.ndarray]]:
        """Yield ``(train_indices, valid_indices)`` tuples for each of the ``k`` group folds."""
        fids = self.fold_ids()
        idx = np.arange(len(fids), dtype=np.int64)
        for f in range(self.k):
            mask = fids == f
            yield idx[~mask], idx[mask]


class TimeSeriesSplit:
    """Expanding or rolling-window time-series cross-validation splitter.

    Produces chronologically ordered ``(train_indices, test_indices)`` pairs where every
    validation window strictly follows its training window (with an optional ``gap``
    between them and an optional ``max_train_size`` cap for rolling windows), matching
    ``sklearn.model_selection.TimeSeriesSplit`` index-for-index while integrating natively
    with Falcata's all-folds-at-once batched GPU ``cv()`` (without ``scikit-learn``).

    Parameters
    ----------
    n_splits : int, default=5
        Number of time-ordered validation splits (must be >= 2).
    max_train_size : int or None, optional
        Maximum number of training rows in each fold. ``None`` uses an expanding window
        starting from row 0; a positive integer uses a fixed-length rolling window.
    test_size : int or None, optional
        Number of rows in each validation fold. ``None`` defaults to
        ``n_samples // (n_splits + 1)``.
    gap : int, default=0
        Number of rows excluded between the end of each training window and the start of
        the corresponding validation window.
    """

    def __init__(
        self,
        n_splits: int = 5,
        *,
        max_train_size: Optional[int] = None,
        test_size: Optional[int] = None,
        gap: int = 0,
    ):
        self.n_splits = int(n_splits)
        if self.n_splits < 2:
            raise ValueError(f"n_splits must be >= 2, got {self.n_splits}")
        self.max_train_size = None if max_train_size is None else int(max_train_size)
        if self.max_train_size is not None and self.max_train_size < 1:
            raise ValueError(f"max_train_size must be >= 1 or None, got {self.max_train_size}")
        self.test_size = None if test_size is None else int(test_size)
        if self.test_size is not None and self.test_size < 1:
            raise ValueError(f"test_size must be >= 1 or None, got {self.test_size}")
        self.gap = int(gap)
        if self.gap < 0:
            raise ValueError(f"gap must be >= 0, got {self.gap}")

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        """Return the number of splitting iterations."""
        return self.n_splits

    def fold_ranges(self, n_samples: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute ``(train_starts, train_ends, test_starts, test_ends)`` via native ``FLC_BuildTimeSeriesSplits``."""
        n = int(n_samples)
        n_folds = self.n_splits + 1
        if n_folds > n:
            raise ValueError(f"Cannot have number of folds={n_folds} greater than the number of samples={n}.")
        ts = self.test_size if self.test_size is not None else (n // n_folds)
        if ts < 1:
            raise ValueError(f"Resolved test_size={ts} must be >= 1 for n_samples={n} and n_splits={self.n_splits}.")
        first_test_start = n - self.n_splits * ts
        if first_test_start - self.gap <= 0:
            raise ValueError(
                f"Too many splits={self.n_splits} for number of samples={n} with test_size={ts} and gap={self.gap}."
            )
        train_starts = np.empty(self.n_splits, dtype=np.int32)
        train_ends = np.empty(self.n_splits, dtype=np.int32)
        test_starts = np.empty(self.n_splits, dtype=np.int32)
        test_ends = np.empty(self.n_splits, dtype=np.int32)
        _safe_call(
            _LIB.FLC_BuildTimeSeriesSplits(
                ctypes.c_int32(n),
                ctypes.c_int32(self.n_splits),
                ctypes.c_int32(self.max_train_size if self.max_train_size is not None else 0),
                ctypes.c_int32(self.test_size if self.test_size is not None else 0),
                ctypes.c_int32(self.gap),
                train_starts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                train_ends.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                test_starts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                test_ends.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
        )
        return train_starts, train_ends, test_starts, test_ends

    def split(self, X: Any, y: Any = None, groups: Any = None) -> Iterable[Tuple[np.ndarray, np.ndarray]]:
        """Yield ``(train_indices, test_indices)`` arrays for each chronological split."""
        n_samples = X.num_data() if isinstance(X, Dataset) else len(X)
        train_starts, train_ends, test_starts, test_ends = self.fold_ranges(n_samples)
        for i in range(self.n_splits):
            yield (
                np.arange(int(train_starts[i]), int(train_ends[i]), dtype=np.int64),
                np.arange(int(test_starts[i]), int(test_ends[i]), dtype=np.int64),
            )


def _classify_override(key: str) -> str:
    out_cls = ctypes.c_int(0)
    _safe_call(_LIB.FLC_EnsembleClassifyOverride(_c_str(key), ctypes.byref(out_cls)))
    return _OVERRIDE_CLASS_NAMES.get(int(out_cls.value), "free")


def _stable_sigmoid(x: Any) -> Any:
    if type(x).__module__.startswith("torch"):
        return x.sigmoid()
    pos = x >= 0.0
    out = np.empty_like(x, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_neg = np.exp(x[~pos])
    out[~pos] = exp_neg / (1.0 + exp_neg)
    return out


def _aggregate_predictions_cpu(
    raw_mat: np.ndarray,
    *,
    agg_mode: int,
    is_binary: bool,
    raw_score: bool,
    weights: Optional[np.ndarray] = None,
    prior_deltas: Optional[np.ndarray] = None,
    sigmoids: Optional[np.ndarray] = None,
    member_scales: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Aggregate a host ``(N, K)`` float64 raw-margin array via ``FLC_EnsembleAggregatePredictionsEx``."""
    mat = np.ascontiguousarray(raw_mat, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(f"Expected 2-D raw_margins array, got shape {mat.shape}")
    nrow, k = int(mat.shape[0]), int(mat.shape[1])
    out_shape: Tuple[int, ...] = (nrow, k) if agg_mode == _AGG_MEMBERS else (nrow,)
    out = np.empty(out_shape, dtype=np.float64)
    w_c = np.ascontiguousarray(weights, dtype=np.float64) if weights is not None else None
    d_c = np.ascontiguousarray(prior_deltas, dtype=np.float64) if prior_deltas is not None else None
    s_c = np.ascontiguousarray(sigmoids, dtype=np.float64) if sigmoids is not None else None
    sc_c = np.ascontiguousarray(member_scales, dtype=np.float64) if member_scales is not None else None
    if w_c is not None and (w_c.ndim != 1 or w_c.shape[0] != k):
        raise ValueError(f"weights must have shape ({k},), got {w_c.shape}")
    if d_c is not None and (d_c.ndim != 1 or d_c.shape[0] != k):
        raise ValueError(f"prior_deltas must have shape ({k},), got {d_c.shape}")
    if s_c is not None and (s_c.ndim != 1 or s_c.shape[0] != k):
        raise ValueError(f"sigmoids must have shape ({k},), got {s_c.shape}")
    if sc_c is not None and (sc_c.ndim != 1 or sc_c.shape[0] != k):
        raise ValueError(f"member_scales must have shape ({k},), got {sc_c.shape}")
    _safe_call(
        _LIB.FLC_EnsembleAggregatePredictionsEx(
            mat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int64(nrow),
            ctypes.c_int32(k),
            ctypes.c_int(agg_mode),
            ctypes.c_int(1 if is_binary else 0),
            ctypes.c_int(1 if raw_score else 0),
            w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if w_c is not None else None,
            d_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if d_c is not None else None,
            s_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if s_c is not None else None,
            sc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if sc_c is not None else None,
            ctypes.c_int(0),
            ctypes.c_int(-1),
            ctypes.c_void_p(0),
            ctypes.c_int(0),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    )
    return out


def _average_normalized_ranks(vals: np.ndarray) -> np.ndarray:
    """Compute tie-averaged ranks normalized to [0, 1] via native C++ ``FLC_EnsembleAggregatePredictions``."""
    arr = np.ascontiguousarray(vals, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1-D array, got shape {arr.shape}")
    return _aggregate_predictions_cpu(
        arr.reshape(-1, 1),
        agg_mode=_AGG_RANK_MEAN,
        is_binary=False,
        raw_score=True,
    )


_INT32_RE = re.compile(r"^([+-]?)0*([0-9]+)$")
_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1
_CPP_TRIM_CHARS = " \f\n\r\t\v"


def _format_override_value(val: Any) -> Tuple[bool, str]:
    """Format a single parameter override value the same way ``_param_dict_to_str`` does.

    Returns ``(is_unset, text)`` where ``is_unset`` is True when the value is omitted or serializes to an
    empty/whitespace parameter string (e.g. ``None``, ``""``, ``" "``, ``[]``, ``[""]``). Unsupported types
    return ``(False, "")`` so ``_param_dict_to_str`` still raises ``TypeError``.
    """
    if val is None:
        return True, ""
    if isinstance(val, (list, tuple, set)) or _is_numpy_1d_array(val):
        text = ",".join(map(_to_string, val))
        return not text.strip(_CPP_TRIM_CHARS), text
    if isinstance(val, str):
        return not val.strip(_CPP_TRIM_CHARS), val
    if isinstance(val, (Path, _NUMERIC_TYPES)) or _is_numeric(val):
        text = f"{val}"
        return not text.strip(_CPP_TRIM_CHARS), text
    return False, ""


def _parse_int32_token(token: str) -> Optional[int]:
    m = _INT32_RE.match(token)
    if m is None:
        return None
    sign, digits = m.groups()
    if len(digits) > 10:
        return None
    parsed = int(sign + digits)
    if parsed < _INT32_MIN or parsed > _INT32_MAX:
        return None
    return parsed


def _parse_explicit_int32_seed(val: Any) -> Tuple[Optional[int], bool]:
    r"""Parse an explicit seed override consistently with ``_param_dict_to_str`` and C++ ``Config::Str2Map``.

    Returns ``(parsed_seed, needs_normalize)`` where ``needs_normalize`` is True when leading ``[ \t\n\r]``
    surrounded an otherwise clean integer token (e.g. ``" 9"``) so the caller should store the normalized integer
    in the member override dict for C++ parity.
    """
    is_unset, text = _format_override_value(val)
    if is_unset:
        return None, False
    # Exact C++ Config::Str2Map + KV2MapCollect sequence: split on [ \t\n\r], Common::Trim, RemoveQuotationSymbol.
    first_tok = re.split(r"[ \t\n\r]+", text, maxsplit=1)[0]
    cleaned = first_tok.strip(_CPP_TRIM_CHARS).strip("'\"")
    parsed = _parse_int32_token(cleaned)
    if parsed is not None:
        return parsed, False
    # Preserve compatibility for whitespace-padded integer strings like " 9" / "\t9" by normalizing both paths.
    if text and text[0] in " \t\n\r":
        stripped = text.strip(_CPP_TRIM_CHARS).strip("'\"")
        parsed_ws = _parse_int32_token(stripped)
        if parsed_ws is not None:
            return parsed_ws, True
    return None, False


def _get_param_by_aliases(params: Dict[str, Any], main_param_name: str, default: Any = None) -> Any:
    """Resolve a parameter with canonical-name precedence and deterministic alias ordering."""
    if main_param_name in params and params[main_param_name] is not None:
        return params[main_param_name]
    for alias in sorted(_ConfigAliases.get(main_param_name)):
        if alias != main_param_name and alias in params and params[alias] is not None:
            return params[alias]
    return default


def _run_ensemble_train_cuda(
    *,
    train_set: Dataset,
    base_params: Dict[str, Any],
    member_overrides: List[Dict[str, Any]],
    member_row_policies: List[int],
    member_fold_ids: List[int],
    member_row_params: List[float],
    member_row_stochastic: List[int],
    member_seeds: List[int],
    member_max_iterations: List[int],
    member_feature_masks: Optional[np.ndarray] = None,
    member_oof_groups: Optional[List[int]] = None,
    num_oof_groups: int = 1,
    member_apply_base_row_mult: Optional[Sequence[int]] = None,
    member_early_stopping_rounds: Optional[Sequence[int]] = None,
    member_valid_metric_kinds: Optional[Sequence[int]] = None,
    fold_ids: Optional[np.ndarray],
    base_row_mult: Optional[np.ndarray],
    base_row_mult_exempt_fold: Optional[np.ndarray] = None,
    shared_feature_sampling: bool,
    num_boost_round: int,
    early_stopping_rounds: int,
    early_stopping_mode: int,
    return_oof: bool,
    oof_raw_score: bool,
    valid_metric_kind: int,
    use_cpu: bool = False,
    use_metal: bool = False,
    collect_valid_metrics: bool = True,
    member_train_starts: Optional[Sequence[int]] = None,
    member_train_ends: Optional[Sequence[int]] = None,
    num_class: int = 1,
    time_limit: Optional[float] = None,
) -> Dict[str, Any]:
    """Invoke FLC_EnsembleTrainCUDAEx3, FLC_EnsembleTrainMetalEx3, or FLC_EnsembleTrainCPUEx3."""
    time_limit_sec = _validate_time_limit_sec(time_limit)
    train_set = train_set.construct()
    k = len(member_overrides)
    num_data = train_set.num_data()

    base_str = _param_dict_to_str(base_params)
    ov_bytes = [_c_str(_param_dict_to_str(d)) for d in member_overrides]
    ov_arr = (ctypes.c_char_p * k)(*ov_bytes)
    rp_arr = (ctypes.c_int * k)(*member_row_policies)
    fi_arr = (ctypes.c_int * k)(*member_fold_ids)
    rv_arr = (ctypes.c_double * k)(*member_row_params)
    rs_arr = (ctypes.c_int * k)(*member_row_stochastic)
    sd_arr = (ctypes.c_uint32 * k)(*[int(s) & 0xFFFFFFFF for s in member_seeds])
    mi_arr = (ctypes.c_int * k)(*member_max_iterations)

    feat_mask_ptr: Any = None
    feat_mask_arr: Optional[np.ndarray] = None
    if member_feature_masks is not None:
        num_features = train_set.num_feature()
        fm = np.asarray(member_feature_masks)
        if fm.ndim != 2 or fm.shape != (k, num_features):
            raise ValueError(f"member_feature_masks must have shape ({k}, {num_features}), got {fm.shape}")
        feat_mask_arr = np.ascontiguousarray(fm != 0, dtype=np.uint8)
        feat_mask_ptr = feat_mask_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

    oof_grp_ptr: Any = None
    oof_grp_arr: Any = None
    eff_oof_groups = 1
    if member_oof_groups is not None:
        if len(member_oof_groups) != k:
            raise ValueError(f"member_oof_groups length ({len(member_oof_groups)}) != number of members ({k})")
        eff_oof_groups = max(1, int(num_oof_groups))
        if any(g < 0 or g >= eff_oof_groups for g in member_oof_groups):
            raise ValueError(f"member_oof_groups values must lie in [0, {eff_oof_groups - 1}]")
        oof_grp_arr = (ctypes.c_int * k)(*[int(g) for g in member_oof_groups])
        oof_grp_ptr = oof_grp_arr

    fold_ptr: Any = None
    fold_arr: Optional[np.ndarray] = None
    if fold_ids is not None:
        fold_arr = _as_uint8_mult(fold_ids, name="fold_ids")
        if fold_arr.shape[0] != num_data:
            raise ValueError(f"fold_ids length ({fold_arr.shape[0]}) != num_data ({num_data})")
        fold_ptr = fold_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

    base_rm_ptr: Any = None
    base_rm_arr: Optional[np.ndarray] = None
    if base_row_mult is not None:
        base_rm_arr = _as_uint8_mult(base_row_mult, name="base_row_mult")
        if base_rm_arr.shape[0] != num_data:
            raise ValueError(f"base_row_mult length ({base_rm_arr.shape[0]}) != num_data ({num_data})")
        base_rm_ptr = base_rm_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

    base_exempt_ptr: Any = None
    base_exempt_arr: Optional[np.ndarray] = None
    if base_row_mult_exempt_fold is not None:
        base_exempt_arr = _as_uint8_mult(base_row_mult_exempt_fold, name="base_row_mult_exempt_fold")
        if base_exempt_arr.shape[0] != num_data:
            raise ValueError(f"base_row_mult_exempt_fold length ({base_exempt_arr.shape[0]}) != num_data ({num_data})")
        base_exempt_ptr = base_exempt_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

    apply_base_ptr: Any = None
    apply_base_arr: Optional[np.ndarray] = None
    if member_apply_base_row_mult is not None:
        if len(member_apply_base_row_mult) != k:
            raise ValueError(
                f"member_apply_base_row_mult length ({len(member_apply_base_row_mult)}) != number of members ({k})"
            )
        apply_base_arr = np.ascontiguousarray(np.asarray(member_apply_base_row_mult) != 0, dtype=np.uint8)
        apply_base_ptr = apply_base_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

    member_es_ptr: Any = None
    member_es_arr: Any = None
    if member_early_stopping_rounds is not None:
        if len(member_early_stopping_rounds) != k:
            raise ValueError(
                f"member_early_stopping_rounds length ({len(member_early_stopping_rounds)}) != number of members ({k})"
            )
        member_es_arr = (ctypes.c_int * k)(*[int(v) for v in member_early_stopping_rounds])
        member_es_ptr = member_es_arr

    member_vmk_ptr: Any = None
    member_vmk_arr: Any = None
    if member_valid_metric_kinds is not None:
        if len(member_valid_metric_kinds) != k:
            raise ValueError(
                f"member_valid_metric_kinds length ({len(member_valid_metric_kinds)}) != number of members ({k})"
            )
        member_vmk_arr = (ctypes.c_int * k)(*[int(v) for v in member_valid_metric_kinds])
        member_vmk_ptr = member_vmk_arr

    train_starts_ptr: Any = None
    train_starts_arr: Any = None
    train_ends_ptr: Any = None
    train_ends_arr: Any = None
    if member_train_starts is not None or member_train_ends is not None:
        if member_train_starts is None or member_train_ends is None:
            raise ValueError("member_train_starts and member_train_ends must both be provided or both be None")
        if len(member_train_starts) != k or len(member_train_ends) != k:
            raise ValueError(f"member_train_starts/ends lengths must equal number of members ({k})")
        train_starts_arr = (ctypes.c_int32 * k)(*[int(v) for v in member_train_starts])
        train_ends_arr = (ctypes.c_int32 * k)(*[int(v) for v in member_train_ends])
        train_starts_ptr = train_starts_arr
        train_ends_ptr = train_ends_arr

    eff_num_class = max(1, int(num_class))
    max_iters = max([num_boost_round] + [m for m in member_max_iterations if m > 0])
    out_handles = (ctypes.c_void_p * k)()
    out_best_iters = (ctypes.c_int * k)()
    out_global_best = ctypes.c_int(0)
    out_completed = ctypes.c_int(0)
    out_train_priors = (ctypes.c_double * k)()

    valid_metrics_buf: Optional[np.ndarray] = None
    valid_metrics_ptr: Any = None
    if fold_ids is not None and collect_valid_metrics:
        valid_metrics_buf = np.empty((max_iters, k), dtype=np.float64)
        valid_metrics_ptr = valid_metrics_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    oof_buf: Optional[np.ndarray] = None
    oof_ptr: Any = None
    if fold_ids is not None and return_oof:
        if member_oof_groups is not None:
            if eff_num_class > 1:
                oof_buf = np.empty((eff_oof_groups, num_data, eff_num_class), dtype=np.float64)
            else:
                oof_buf = np.empty((eff_oof_groups, num_data), dtype=np.float64)
        elif eff_num_class > 1:
            oof_buf = np.empty((num_data, eff_num_class), dtype=np.float64)
        else:
            oof_buf = np.empty(num_data, dtype=np.float64)
        oof_ptr = oof_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    stats_ints = (ctypes.c_int * 7)()
    stats_doubles = (ctypes.c_double * 3)()
    out_tl_reached = ctypes.c_int(0)

    if use_metal:
        _safe_call(
            _LIB.FLC_EnsembleTrainMetalEx3(
                train_set._handle,
                _c_str(base_str),
                ctypes.c_int(k),
                ov_arr,
                rp_arr,
                fi_arr,
                rv_arr,
                rs_arr,
                sd_arr,
                mi_arr,
                feat_mask_ptr,
                oof_grp_ptr,
                ctypes.c_int(eff_oof_groups),
                apply_base_ptr,
                member_es_ptr,
                member_vmk_ptr,
                train_starts_ptr,
                train_ends_ptr,
                fold_ptr,
                base_rm_ptr,
                base_exempt_ptr,
                ctypes.c_int(1 if shared_feature_sampling else 0),
                ctypes.c_int(num_boost_round),
                ctypes.c_int(early_stopping_rounds),
                ctypes.c_int(early_stopping_mode),
                ctypes.c_int(1 if return_oof else 0),
                ctypes.c_int(1 if oof_raw_score else 0),
                ctypes.c_int(valid_metric_kind),
                ctypes.c_double(time_limit_sec),
                out_handles,
                out_best_iters,
                ctypes.byref(out_global_best),
                ctypes.byref(out_completed),
                valid_metrics_ptr,
                oof_ptr,
                ctypes.c_int64(int(oof_buf.size) if oof_buf is not None else 0),
                out_train_priors,
                stats_ints,
                stats_doubles,
                ctypes.byref(out_tl_reached),
            )
        )
    elif use_cpu:
        _safe_call(
            _LIB.FLC_EnsembleTrainCPUEx3(
                train_set._handle,
                _c_str(base_str),
                ctypes.c_int(k),
                ov_arr,
                rp_arr,
                fi_arr,
                rv_arr,
                rs_arr,
                sd_arr,
                mi_arr,
                feat_mask_ptr,
                oof_grp_ptr,
                ctypes.c_int(eff_oof_groups),
                apply_base_ptr,
                member_es_ptr,
                member_vmk_ptr,
                train_starts_ptr,
                train_ends_ptr,
                fold_ptr,
                base_rm_ptr,
                base_exempt_ptr,
                ctypes.c_int(1 if shared_feature_sampling else 0),
                ctypes.c_int(num_boost_round),
                ctypes.c_int(early_stopping_rounds),
                ctypes.c_int(early_stopping_mode),
                ctypes.c_int(1 if return_oof else 0),
                ctypes.c_int(1 if oof_raw_score else 0),
                ctypes.c_int(valid_metric_kind),
                ctypes.c_double(time_limit_sec),
                out_handles,
                out_best_iters,
                ctypes.byref(out_global_best),
                ctypes.byref(out_completed),
                valid_metrics_ptr,
                oof_ptr,
                ctypes.c_int64(int(oof_buf.size) if oof_buf is not None else 0),
                out_train_priors,
                stats_ints,
                stats_doubles,
                ctypes.byref(out_tl_reached),
            )
        )
    else:
        _safe_call(
            _LIB.FLC_EnsembleTrainCUDAEx3(
                train_set._handle,
                _c_str(base_str),
                ctypes.c_int(k),
                ov_arr,
                rp_arr,
                fi_arr,
                rv_arr,
                rs_arr,
                sd_arr,
                mi_arr,
                feat_mask_ptr,
                oof_grp_ptr,
                ctypes.c_int(eff_oof_groups),
                apply_base_ptr,
                member_es_ptr,
                member_vmk_ptr,
                train_starts_ptr,
                train_ends_ptr,
                fold_ptr,
                base_rm_ptr,
                base_exempt_ptr,
                ctypes.c_int(1 if shared_feature_sampling else 0),
                ctypes.c_int(num_boost_round),
                ctypes.c_int(early_stopping_rounds),
                ctypes.c_int(early_stopping_mode),
                ctypes.c_int(1 if return_oof else 0),
                ctypes.c_int(1 if oof_raw_score else 0),
                ctypes.c_int(valid_metric_kind),
                ctypes.c_double(time_limit_sec),
                out_handles,
                out_best_iters,
                ctypes.byref(out_global_best),
                ctypes.byref(out_completed),
                valid_metrics_ptr,
                oof_ptr,
                ctypes.c_int64(int(oof_buf.size) if oof_buf is not None else 0),
                out_train_priors,
                stats_ints,
                stats_doubles,
                ctypes.byref(out_tl_reached),
            )
        )

    pandas_categorical = getattr(train_set, "pandas_categorical", None)
    boosters: List[Booster] = []
    next_unowned = 0
    try:
        for idx in range(k):
            handle = ctypes.c_void_p(out_handles[idx])
            next_unowned = idx + 1  # Booster._from_handle takes ownership and frees handle on error.
            bst = Booster._from_handle(handle)
            if pandas_categorical is not None:
                bst.pandas_categorical = deepcopy(pandas_categorical)
            if out_best_iters[idx] > 0:
                bst.best_iteration = int(out_best_iters[idx])
            boosters.append(bst)
    except Exception:
        for idx in range(next_unowned, k):
            if out_handles[idx]:
                _LIB.FLC_BoosterFree(ctypes.c_void_p(out_handles[idx]))
        raise

    completed = int(out_completed.value)
    valid_metrics = valid_metrics_buf[:completed].copy() if valid_metrics_buf is not None else None

    stats = {
        "num_members": int(stats_ints[0]),
        "slots_allocated": int(stats_ints[1]),
        "num_waves_initial": int(stats_ints[2]),
        "completed_iterations": completed,
        "total_trees_trained": int(stats_ints[4]),
        "idle_member_steps": int(stats_ints[5]),
        "shared_feature_sampling": bool(stats_ints[6]),
        "peak_vram_mb": float(stats_doubles[0]),
        "slot_init_ms": float(stats_doubles[1]),
        "train_ms": float(stats_doubles[2]),
        "time_limit_reached": bool(out_tl_reached.value != 0),
    }

    return {
        "boosters": boosters,
        "best_iterations": [int(out_best_iters[i]) for i in range(k)],
        "member_train_priors": [float(out_train_priors[i]) for i in range(k)],
        "global_best_iteration": int(out_global_best.value),
        "completed_iterations": completed,
        "valid_metrics": valid_metrics,
        "oof_predictions": oof_buf,
        "stats": stats,
        "time_limit_reached": bool(out_tl_reached.value != 0),
    }


def train_fold_members(
    *,
    train_set: Dataset,
    base_params: Dict[str, Any],
    member_overrides: Sequence[Dict[str, Any]],
    member_fold_ids: Sequence[int],
    member_max_iterations: Sequence[int],
    member_early_stopping_rounds: Sequence[int],
    member_oof_groups: Sequence[int],
    num_oof_groups: int,
    fold_ids: np.ndarray,
    num_boost_round: int,
    early_stopping_rounds: int,
    num_classes: Optional[int] = None,
    member_feature_masks: Optional[np.ndarray] = None,
    return_oof: bool = True,
    nested_cat_ctr: Optional[Dict[str, Any]] = None,
    time_limit: Optional[float] = None,
) -> Dict[str, Any]:
    """Thin Python wrapper around native C++ ``FLC_EnsembleTrainFoldMembersEx2``.

    When ``nested_cat_ctr`` is provided (a dict with ``raw_data``, ``cat_cols``, and optional
    ``max_order``, ``max_pairs``, ``pair_selection``, ``priors``, ``inner_nfold``, ``n_perms``,
    ``seed``, ``device``, ``gpu_device_id``), each outer fold fits its own ``CatCTRPool`` strictly
    on that fold's ``K - 1`` training rows, transforms that fold's validation rows, and embeds the
    fitted pool into every returned fold Booster.
    """
    time_limit_sec = _validate_time_limit_sec(time_limit)
    train_set = train_set.construct()
    k = len(member_overrides)
    if k <= 0:
        raise ValueError("member_overrides must be non-empty")
    if (
        len(member_fold_ids) != k
        or len(member_max_iterations) != k
        or len(member_early_stopping_rounds) != k
        or len(member_oof_groups) != k
    ):
        raise ValueError("All per-member sequences must have the same length as member_overrides")
    if num_oof_groups < 1:
        raise ValueError(f"num_oof_groups must be >= 1, got {num_oof_groups}")
    num_data = train_set.num_data()
    fold_arr = _as_uint8_mult(fold_ids, name="fold_ids")
    if fold_arr.shape[0] != num_data:
        raise ValueError(f"fold_ids length ({fold_arr.shape[0]}) != train_set num_data ({num_data})")

    # Resolve num_classes from base_params (checking aliases and multi-output objectives)
    # so OOF buffer size always matches C++.
    cfg_num_class = 1
    explicit_num_class = False
    for alias in _ConfigAliases.get("num_class"):
        if alias in base_params and base_params[alias] is not None:
            cfg_num_class = max(1, int(base_params[alias]))
            explicit_num_class = True
            break
    if not explicit_num_class or cfg_num_class == 1:
        obj_raw = ""
        for obj_alias in _ConfigAliases.get("objective"):
            if obj_alias in base_params and base_params[obj_alias] is not None:
                obj_raw = str(base_params[obj_alias]).strip().lower()
                break
        if obj_raw in ("distributional", "dist", "ngboost", "lss"):
            fam_raw = "normal"
            for fam_alias in ("dist_family", "distribution", "dist_type"):
                if fam_alias in base_params and base_params[fam_alias] is not None:
                    fam_raw = str(base_params[fam_alias]).strip().lower()
                    break
            cfg_num_class = 3 if fam_raw in ("student_t", "studentt", "t") else 2
        elif obj_raw in ("rmse_with_uncertainty", "rmsewithuncertainty"):
            cfg_num_class = 2
        elif obj_raw in ("ordinal_cdf", "ordinal", "ordinal_regression"):
            thresholds = base_params.get("ordinal_thresholds")
            if isinstance(thresholds, str):
                thresholds = [s for s in thresholds.split(",") if s.strip()]
            if thresholds is None or len(thresholds) == 0:
                raise ValueError('objective="ordinal_cdf" needs explicit ordinal_thresholds here')
            cfg_num_class = len(thresholds)
        elif obj_raw in ("multi_quantile", "multiquantile"):
            for qa_alias in ("quantile_alpha", "quantile_alphas"):
                if qa_alias in base_params and base_params[qa_alias] is not None:
                    qa_val = base_params[qa_alias]
                    if isinstance(qa_val, str):
                        cfg_num_class = max(1, len([s for s in qa_val.split(",") if s.strip()]))
                    else:
                        cfg_num_class = max(1, len(qa_val))
                    break
    if num_classes is not None and int(num_classes) != cfg_num_class:
        raise ValueError(f"num_classes ({num_classes}) != base_params num_class ({cfg_num_class})")
    eff_num_classes = cfg_num_class

    raw_arr: Optional[np.ndarray] = None
    raw_ptr: Any = None
    raw_dtype = _C_API_DTYPE_FLOAT32
    raw_nrow = 0
    raw_ncol = 0
    raw_is_row_major = 1
    cat_arr: Optional[np.ndarray] = None
    cat_ptr: Any = None
    num_cat_cols = 0
    ctr_max_order = 2
    ctr_max_pairs = -1
    ctr_pair_selection_mode = 0
    ctr_priors_arr: Optional[np.ndarray] = None
    ctr_priors_ptr: Any = None
    ctr_num_priors = -1
    ctr_inner_nfold = 0
    ctr_n_perms = 1
    ctr_seed = 0
    ctr_use_cuda = 0
    ctr_gpu_device_id = 0
    nested_pandas_cat: Optional[List[List[Any]]] = None
    if nested_cat_ctr is not None:
        from .cat_ctr import _encode_dataframe_for_ctr, _resolve_ctr_device  # noqa: PLC0415

        if not isinstance(nested_cat_ctr, dict):
            raise ValueError("nested_cat_ctr must be a dict or None")
        allowed_keys = {
            "raw_data",
            "cat_cols",
            "max_order",
            "max_pairs",
            "pair_selection",
            "priors",
            "inner_nfold",
            "n_perms",
            "seed",
            "device",
            "gpu_device_id",
        }
        unknown = set(nested_cat_ctr.keys()) - allowed_keys
        if unknown:
            raise ValueError(f"Unknown nested_cat_ctr keys: {sorted(unknown)}")
        if "raw_data" not in nested_cat_ctr:
            raise ValueError("nested_cat_ctr requires 'raw_data'")
        raw_obj = nested_cat_ctr["raw_data"]
        is_df = PANDAS_INSTALLED and isinstance(raw_obj, pd_DataFrame)
        if is_df:
            if len(raw_obj) != num_data or raw_obj.shape[1] <= 0:
                raise ValueError(
                    f"nested_cat_ctr['raw_data'] shape {raw_obj.shape} must have {num_data} rows and > 0 cols"
                )
            # Align with parent Dataset's pandas_categorical if present; otherwise record DataFrame categories.
            ds_pcat = getattr(train_set, "pandas_categorical", None)
            pcat_pairs: Optional[List[Tuple[int, List[Any]]]] = None
            if ds_pcat is not None:
                df_cat_pos = [j for j in range(raw_obj.shape[1]) if str(raw_obj.iloc[:, j].dtype) == "category"]
                if len(df_cat_pos) == len(ds_pcat):
                    pcat_pairs = list(zip(df_cat_pos, ds_pcat, strict=True))
            raw_arr, detected_cats, recorded_cats = _encode_dataframe_for_ctr(raw_obj, pandas_categorical=pcat_pairs)
            raw_dtype = _C_API_DTYPE_FLOAT64
            nested_pandas_cat = [cats for _, cats in recorded_cats]
            col_pos = {col_name: idx for idx, col_name in enumerate(raw_obj.columns)}
            user_cats = nested_cat_ctr.get("cat_cols")
            if user_cats is None:
                cat_list = list(detected_cats)
            else:
                cat_list = []
                for c in user_cats:
                    if isinstance(c, str):
                        if c not in col_pos:
                            raise ValueError(f"Unknown categorical column name {c!r} in nested_cat_ctr['cat_cols']")
                        cat_list.append(col_pos[c])
                    else:
                        cat_list.append(
                            _require_int_in_range(c, "nested_cat_ctr['cat_cols'] element", 0, raw_obj.shape[1] - 1)
                        )
        else:
            if "cat_cols" not in nested_cat_ctr:
                raise ValueError("nested_cat_ctr requires 'cat_cols' when 'raw_data' is not a pandas DataFrame")
            raw_in = np.asarray(raw_obj)
            if raw_in.ndim != 2 or raw_in.shape[0] != num_data or raw_in.shape[1] <= 0:
                raise ValueError(
                    f"nested_cat_ctr['raw_data'] shape {raw_in.shape} must be 2-D with {num_data} rows and > 0 cols"
                )
            if raw_in.dtype == np.float32:
                raw_arr = np.ascontiguousarray(raw_in, dtype=np.float32)
                raw_dtype = _C_API_DTYPE_FLOAT32
            else:
                raw_arr = np.ascontiguousarray(raw_in, dtype=np.float64)
                raw_dtype = _C_API_DTYPE_FLOAT64
            cat_list = [
                _require_int_in_range(c, "nested_cat_ctr['cat_cols'] element", 0, raw_arr.shape[1] - 1)
                for c in nested_cat_ctr["cat_cols"]
            ]

        raw_ptr = ctypes.c_void_p(int(raw_arr.ctypes.data))
        raw_nrow = int(raw_arr.shape[0])
        raw_ncol = int(raw_arr.shape[1])
        if not cat_list:
            raise ValueError("nested_cat_ctr['cat_cols'] must be non-empty")
        cat_arr = np.ascontiguousarray(sorted(set(cat_list)), dtype=np.int32)
        cat_ptr = ctypes.c_void_p(int(cat_arr.ctypes.data))
        num_cat_cols = int(len(cat_arr))

        mo = nested_cat_ctr.get("max_order", 2)
        if isinstance(mo, str):
            if mo != "auto":
                raise ValueError(f"nested_cat_ctr['max_order'] must be 'auto', 0, 1, or 2, got {mo!r}")
            ctr_max_order = 0
        else:
            ctr_max_order = _require_int_in_range(mo, "nested_cat_ctr['max_order']", 0, 2)

        mp = nested_cat_ctr.get("max_pairs", "auto")
        if isinstance(mp, str):
            if mp != "auto":
                raise ValueError(f"nested_cat_ctr['max_pairs'] must be 'auto' or an int >= 0, got {mp!r}")
            ctr_max_pairs = -1
        else:
            ctr_max_pairs = _require_int_in_range(mp, "nested_cat_ctr['max_pairs']", 0, (1 << 31) - 1)

        ps = nested_cat_ctr.get("pair_selection", "supervised")
        if not isinstance(ps, str) or ps.strip().lower() not in ("supervised", "unsupervised"):
            raise ValueError(f"nested_cat_ctr['pair_selection'] must be 'supervised' or 'unsupervised', got {ps!r}")
        ctr_pair_selection_mode = 1 if ps.strip().lower() == "unsupervised" else 0

        pr = nested_cat_ctr.get("priors", "auto")
        if pr is None:
            ctr_num_priors = 0
        elif isinstance(pr, str):
            if pr != "auto":
                raise ValueError(f"nested_cat_ctr['priors'] must be 'auto', None, or positive floats, got {pr!r}")
            ctr_num_priors = -1
        else:
            ctr_priors_arr = np.ascontiguousarray([float(v) for v in pr], dtype=np.float64)
            if ctr_priors_arr.size == 0 or not np.all(np.isfinite(ctr_priors_arr)) or np.any(ctr_priors_arr <= 0.0):
                raise ValueError(f"nested_cat_ctr['priors'] must be positive finite floats, got {pr!r}")
            ctr_priors_ptr = ctypes.c_void_p(int(ctr_priors_arr.ctypes.data))
            ctr_num_priors = int(ctr_priors_arr.size)

        ctr_inner_nfold = _require_int_in_range(
            nested_cat_ctr.get("inner_nfold", 0), "nested_cat_ctr['inner_nfold']", 0, 255
        )
        if ctr_inner_nfold == 1:
            raise ValueError("nested_cat_ctr['inner_nfold'] must be 0 or in [2, 255], got 1")
        ctr_n_perms = _require_int_in_range(
            nested_cat_ctr.get("n_perms", 1), "nested_cat_ctr['n_perms']", 1, (1 << 31) - 1
        )
        ctr_seed = _require_int_in_range(nested_cat_ctr.get("seed", 0), "nested_cat_ctr['seed']", 0, (1 << 64) - 1)
        ctr_use_cuda, ctr_gpu_device_id = _resolve_ctr_device(
            nested_cat_ctr.get("device", "cpu"), nested_cat_ctr.get("gpu_device_id", 0)
        )

    base_str = _param_dict_to_str(base_params)
    ov_bytes = [_c_str(_param_dict_to_str(d)) for d in member_overrides]
    ov_arr = (ctypes.c_char_p * k)(*ov_bytes)
    fi_arr = (ctypes.c_int * k)(*[_require_int_in_range(v, "member_fold_ids", -1, 255) for v in member_fold_ids])
    mi_arr = (ctypes.c_int * k)(*[int(v) for v in member_max_iterations])
    es_arr = (ctypes.c_int * k)(*[int(v) for v in member_early_stopping_rounds])
    og_arr = (ctypes.c_int * k)(*[int(v) for v in member_oof_groups])

    fm_ptr: Any = None
    fm_arr: Optional[np.ndarray] = None
    mask_cols = 0
    if member_feature_masks is not None:
        fm_arr = np.ascontiguousarray(np.asarray(member_feature_masks) != 0, dtype=np.uint8)
        expected_cols = raw_ncol if nested_cat_ctr is not None else train_set.num_feature()
        if fm_arr.ndim != 2 or fm_arr.shape != (k, expected_cols):
            raise ValueError(f"member_feature_masks shape {fm_arr.shape} != ({k}, {expected_cols})")
        fm_ptr = fm_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        mask_cols = int(fm_arr.shape[1])

    out_handles = (ctypes.c_void_p * k)()
    out_best = (ctypes.c_int * k)()
    out_trees = ctypes.c_int64(0)
    out_ms = ctypes.c_double(0.0)
    out_tl_reached = ctypes.c_int(0)
    oof_buf: Optional[np.ndarray] = None
    oof_ptr: Any = None
    oof_capacity = 0
    if return_oof:
        shape: Tuple[int, ...] = (
            (num_data, num_oof_groups, eff_num_classes) if eff_num_classes > 1 else (num_data, num_oof_groups)
        )
        oof_buf = np.empty(shape, dtype=np.float64)
        oof_ptr = oof_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        oof_capacity = int(oof_buf.size)

    _safe_call(
        _FLC_ENSEMBLE_TRAIN_FOLD_MEMBERS_EX2(
            train_set._handle,
            _c_str(base_str),
            ctypes.c_int(k),
            ov_arr,
            fi_arr,
            mi_arr,
            es_arr,
            fm_ptr,
            ctypes.c_int(mask_cols),
            og_arr,
            ctypes.c_int(int(num_oof_groups)),
            fold_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int64(int(fold_arr.shape[0])),
            ctypes.c_int(int(num_boost_round)),
            ctypes.c_int(int(early_stopping_rounds)),
            ctypes.c_int(1 if return_oof else 0),
            raw_ptr,
            ctypes.c_int(raw_dtype),
            ctypes.c_int64(raw_nrow),
            ctypes.c_int32(raw_ncol),
            ctypes.c_int(raw_is_row_major),
            cat_ptr,
            ctypes.c_int32(num_cat_cols),
            ctypes.c_int(ctr_max_order),
            ctypes.c_int(ctr_max_pairs),
            ctypes.c_int(ctr_pair_selection_mode),
            ctr_priors_ptr,
            ctypes.c_int(ctr_num_priors),
            ctypes.c_int(ctr_inner_nfold),
            ctypes.c_int(ctr_n_perms),
            ctypes.c_uint64(ctr_seed),
            ctypes.c_int(ctr_use_cuda),
            ctypes.c_int(ctr_gpu_device_id),
            ctypes.c_double(time_limit_sec),
            out_handles,
            out_best,
            oof_ptr,
            ctypes.c_int64(oof_capacity),
            ctypes.byref(out_trees),
            ctypes.byref(out_ms),
            ctypes.byref(out_tl_reached),
        )
    )
    pandas_categorical = (
        nested_pandas_cat if nested_pandas_cat is not None else getattr(train_set, "pandas_categorical", None)
    )
    boosters: List[Booster] = []
    next_unowned = 0
    try:
        for idx in range(k):
            handle = ctypes.c_void_p(out_handles[idx])
            bst = Booster._from_handle(handle)
            next_unowned = idx + 1
            if pandas_categorical is not None:
                bst.pandas_categorical = deepcopy(pandas_categorical)
            if out_best[idx] > 0:
                bst.best_iteration = int(out_best[idx])
            boosters.append(bst)
    except Exception:
        for idx in range(next_unowned, k):
            if out_handles[idx]:
                _LIB.FLC_BoosterFree(ctypes.c_void_p(out_handles[idx]))
        raise
    return {
        "boosters": boosters,
        "best_iterations": [int(out_best[i]) for i in range(k)],
        "oof_predictions": oof_buf,
        "total_trees_trained": int(out_trees.value),
        "train_ms": float(out_ms.value),
        "time_limit_reached": bool(out_tl_reached.value != 0),
    }


def merge_boosters(
    boosters: Sequence[Booster],
    *,
    weights: Optional[Sequence[float]] = None,
    num_iterations: Optional[Sequence[int]] = None,
    use_best_iteration: bool = True,
    strided_members: bool = False,
    intercept: float = 0.0,
    class_intercepts: Optional[Union[Sequence[float], np.ndarray]] = None,
    forest_shares_as_margins: bool = False,
    softmax_output: bool = False,
) -> Booster:
    """Merge K single-output or multiclass boosters (GBDT, DART, RF/ERT) into one Booster.

    In margin_mean mode (``strided_members=False``), members with ``weight == 0.0`` are pruned
    (zero trees cloned), RF/``average_output`` members fold ``1 / n_iters`` automatically into
    their leaf weights, and ``intercept`` / ``class_intercepts`` are folded into iteration 0's
    leaf values.

    When ``num_iterations`` is omitted and ``use_best_iteration=True`` (the default), any member with
    ``best_iteration > 0`` is truncated to its ``best_iteration`` iterations so merged predictions
    match each early-stopped booster's default ``predict()`` output.

    Multiclass random forests predict normalized class shares, not a softmax, so by default they only merge with each
    other. ``forest_shares_as_margins=True`` adds their shares to the raw scores of the other members, and the merged
    model applies the softmax to the sum, also if all members are forests. Fit ``weights`` and ``class_intercepts``
    for that formula. It needs ``strided_members=False``.

    ``softmax_output=True`` accepts any mix of ``multiclass`` (softmax or forest ``class_share``) and
    ``multiclassova`` members with the same ``num_class``, adds their weighted raw scores plus ``class_intercepts``,
    and emits ``objective=multiclass`` (softmax) so predictions are normalized probabilities summing to 1. It needs
    ``strided_members=False`` and takes ``class_intercepts`` only.

    ``refit`` of merged random forests gives the same model as merging the refitted forests with the same weights and
    intercepts, if the forests have the same parameters (it uses those of the first one) and a stateless objective.
    Models with ``forest_shares_as_margins=True``, ``softmax_output=True``, or with non-forest members are refitted
    as boosted models, tree after tree.
    """
    k = len(boosters)
    if k == 0:
        raise ValueError("boosters must be non-empty")
    if strided_members and (intercept != 0.0 or class_intercepts is not None):
        raise ValueError("Non-zero intercept / class_intercepts is only supported when strided_members=False")
    if intercept != 0.0 and class_intercepts is not None:
        raise ValueError("Cannot specify both non-zero scalar intercept and class_intercepts")
    if forest_shares_as_margins and (strided_members or intercept != 0.0):
        raise ValueError("forest_shares_as_margins=True needs strided_members=False and takes class_intercepts only")
    if softmax_output and (strided_members or intercept != 0.0):
        raise ValueError("softmax_output=True needs strided_members=False and takes class_intercepts only")
    non_empty_cats = [b.pandas_categorical for b in boosters if b.pandas_categorical]
    merged_pandas_categorical: Optional[List[List[Any]]] = None
    if non_empty_cats:
        first_cats = non_empty_cats[0]
        if any(b.pandas_categorical != first_cats for b in boosters):
            raise ValueError("Cannot merge boosters with incompatible pandas_categorical metadata")
        merged_pandas_categorical = deepcopy(first_cats)
    elif any(b.pandas_categorical is not None for b in boosters):
        merged_pandas_categorical = []
    handles = (ctypes.c_void_p * k)(*[b._handle for b in boosters])
    if weights is None:
        w_vals = [1.0 / k] * k
    else:
        if len(weights) != k:
            raise ValueError(f"weights length ({len(weights)}) != len(boosters) ({k})")
        w_vals = [float(x) for x in weights]
    w_arr = (ctypes.c_double * k)(*w_vals)

    effective_niters = num_iterations
    if effective_niters is None and use_best_iteration:
        cand = [b.best_iteration if b.best_iteration > 0 else -1 for b in boosters]
        if any(n > 0 for n in cand):
            effective_niters = cand

    niters_ptr: Any = None
    if effective_niters is not None:
        if len(effective_niters) != k:
            raise ValueError(f"num_iterations length ({len(effective_niters)}) != len(boosters) ({k})")
        niters_arr = (ctypes.c_int * k)(*[int(x) for x in effective_niters])
        niters_ptr = niters_arr

    out_handle = ctypes.c_void_p()
    if softmax_output:
        cb_arr = np.asarray([] if class_intercepts is None else list(class_intercepts), dtype=np.float64)
        _safe_call(
            _LIB.FLC_EnsembleMergeBoostersWithClassInterceptsEx2(
                handles,
                ctypes.c_int(k),
                w_arr,
                niters_ptr,
                ctypes.c_int(0),
                cb_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int(int(cb_arr.size)),
                ctypes.c_int(int(forest_shares_as_margins)),
                ctypes.c_int(1),
                ctypes.byref(out_handle),
            )
        )
    elif class_intercepts is not None or forest_shares_as_margins:
        cb_arr = np.asarray([] if class_intercepts is None else list(class_intercepts), dtype=np.float64)
        _safe_call(
            _LIB.FLC_EnsembleMergeBoostersWithClassInterceptsEx(
                handles,
                ctypes.c_int(k),
                w_arr,
                niters_ptr,
                ctypes.c_int(0),
                cb_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int(int(cb_arr.size)),
                ctypes.c_int(int(forest_shares_as_margins)),
                ctypes.byref(out_handle),
            )
        )
    else:
        _safe_call(
            _LIB.FLC_EnsembleMergeBoostersWithIntercept(
                handles,
                ctypes.c_int(k),
                w_arr,
                niters_ptr,
                ctypes.c_int(1 if strided_members else 0),
                ctypes.c_double(float(intercept)),
                ctypes.byref(out_handle),
            )
        )
    merged = Booster._from_handle(out_handle)
    if merged_pandas_categorical is not None:
        merged.pandas_categorical = merged_pandas_categorical
    return merged


def _has_cuda_array_interface(obj: Any) -> bool:
    return obj is not None and hasattr(obj, "__cuda_array_interface__")


def _resolve_selector_cuda(device: Optional[str], *arrays: Any) -> bool:
    any_dev = any(_has_cuda_array_interface(a) for a in arrays)
    if device is None:
        return any_dev
    key = str(device).strip().lower()
    if key == "auto":
        return any_dev
    if key in ("cuda", "gpu"):
        return True
    if key == "cpu":
        if any_dev:
            raise ValueError(
                "Cannot run ensemble selector with device='cpu' on CUDA device arrays; "
                "pass device='cuda' or copy inputs to host memory first."
            )
        return False
    raise ValueError(f"Unknown device={device!r}; expected None, 'auto', 'cpu', or 'cuda'")


def _sync_cuda_producer_stream(obj: Any, cai: Dict[str, Any], name: str) -> None:
    """Honor the ``__cuda_array_interface__`` producer stream before default-stream kernels consume the buffer."""
    module = type(obj).__module__
    raw_stream = cai.get("stream")
    stream_id = 0
    if raw_stream is not None:
        stream_id = int(raw_stream)
        if stream_id == 0:
            raise ValueError(f"{name}: __cuda_array_interface__['stream'] must not be 0")
        if stream_id == 1:
            stream_id = 0  # legacy default stream already synchronizes with default-stream kernels
    elif module.startswith("torch"):
        import torch  # noqa: PLC0415

        stream_id = int(torch.cuda.current_stream(obj.device).cuda_stream)
    elif module.startswith("cupy"):
        import cupy  # noqa: PLC0415

        stream_id = int(cupy.cuda.get_current_stream().ptr)

    if stream_id == 0:
        return
    if module.startswith("torch"):
        import torch  # noqa: PLC0415

        torch.cuda.ExternalStream(stream_id).synchronize()
    elif module.startswith("cupy"):
        import cupy  # noqa: PLC0415

        cupy.cuda.ExternalStream(stream_id).synchronize()
    else:
        for lib_name in ("libcudart.so", "libcudart.so.13", "libcudart.so.12", "libcudart.so.11.0"):
            try:
                cudart = ctypes.CDLL(lib_name)
            except OSError:
                continue
            cudart.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
            cudart.cudaStreamSynchronize.restype = ctypes.c_int
            err = cudart.cudaStreamSynchronize(ctypes.c_void_p(stream_id))
            if err != 0:
                raise RuntimeError(f"{name}: cudaStreamSynchronize failed with CUDA error {err}")
            return
        raise RuntimeError(f"{name}: cannot synchronize producer CUDA stream {stream_id} (libcudart not found)")


def _extract_cuda_array(
    obj: Any,
    *,
    ndim: int,
    expected_dtype: np.dtype[Any],
    name: str,
    allow_2d_col: bool = False,
    writable: bool = False,
) -> Tuple[ctypes.c_void_p, Tuple[int, ...]]:
    cai = obj.__cuda_array_interface__
    if cai.get("mask") is not None:
        raise ValueError(f"{name}: masked CUDA arrays are not supported")
    if writable and bool(cai["data"][1]):
        raise ValueError(f"{name}: CUDA output buffer must be writable")
    shape = tuple(int(s) for s in cai["shape"])
    if allow_2d_col and ndim == 1 and len(shape) == 2 and shape[1] == 1:
        shape = (shape[0],)
    if len(shape) != ndim:
        raise ValueError(f"{name}: expected {ndim}-D CUDA array, got shape {shape}")
    dt = np.dtype(cai["typestr"])
    if dt != expected_dtype:
        raise ValueError(f"{name}: CUDA array must have dtype {expected_dtype}, got {dt}")
    strides = cai.get("strides")
    if strides is not None:
        elem_size = int(dt.itemsize)
        orig_shape = tuple(int(s) for s in cai["shape"])
        expected_strides: List[int] = []
        acc = elem_size
        for dim in reversed(orig_shape):
            expected_strides.append(acc)
            acc *= max(dim, 1)
        expected_strides.reverse()
        if any(int(st) != exp for st, exp, dim in zip(strides, expected_strides, orig_shape, strict=True) if dim > 1):
            raise ValueError(f"{name}: CUDA array must be C-contiguous")
    data_ptr = int(cai["data"][0])
    total_size = 1
    for dim in shape:
        total_size *= dim
    if total_size > 0 and data_ptr == 0:
        raise ValueError(f"{name}: CUDA array has null data pointer")
    _sync_cuda_producer_stream(obj, cai, name)
    return ctypes.c_void_p(data_ptr), shape


def _bind_float64_array(
    obj: Any,
    *,
    ndim: int,
    name: str,
    allow_ravel: bool = False,
) -> Tuple[Any, Tuple[int, ...], Optional[np.ndarray]]:
    if _has_cuda_array_interface(obj):
        ptr, shape = _extract_cuda_array(
            obj,
            ndim=ndim,
            expected_dtype=np.dtype(np.float64),
            name=name,
            allow_2d_col=allow_ravel,
        )
        return ctypes.cast(ptr, ctypes.POINTER(ctypes.c_double)), shape, None
    arr = np.ascontiguousarray(obj, dtype=np.float64)
    if allow_ravel and ndim == 1:
        arr = arr.ravel()
    if arr.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-D, got shape {arr.shape}")
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tuple(int(s) for s in arr.shape), arr


def _bind_fold_ids_uint8(fold_ids: Optional[Any], n_rows: int) -> Tuple[Any, Optional[np.ndarray]]:
    if fold_ids is None:
        return None, None
    if _has_cuda_array_interface(fold_ids):
        ptr, shape = _extract_cuda_array(
            fold_ids,
            ndim=1,
            expected_dtype=np.dtype(np.uint8),
            name="fold_ids",
            allow_2d_col=True,
        )
        if shape[0] != n_rows:
            raise ValueError(f"fold_ids length ({shape[0]}) != rows ({n_rows})")
        return ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint8)), None
    arr = _validate_fold_ids_uint8(fold_ids, n_rows)
    if arr.size == 0:
        return None, arr
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), arr


def select_multiclass_ensemble_weights_cv(
    X: Any,
    y: Any,
    *,
    simplex: bool = False,
    alphas: Sequence[float] = (0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0),
    fold_ids: Optional[Any] = None,
    fit_intercept: bool = True,
    sample_weight: Optional[Any] = None,
    max_iter: int = 200,
    tol: float = 1e-8,
    num_threads: int = 0,
    device: Optional[str] = None,
    gpu_device_id: int = -1,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Native OpenMP C++ / CUDA CV multinomial logistic ensemble selector on an ``(N, M, C)`` raw OOF logit tensor."""
    use_cuda = _resolve_selector_cuda(device, X, y, sample_weight, fold_ids)
    X_ptr, X_shape, _X_keep = _bind_float64_array(X, ndim=3, name="X")
    if X_shape[0] <= 0 or X_shape[1] <= 0 or X_shape[2] < 2:
        raise ValueError(f"X must be a 3-D array of shape (N, M, C>=2), got shape {X_shape}")
    n_rows, n_models, n_classes = X_shape
    y_ptr, y_shape, _y_keep = _bind_float64_array(y, ndim=1, name="y", allow_ravel=True)
    if y_shape[0] != n_rows:
        raise ValueError(f"y length ({y_shape[0]}) != X rows ({n_rows})")
    alpha_arr = np.ascontiguousarray(np.asarray(list(alphas), dtype=np.float64))
    if alpha_arr.size == 0:
        raise ValueError("alphas must be non-empty")

    sw_ptr: Any = None
    _sw_keep: Optional[np.ndarray] = None
    if sample_weight is not None:
        sw_ptr, sw_shape, _sw_keep = _bind_float64_array(sample_weight, ndim=1, name="sample_weight", allow_ravel=True)
        if sw_shape[0] != n_rows:
            raise ValueError(f"sample_weight length ({sw_shape[0]}) != X rows ({n_rows})")

    fid_ptr, _fid_keep = _bind_fold_ids_uint8(fold_ids, n_rows)

    out_w = np.empty(n_models, dtype=np.float64)
    out_cb = np.zeros(n_classes, dtype=np.float64)
    out_alpha = ctypes.c_double(0.0)
    out_cv_loss = ctypes.c_double(0.0)
    if use_cuda:
        _safe_call(
            _LIB.FLC_SelectMulticlassEnsembleWeightsCVCalibratedExCUDA(
                X_ptr,
                y_ptr,
                sw_ptr,
                fid_ptr,
                ctypes.c_int64(n_rows),
                ctypes.c_int(n_models),
                ctypes.c_int(n_classes),
                ctypes.c_int(1 if simplex else 0),
                alpha_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int(int(alpha_arr.size)),
                ctypes.c_int(1 if fit_intercept else 0),
                ctypes.c_int(0),
                ctypes.c_double(0.25),
                ctypes.c_double(4.0),
                ctypes.c_double(1e-4),
                ctypes.c_int(int(max_iter)),
                ctypes.c_double(float(tol)),
                ctypes.c_int(0),
                ctypes.c_double(-1.0),
                ctypes.c_int(int(gpu_device_id)),
                out_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out_cb.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(out_alpha),
                ctypes.byref(out_cv_loss),
                None,
                None,
                None,
            )
        )
    else:
        _safe_call(
            _LIB.FLC_SelectMulticlassEnsembleWeightsCV(
                X_ptr,
                y_ptr,
                sw_ptr,
                fid_ptr,
                ctypes.c_int64(n_rows),
                ctypes.c_int(n_models),
                ctypes.c_int(n_classes),
                ctypes.c_int(1 if simplex else 0),
                alpha_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int(int(alpha_arr.size)),
                ctypes.c_int(1 if fit_intercept else 0),
                ctypes.c_int(int(max_iter)),
                ctypes.c_double(float(tol)),
                ctypes.c_int(int(num_threads)),
                out_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out_cb.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(out_alpha),
                ctypes.byref(out_cv_loss),
            )
        )
    return out_w, out_cb, float(out_alpha.value), float(out_cv_loss.value)


def _validate_fold_ids_sequence(seq: Sequence[Any], n_rows: int) -> np.ndarray:
    if len(seq) != n_rows:
        raise ValueError(f"fold_ids length ({len(seq)}) != rows ({n_rows})")
    exact_ints: List[int] = []
    for elem in seq:
        if isinstance(elem, (bool, np.bool_)):
            raise ValueError("fold_ids must be finite integer fold labels, not bool")
        if isinstance(elem, (int, np.integer)):
            exact_ints.append(int(elem))
        elif isinstance(elem, (float, np.floating)):
            fv = float(elem)
            if not np.isfinite(fv) or fv != np.floor(fv):
                raise ValueError("fold_ids must contain finite integral values")
            max_exact = (
                float(1 << (np.finfo(type(elem)).nmant + 1)) if isinstance(elem, np.floating) else float(1 << 53)
            )
            if abs(fv) >= max_exact:
                raise ValueError(f"fold_ids floating value {fv!r} exceeds exact integer precision ({max_exact:g})")
            exact_ints.append(int(fv))
        else:
            raise ValueError(f"fold_ids must contain integer fold labels, got {type(elem).__name__}")
    if not exact_ints:
        return np.empty(0, dtype=np.uint8)
    if min(exact_ints) >= 0 and max(exact_ints) <= 255:
        return np.ascontiguousarray(exact_ints, dtype=np.uint8)
    uniq_vals = sorted(set(exact_ints))
    if len(uniq_vals) > 256:
        raise ValueError(f"fold_ids has {len(uniq_vals)} unique folds, exceeding uint8 limit of 256")
    val_to_u8 = {v: idx for idx, v in enumerate(uniq_vals)}
    return np.ascontiguousarray([val_to_u8[v] for v in exact_ints], dtype=np.uint8)


def _validate_fold_ids_uint8(fold_ids: Any, n_rows: int) -> np.ndarray:
    if isinstance(fold_ids, np.ma.MaskedArray):
        if np.ma.is_masked(fold_ids):
            raise ValueError("fold_ids must not contain masked values")
        fold_ids = np.asarray(fold_ids.data)

    # Validate non-ndarray sequences (e.g. Python lists/tuples) element-wise before NumPy dtype
    # promotion so mixed numeric/bool sequences cannot silently lose precision or bypass bool checks.
    if isinstance(fold_ids, (list, tuple)):
        return _validate_fold_ids_sequence(fold_ids, n_rows)

    fids_arr = np.asarray(fold_ids)
    if fids_arr.ndim == 2 and fids_arr.shape[1] == 1:
        fids_raw = fids_arr[:, 0]
    elif fids_arr.ndim == 1:
        fids_raw = fids_arr
    else:
        raise ValueError(f"fold_ids must be 1-D (or shape (n, 1)), got shape {fids_arr.shape}")
    if fids_raw.size != n_rows:
        raise ValueError(f"fold_ids length ({fids_raw.size}) != rows ({n_rows})")
    if fids_raw.dtype == np.dtype(object):
        return _validate_fold_ids_sequence(fids_raw.tolist(), n_rows)
    if np.issubdtype(fids_raw.dtype, np.bool_):
        raise ValueError("fold_ids must be finite integer fold labels, not bool")
    if np.issubdtype(fids_raw.dtype, np.floating):
        if not np.all(np.isfinite(fids_raw)) or not np.all(fids_raw == np.floor(fids_raw)):
            raise ValueError("fold_ids must contain finite integral values")
        max_exact = float(1 << (np.finfo(fids_raw.dtype).nmant + 1))
        if fids_raw.size > 0 and np.any(np.abs(fids_raw) >= max_exact):
            raise ValueError(
                f"fold_ids floating values exceed exact integer precision for {fids_raw.dtype} ({max_exact:g})"
            )
    elif not np.issubdtype(fids_raw.dtype, np.integer):
        raise ValueError(f"fold_ids must have an integer dtype, got {fids_raw.dtype}")

    if fids_raw.size == 0:
        return np.empty(0, dtype=np.uint8)
    if float(fids_raw.min()) >= 0.0 and float(fids_raw.max()) <= 255.0:
        return np.ascontiguousarray(fids_raw, dtype=np.uint8)
    uniq_f, inv_f = np.unique(fids_raw, return_inverse=True)
    if uniq_f.size > 256:
        raise ValueError(f"fold_ids has {uniq_f.size} unique folds, exceeding uint8 limit of 256")
    return np.ascontiguousarray(inv_f, dtype=np.uint8)


def fit_multiclass_temperature_cv(
    logits: Any,
    y: Any,
    *,
    sample_weight: Optional[Any] = None,
    fold_ids: Optional[Any] = None,
    min_temperature: float = 0.25,
    max_temperature: float = 4.0,
    min_rel_improve: float = 1e-4,
    max_iter: int = 50,
    tol: float = 1e-8,
    num_threads: int = 0,
    device: Optional[str] = None,
    gpu_device_id: int = -1,
) -> Dict[str, Any]:
    """Native OpenMP C++ / CUDA CV-gated multiclass temperature scaling over ``(N, C)`` logits.

    The temperature is applied only if it improves the log loss across the folds in ``fold_ids``. Without
    ``fold_ids`` the result is always ``1.0``.
    """
    use_cuda = _resolve_selector_cuda(device, logits, y, sample_weight, fold_ids)
    z_ptr, z_shape, _z_keep = _bind_float64_array(logits, ndim=2, name="logits")
    if z_shape[0] <= 0 or z_shape[1] < 2:
        raise ValueError(f"logits must be a 2-D array of shape (N>=1, C>=2), got shape {z_shape}")
    n_rows, n_classes = z_shape
    y_ptr, y_shape, _y_keep = _bind_float64_array(y, ndim=1, name="y", allow_ravel=True)
    if y_shape[0] != n_rows:
        raise ValueError(f"y length ({y_shape[0]}) != logits rows ({n_rows})")

    sw_ptr: Any = None
    _sw_keep: Optional[np.ndarray] = None
    if sample_weight is not None:
        sw_ptr, sw_shape, _sw_keep = _bind_float64_array(sample_weight, ndim=1, name="sample_weight", allow_ravel=True)
        if sw_shape[0] != n_rows:
            raise ValueError(f"sample_weight length ({sw_shape[0]}) != logits rows ({n_rows})")

    fid_ptr, _fid_keep = _bind_fold_ids_uint8(fold_ids, n_rows)

    out_temp = ctypes.c_double(1.0)
    out_raw_cv = ctypes.c_double(0.0)
    out_cal_cv = ctypes.c_double(0.0)
    out_applied = ctypes.c_int(0)
    if use_cuda:
        _safe_call(
            _LIB.FLC_FitMulticlassTemperatureCVCUDA(
                z_ptr,
                y_ptr,
                sw_ptr,
                fid_ptr,
                ctypes.c_int64(n_rows),
                ctypes.c_int(n_classes),
                ctypes.c_double(float(min_temperature)),
                ctypes.c_double(float(max_temperature)),
                ctypes.c_double(float(min_rel_improve)),
                ctypes.c_int(int(max_iter)),
                ctypes.c_double(float(tol)),
                ctypes.c_int(int(gpu_device_id)),
                ctypes.byref(out_temp),
                ctypes.byref(out_raw_cv),
                ctypes.byref(out_cal_cv),
                ctypes.byref(out_applied),
            )
        )
    else:
        _safe_call(
            _LIB.FLC_FitMulticlassTemperatureCV(
                z_ptr,
                y_ptr,
                sw_ptr,
                fid_ptr,
                ctypes.c_int64(n_rows),
                ctypes.c_int(n_classes),
                ctypes.c_double(float(min_temperature)),
                ctypes.c_double(float(max_temperature)),
                ctypes.c_double(float(min_rel_improve)),
                ctypes.c_int(int(max_iter)),
                ctypes.c_double(float(tol)),
                ctypes.c_int(int(num_threads)),
                ctypes.byref(out_temp),
                ctypes.byref(out_raw_cv),
                ctypes.byref(out_cal_cv),
                ctypes.byref(out_applied),
            )
        )
    return {
        "temperature": float(out_temp.value),
        "raw_cv_loss": float(out_raw_cv.value),
        "cal_cv_loss": float(out_cal_cv.value),
        "applied": bool(out_applied.value != 0),
    }


def _select_multiclass_weights_or_shares(
    X: Any,
    y: Any,
    *,
    sample_weight: Optional[Any] = None,
    fold_ids: Optional[Any] = None,
    simplex: bool = False,
    alphas: Sequence[float] = (0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0),
    fit_intercept: bool = True,
    calibrate_temperature: bool = True,
    min_temperature: float = 0.25,
    max_temperature: float = 4.0,
    min_rel_improve: float = 1e-4,
    max_iter: int = 200,
    tol: float = 1e-8,
    num_threads: int = 0,
    forest_shares: bool = False,
    min_rel_softmax_gain: float = -1.0,
    device: Optional[str] = None,
    gpu_device_id: int = -1,
) -> Tuple[np.ndarray, np.ndarray, float, float, float, bool, bool]:
    """Select weights as :func:`select_multiclass_ensemble_weights_cv_calibrated`, also for blended class shares.

    With ``forest_shares=True``, ``X`` holds the class shares of random forests, and the result describes the better of
    two formulas out of fold: the softmax, or the blended shares divided by their sum. The last value returned is
    ``True`` for the shares. The softmax must have a loss that is lower by ``min_rel_softmax_gain`` (relative; negative:
    the default of ``FLC_SelectMulticlassEnsembleWeightsCVCalibratedEx``).
    """
    use_cuda = _resolve_selector_cuda(device, X, y, sample_weight, fold_ids)
    X_ptr, X_shape, _X_keep = _bind_float64_array(X, ndim=3, name="X")
    if X_shape[0] <= 0 or X_shape[1] <= 0 or X_shape[2] < 2:
        raise ValueError(f"X must be a 3-D array of shape (N, M, C>=2), got shape {X_shape}")
    n_rows, n_models, n_classes = X_shape
    y_ptr, y_shape, _y_keep = _bind_float64_array(y, ndim=1, name="y", allow_ravel=True)
    if y_shape[0] != n_rows:
        raise ValueError(f"y length ({y_shape[0]}) != X rows ({n_rows})")
    alpha_arr = np.ascontiguousarray(np.asarray(list(alphas), dtype=np.float64))
    if alpha_arr.size == 0:
        raise ValueError("alphas must be non-empty")

    sw_ptr: Any = None
    _sw_keep: Optional[np.ndarray] = None
    if sample_weight is not None:
        sw_ptr, sw_shape, _sw_keep = _bind_float64_array(sample_weight, ndim=1, name="sample_weight", allow_ravel=True)
        if sw_shape[0] != n_rows:
            raise ValueError(f"sample_weight length ({sw_shape[0]}) != X rows ({n_rows})")

    fid_ptr, _fid_keep = _bind_fold_ids_uint8(fold_ids, n_rows)

    out_w = np.empty(n_models, dtype=np.float64)
    out_cb = np.zeros(n_classes, dtype=np.float64)
    out_alpha = ctypes.c_double(0.0)
    out_cv_loss = ctypes.c_double(0.0)
    out_temp = ctypes.c_double(1.0)
    out_temp_applied = ctypes.c_int(0)
    out_class_shares = ctypes.c_int(0)
    if use_cuda:
        _safe_call(
            _LIB.FLC_SelectMulticlassEnsembleWeightsCVCalibratedExCUDA(
                X_ptr,
                y_ptr,
                sw_ptr,
                fid_ptr,
                ctypes.c_int64(n_rows),
                ctypes.c_int(n_models),
                ctypes.c_int(n_classes),
                ctypes.c_int(1 if simplex else 0),
                alpha_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int(int(alpha_arr.size)),
                ctypes.c_int(1 if fit_intercept else 0),
                ctypes.c_int(1 if calibrate_temperature else 0),
                ctypes.c_double(float(min_temperature)),
                ctypes.c_double(float(max_temperature)),
                ctypes.c_double(float(min_rel_improve)),
                ctypes.c_int(int(max_iter)),
                ctypes.c_double(float(tol)),
                ctypes.c_int(int(forest_shares)),
                ctypes.c_double(float(min_rel_softmax_gain)),
                ctypes.c_int(int(gpu_device_id)),
                out_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out_cb.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(out_alpha),
                ctypes.byref(out_cv_loss),
                ctypes.byref(out_temp),
                ctypes.byref(out_temp_applied),
                ctypes.byref(out_class_shares),
            )
        )
    else:
        _safe_call(
            _LIB.FLC_SelectMulticlassEnsembleWeightsCVCalibratedEx(
                X_ptr,
                y_ptr,
                sw_ptr,
                fid_ptr,
                ctypes.c_int64(n_rows),
                ctypes.c_int(n_models),
                ctypes.c_int(n_classes),
                ctypes.c_int(1 if simplex else 0),
                alpha_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int(int(alpha_arr.size)),
                ctypes.c_int(1 if fit_intercept else 0),
                ctypes.c_int(1 if calibrate_temperature else 0),
                ctypes.c_double(float(min_temperature)),
                ctypes.c_double(float(max_temperature)),
                ctypes.c_double(float(min_rel_improve)),
                ctypes.c_int(int(max_iter)),
                ctypes.c_double(float(tol)),
                ctypes.c_int(int(num_threads)),
                ctypes.c_int(int(forest_shares)),
                ctypes.c_double(float(min_rel_softmax_gain)),
                out_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out_cb.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(out_alpha),
                ctypes.byref(out_cv_loss),
                ctypes.byref(out_temp),
                ctypes.byref(out_temp_applied),
                ctypes.byref(out_class_shares),
            )
        )
    return (
        out_w,
        out_cb,
        float(out_alpha.value),
        float(out_cv_loss.value),
        float(out_temp.value),
        bool(out_temp_applied.value != 0),
        bool(out_class_shares.value != 0),
    )


def select_multiclass_ensemble_weights_cv_calibrated(
    X: Any,
    y: Any,
    *,
    sample_weight: Optional[Any] = None,
    fold_ids: Optional[Any] = None,
    simplex: bool = False,
    alphas: Sequence[float] = (0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0),
    fit_intercept: bool = True,
    calibrate_temperature: bool = True,
    min_temperature: float = 0.25,
    max_temperature: float = 4.0,
    min_rel_improve: float = 1e-4,
    max_iter: int = 200,
    tol: float = 1e-8,
    num_threads: int = 0,
    device: Optional[str] = None,
    gpu_device_id: int = -1,
) -> Tuple[np.ndarray, np.ndarray, float, float, float, bool]:
    """Select multiclass ensemble weights with leak-free nested CV temperature calibration."""
    return _select_multiclass_weights_or_shares(
        X,
        y,
        sample_weight=sample_weight,
        fold_ids=fold_ids,
        simplex=simplex,
        alphas=alphas,
        fit_intercept=fit_intercept,
        calibrate_temperature=calibrate_temperature,
        min_temperature=min_temperature,
        max_temperature=max_temperature,
        min_rel_improve=min_rel_improve,
        max_iter=max_iter,
        tol=tol,
        num_threads=num_threads,
        device=device,
        gpu_device_id=gpu_device_id,
    )[:6]


def fit_non_negative_ridge(
    X: Any,
    y: Any,
    *,
    alpha: float = 1.0,
    fit_intercept: bool = True,
    simplex: bool = False,
    sample_weight: Optional[Any] = None,
    max_iter: int = 2000,
    tol: float = 1e-10,
    num_threads: int = 0,
    device: Optional[str] = None,
    gpu_device_id: int = -1,
) -> Tuple[np.ndarray, float]:
    """Fit Non-Negative Ridge Regression natively in C++ / CUDA on an ``(N, M)`` OOF matrix.

    Solves ``min_{w >= 0, b} (1/(2W)) sum_i w_i (X_i . w + b - y_i)^2 + (alpha/2) ||w||_2^2``
    with optional simplex constraint ``sum(w) == 1``.
    """
    use_cuda = _resolve_selector_cuda(device, X, y, sample_weight)
    X_ptr, X_shape, _X_keep = _bind_float64_array(X, ndim=2, name="X")
    if X_shape[0] <= 0 or X_shape[1] <= 0:
        raise ValueError(f"X must be a non-empty 2-D array, got shape {X_shape}")
    y_ptr, y_shape, _y_keep = _bind_float64_array(y, ndim=1, name="y", allow_ravel=True)
    if y_shape[0] != X_shape[0]:
        raise ValueError(f"y length ({y_shape[0]}) != X rows ({X_shape[0]})")
    sw_ptr: Any = None
    _sw_keep: Optional[np.ndarray] = None
    if sample_weight is not None:
        sw_ptr, sw_shape, _sw_keep = _bind_float64_array(sample_weight, ndim=1, name="sample_weight", allow_ravel=True)
        if sw_shape[0] != X_shape[0]:
            raise ValueError(f"sample_weight length ({sw_shape[0]}) != X rows ({X_shape[0]})")
    out_w = np.empty(X_shape[1], dtype=np.float64)
    out_b = ctypes.c_double(0.0)
    if use_cuda:
        _safe_call(
            _LIB.FLC_FitNonNegativeRidgeCUDA(
                X_ptr,
                y_ptr,
                sw_ptr,
                ctypes.c_int64(X_shape[0]),
                ctypes.c_int(X_shape[1]),
                ctypes.c_double(float(alpha)),
                ctypes.c_int(1 if fit_intercept else 0),
                ctypes.c_int(1 if simplex else 0),
                ctypes.c_int(int(max_iter)),
                ctypes.c_double(float(tol)),
                ctypes.c_int(int(gpu_device_id)),
                out_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(out_b),
            )
        )
    else:
        _safe_call(
            _LIB.FLC_FitNonNegativeRidge(
                X_ptr,
                y_ptr,
                sw_ptr,
                ctypes.c_int64(X_shape[0]),
                ctypes.c_int(X_shape[1]),
                ctypes.c_double(float(alpha)),
                ctypes.c_int(1 if fit_intercept else 0),
                ctypes.c_int(1 if simplex else 0),
                ctypes.c_int(int(max_iter)),
                ctypes.c_double(float(tol)),
                ctypes.c_int(int(num_threads)),
                out_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(out_b),
            )
        )
    return out_w, float(out_b.value)


def fit_non_negative_logistic(
    X: Any,
    y: Any,
    *,
    alpha: float = 1e-2,
    fit_intercept: bool = True,
    simplex: bool = False,
    sample_weight: Optional[Any] = None,
    max_iter: int = 500,
    tol: float = 1e-8,
    num_threads: int = 0,
    device: Optional[str] = None,
    gpu_device_id: int = -1,
) -> Tuple[np.ndarray, float]:
    """Fit Non-Negative L2 Logistic Regression natively in C++ / CUDA on raw-margin ``(N, M)`` OOF predictions."""
    use_cuda = _resolve_selector_cuda(device, X, y, sample_weight)
    X_ptr, X_shape, _X_keep = _bind_float64_array(X, ndim=2, name="X")
    if X_shape[0] <= 0 or X_shape[1] <= 0:
        raise ValueError(f"X must be a non-empty 2-D array, got shape {X_shape}")
    y_ptr, y_shape, _y_keep = _bind_float64_array(y, ndim=1, name="y", allow_ravel=True)
    if y_shape[0] != X_shape[0]:
        raise ValueError(f"y length ({y_shape[0]}) != X rows ({X_shape[0]})")
    sw_ptr: Any = None
    _sw_keep: Optional[np.ndarray] = None
    if sample_weight is not None:
        sw_ptr, sw_shape, _sw_keep = _bind_float64_array(sample_weight, ndim=1, name="sample_weight", allow_ravel=True)
        if sw_shape[0] != X_shape[0]:
            raise ValueError(f"sample_weight length ({sw_shape[0]}) != X rows ({X_shape[0]})")
    out_w = np.empty(X_shape[1], dtype=np.float64)
    out_b = ctypes.c_double(0.0)
    if use_cuda:
        _safe_call(
            _LIB.FLC_FitNonNegativeLogisticCUDA(
                X_ptr,
                y_ptr,
                sw_ptr,
                ctypes.c_int64(X_shape[0]),
                ctypes.c_int(X_shape[1]),
                ctypes.c_double(float(alpha)),
                ctypes.c_int(1 if fit_intercept else 0),
                ctypes.c_int(1 if simplex else 0),
                ctypes.c_int(int(max_iter)),
                ctypes.c_double(float(tol)),
                ctypes.c_int(int(gpu_device_id)),
                out_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(out_b),
            )
        )
    else:
        _safe_call(
            _LIB.FLC_FitNonNegativeLogistic(
                X_ptr,
                y_ptr,
                sw_ptr,
                ctypes.c_int64(X_shape[0]),
                ctypes.c_int(X_shape[1]),
                ctypes.c_double(float(alpha)),
                ctypes.c_int(1 if fit_intercept else 0),
                ctypes.c_int(1 if simplex else 0),
                ctypes.c_int(int(max_iter)),
                ctypes.c_double(float(tol)),
                ctypes.c_int(int(num_threads)),
                out_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(out_b),
            )
        )
    return out_w, float(out_b.value)


_CARUANA_METRIC_MAP = {
    "mse": 0,
    "l2": 0,
    "rmse": 0,
    "logloss": 1,
    "binary_logloss": 1,
    "roc_auc": 2,
    "auc": 2,
    "pr_auc": 3,
    "average_precision": 3,
}


def fit_caruana_greedy(
    X: Any,
    y: Any,
    *,
    metric: str = "mse",
    max_steps: int = 50,
    init_top_k: int = 0,
    sample_weight: Optional[Any] = None,
    num_threads: int = 0,
    device: Optional[str] = None,
    gpu_device_id: int = -1,
) -> Tuple[np.ndarray, float]:
    """Run Caruana et al. (2004) greedy forward ensemble selection with replacement natively in C++ / CUDA."""
    metric_key = metric.lower()
    if metric_key not in _CARUANA_METRIC_MAP:
        raise ValueError(f"Unsupported metric={metric!r}; expected one of {sorted(_CARUANA_METRIC_MAP)}")
    use_cuda = _resolve_selector_cuda(device, X, y, sample_weight)
    X_ptr, X_shape, _X_keep = _bind_float64_array(X, ndim=2, name="X")
    if X_shape[0] <= 0 or X_shape[1] <= 0:
        raise ValueError(f"X must be a non-empty 2-D array, got shape {X_shape}")
    y_ptr, y_shape, _y_keep = _bind_float64_array(y, ndim=1, name="y", allow_ravel=True)
    if y_shape[0] != X_shape[0]:
        raise ValueError(f"y length ({y_shape[0]}) != X rows ({X_shape[0]})")
    sw_ptr: Any = None
    _sw_keep: Optional[np.ndarray] = None
    if sample_weight is not None:
        sw_ptr, sw_shape, _sw_keep = _bind_float64_array(sample_weight, ndim=1, name="sample_weight", allow_ravel=True)
        if sw_shape[0] != X_shape[0]:
            raise ValueError(f"sample_weight length ({sw_shape[0]}) != X rows ({X_shape[0]})")
    out_w = np.empty(X_shape[1], dtype=np.float64)
    out_loss = ctypes.c_double(0.0)
    if use_cuda:
        _safe_call(
            _LIB.FLC_FitCaruanaGreedyCUDA(
                X_ptr,
                y_ptr,
                sw_ptr,
                ctypes.c_int64(X_shape[0]),
                ctypes.c_int(X_shape[1]),
                ctypes.c_int(_CARUANA_METRIC_MAP[metric_key]),
                ctypes.c_int(int(max_steps)),
                ctypes.c_int(int(init_top_k)),
                ctypes.c_int(int(gpu_device_id)),
                out_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(out_loss),
            )
        )
    else:
        _safe_call(
            _LIB.FLC_FitCaruanaGreedy(
                X_ptr,
                y_ptr,
                sw_ptr,
                ctypes.c_int64(X_shape[0]),
                ctypes.c_int(X_shape[1]),
                ctypes.c_int(_CARUANA_METRIC_MAP[metric_key]),
                ctypes.c_int(int(max_steps)),
                ctypes.c_int(int(init_top_k)),
                ctypes.c_int(int(num_threads)),
                out_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(out_loss),
            )
        )
    return out_w, float(out_loss.value)


_SOLVER_CV_MAP = {
    "nn_ridge": 0,
    "nn_ridge_simplex": 1,
    "nn_logistic": 2,
    "nn_logistic_simplex": 3,
}

_THRESHOLD_METRIC_MAP = {
    "f1": 0,
    "fbeta": 1,
    "f_beta": 1,
    "youden": 2,
    "youden_j": 2,
    "balanced_accuracy": 2,
    "mcc": 3,
}


def select_ensemble_weights_cv(
    X: Any,
    y: Any,
    *,
    method: str = "nn_logistic",
    eval_space: int = 2,
    alphas: Sequence[float] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
    fold_ids: Optional[Any] = None,
    fit_intercept: bool = True,
    sample_weight: Optional[Any] = None,
    max_iter: int = 500,
    tol: float = 1e-8,
    num_threads: int = 0,
    device: Optional[str] = None,
    gpu_device_id: int = -1,
) -> Tuple[np.ndarray, float, float, float]:
    """Native C++ / CUDA cross-validated alpha selection + refit (``FLC_SelectEnsembleWeightsCV[CUDA]``)."""
    if method not in _SOLVER_CV_MAP:
        raise ValueError(f"Unsupported CV selector method={method!r}; expected one of {sorted(_SOLVER_CV_MAP)}")
    use_cuda = _resolve_selector_cuda(device, X, y, sample_weight, fold_ids)
    X_ptr, X_shape, _X_keep = _bind_float64_array(X, ndim=2, name="X")
    if X_shape[0] <= 0 or X_shape[1] <= 0:
        raise ValueError(f"X must be a non-empty 2-D array, got shape {X_shape}")
    y_ptr, y_shape, _y_keep = _bind_float64_array(y, ndim=1, name="y", allow_ravel=True)
    if y_shape[0] != X_shape[0]:
        raise ValueError(f"y length ({y_shape[0]}) != X rows ({X_shape[0]})")
    sw_ptr: Any = None
    _sw_keep: Optional[np.ndarray] = None
    if sample_weight is not None:
        sw_ptr, sw_shape, _sw_keep = _bind_float64_array(sample_weight, ndim=1, name="sample_weight", allow_ravel=True)
        if sw_shape[0] != X_shape[0]:
            raise ValueError(f"sample_weight length ({sw_shape[0]}) != X rows ({X_shape[0]})")
    fid_ptr, _fid_keep = _bind_fold_ids_uint8(fold_ids, X_shape[0])
    alpha_arr = np.ascontiguousarray(np.asarray(list(alphas), dtype=np.float64))
    if alpha_arr.size == 0:
        raise ValueError("alphas must be non-empty")
    out_w = np.empty(X_shape[1], dtype=np.float64)
    out_b = ctypes.c_double(0.0)
    out_alpha = ctypes.c_double(float(alpha_arr[0]))
    out_cv = ctypes.c_double(0.0)
    if use_cuda:
        _safe_call(
            _LIB.FLC_SelectEnsembleWeightsCVCUDA(
                X_ptr,
                y_ptr,
                sw_ptr,
                fid_ptr,
                ctypes.c_int64(X_shape[0]),
                ctypes.c_int(X_shape[1]),
                ctypes.c_int(_SOLVER_CV_MAP[method]),
                ctypes.c_int(int(eval_space)),
                alpha_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int(alpha_arr.size),
                ctypes.c_int(1 if fit_intercept else 0),
                ctypes.c_int(int(max_iter)),
                ctypes.c_double(float(tol)),
                ctypes.c_int(int(gpu_device_id)),
                out_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(out_b),
                ctypes.byref(out_alpha),
                ctypes.byref(out_cv),
            )
        )
    else:
        _safe_call(
            _LIB.FLC_SelectEnsembleWeightsCV(
                X_ptr,
                y_ptr,
                sw_ptr,
                fid_ptr,
                ctypes.c_int64(X_shape[0]),
                ctypes.c_int(X_shape[1]),
                ctypes.c_int(_SOLVER_CV_MAP[method]),
                ctypes.c_int(int(eval_space)),
                alpha_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int(alpha_arr.size),
                ctypes.c_int(1 if fit_intercept else 0),
                ctypes.c_int(int(max_iter)),
                ctypes.c_double(float(tol)),
                ctypes.c_int(int(num_threads)),
                out_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(out_b),
                ctypes.byref(out_alpha),
                ctypes.byref(out_cv),
            )
        )
    return out_w, float(out_b.value), float(out_alpha.value), float(out_cv.value)


_SELECT_MERGE_METHOD_MAP = {
    "best": 0,
    "mean": 1,
    "prob_mean": 2,
    "top_k": 3,
    "caruana": 4,
    "caruana_auc": 5,
    "caruana_pr_auc": 6,
    "nn_ridge": 7,
    "nn_ridge_simplex": 8,
    "nn_logistic": 9,
    "nn_logistic_simplex": 10,
    "caruana_pr_auc_calibrated": 11,
    "caruana_auc_calibrated": 12,
    "pr_auc_blend": 13,
    "auc_blend": 14,
    "roc_auc_optimal": 15,
    "rank_mean": 16,
}

_PEARSON_METHOD_MAP = {"pearson_best": 0, "pearson_top_k": 1, "pearson_blend": 2}

_SELECT_MERGE_PRED_SPACE_MAP = {
    0: "raw",
    1: "prob",
    2: "rank",
}


def rank_normalize_cols(X: Any, *, num_threads: int = 0) -> np.ndarray:
    """Exact tie-averaged column-wise rank normalization to ``[0, 1]`` via native OpenMP C++.

    Constant columns (``n_rows >= 2``) receive ``0.5``; single-row inputs (``n_rows == 1``) receive
    ``0.0``; NaN entries are placed after all non-NaN entries in original row order without
    tie-grouping (matching NumPy mergesort and ``FLC_EnsembleAggregatePredictions``).
    """
    X_arr = np.ascontiguousarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(f"rank_normalize_cols expects a 2-D matrix, got shape {X_arr.shape}")
    n_rows, n_cols = X_arr.shape
    out = np.empty((n_rows, n_cols), dtype=np.float64)
    if n_rows == 0 or n_cols == 0:
        return out
    _safe_call(
        _LIB.FLC_RankNormalizeCols(
            X_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int64(n_rows),
            ctypes.c_int(n_cols),
            ctypes.c_int(int(num_threads)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    )
    return out


_EVAL_OOF_TASK_MAP = {
    "regression": 0,
    "binary": 1,
    "multiclass": 2,
}

_EVAL_OOF_METRIC_MAP = {
    "rmse": 0,
    "binary_logloss": 1,
    "logloss": 1,
    "roc_auc": 2,
    "neg_roc_auc": 2,
    "pr_auc": 3,
    "neg_pr_auc": 3,
    "multiclass_logloss": 4,
    "multi_logloss": 4,
    "cross_entropy": 5,
    "class_share_logloss": 6,
}


def eval_oof_loss(
    preds: Any,
    y: Any,
    *,
    task: str = "binary",
    space: str = "raw",
    metric: Optional[str] = None,
    sample_weight: Optional[Any] = None,
) -> float:
    """Evaluate an OOF prediction vector/matrix loss natively in C++ via ``FLC_EnsembleEvalOOFLoss``.

    ``metric="cross_entropy"`` is the binary log loss against soft labels in ``[0, 1]``; every other
    binary metric treats a label ``> 0`` as positive. ``metric="class_share_logloss"`` is the multiclass log loss of the
    raw outputs of random forests, which are clipped at 0 and divided by their sum instead of using a softmax.
    """
    if task not in _EVAL_OOF_TASK_MAP:
        raise ValueError(f"task must be 'regression', 'binary', or 'multiclass', got {task!r}")
    if space not in ("raw", "prob"):
        raise ValueError(f"space must be 'raw' or 'prob', got {space!r}")
    if space == "prob" and task != "binary":
        raise ValueError(f"space='prob' is only supported for task='binary', got task={task!r}")
    task_kind = _EVAL_OOF_TASK_MAP[task]
    is_prob = 1 if space == "prob" else 0
    if metric is None:
        metric_kind = 0 if task == "regression" else (4 if task == "multiclass" else 1)
    else:
        key = str(metric).strip().lower()
        if key not in _EVAL_OOF_METRIC_MAP:
            raise ValueError(f"Unknown metric={metric!r}; expected one of {sorted(_EVAL_OOF_METRIC_MAP)}")
        metric_kind = _EVAL_OOF_METRIC_MAP[key]

    y_arr = np.ascontiguousarray(y, dtype=np.float64).ravel()
    n_rows = int(y_arr.shape[0])
    if task == "multiclass":
        p_arr = np.ascontiguousarray(preds, dtype=np.float64)
        if p_arr.ndim != 2 or p_arr.shape[0] != n_rows or p_arr.shape[1] < 2:
            raise ValueError(f"multiclass preds must have shape ({n_rows}, K >= 2), got {p_arr.shape}")
        num_classes = int(p_arr.shape[1])
    else:
        p_arr = np.ascontiguousarray(preds, dtype=np.float64).ravel()
        if p_arr.shape[0] != n_rows:
            raise ValueError(f"preds length ({p_arr.shape[0]}) != y length ({n_rows})")
        num_classes = 1

    sw_ptr: Any = ctypes.c_void_p(0)
    sw_arr: Optional[np.ndarray] = None
    if sample_weight is not None:
        sw_arr = np.ascontiguousarray(sample_weight, dtype=np.float64).ravel()
        if sw_arr.shape[0] != n_rows:
            raise ValueError(f"sample_weight length ({sw_arr.shape[0]}) != n_rows ({n_rows})")
        if not np.all(np.isfinite(sw_arr)) or np.any(sw_arr < 0.0) or not (float(np.sum(sw_arr)) > 0.0):
            raise ValueError("sample_weight must be finite, non-negative, and have positive sum")
        sw_ptr = sw_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    out_loss = ctypes.c_double(0.0)
    _safe_call(
        _LIB.FLC_EnsembleEvalOOFLoss(
            p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            y_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            sw_ptr,
            ctypes.c_int64(n_rows),
            ctypes.c_int(num_classes),
            ctypes.c_int(task_kind),
            ctypes.c_int(is_prob),
            ctypes.c_int(metric_kind),
            ctypes.byref(out_loss),
        )
    )
    return float(out_loss.value)


def interleave_by_archetype(
    archetype_ids: Sequence[int],
    is_deferred: Optional[Sequence[bool]] = None,
) -> List[int]:
    """Round-robin interleave item positions by archetype ID, placing deferred items last (native C++)."""
    raw_ids = list(archetype_ids)
    n_items = len(raw_ids)
    if n_items == 0:
        if is_deferred is not None and len(is_deferred) != 0:
            raise ValueError(f"is_deferred length ({len(is_deferred)}) != archetype_ids length (0)")
        return []
    # Validate integer types and losslessly relabel wide (>32-bit) IDs before narrowing to int32.
    needs_remap = False
    for v in raw_ids:
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
            raise ValueError(f"archetype_ids must contain integers, got {type(v).__name__}")
        iv = int(v)
        if iv < -2147483648 or iv > 2147483647:
            needs_remap = True
    if needs_remap:
        remap: Dict[int, int] = {}
        compact: List[int] = []
        for v in raw_ids:
            iv = int(v)
            cid = remap.get(iv)
            if cid is None:
                cid = len(remap)
                remap[iv] = cid
            compact.append(cid)
        arch_arr = np.ascontiguousarray(np.asarray(compact, dtype=np.int32))
    else:
        arch_arr = np.ascontiguousarray(np.asarray([int(v) for v in raw_ids], dtype=np.int32))
    def_ptr: Any = ctypes.c_void_p(0)
    def_arr: Optional[np.ndarray] = None
    if is_deferred is not None:
        def_arr = np.ascontiguousarray(np.asarray(is_deferred, dtype=np.uint8).ravel())
        if def_arr.size != n_items:
            raise ValueError(f"is_deferred length ({def_arr.size}) != archetype_ids length ({n_items})")
        def_ptr = def_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    out_order = np.empty(n_items, dtype=np.int32)
    _safe_call(
        _LIB.FLC_EnsembleInterleaveByArchetype(
            arch_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            def_ptr,
            ctypes.c_int(n_items),
            out_order.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
    )
    return [int(v) for v in out_order]


def select_and_merge_ensemble(
    oof_raw: Any,
    y: Any,
    *,
    task: str = "binary",
    method: str = "nn_logistic",
    sigmoid: float = 1.0,
    fold_ids: Optional[Any] = None,
    alphas: Optional[Sequence[float]] = None,
    top_k: int = 5,
    caruana_steps: int = 50,
    fit_intercept: bool = True,
    sample_weight: Optional[Any] = None,
    threshold_metric: Optional[str] = None,
    threshold_beta: float = 1.0,
    member_boosters: Optional[Sequence[Booster]] = None,
    member_family_ids: Optional[Sequence[int]] = None,
    use_best_iteration: bool = True,
    merge: bool = True,
    num_threads: int = 0,
    soft_labels: bool = False,
    regression_guard: bool = True,
    allow_non_finite: bool = False,
    device: Optional[str] = None,
    gpu_device_id: int = -1,
) -> Dict[str, Any]:
    """Single-launch native C++ / CUDA meta-selection, threshold optimization, and pruned Booster compilation.

    With ``soft_labels=True`` (``task="binary"`` only) ``y`` holds probabilities in ``[0, 1]``.
    ``regression_guard=True`` drops regression candidates whose positive-weight OOF predictions leave
    ``[y_min - 1.5 * span, y_max + 1.5 * span]`` (or are non-finite) whenever at least one safe candidate remains
    (skipped for ``"mean"``). ``allow_non_finite=True`` permits non-finite OOF predictions for methods that can
    handle them (``mean``, ``prob_mean``, ``rank_mean``, ``best``, ``top_k``, and binary ``nn_ridge`` /
    ``nn_ridge_simplex`` with infinite margins).

    The regression methods ``"pearson_best"``, ``"pearson_top_k"`` and ``"pearson_blend"`` maximize the weighted Pearson
    correlation (see :func:`falcata.select_ensemble_weights`). Their ``oof_metric`` is a correlation, so higher is
    better, and the result also holds ``correlation``, ``heldout_correlation`` and ``model_correlations``.
    """
    if soft_labels and method in _PEARSON_METHOD_MAP:
        raise ValueError(f"method={method!r} is for regression and does not support soft labels")
    if soft_labels and task != "binary":
        raise ValueError(f"soft_labels=True requires task='binary', got {task!r}")
    if task not in ("binary", "regression"):
        raise ValueError(f"task must be 'binary' or 'regression', got {task!r}")
    if method not in _SELECT_MERGE_METHOD_MAP and method not in _PEARSON_METHOD_MAP:
        raise ValueError(f"Unknown selector method={method!r}")
    if method in _PEARSON_METHOD_MAP and task != "regression":
        raise ValueError(f"method={method!r} is only valid for regression")
    use_cuda = _resolve_selector_cuda(device, oof_raw, y, sample_weight, fold_ids)
    X_ptr, X_shape, _X_keep = _bind_float64_array(oof_raw, ndim=2, name="oof_raw")
    y_ptr, y_shape, _y_keep = _bind_float64_array(y, ndim=1, name="y", allow_ravel=True)
    if X_shape[0] != y_shape[0] or X_shape[1] <= 0:
        raise ValueError(f"oof_raw shape {X_shape} incompatible with y shape {y_shape}")

    sw_ptr: Any = None
    _sw_keep: Optional[np.ndarray] = None
    if sample_weight is not None:
        sw_ptr, sw_shape, _sw_keep = _bind_float64_array(sample_weight, ndim=1, name="sample_weight", allow_ravel=True)
        if sw_shape[0] != y_shape[0]:
            raise ValueError(f"sample_weight length ({sw_shape[0]}) != n_rows ({y_shape[0]})")

    fid_ptr, _fid_keep = _bind_fold_ids_uint8(fold_ids, y_shape[0])

    alpha_ptr: Any = None
    alpha_arr: Optional[np.ndarray] = None
    num_alphas = 0
    if alphas is not None:
        alpha_arr = np.ascontiguousarray(np.asarray(list(alphas), dtype=np.float64))
        if alpha_arr.size == 0:
            raise ValueError("alphas must be non-empty")
        alpha_ptr = alpha_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        num_alphas = int(alpha_arr.size)

    thr_code = -1
    out_thr_stats: Optional[np.ndarray] = None
    thr_ptr: Any = None
    if threshold_metric is not None and task == "binary" and method != "rank_mean":
        key = str(threshold_metric).strip().lower()
        if key not in _THRESHOLD_METRIC_MAP:
            raise ValueError(f"Unknown threshold metric={threshold_metric!r}; expected {sorted(_THRESHOLD_METRIC_MAP)}")
        thr_code = _THRESHOLD_METRIC_MAP[key]
        out_thr_stats = np.zeros(4, dtype=np.float64)
        thr_ptr = out_thr_stats.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    handles_ptr: Any = None
    fids_mem_ptr: Any = None
    niters_ptr: Any = None
    num_members = 0
    out_booster_handle = ctypes.c_void_p(0)
    out_booster_ptr: Any = None
    if member_boosters is not None and len(member_boosters) > 0:
        if member_family_ids is None or len(member_family_ids) != len(member_boosters):
            raise ValueError("member_family_ids must have the same length as member_boosters")
        num_members = len(member_boosters)
        handles_arr = (ctypes.c_void_p * num_members)(*[b._handle for b in member_boosters])
        fids_mem_arr = (ctypes.c_int * num_members)(*[int(f) for f in member_family_ids])
        handles_ptr = handles_arr
        fids_mem_ptr = fids_mem_arr
        if use_best_iteration and merge:
            niters = [b.best_iteration if b.best_iteration > 0 else -1 for b in member_boosters]
            if any(n > 0 for n in niters):
                niters_arr = (ctypes.c_int * num_members)(*niters)
                niters_ptr = niters_arr
        if merge:
            out_booster_ptr = ctypes.byref(out_booster_handle)

    out_w = np.empty(X_shape[1], dtype=np.float64)
    out_r = np.empty(X_shape[1], dtype=np.float64)
    out_b = ctypes.c_double(0.0)
    out_train, out_heldout = ctypes.c_double(float("nan")), ctypes.c_double(float("nan"))
    out_alpha = ctypes.c_double(float("nan"))
    out_loss = ctypes.c_double(0.0)
    out_space = ctypes.c_int(0)

    top_k_int = int(top_k)
    top_k_c = min(top_k_int, int(X_shape[1])) if top_k_int > 0 else 0
    if method in _PEARSON_METHOD_MAP:
        if use_cuda:
            _safe_call(
                _LIB.FLC_EnsembleSelectPearsonCUDA(
                    X_ptr,
                    y_ptr,
                    sw_ptr,
                    fid_ptr,
                    ctypes.c_int64(X_shape[0]),
                    ctypes.c_int(X_shape[1]),
                    ctypes.c_int(_PEARSON_METHOD_MAP[method]),
                    ctypes.c_int(top_k_c),
                    alpha_ptr,
                    ctypes.c_int(num_alphas),
                    ctypes.c_int(1 if fit_intercept else 0),
                    handles_ptr,
                    fids_mem_ptr,
                    niters_ptr,
                    ctypes.c_int(num_members),
                    ctypes.c_int(int(gpu_device_id)),
                    out_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ctypes.byref(out_b),
                    ctypes.byref(out_alpha) if method == "pearson_blend" else None,
                    ctypes.byref(out_train),
                    ctypes.byref(out_heldout),
                    out_r.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    out_booster_ptr,
                )
            )
        else:
            _safe_call(
                _LIB.FLC_EnsembleSelectPearson(
                    X_ptr,
                    y_ptr,
                    sw_ptr,
                    fid_ptr,
                    ctypes.c_int64(X_shape[0]),
                    ctypes.c_int(X_shape[1]),
                    ctypes.c_int(_PEARSON_METHOD_MAP[method]),
                    ctypes.c_int(top_k_c),
                    alpha_ptr,
                    ctypes.c_int(num_alphas),
                    ctypes.c_int(1 if fit_intercept else 0),
                    handles_ptr,
                    fids_mem_ptr,
                    niters_ptr,
                    ctypes.c_int(num_members),
                    ctypes.c_int(int(num_threads)),
                    out_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ctypes.byref(out_b),
                    ctypes.byref(out_alpha) if method == "pearson_blend" else None,
                    ctypes.byref(out_train),
                    ctypes.byref(out_heldout),
                    out_r.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    out_booster_ptr,
                )
            )
        out_loss = out_train if fid_ptr is None else out_heldout
    else:
        if use_cuda:
            _safe_call(
                _LIB.FLC_EnsembleSelectAndMergeCUDA(
                    X_ptr,
                    y_ptr,
                    sw_ptr,
                    fid_ptr,
                    ctypes.c_int64(X_shape[0]),
                    ctypes.c_int(X_shape[1]),
                    ctypes.c_int(1 if task == "binary" else 0),
                    ctypes.c_double(float(sigmoid)),
                    ctypes.c_int(_SELECT_MERGE_METHOD_MAP[method]),
                    alpha_ptr,
                    ctypes.c_int(num_alphas),
                    ctypes.c_int(top_k_c),
                    ctypes.c_int(int(caruana_steps)),
                    ctypes.c_int(1 if fit_intercept else 0),
                    ctypes.c_int(thr_code),
                    ctypes.c_double(float(threshold_beta)),
                    handles_ptr,
                    fids_mem_ptr,
                    niters_ptr,
                    ctypes.c_int(num_members),
                    ctypes.c_int(1 if soft_labels else 0),
                    ctypes.c_int(1 if regression_guard else 0),
                    ctypes.c_int(1 if allow_non_finite else 0),
                    ctypes.c_int(int(gpu_device_id)),
                    out_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ctypes.byref(out_b),
                    ctypes.byref(out_alpha),
                    ctypes.byref(out_loss),
                    ctypes.byref(out_space),
                    thr_ptr,
                    out_booster_ptr,
                )
            )
        else:
            _safe_call(
                _LIB.FLC_EnsembleSelectAndMergeEx2(
                    X_ptr,
                    y_ptr,
                    sw_ptr,
                    fid_ptr,
                    ctypes.c_int64(X_shape[0]),
                    ctypes.c_int(X_shape[1]),
                    ctypes.c_int(1 if task == "binary" else 0),
                    ctypes.c_double(float(sigmoid)),
                    ctypes.c_int(_SELECT_MERGE_METHOD_MAP[method]),
                    alpha_ptr,
                    ctypes.c_int(num_alphas),
                    ctypes.c_int(top_k_c),
                    ctypes.c_int(int(caruana_steps)),
                    ctypes.c_int(1 if fit_intercept else 0),
                    ctypes.c_int(thr_code),
                    ctypes.c_double(float(threshold_beta)),
                    handles_ptr,
                    fids_mem_ptr,
                    niters_ptr,
                    ctypes.c_int(num_members),
                    ctypes.c_int(int(num_threads)),
                    ctypes.c_int(1 if soft_labels else 0),
                    ctypes.c_int(1 if regression_guard else 0),
                    ctypes.c_int(1 if allow_non_finite else 0),
                    out_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ctypes.byref(out_b),
                    ctypes.byref(out_alpha),
                    ctypes.byref(out_loss),
                    ctypes.byref(out_space),
                    thr_ptr,
                    out_booster_ptr,
                )
            )

    merged_bst: Optional[Booster] = None
    if out_booster_handle.value:
        merged_bst = Booster._from_handle(out_booster_handle)
        if member_boosters is not None:
            for b in member_boosters:
                if b.pandas_categorical is not None:
                    merged_bst.pandas_categorical = deepcopy(b.pandas_categorical)
                    break

    thr_dict: Optional[Dict[str, float]] = None
    if out_thr_stats is not None:
        thr_dict = {
            "threshold": float(out_thr_stats[0]),
            "score": float(out_thr_stats[1]),
            "precision": float(out_thr_stats[2]),
            "recall": float(out_thr_stats[3]),
        }

    alpha_val: Optional[float] = None if np.isnan(out_alpha.value) else float(out_alpha.value)
    result = {
        "weights": out_w,
        "intercept": float(out_b.value),
        "alpha": alpha_val,
        "oof_metric": float(out_loss.value),
        "prediction_space": _SELECT_MERGE_PRED_SPACE_MAP.get(int(out_space.value), "raw"),
        "threshold_stats": thr_dict,
        "merged_booster": merged_bst,
    }
    if method in _PEARSON_METHOD_MAP:
        result.update(correlation=out_train.value, heldout_correlation=out_heldout.value, model_correlations=out_r)
    return result


@dataclass
class GroupBlendResult:
    """Result returned by :func:`fit_group_balanced_blend`."""

    weights: np.ndarray
    """One weight per candidate column. ``oof_raw @ weights + intercept`` is the blend."""
    intercept: float
    oof_prediction: Optional[Any]
    """Blend of each row (host array, user-supplied device array, or None if ``return_oof_prediction=False``)."""
    oof_metric: Optional[float]
    """Weighted RMSE of ``oof_prediction``, or None without ``y``."""


def fit_group_balanced_blend(
    oof_raw: Any,
    groups: Mapping[Any, Sequence[Any]],
    *,
    candidate_ids: Optional[Sequence[Any]] = None,
    exclude: Sequence[Any] = (),
    standardize_members: bool = False,
    standardize_groups: bool = False,
    group_weights: Optional[Mapping[Any, float]] = None,
    member_weights: Optional[Mapping[Any, float]] = None,
    y: Optional[Any] = None,
    fold_ids: Optional[Any] = None,
    sample_weight: Optional[Any] = None,
    num_threads: int = 0,
    device: Optional[str] = None,
    gpu_device_id: int = -1,
    out_oof_pred: Optional[Any] = None,
    return_oof_prediction: bool = True,
) -> GroupBlendResult:
    """Average regression candidates within groups, then average the groups (``FLC_EnsembleFitGroupBalancedBlend[CUDA]``).

    This is a fixed rule: the target never affects the weights. Every group has the same mass, however many
    members it has, and the members of a group share it equally. With both switches off this is a plain mean of
    group means. The switches set where predictions are standardized to ``(x - mean) / std``: each member before the
    average within its group, and each group mean before the average over groups. A standardized blend is in units
    of standard deviations, not in units of the target.

    Pass ``weights`` and ``intercept`` to :func:`merge_boosters` as they are. The weights of a standardized blend do
    not sum to 1 and must not be normalized again. The merge combines raw scores, so it matches the blend only for
    objectives whose prediction is the raw score, such as ``regression``, ``huber`` or ``quantile``, and not for
    log-link objectives such as ``poisson``.

    When ``oof_raw`` (or any array argument) exposes ``__cuda_array_interface__``, or ``device="cuda"`` is passed,
    the fit runs on CUDA without copying ``oof_raw`` to host. Passing ``return_oof_prediction=False`` or a
    pre-allocated device array via ``out_oof_pred`` avoids any row-sized device-to-host copy as well.

    Parameters
    ----------
    oof_raw : array-like or CUDA array of shape (n_rows, n_candidates)
        Predictions of each candidate, as returned by ``Booster.predict(X)``. For a merge, do not use
        ``raw_score=True`` with random forests: it returns the sum over trees, not the average.
    groups : dict
        Maps each group to the list of its candidate IDs. Every candidate must be in exactly one group or in
        ``exclude``, and no group may be empty.
    candidate_ids : sequence, optional
        ID of each column. Defaults to the column names of a DataFrame, else to ``0 .. n_candidates - 1``.
    exclude : sequence
        Candidate IDs to leave out on purpose. They get weight 0.
    standardize_members : bool, default=False
        Standardize each member before averaging within its group.
    standardize_groups : bool, default=False
        Standardize each group mean before averaging over groups.
    group_weights, member_weights : dict, optional
        Non-negative relative mass of each group, and of each candidate within its group. Entries that are not
        given are 1.
    y : array-like or CUDA array, optional
        Target. Only used to report ``oof_metric``.
    fold_ids : array-like or CUDA array, optional
        Fold of each row. ``oof_prediction`` then uses, for each fold, moments fitted on the other folds.
        ``weights`` and ``intercept`` always use all rows.
    sample_weight : array-like or CUDA array, optional
        Non-negative row weights, used in every mean and standard deviation. Rows with weight 0 do not affect them.
    num_threads : int, default=0
        Number of CPU threads; ignored on CUDA.
    device : {"cpu", "cuda", "auto"} or None, optional
        Backend to run on. ``None`` / ``"auto"`` uses CUDA automatically when any input is a CUDA device array,
        and CPU otherwise.
    gpu_device_id : int, default=-1
        CUDA device ordinal (``< 0`` infers from device pointers or uses the current device).
    out_oof_pred : CUDA array or writable float64 ndarray of shape (n_rows,), optional
        Optional pre-allocated output buffer for ``oof_prediction``.
    return_oof_prediction : bool, default=True
        If ``False`` (and ``out_oof_pred is None``), skip computing/returning the row-sized prediction vector.

    Notes
    -----
    A constant column or group mean contributes 0 where it would be standardized. Its mass is not given to the
    others, and a warning is logged.
    """
    if candidate_ids is None:
        columns = getattr(oof_raw, "columns", None)
        candidate_ids = list(columns) if columns is not None else None
    use_cuda = _resolve_selector_cuda(device, oof_raw, y, sample_weight, fold_ids, out_oof_pred)
    X_ptr, X_shape, _X_keep = _bind_float64_array(oof_raw, ndim=2, name="oof_raw")
    n_rows, n_candidates = X_shape
    ids = list(range(n_candidates)) if candidate_ids is None else list(candidate_ids)
    index = {cid: j for j, cid in enumerate(ids)}
    if len(ids) != n_candidates or len(index) != n_candidates:
        raise ValueError(f"candidate_ids must hold {n_candidates} unique IDs, one per column of oof_raw")

    group_index = {g: k for k, g in enumerate(groups)}
    pairs = [(cid, k) for g, k in group_index.items() for cid in groups[g]] + [(cid, -1) for cid in exclude]
    for what, given, known in (
        ("groups or exclude", [cid for cid, _ in pairs], index),
        ("member_weights", member_weights or (), index),
        ("group_weights", group_weights or (), group_index),
    ):
        unknown = [key for key in given if key not in known]
        if unknown:
            raise ValueError(f"Unknown IDs in {what}: {unknown}")

    y_ptr: Any = None
    _y_keep: Optional[np.ndarray] = None
    if y is not None:
        y_ptr, y_shape, _y_keep = _bind_float64_array(y, ndim=1, name="y", allow_ravel=True)
        if y_shape[0] != n_rows:
            raise ValueError(f"y length ({y_shape[0]}) != n_rows ({n_rows})")

    sw_ptr: Any = None
    _sw_keep: Optional[np.ndarray] = None
    if sample_weight is not None:
        sw_ptr, sw_shape, _sw_keep = _bind_float64_array(sample_weight, ndim=1, name="sample_weight", allow_ravel=True)
        if sw_shape[0] != n_rows:
            raise ValueError(f"sample_weight length ({sw_shape[0]}) != n_rows ({n_rows})")

    fid_ptr, _fid_keep = _bind_fold_ids_uint8(fold_ids, n_rows)

    def _ptr(arr: Optional[np.ndarray], ctype: Any) -> Any:
        return None if arr is None else arr.ctypes.data_as(ctypes.POINTER(ctype))

    member_arr = np.array([index[cid] for cid, _ in pairs], dtype=np.intc)
    member_group_arr = np.array([k for _, k in pairs], dtype=np.intc)
    mw_arr = None
    if member_weights is not None:
        mw_arr = np.array([float(member_weights.get(cid, 1.0)) for cid, _ in pairs], dtype=np.float64)
    gw_arr = None
    if group_weights is not None:
        gw_arr = np.array([float(group_weights.get(g, 1.0)) for g in group_index], dtype=np.float64)

    out_w = np.empty(n_candidates, dtype=np.float64)
    out_pred_obj: Optional[Any] = None
    out_pred_ptr: Any = None
    if out_oof_pred is not None:
        if _has_cuda_array_interface(out_oof_pred):
            p_raw, p_shape = _extract_cuda_array(
                out_oof_pred, ndim=1, expected_dtype=np.dtype(np.float64), name="out_oof_pred", writable=True
            )
            if p_shape[0] != n_rows:
                raise ValueError(f"out_oof_pred length ({p_shape[0]}) != n_rows ({n_rows})")
            out_lo = int(p_raw.value or 0)
            out_hi = out_lo + n_rows * 8
            for inp_obj, inp_name in (
                (oof_raw, "oof_raw"),
                (y, "y"),
                (sample_weight, "sample_weight"),
                (fold_ids, "fold_ids"),
            ):
                if inp_obj is not None and _has_cuda_array_interface(inp_obj):
                    icai = inp_obj.__cuda_array_interface__
                    in_lo = int(icai["data"][0])
                    in_elems = 1
                    for d in icai["shape"]:
                        in_elems *= int(d)
                    in_hi = in_lo + in_elems * int(np.dtype(icai["typestr"]).itemsize)
                    if in_lo < out_hi and out_lo < in_hi:
                        raise ValueError(f"out_oof_pred must not overlap CUDA input buffer {inp_name}")
            out_pred_ptr = ctypes.cast(p_raw, ctypes.POINTER(ctypes.c_double))
            out_pred_obj = out_oof_pred
        else:
            if not isinstance(out_oof_pred, np.ndarray):
                raise ValueError("out_oof_pred must be a writable NumPy ndarray or CUDA array")
            p_arr = out_oof_pred
            if p_arr.ndim != 1 or p_arr.shape[0] != n_rows or p_arr.dtype != np.float64 or not p_arr.flags.c_contiguous:
                raise ValueError(
                    f"out_oof_pred must be a C-contiguous 1-D float64 array of length {n_rows}, "
                    f"got shape={p_arr.shape}, dtype={p_arr.dtype}"
                )
            if not p_arr.flags.writeable:
                raise ValueError("out_oof_pred must be writable")
            for inp_arr, inp_name in (
                (_X_keep, "oof_raw"),
                (_y_keep, "y"),
                (_sw_keep, "sample_weight"),
                (_fid_keep, "fold_ids"),
                (oof_raw if isinstance(oof_raw, np.ndarray) else None, "oof_raw"),
                (y if isinstance(y, np.ndarray) else None, "y"),
                (sample_weight if isinstance(sample_weight, np.ndarray) else None, "sample_weight"),
                (fold_ids if isinstance(fold_ids, np.ndarray) else None, "fold_ids"),
            ):
                if inp_arr is not None and np.shares_memory(p_arr, inp_arr):
                    raise ValueError(f"out_oof_pred must not overlap input array {inp_name}")
            out_pred_ptr = p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            out_pred_obj = p_arr
    elif return_oof_prediction:
        out_pred_arr = np.empty(n_rows, dtype=np.float64)
        out_pred_ptr = out_pred_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        out_pred_obj = out_pred_arr

    out_b = ctypes.c_double(0.0)
    out_loss = ctypes.c_double(float("nan"))
    if use_cuda:
        _safe_call(
            _LIB.FLC_EnsembleFitGroupBalancedBlendCUDA(
                X_ptr,
                y_ptr,
                sw_ptr,
                fid_ptr,
                ctypes.c_int64(n_rows),
                ctypes.c_int(n_candidates),
                _ptr(member_arr, ctypes.c_int),
                _ptr(member_group_arr, ctypes.c_int),
                _ptr(mw_arr, ctypes.c_double),
                ctypes.c_int(len(pairs)),
                _ptr(gw_arr, ctypes.c_double),
                ctypes.c_int(len(group_index)),
                ctypes.c_int(1 if standardize_members else 0),
                ctypes.c_int(1 if standardize_groups else 0),
                ctypes.c_int(int(gpu_device_id)),
                _ptr(out_w, ctypes.c_double),
                ctypes.byref(out_b),
                out_pred_ptr,
                ctypes.byref(out_loss),
            )
        )
    else:
        _safe_call(
            _LIB.FLC_EnsembleFitGroupBalancedBlend(
                X_ptr,
                y_ptr,
                sw_ptr,
                fid_ptr,
                ctypes.c_int64(n_rows),
                ctypes.c_int(n_candidates),
                _ptr(member_arr, ctypes.c_int),
                _ptr(member_group_arr, ctypes.c_int),
                _ptr(mw_arr, ctypes.c_double),
                ctypes.c_int(len(pairs)),
                _ptr(gw_arr, ctypes.c_double),
                ctypes.c_int(len(group_index)),
                ctypes.c_int(1 if standardize_members else 0),
                ctypes.c_int(1 if standardize_groups else 0),
                ctypes.c_int(int(num_threads)),
                _ptr(out_w, ctypes.c_double),
                ctypes.byref(out_b),
                out_pred_ptr,
                ctypes.byref(out_loss),
            )
        )
    return GroupBlendResult(
        weights=out_w,
        intercept=float(out_b.value),
        oof_prediction=out_pred_obj,
        oof_metric=None if y is None else float(out_loss.value),
    )


def optimize_binary_threshold(
    scores: Any,
    y: Any,
    *,
    metric: str = "f1",
    beta: float = 1.0,
    sample_weight: Optional[Any] = None,
) -> Dict[str, float]:
    """Exact native C++ O(N log N) decision threshold optimizer for binary scores/probabilities.

    Parameters
    ----------
    scores : array-like of shape (N,)
        Predicted probabilities or raw margins.
    y : array-like of shape (N,)
        Binary labels (values > 0 treated as positive).
    metric : {"f1", "fbeta", "youden_j", "balanced_accuracy", "mcc"}, default="f1"
        Metric to maximize across all distinct score thresholds.
    beta : float, default=1.0
        Beta parameter for ``metric="fbeta"`` (``beta > 0``).
    sample_weight : array-like of shape (N,), optional
        Optional non-negative sample weights.

    Returns
    -------
    dict
        ``{"threshold": float, "score": float, "precision": float, "recall": float}``.
    """
    mkey = str(metric).strip().lower()
    if mkey not in _THRESHOLD_METRIC_MAP:
        raise ValueError(f"Unsupported threshold metric={metric!r}; expected one of {sorted(_THRESHOLD_METRIC_MAP)}")
    s_arr = np.ascontiguousarray(np.asarray(scores, dtype=np.float64).ravel())
    y_arr = np.ascontiguousarray(np.asarray(y, dtype=np.float64).ravel())
    if s_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(f"scores length ({s_arr.shape[0]}) != y length ({y_arr.shape[0]})")
    sw_ptr: Any = None
    if sample_weight is not None:
        sw_arr = np.ascontiguousarray(np.asarray(sample_weight, dtype=np.float64).ravel())
        if sw_arr.shape[0] != s_arr.shape[0]:
            raise ValueError(f"sample_weight length ({sw_arr.shape[0]}) != scores length ({s_arr.shape[0]})")
        sw_ptr = sw_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    out_thr = ctypes.c_double(0.5)
    out_sc = ctypes.c_double(0.0)
    out_p = ctypes.c_double(0.0)
    out_r = ctypes.c_double(0.0)
    _safe_call(
        _LIB.FLC_OptimizeBinaryThreshold(
            s_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            y_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            sw_ptr,
            ctypes.c_int64(s_arr.shape[0]),
            ctypes.c_int(_THRESHOLD_METRIC_MAP[mkey]),
            ctypes.c_double(float(beta)),
            ctypes.byref(out_thr),
            ctypes.byref(out_sc),
            ctypes.byref(out_p),
            ctypes.byref(out_r),
        )
    )
    return {
        "threshold": float(out_thr.value),
        "score": float(out_sc.value),
        "precision": float(out_p.value),
        "recall": float(out_r.value),
    }


class Ensemble:
    """Batched single-GPU GBDT ensemble trainer & predictor sharing one immutable Dataset."""

    _is_soft: bool = False  # ensembles pickled before soft labels existed do not carry it

    def __init__(
        self,
        params: Dict[str, Any],
        members: Union[Bags, int, Sequence[Dict[str, Any]]] = 4,
        overrides: Optional[Dict[str, Any]] = None,
        feature_sampling: str = "per_member",
        pack: str = "lockstep",
        num_boost_round: Optional[int] = None,
    ):
        if feature_sampling not in ("per_member", "shared_per_iter"):
            raise ValueError("feature_sampling must be 'per_member' or 'shared_per_iter'")
        if pack not in ("lockstep", "bucketed"):
            raise ValueError("pack must be 'lockstep' or 'bucketed'")
        self.params = dict(params)
        if num_boost_round is None:
            param_rounds = _get_param_by_aliases(self.params, "num_iterations", 100)
            resolved_rounds = int(param_rounds)
        else:
            resolved_rounds = int(num_boost_round)
        if resolved_rounds <= 0:
            raise ValueError(f"num_boost_round must be > 0, got {resolved_rounds}")
        self._explicit_member_dicts: Optional[List[Dict[str, Any]]] = None
        if isinstance(members, int):
            self.members_spec = Bags(k=members)
        elif isinstance(members, Bags):
            self.members_spec = members
        else:
            member_list = [dict(m) for m in members]
            if not member_list:
                raise ValueError("members sequence must be non-empty")
            self._explicit_member_dicts = member_list
            self.members_spec = Bags(k=len(member_list))
        self.overrides = dict(overrides) if overrides is not None else {}
        self.feature_sampling = feature_sampling
        self.pack = pack
        self.num_boost_round = resolved_rounds

        self.boosters_: List[Booster] = []
        self.member_overrides_: List[Dict[str, Any]] = []
        self.best_iterations_: List[int] = []
        self.global_best_iteration_: int = 0
        self.valid_metrics_: Optional[np.ndarray] = None
        self.oof_predictions_: Optional[np.ndarray] = None
        self.true_prior_: Optional[float] = None
        self.train_priors_: List[float] = []
        self.time_limit_reached_: bool = False
        self._merged_margin_cache: Dict[bool, Booster] = {}
        self._merged_strided_cache: Dict[bool, Booster] = {}
        self._last_stats: Dict[str, Any] = {}
        obj_raw = _get_param_by_aliases(self.params, "objective", "regression")
        obj_str = str(obj_raw).lower()
        self._is_binary: bool = obj_str in _BINARY_OBJECTIVES
        self._is_soft: bool = obj_str in _SOFT_LABEL_OBJECTIVES  # probabilities in [0, 1] as labels
        self._is_focal: bool = obj_str in _FOCAL_OBJECTIVES or float(self.params.get("focal_gamma", 0.0)) > 0.0
        self._is_multiclass: bool = obj_str in _MULTICLASS_OBJECTIVES
        self._num_class: int = int(_get_param_by_aliases(self.params, "num_class", 1)) if self._is_multiclass else 1
        self._is_ranking: bool = obj_str in _RANKING_OBJECTIVES
        self._sigmoid: float = float(_get_param_by_aliases(self.params, "sigmoid", 1.0))
        self._member_sigmoids: List[float] = []
        self._member_is_rf: List[bool] = []

    def _resolve_overrides(
        self, dynamic_rus_seeds: Optional[Mapping[int, int]] = None
    ) -> Tuple[List[Dict[str, Any]], Dict[str, str], List[Optional[int]]]:
        """Return per-member parameters, override classes, and any explicit per-member ``bagging_seed``.

        ``dynamic_rus_seeds`` maps a member to its seed for ``BalancedRUS(dynamic=True)``, which draws its rows from
        ``bagging_seed``. The member's own ``bagging_seed`` has precedence.
        """
        k = self.members_spec.k
        rng = np.random.default_rng(self.members_spec.base_seed)
        per_member: List[Dict[str, Any]] = [{} for _ in range(k)]
        classes: Dict[str, str] = {}

        if self._explicit_member_dicts is not None:
            for i, m_dict in enumerate(self._explicit_member_dicts):
                for key, val in m_dict.items():
                    cls = _classify_override(key)
                    if cls == "immutable":
                        # Binary and focal share ObjKind::kBinary; focal is simply focal_gamma > 0 on binary.
                        # Repeating a soft-label objective changes nothing.
                        same_kind: AbstractSet[str] = frozenset()
                        if self._is_binary:
                            same_kind = _BINARY_OBJECTIVES
                        elif self._is_soft:
                            same_kind = _SOFT_LABEL_OBJECTIVES
                        compatible = key in _ConfigAliases.get("objective") and str(val).strip().lower() in same_kind
                        if not compatible:
                            raise FalcataError(
                                f"Parameter '{key}' is dataset/global-immutable and cannot vary across members."
                            )
                        cls = "free"
                    if self.feature_sampling == "shared_per_iter" and key in _ConfigAliases.get("feature_fraction"):
                        raise FalcataError(
                            f"Parameter '{key}' cannot vary across members when feature_sampling='shared_per_iter'."
                        )
                    classes[key] = cls
                    per_member[i][key] = val

        for key, spec in self.overrides.items():
            cls = _classify_override(key)
            if cls == "immutable":
                raise FalcataError(f"Parameter '{key}' is dataset/global-immutable and cannot vary across members.")
            if self.feature_sampling == "shared_per_iter" and key in _ConfigAliases.get("feature_fraction"):
                raise FalcataError(
                    f"Parameter '{key}' cannot vary across members when feature_sampling='shared_per_iter'."
                )
            classes[key] = cls
            if isinstance(spec, LogUniform):
                vals = spec.sample(k, rng)
            elif isinstance(spec, (list, tuple, np.ndarray)):
                if len(spec) != k:
                    raise ValueError(f"Override '{key}' has length {len(spec)}, expected {k}")
                vals = list(spec)
            elif callable(spec):
                vals = [spec(i) for i in range(k)]
            else:
                vals = [spec] * k
            for i in range(k):
                per_member[i][key] = vals[i]

        # Seed policy: capture explicit user-supplied bagging_seed before filling defaults so static row policies
        # honor an explicit bagging_seed without reseeding ordinary per-iteration bagging when member_seeds is passed.
        explicit_bagging_seeds: List[Optional[int]] = []
        base_seed = self.members_spec.base_seed
        for i in range(k):
            explicit_bs = _get_param_by_aliases(per_member[i], "bagging_seed")
            parsed_bs, needs_norm = _parse_explicit_int32_seed(explicit_bs)
            if needs_norm and parsed_bs is not None:
                for alias in _ConfigAliases.get("bagging_seed"):
                    per_member[i].pop(alias, None)
                per_member[i]["bagging_seed"] = parsed_bs
            explicit_bagging_seeds.append(parsed_bs)
            s = base_seed if self.members_spec.seeds == "shared" else (base_seed + i)
            seeds = {
                "bagging_seed": (dynamic_rus_seeds or {}).get(i, s),
                "extra_seed": s,
                "feature_fraction_seed": s if self.feature_sampling == "per_member" else base_seed,
            }
            for key, seed in seeds.items():
                # a seed that is set under an alias must not be replaced by the default; empty values count as unset
                cur_val = _get_param_by_aliases(per_member[i], key)
                if _format_override_value(cur_val)[0]:
                    for alias in _ConfigAliases.get(key):
                        if alias in per_member[i] and _format_override_value(per_member[i][alias])[0]:
                            per_member[i].pop(alias, None)
                    per_member[i][key] = seed
        return per_member, classes, explicit_bagging_seeds

    def _resolve_valid_metric_kind(self, require_supported: bool = False) -> int:
        metric_param = _get_param_by_aliases(self.params, "metric", None)
        kind: Optional[int] = None
        if self._is_soft:
            m_soft = [metric_param] if isinstance(metric_param, str) else list(metric_param or [])
            if require_supported and any(str(m).lower() not in ("", *_SOFT_LABEL_OBJECTIVES) for m in m_soft):
                raise ValueError(
                    f"Ensemble fold validation supports only metric='cross_entropy' for objective='cross_entropy', "
                    f"got {m_soft!r}"
                )
            return _VALID_METRIC_CROSS_ENTROPY
        if metric_param is not None:
            m_list = [metric_param] if isinstance(metric_param, str) else list(metric_param)
            if len(m_list) > 1:
                if require_supported:
                    raise ValueError(f"Ensemble fold validation supports at most one metric, got {m_list!r}")
            elif len(m_list) == 1:
                m0 = str(m_list[0]).lower()
                if m0 == "":
                    pass
                elif self._is_ranking and (m0 == "ndcg" or m0 in _RANKING_OBJECTIVES):
                    kind = _VALID_METRIC_NDCG
                elif self._is_multiclass and m0 in ("multi_logloss", "multiclass", "softmax"):
                    kind = _VALID_METRIC_MULTI_LOGLOSS
                elif self._is_multiclass and m0 in ("multi_error", "multiclass_error"):
                    kind = _VALID_METRIC_MULTI_ERROR
                elif (
                    not self._is_binary
                    and not self._is_multiclass
                    and not self._is_ranking
                    and m0 in ("rmse", "l2_root", "root_mean_squared_error")
                ):
                    kind = _VALID_METRIC_RMSE
                elif (
                    not self._is_binary
                    and not self._is_multiclass
                    and not self._is_ranking
                    and m0 in ("l2", "regression", "regression_l2", "mse", "mean_squared_error")
                ):
                    kind = _VALID_METRIC_L2
                elif self._is_binary and m0 in ("binary_focal", "focal", "focal_loss"):
                    kind = _VALID_METRIC_BINARY_FOCAL
                elif self._is_binary and m0 in ("average_precision", "pr_auc", "prauc", "ap"):
                    kind = _VALID_METRIC_BINARY_AP
                elif self._is_binary and m0 in ("auc", "roc_auc"):
                    kind = _VALID_METRIC_BINARY_AUC
                elif self._is_binary and m0 in ("binary_logloss", "binary"):
                    kind = _VALID_METRIC_BINARY_LOGLOSS
                elif require_supported:
                    if self._is_ranking:
                        supported = "ndcg"
                    elif self._is_multiclass:
                        supported = "multi_logloss, multi_error"
                    elif self._is_binary:
                        supported = "binary_logloss, binary_focal, average_precision, auc"
                    else:
                        supported = "l2, rmse"
                    raise ValueError(
                        f"Ensemble fold validation does not support metric={m0!r} "
                        f"(supported for this objective: {supported})"
                    )
        if kind is None:
            if self._is_ranking:
                kind = _VALID_METRIC_NDCG
            elif self._is_multiclass:
                kind = _VALID_METRIC_MULTI_LOGLOSS
            elif self._is_focal:
                kind = _VALID_METRIC_BINARY_FOCAL
            elif self._is_binary:
                kind = _VALID_METRIC_BINARY_LOGLOSS
            else:
                kind = _VALID_METRIC_L2
        return kind

    def fit(
        self,
        X: Union[Dataset, np.ndarray],
        y: Optional[np.ndarray] = None,
        *,
        num_boost_round: Optional[int] = None,
        fold_ids: Optional[np.ndarray] = None,
        member_fold_ids: Optional[Sequence[int]] = None,
        member_feature_masks: Optional[np.ndarray] = None,
        member_oof_groups: Optional[Sequence[int]] = None,
        member_rows: Optional[Sequence[Optional[RowPolicy]]] = None,
        member_seeds: Optional[Sequence[int]] = None,
        member_apply_base_row_mult: Optional[Sequence[int]] = None,
        member_early_stopping_rounds: Optional[Sequence[int]] = None,
        member_valid_metric_kinds: Optional[Sequence[int]] = None,
        base_row_mult: Optional[np.ndarray] = None,
        base_row_mult_exempt_fold: Optional[np.ndarray] = None,
        early_stopping_rounds: int = 0,
        early_stopping_mode: str = "per_fold",
        return_oof: bool = False,
        oof_raw_score: bool = False,
        collect_valid_metrics: bool = True,
        time_limit: Optional[float] = None,
    ) -> "Ensemble":
        """Train all K ensemble members concurrently on one shared GPU Dataset.

        Row policies (``Bags(rows=...)`` for every member, or ``member_rows`` per member) compose with CV
        ``fold_ids`` natively: each member's policy is applied to its training rows only, with
        ``BalancedRUS`` / ``BalancedROS`` class counts (and ``ratio="auto"``) taken from those rows, while its
        held-out fold stays unresampled for early stopping and out-of-fold predictions.
        """
        if early_stopping_mode not in ("per_fold", "mean"):
            raise ValueError(f"early_stopping_mode must be 'per_fold' or 'mean', got {early_stopping_mode!r}")
        _validate_time_limit_sec(time_limit)
        if early_stopping_rounds == 0:
            param_es = _get_param_by_aliases(self.params, "early_stopping_round", 0)
            if param_es:
                early_stopping_rounds = int(param_es)
        if early_stopping_rounds > 0 and fold_ids is None:
            raise ValueError("early_stopping_rounds > 0 requires fold_ids for held-out validation evaluation.")
        if return_oof and fold_ids is None:
            raise ValueError("return_oof=True requires fold_ids.")
        if member_rows is not None and len(member_rows) != self.members_spec.k:
            raise ValueError(f"member_rows length ({len(member_rows)}) != number of members ({self.members_spec.k})")
        if member_seeds is not None and len(member_seeds) != self.members_spec.k:
            raise ValueError(f"member_seeds length ({len(member_seeds)}) != number of members ({self.members_spec.k})")
        if member_apply_base_row_mult is not None and len(member_apply_base_row_mult) != self.members_spec.k:
            raise ValueError(
                f"member_apply_base_row_mult length ({len(member_apply_base_row_mult)}) != "
                f"number of members ({self.members_spec.k})"
            )
        if member_early_stopping_rounds is not None and len(member_early_stopping_rounds) != self.members_spec.k:
            raise ValueError(
                f"member_early_stopping_rounds length ({len(member_early_stopping_rounds)}) != "
                f"number of members ({self.members_spec.k})"
            )
        if member_valid_metric_kinds is not None and len(member_valid_metric_kinds) != self.members_spec.k:
            raise ValueError(
                f"member_valid_metric_kinds length ({len(member_valid_metric_kinds)}) != "
                f"number of members ({self.members_spec.k})"
            )

        tomek_removed = 0
        tomek_ms = 0.0
        effective_base_mult: Optional[np.ndarray] = (
            _as_uint8_mult(base_row_mult, name="base_row_mult") if base_row_mult is not None else None
        )

        rounds = self.num_boost_round if num_boost_round is None else int(num_boost_round)
        if rounds <= 0:
            raise ValueError(f"num_boost_round must be > 0, got {rounds}")
        dynamic_rus_seeds: Dict[int, int] = {}
        if member_seeds is not None:
            for i, seed in enumerate(member_seeds):
                rows_i = member_rows[i] if member_rows is not None else self.members_spec.rows
                if isinstance(rows_i, BalancedRUS) and rows_i.dynamic:
                    # the C API takes 32-bit unsigned seeds and bagging_seed is a 32-bit signed parameter
                    dynamic_rus_seeds[i] = ((int(seed) + 2**31) & 0xFFFFFFFF) - 2**31
        per_member_ov, override_classes, explicit_bagging_seeds = self._resolve_overrides(dynamic_rus_seeds)
        # an unset device_type means auto, as in train()
        requested_dev = _get_param_by_aliases(self.params, "device_type")
        raw_dev = "auto" if requested_dev is None else str(requested_dev).strip().lower()
        effective_params = dict(self.params)
        if raw_dev == "auto":
            dev_str = _resolve_device_type(raw_dev)
            for alias in _ConfigAliases.get("device_type"):
                effective_params.pop(alias, None)
            effective_params["device_type"] = dev_str
            if requested_dev is None and int(_get_param_by_aliases(self.params, "verbosity", 1)) >= 1:
                _log_info(f"device_type is unset: training the ensemble on {dev_str}")
        else:
            dev_str = raw_dev

        ens_strict = _validate_params_if_strict(effective_params)
        for ov in per_member_ov:
            _validate_params_if_strict(ov, inherited_strict=ens_strict)
        if isinstance(X, Dataset) and X._handle is None:
            _validate_params_if_strict({**(X.params or {}), **effective_params}, inherited_strict=ens_strict)
        needs_raw_oblique = any(
            str(m.get("split_axis", effective_params.get("split_axis", ""))).strip().lower()
            in ("sparse_oblique", "sparse-oblique", "oblique")
            for m in per_member_ov
        )
        ds_params = {**effective_params, "split_axis": "sparse_oblique"} if needs_raw_oblique else effective_params

        if isinstance(X, Dataset):
            if self.members_spec.tomek_links:
                if X.data is None or X.label is None:
                    raise FalcataError(
                        "tomek_links=True requires raw (X, y) arrays or a Dataset with free_raw_data=False "
                        "(or precompute keep_mult = find_tomek_links(X, y)[0] and pass base_row_mult=keep_mult)."
                    )
                keep_mult, _, tomek_ms = find_tomek_links(
                    X.data,
                    X.label,
                    standardize=self.members_spec.tomek_standardize,
                    remove=self.members_spec.tomek_remove,
                    device="auto",
                )
                tomek_removed = int(np.sum(keep_mult == 0))
                if tomek_removed > 0:
                    effective_base_mult = (
                        keep_mult if effective_base_mult is None else compose_row_mult(effective_base_mult, keep_mult)
                    )
            train_set = X._update_params(ds_params).construct()
        else:
            if y is None:
                raise ValueError("y must be provided when X is not a Dataset")
            if self.members_spec.tomek_links:
                keep_mult, _, tomek_ms = find_tomek_links(
                    X,
                    y,
                    standardize=self.members_spec.tomek_standardize,
                    remove=self.members_spec.tomek_remove,
                    device="auto",
                )
                tomek_removed = int(np.sum(keep_mult == 0))
                if tomek_removed > 0:
                    effective_base_mult = (
                        keep_mult if effective_base_mult is None else compose_row_mult(effective_base_mult, keep_mult)
                    )
            train_set = Dataset(X, label=y, params=ds_params, free_raw_data=True).construct()

        if train_set.get_init_score() is not None:
            raise FalcataError("Ensemble.fit does not support Dataset init_score.")

        k = self.members_spec.k
        num_data = train_set.num_data()

        fold_arr: Optional[np.ndarray] = None
        resolved_member_fids: Optional[List[int]] = None
        if fold_ids is None and member_fold_ids is not None:
            raise ValueError("member_fold_ids requires fold_ids to be provided")
        if fold_ids is not None:
            fold_arr = _as_uint8_mult(fold_ids, name="fold_ids")
            if fold_arr.shape[0] != num_data:
                raise ValueError(f"fold_ids length ({fold_arr.shape[0]}) != num_data ({num_data})")
            n_folds = int(fold_arr.max()) + 1 if fold_arr.size > 0 else 0
            if member_fold_ids is not None:
                raw_member_fids = list(member_fold_ids)
                if len(raw_member_fids) != k:
                    raise ValueError(f"member_fold_ids length ({len(raw_member_fids)}) != number of members ({k})")
                resolved_member_fids = [
                    _require_int_in_range(f, "member_fold_ids", 0, n_folds - 1) for f in raw_member_fids
                ]
            else:
                if n_folds != k:
                    raise ValueError(f"fold_ids defines {n_folds} folds (0..{n_folds - 1}), but Bags.k={k}")
                resolved_member_fids = list(range(k))
            counts = np.bincount(fold_arr, minlength=n_folds)
            if np.any(counts <= 0) or np.any(counts >= num_data):
                raise ValueError("Every fold in fold_ids must have at least one validation and one training row.")

        # Resolve empirical true_prior (matching Dataset sample weights if present) and BalancedRUS(ratio="auto").
        labels_arr = np.asarray(train_set.get_label(), dtype=np.float32).ravel()
        if self._is_binary and labels_arr.size > 0:
            weights_arr = train_set.get_weight()
            if weights_arr is not None:
                w_vec = np.asarray(weights_arr, dtype=np.float64).ravel()
                w_sum = float(np.sum(w_vec))
                self.true_prior_ = float(np.sum(w_vec * (labels_arr > 0)) / w_sum) if w_sum > 0.0 else None
            else:
                self.true_prior_ = float(np.mean(labels_arr > 0))
        else:
            self.true_prior_ = None

        row_policies: List[int] = []
        m_fold_ids: List[int] = []
        row_params: List[float] = []
        row_stoch: List[int] = []
        m_seeds: List[int] = []
        m_max_iters: List[int] = []
        member_sigmoids: List[float] = []

        for i in range(k):
            rows_i = member_rows[i] if member_rows is not None else self.members_spec.rows
            policy, param, stochastic = _row_policy_args(rows_i)
            if fold_arr is not None:
                # CV member: the native trainer composes the row policy with this member's fold mask.
                m_fold_ids.append(resolved_member_fids[i] if resolved_member_fids is not None else i)
                if policy == _POLICY_ALL:
                    policy = _POLICY_FOLD_MASK
            else:
                m_fold_ids.append(-1)
            row_policies.append(policy)
            row_params.append(param)
            row_stoch.append(stochastic)
            exp_bs = explicit_bagging_seeds[i]
            m_seeds.append(
                exp_bs
                if exp_bs is not None
                else (
                    int(member_seeds[i])
                    if member_seeds is not None
                    else (
                        self.members_spec.base_seed
                        if self.members_spec.seeds == "shared"
                        else (self.members_spec.base_seed + i)
                    )
                )
            )
            mi_val = _get_param_by_aliases(per_member_ov[i], "num_iterations", -1)
            for alias in _ConfigAliases.get("num_iterations"):
                per_member_ov[i].pop(alias, None)
            m_max_iters.append(int(mi_val))
            member_sigmoids.append(float(_get_param_by_aliases(per_member_ov[i], "sigmoid", self._sigmoid)))

        # Cost-aware LPT (Longest Processing Time first) packing for unlimited runs: start heaviest
        # members first so slots size for peak leaves up front and short members backfill finishing
        # slots. Under an active time_limit, preserve caller order (e.g. DiverseEnsemble's fast-first
        # archetype-interleaved order) so slow DART/giant members never starve complete CV families.
        order = list(range(k))
        if self.pack == "bucketed" and k > 1 and time_limit is None:
            base_leaves = int(self.params.get("num_leaves", 31))
            base_depth = int(self.params.get("max_depth", -1))
            base_boost = str(_get_param_by_aliases(self.params, "boosting", "gbdt")).lower()
            feat_counts: Optional[List[int]] = None
            if member_feature_masks is not None:
                fm_tmp = np.asarray(member_feature_masks)
                if fm_tmp.ndim == 2 and fm_tmp.shape[0] == k:
                    feat_counts = [int(np.count_nonzero(fm_tmp[i])) for i in range(k)]

            def _boost_cost_rank(idx: int) -> int:
                b = str(_get_param_by_aliases(per_member_ov[idx], "boosting", base_boost)).lower()
                if b == "dart":
                    return 2
                if b == "gbdt":
                    return 1
                return 0

            def _row_density_tier(idx: int) -> int:
                rp = row_policies[idx]
                if rp in (_POLICY_BALANCED_RUS, _POLICY_BALANCED_RUS_DYNAMIC):
                    return 0
                if rp in (_POLICY_SUBSAMPLE, _POLICY_BOOTSTRAP):
                    return 1
                return 2

            order.sort(
                key=lambda idx: (
                    -_boost_cost_rank(idx),
                    -(feat_counts[idx] if feat_counts is not None else 0),
                    -_row_density_tier(idx),
                    -(m_max_iters[idx] if m_max_iters[idx] > 0 else rounds),
                    -int(per_member_ov[idx].get("num_leaves", base_leaves)),
                    -int(per_member_ov[idx].get("max_depth", base_depth)),
                    idx,
                )
            )

        has_member_es = member_early_stopping_rounds is not None and any(
            int(v) > 0 for v in member_early_stopping_rounds
        )
        es_mode_int = _ES_NONE
        if early_stopping_rounds > 0 or has_member_es:
            es_mode_int = _ES_MEAN if early_stopping_mode == "mean" else _ES_PER_FOLD

        valid_metric_kind = self._resolve_valid_metric_kind(require_supported=fold_arr is not None)
        if self._is_soft and fold_arr is not None:
            for ov in per_member_ov:
                names = _get_param_by_aliases(ov, "metric", None) or ()
                names = names.split(",") if isinstance(names, str) else names
                if any(str(m).strip().lower() not in ("", *_SOFT_LABEL_OBJECTIVES) for m in names):
                    raise ValueError(
                        f"objective='cross_entropy' validates with metric='cross_entropy' only, got {ov!r}"
                    )
        use_cpu_trainer = dev_str == "cpu"
        use_metal_trainer = dev_str == "metal"

        ordered_feature_masks: Optional[np.ndarray] = None
        if member_feature_masks is not None:
            num_features = train_set.num_feature()
            fm_arr = np.asarray(member_feature_masks)
            if fm_arr.ndim != 2 or fm_arr.shape != (k, num_features):
                raise ValueError(f"member_feature_masks must have shape ({k}, {num_features}), got {fm_arr.shape}")
            ordered_feature_masks = np.ascontiguousarray(fm_arr[order] != 0, dtype=np.uint8)

        ordered_oof_groups: Optional[List[int]] = None
        num_oof_groups = 1
        if member_oof_groups is not None:
            if fold_arr is None:
                raise ValueError("member_oof_groups requires fold_ids to be provided")
            raw_groups = [int(g) for g in member_oof_groups]
            if len(raw_groups) != k:
                raise ValueError(f"member_oof_groups length ({len(raw_groups)}) != number of members ({k})")
            if any(g < 0 for g in raw_groups):
                raise ValueError("member_oof_groups values must be >= 0")
            num_oof_groups = max(raw_groups) + 1 if raw_groups else 1
            ordered_oof_groups = [raw_groups[i] for i in order]

        ordered_apply_base = (
            [int(member_apply_base_row_mult[i]) for i in order] if member_apply_base_row_mult is not None else None
        )
        ordered_es = (
            [int(member_early_stopping_rounds[i]) for i in order] if member_early_stopping_rounds is not None else None
        )
        ordered_vmk = (
            [int(member_valid_metric_kinds[i]) for i in order] if member_valid_metric_kinds is not None else None
        )

        res = _run_ensemble_train_cuda(
            train_set=train_set,
            base_params=effective_params,
            member_overrides=[per_member_ov[i] for i in order],
            member_row_policies=[row_policies[i] for i in order],
            member_fold_ids=[m_fold_ids[i] for i in order],
            member_row_params=[row_params[i] for i in order],
            member_row_stochastic=[row_stoch[i] for i in order],
            member_seeds=[m_seeds[i] for i in order],
            member_max_iterations=[m_max_iters[i] for i in order],
            member_feature_masks=ordered_feature_masks,
            member_oof_groups=ordered_oof_groups,
            num_oof_groups=num_oof_groups,
            member_apply_base_row_mult=ordered_apply_base,
            member_early_stopping_rounds=ordered_es,
            member_valid_metric_kinds=ordered_vmk,
            fold_ids=fold_arr,
            base_row_mult=effective_base_mult,
            base_row_mult_exempt_fold=base_row_mult_exempt_fold,
            shared_feature_sampling=(self.feature_sampling == "shared_per_iter"),
            num_boost_round=rounds,
            early_stopping_rounds=early_stopping_rounds,
            early_stopping_mode=es_mode_int,
            return_oof=return_oof,
            oof_raw_score=oof_raw_score,
            valid_metric_kind=valid_metric_kind,
            use_cpu=use_cpu_trainer,
            use_metal=use_metal_trainer,
            collect_valid_metrics=collect_valid_metrics,
            num_class=self._num_class,
            time_limit=time_limit,
        )

        # Un-permute outputs back to original member order 0..k-1.
        inv_order = [0] * k
        for pos, orig_idx in enumerate(order):
            inv_order[orig_idx] = pos

        base_boost_all = str(_get_param_by_aliases(self.params, "boosting", "gbdt")).strip().lower()
        member_is_rf: List[bool] = [
            str(_get_param_by_aliases(per_member_ov[i], "boosting", base_boost_all)).strip().lower()
            in ("rf", "random_forest")
            for i in range(k)
        ]
        self.boosters_ = [res["boosters"][inv_order[i]] for i in range(k)]
        self.member_overrides_ = per_member_ov
        self.best_iterations_ = [res["best_iterations"][inv_order[i]] for i in range(k)]
        self.train_priors_ = [res["member_train_priors"][inv_order[i]] for i in range(k)]
        self._member_sigmoids = member_sigmoids
        self._member_is_rf = member_is_rf
        self.global_best_iteration_ = res["global_best_iteration"]
        if res["valid_metrics"] is not None:
            self.valid_metrics_ = res["valid_metrics"][:, inv_order]
        else:
            self.valid_metrics_ = None
        self.oof_predictions_ = res["oof_predictions"]
        self.time_limit_reached_ = bool(res.get("time_limit_reached", False))
        self._merged_margin_cache.clear()
        self._merged_strided_cache.clear()

        ff = float(_get_param_by_aliases(self.params, "feature_fraction", 1.0))
        union_frac = ff if self.feature_sampling == "shared_per_iter" else (1.0 - (1.0 - ff) ** k)
        tree_counts = [b.num_trees() for b in self.boosters_]
        max_trees = max(tree_counts) if tree_counts else 0
        padding_trees = sum(max_trees - c for c in tree_counts)

        self._last_stats = dict(res["stats"])
        self._last_stats["override_classes"] = override_classes
        self._last_stats["feature_fraction"] = ff
        self._last_stats["estimated_column_union_fraction"] = float(union_frac)
        self._last_stats["padding_trees_for_strided_predict"] = int(padding_trees)
        self._last_stats["tomek_rows_removed"] = int(tomek_removed)
        self._last_stats["tomek_ms"] = float(tomek_ms)
        return self

    def _effective_num_iterations(self, use_best_iteration: bool) -> Optional[List[int]]:
        if not use_best_iteration:
            return None
        niters = [b.best_iteration if b.best_iteration > 0 else -1 for b in self.boosters_]
        return niters if any(n > 0 for n in niters) else None

    def to_booster(
        self,
        *,
        aggregate: str = "margin_mean",
        weights: Optional[Sequence[float]] = None,
        use_best_iteration: bool = True,
        intercept: float = 0.0,
    ) -> Booster:
        """Export the fitted ensemble as a single merged ``Booster``."""
        if not self.boosters_:
            raise FalcataError("Ensemble has not been fitted yet.")
        niters = self._effective_num_iterations(use_best_iteration)
        if aggregate == "margin_mean":
            return merge_boosters(
                self.boosters_,
                weights=weights,
                num_iterations=niters,
                use_best_iteration=use_best_iteration,
                strided_members=False,
                intercept=intercept,
            )
        if aggregate == "strided":
            return merge_boosters(
                self.boosters_,
                weights=None,
                num_iterations=niters,
                use_best_iteration=use_best_iteration,
                strided_members=True,
            )
        raise ValueError(f"Unsupported aggregate for to_booster: {aggregate!r}")

    def _member_prior_deltas(self) -> np.ndarray:
        if not self._is_binary:
            raise ValueError("recalibrate_prior=True is only supported for binary and focal objectives.")
        if self.true_prior_ is None or not (0.0 < self.true_prior_ < 1.0):
            raise ValueError(f"Cannot recalibrate prior with true_prior={self.true_prior_!r}.")
        return np.array(
            [
                prior_odds_shift(self.true_prior_, tp) / sig
                for tp, sig in zip(self.train_priors_, self._member_sigmoids, strict=True)
            ],
            dtype=np.float64,
        )

    def predict(
        self,
        X: Any,
        *,
        members: bool = False,
        aggregate: str = "margin_mean",
        weights: Optional[Sequence[float]] = None,
        raw_score: bool = False,
        recalibrate_prior: bool = False,
        use_best_iteration: bool = True,
        **kwargs: Any,
    ) -> np.ndarray:
        """Predict aggregated ensemble outputs or per-member ``(N, K)`` predictions."""
        if not self.boosters_:
            raise FalcataError("Ensemble has not been fitted yet.")
        k = len(self.boosters_)
        effective_default_weights: Optional[np.ndarray] = None
        if weights is None:
            trained_mask = np.asarray([b.num_trees() > 0 for b in self.boosters_], dtype=bool)
            n_trained = int(np.sum(trained_mask))
            if 0 < n_trained < k:
                w_arr = np.where(trained_mask, 1.0 / float(n_trained), 0.0).astype(np.float64)
                effective_default_weights = w_arr
            else:
                w_arr = np.full(k, 1.0 / k, dtype=np.float64)
        else:
            w_arr = np.asarray(weights, dtype=np.float64)
            if w_arr.ndim != 1 or w_arr.shape[0] != k:
                raise ValueError(f"weights must be 1-D of length {k}, got shape {w_arr.shape}")
            if not np.all(np.isfinite(w_arr)):
                raise ValueError("weights must contain only finite values")

        deltas: Optional[np.ndarray] = self._member_prior_deltas() if recalibrate_prior else None
        niters = self._effective_num_iterations(use_best_iteration)
        sigmoids = np.asarray(self._member_sigmoids, dtype=np.float64)

        start_iter = kwargs.get("start_iteration", 0)
        num_iter = kwargs.get("num_iteration", None)
        has_iter_range = bool(start_iter) or (num_iter is not None and num_iter > 0)
        is_non_scalar_pred = bool(
            kwargs.get("pred_leaf") or kwargs.get("pred_contrib") or kwargs.get("pred_interactions")
        )
        if is_non_scalar_pred and (has_iter_range or members or aggregate != "margin_mean"):
            raise ValueError(
                "pred_leaf, pred_contrib, and pred_interactions are not supported with members=True, "
                "non-margin aggregation, or per-member iteration ranges; use to_booster().predict(...) instead."
            )
        if is_non_scalar_pred and deltas is not None:
            raise ValueError(
                "recalibrate_prior=True is not supported with pred_leaf, pred_contrib, or pred_interactions."
            )

        if not members and aggregate == "margin_mean":
            if self._is_binary and len(set(self._member_sigmoids)) > 1:
                raise FalcataError(
                    "aggregate='margin_mean' requires all binary/focal members to share the same sigmoid; "
                    "use aggregate='prob_mean' or members=True instead."
                )
            if not has_iter_range:
                if weights is None:
                    bst = self._merged_margin_cache.get(use_best_iteration)
                    if bst is None:
                        bst = merge_boosters(
                            self.boosters_,
                            weights=(
                                effective_default_weights.tolist() if effective_default_weights is not None else None
                            ),
                            num_iterations=niters,
                            use_best_iteration=use_best_iteration,
                            strided_members=False,
                        )
                        self._merged_margin_cache[use_best_iteration] = bst
                else:
                    bst = merge_boosters(
                        self.boosters_,
                        weights=w_arr.tolist(),
                        num_iterations=niters,
                        use_best_iteration=use_best_iteration,
                        strided_members=False,
                    )
                if deltas is None:
                    return np.asarray(bst.predict(X, raw_score=raw_score, **kwargs))
                raw_margin = np.asarray(bst.predict(X, raw_score=True, **kwargs), dtype=np.float64)
                return _aggregate_predictions_cpu(
                    raw_margin.reshape(-1, 1),
                    agg_mode=_AGG_MARGIN_MEAN,
                    is_binary=self._is_binary or self._is_soft,
                    raw_score=raw_score,
                    weights=np.ones(1, dtype=np.float64),
                    prior_deltas=np.array([float(np.dot(w_arr, deltas))], dtype=np.float64),
                    sigmoids=np.array([self._member_sigmoids[0]], dtype=np.float64),
                )

        # Per-member raw margins in one single strided predictor pass -> fused CUDA or native CPU aggregation
        if not members and aggregate not in _AGG_MODE_MAP:
            raise ValueError(
                f"Unsupported aggregate={aggregate!r}; expected 'margin_mean', 'prob_mean', or 'rank_mean'"
            )
        agg_mode = _AGG_MEMBERS if members else _AGG_MODE_MAP[aggregate]

        strided_bst = self._merged_strided_cache.get(use_best_iteration)
        if strided_bst is None:
            strided_bst = merge_boosters(
                self.boosters_,
                weights=None,
                num_iterations=niters,
                use_best_iteration=use_best_iteration,
                strided_members=True,
            )
            self._merged_strided_cache[use_best_iteration] = strided_bst

        member_scales: Optional[np.ndarray] = None
        if has_iter_range and any(self._member_is_rf):
            # Strided RF members pre-scale every tree by 1 / total_j; derive slice scales natively in C++.
            member_trees = np.asarray(
                [
                    niters[j] if (niters is not None and niters[j] > 0) else self.boosters_[j].num_trees()
                    for j in range(k)
                ],
                dtype=np.int32,
            )
            member_rf = np.asarray([1 if is_rf else 0 for is_rf in self._member_is_rf], dtype=np.int32)
            scales = np.ones(k, dtype=np.float64)
            any_scaled = ctypes.c_int(0)
            _safe_call(
                _LIB.FLC_EnsembleComputeRFSliceScales(
                    member_trees.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    member_rf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    ctypes.c_int32(k),
                    ctypes.c_int32(int(start_iter or 0)),
                    ctypes.c_int32(int(num_iter) if (num_iter is not None and int(num_iter) > 0) else 0),
                    scales.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ctypes.byref(any_scaled),
                )
            )
            if any_scaled.value != 0:
                member_scales = scales

        fused = self._try_fused_cuda_predict_agg(
            strided_bst=strided_bst,
            X=X,
            num_members=k,
            agg_mode=agg_mode,
            raw_score=raw_score,
            weights=w_arr,
            deltas=deltas,
            sigmoids=sigmoids,
            member_scales=member_scales,
            kwargs=kwargs,
        )
        if fused is not None:
            return fused

        raw_mat = np.asarray(strided_bst.predict(X, raw_score=True, **kwargs), dtype=np.float64)
        if raw_mat.ndim == 1:
            raw_mat = raw_mat.reshape(-1, k)
        return _aggregate_predictions_cpu(
            raw_mat,
            agg_mode=agg_mode,
            is_binary=self._is_binary or self._is_soft,
            raw_score=raw_score,
            weights=w_arr,
            prior_deltas=deltas,
            sigmoids=sigmoids,
            member_scales=member_scales,
        )

    def _try_fused_cuda_predict_agg(
        self,
        *,
        strided_bst: Booster,
        X: Any,
        num_members: int,
        agg_mode: int,
        raw_score: bool,
        weights: np.ndarray,
        deltas: Optional[np.ndarray],
        sigmoids: np.ndarray,
        member_scales: Optional[np.ndarray],
        kwargs: Dict[str, Any],
    ) -> Optional[np.ndarray]:
        """Run fused CUDA strided prediction + on-device aggregation when eligible, avoiding (N, K) D2H copy."""
        from .basic import _C_API_DTYPE_FLOAT32, _C_API_DTYPE_FLOAT64, _C_API_PREDICT_RAW_SCORE  # noqa: PLC0415

        if (
            kwargs.get("validate_features", False)
            or kwargs.get("pred_early_stop", False)
            or kwargs.get("pred_leaf", False)
            or kwargs.get("pred_contrib", False)
            or kwargs.get("pred_interactions", False)
            or not isinstance(X, np.ndarray)
            or X.ndim != 2
            or X.dtype not in (np.float32, np.float64)
            or not (X.flags["C_CONTIGUOUS"] or X.flags["F_CONTIGUOUS"])
        ):
            return None

        nrow, ncol = int(X.shape[0]), int(X.shape[1])
        total_elems = nrow * num_members
        # Guard against INT32 overflow on GPU rank_mean or excessive VRAM pressure for full (N, K) buffers.
        if agg_mode == _AGG_RANK_MEAN and total_elems > 2_147_483_647:
            return None

        start_iter = int(kwargs.get("start_iteration", 0) or 0)
        raw_num_iter = kwargs.get("num_iteration", None)
        if raw_num_iter is None:
            num_iter = strided_bst.best_iteration if strided_bst.best_iteration > 0 else -1
        else:
            num_iter = int(raw_num_iter)
        device_arg = kwargs.get("device", None)
        pred_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k
            not in {
                "device",
                "start_iteration",
                "num_iteration",
                "num_threads",
                "validate_features",
                "pred_leaf",
                "pred_contrib",
                "pred_early_stop",
                "pred_early_stop_freq",
                "pred_early_stop_margin",
                "deterministic",
            }
        }
        if kwargs.get("num_threads", None) is not None:
            pred_kwargs["num_threads"] = kwargs["num_threads"]
        if device_arg == "auto":
            device_arg = None
        chosen_device = strided_bst._predict_device(
            X,
            device_arg,
            pred_kwargs,
            False,
            start_iteration=start_iter,
            num_iteration=num_iter,
            predict_type=_C_API_PREDICT_RAW_SCORE,
        )
        if chosen_device not in ("cuda", "metal") or (chosen_device == "metal" and nrow > 2_147_483_647):
            return None

        dtype_code = _C_API_DTYPE_FLOAT64 if X.dtype == np.float64 else _C_API_DTYPE_FLOAT32
        det_arg = kwargs.get("deterministic", None)
        # Preserve Booster._cuda_predict / _metal_predict default: deterministic=True when device=None auto-routed, else False.
        deterministic = 1 if ((device_arg is None) if det_arg is None else bool(det_arg)) else 0
        param_str = _param_dict_to_str(pred_kwargs)

        w_c = np.ascontiguousarray(weights, dtype=np.float64)
        d_c = np.ascontiguousarray(deltas, dtype=np.float64) if deltas is not None else None
        s_c = np.ascontiguousarray(sigmoids, dtype=np.float64)
        sc_c = np.ascontiguousarray(member_scales, dtype=np.float64) if member_scales is not None else None
        out_shape: Tuple[int, ...] = (nrow, num_members) if agg_mode == _AGG_MEMBERS else (nrow,)
        out = np.empty(out_shape, dtype=np.float64)
        out_len = ctypes.c_int64(0)

        if chosen_device == "metal":
            is_row_major = 1 if X.flags["C_CONTIGUOUS"] else 0
            _safe_call(
                _LIB.FLC_BoosterPredictEnsembleAggMetal(
                    strided_bst._handle,
                    X.ctypes.data_as(ctypes.c_void_p),
                    ctypes.c_int(dtype_code),
                    ctypes.c_int64(nrow),
                    ctypes.c_int32(ncol),
                    ctypes.c_int(is_row_major),
                    ctypes.c_int(start_iter),
                    ctypes.c_int(num_iter),
                    _c_str(param_str),
                    ctypes.c_int(deterministic),
                    ctypes.c_int(agg_mode),
                    ctypes.c_int(1 if (self._is_binary or self._is_soft) else 0),
                    ctypes.c_int(1 if raw_score else 0),
                    w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    d_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if d_c is not None else None,
                    s_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    sc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if sc_c is not None else None,
                    out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ctypes.byref(out_len),
                )
            )
            return out

        # Verify free VRAM can hold the full (N, K) device buffer (plus CUB sort scratch for rank_mean);
        # otherwise fall back cleanly to chunked predict + CPU aggregation instead of OOMing.
        if nrow > 0:
            bytes_per_elem = 80 if agg_mode == _AGG_RANK_MEAN else 16
            required_bytes = total_elems * bytes_per_elem
            _, free_bytes, _ = strided_bst._cost_inputs(start_iter, num_iter, 2, pred_kwargs)
            if free_bytes <= 0.0 or required_bytes > 0.5 * free_bytes:
                return None

        if X.flags["C_CONTIGUOUS"]:
            row_stride, col_stride = ncol, 1
        else:
            row_stride, col_stride = 1, nrow
        _safe_call(
            _LIB.FLC_BoosterPredictEnsembleAggCUDAEx(
                strided_bst._handle,
                X.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_int(dtype_code),
                ctypes.c_int64(nrow),
                ctypes.c_int32(ncol),
                ctypes.c_int64(row_stride),
                ctypes.c_int64(col_stride),
                ctypes.c_int(0),
                ctypes.c_void_p(0),
                ctypes.c_int(start_iter),
                ctypes.c_int(num_iter),
                _c_str(param_str),
                ctypes.c_int(deterministic),
                ctypes.c_int(agg_mode),
                ctypes.c_int(1 if (self._is_binary or self._is_soft) else 0),
                ctypes.c_int(1 if raw_score else 0),
                w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                d_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if d_c is not None else None,
                s_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                sc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if sc_c is not None else None,
                ctypes.c_int(0),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(out_len),
            )
        )
        return out

    def cost_report(self) -> Dict[str, Any]:
        """Return a dictionary of execution, VRAM, padding, and override diagnostics."""
        return dict(self._last_stats)
