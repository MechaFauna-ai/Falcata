# coding: utf-8
"""Batched single-GPU GBDT ensembles and all-folds-at-once GPU cross-validation."""

from __future__ import annotations

import ctypes
import functools
import math
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from .basic import (
    _LIB,
    Booster,
    Dataset,
    FalcataError,
    _c_str,
    _ConfigAliases,
    _param_dict_to_str,
    _safe_call,
)
from .imbalance import (
    _POLICY_ALL,
    _POLICY_BALANCED_ROS,
    _POLICY_BALANCED_RUS,
    _POLICY_BOOTSTRAP,
    _POLICY_FOLD_MASK,
    _POLICY_SUBSAMPLE,
    BalancedROS,
    BalancedRUS,
    Bootstrap,
    Subsample,
    _as_uint8_mult,
    compose_row_mult,
    find_tomek_links,
    prior_odds_shift,
)
from .stacking import RidgeBlender, _ridge_blend_predict

__all__ = [
    "Bags",
    "LogUniform",
    "GroupKFold",
    "Ensemble",
    "merge_boosters",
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

_BINARY_OBJECTIVES = frozenset({"binary", "binary_logloss", "focal", "binary_focal", "focal_loss"})
_FOCAL_OBJECTIVES = frozenset({"focal", "binary_focal", "focal_loss"})


@functools.lru_cache(maxsize=1)
def _immutable_params() -> frozenset[str]:
    return frozenset(
        set().union(
            _ConfigAliases.get("objective"),
            _ConfigAliases.get("boosting"),
            _ConfigAliases.get("use_quantized_grad"),
            _ConfigAliases.get("quant_mode"),
            _ConfigAliases.get("num_grad_quant_bins"),
            _ConfigAliases.get("stochastic_rounding"),
            _ConfigAliases.get("quant_train_renew_leaf"),
            _ConfigAliases.get("deterministic"),
            _ConfigAliases.get("cuda_precision"),
            _ConfigAliases.get("max_bin"),
            _ConfigAliases.get("device_type"),
            _ConfigAliases.get("data_random_seed"),
            _ConfigAliases.get("linear_tree"),
            _ConfigAliases.get("bagging_by_query"),
            _ConfigAliases.get("num_gpu"),
            _ConfigAliases.get("data_sample_strategy"),
            _ConfigAliases.get("reg_sqrt"),
            _ConfigAliases.get("pos_bagging_fraction"),
            _ConfigAliases.get("neg_bagging_fraction"),
            _ConfigAliases.get("forcedsplits_filename"),
        )
    )


@functools.lru_cache(maxsize=1)
def _shape_params() -> frozenset[str]:
    return frozenset(
        set().union(
            _ConfigAliases.get("max_depth"),
            _ConfigAliases.get("num_leaves"),
            _ConfigAliases.get("num_iterations"),
        )
    )


@functools.lru_cache(maxsize=1)
def _work_params() -> frozenset[str]:
    return frozenset(
        set().union(
            _ConfigAliases.get("bagging_fraction"),
            _ConfigAliases.get("feature_fraction"),
        )
    )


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
        uniq, inv, counts = np.unique(self.groups, return_inverse=True, return_counts=True)
        if len(uniq) < self.k:
            raise ValueError(f"Number of unique groups ({len(uniq)}) must be >= k ({self.k})")
        order = np.argsort(-counts, kind="mergesort")
        fold_sizes = np.zeros(self.k, dtype=np.int64)
        group_to_fold = np.empty(len(uniq), dtype=np.uint8)
        for g_idx in order:
            f = int(np.argmin(fold_sizes))
            group_to_fold[g_idx] = f
            fold_sizes[f] += counts[g_idx]
        return group_to_fold[inv]

    def split(self, X: Any = None, y: Any = None, groups: Any = None) -> Iterable[Tuple[np.ndarray, np.ndarray]]:
        """Yield ``(train_indices, valid_indices)`` tuples for each of the ``k`` group folds."""
        fids = self.fold_ids()
        idx = np.arange(len(fids), dtype=np.int64)
        for f in range(self.k):
            mask = fids == f
            yield idx[~mask], idx[mask]


def _classify_override(key: str) -> str:
    if key in _immutable_params():
        return "immutable"
    if key in _shape_params():
        return "shape"
    if key in _work_params():
        return "work"
    return "free"


def _stable_sigmoid(x: np.ndarray) -> np.ndarray:
    pos = x >= 0.0
    out = np.empty_like(x, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_neg = np.exp(x[~pos])
    out[~pos] = exp_neg / (1.0 + exp_neg)
    return out


def _average_normalized_ranks(vals: np.ndarray) -> np.ndarray:
    """Compute tie-averaged ranks normalized to [0, 1] without external dependencies."""
    n = vals.shape[0]
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    order = np.argsort(vals, kind="mergesort")
    sorted_vals = vals[order]
    diff = np.empty(n, dtype=np.bool_)
    diff[0] = True
    diff[1:] = sorted_vals[1:] != sorted_vals[:-1]
    run_starts = np.flatnonzero(diff)
    run_ends = np.empty_like(run_starts)
    run_ends[:-1] = run_starts[1:]
    run_ends[-1] = n
    avg_pos = 0.5 * (run_starts + run_ends - 1)
    run_lengths = run_ends - run_starts
    sorted_ranks = np.repeat(avg_pos, run_lengths) / float(n - 1)
    r = np.empty(n, dtype=np.float64)
    r[order] = sorted_ranks
    return r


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
    fold_ids: Optional[np.ndarray],
    base_row_mult: Optional[np.ndarray],
    shared_feature_sampling: bool,
    num_boost_round: int,
    early_stopping_rounds: int,
    early_stopping_mode: int,
    return_oof: bool,
    oof_raw_score: bool,
    valid_metric_kind: int,
) -> Dict[str, Any]:
    """Invoke FLC_EnsembleTrainCUDA and wrap outputs as Python objects."""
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

    max_iters = max([num_boost_round] + [m for m in member_max_iterations if m > 0])
    out_handles = (ctypes.c_void_p * k)()
    out_best_iters = (ctypes.c_int * k)()
    out_global_best = ctypes.c_int(0)
    out_completed = ctypes.c_int(0)
    out_train_priors = (ctypes.c_double * k)()

    valid_metrics_buf: Optional[np.ndarray] = None
    valid_metrics_ptr: Any = None
    if fold_ids is not None:
        valid_metrics_buf = np.empty((max_iters, k), dtype=np.float64)
        valid_metrics_ptr = valid_metrics_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    oof_buf: Optional[np.ndarray] = None
    oof_ptr: Any = None
    if fold_ids is not None and return_oof:
        oof_buf = np.empty(num_data, dtype=np.float64)
        oof_ptr = oof_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    stats_ints = (ctypes.c_int * 7)()
    stats_doubles = (ctypes.c_double * 3)()

    _safe_call(
        _LIB.FLC_EnsembleTrainCUDA(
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
            fold_ptr,
            base_rm_ptr,
            ctypes.c_int(1 if shared_feature_sampling else 0),
            ctypes.c_int(num_boost_round),
            ctypes.c_int(early_stopping_rounds),
            ctypes.c_int(early_stopping_mode),
            ctypes.c_int(1 if return_oof else 0),
            ctypes.c_int(1 if oof_raw_score else 0),
            ctypes.c_int(valid_metric_kind),
            out_handles,
            out_best_iters,
            ctypes.byref(out_global_best),
            ctypes.byref(out_completed),
            valid_metrics_ptr,
            oof_ptr,
            out_train_priors,
            stats_ints,
            stats_doubles,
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
    }


def merge_boosters(
    boosters: Sequence[Booster],
    *,
    weights: Optional[Sequence[float]] = None,
    num_iterations: Optional[Sequence[int]] = None,
    use_best_iteration: bool = True,
    strided_members: bool = False,
) -> Booster:
    """Merge K single-output GBDT boosters into one Booster (margin_mean or strided per-member).

    When ``num_iterations`` is omitted and ``use_best_iteration=True`` (the default), any member with
    ``best_iteration > 0`` is truncated to its ``best_iteration`` trees so merged predictions match
    each early-stopped booster's default ``predict()`` output.
    """
    k = len(boosters)
    if k == 0:
        raise ValueError("boosters must be non-empty")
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
    _safe_call(
        _LIB.FLC_EnsembleMergeBoosters(
            handles,
            ctypes.c_int(k),
            w_arr,
            niters_ptr,
            ctypes.c_int(1 if strided_members else 0),
            ctypes.byref(out_handle),
        )
    )
    merged = Booster._from_handle(out_handle)
    if merged_pandas_categorical is not None:
        merged.pandas_categorical = merged_pandas_categorical
    return merged


class Ensemble:
    """Batched single-GPU GBDT ensemble trainer & predictor sharing one immutable Dataset."""

    def __init__(
        self,
        params: Dict[str, Any],
        members: Union[Bags, int] = 4,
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
        self.params.setdefault("device_type", "cuda")
        if num_boost_round is None:
            param_rounds = _get_param_by_aliases(self.params, "num_iterations", 100)
            resolved_rounds = int(param_rounds)
        else:
            resolved_rounds = int(num_boost_round)
        if resolved_rounds <= 0:
            raise ValueError(f"num_boost_round must be > 0, got {resolved_rounds}")
        self.members_spec = Bags(k=members) if isinstance(members, int) else members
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
        self._merged_margin_cache: Dict[bool, Booster] = {}
        self._merged_strided_cache: Dict[bool, Booster] = {}
        self._last_stats: Dict[str, Any] = {}
        obj_raw = _get_param_by_aliases(self.params, "objective", "regression")
        obj_str = str(obj_raw).lower()
        self._is_binary: bool = obj_str in _BINARY_OBJECTIVES
        self._is_focal: bool = obj_str in _FOCAL_OBJECTIVES or float(self.params.get("focal_gamma", 0.0)) > 0.0
        self._sigmoid: float = float(_get_param_by_aliases(self.params, "sigmoid", 1.0))
        self._member_sigmoids: List[float] = []
        self.member_weights_: Optional[np.ndarray] = None
        self.weight_intercept_: float = 0.0
        self.kept_indices_: Optional[np.ndarray] = None
        self.dropped_indices_: Optional[np.ndarray] = None
        self.ridge_blender_: Optional[RidgeBlender] = None
        self._weight_space: Optional[str] = None

    @classmethod
    def from_template(
        cls,
        name: str = "diverse_ensemble@v1",
        *,
        task: str = "binary",
        k: Optional[int] = None,
        device: str = "cuda",
        base_seed: int = 42,
        subsample: Optional[float] = None,
        num_boost_round: Optional[int] = None,
        params: Optional[Dict[str, Any]] = None,
        overrides: Optional[Dict[str, Sequence[Any]]] = None,
        feature_sampling: str = "per_member",
        pack: str = "bucketed",
    ) -> "Ensemble":
        """Construct an :class:`Ensemble` from a versioned heterogeneous ensemble recipe."""
        from .templates import get_ensemble_recipe  # noqa: PLC0415

        recipe = get_ensemble_recipe(
            name=name,
            task=task,
            k=k,
            device=device,
            base_seed=base_seed,
            subsample=subsample,
            num_boost_round=num_boost_round,
            params=params,
            overrides=overrides,
            feature_sampling=feature_sampling,
            pack=pack,
        )
        return cls(
            params=recipe.params,
            members=recipe.members,
            overrides=recipe.overrides,
            feature_sampling=recipe.feature_sampling,
            pack=recipe.pack,
            num_boost_round=recipe.num_boost_round,
        )

    def _resolve_overrides(self) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
        k = self.members_spec.k
        rng = np.random.default_rng(self.members_spec.base_seed)
        per_member: List[Dict[str, Any]] = [{} for _ in range(k)]
        classes: Dict[str, str] = {}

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

        # Seed policy
        base_seed = self.members_spec.base_seed
        for i in range(k):
            s = base_seed if self.members_spec.seeds == "shared" else (base_seed + i)
            per_member[i].setdefault("bagging_seed", s)
            per_member[i].setdefault("extra_seed", s)
            if self.feature_sampling == "per_member":
                per_member[i].setdefault("feature_fraction_seed", s)
            else:
                per_member[i].setdefault("feature_fraction_seed", base_seed)
        return per_member, classes

    def _resolve_valid_metric_kind(self, require_supported: bool = False) -> int:
        metric_param = _get_param_by_aliases(self.params, "metric", None)
        kind: Optional[int] = None
        if metric_param is not None:
            m_list = [metric_param] if isinstance(metric_param, str) else list(metric_param)
            if len(m_list) > 1:
                if require_supported:
                    raise ValueError(f"Ensemble fold validation supports at most one metric, got {m_list!r}")
            elif len(m_list) == 1:
                m0 = str(m_list[0]).lower()
                if m0 == "":
                    pass
                elif not self._is_binary and m0 in ("rmse", "l2_root", "root_mean_squared_error"):
                    kind = _VALID_METRIC_RMSE
                elif not self._is_binary and m0 in ("l2", "regression", "regression_l2", "mse", "mean_squared_error"):
                    kind = _VALID_METRIC_L2
                elif self._is_binary and m0 in ("binary_focal", "focal", "focal_loss"):
                    kind = _VALID_METRIC_BINARY_FOCAL
                elif self._is_binary and m0 in ("binary_logloss", "binary"):
                    kind = _VALID_METRIC_BINARY_LOGLOSS
                elif require_supported:
                    supported = "binary_logloss, binary_focal" if self._is_binary else "l2, rmse"
                    raise ValueError(
                        f"Ensemble fold validation does not support metric={m0!r} "
                        f"(supported for this objective: {supported})"
                    )
        if kind is None:
            if self._is_focal:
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
        base_row_mult: Optional[np.ndarray] = None,
        early_stopping_rounds: int = 0,
        early_stopping_mode: str = "per_fold",
        return_oof: bool = False,
        oof_raw_score: bool = False,
    ) -> "Ensemble":
        """Train all K ensemble members concurrently on one shared GPU Dataset."""
        if early_stopping_mode not in ("per_fold", "mean"):
            raise ValueError(f"early_stopping_mode must be 'per_fold' or 'mean', got {early_stopping_mode!r}")
        if early_stopping_rounds == 0:
            param_es = _get_param_by_aliases(self.params, "early_stopping_round", 0)
            if param_es:
                early_stopping_rounds = int(param_es)
        if early_stopping_rounds > 0 and fold_ids is None:
            raise ValueError("early_stopping_rounds > 0 requires fold_ids for held-out validation evaluation.")
        if return_oof and fold_ids is None:
            raise ValueError("return_oof=True requires fold_ids.")
        if fold_ids is not None and self.members_spec.rows is not None:
            raise ValueError("Cannot combine fold_ids with Bags(rows=...); set rows=None when using fold_ids.")

        tomek_removed = 0
        tomek_ms = 0.0
        effective_base_mult: Optional[np.ndarray] = (
            _as_uint8_mult(base_row_mult, name="base_row_mult") if base_row_mult is not None else None
        )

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
            train_set = X._update_params(self.params).construct()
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
            train_set = Dataset(X, label=y, params=self.params, free_raw_data=True).construct()

        if train_set.get_init_score() is not None:
            raise FalcataError("Ensemble.fit does not support Dataset init_score.")

        rounds = self.num_boost_round if num_boost_round is None else int(num_boost_round)
        if rounds <= 0:
            raise ValueError(f"num_boost_round must be > 0, got {rounds}")
        per_member_ov, override_classes = self._resolve_overrides()
        k = self.members_spec.k
        num_data = train_set.num_data()

        fold_arr: Optional[np.ndarray] = None
        if fold_ids is not None:
            fold_arr = _as_uint8_mult(fold_ids, name="fold_ids")
            if fold_arr.shape[0] != num_data:
                raise ValueError(f"fold_ids length ({fold_arr.shape[0]}) != num_data ({num_data})")
            n_folds = int(fold_arr.max()) + 1 if fold_arr.size > 0 else 0
            if n_folds != k:
                raise ValueError(f"fold_ids defines {n_folds} folds (0..{n_folds - 1}), but Bags.k={k}")
            counts = np.bincount(fold_arr, minlength=k)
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

        resolved_rus_ratio: Optional[float] = None
        if isinstance(self.members_spec.rows, BalancedRUS):
            active_labels = labels_arr[effective_base_mult > 0] if effective_base_mult is not None else labels_arr
            resolved_rus_ratio = self.members_spec.rows.resolve_ratio(active_labels)

        row_policies: List[int] = []
        m_fold_ids: List[int] = []
        row_params: List[float] = []
        row_stoch: List[int] = []
        m_seeds: List[int] = []
        m_max_iters: List[int] = []
        member_sigmoids: List[float] = []

        for i in range(k):
            if fold_arr is not None:
                row_policies.append(_POLICY_FOLD_MASK)
                m_fold_ids.append(i)
                row_params.append(1.0)
                row_stoch.append(1)
            elif isinstance(self.members_spec.rows, Bootstrap):
                row_policies.append(_POLICY_BOOTSTRAP)
                m_fold_ids.append(-1)
                row_params.append(1.0)
                row_stoch.append(1)
            elif isinstance(self.members_spec.rows, Subsample):
                row_policies.append(_POLICY_SUBSAMPLE)
                m_fold_ids.append(-1)
                row_params.append(float(self.members_spec.rows.fraction))
                row_stoch.append(1)
            elif isinstance(self.members_spec.rows, BalancedRUS):
                row_policies.append(_POLICY_BALANCED_RUS)
                m_fold_ids.append(-1)
                row_params.append(float(resolved_rus_ratio if resolved_rus_ratio is not None else 1.0))
                row_stoch.append(1)
            elif isinstance(self.members_spec.rows, BalancedROS):
                row_policies.append(_POLICY_BALANCED_ROS)
                m_fold_ids.append(-1)
                row_params.append(float(self.members_spec.rows.ratio))
                row_stoch.append(1 if self.members_spec.rows.stochastic else 0)
            else:
                row_policies.append(_POLICY_ALL)
                m_fold_ids.append(-1)
                row_params.append(1.0)
                row_stoch.append(1)
            m_seeds.append(
                self.members_spec.base_seed
                if self.members_spec.seeds == "shared"
                else (self.members_spec.base_seed + i)
            )
            mi_val = _get_param_by_aliases(per_member_ov[i], "num_iterations", -1)
            for alias in _ConfigAliases.get("num_iterations"):
                per_member_ov[i].pop(alias, None)
            m_max_iters.append(int(mi_val))
            member_sigmoids.append(float(_get_param_by_aliases(per_member_ov[i], "sigmoid", self._sigmoid)))

        # Optional cost-bucketed packing: order members by (max_iters, num_leaves, max_depth)
        # so concurrent waves have homogeneous tree shapes, then un-permute results to original order.
        order = list(range(k))
        if self.pack == "bucketed" and k > 1:
            base_leaves = int(self.params.get("num_leaves", 31))
            base_depth = int(self.params.get("max_depth", -1))
            order.sort(
                key=lambda idx: (
                    m_max_iters[idx] if m_max_iters[idx] > 0 else rounds,
                    int(per_member_ov[idx].get("num_leaves", base_leaves)),
                    int(per_member_ov[idx].get("max_depth", base_depth)),
                    idx,
                )
            )

        es_mode_int = _ES_NONE
        if early_stopping_rounds > 0:
            es_mode_int = _ES_MEAN if early_stopping_mode == "mean" else _ES_PER_FOLD

        valid_metric_kind = self._resolve_valid_metric_kind(require_supported=fold_arr is not None)

        res = _run_ensemble_train_cuda(
            train_set=train_set,
            base_params=self.params,
            member_overrides=[per_member_ov[i] for i in order],
            member_row_policies=[row_policies[i] for i in order],
            member_fold_ids=[m_fold_ids[i] for i in order],
            member_row_params=[row_params[i] for i in order],
            member_row_stochastic=[row_stoch[i] for i in order],
            member_seeds=[m_seeds[i] for i in order],
            member_max_iterations=[m_max_iters[i] for i in order],
            fold_ids=fold_arr,
            base_row_mult=effective_base_mult,
            shared_feature_sampling=(self.feature_sampling == "shared_per_iter"),
            num_boost_round=rounds,
            early_stopping_rounds=early_stopping_rounds,
            early_stopping_mode=es_mode_int,
            return_oof=return_oof,
            oof_raw_score=oof_raw_score,
            valid_metric_kind=valid_metric_kind,
        )

        # Un-permute outputs back to original member order 0..k-1.
        inv_order = [0] * k
        for pos, orig_idx in enumerate(order):
            inv_order[orig_idx] = pos

        self.boosters_ = [res["boosters"][inv_order[i]] for i in range(k)]
        self.member_overrides_ = per_member_ov
        self.best_iterations_ = [res["best_iterations"][inv_order[i]] for i in range(k)]
        self.train_priors_ = [res["member_train_priors"][inv_order[i]] for i in range(k)]
        self._member_sigmoids = member_sigmoids
        self.global_best_iteration_ = res["global_best_iteration"]
        if res["valid_metrics"] is not None:
            self.valid_metrics_ = res["valid_metrics"][:, inv_order]
        else:
            self.valid_metrics_ = None
        self.oof_predictions_ = res["oof_predictions"]
        self._merged_margin_cache.clear()
        self._merged_strided_cache.clear()
        self.clear_weights()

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

    def clear_weights(self) -> "Ensemble":
        """Reset any learned Ridge ensemble weights back to uniform equal-weight averaging."""
        self.member_weights_ = None
        self.weight_intercept_ = 0.0
        self.kept_indices_ = None
        self.dropped_indices_ = None
        self.ridge_blender_ = None
        self._weight_space = None
        self._merged_margin_cache.clear()
        return self

    def fit_weights_from_predictions(
        self,
        member_predictions: np.ndarray,
        y: np.ndarray,
        *,
        alphas: Optional[Union[float, Sequence[float]]] = None,
        non_negative: bool = True,
        min_weight: float = 0.01,
        fit_intercept: bool = False,
        normalize_weights: Optional[bool] = None,
        space: str = "auto",
        sample_weight: Optional[np.ndarray] = None,
        cv: int = 5,
        device: str = "auto",
    ) -> "Ensemble":
        """Fit Ridge weights and prune low-weight members from precomputed ``(N, K)`` predictions.

        Useful for blending out-of-fold or held-out validation predictions produced by diverse
        ensemble members. Learned weights are automatically used by subsequent :meth:`predict`
        and :meth:`to_booster` calls (with pruned members omitted from the merged booster).
        """
        if not self.boosters_:
            raise FalcataError("Ensemble has not been fitted yet.")
        k = len(self.boosters_)
        P = np.asarray(member_predictions, dtype=np.float64)
        if P.ndim != 2 or P.shape[1] != k:
            raise ValueError(f"member_predictions must have shape (N, {k}), got {P.shape}")
        if space not in ("auto", "margin", "prob"):
            raise ValueError(f"space must be 'auto', 'margin', or 'prob', got {space!r}")
        resolved_space = ("prob" if self._is_binary else "margin") if space == "auto" else space
        if resolved_space == "prob" and not self._is_binary:
            raise ValueError("space='prob' is only valid for binary/focal ensembles.")

        norm = (
            (resolved_space == "prob" and not fit_intercept) if normalize_weights is None else bool(normalize_weights)
        )
        blender = RidgeBlender(
            alphas=alphas,
            non_negative=non_negative,
            min_weight=min_weight,
            fit_intercept=fit_intercept,
            normalize_weights=norm,
            cv=cv,
            device=device,
        ).fit(P, y, sample_weight=sample_weight)

        self.ridge_blender_ = blender
        self.member_weights_ = blender.weights_.copy() if blender.weights_ is not None else None
        self.weight_intercept_ = float(blender.intercept_)
        self.kept_indices_ = blender.kept_indices_.copy() if blender.kept_indices_ is not None else None
        self.dropped_indices_ = blender.dropped_indices_.copy() if blender.dropped_indices_ is not None else None
        self._weight_space = resolved_space
        self._merged_margin_cache.clear()
        return self

    def fit_weights(
        self,
        X_val: Any,
        y_val: np.ndarray,
        *,
        alphas: Optional[Union[float, Sequence[float]]] = None,
        non_negative: bool = True,
        min_weight: float = 0.01,
        fit_intercept: bool = False,
        normalize_weights: Optional[bool] = None,
        space: str = "auto",
        sample_weight: Optional[np.ndarray] = None,
        cv: int = 5,
        device: str = "auto",
        use_best_iteration: bool = True,
        **predict_kwargs: Any,
    ) -> "Ensemble":
        """Fit lightweight Ridge meta-weights on held-out ``(X_val, y_val)`` to weight and prune members.

        Computes all ``(N_val, K)`` member predictions in one strided predictor pass, selects the
        optimal L2 regularization strength via ``cv``-fold Gram-matrix cross-validation in C++ / CUDA,
        drops members whose relative weight falls below ``min_weight``, and refits on the kept subset.
        """
        if not self.boosters_:
            raise FalcataError("Ensemble has not been fitted yet.")
        if space not in ("auto", "margin", "prob"):
            raise ValueError(f"space must be 'auto', 'margin', or 'prob', got {space!r}")
        resolved_space = ("prob" if self._is_binary else "margin") if space == "auto" else space
        if resolved_space == "prob" and not self._is_binary:
            raise ValueError("space='prob' is only valid for binary/focal ensembles.")

        member_preds = self.predict(
            X_val,
            members=True,
            raw_score=(resolved_space == "margin"),
            use_best_iteration=use_best_iteration,
            **predict_kwargs,
        )
        return self.fit_weights_from_predictions(
            member_preds,
            y_val,
            alphas=alphas,
            non_negative=non_negative,
            min_weight=min_weight,
            fit_intercept=fit_intercept,
            normalize_weights=normalize_weights,
            space=resolved_space,
            sample_weight=sample_weight,
            cv=cv,
            device=device,
        )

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
    ) -> Booster:
        """Export the fitted ensemble as a single merged ``Booster``.

        When Ridge weights have been fitted via :meth:`fit_weights` and ``weights`` is omitted,
        only the kept (non-zero weight) members are merged with their learned Ridge weights,
        eliminating pruned members' trees from the exported model.
        """
        if not self.boosters_:
            raise FalcataError("Ensemble has not been fitted yet.")
        niters = self._effective_num_iterations(use_best_iteration)
        if aggregate == "margin_mean":
            if weights is None and self.member_weights_ is not None:
                if self._weight_space == "prob":
                    raise FalcataError(
                        "to_booster(aggregate='margin_mean') cannot export probability-space weights "
                        "fitted with space='prob' because a merged Booster combines raw margins "
                        "(sigmoid(sum(w * margin)) != sum(w * sigmoid(margin))). Refit weights with "
                        "space='margin' or pass explicit weights."
                    )
                if abs(self.weight_intercept_) > 1e-12:
                    raise FalcataError(
                        "to_booster() cannot represent a nonzero weight_intercept_; refit weights with "
                        "fit_intercept=False or pass explicit weights."
                    )
                kept = (
                    self.kept_indices_
                    if self.kept_indices_ is not None
                    else np.flatnonzero(np.abs(self.member_weights_) > 0.0)
                )
                if kept.size == 0:
                    raise FalcataError("to_booster() cannot export an ensemble with zero kept members.")
                kept_idx = [int(i) for i in kept]
                kept_boosters = [self.boosters_[i] for i in kept_idx]
                kept_weights = [float(self.member_weights_[i]) for i in kept_idx]
                kept_niters = [niters[i] for i in kept_idx] if niters is not None else None
                return merge_boosters(
                    kept_boosters,
                    weights=kept_weights,
                    num_iterations=kept_niters,
                    use_best_iteration=use_best_iteration,
                    strided_members=False,
                )
            return merge_boosters(
                self.boosters_,
                weights=weights,
                num_iterations=niters,
                use_best_iteration=use_best_iteration,
                strided_members=False,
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
        aggregate: Optional[str] = None,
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
        use_learned_weights = weights is None and self.member_weights_ is not None
        if aggregate is None:
            resolved_agg = (
                "prob_mean"
                if (use_learned_weights and self._weight_space == "prob" and not raw_score)
                else "margin_mean"
            )
        else:
            resolved_agg = aggregate

        if use_learned_weights and not members:
            if self._weight_space == "prob" and (raw_score or resolved_agg != "prob_mean"):
                raise ValueError(
                    "Learned weights were fitted in space='prob' and cannot be applied to margin/raw_score "
                    "aggregation; refit with space='margin', pass explicit weights, or call clear_weights()."
                )
            if self._weight_space == "margin" and resolved_agg == "prob_mean":
                raise ValueError(
                    "Learned weights were fitted in space='margin' and cannot be applied to aggregate='prob_mean'; "
                    "refit with space='prob', pass explicit weights, or call clear_weights()."
                )

        intercept = self.weight_intercept_ if use_learned_weights else 0.0
        if weights is None:
            w_arr = (
                self.member_weights_.copy()
                if self.member_weights_ is not None
                else np.full(k, 1.0 / k, dtype=np.float64)
            )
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
        if (kwargs.get("pred_leaf") or kwargs.get("pred_contrib")) and (
            has_iter_range or members or resolved_agg != "margin_mean" or abs(intercept) > 1e-12 or recalibrate_prior
        ):
            raise ValueError(
                "pred_leaf and pred_contrib are not supported with members=True, non-margin aggregation, "
                "per-member iteration ranges, nonzero weight_intercept_, or recalibrate_prior=True; "
                "use to_booster().predict(...) instead."
            )

        if not members and resolved_agg == "margin_mean":
            if self._is_binary and len(set(self._member_sigmoids)) > 1:
                raise FalcataError(
                    "aggregate='margin_mean' requires all binary/focal members to share the same sigmoid; "
                    "use aggregate='prob_mean' or members=True instead."
                )
            has_nonzero_weights = bool(np.any(np.abs(w_arr) > 0.0))
            if not has_iter_range and has_nonzero_weights:
                if weights is None:
                    bst = self._merged_margin_cache.get(use_best_iteration)
                    if bst is None:
                        if use_learned_weights:
                            kept = (
                                self.kept_indices_
                                if self.kept_indices_ is not None
                                else np.flatnonzero(np.abs(w_arr) > 0.0)
                            )
                            kept_idx = [int(i) for i in kept]
                            bst = merge_boosters(
                                [self.boosters_[i] for i in kept_idx],
                                weights=[float(w_arr[i]) for i in kept_idx],
                                num_iterations=[niters[i] for i in kept_idx] if niters is not None else None,
                                use_best_iteration=use_best_iteration,
                                strided_members=False,
                            )
                        else:
                            bst = merge_boosters(
                                self.boosters_,
                                weights=None,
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
                if deltas is None and abs(intercept) <= 1e-12:
                    return np.asarray(bst.predict(X, raw_score=raw_score, **kwargs))
                raw_margin = np.asarray(bst.predict(X, raw_score=True, **kwargs), dtype=np.float64)
                shift = intercept + (float(np.dot(w_arr, deltas)) if deltas is not None else 0.0)
                shifted = raw_margin + shift
                return (
                    shifted
                    if (raw_score or not self._is_binary)
                    else _stable_sigmoid(self._member_sigmoids[0] * shifted)
                )

        # Per-member raw margins in one single strided predictor pass -> shape (N, K)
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
        raw_mat = np.asarray(strided_bst.predict(X, raw_score=True, **kwargs), dtype=np.float64)
        if raw_mat.ndim == 1:
            raw_mat = raw_mat.reshape(-1, k)
        if deltas is not None:
            raw_mat = raw_mat + deltas[None, :]

        if members:
            return _stable_sigmoid(raw_mat * sigmoids[None, :]) if (not raw_score and self._is_binary) else raw_mat

        if resolved_agg == "margin_mean":
            margin = _ridge_blend_predict(raw_mat, w_arr, intercept)
            out = margin if (raw_score or not self._is_binary) else _stable_sigmoid(self._member_sigmoids[0] * margin)
        elif resolved_agg == "prob_mean":
            probs = _stable_sigmoid(raw_mat * sigmoids[None, :]) if self._is_binary else raw_mat
            out = _ridge_blend_predict(probs, w_arr, intercept)
        elif resolved_agg == "rank_mean":
            ranks = np.empty_like(raw_mat)
            for j in range(k):
                ranks[:, j] = _average_normalized_ranks(raw_mat[:, j])
            out = _ridge_blend_predict(ranks, w_arr, 0.0)
        else:
            raise ValueError(
                f"Unsupported aggregate={resolved_agg!r}; expected 'margin_mean', 'prob_mean', or 'rank_mean'"
            )
        return out

    def cost_report(self) -> Dict[str, Any]:
        """Return a dictionary of execution, VRAM, padding, and override diagnostics."""
        return dict(self._last_stats)
