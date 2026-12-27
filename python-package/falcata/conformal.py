# coding: utf-8
"""Native C++ Conformal Prediction (Split, Normalized, CQR, CV+/Jackknife+, NexCP, LAC/APS/RAPS)."""

import ctypes
import numbers
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from .basic import _LIB, Booster, Dataset, FalcataError, _safe_call
from .engine import CVBooster, cv

__all__ = [
    "ConformalRegressor",
    "ConformalClassifier",
    "conformal_quantile",
    "conformal_regression_metrics",
    "conformal_classification_metrics",
    "conformal_group_coverage",
]

_REG_MODE_MAP: Dict[str, int] = {
    "split": 0,
    "normalized": 1,
    "cqr": 2,
    "cqr_r": 3,
}

_CV_PLUS_BASE_MODE: Dict[str, int] = {
    "cv_plus": 0,
    "normalized_cv_plus": 1,
    "cqr_cv_plus": 2,
    "cqr_r_cv_plus": 3,
}

_CLS_MODE_MAP: Dict[str, int] = {
    "lac": 0,
    "score": 0,
    "aps": 1,
    "raps": 2,
}

_UQ_OBJECTIVES = frozenset({"rmse_with_uncertainty", "rmsewithuncertainty", "gaussian_nll"})
_MULTI_QUANTILE_OBJECTIVES = frozenset({"multi_quantile", "multiquantile", "quantile_multi"})


def _as_f64_1d(arr: Any, name: str) -> np.ndarray:
    out = np.require(np.asarray(arr), dtype=np.float64, requirements=["C", "A"])
    if out.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {out.shape}")
    return out


def _as_f64_2d(arr: Any, name: str) -> np.ndarray:
    out = np.require(np.asarray(arr), dtype=np.float64, requirements=["C", "A"])
    if out.ndim != 2:
        raise ValueError(f"{name} must be 2-D, got shape {out.shape}")
    return out


def _as_i32_1d(arr: Any, name: str, *, allow_integral_float: bool = False) -> np.ndarray:
    raw = np.asarray(arr)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {raw.shape}")
    if raw.dtype == np.bool_:
        raise ValueError(f"{name} must have an integer dtype, got bool")
    if np.issubdtype(raw.dtype, np.floating):
        if not allow_integral_float:
            raise ValueError(f"{name} must have an integer dtype, got {raw.dtype}")
        if raw.size > 0:
            if not np.all(np.isfinite(raw)) or not np.all(raw == np.floor(raw)):
                raise ValueError(f"{name} float values must all be finite exact integers")
            i32 = np.iinfo(np.int32)
            if float(raw.min()) < i32.min or float(raw.max()) > i32.max:
                raise ValueError(f"{name} values must fit in int32")
        return np.require(raw.astype(np.int32), dtype=np.int32, requirements=["C", "A"])
    if not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"{name} must have an integer dtype, got {raw.dtype}")
    if raw.size > 0:
        i32 = np.iinfo(np.int32)
        if int(raw.min()) < i32.min or int(raw.max()) > i32.max:
            raise ValueError(f"{name} values must fit in int32")
    return np.require(raw, dtype=np.int32, requirements=["C", "A"])


def _double_ptr(arr: Optional[np.ndarray]) -> Any:
    if arr is None:
        return ctypes.c_void_p(0)
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _resolve_weights(
    n: int,
    sample_weight: Optional[Any],
    decay: Optional[float],
) -> Optional[np.ndarray]:
    if sample_weight is not None and decay is not None:
        raise ValueError("Specify at most one of sample_weight or decay, not both.")
    if decay is not None:
        rho = float(decay)
        if not np.isfinite(rho) or rho <= 0.0 or rho > 1.0:
            raise ValueError(f"decay must be finite and in (0, 1], got {decay}")
        if rho == 1.0:
            return None
        out_w = np.empty(n, dtype=np.float64)
        _safe_call(
            _LIB.FLC_ConformalExpDecayWeights(
                ctypes.c_int64(n),
                ctypes.c_double(rho),
                _double_ptr(out_w),
            )
        )
        return out_w
    if sample_weight is None:
        return None
    w = _as_f64_1d(sample_weight, "sample_weight").copy()
    if w.shape[0] != n:
        raise ValueError(f"sample_weight length ({w.shape[0]}) must match n ({n})")
    return w


def _expand_binary_probs(probs: Any, name: str = "probs") -> np.ndarray:
    raw = np.asarray(probs, dtype=np.float64)
    if not np.all(np.isfinite(raw)):
        raise ValueError(f"{name} contains non-finite values.")
    if raw.ndim == 1:
        if np.any(raw < -1e-6) or np.any(raw > 1.0 + 1e-6):
            raise ValueError(f"{name} binary probabilities must lie in [0, 1].")
        p1 = np.clip(raw, 0.0, 1.0)
        return np.require(np.column_stack([1.0 - p1, p1]), dtype=np.float64, requirements=["C", "A"])
    if raw.ndim == 2:
        if raw.shape[1] == 1:
            p1 = raw[:, 0]
            if np.any(p1 < -1e-6) or np.any(p1 > 1.0 + 1e-6):
                raise ValueError(f"{name} binary probabilities must lie in [0, 1].")
            p1_c = np.clip(p1, 0.0, 1.0)
            return np.require(np.column_stack([1.0 - p1_c, p1_c]), dtype=np.float64, requirements=["C", "A"])
        return np.require(raw, dtype=np.float64, requirements=["C", "A"])
    raise ValueError(f"{name} must be 1-D (binary) or 2-D [n, C], got shape {raw.shape}")


def _booster_objective_name(model: Any) -> Optional[str]:
    if not isinstance(model, Booster):
        return None
    params = getattr(model, "params", None)
    if not isinstance(params, dict):
        return None
    for key in ("objective", "objective_type", "app", "application", "loss"):
        val = params.get(key)
        if isinstance(val, str):
            return val.strip().lower()
    return None


def _booster_quantile_alphas(model: Any) -> Optional[List[float]]:
    params = getattr(model, "params", None) if isinstance(model, Booster) else None
    raw = params.get("quantile_alpha") if isinstance(params, dict) else None
    if isinstance(raw, str):
        items: Sequence[Any] = [p.strip() for p in raw.split(",") if p.strip()]
    elif isinstance(raw, (list, tuple, np.ndarray)):
        items = list(raw)
    else:
        return None
    try:
        return [float(x) for x in items]
    except (TypeError, ValueError):
        return None


def _validate_quantile_columns(
    quantile_columns: Optional[Tuple[int, int]],
    ncol: int,
    model: Any = None,
) -> Tuple[int, int]:
    if quantile_columns is not None:
        if len(quantile_columns) != 2:
            raise ValueError(f"quantile_columns must be a 2-tuple (lo_col, hi_col), got {quantile_columns!r}")
        lo_col, hi_col = quantile_columns
        for nm, val in (("lo_col", lo_col), ("hi_col", hi_col)):
            if isinstance(val, bool) or not isinstance(val, numbers.Integral):
                raise TypeError(f"quantile_columns {nm} must be an integer, got {type(val).__name__}")
            if int(val) < 0 or int(val) >= ncol:
                raise ValueError(f"quantile_columns {nm}={val} out of range [0, {ncol})")
        if int(lo_col) == int(hi_col):
            raise ValueError(f"quantile_columns must specify two distinct columns, got {quantile_columns!r}")
        return int(lo_col), int(hi_col)

    alphas = _booster_quantile_alphas(model)
    if alphas is not None and len(alphas) == ncol:
        lo_col = int(np.argmin(alphas))
        hi_col = int(np.argmax(alphas))
        if lo_col != hi_col:
            return lo_col, hi_col
    return 0, ncol - 1


def _validate_cv_folds(
    folds: Any,
    n: int,
    nfold: int,
    shuffle: bool,
    seed: int,
    y_cal: np.ndarray,
    groups: Optional[Any] = None,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """Validate and materialize strict non-overlapping CV+ fold partitions."""
    if n < 2:
        raise ValueError(f"CV+ requires at least 2 calibration rows, got n={n}")

    raw_folds: List[Tuple[Any, Any]]
    if folds is None:
        if isinstance(nfold, bool) or not isinstance(nfold, numbers.Integral):
            raise TypeError(f"nfold must be an integer, got {type(nfold).__name__}")
        nfold_i = int(nfold)
        if nfold_i < 2 or nfold_i > n:
            raise ValueError(f"nfold must satisfy 2 <= nfold <= n ({n}), got {nfold_i}")
        rng = np.random.default_rng(seed)
        idx = np.arange(n, dtype=np.int32)
        if shuffle:
            rng.shuffle(idx)
        chunks = np.array_split(idx, nfold_i)
        raw_folds = [
            (np.concatenate([chunks[j] for j in range(nfold_i) if j != k]).astype(np.int32), chunks[k].astype(np.int32))
            for k in range(nfold_i)
        ]
    elif hasattr(folds, "split"):
        if groups is not None:
            raw_folds = list(folds.split(np.zeros((n, 1)), y_cal, groups))
        else:
            raw_folds = list(folds.split(np.zeros((n, 1)), y_cal))
    else:
        raw_folds = list(folds)

    if len(raw_folds) < 2:
        raise ValueError(f"CV+ requires at least 2 folds, got {len(raw_folds)}")

    fold_list: List[Tuple[np.ndarray, np.ndarray]] = []
    fold_ids = np.full(n, -1, dtype=np.int32)
    val_counts = np.zeros(n, dtype=np.int32)

    for k, pair in enumerate(raw_folds):
        if len(pair) != 2:
            raise ValueError(f"Fold {k} must be a (train_idx, val_idx) pair")
        tr_idx = _as_i32_1d(pair[0], f"fold[{k}].train_idx")
        va_idx = _as_i32_1d(pair[1], f"fold[{k}].val_idx")
        if tr_idx.size == 0 or va_idx.size == 0:
            raise ValueError(f"Fold {k} has empty train ({tr_idx.size}) or validation ({va_idx.size}) indices")
        if int(tr_idx.min()) < 0 or int(tr_idx.max()) >= n:
            raise ValueError(f"Fold {k} train_idx out of bounds [0, {n})")
        if int(va_idx.min()) < 0 or int(va_idx.max()) >= n:
            raise ValueError(f"Fold {k} val_idx out of bounds [0, {n})")
        # Uniqueness within train & val, disjointness, and exact complement check
        seen = np.zeros(n, dtype=np.uint8)
        if np.unique(tr_idx).size != tr_idx.size:
            raise ValueError(f"Fold {k} train_idx contains duplicate row indices")
        if np.unique(va_idx).size != va_idx.size:
            raise ValueError(f"Fold {k} val_idx contains duplicate row indices")
        seen[tr_idx] = 1
        if np.any(seen[va_idx] != 0):
            raise ValueError(f"Fold {k} has train/validation index overlap (calibration leakage)")
        if tr_idx.size + va_idx.size != n:
            raise ValueError(
                f"Fold {k} train ({tr_idx.size}) + validation ({va_idx.size}) != n ({n}); "
                "CV+ requires each fold's training set to be the complement of its validation fold."
            )
        val_counts[va_idx] += 1
        fold_ids[va_idx] = k
        fold_list.append((tr_idx, va_idx))

    if np.any(val_counts != 1):
        missing = int(np.sum(val_counts == 0))
        dup = int(np.sum(val_counts > 1))
        raise ValueError(
            f"CV+ requires validation folds to partition all {n} rows exactly once "
            f"(missing={missing}, duplicated={dup})."
        )
    return fold_list, fold_ids


def conformal_quantile(
    scores: Any,
    alpha: Union[float, Sequence[float]] = 0.1,
    *,
    sample_weight: Optional[Any] = None,
    decay: Optional[float] = None,
    test_weight: float = 1.0,
) -> Union[float, np.ndarray]:
    """Compute exact finite-sample conformal quantile(s) in C++.

    Supports standard unweighted conformal prediction (``ceil((1 - alpha) * (n + test_weight))``
    with ``test_weight=1.0`` giving ``ceil((1 - alpha) * (n + 1))``) and non-exchangeable
    weighted conformal prediction (NexCP, Barber et al., 2023) via ``sample_weight`` or
    exponential recency ``decay`` (``w_i = decay**(n - 1 - i)``).
    """
    s = _as_f64_1d(scores, "scores")
    n = int(s.shape[0])
    w = _resolve_weights(n, sample_weight, decay)
    scalar = np.ndim(alpha) == 0
    alpha_arr = np.require(
        np.atleast_1d(np.asarray(alpha, dtype=np.float64)), dtype=np.float64, requirements=["C", "A"]
    )
    if alpha_arr.ndim != 1:
        raise ValueError(f"alpha must be scalar or 1-D, got shape {alpha_arr.shape}")
    out_q = np.empty(alpha_arr.shape[0], dtype=np.float64)
    _safe_call(
        _LIB.FLC_ConformalQuantile(
            _double_ptr(s),
            ctypes.c_int64(n),
            _double_ptr(w),
            ctypes.c_double(float(test_weight)),
            _double_ptr(alpha_arr),
            ctypes.c_int32(alpha_arr.shape[0]),
            _double_ptr(out_q),
        )
    )
    return float(out_q[0]) if scalar else out_q


def conformal_regression_metrics(
    y_true: Any,
    intervals: Any,
    alpha: float = 0.1,
) -> Dict[str, float]:
    """Compute empirical coverage, mean/median width, and mean Winkler interval score in C++."""
    y = _as_f64_1d(y_true, "y_true")
    iv = _as_f64_2d(intervals, "intervals")
    if iv.shape[1] != 2:
        raise ValueError(f"intervals must have shape (n, 2), got {iv.shape}")
    if iv.shape[0] != y.shape[0]:
        raise ValueError(f"intervals rows ({iv.shape[0]}) != y_true length ({y.shape[0]})")
    lower = np.require(iv[:, 0], dtype=np.float64, requirements=["C", "A"])
    upper = np.require(iv[:, 1], dtype=np.float64, requirements=["C", "A"])
    cov = ctypes.c_double(0.0)
    mean_w = ctypes.c_double(0.0)
    med_w = ctypes.c_double(0.0)
    winkler = ctypes.c_double(0.0)
    _safe_call(
        _LIB.FLC_ConformalRegressionMetrics(
            _double_ptr(y),
            _double_ptr(lower),
            _double_ptr(upper),
            ctypes.c_int64(y.shape[0]),
            ctypes.c_double(float(alpha)),
            ctypes.byref(cov),
            ctypes.byref(mean_w),
            ctypes.byref(med_w),
            ctypes.byref(winkler),
        )
    )
    return {
        "coverage": float(cov.value),
        "mean_width": float(mean_w.value),
        "median_width": float(med_w.value),
        "winkler_score": float(winkler.value),
    }


def conformal_classification_metrics(
    y_true: Any,
    pred_sets: Any,
) -> Dict[str, float]:
    """Compute empirical coverage, mean set size, singleton rate, and empty-set rate in C++."""
    y = _as_i32_1d(y_true, "y_true", allow_integral_float=True)
    sets = np.require(np.asarray(pred_sets, dtype=np.uint8), dtype=np.uint8, requirements=["C", "A"])
    if sets.ndim != 2:
        raise ValueError(f"pred_sets must be 2-D [n, C], got shape {sets.shape}")
    if sets.shape[0] != y.shape[0]:
        raise ValueError(f"pred_sets rows ({sets.shape[0]}) != y_true length ({y.shape[0]})")
    cov = ctypes.c_double(0.0)
    mean_sz = ctypes.c_double(0.0)
    singleton = ctypes.c_double(0.0)
    empty = ctypes.c_double(0.0)
    _safe_call(
        _LIB.FLC_ConformalClassificationMetrics(
            y.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            sets.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int64(y.shape[0]),
            ctypes.c_int32(sets.shape[1]),
            ctypes.byref(cov),
            ctypes.byref(mean_sz),
            ctypes.byref(singleton),
            ctypes.byref(empty),
        )
    )
    return {
        "coverage": float(cov.value),
        "mean_set_size": float(mean_sz.value),
        "singleton_rate": float(singleton.value),
        "empty_rate": float(empty.value),
    }


def conformal_group_coverage(
    y_true: Any,
    intervals_or_sets: Any,
    groups: Any,
    *,
    alpha: float = 0.1,
    task: str = "auto",
) -> Dict[Any, Dict[str, float]]:
    """Compute per-group (e.g. per-era) conformal coverage and width/size diagnostics.

    Pass ``task="regression"`` or ``task="classification"`` explicitly when ``intervals_or_sets``
    has shape ``(n, 2)`` and integer/uint8 dtype to avoid ambiguity.
    """
    g = np.asarray(groups)
    if g.ndim != 1:
        raise ValueError(f"groups must be 1-D, got shape {g.shape}")
    if np.issubdtype(g.dtype, np.floating) and np.any(np.isnan(g)):
        raise ValueError("groups must not contain NaN values.")
    y = np.asarray(y_true)
    if y.ndim != 1:
        raise ValueError(f"y_true must be 1-D, got shape {y.shape}")
    pred = np.asarray(intervals_or_sets)
    if pred.ndim != 2:
        raise ValueError(f"intervals_or_sets must be 2-D, got shape {pred.shape}")
    if pred.shape[0] != g.shape[0] or y.shape[0] != g.shape[0]:
        raise ValueError(
            f"Length mismatch: y_true ({y.shape[0]}), predictions ({pred.shape[0]}), groups ({g.shape[0]})"
        )
    if task == "auto":
        if pred.dtype == np.bool_ or pred.dtype == np.uint8:
            resolved = "classification"
        elif pred.shape[1] != 2:
            resolved = "classification"
        else:
            resolved = "regression"
    elif task in ("regression", "classification"):
        resolved = task
    else:
        raise ValueError(f"task must be 'auto', 'regression', or 'classification', got {task!r}")

    out: Dict[Any, Dict[str, float]] = {}
    for grp in np.unique(g):
        mask = g == grp
        key = grp.item() if hasattr(grp, "item") else grp
        if resolved == "regression":
            metrics = conformal_regression_metrics(y[mask], pred[mask], alpha=alpha)
        else:
            metrics = conformal_classification_metrics(y[mask], pred[mask])
        metrics["count"] = int(np.sum(mask))
        out[key] = metrics
    return out


class ConformalRegressor:
    """Native C++ conformal prediction intervals for Falcata regression models.

    Supports:
      - ``"split"``: symmetric split conformal prediction (finite-sample coverage >= 1 - alpha
        under exchangeability)
      - ``"normalized"``: locally-weighted split conformal using scale ``sigma``
        (automatically extracted from ``rmse_with_uncertainty`` Boosters,
        ``predict_virtual_ensemble``, or user-supplied ``sigma``)
      - ``"cqr"`` / ``"cqr_r"``: Conformalized Quantile Regression (additive / multiplicative,
        Romano et al., 2019; Sesia & Candes, 2020) pairing directly with GPU ``multi_quantile``.
        Empty shrunk intervals (``lower > upper``) are conservatively collapsed to ``[mid, mid]``
      - ``"cv_plus"`` / ``"normalized_cv_plus"`` / ``"cqr_cv_plus"`` / ``"cqr_r_cv_plus"``:
        Barber et al. (2021) CV+ and Jackknife+ built on all-folds ``falcata.cv()`` with
        O(K log^2 n) per-row C++ selection (worst-case theoretical lower bound 1 - 2*alpha for
        Jackknife+ and corresponding finite-sample bound for K-fold CV+ under exchangeability)
      - Non-exchangeable weighted conformal (NexCP, Barber et al., 2023) via ``decay``
        or custom ``sample_weight`` for temporally shifted datasets (TabReD, Numerai)
    """

    def __init__(
        self,
        model: Optional[Union[Booster, CVBooster, Callable[..., np.ndarray]]] = None,
        *,
        method: str = "split",
        eps: float = 1e-6,
        sigma_source: str = "auto",
        virtual_ensembles_count: int = 10,
        quantile_columns: Optional[Tuple[int, int]] = None,
        num_threads: int = 0,
    ) -> None:
        if method not in _REG_MODE_MAP and method not in _CV_PLUS_BASE_MODE:
            valid = sorted(list(_REG_MODE_MAP) + list(_CV_PLUS_BASE_MODE))
            raise ValueError(f"Unknown method {method!r}; expected one of {valid}")
        if not np.isfinite(eps) or eps <= 0.0:
            raise ValueError(f"eps must be finite and > 0, got {eps}")
        if sigma_source not in ("auto", "rmse_with_uncertainty", "virtual_ensemble", "external"):
            raise ValueError(f"Invalid sigma_source {sigma_source!r}")
        if quantile_columns is not None:
            if len(quantile_columns) != 2:
                raise ValueError(f"quantile_columns must be a 2-tuple (lo_col, hi_col), got {quantile_columns!r}")
            for nm, val in (("lo_col", quantile_columns[0]), ("hi_col", quantile_columns[1])):
                if isinstance(val, bool) or not isinstance(val, numbers.Integral) or int(val) < 0:
                    raise ValueError(f"quantile_columns {nm} must be a non-negative integer, got {val!r}")
            if int(quantile_columns[0]) == int(quantile_columns[1]):
                raise ValueError(f"quantile_columns must specify distinct columns, got {quantile_columns!r}")
        self.model = model
        self.method = method
        self.eps = float(eps)
        self.sigma_source = sigma_source
        self.virtual_ensembles_count = int(virtual_ensembles_count)
        self.quantile_columns = (
            (int(quantile_columns[0]), int(quantile_columns[1])) if quantile_columns is not None else None
        )
        self.num_threads = int(num_threads)

        # Calibration state (pure NumPy arrays + scalars; picklable when wrapped model is picklable)
        self._is_cv_plus = method in _CV_PLUS_BASE_MODE
        self._mode_id = _CV_PLUS_BASE_MODE[method] if self._is_cv_plus else _REG_MODE_MAP[method]
        self.calibration_scores_: Optional[np.ndarray] = None
        self._cal_weights: Optional[np.ndarray] = None
        self._test_weight: float = 1.0
        self._fold_offsets: Optional[np.ndarray] = None
        self._sorted_scores: Optional[np.ndarray] = None
        self._sorted_weights: Optional[np.ndarray] = None
        self._prefix_weights: Optional[np.ndarray] = None
        self._total_cal_weight: float = 0.0
        self._weight_scale: float = 1.0
        self._num_folds: int = 0
        self._calibrated: bool = False

    def _predict_single(
        self,
        model: Any,
        X: Any,
        sigma: Optional[Any] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
        """Return (pred_a, pred_b, point_pred) for a single model."""
        obj_name = _booster_objective_name(model)

        if self._mode_id == 0:
            raw = np.asarray(model.predict(X) if hasattr(model, "predict") else model(X), dtype=np.float64)
            if raw.ndim != 1:
                raise ValueError(f"Split/CV+ expects 1-D scalar predictions, got shape {raw.shape}")
            pred = np.require(raw, dtype=np.float64, requirements=["C", "A"])
            return pred, None, pred

        if self._mode_id == 1:
            if sigma is not None:
                raw_arr = np.asarray(model.predict(X) if hasattr(model, "predict") else model(X), dtype=np.float64)
                if raw_arr.ndim == 2:
                    if obj_name in _UQ_OBJECTIVES or raw_arr.shape[1] == 2:
                        pred = np.require(raw_arr[:, 0], dtype=np.float64, requirements=["C", "A"])
                    else:
                        raise ValueError(
                            f"Ambiguous 2-D model output of shape {raw_arr.shape} for normalized conformal."
                        )
                else:
                    pred = _as_f64_1d(raw_arr, "predictions")
                sig = _as_f64_1d(sigma, "sigma")
                if sig.shape[0] != pred.shape[0]:
                    raise ValueError(f"sigma length ({sig.shape[0]}) != predictions length ({pred.shape[0]})")
                return pred, sig, pred
            if self.sigma_source == "external":
                raise ValueError("sigma must be provided when sigma_source='external'.")
            if self.sigma_source == "virtual_ensemble":
                if not isinstance(model, Booster):
                    raise TypeError("sigma_source='virtual_ensemble' requires a falcata.Booster.")
                uq = np.asarray(
                    model.predict_virtual_ensemble(
                        X, virtual_ensembles_count=self.virtual_ensembles_count, predict_type="total_uncertainty"
                    ),
                    dtype=np.float64,
                )
                if uq.ndim != 2:
                    raise ValueError(
                        f"sigma_source='virtual_ensemble' requires single-output regression or rmse_with_uncertainty "
                        f"Booster (expected 2-D output, got shape {uq.shape})."
                    )
                pred = np.require(uq[:, 0], dtype=np.float64, requirements=["C", "A"])
                if uq.shape[1] >= 3:
                    # rmse_with_uncertainty: [mean, knowledge_var, data_var] -> total std
                    total_var = np.maximum(uq[:, 1] + uq[:, 2], 0.0)
                else:
                    total_var = np.maximum(uq[:, 1], 0.0)
                sig = np.require(np.sqrt(total_var), dtype=np.float64, requirements=["C", "A"])
                return pred, sig, pred

            # auto or rmse_with_uncertainty
            if obj_name is not None and obj_name in _MULTI_QUANTILE_OBJECTIVES:
                raise ValueError(
                    "Normalized conformal cannot interpret a multi_quantile Booster as [mean, variance]; "
                    "use method='cqr'/'cqr_r' or pass explicit sigma."
                )
            raw = np.asarray(model.predict(X) if hasattr(model, "predict") else model(X), dtype=np.float64)
            if raw.ndim == 2 and raw.shape[1] == 2:
                if obj_name is not None and obj_name not in _UQ_OBJECTIVES:
                    raise ValueError(
                        f"Booster objective {obj_name!r} returned 2 columns, which is not rmse_with_uncertainty; "
                        "pass explicit sigma or set sigma_source='virtual_ensemble'."
                    )
                pred = np.require(raw[:, 0], dtype=np.float64, requirements=["C", "A"])
                sig = np.require(np.sqrt(np.maximum(raw[:, 1], 0.0)), dtype=np.float64, requirements=["C", "A"])
                return pred, sig, pred
            if self.sigma_source == "auto" and isinstance(model, Booster):
                uq = np.asarray(
                    model.predict_virtual_ensemble(
                        X, virtual_ensembles_count=self.virtual_ensembles_count, predict_type="total_uncertainty"
                    ),
                    dtype=np.float64,
                )
                if uq.ndim != 2:
                    raise ValueError(
                        f"Auto virtual-ensemble sigma requires a scalar regression Booster, got shape {uq.shape}."
                    )
                pred = np.require(uq[:, 0], dtype=np.float64, requirements=["C", "A"])
                sig = np.require(np.sqrt(np.maximum(uq[:, 1], 0.0)), dtype=np.float64, requirements=["C", "A"])
                return pred, sig, pred
            raise ValueError(
                "Normalized conformal requires an objective='rmse_with_uncertainty' Booster ([mean, variance]), "
                "a scalar regression Booster for virtual-ensemble std, or an explicit sigma array."
            )

        # CQR / CQR-r
        if obj_name is not None and obj_name in _UQ_OBJECTIVES:
            raise ValueError(
                "CQR / CQR-r cannot interpret an objective='rmse_with_uncertainty' Booster ([mean, variance]) "
                "as quantile bounds; use method='normalized' or train with objective='multi_quantile'."
            )
        raw = np.asarray(model.predict(X) if hasattr(model, "predict") else model(X), dtype=np.float64)
        if raw.ndim != 2 or raw.shape[1] < 2:
            raise ValueError(f"CQR requires 2-D quantile predictions with >= 2 columns, got shape {raw.shape}")
        lo_col, hi_col = _validate_quantile_columns(self.quantile_columns, int(raw.shape[1]), model=model)
        q_lo = np.require(raw[:, lo_col], dtype=np.float64, requirements=["C", "A"])
        q_hi = np.require(raw[:, hi_col], dtype=np.float64, requirements=["C", "A"])
        alphas = _booster_quantile_alphas(model)
        if raw.shape[1] == 3 and self.quantile_columns is None:
            if alphas is not None and len(alphas) == 3:
                mid_col = 3 - lo_col - hi_col
                point = np.require(raw[:, mid_col], dtype=np.float64, requirements=["C", "A"])
            else:
                point = np.require(raw[:, 1], dtype=np.float64, requirements=["C", "A"])
        else:
            point = np.require(0.5 * (q_lo + q_hi), dtype=np.float64, requirements=["C", "A"])
        return q_lo, q_hi, point

    def calibrate_predictions(
        self,
        y_cal: Any,
        pred_a: Any,
        pred_b: Optional[Any] = None,
        *,
        sample_weight: Optional[Any] = None,
        decay: Optional[float] = None,
        test_weight: float = 1.0,
    ) -> "ConformalRegressor":
        """Calibrate Split / Normalized / CQR / CQR-r directly from pre-computed predictions."""
        if self._is_cv_plus:
            raise ValueError(f"Use calibrate_cv() for method={self.method!r}.")
        y = _as_f64_1d(y_cal, "y_cal")
        a = _as_f64_1d(pred_a, "pred_a")
        if a.shape[0] != y.shape[0]:
            raise ValueError(f"pred_a length ({a.shape[0]}) != y_cal length ({y.shape[0]})")
        b: Optional[np.ndarray] = None
        if self._mode_id != 0:
            if pred_b is None:
                raise ValueError(f"pred_b is required for method={self.method!r}.")
            b = _as_f64_1d(pred_b, "pred_b")
            if b.shape[0] != y.shape[0]:
                raise ValueError(f"pred_b length ({b.shape[0]}) != y_cal length ({y.shape[0]})")
        n = int(y.shape[0])
        w = _resolve_weights(n, sample_weight, decay)
        scores = np.empty(n, dtype=np.float64)
        _safe_call(
            _LIB.FLC_ConformalRegressionCalibrate(
                ctypes.c_int32(self._mode_id),
                _double_ptr(y),
                _double_ptr(a),
                _double_ptr(b),
                ctypes.c_int64(n),
                ctypes.c_double(self.eps),
                _double_ptr(w),
                ctypes.c_double(float(test_weight)),
                ctypes.c_void_p(0),
                ctypes.c_int32(0),
                _double_ptr(scores),
                ctypes.c_void_p(0),
            )
        )
        # Commit calibration state atomically only after native validation succeeds
        self.calibration_scores_ = scores
        self._cal_weights = w
        self._test_weight = float(test_weight)
        self._calibrated = True
        return self

    def calibrate(
        self,
        X_cal: Any,
        y_cal: Any,
        *,
        sigma_cal: Optional[Any] = None,
        sample_weight: Optional[Any] = None,
        decay: Optional[float] = None,
        test_weight: float = 1.0,
    ) -> "ConformalRegressor":
        """Calibrate Split / Normalized / CQR / CQR-r using the wrapped model on (X_cal, y_cal)."""
        if self._is_cv_plus:
            raise ValueError(f"Use fit_cv() or calibrate_cv() for method={self.method!r}.")
        if self.model is None:
            raise ValueError("ConformalRegressor requires a model to call calibrate(X_cal, y_cal).")
        pred_a, pred_b, _ = self._predict_single(self.model, X_cal, sigma=sigma_cal)
        return self.calibrate_predictions(
            y_cal,
            pred_a,
            pred_b,
            sample_weight=sample_weight,
            decay=decay,
            test_weight=test_weight,
        )

    def _prepare_cv_state(
        self,
        y_cal: Any,
        oof_pred: Any,
        fold_ids: Any,
        *,
        oof_sigma: Optional[Any] = None,
        oof_upper: Optional[Any] = None,
        num_folds: Optional[int] = None,
        sample_weight: Optional[Any] = None,
        decay: Optional[float] = None,
        test_weight: float = 1.0,
        quantile_model_hint: Any = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, int, float]:
        y = _as_f64_1d(y_cal, "y_cal")
        fids = _as_i32_1d(fold_ids, "fold_ids")
        n = int(y.shape[0])
        if fids.shape[0] != n:
            raise ValueError(f"fold_ids length ({fids.shape[0]}) != y_cal length ({n})")
        k_folds = int(num_folds) if num_folds is not None else (int(fids.max()) + 1 if n > 0 else 0)
        if k_folds <= 0:
            raise ValueError(f"num_folds must be >= 1, got {k_folds}")
        tw = float(test_weight)
        if not np.isfinite(tw) or tw <= 0.0:
            raise ValueError(f"test_weight must be finite and > 0, got {test_weight}")

        oof_arr = np.asarray(oof_pred, dtype=np.float64)
        oof_a: np.ndarray
        oof_b: Optional[np.ndarray] = None
        if self._mode_id == 0:
            oof_a = _as_f64_1d(oof_arr, "oof_pred")
        elif self._mode_id == 1:
            if oof_sigma is not None:
                oof_a = _as_f64_1d(oof_arr[:, 0] if oof_arr.ndim == 2 else oof_arr, "oof_pred")
                oof_b = _as_f64_1d(oof_sigma, "oof_sigma")
            elif oof_arr.ndim == 2 and oof_arr.shape[1] == 2:
                oof_a = np.require(oof_arr[:, 0], dtype=np.float64, requirements=["C", "A"])
                oof_b = np.require(np.sqrt(np.maximum(oof_arr[:, 1], 0.0)), dtype=np.float64, requirements=["C", "A"])
            else:
                raise ValueError("normalized_cv_plus requires oof_sigma or 2-column [mean, variance] oof_pred.")
        else:
            if oof_upper is not None:
                oof_a = _as_f64_1d(oof_arr, "oof_pred")
                oof_b = _as_f64_1d(oof_upper, "oof_upper")
            elif oof_arr.ndim == 2 and oof_arr.shape[1] >= 2:
                lo_col, hi_col = _validate_quantile_columns(
                    self.quantile_columns, int(oof_arr.shape[1]), model=quantile_model_hint
                )
                oof_a = np.require(oof_arr[:, lo_col], dtype=np.float64, requirements=["C", "A"])
                oof_b = np.require(oof_arr[:, hi_col], dtype=np.float64, requirements=["C", "A"])
            else:
                raise ValueError("CQR-CV+ requires 2-D [n, >=2] oof_pred or explicit oof_upper.")

        if oof_a.shape[0] != n or (oof_b is not None and oof_b.shape[0] != n):
            raise ValueError("OOF prediction lengths must match y_cal length.")
        w = _resolve_weights(n, sample_weight, decay)

        fold_offsets = np.empty(k_folds + 1, dtype=np.int64)
        sorted_scores = np.empty(n, dtype=np.float64)
        sorted_weights = np.empty(n, dtype=np.float64)
        prefix_weights = np.empty(n + k_folds, dtype=np.float64)
        total_w = ctypes.c_double(0.0)
        weight_scale = ctypes.c_double(1.0)
        _safe_call(
            _LIB.FLC_ConformalCVPlusPrepare(
                ctypes.c_int32(self._mode_id),
                _double_ptr(y),
                _double_ptr(oof_a),
                _double_ptr(oof_b),
                fids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_int64(n),
                ctypes.c_int32(k_folds),
                ctypes.c_double(self.eps),
                _double_ptr(w),
                fold_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                _double_ptr(sorted_scores),
                _double_ptr(sorted_weights),
                _double_ptr(prefix_weights),
                ctypes.byref(total_w),
                ctypes.byref(weight_scale),
            )
        )
        used = int(fold_offsets[k_folds])
        return (
            fold_offsets,
            np.ascontiguousarray(sorted_scores[:used]),
            np.ascontiguousarray(sorted_weights[:used]),
            np.ascontiguousarray(prefix_weights[: used + k_folds]),
            float(total_w.value),
            float(weight_scale.value),
            k_folds,
            tw,
        )

    def calibrate_cv(
        self,
        y_cal: Any,
        oof_pred: Any,
        fold_ids: Any,
        *,
        oof_sigma: Optional[Any] = None,
        oof_upper: Optional[Any] = None,
        num_folds: Optional[int] = None,
        sample_weight: Optional[Any] = None,
        decay: Optional[float] = None,
        test_weight: float = 1.0,
    ) -> "ConformalRegressor":
        """Prepare CV+ / Jackknife+ / CQR-CV+ from OOF predictions and fold assignments."""
        if not self._is_cv_plus:
            raise ValueError(f"calibrate_cv() requires a CV+ method, got method={self.method!r}.")
        state = self._prepare_cv_state(
            y_cal,
            oof_pred,
            fold_ids,
            oof_sigma=oof_sigma,
            oof_upper=oof_upper,
            num_folds=num_folds,
            sample_weight=sample_weight,
            decay=decay,
            test_weight=test_weight,
        )
        (
            self._fold_offsets,
            self._sorted_scores,
            self._sorted_weights,
            self._prefix_weights,
            self._total_cal_weight,
            self._weight_scale,
            self._num_folds,
            self._test_weight,
        ) = state
        self._calibrated = True
        return self

    def fit_cv(
        self,
        params: Dict[str, Any],
        train_set: Dataset,
        num_boost_round: int = 100,
        *,
        folds: Optional[Any] = None,
        nfold: int = 5,
        shuffle: bool = True,
        seed: int = 0,
        groups: Optional[Any] = None,
        batched: Union[str, bool] = "auto",
        sample_weight: Optional[Any] = None,
        decay: Optional[float] = None,
        test_weight: float = 1.0,
        **cv_kwargs: Any,
    ) -> "ConformalRegressor":
        """Train all-folds CV (using Falcata's batched GPU CV when eligible) and calibrate CV+."""
        if not self._is_cv_plus:
            raise ValueError(f"fit_cv() requires a CV+ method, got method={self.method!r}.")
        if not isinstance(train_set, Dataset):
            raise TypeError(f"fit_cv() requires a falcata.Dataset, got {type(train_set).__name__}")

        # Read raw labels and features WITHOUT prematurely calling train_set.construct() so
        # params (e.g. max_bin, device_type="cuda", min_data_in_leaf) are applied by cv() and
        # calibration residuals preserve full float64 label precision.
        raw_X: Any = train_set.data
        if train_set.label is not None:
            y_cal = np.asarray(train_set.label, dtype=np.float64)
        elif train_set._handle is not None:
            y_raw = train_set.get_label()
            if y_raw is None:
                raise ValueError("train_set must have labels set.")
            y_cal = np.asarray(y_raw, dtype=np.float64)
        else:
            raise ValueError("train_set must have labels set.")
        if y_cal.ndim != 1:
            raise ValueError(f"CV+ requires 1-D regression labels, got shape {y_cal.shape}")
        n = int(y_cal.shape[0])

        # Validate fold partitions strictly before training (prevents leakage & bad indices)
        fold_list, fold_ids = _validate_cv_folds(folds, n, nfold, shuffle, seed, y_cal, groups=groups)

        # Validate weights and test_weight upfront before expensive CV training
        tw = float(test_weight)
        if not np.isfinite(tw) or tw <= 0.0:
            raise ValueError(f"test_weight must be finite and > 0, got {test_weight}")
        _ = _resolve_weights(n, sample_weight, decay)

        oof: Optional[np.ndarray] = None
        cvb: Any = None
        if batched is not False:
            try:
                res = cv(
                    params,
                    train_set,
                    num_boost_round=num_boost_round,
                    folds=fold_list,
                    stratified=False,
                    seed=seed,
                    return_cvbooster=True,
                    return_oof=True,
                    batched=batched,
                    **cv_kwargs,
                )
                cvb = res["cvbooster"]
                oof = np.asarray(res["oof_predictions"], dtype=np.float64)
            except FalcataError as exc:
                if batched is True or "require the batched CUDA CV engine" not in str(exc):
                    raise

        if cvb is None:
            res = cv(
                params,
                train_set,
                num_boost_round=num_boost_round,
                folds=fold_list,
                stratified=False,
                seed=seed,
                return_cvbooster=True,
                return_oof=False,
                batched=False,
                **cv_kwargs,
            )
            cvb = res["cvbooster"]

        # Compute OOF predictions directly from fold boosters when sequential CV ran or
        # virtual_ensemble sigma extraction is requested.
        need_repredict_oof = (
            oof is None
            or (self._mode_id == 1 and self.sigma_source == "virtual_ensemble")
            or (self._mode_id == 1 and not (oof.ndim == 2 and oof.shape[1] == 2))
        )
        oof_sigma: Optional[np.ndarray] = None
        oof_upper: Optional[np.ndarray] = None
        if need_repredict_oof:
            if raw_X is None or isinstance(raw_X, (str, bytes)):
                raise ValueError(
                    "Sequential CV OOF computation requires an indexable raw feature matrix on train_set "
                    "(pass a numpy array or DataFrame with free_raw_data=False)."
                )
            oof_a_arr = np.empty(n, dtype=np.float64)
            oof_b_arr = np.empty(n, dtype=np.float64) if self._mode_id != 0 else None
            for k, (_, va) in enumerate(fold_list):
                if hasattr(raw_X, "iloc"):
                    X_va = raw_X.iloc[va]
                elif hasattr(raw_X, "__getitem__"):
                    X_va = raw_X[va]
                else:
                    raise TypeError(f"Unsupported train_set.data type {type(raw_X).__name__} for OOF slicing.")
                a_k, b_k, _ = self._predict_single(cvb.boosters[k], X_va)
                oof_a_arr[va] = a_k
                if oof_b_arr is not None and b_k is not None:
                    oof_b_arr[va] = b_k
            oof = oof_a_arr
            if self._mode_id == 1:
                oof_sigma = oof_b_arr
            elif self._mode_id in (2, 3):
                oof_upper = oof_b_arr

        # Prepare state locally and commit atomically ONLY on complete success (no half-mutated refit!)
        first_booster = cvb.boosters[0] if getattr(cvb, "boosters", None) else None
        state = self._prepare_cv_state(
            y_cal,
            oof,
            fold_ids,
            oof_sigma=oof_sigma,
            oof_upper=oof_upper,
            num_folds=len(fold_list),
            sample_weight=sample_weight,
            decay=decay,
            test_weight=tw,
            quantile_model_hint=first_booster,
        )
        self.model = cvb
        (
            self._fold_offsets,
            self._sorted_scores,
            self._sorted_weights,
            self._prefix_weights,
            self._total_cal_weight,
            self._weight_scale,
            self._num_folds,
            self._test_weight,
        ) = state
        self._calibrated = True
        return self

    def quantile(self, alpha: Union[float, Sequence[float]] = 0.1) -> Union[float, np.ndarray]:
        """Return calibrated conformal quantile q_hat for Split / Normalized / CQR / CQR-r."""
        if not self._calibrated:
            raise RuntimeError("ConformalRegressor is not calibrated yet.")
        if self._is_cv_plus or self.calibration_scores_ is None:
            raise ValueError("CV+ does not have a single global quantile; call predict_interval(X, alpha=...).")
        return conformal_quantile(
            self.calibration_scores_,
            alpha=alpha,
            sample_weight=self._cal_weights,
            test_weight=self._test_weight,
        )

    def predict_interval_from_predictions(
        self,
        pred_a: Any,
        pred_b: Optional[Any] = None,
        *,
        alpha: float = 0.1,
    ) -> np.ndarray:
        """Compute [lower, upper] intervals directly from test predictions (or [n_test, K] fold predictions for CV+)."""
        if not self._calibrated:
            raise RuntimeError("ConformalRegressor is not calibrated yet.")
        if not self._is_cv_plus:
            a = _as_f64_1d(pred_a, "pred_a")
            b: Optional[np.ndarray] = None
            if self._mode_id != 0:
                if pred_b is None:
                    raise ValueError(f"pred_b is required for method={self.method!r}.")
                b = _as_f64_1d(pred_b, "pred_b")
                if b.shape[0] != a.shape[0]:
                    raise ValueError(f"pred_b length ({b.shape[0]}) != pred_a length ({a.shape[0]})")
            q_hat = float(self.quantile(alpha))
            n_test = int(a.shape[0])
            lower = np.empty(n_test, dtype=np.float64)
            upper = np.empty(n_test, dtype=np.float64)
            _safe_call(
                _LIB.FLC_ConformalRegressionPredict(
                    ctypes.c_int32(self._mode_id),
                    _double_ptr(a),
                    _double_ptr(b),
                    ctypes.c_int64(n_test),
                    ctypes.c_double(q_hat),
                    ctypes.c_double(self.eps),
                    ctypes.c_int32(self.num_threads),
                    _double_ptr(lower),
                    _double_ptr(upper),
                )
            )
            return np.column_stack([lower, upper])

        # CV+ path
        assert self._fold_offsets is not None
        assert self._sorted_scores is not None
        assert self._sorted_weights is not None
        assert self._prefix_weights is not None
        fa = _as_f64_2d(pred_a, "fold_pred_a")
        if fa.shape[1] != self._num_folds:
            raise ValueError(f"fold_pred_a has {fa.shape[1]} columns, expected num_folds={self._num_folds}")
        fb: Optional[np.ndarray] = None
        if self._mode_id != 0:
            if pred_b is None:
                raise ValueError(f"fold_pred_b is required for method={self.method!r}.")
            fb = _as_f64_2d(pred_b, "fold_pred_b")
            if fb.shape != fa.shape:
                raise ValueError(f"fold_pred_b shape {fb.shape} != fold_pred_a shape {fa.shape}")
        n_test = int(fa.shape[0])
        lower = np.empty(n_test, dtype=np.float64)
        upper = np.empty(n_test, dtype=np.float64)
        _safe_call(
            _LIB.FLC_ConformalCVPlusPredict(
                ctypes.c_int32(self._mode_id),
                self._fold_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                _double_ptr(self._sorted_scores),
                _double_ptr(self._sorted_weights),
                _double_ptr(self._prefix_weights),
                ctypes.c_int64(self._sorted_scores.shape[0]),
                ctypes.c_double(self._total_cal_weight),
                ctypes.c_double(self._weight_scale),
                ctypes.c_int32(self._num_folds),
                ctypes.c_double(self._test_weight),
                ctypes.c_double(float(alpha)),
                ctypes.c_double(self.eps),
                _double_ptr(fa),
                _double_ptr(fb),
                ctypes.c_int64(n_test),
                ctypes.c_int32(self.num_threads),
                _double_ptr(lower),
                _double_ptr(upper),
            )
        )
        return np.column_stack([lower, upper])

    def predict_interval(
        self,
        X: Any,
        *,
        alpha: float = 0.1,
        sigma: Optional[Any] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(y_pred, intervals)`` with ``intervals`` of shape ``(n_test, 2)``."""
        if not self._calibrated:
            raise RuntimeError("ConformalRegressor is not calibrated yet.")
        if self.model is None:
            raise ValueError("ConformalRegressor has no wrapped model; call predict_interval_from_predictions().")
        if not self._is_cv_plus:
            pred_a, pred_b, point = self._predict_single(self.model, X, sigma=sigma)
            intervals = self.predict_interval_from_predictions(pred_a, pred_b, alpha=alpha)
            return point, intervals

        # CV+ with CVBooster or sequence of fold models
        boosters: Iterable[Any]
        if isinstance(self.model, CVBooster):
            boosters = self.model.boosters
        elif isinstance(self.model, (list, tuple)):
            boosters = self.model
        else:
            raise TypeError(f"CV+ requires a CVBooster or list of fold models, got {type(self.model).__name__}")
        fold_models = list(boosters)
        if len(fold_models) != self._num_folds:
            raise ValueError(f"Expected {self._num_folds} fold models, got {len(fold_models)}")

        cols_a: List[np.ndarray] = []
        cols_b: List[np.ndarray] = []
        cols_pt: List[np.ndarray] = []
        sigma_2d = None
        if sigma is not None:
            sigma_2d = _as_f64_2d(sigma, "sigma")
            if sigma_2d.shape[1] != self._num_folds:
                raise ValueError(f"sigma must have shape (n_test, {self._num_folds}), got {sigma_2d.shape}")

        for k, fm in enumerate(fold_models):
            sig_k = sigma_2d[:, k] if sigma_2d is not None else None
            a_k, b_k, pt_k = self._predict_single(fm, X, sigma=sig_k)
            cols_a.append(a_k)
            if b_k is not None:
                cols_b.append(b_k)
            cols_pt.append(pt_k)

        fold_a = np.require(np.column_stack(cols_a), dtype=np.float64, requirements=["C", "A"])
        fold_b = np.require(np.column_stack(cols_b), dtype=np.float64, requirements=["C", "A"]) if cols_b else None
        point = np.mean(np.column_stack(cols_pt), axis=1)
        intervals = self.predict_interval_from_predictions(fold_a, fold_b, alpha=alpha)
        return point, intervals


class ConformalClassifier:
    """Native C++ conformal prediction sets for binary and multiclass Falcata models.

    Supports:
      - ``"lac"``: Least Ambiguous Classifier (Sadinle et al., 2019; score ``1 - p_y``)
      - ``"aps"``: Adaptive Prediction Sets (Romano et al., 2020)
      - ``"raps"``: Regularized APS (Angelopoulos et al., 2021; ``lambda_reg``, ``k_reg``)
      - Non-exchangeable weighted conformal (NexCP) via ``decay`` or ``sample_weight``

    Note on randomized APS/RAPS:
      By default ``predict_sets`` / ``predict_sets_from_probs`` uses deterministic replay from
      ``SplitMix64(seed, row_offset + i)``. For online single-row inference where independent
      randomization draws across calls are desired, pass an incrementing ``row_offset`` or
      distinct ``seed`` per call.
    """

    def __init__(
        self,
        model: Optional[Union[Booster, Callable[..., np.ndarray]]] = None,
        *,
        method: str = "aps",
        lambda_reg: float = 0.01,
        k_reg: int = 1,
        randomized: bool = True,
        allow_empty_sets: bool = True,
        seed: int = 42,
        num_threads: int = 0,
    ) -> None:
        if method not in _CLS_MODE_MAP:
            raise ValueError(f"Unknown method {method!r}; expected one of {sorted(_CLS_MODE_MAP)}")
        self.model = model
        self.method = method
        self._mode_id = _CLS_MODE_MAP[method]
        self.lambda_reg = float(lambda_reg)
        self.k_reg = int(k_reg)
        self.randomized = bool(randomized)
        self.allow_empty_sets = bool(allow_empty_sets)
        self.seed = int(seed)
        self.num_threads = int(num_threads)

        self.calibration_scores_: Optional[np.ndarray] = None
        self.num_classes_: int = 0
        self._cal_weights: Optional[np.ndarray] = None
        self._test_weight: float = 1.0
        self._calibrated: bool = False

    def calibrate_probs(
        self,
        probs_cal: Any,
        y_cal: Any,
        *,
        sample_weight: Optional[Any] = None,
        decay: Optional[float] = None,
        test_weight: float = 1.0,
    ) -> "ConformalClassifier":
        """Calibrate directly from predicted calibration probabilities ``[n, C]`` (or 1-D binary)."""
        probs = _expand_binary_probs(probs_cal, "probs_cal")
        y = _as_i32_1d(y_cal, "y_cal", allow_integral_float=True)
        n, num_classes = int(probs.shape[0]), int(probs.shape[1])
        if y.shape[0] != n:
            raise ValueError(f"y_cal length ({y.shape[0]}) != probs_cal rows ({n})")
        w = _resolve_weights(n, sample_weight, decay)
        scores = np.empty(n, dtype=np.float64)
        _safe_call(
            _LIB.FLC_ConformalClassifyCalibrate(
                ctypes.c_int32(self._mode_id),
                _double_ptr(probs),
                y.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_int64(n),
                ctypes.c_int32(num_classes),
                ctypes.c_double(self.lambda_reg),
                ctypes.c_int32(self.k_reg),
                ctypes.c_int32(1 if self.randomized else 0),
                ctypes.c_uint64(self.seed & 0xFFFFFFFFFFFFFFFF),
                _double_ptr(w),
                ctypes.c_double(float(test_weight)),
                ctypes.c_void_p(0),
                ctypes.c_int32(0),
                ctypes.c_int32(self.num_threads),
                _double_ptr(scores),
                ctypes.c_void_p(0),
            )
        )
        # Commit calibration state atomically only after native validation succeeds
        self.calibration_scores_ = scores
        self.num_classes_ = num_classes
        self._cal_weights = w
        self._test_weight = float(test_weight)
        self._calibrated = True
        return self

    def calibrate(
        self,
        X_cal: Any,
        y_cal: Any,
        *,
        sample_weight: Optional[Any] = None,
        decay: Optional[float] = None,
        test_weight: float = 1.0,
    ) -> "ConformalClassifier":
        """Calibrate using the wrapped classification model on ``(X_cal, y_cal)``."""
        if self.model is None:
            raise ValueError("ConformalClassifier requires a model to call calibrate(X_cal, y_cal).")
        raw_probs = self.model.predict(X_cal) if hasattr(self.model, "predict") else self.model(X_cal)
        return self.calibrate_probs(
            raw_probs,
            y_cal,
            sample_weight=sample_weight,
            decay=decay,
            test_weight=test_weight,
        )

    def quantile(self, alpha: Union[float, Sequence[float]] = 0.1) -> Union[float, np.ndarray]:
        """Return calibrated conformal quantile q_hat at miscoverage level(s) ``alpha``."""
        if not self._calibrated or self.calibration_scores_ is None:
            raise RuntimeError("ConformalClassifier is not calibrated yet.")
        return conformal_quantile(
            self.calibration_scores_,
            alpha=alpha,
            sample_weight=self._cal_weights,
            test_weight=self._test_weight,
        )

    def predict_sets_from_probs(
        self,
        probs_test: Any,
        *,
        alpha: float = 0.1,
        seed: Optional[int] = None,
        row_offset: int = 0,
    ) -> np.ndarray:
        """Predict boolean conformal sets ``(n_test, C)`` from test class probabilities."""
        if not self._calibrated:
            raise RuntimeError("ConformalClassifier is not calibrated yet.")
        if isinstance(row_offset, bool) or not isinstance(row_offset, numbers.Integral) or int(row_offset) < 0:
            raise ValueError(f"row_offset must be a non-negative integer, got {row_offset!r}")
        probs = _expand_binary_probs(probs_test, "probs_test")
        n_test, num_classes = int(probs.shape[0]), int(probs.shape[1])
        if num_classes != self.num_classes_:
            raise ValueError(f"probs_test has {num_classes} classes, expected {self.num_classes_}")
        q_hat = float(self.quantile(alpha))
        pred_seed = (self.seed ^ 0xA5A5A5A55A5A5A5A) if seed is None else int(seed)
        out_u8 = np.empty((n_test, num_classes), dtype=np.uint8)
        _safe_call(
            _LIB.FLC_ConformalClassifyPredict(
                ctypes.c_int32(self._mode_id),
                _double_ptr(probs),
                ctypes.c_int64(n_test),
                ctypes.c_int32(num_classes),
                ctypes.c_double(q_hat),
                ctypes.c_double(self.lambda_reg),
                ctypes.c_int32(self.k_reg),
                ctypes.c_int32(1 if self.randomized else 0),
                ctypes.c_int32(1 if self.allow_empty_sets else 0),
                ctypes.c_uint64(pred_seed & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_uint64(int(row_offset) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_int32(self.num_threads),
                out_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
        )
        return out_u8.astype(np.bool_, copy=False)

    def predict_sets(
        self,
        X: Any,
        *,
        alpha: float = 0.1,
        seed: Optional[int] = None,
        row_offset: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(probs, pred_sets)`` where ``pred_sets`` is a bool array of shape ``(n_test, C)``."""
        if not self._calibrated:
            raise RuntimeError("ConformalClassifier is not calibrated yet.")
        if self.model is None:
            raise ValueError("ConformalClassifier has no wrapped model; call predict_sets_from_probs().")
        raw_probs = self.model.predict(X) if hasattr(self.model, "predict") else self.model(X)
        probs = _expand_binary_probs(raw_probs, "probs_test")
        sets = self.predict_sets_from_probs(probs, alpha=alpha, seed=seed, row_offset=row_offset)
        return probs, sets
