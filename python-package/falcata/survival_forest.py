# coding: utf-8
"""CPU & CUDA Random Survival Forests (Ishwaran et al., 2008)."""

import ctypes
import threading
import weakref
from dataclasses import dataclass
from os import environ
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple, Union

import numpy as np

from .basic import FalcataError, _cuda_predictor_usable, _safe_call
from .libpath import _LIB

__all__ = [
    "RandomSurvivalForest",
    "concordance_index",
    "integrated_brier_score",
]

_CRITERION_MAP = {
    "logrank": 0,
    "logrank_score": 1,
    "logrankscore": 1,
    "breslow": 2,
    "gehan_breslow": 2,
}

_FLC_SF_FIT: Any = None
_FLC_SF_FREE: Any = None
_FLC_SF_PREDICT_RISK: Any = None
_FLC_SF_PREDICT_CHF: Any = None
_FLC_SF_PREDICT_SURV: Any = None
_FLC_SF_GET_INFO: Any = None
_FLC_SF_SET_FEATURE_NAMES: Any = None
_FLC_SF_GET_FEATURE_NAMES: Any = None
_FLC_SF_SAVE_TO_FILE: Any = None
_FLC_SF_SAVE_TO_BUFFER: Any = None
_FLC_SF_LOAD_FROM_FILE: Any = None
_FLC_SF_LOAD_FROM_BUFFER: Any = None
_FLC_SF_C_INDEX: Any = None
_FLC_SF_IBS: Any = None

if environ.get("FALCATA_BUILD_DOC", "False") != "True":
    _FLC_SF_FIT = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # data_row_major
        ctypes.c_int64,  # nrow
        ctypes.c_int32,  # ncol
        ctypes.c_void_p,  # time
        ctypes.c_void_p,  # event
        ctypes.c_void_p,  # sample_weight
        ctypes.c_int32,  # num_trees
        ctypes.c_int32,  # max_depth
        ctypes.c_int32,  # max_leaves
        ctypes.c_int32,  # max_bins
        ctypes.c_int32,  # max_time_grid
        ctypes.c_int32,  # min_samples_leaf
        ctypes.c_int32,  # min_events_leaf
        ctypes.c_int32,  # criterion
        ctypes.c_int32,  # bootstrap
        ctypes.c_double,  # subsample_fraction
        ctypes.c_double,  # colsample_fraction
        ctypes.c_int32,  # honest
        ctypes.c_double,  # honest_fraction
        ctypes.c_int32,  # compute_oob
        ctypes.c_int32,  # use_cuda
        ctypes.c_int32,  # gpu_device_id
        ctypes.c_uint64,  # seed
        ctypes.c_int32,  # num_threads
        ctypes.POINTER(ctypes.c_void_p),  # out_handle
    )(("FLC_SurvivalForestFit", _LIB))
    _FLC_SF_FREE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)(("FLC_SurvivalForestFree", _LIB))
    _FLC_SF_PREDICT_RISK = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # handle
        ctypes.c_void_p,  # data_row_major
        ctypes.c_int64,  # nrow
        ctypes.c_int32,  # ncol
        ctypes.c_int32,  # use_cuda
        ctypes.c_int32,  # num_threads
        ctypes.c_void_p,  # out_risk
    )(("FLC_SurvivalForestPredictRisk", _LIB))
    _FLC_SF_PREDICT_CHF = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # handle
        ctypes.c_void_p,  # data_row_major
        ctypes.c_int64,  # nrow
        ctypes.c_int32,  # ncol
        ctypes.c_int32,  # use_cuda
        ctypes.c_int32,  # num_threads
        ctypes.c_void_p,  # out_chf
    )(("FLC_SurvivalForestPredictCHF", _LIB))
    _FLC_SF_PREDICT_SURV = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # handle
        ctypes.c_void_p,  # data_row_major
        ctypes.c_int64,  # nrow
        ctypes.c_int32,  # ncol
        ctypes.c_int32,  # use_cuda
        ctypes.c_int32,  # num_threads
        ctypes.c_void_p,  # out_surv
    )(("FLC_SurvivalForestPredictSurvival", _LIB))
    _FLC_SF_GET_INFO = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # handle
        ctypes.POINTER(ctypes.c_int32),  # out_num_trees
        ctypes.POINTER(ctypes.c_int32),  # out_num_features
        ctypes.POINTER(ctypes.c_int32),  # out_num_times
        ctypes.POINTER(ctypes.c_int32),  # out_num_leaves_total
        ctypes.POINTER(ctypes.c_int32),  # out_has_oob
        ctypes.POINTER(ctypes.c_int32),  # out_oob_len
        ctypes.POINTER(ctypes.c_double),  # out_oob_c_index
        ctypes.c_void_p,  # out_time_grid
        ctypes.c_void_p,  # out_feature_importances
        ctypes.c_void_p,  # out_oob_risk
    )(("FLC_SurvivalForestGetInfo", _LIB))
    _FLC_SF_SET_FEATURE_NAMES = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # handle
        ctypes.POINTER(ctypes.c_char_p),  # feature_names
        ctypes.c_int32,  # num_feature_names
    )(("FLC_SurvivalForestSetFeatureNames", _LIB))
    _FLC_SF_GET_FEATURE_NAMES = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # handle
        ctypes.POINTER(ctypes.c_int32),  # out_num_feature_names
        ctypes.c_int64,  # buffer_len
        ctypes.POINTER(ctypes.c_int64),  # out_required_len
        ctypes.c_char_p,  # out_buffer
    )(("FLC_SurvivalForestGetFeatureNames", _LIB))
    _FLC_SF_SAVE_TO_FILE = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_char_p,
    )(("FLC_SurvivalForestSaveToFile", _LIB))
    _FLC_SF_SAVE_TO_BUFFER = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_char_p,
    )(("FLC_SurvivalForestSaveToBuffer", _LIB))
    _FLC_SF_LOAD_FROM_FILE = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_void_p),
    )(("FLC_SurvivalForestLoadFromFile", _LIB))
    _FLC_SF_LOAD_FROM_BUFFER = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_void_p),
    )(("FLC_SurvivalForestLoadFromBuffer", _LIB))
    _FLC_SF_C_INDEX = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_double),
    )(("FLC_SurvivalConcordanceIndex", _LIB))
    _FLC_SF_IBS = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
    )(("FLC_SurvivalIntegratedBrierScore", _LIB))


class _RSFHandleBox:
    """Reference-counted C++ SurvivalForestHandle owner for thread-safe lifecycle management."""

    def __init__(self, raw_handle: ctypes.c_void_p) -> None:
        self.handle = raw_handle
        self._finalizer = weakref.finalize(self, _free_sf_handle, raw_handle)


def _free_sf_handle(raw_handle: ctypes.c_void_p) -> None:
    if raw_handle and raw_handle.value is not None and _FLC_SF_FREE is not None:
        _FLC_SF_FREE(raw_handle)


@dataclass(frozen=True)
class _FittedRSFState:
    box: _RSFHandleBox
    num_trees: int
    n_features_in: int
    num_times: int
    num_leaves_total: int
    time_grid: np.ndarray
    feature_importances: np.ndarray
    has_oob: bool
    oob_risk: Optional[np.ndarray]
    oob_score: Optional[float]
    feature_names: Optional[Tuple[str, ...]]


def _as_2d_float32(X: Any) -> Tuple[np.ndarray, Optional[Tuple[str, ...]]]:
    feat_names: Optional[Tuple[str, ...]] = None
    if hasattr(X, "columns"):
        feat_names = tuple(str(c) for c in X.columns)
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array for X, got shape {arr.shape}.")
    return np.ascontiguousarray(arr, dtype=np.float32), feat_names


def _unpack_survival_targets(
    time: Any,
    event: Optional[Any],
) -> Tuple[np.ndarray, np.ndarray]:
    """Accept either (time, event) arrays or a scikit-survival structured array with 2 fields."""
    arr_t = np.asarray(time)
    if event is None:
        if arr_t.dtype.names is not None and len(arr_t.dtype.names) == 2:
            # scikit-survival convention: (event_bool, time_float)
            f0, f1 = arr_t.dtype.names
            ev_raw = arr_t[f0]
            tm_raw = arr_t[f1]
            if ev_raw.dtype.kind == "b" or np.issubdtype(ev_raw.dtype, np.integer):
                ev_arr = np.ascontiguousarray(ev_raw.astype(np.uint8))
                tm_arr = np.ascontiguousarray(tm_raw.astype(np.float64))
                return tm_arr, ev_arr
        raise ValueError("event must be provided unless time is a structured (event, time) array.")

    if np.iscomplexobj(arr_t):
        raise ValueError("time must be real-valued.")
    tm_arr = np.ascontiguousarray(arr_t, dtype=np.float64).ravel()
    arr_e = np.asarray(event)
    if np.iscomplexobj(arr_e):
        raise ValueError("event must be binary (0/1 or bool).")
    if arr_e.dtype.kind == "b":
        ev_arr = np.ascontiguousarray(arr_e.astype(np.uint8)).ravel()
    else:
        ev_f = np.asarray(arr_e, dtype=np.float64).ravel()
        if not np.all(np.isfinite(ev_f)) or not np.all((ev_f == 0.0) | (ev_f == 1.0)):
            raise ValueError("event values must be strictly 0/1 or boolean.")
        ev_arr = np.ascontiguousarray(ev_f.astype(np.uint8))
    if tm_arr.shape[0] != ev_arr.shape[0]:
        raise ValueError(f"time and event length mismatch ({tm_arr.shape[0]} vs {ev_arr.shape[0]}).")
    return tm_arr, ev_arr


def _resolve_device(device: str) -> int:
    d = str(device).strip().lower()
    if d == "cpu":
        return 0
    if d in ("cuda", "gpu"):
        return 1
    if d == "auto":
        return 1 if _cuda_predictor_usable() else 0
    raise ValueError(f"Unknown device {device!r}; expected 'cpu', 'cuda', or 'auto'.")


def _read_state_from_handle(
    raw_handle: ctypes.c_void_p,
    fallback_feature_names: Optional[Tuple[str, ...]] = None,
) -> _FittedRSFState:
    box = _RSFHandleBox(raw_handle)
    n_trees = ctypes.c_int32(0)
    n_feat = ctypes.c_int32(0)
    n_times = ctypes.c_int32(0)
    n_leaves = ctypes.c_int32(0)
    has_oob = ctypes.c_int32(0)
    oob_len = ctypes.c_int32(0)
    oob_c = ctypes.c_double(0.0)
    _safe_call(
        _FLC_SF_GET_INFO(
            box.handle,
            ctypes.byref(n_trees),
            ctypes.byref(n_feat),
            ctypes.byref(n_times),
            ctypes.byref(n_leaves),
            ctypes.byref(has_oob),
            ctypes.byref(oob_len),
            ctypes.byref(oob_c),
            None,
            None,
            None,
        )
    )
    time_grid = np.empty(n_times.value, dtype=np.float64)
    feat_imp = np.empty(n_feat.value, dtype=np.float64)
    oob_arr: Optional[np.ndarray] = None
    oob_ptr = None
    if has_oob.value != 0 and oob_len.value > 0:
        oob_arr = np.empty(oob_len.value, dtype=np.float64)
        oob_ptr = oob_arr.ctypes.data_as(ctypes.c_void_p)
    _safe_call(
        _FLC_SF_GET_INFO(
            box.handle,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            time_grid.ctypes.data_as(ctypes.c_void_p),
            feat_imp.ctypes.data_as(ctypes.c_void_p),
            oob_ptr,
        )
    )

    stored_names: Optional[Tuple[str, ...]] = None
    n_names = ctypes.c_int32(0)
    req_len = ctypes.c_int64(0)
    _safe_call(
        _FLC_SF_GET_FEATURE_NAMES(
            box.handle,
            ctypes.byref(n_names),
            ctypes.c_int64(0),
            ctypes.byref(req_len),
            None,
        )
    )
    if n_names.value > 0 and req_len.value > 0:
        buf = ctypes.create_string_buffer(req_len.value)
        _safe_call(
            _FLC_SF_GET_FEATURE_NAMES(
                box.handle,
                None,
                ctypes.c_int64(req_len.value),
                None,
                buf,
            )
        )
        raw_parts = buf.raw.split(b"\x00")[: n_names.value]
        stored_names = tuple(p.decode("utf-8") for p in raw_parts)
    elif fallback_feature_names is not None:
        stored_names = fallback_feature_names

    time_grid.setflags(write=False)
    feat_imp.setflags(write=False)
    if oob_arr is not None:
        oob_arr.setflags(write=False)

    return _FittedRSFState(
        box=box,
        num_trees=n_trees.value,
        n_features_in=n_feat.value,
        num_times=n_times.value,
        num_leaves_total=n_leaves.value,
        time_grid=time_grid,
        feature_importances=feat_imp,
        has_oob=bool(has_oob.value),
        oob_risk=oob_arr,
        oob_score=float(oob_c.value) if has_oob.value != 0 else None,
        feature_names=stored_names,
    )


def concordance_index(
    time: Any,
    event: Any,
    risk_score: Any,
    sample_weight: Optional[Any] = None,
) -> float:
    """Compute exact O(N log N) Harrell's Concordance Index (higher risk = shorter survival)."""
    tm, ev = _unpack_survival_targets(time, event)
    risk = np.ascontiguousarray(np.asarray(risk_score, dtype=np.float64)).ravel()
    if risk.shape[0] != tm.shape[0]:
        raise ValueError(f"risk_score length mismatch ({risk.shape[0]} vs {tm.shape[0]}).")
    sw_ptr = None
    sw_arr: Optional[np.ndarray] = None
    if sample_weight is not None:
        sw_arr = np.ascontiguousarray(np.asarray(sample_weight, dtype=np.float64)).ravel()
        if sw_arr.shape[0] != tm.shape[0]:
            raise ValueError("sample_weight length mismatch.")
        sw_ptr = sw_arr.ctypes.data_as(ctypes.c_void_p)
    out = ctypes.c_double(0.0)
    _safe_call(
        _FLC_SF_C_INDEX(
            tm.ctypes.data_as(ctypes.c_void_p),
            ev.ctypes.data_as(ctypes.c_void_p),
            risk.ctypes.data_as(ctypes.c_void_p),
            sw_ptr,
            ctypes.c_int64(tm.shape[0]),
            ctypes.byref(out),
        )
    )
    return float(out.value)


def integrated_brier_score(
    train_time: Any,
    train_event: Any,
    test_time: Any,
    test_event: Any,
    survival_probs: Any,
    time_grid: Any,
) -> float:
    """Compute Graf et al. (1999) IPCW Integrated Brier Score across time_grid."""
    tr_t, tr_e = _unpack_survival_targets(train_time, train_event)
    te_t, te_e = _unpack_survival_targets(test_time, test_event)
    tg = np.ascontiguousarray(np.asarray(time_grid, dtype=np.float64)).ravel()
    sp = np.ascontiguousarray(np.asarray(survival_probs, dtype=np.float64))
    if sp.ndim != 2 or sp.shape != (te_t.shape[0], tg.shape[0]):
        raise ValueError(f"survival_probs must have shape {(te_t.shape[0], tg.shape[0])}, got {sp.shape}.")
    out = ctypes.c_double(0.0)
    _safe_call(
        _FLC_SF_IBS(
            tr_t.ctypes.data_as(ctypes.c_void_p),
            tr_e.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int64(tr_t.shape[0]),
            te_t.ctypes.data_as(ctypes.c_void_p),
            te_e.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int64(te_t.shape[0]),
            sp.ctypes.data_as(ctypes.c_void_p),
            tg.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int32(tg.shape[0]),
            ctypes.byref(out),
        )
    )
    return float(out.value)


class RandomSurvivalForest:
    """CPU & CUDA Random Survival Forest (Ishwaran et al., 2008).

    Supports exact Mantel-Haenszel log-rank splitting (``"logrank"``), fast Martingale-residual
    log-rank score splitting (``"logrank_score"``), and Gehan-Breslow risk-set-weighted log-rank
    splitting (``"breslow"``), optional honest structure/estimation splitting, Nelson-Aalen CHF
    and Kaplan-Meier survival curve prediction, OOB C-index, and binary serialization.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 10,
        max_leaves: int = 64,
        max_bins: int = 255,
        max_time_grid: int = 256,
        min_samples_leaf: int = 10,
        min_events_leaf: int = 3,
        criterion: str = "logrank",
        bootstrap: bool = True,
        subsample_fraction: float = 0.632,
        colsample_fraction: Optional[float] = None,
        honest: bool = False,
        honest_fraction: float = 0.5,
        oob_score: bool = False,
        device: str = "cpu",
        gpu_device_id: int = 0,
        random_state: int = 42,
        n_jobs: int = 0,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.max_leaves = int(max_leaves)
        self.max_bins = int(max_bins)
        self.max_time_grid = int(max_time_grid)
        self.min_samples_leaf = int(min_samples_leaf)
        self.min_events_leaf = int(min_events_leaf)
        self.criterion = str(criterion)
        self.bootstrap = bool(bootstrap)
        self.subsample_fraction = float(subsample_fraction)
        self.colsample_fraction = None if colsample_fraction is None else float(colsample_fraction)
        self.honest = bool(honest)
        self.honest_fraction = float(honest_fraction)
        self.oob_score = bool(oob_score)
        self.device = str(device)
        self.gpu_device_id = int(gpu_device_id)
        self.random_state = int(random_state)
        self.n_jobs = int(n_jobs)
        self._state_lock = threading.RLock()
        self._state: Optional[_FittedRSFState] = None

    def _acquire_state(self) -> _FittedRSFState:
        with self._state_lock:
            if self._state is None:
                raise FalcataError("RandomSurvivalForest is not fitted yet. Call fit() first.")
            return self._state

    @property
    def time_grid_(self) -> np.ndarray:
        """Strictly increasing survival evaluation grid."""
        return self._acquire_state().time_grid.copy()

    @property
    def event_times_(self) -> np.ndarray:
        """Alias for ``time_grid_`` (scikit-survival compatibility)."""
        return self.time_grid_

    @property
    def feature_importances_(self) -> np.ndarray:
        """Normalized split-score-weighted feature importances."""
        return self._acquire_state().feature_importances.copy()

    @property
    def n_features_in_(self) -> int:
        """Number of input features seen during fit."""
        return self._acquire_state().n_features_in

    @property
    def feature_names_in_(self) -> Optional[np.ndarray]:
        """Optional feature names seen during fit."""
        names = self._acquire_state().feature_names
        return None if names is None else np.asarray(names, dtype=object)

    @property
    def oob_risk_(self) -> Optional[np.ndarray]:
        """Out-of-bag training risk predictions when ``oob_score=True``."""
        r = self._acquire_state().oob_risk
        return None if r is None else r.copy()

    @property
    def oob_score_(self) -> Optional[float]:
        """Out-of-bag Harrell's C-index when ``oob_score=True``."""
        return self._acquire_state().oob_score

    def fit(
        self,
        X: Any,
        time: Any,
        event: Optional[Any] = None,
        sample_weight: Optional[Any] = None,
        feature_names: Optional[Sequence[str]] = None,
    ) -> "RandomSurvivalForest":
        """Fit the Random Survival Forest on right-censored survival data."""
        crit_key = self.criterion.strip().lower()
        if crit_key not in _CRITERION_MAP:
            raise ValueError(f"Unknown criterion {self.criterion!r}; expected one of {sorted(_CRITERION_MAP)}.")
        crit_id = _CRITERION_MAP[crit_key]
        use_cuda = _resolve_device(self.device)

        X_f32, df_names = _as_2d_float32(X)
        nrow, ncol = X_f32.shape
        tm, ev = _unpack_survival_targets(time, event)
        if tm.shape[0] != nrow:
            raise ValueError(f"X has {nrow} rows, but time/event has {tm.shape[0]} rows.")

        resolved_names: Optional[Tuple[str, ...]] = None
        if feature_names is not None:
            names_list = [str(n) for n in feature_names]
            if len(names_list) != ncol:
                raise ValueError(f"feature_names length ({len(names_list)}) must match X.shape[1] ({ncol}).")
            resolved_names = tuple(names_list)
        elif df_names is not None:
            resolved_names = df_names

        sw_ptr = None
        sw_arr: Optional[np.ndarray] = None
        if sample_weight is not None:
            sw_arr = np.ascontiguousarray(np.asarray(sample_weight, dtype=np.float64)).ravel()
            if sw_arr.shape[0] != nrow:
                raise ValueError(f"sample_weight length ({sw_arr.shape[0]}) must match nrow ({nrow}).")
            sw_ptr = sw_arr.ctypes.data_as(ctypes.c_void_p)

        colsample = 0.0 if self.colsample_fraction is None else float(self.colsample_fraction)
        if self.random_state < 0:
            raise ValueError("random_state must be >= 0.")

        out_handle = ctypes.c_void_p(None)
        _safe_call(
            _FLC_SF_FIT(
                X_f32.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_int64(nrow),
                ctypes.c_int32(ncol),
                tm.ctypes.data_as(ctypes.c_void_p),
                ev.ctypes.data_as(ctypes.c_void_p),
                sw_ptr,
                ctypes.c_int32(self.n_estimators),
                ctypes.c_int32(self.max_depth),
                ctypes.c_int32(self.max_leaves),
                ctypes.c_int32(self.max_bins),
                ctypes.c_int32(self.max_time_grid),
                ctypes.c_int32(self.min_samples_leaf),
                ctypes.c_int32(self.min_events_leaf),
                ctypes.c_int32(crit_id),
                ctypes.c_int32(1 if self.bootstrap else 0),
                ctypes.c_double(self.subsample_fraction),
                ctypes.c_double(colsample),
                ctypes.c_int32(1 if self.honest else 0),
                ctypes.c_double(self.honest_fraction),
                ctypes.c_int32(1 if self.oob_score else 0),
                ctypes.c_int32(use_cuda),
                ctypes.c_int32(self.gpu_device_id),
                ctypes.c_uint64(self.random_state),
                ctypes.c_int32(self.n_jobs),
                ctypes.byref(out_handle),
            )
        )

        if resolved_names is not None:
            enc = [n.encode("utf-8") for n in resolved_names]
            arr_c = (ctypes.c_char_p * len(enc))(*enc)
            _safe_call(_FLC_SF_SET_FEATURE_NAMES(out_handle, arr_c, ctypes.c_int32(len(enc))))

        new_state = _read_state_from_handle(out_handle, fallback_feature_names=resolved_names)
        with self._state_lock:
            self._state = new_state
        return self

    def predict(self, X: Any, device: Optional[str] = None) -> np.ndarray:
        """Predict scalar ensemble mortality risk scores (higher = higher risk / shorter survival)."""
        state = self._acquire_state()
        use_cuda = _resolve_device(self.device if device is None else device)
        X_f32, _ = _as_2d_float32(X)
        nrow, ncol = X_f32.shape
        if ncol != state.n_features_in:
            raise ValueError(f"Expected {state.n_features_in} features, got {ncol}.")
        out = np.empty(nrow, dtype=np.float64)
        if nrow > 0:
            _safe_call(
                _FLC_SF_PREDICT_RISK(
                    state.box.handle,
                    X_f32.ctypes.data_as(ctypes.c_void_p),
                    ctypes.c_int64(nrow),
                    ctypes.c_int32(ncol),
                    ctypes.c_int32(use_cuda),
                    ctypes.c_int32(self.n_jobs),
                    out.ctypes.data_as(ctypes.c_void_p),
                )
            )
        return out

    def predict_cumulative_hazard_function(
        self,
        X: Any,
        device: Optional[str] = None,
    ) -> np.ndarray:
        """Predict ensemble Nelson-Aalen Cumulative Hazard Function on ``time_grid_`` (shape ``[N, M]``)."""
        state = self._acquire_state()
        use_cuda = _resolve_device(self.device if device is None else device)
        X_f32, _ = _as_2d_float32(X)
        nrow, ncol = X_f32.shape
        if ncol != state.n_features_in:
            raise ValueError(f"Expected {state.n_features_in} features, got {ncol}.")
        out = np.empty((nrow, state.num_times), dtype=np.float64)
        if nrow > 0:
            _safe_call(
                _FLC_SF_PREDICT_CHF(
                    state.box.handle,
                    X_f32.ctypes.data_as(ctypes.c_void_p),
                    ctypes.c_int64(nrow),
                    ctypes.c_int32(ncol),
                    ctypes.c_int32(use_cuda),
                    ctypes.c_int32(self.n_jobs),
                    out.ctypes.data_as(ctypes.c_void_p),
                )
            )
        return out

    def predict_survival_function(
        self,
        X: Any,
        device: Optional[str] = None,
    ) -> np.ndarray:
        """Predict ensemble Kaplan-Meier survival function ``S(t | x)`` on ``time_grid_`` (shape ``[N, M]``)."""
        state = self._acquire_state()
        use_cuda = _resolve_device(self.device if device is None else device)
        X_f32, _ = _as_2d_float32(X)
        nrow, ncol = X_f32.shape
        if ncol != state.n_features_in:
            raise ValueError(f"Expected {state.n_features_in} features, got {ncol}.")
        out = np.empty((nrow, state.num_times), dtype=np.float64)
        if nrow > 0:
            _safe_call(
                _FLC_SF_PREDICT_SURV(
                    state.box.handle,
                    X_f32.ctypes.data_as(ctypes.c_void_p),
                    ctypes.c_int64(nrow),
                    ctypes.c_int32(ncol),
                    ctypes.c_int32(use_cuda),
                    ctypes.c_int32(self.n_jobs),
                    out.ctypes.data_as(ctypes.c_void_p),
                )
            )
        return out

    def score(
        self,
        X: Any,
        time: Any,
        event: Optional[Any] = None,
        sample_weight: Optional[Any] = None,
        device: Optional[str] = None,
    ) -> float:
        """Return Harrell's Concordance Index on ``(X, time, event)``."""
        risk = self.predict(X, device=device)
        return concordance_index(time, event, risk, sample_weight=sample_weight)

    def save_model(self, filename: Union[str, Path]) -> None:
        """Save the fitted RandomSurvivalForest to a binary ``FLSF`` file."""
        state = self._acquire_state()
        path_bytes = str(Path(filename)).encode("utf-8")
        _safe_call(_FLC_SF_SAVE_TO_FILE(state.box.handle, path_bytes))

    @classmethod
    def load_model(
        cls,
        filename: Union[str, Path],
        device: str = "cpu",
        gpu_device_id: int = 0,
        n_jobs: int = 0,
    ) -> "RandomSurvivalForest":
        """Load a serialized RandomSurvivalForest from a binary ``FLSF`` file."""
        _resolve_device(device)
        out_handle = ctypes.c_void_p(None)
        path_bytes = str(Path(filename)).encode("utf-8")
        _safe_call(_FLC_SF_LOAD_FROM_FILE(path_bytes, ctypes.c_int32(gpu_device_id), ctypes.byref(out_handle)))
        state = _read_state_from_handle(out_handle)
        obj = cls(
            n_estimators=state.num_trees,
            device=device,
            gpu_device_id=gpu_device_id,
            n_jobs=n_jobs,
        )
        obj._state = state
        return obj

    def __getstate__(self) -> dict:
        with self._state_lock:
            state = self._state
            params: dict = {
                "n_estimators": self.n_estimators,
                "max_depth": self.max_depth,
                "max_leaves": self.max_leaves,
                "max_bins": self.max_bins,
                "max_time_grid": self.max_time_grid,
                "min_samples_leaf": self.min_samples_leaf,
                "min_events_leaf": self.min_events_leaf,
                "criterion": self.criterion,
                "bootstrap": self.bootstrap,
                "subsample_fraction": self.subsample_fraction,
                "colsample_fraction": self.colsample_fraction,
                "honest": self.honest,
                "honest_fraction": self.honest_fraction,
                "oob_score": self.oob_score,
                "device": self.device,
                "gpu_device_id": self.gpu_device_id,
                "random_state": self.random_state,
                "n_jobs": self.n_jobs,
            }
            payload: Optional[bytes] = None
            if state is not None:
                req = ctypes.c_int64(0)
                _safe_call(_FLC_SF_SAVE_TO_BUFFER(state.box.handle, ctypes.c_int64(0), ctypes.byref(req), None))
                buf = ctypes.create_string_buffer(req.value)
                written = ctypes.c_int64(0)
                _safe_call(
                    _FLC_SF_SAVE_TO_BUFFER(state.box.handle, ctypes.c_int64(req.value), ctypes.byref(written), buf)
                )
                payload = buf.raw[: written.value]
            return {"params": params, "payload": payload}

    def __setstate__(self, d: dict) -> None:
        params = d["params"]
        self.n_estimators = int(params["n_estimators"])
        self.max_depth = int(params["max_depth"])
        self.max_leaves = int(params["max_leaves"])
        self.max_bins = int(params["max_bins"])
        self.max_time_grid = int(params["max_time_grid"])
        self.min_samples_leaf = int(params["min_samples_leaf"])
        self.min_events_leaf = int(params["min_events_leaf"])
        self.criterion = str(params["criterion"])
        self.bootstrap = bool(params["bootstrap"])
        self.subsample_fraction = float(params["subsample_fraction"])
        self.colsample_fraction = params["colsample_fraction"]
        self.honest = bool(params["honest"])
        self.honest_fraction = float(params["honest_fraction"])
        self.oob_score = bool(params["oob_score"])
        self.device = str(params["device"])
        self.gpu_device_id = int(params["gpu_device_id"])
        self.random_state = int(params["random_state"])
        self.n_jobs = int(params["n_jobs"])
        self._state_lock = threading.RLock()
        self._state = None
        payload: Optional[bytes] = d.get("payload")
        if payload is not None:
            out_handle = ctypes.c_void_p(None)
            _safe_call(
                _FLC_SF_LOAD_FROM_BUFFER(
                    payload,
                    ctypes.c_int64(len(payload)),
                    ctypes.c_int32(self.gpu_device_id),
                    ctypes.byref(out_handle),
                )
            )
            self._state = _read_state_from_handle(out_handle)
