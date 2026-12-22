# coding: utf-8
"""CPU & CUDA Random Survival Forests (Ishwaran et al., 2008)."""

import ctypes
import threading
import weakref
from dataclasses import dataclass
from os import environ
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np

from .basic import FalcataError, _cuda_predictor_usable, _safe_call
from .libpath import _LIB

__all__ = [
    "RandomSurvivalForest",
    "concordance_index",
    "integrated_brier_score",
]

_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1
_UINT64_MAX = (1 << 64) - 1

_CRITERION_MAP = {
    "logrank": 0,
    "logrank_score": 1,
    "logrankscore": 1,
    "breslow": 2,
    "gehan_breslow": 2,
}

_INV_CRITERION_MAP = {
    0: "logrank",
    1: "logrank_score",
    2: "breslow",
}

_FLC_SF_FIT: Any = None
_FLC_SF_FREE: Any = None
_FLC_SF_PREDICT_RISK: Any = None
_FLC_SF_PREDICT_CHF: Any = None
_FLC_SF_PREDICT_SURV: Any = None
_FLC_SF_GET_INFO: Any = None
_FLC_SF_GET_CONFIG: Any = None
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
    _FLC_SF_GET_CONFIG = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # handle
        ctypes.POINTER(ctypes.c_int32),  # out_num_trees
        ctypes.POINTER(ctypes.c_int32),  # out_max_depth
        ctypes.POINTER(ctypes.c_int32),  # out_max_leaves
        ctypes.POINTER(ctypes.c_int32),  # out_max_bins
        ctypes.POINTER(ctypes.c_int32),  # out_max_time_grid
        ctypes.POINTER(ctypes.c_int32),  # out_min_samples_leaf
        ctypes.POINTER(ctypes.c_int32),  # out_min_events_leaf
        ctypes.POINTER(ctypes.c_int32),  # out_criterion
        ctypes.POINTER(ctypes.c_int32),  # out_bootstrap
        ctypes.POINTER(ctypes.c_double),  # out_subsample_fraction
        ctypes.POINTER(ctypes.c_double),  # out_colsample_fraction
        ctypes.POINTER(ctypes.c_int32),  # out_honest
        ctypes.POINTER(ctypes.c_double),  # out_honest_fraction
        ctypes.POINTER(ctypes.c_int32),  # out_has_oob
        ctypes.POINTER(ctypes.c_uint64),  # out_seed
    )(("FLC_SurvivalForestGetConfig", _LIB))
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


def _check_int32(val: int, name: str) -> ctypes.c_int32:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(val).__name__}.")
    iv = int(val)
    if iv < _INT32_MIN or iv > _INT32_MAX:
        raise ValueError(f"{name} ({iv}) is outside the 32-bit signed integer range.")
    return ctypes.c_int32(iv)


def _check_uint64(val: int, name: str) -> ctypes.c_uint64:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(val).__name__}.")
    iv = int(val)
    if iv < 0 or iv > _UINT64_MAX:
        raise ValueError(f"{name} ({iv}) is outside the 64-bit unsigned integer range.")
    return ctypes.c_uint64(iv)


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
    arr = np.asarray(X)
    if np.iscomplexobj(arr):
        raise ValueError("X must be real-valued.")
    arr_f32 = np.asarray(arr, dtype=np.float32)
    if arr_f32.ndim != 2:
        raise ValueError(f"Expected 2D array for X, got shape {arr_f32.shape}.")
    return np.ascontiguousarray(arr_f32, dtype=np.float32), feat_names


def _validate_and_convert_targets(time_raw: Any, event_raw: Any) -> Tuple[np.ndarray, np.ndarray]:
    arr_t = np.asarray(time_raw)
    arr_e = np.asarray(event_raw)
    if arr_t.ndim != 1:
        raise ValueError(f"time must be 1D, got shape {arr_t.shape}.")
    if arr_e.ndim != 1:
        raise ValueError(f"event must be 1D, got shape {arr_e.shape}.")
    if np.iscomplexobj(arr_t):
        raise ValueError("time must be real-valued.")
    if np.iscomplexobj(arr_e):
        raise ValueError("event must be binary (0/1 or bool).")
    tm_arr = np.ascontiguousarray(arr_t, dtype=np.float64)
    if arr_e.dtype.kind == "b":
        ev_arr = np.ascontiguousarray(arr_e.astype(np.uint8))
    elif np.issubdtype(arr_e.dtype, np.integer):
        if not np.all((arr_e == 0) | (arr_e == 1)):
            raise ValueError("event values must be strictly 0/1 or boolean.")
        ev_arr = np.ascontiguousarray(arr_e.astype(np.uint8))
    else:
        ev_f = np.asarray(arr_e, dtype=np.float64)
        if not np.all(np.isfinite(ev_f)) or not np.all((ev_f == 0.0) | (ev_f == 1.0)):
            raise ValueError("event values must be strictly 0/1 or boolean.")
        ev_arr = np.ascontiguousarray(ev_f.astype(np.uint8))
    if tm_arr.shape[0] != ev_arr.shape[0]:
        raise ValueError(f"time and event length mismatch ({tm_arr.shape[0]} vs {ev_arr.shape[0]}).")
    return tm_arr, ev_arr


def _unpack_survival_targets(
    time: Any,
    event: Optional[Any],
) -> Tuple[np.ndarray, np.ndarray]:
    """Accept either (time, event) arrays or a 1D scikit-survival structured (event, time) array."""
    if event is None:
        arr_t = np.asarray(time)
        if arr_t.ndim != 1 or arr_t.dtype.names is None or len(arr_t.dtype.names) != 2:
            raise ValueError("event must be provided unless time is a 1D structured (event, time) array.")
        f0, f1 = arr_t.dtype.names
        return _validate_and_convert_targets(arr_t[f1], arr_t[f0])
    return _validate_and_convert_targets(time, event)


def _resolve_device(device: str) -> int:
    d = str(device).strip().lower()
    if d == "cpu":
        return 0
    if d in ("cuda", "gpu"):
        return 1
    if d == "auto":
        return 1 if _cuda_predictor_usable() else 0
    raise ValueError(f"Unknown device {device!r}; expected 'cpu', 'cuda', or 'auto'.")


def _read_config_from_handle(handle: ctypes.c_void_p) -> Dict[str, Any]:
    n_trees = ctypes.c_int32(0)
    max_depth = ctypes.c_int32(0)
    max_leaves = ctypes.c_int32(0)
    max_bins = ctypes.c_int32(0)
    max_time_grid = ctypes.c_int32(0)
    min_samples = ctypes.c_int32(0)
    min_events = ctypes.c_int32(0)
    criterion = ctypes.c_int32(0)
    bootstrap = ctypes.c_int32(0)
    sub_frac = ctypes.c_double(0.0)
    col_frac = ctypes.c_double(0.0)
    honest = ctypes.c_int32(0)
    honest_frac = ctypes.c_double(0.0)
    has_oob = ctypes.c_int32(0)
    seed = ctypes.c_uint64(0)
    _safe_call(
        _FLC_SF_GET_CONFIG(
            handle,
            ctypes.byref(n_trees),
            ctypes.byref(max_depth),
            ctypes.byref(max_leaves),
            ctypes.byref(max_bins),
            ctypes.byref(max_time_grid),
            ctypes.byref(min_samples),
            ctypes.byref(min_events),
            ctypes.byref(criterion),
            ctypes.byref(bootstrap),
            ctypes.byref(sub_frac),
            ctypes.byref(col_frac),
            ctypes.byref(honest),
            ctypes.byref(honest_frac),
            ctypes.byref(has_oob),
            ctypes.byref(seed),
        )
    )
    return {
        "n_estimators": int(n_trees.value),
        "max_depth": int(max_depth.value),
        "max_leaves": int(max_leaves.value),
        "max_bins": int(max_bins.value),
        "max_time_grid": int(max_time_grid.value),
        "min_samples_leaf": int(min_samples.value),
        "min_events_leaf": int(min_events.value),
        "criterion": _INV_CRITERION_MAP.get(int(criterion.value), "logrank"),
        "bootstrap": bool(bootstrap.value),
        "subsample_fraction": float(sub_frac.value),
        "colsample_fraction": None if col_frac.value <= 0.0 else float(col_frac.value),
        "honest": bool(honest.value),
        "honest_fraction": float(honest_frac.value),
        "oob_score": bool(has_oob.value),
        "random_state": int(seed.value),
    }


def _read_state_from_box(
    box: _RSFHandleBox,
    fallback_feature_names: Optional[Tuple[str, ...]] = None,
) -> _FittedRSFState:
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
    """Compute exact O(N log N) Harrell's Concordance Index (higher risk = shorter survival).

    Follows Harrell / scikit-survival tie conventions: tied (event, censored) pairs at the
    same time are comparable (censored outlives event); tied (event, event) pairs are excluded.
    """
    tm, ev = _unpack_survival_targets(time, event)
    arr_r = np.asarray(risk_score)
    if arr_r.ndim != 1 or np.iscomplexobj(arr_r):
        raise ValueError("risk_score must be a 1D real-valued array.")
    risk = np.ascontiguousarray(arr_r, dtype=np.float64)
    if risk.shape[0] != tm.shape[0]:
        raise ValueError(f"risk_score length mismatch ({risk.shape[0]} vs {tm.shape[0]}).")
    sw_ptr = None
    sw_arr: Optional[np.ndarray] = None
    if sample_weight is not None:
        arr_w = np.asarray(sample_weight)
        if arr_w.ndim != 1 or np.iscomplexobj(arr_w):
            raise ValueError("sample_weight must be a 1D real-valued array.")
        sw_arr = np.ascontiguousarray(arr_w, dtype=np.float64)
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
    arr_tg = np.asarray(time_grid)
    if arr_tg.ndim != 1 or np.iscomplexobj(arr_tg):
        raise ValueError("time_grid must be a 1D real-valued array.")
    tg = np.ascontiguousarray(arr_tg, dtype=np.float64)
    arr_sp = np.asarray(survival_probs)
    if np.iscomplexobj(arr_sp):
        raise ValueError("survival_probs must be real-valued.")
    sp = np.ascontiguousarray(arr_sp, dtype=np.float64)
    if sp.ndim != 2 or sp.shape != (te_t.shape[0], tg.shape[0]):
        raise ValueError(f"survival_probs must have shape {(te_t.shape[0], tg.shape[0])}, got {sp.shape}.")
    num_times_c = _check_int32(tg.shape[0], "len(time_grid)")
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
            num_times_c,
            ctypes.byref(out),
        )
    )
    return float(out.value)


class RandomSurvivalForest:
    """CPU & CUDA Random Survival Forest (Ishwaran et al., 2008).

    Supports exact Mantel-Haenszel log-rank splitting (``"logrank"``), finite-sample
    Martingale-residual log-rank score splitting (``"logrank_score"``), and Gehan-Breslow
    risk-set-weighted log-rank splitting (``"breslow"``), strictly disjoint honest
    structure/estimation splitting with ancestor backoff, exact uncoarsened Nelson-Aalen CHF
    and Kaplan-Meier survival curve prediction, OOB Harrell's C-index, and binary serialization.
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
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_leaves = max_leaves
        self.max_bins = max_bins
        self.max_time_grid = max_time_grid
        self.min_samples_leaf = min_samples_leaf
        self.min_events_leaf = min_events_leaf
        self.criterion = str(criterion)
        self.bootstrap = bool(bootstrap)
        self.subsample_fraction = float(subsample_fraction)
        self.colsample_fraction = None if colsample_fraction is None else float(colsample_fraction)
        self.honest = bool(honest)
        self.honest_fraction = float(honest_fraction)
        self.oob_score = bool(oob_score)
        self.device = str(device)
        self.gpu_device_id = gpu_device_id
        self.random_state = random_state
        self.n_jobs = n_jobs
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

        n_estimators_c = _check_int32(self.n_estimators, "n_estimators")
        max_depth_c = _check_int32(self.max_depth, "max_depth")
        max_leaves_c = _check_int32(self.max_leaves, "max_leaves")
        max_bins_c = _check_int32(self.max_bins, "max_bins")
        max_time_grid_c = _check_int32(self.max_time_grid, "max_time_grid")
        min_samples_c = _check_int32(self.min_samples_leaf, "min_samples_leaf")
        min_events_c = _check_int32(self.min_events_leaf, "min_events_leaf")
        gpu_dev_c = _check_int32(self.gpu_device_id, "gpu_device_id")
        seed_c = _check_uint64(self.random_state, "random_state")
        n_jobs_c = _check_int32(self.n_jobs, "n_jobs")

        X_f32, df_names = _as_2d_float32(X)
        nrow, ncol = X_f32.shape
        ncol_c = _check_int32(ncol, "X.shape[1]")
        tm, ev = _unpack_survival_targets(time, event)
        if tm.shape[0] != nrow:
            raise ValueError(f"X has {nrow} rows, but time/event has {tm.shape[0]} rows.")

        resolved_names: Optional[Tuple[str, ...]] = None
        if feature_names is not None:
            names_list = [str(n) for n in feature_names]
            if len(names_list) != ncol:
                raise ValueError(f"feature_names length ({len(names_list)}) must match X.shape[1] ({ncol}).")
            for nm in names_list:
                if "\x00" in nm:
                    raise ValueError("feature_names must not contain embedded NUL characters.")
            resolved_names = tuple(names_list)
        elif df_names is not None:
            for nm in df_names:
                if "\x00" in nm:
                    raise ValueError("feature_names must not contain embedded NUL characters.")
            resolved_names = df_names

        sw_ptr = None
        sw_arr: Optional[np.ndarray] = None
        if sample_weight is not None:
            arr_w = np.asarray(sample_weight)
            if arr_w.ndim != 1 or np.iscomplexobj(arr_w):
                raise ValueError("sample_weight must be a 1D real-valued array.")
            sw_arr = np.ascontiguousarray(arr_w, dtype=np.float64)
            if sw_arr.shape[0] != nrow:
                raise ValueError(f"sample_weight length ({sw_arr.shape[0]}) must match nrow ({nrow}).")
            sw_ptr = sw_arr.ctypes.data_as(ctypes.c_void_p)

        colsample = 0.0 if self.colsample_fraction is None else float(self.colsample_fraction)

        out_handle = ctypes.c_void_p(None)
        _safe_call(
            _FLC_SF_FIT(
                X_f32.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_int64(nrow),
                ncol_c,
                tm.ctypes.data_as(ctypes.c_void_p),
                ev.ctypes.data_as(ctypes.c_void_p),
                sw_ptr,
                n_estimators_c,
                max_depth_c,
                max_leaves_c,
                max_bins_c,
                max_time_grid_c,
                min_samples_c,
                min_events_c,
                ctypes.c_int32(crit_id),
                ctypes.c_int32(1 if self.bootstrap else 0),
                ctypes.c_double(self.subsample_fraction),
                ctypes.c_double(colsample),
                ctypes.c_int32(1 if self.honest else 0),
                ctypes.c_double(self.honest_fraction),
                ctypes.c_int32(1 if self.oob_score else 0),
                ctypes.c_int32(use_cuda),
                gpu_dev_c,
                seed_c,
                n_jobs_c,
                ctypes.byref(out_handle),
            )
        )
        # Assume ownership immediately so exceptions in metadata setup never leak the native handle.
        box = _RSFHandleBox(out_handle)

        if resolved_names is not None:
            enc = [n.encode("utf-8") for n in resolved_names]
            arr_c = (ctypes.c_char_p * len(enc))(*enc)
            _safe_call(_FLC_SF_SET_FEATURE_NAMES(box.handle, arr_c, ctypes.c_int32(len(enc))))

        new_state = _read_state_from_box(box, fallback_feature_names=resolved_names)
        with self._state_lock:
            self._state = new_state
        return self

    def predict(self, X: Any, device: Optional[str] = None) -> np.ndarray:
        """Predict scalar ensemble mortality risk scores (higher = higher risk / shorter survival)."""
        state = self._acquire_state()
        use_cuda = _resolve_device(self.device if device is None else device)
        n_jobs_c = _check_int32(self.n_jobs, "n_jobs")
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
                    n_jobs_c,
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
        n_jobs_c = _check_int32(self.n_jobs, "n_jobs")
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
                    n_jobs_c,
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
        n_jobs_c = _check_int32(self.n_jobs, "n_jobs")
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
                    n_jobs_c,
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
        gpu_dev_c = _check_int32(gpu_device_id, "gpu_device_id")
        _check_int32(n_jobs, "n_jobs")
        out_handle = ctypes.c_void_p(None)
        path_bytes = str(Path(filename)).encode("utf-8")
        _safe_call(_FLC_SF_LOAD_FROM_FILE(path_bytes, gpu_dev_c, ctypes.byref(out_handle)))
        box = _RSFHandleBox(out_handle)
        cfg = _read_config_from_handle(box.handle)
        state = _read_state_from_box(box)
        obj = cls(
            device=device,
            gpu_device_id=gpu_device_id,
            n_jobs=n_jobs,
            **cfg,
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
        self.n_estimators = params["n_estimators"]
        self.max_depth = params["max_depth"]
        self.max_leaves = params["max_leaves"]
        self.max_bins = params["max_bins"]
        self.max_time_grid = params["max_time_grid"]
        self.min_samples_leaf = params["min_samples_leaf"]
        self.min_events_leaf = params["min_events_leaf"]
        self.criterion = str(params["criterion"])
        self.bootstrap = bool(params["bootstrap"])
        self.subsample_fraction = float(params["subsample_fraction"])
        self.colsample_fraction = params["colsample_fraction"]
        self.honest = bool(params["honest"])
        self.honest_fraction = float(params["honest_fraction"])
        self.oob_score = bool(params["oob_score"])
        self.device = str(params["device"])
        self.gpu_device_id = params["gpu_device_id"]
        self.random_state = params["random_state"]
        self.n_jobs = params["n_jobs"]
        self._state_lock = threading.RLock()
        self._state = None
        payload: Optional[bytes] = d.get("payload")
        if payload is not None:
            gpu_dev_c = _check_int32(self.gpu_device_id, "gpu_device_id")
            out_handle = ctypes.c_void_p(None)
            _safe_call(
                _FLC_SF_LOAD_FROM_BUFFER(
                    payload,
                    ctypes.c_int64(len(payload)),
                    gpu_dev_c,
                    ctypes.byref(out_handle),
                )
            )
            self._state = _read_state_from_box(_RSFHandleBox(out_handle))
