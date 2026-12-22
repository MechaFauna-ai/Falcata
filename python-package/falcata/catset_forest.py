# coding: utf-8
"""CPU & CUDA Categorical-Set Decision Forests (Guillame-Bert et al., arXiv:2009.09991)."""

import ctypes
import weakref
from os import environ
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .basic import FalcataError, _cuda_predictor_usable, _safe_call
from .libpath import _LIB

__all__ = ["CatSetForest"]

_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1
_UINT64_MAX = (1 << 64) - 1

_OBJECTIVE_MAP = {
    "regression": 0,
    "l2": 0,
    "binary": 1,
    "multiclass": 2,
}
_INV_OBJECTIVE_MAP = {0: "regression", 1: "binary", 2: "multiclass"}

_BOOSTING_MAP = {
    "gbdt": 0,
    "rf": 1,
}
_INV_BOOSTING_MAP = {0: "gbdt", 1: "rf"}

_FLC_CS_FIT: Any = None
_FLC_CS_FREE: Any = None
_FLC_CS_PREDICT: Any = None
_FLC_CS_GET_INFO: Any = None
_FLC_CS_GET_CONFIG: Any = None
_FLC_CS_SAVE_TO_FILE: Any = None
_FLC_CS_SAVE_TO_BUFFER: Any = None
_FLC_CS_LOAD_FROM_FILE: Any = None
_FLC_CS_LOAD_FROM_BUFFER: Any = None

if environ.get("FALCATA_BUILD_DOC", "False") != "True":
    _FLC_CS_FIT = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # num_data_row_major
        ctypes.c_int64,  # nrow
        ctypes.c_int32,  # num_num_features
        ctypes.POINTER(ctypes.c_void_p),  # set_offsets
        ctypes.POINTER(ctypes.c_void_p),  # set_tokens
        ctypes.POINTER(ctypes.c_int32),  # set_vocab_sizes
        ctypes.c_int32,  # num_set_features
        ctypes.c_void_p,  # label
        ctypes.c_void_p,  # sample_weight
        ctypes.c_int32,  # objective
        ctypes.c_int32,  # boosting_type
        ctypes.c_int32,  # num_class
        ctypes.c_int32,  # num_trees
        ctypes.c_int32,  # max_depth
        ctypes.c_int32,  # max_leaves
        ctypes.c_int32,  # max_bins
        ctypes.c_int32,  # min_samples_leaf
        ctypes.c_double,  # min_sum_hessian_leaf
        ctypes.c_double,  # min_gain_to_split
        ctypes.c_double,  # learning_rate
        ctypes.c_double,  # lambda_l1
        ctypes.c_double,  # lambda_l2
        ctypes.c_double,  # subsample_fraction
        ctypes.c_double,  # colsample_fraction
        ctypes.c_int32,  # min_token_count
        ctypes.c_int32,  # max_selected_items
        ctypes.c_double,  # item_sampling_ratio
        ctypes.c_double,  # min_item_frequency
        ctypes.c_int32,  # use_cuda
        ctypes.c_int32,  # gpu_device_id
        ctypes.c_uint64,  # seed
        ctypes.c_int32,  # num_threads
        ctypes.POINTER(ctypes.c_void_p),  # out_handle
    )(("FLC_CatSetForestFit", _LIB))
    _FLC_CS_FREE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)(("FLC_CatSetForestFree", _LIB))
    _FLC_CS_PREDICT = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # handle
        ctypes.c_void_p,  # num_data_row_major
        ctypes.c_int64,  # nrow
        ctypes.c_int32,  # num_num_features
        ctypes.POINTER(ctypes.c_void_p),  # set_offsets
        ctypes.POINTER(ctypes.c_void_p),  # set_tokens
        ctypes.POINTER(ctypes.c_int32),  # set_vocab_sizes
        ctypes.c_int32,  # num_set_features
        ctypes.c_int32,  # raw_score
        ctypes.c_int32,  # use_cuda
        ctypes.c_int32,  # num_threads
        ctypes.c_void_p,  # out_preds
    )(("FLC_CatSetForestPredict", _LIB))
    _FLC_CS_GET_INFO = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # handle
        ctypes.POINTER(ctypes.c_int32),  # out_num_trees
        ctypes.POINTER(ctypes.c_int32),  # out_num_num_features
        ctypes.POINTER(ctypes.c_int32),  # out_num_set_features
        ctypes.POINTER(ctypes.c_int32),  # out_num_class
        ctypes.POINTER(ctypes.c_int32),  # out_num_leaves_total
        ctypes.c_void_p,  # out_vocab_sizes
        ctypes.c_void_p,  # out_feature_importances
    )(("FLC_CatSetForestGetInfo", _LIB))
    _FLC_CS_GET_CONFIG = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint64),
    )(("FLC_CatSetForestGetConfig", _LIB))
    _FLC_CS_SAVE_TO_FILE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p)(
        ("FLC_CatSetForestSaveToFile", _LIB)
    )
    _FLC_CS_SAVE_TO_BUFFER = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
    )(("FLC_CatSetForestSaveToBuffer", _LIB))
    _FLC_CS_LOAD_FROM_FILE = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_void_p),
    )(("FLC_CatSetForestLoadFromFile", _LIB))
    _FLC_CS_LOAD_FROM_BUFFER = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_void_p),
    )(("FLC_CatSetForestLoadFromBuffer", _LIB))


def _check_int32(val: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {type(val).__name__}")
    iv = int(val)
    if iv < _INT32_MIN or iv > _INT32_MAX:
        raise ValueError(f"{name}={iv} overflows int32")
    return iv


def _check_uint64(val: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {type(val).__name__}")
    iv = int(val)
    if iv < 0 or iv > _UINT64_MAX:
        raise ValueError(f"{name}={iv} must be in [0, 2^64 - 1]")
    return iv


def _free_handle(ptr: int) -> None:
    if ptr and _FLC_CS_FREE is not None:
        _FLC_CS_FREE(ctypes.c_void_p(ptr))


def _encode_set_column(
    col: Any,
    nrow: int,
    vocab_map: Optional[Dict[Any, int]] = None,
    expected_vocab_size: Optional[int] = None,
    fit: bool = True,
) -> Tuple[np.ndarray, np.ndarray, int, Optional[Dict[Any, int]]]:
    """Encode a categorical-set column into contiguous (offsets[int64], tokens[int32], vocab_size).

    Supports:
    - Pre-packed CSR tuple ``(offsets, tokens, vocab_size)`` for zero-overhead C/GPU ingestion.
    - Sequence of per-row token iterables (integers or hashable strings/objects).
    """
    if isinstance(col, tuple) and len(col) == 3:
        offs_in, toks_in, vsz = col
        offs = np.ascontiguousarray(offs_in, dtype=np.int64)
        toks = np.ascontiguousarray(toks_in, dtype=np.int32)
        if offs.ndim != 1 or offs.shape[0] != nrow + 1:
            raise ValueError(f"CSR offsets must have shape ({nrow + 1},), got {offs.shape}")
        if toks.ndim != 1 or toks.shape[0] != int(offs[-1]):
            raise ValueError(f"CSR tokens length {toks.shape} does not match offsets[-1]={offs[-1]}")
        v = _check_int32(int(vsz), "vocab_size")
        return offs, toks, v, None

    if len(col) != nrow:
        raise ValueError(f"Categorical-set column has {len(col)} rows, expected {nrow}")

    # Detect whether elements are integer token IDs or string/object tokens.
    if fit and vocab_map is None:
        is_int_col = True
        max_id = -1
        for row in col:
            for tok in row:
                if isinstance(tok, (int, np.integer)) and not isinstance(tok, bool):
                    iv = int(tok)
                    if iv < 0:
                        raise ValueError(f"Negative integer token ID {iv} during fit")
                    max_id = max(max_id, iv)
                else:
                    is_int_col = False
                    break
            if not is_int_col:
                break

        if is_int_col:
            offs = np.empty(nrow + 1, dtype=np.int64)
            offs[0] = 0
            flat: List[int] = []
            for i, row in enumerate(col):
                for tok in row:
                    flat.append(int(tok))
                offs[i + 1] = len(flat)
            toks = np.asarray(flat, dtype=np.int32)
            vsz = max(1, max_id + 1) if expected_vocab_size is None else int(expected_vocab_size)
            return offs, toks, vsz, None

        # Build deterministic sorted string/object vocabulary map.
        uniq_tokens = sorted({tok for row in col for tok in row}, key=str)
        vmap = {tok: idx for idx, tok in enumerate(uniq_tokens)}
        offs = np.empty(nrow + 1, dtype=np.int64)
        offs[0] = 0
        flat = []
        for i, row in enumerate(col):
            for tok in row:
                flat.append(vmap[tok])
            offs[i + 1] = len(flat)
        toks = np.asarray(flat, dtype=np.int32)
        return offs, toks, max(1, len(vmap)), vmap

    # Predict path.
    offs = np.empty(nrow + 1, dtype=np.int64)
    offs[0] = 0
    flat = []
    if vocab_map is not None:
        for i, row in enumerate(col):
            for tok in row:
                idx = vocab_map.get(tok, -1)
                if idx >= 0:
                    flat.append(idx)
            offs[i + 1] = len(flat)
        return offs, np.asarray(flat, dtype=np.int32), max(1, len(vocab_map)), vocab_map

    for i, row in enumerate(col):
        for tok in row:
            flat.append(int(tok))
        offs[i + 1] = len(flat)
    vsz = int(expected_vocab_size) if expected_vocab_size is not None else 1
    return offs, np.asarray(flat, dtype=np.int32), vsz, None


def _pack_set_columns_ctypes(
    encoded: List[Tuple[np.ndarray, np.ndarray, int]],
) -> Tuple[Any, Any, Any]:
    n_set = len(encoded)
    if n_set == 0:
        return None, None, None
    off_arr = (ctypes.c_void_p * n_set)()
    tok_arr = (ctypes.c_void_p * n_set)()
    voc_arr = (ctypes.c_int32 * n_set)()
    for c, (offs, toks, vsz) in enumerate(encoded):
        off_arr[c] = ctypes.c_void_p(offs.ctypes.data)
        tok_arr[c] = ctypes.c_void_p(toks.ctypes.data) if toks.size > 0 else ctypes.c_void_p(0)
        voc_arr[c] = ctypes.c_int32(vsz)
    return off_arr, tok_arr, voc_arr


class CatSetForest:
    """Native CPU & CUDA Categorical-Set Decision Forest (arXiv:2009.09991).

    Trains gradient-boosted trees (``boosting_type="gbdt"``) or random forests
    (``boosting_type="rf"``) natively on mixed dense numerical features and
    multi-valued categorical-set features (genres, tags, tokens) using exact
    two-way Fisher-ordered min-rank 1D histogram reductions and deterministic
    int64 fixed-point accumulation on both CPU and CUDA.
    """

    def __init__(
        self,
        *,
        objective: str = "regression",
        boosting_type: str = "gbdt",
        num_class: Optional[int] = None,
        n_estimators: int = 100,
        max_depth: int = 6,
        max_leaves: int = 31,
        max_bins: int = 255,
        min_samples_leaf: int = 5,
        min_sum_hessian_leaf: float = 1e-3,
        min_gain_to_split: float = 0.0,
        learning_rate: float = 0.1,
        lambda_l1: float = 0.0,
        lambda_l2: float = 1.0,
        subsample: float = 1.0,
        colsample_bytree: float = 1.0,
        min_token_count: int = 2,
        max_selected_items: int = 0,
        item_sampling_ratio: float = 1.0,
        min_item_frequency: float = 0.0,
        device: str = "auto",
        gpu_device_id: int = 0,
        random_state: int = 42,
        n_jobs: int = 0,
    ) -> None:
        self.objective = objective
        self.boosting_type = boosting_type
        self.num_class = num_class
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_leaves = max_leaves
        self.max_bins = max_bins
        self.min_samples_leaf = min_samples_leaf
        self.min_sum_hessian_leaf = min_sum_hessian_leaf
        self.min_gain_to_split = min_gain_to_split
        self.learning_rate = learning_rate
        self.lambda_l1 = lambda_l1
        self.lambda_l2 = lambda_l2
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.min_token_count = min_token_count
        self.max_selected_items = max_selected_items
        self.item_sampling_ratio = item_sampling_ratio
        self.min_item_frequency = min_item_frequency
        self.device = device
        self.gpu_device_id = gpu_device_id
        self.random_state = random_state
        self.n_jobs = n_jobs

        self._handle: Optional[ctypes.c_void_p] = None
        self._finalizer: Optional[weakref.finalize] = None
        self._vocab_maps: List[Optional[Dict[Any, int]]] = []
        self.vocab_sizes_: List[int] = []
        self.n_num_features_: int = 0
        self.n_set_features_: int = 0
        self.num_class_: int = 1
        self.num_leaves_total_: int = 0
        self.feature_importances_: Optional[np.ndarray] = None

    def _resolve_use_cuda(self) -> int:
        dev = str(self.device).lower()
        if dev == "cpu":
            return 0
        if dev in ("cuda", "gpu"):
            return 1
        if dev == "auto":
            return 1 if _cuda_predictor_usable() else 0
        raise ValueError(f"Unknown device={self.device!r}; expected 'auto', 'cpu', or 'cuda'")

    def _set_handle(self, handle: ctypes.c_void_p) -> None:
        if self._finalizer is not None:
            self._finalizer()
        self._handle = handle
        self._finalizer = weakref.finalize(self, _free_handle, int(handle.value or 0))
        self._refresh_metadata()

    def _refresh_metadata(self) -> None:
        if self._handle is None:
            return
        n_trees = ctypes.c_int32(0)
        n_num = ctypes.c_int32(0)
        n_set = ctypes.c_int32(0)
        n_cls = ctypes.c_int32(0)
        n_leaves = ctypes.c_int32(0)
        _safe_call(
            _FLC_CS_GET_INFO(
                self._handle,
                ctypes.byref(n_trees),
                ctypes.byref(n_num),
                ctypes.byref(n_set),
                ctypes.byref(n_cls),
                ctypes.byref(n_leaves),
                None,
                None,
            )
        )
        self.n_num_features_ = int(n_num.value)
        self.n_set_features_ = int(n_set.value)
        self.num_class_ = int(n_cls.value)
        self.num_leaves_total_ = int(n_leaves.value)

        voc_buf = np.zeros(max(1, self.n_set_features_), dtype=np.int32)
        imp_buf = np.zeros(max(1, self.n_num_features_ + self.n_set_features_), dtype=np.float64)
        _safe_call(
            _FLC_CS_GET_INFO(
                self._handle,
                None,
                None,
                None,
                None,
                None,
                ctypes.c_void_p(voc_buf.ctypes.data) if self.n_set_features_ > 0 else None,
                ctypes.c_void_p(imp_buf.ctypes.data),
            )
        )
        self.vocab_sizes_ = voc_buf[: self.n_set_features_].tolist()
        self.feature_importances_ = imp_buf[: self.n_num_features_ + self.n_set_features_].copy()

    def fit(
        self,
        X_sets: Optional[Sequence[Any]],
        y: Any,
        *,
        X_num: Optional[Any] = None,
        sample_weight: Optional[Any] = None,
        vocab_sizes: Optional[Sequence[Optional[int]]] = None,
    ) -> "CatSetForest":
        """Fit CatSetForest on categorical-set columns ``X_sets`` and optional dense numerical matrix ``X_num``."""
        y_arr = np.ascontiguousarray(y, dtype=np.float64)
        if y_arr.ndim != 1:
            raise ValueError(f"y must be 1D, got shape {y_arr.shape}")
        nrow = int(y_arr.shape[0])
        if nrow < 1:
            raise ValueError("Cannot fit on empty dataset (nrow == 0)")

        obj_key = str(self.objective).lower()
        if obj_key not in _OBJECTIVE_MAP:
            raise ValueError(f"Unknown objective={self.objective!r}; expected regression, binary, or multiclass")
        obj_code = _OBJECTIVE_MAP[obj_key]

        boost_key = str(self.boosting_type).lower()
        if boost_key not in _BOOSTING_MAP:
            raise ValueError(f"Unknown boosting_type={self.boosting_type!r}; expected 'gbdt' or 'rf'")
        boost_code = _BOOSTING_MAP[boost_key]

        if obj_code == 2:
            if self.num_class is None:
                n_cls = int(np.max(y_arr)) + 1
            else:
                n_cls = _check_int32(self.num_class, "num_class")
        else:
            n_cls = 1

        # Prepare dense numerical matrix.
        num_arr: Optional[np.ndarray] = None
        n_num = 0
        if X_num is not None:
            num_arr = np.ascontiguousarray(X_num, dtype=np.float32)
            if num_arr.ndim != 2 or num_arr.shape[0] != nrow:
                raise ValueError(f"X_num must have shape ({nrow}, P_num), got {num_arr.shape}")
            n_num = int(num_arr.shape[1])

        # Prepare categorical-set columns.
        set_cols_in = list(X_sets) if X_sets is not None else []
        n_set = len(set_cols_in)
        if n_num + n_set < 1:
            raise ValueError("Provide at least one categorical-set column in X_sets or numerical column in X_num")
        if vocab_sizes is not None and len(vocab_sizes) != n_set:
            raise ValueError(f"vocab_sizes length ({len(vocab_sizes)}) must match len(X_sets) ({n_set})")

        encoded: List[Tuple[np.ndarray, np.ndarray, int]] = []
        vmaps: List[Optional[Dict[Any, int]]] = []
        for idx, col in enumerate(set_cols_in):
            ev = None if vocab_sizes is None else vocab_sizes[idx]
            offs, toks, vsz, vmap = _encode_set_column(col, nrow, vocab_map=None, expected_vocab_size=ev, fit=True)
            encoded.append((offs, toks, vsz))
            vmaps.append(vmap)

        w_arr: Optional[np.ndarray] = None
        if sample_weight is not None:
            w_arr = np.ascontiguousarray(sample_weight, dtype=np.float64)
            if w_arr.ndim != 1 or w_arr.shape[0] != nrow:
                raise ValueError(f"sample_weight must have shape ({nrow},), got {w_arr.shape}")

        off_arr, tok_arr, voc_arr = _pack_set_columns_ctypes(encoded)
        out_handle = ctypes.c_void_p(0)
        _safe_call(
            _FLC_CS_FIT(
                ctypes.c_void_p(num_arr.ctypes.data) if (num_arr is not None and n_num > 0) else None,
                ctypes.c_int64(nrow),
                ctypes.c_int32(_check_int32(n_num, "n_num")),
                off_arr,
                tok_arr,
                voc_arr,
                ctypes.c_int32(_check_int32(n_set, "n_set")),
                ctypes.c_void_p(y_arr.ctypes.data),
                ctypes.c_void_p(w_arr.ctypes.data) if w_arr is not None else None,
                ctypes.c_int32(obj_code),
                ctypes.c_int32(boost_code),
                ctypes.c_int32(_check_int32(n_cls, "num_class")),
                ctypes.c_int32(_check_int32(self.n_estimators, "n_estimators")),
                ctypes.c_int32(_check_int32(self.max_depth, "max_depth")),
                ctypes.c_int32(_check_int32(self.max_leaves, "max_leaves")),
                ctypes.c_int32(_check_int32(self.max_bins, "max_bins")),
                ctypes.c_int32(_check_int32(self.min_samples_leaf, "min_samples_leaf")),
                ctypes.c_double(float(self.min_sum_hessian_leaf)),
                ctypes.c_double(float(self.min_gain_to_split)),
                ctypes.c_double(float(self.learning_rate)),
                ctypes.c_double(float(self.lambda_l1)),
                ctypes.c_double(float(self.lambda_l2)),
                ctypes.c_double(float(self.subsample)),
                ctypes.c_double(float(self.colsample_bytree)),
                ctypes.c_int32(_check_int32(self.min_token_count, "min_token_count")),
                ctypes.c_int32(_check_int32(self.max_selected_items, "max_selected_items")),
                ctypes.c_double(float(self.item_sampling_ratio)),
                ctypes.c_double(float(self.min_item_frequency)),
                ctypes.c_int32(self._resolve_use_cuda()),
                ctypes.c_int32(_check_int32(self.gpu_device_id, "gpu_device_id")),
                ctypes.c_uint64(_check_uint64(self.random_state, "random_state")),
                ctypes.c_int32(_check_int32(self.n_jobs, "n_jobs")),
                ctypes.byref(out_handle),
            )
        )
        self._vocab_maps = vmaps
        self._set_handle(out_handle)
        return self

    def _predict_impl(
        self,
        X_sets: Optional[Sequence[Any]],
        X_num: Optional[Any],
        raw_score: bool,
        device: Optional[str] = None,
    ) -> np.ndarray:
        if self._handle is None:
            raise FalcataError("CatSetForest is not fitted yet.")
        set_cols_in = list(X_sets) if X_sets is not None else []
        if len(set_cols_in) != self.n_set_features_:
            raise ValueError(f"Expected {self.n_set_features_} categorical-set columns, got {len(set_cols_in)}")

        num_arr: Optional[np.ndarray] = None
        nrow: Optional[int] = None
        if self.n_num_features_ > 0:
            if X_num is None:
                raise ValueError(f"Model requires X_num with {self.n_num_features_} numerical features")
            num_arr = np.ascontiguousarray(X_num, dtype=np.float32)
            if num_arr.ndim != 2 or num_arr.shape[1] != self.n_num_features_:
                raise ValueError(f"Expected X_num with {self.n_num_features_} columns, got shape {num_arr.shape}")
            nrow = int(num_arr.shape[0])
        elif X_num is not None:
            tmp = np.asarray(X_num)
            if tmp.ndim != 2 or tmp.shape[1] != 0:
                raise ValueError(f"Model was fitted with 0 numerical features, got X_num shape {tmp.shape}")
            nrow = int(tmp.shape[0])

        if nrow is None:
            first = set_cols_in[0]
            if isinstance(first, tuple) and len(first) == 3:
                nrow = int(len(first[0])) - 1
            else:
                nrow = len(first)

        encoded: List[Tuple[np.ndarray, np.ndarray, int]] = []
        for idx, col in enumerate(set_cols_in):
            vmap = self._vocab_maps[idx] if idx < len(self._vocab_maps) else None
            offs, toks, vsz, _ = _encode_set_column(
                col, nrow, vocab_map=vmap, expected_vocab_size=self.vocab_sizes_[idx], fit=False
            )
            encoded.append((offs, toks, vsz))

        off_arr, tok_arr, voc_arr = _pack_set_columns_ctypes(encoded)
        n_out = self.num_class_ if str(self.objective).lower() == "multiclass" else 1
        out = np.empty((nrow, n_out) if n_out > 1 else (nrow,), dtype=np.float64)

        if device is None:
            use_cuda = self._resolve_use_cuda()
        else:
            dev_l = str(device).lower()
            if dev_l == "cpu":
                use_cuda = 0
            elif dev_l in ("cuda", "gpu"):
                use_cuda = 1
            elif dev_l == "auto":
                use_cuda = 1 if _cuda_predictor_usable() else 0
            else:
                raise ValueError(f"Unknown device={device!r}")

        if nrow > 0:
            _safe_call(
                _FLC_CS_PREDICT(
                    self._handle,
                    ctypes.c_void_p(num_arr.ctypes.data)
                    if (num_arr is not None and self.n_num_features_ > 0)
                    else None,
                    ctypes.c_int64(nrow),
                    ctypes.c_int32(self.n_num_features_),
                    off_arr,
                    tok_arr,
                    voc_arr,
                    ctypes.c_int32(self.n_set_features_),
                    ctypes.c_int32(1 if raw_score else 0),
                    ctypes.c_int32(use_cuda),
                    ctypes.c_int32(_check_int32(self.n_jobs, "n_jobs")),
                    ctypes.c_void_p(out.ctypes.data),
                )
            )
        return out

    def predict(
        self,
        X_sets: Optional[Sequence[Any]],
        *,
        X_num: Optional[Any] = None,
        raw_score: bool = False,
        device: Optional[str] = None,
    ) -> np.ndarray:
        """Predict values (regression), positive-class probabilities (binary), or class probabilities (multiclass)."""
        return self._predict_impl(X_sets, X_num, raw_score=raw_score, device=device)

    def predict_proba(
        self,
        X_sets: Optional[Sequence[Any]],
        *,
        X_num: Optional[Any] = None,
        device: Optional[str] = None,
    ) -> np.ndarray:
        """Predict class probabilities for binary (shape ``(N, 2)``) or multiclass (shape ``(N, K)``)."""
        obj = str(self.objective).lower()
        if obj == "regression":
            raise FalcataError("predict_proba is only available for binary and multiclass objectives.")
        preds = self._predict_impl(X_sets, X_num, raw_score=False, device=device)
        if obj == "binary":
            p1 = np.clip(preds, 0.0, 1.0)
            return np.column_stack([1.0 - p1, p1])
        return preds

    def save_model(self, path: Union[str, Path]) -> None:
        """Serialize the fitted C++ model to binary ``FLCS`` format."""
        if self._handle is None:
            raise FalcataError("CatSetForest is not fitted yet.")
        _safe_call(_FLC_CS_SAVE_TO_FILE(self._handle, str(path).encode("utf-8")))

    def to_bytes(self) -> bytes:
        """Serialize the fitted C++ model to an in-memory ``FLCS`` bytes object."""
        if self._handle is None:
            raise FalcataError("CatSetForest is not fitted yet.")
        req = ctypes.c_int64(0)
        _safe_call(_FLC_CS_SAVE_TO_BUFFER(self._handle, None, ctypes.c_int64(0), ctypes.byref(req)))
        buf = ctypes.create_string_buffer(int(req.value))
        _safe_call(_FLC_CS_SAVE_TO_BUFFER(self._handle, buf, req, ctypes.byref(req)))
        return buf.raw[: int(req.value)]

    @classmethod
    def _restore_from_handle(
        cls,
        handle: ctypes.c_void_p,
        *,
        device: str = "auto",
        gpu_device_id: int = 0,
        n_jobs: int = 0,
    ) -> "CatSetForest":
        obj = ctypes.c_int32(0)
        btype = ctypes.c_int32(0)
        n_cls = ctypes.c_int32(1)
        n_trees = ctypes.c_int32(0)
        m_depth = ctypes.c_int32(0)
        m_leaves = ctypes.c_int32(0)
        m_bins = ctypes.c_int32(0)
        min_leaf = ctypes.c_int32(0)
        min_hess = ctypes.c_double(0.0)
        min_gain = ctypes.c_double(0.0)
        lr = ctypes.c_double(0.0)
        l1 = ctypes.c_double(0.0)
        l2 = ctypes.c_double(0.0)
        sub = ctypes.c_double(0.0)
        col = ctypes.c_double(0.0)
        min_tok = ctypes.c_int32(0)
        max_sel = ctypes.c_int32(0)
        item_sr = ctypes.c_double(0.0)
        min_freq = ctypes.c_double(0.0)
        seed = ctypes.c_uint64(0)
        _safe_call(
            _FLC_CS_GET_CONFIG(
                handle,
                ctypes.byref(obj),
                ctypes.byref(btype),
                ctypes.byref(n_cls),
                ctypes.byref(n_trees),
                ctypes.byref(m_depth),
                ctypes.byref(m_leaves),
                ctypes.byref(m_bins),
                ctypes.byref(min_leaf),
                ctypes.byref(min_hess),
                ctypes.byref(min_gain),
                ctypes.byref(lr),
                ctypes.byref(l1),
                ctypes.byref(l2),
                ctypes.byref(sub),
                ctypes.byref(col),
                ctypes.byref(min_tok),
                ctypes.byref(max_sel),
                ctypes.byref(item_sr),
                ctypes.byref(min_freq),
                ctypes.byref(seed),
            )
        )
        inst = cls(
            objective=_INV_OBJECTIVE_MAP[int(obj.value)],
            boosting_type=_INV_BOOSTING_MAP[int(btype.value)],
            num_class=int(n_cls.value) if int(obj.value) == 2 else None,
            n_estimators=int(n_trees.value),
            max_depth=int(m_depth.value),
            max_leaves=int(m_leaves.value),
            max_bins=int(m_bins.value),
            min_samples_leaf=int(min_leaf.value),
            min_sum_hessian_leaf=float(min_hess.value),
            min_gain_to_split=float(min_gain.value),
            learning_rate=float(lr.value),
            lambda_l1=float(l1.value),
            lambda_l2=float(l2.value),
            subsample=float(sub.value),
            colsample_bytree=float(col.value),
            min_token_count=int(min_tok.value),
            max_selected_items=int(max_sel.value),
            item_sampling_ratio=float(item_sr.value),
            min_item_frequency=float(min_freq.value),
            device=device,
            gpu_device_id=gpu_device_id,
            random_state=int(seed.value),
            n_jobs=n_jobs,
        )
        inst._set_handle(handle)
        return inst

    @classmethod
    def load_model(
        cls,
        path: Union[str, Path],
        *,
        device: str = "auto",
        gpu_device_id: int = 0,
        n_jobs: int = 0,
    ) -> "CatSetForest":
        """Load a CatSetForest model from a binary ``FLCS`` file."""
        handle = ctypes.c_void_p(0)
        _safe_call(
            _FLC_CS_LOAD_FROM_FILE(
                str(path).encode("utf-8"),
                ctypes.c_int32(_check_int32(gpu_device_id, "gpu_device_id")),
                ctypes.byref(handle),
            )
        )
        return cls._restore_from_handle(handle, device=device, gpu_device_id=gpu_device_id, n_jobs=n_jobs)

    @classmethod
    def from_bytes(
        cls,
        data: bytes,
        *,
        device: str = "auto",
        gpu_device_id: int = 0,
        n_jobs: int = 0,
    ) -> "CatSetForest":
        """Load a CatSetForest model from an in-memory ``FLCS`` bytes object."""
        raw = bytes(data)
        handle = ctypes.c_void_p(0)
        _safe_call(
            _FLC_CS_LOAD_FROM_BUFFER(
                raw,
                ctypes.c_int64(len(raw)),
                ctypes.c_int32(_check_int32(gpu_device_id, "gpu_device_id")),
                ctypes.byref(handle),
            )
        )
        return cls._restore_from_handle(handle, device=device, gpu_device_id=gpu_device_id, n_jobs=n_jobs)

    def __getstate__(self) -> Dict[str, Any]:
        return {
            "bytes": self.to_bytes() if self._handle is not None else None,
            "vocab_maps": self._vocab_maps,
            "device": self.device,
            "gpu_device_id": self.gpu_device_id,
            "n_jobs": self.n_jobs,
            "init_params": None
            if self._handle is not None
            else {k: v for k, v in self.__dict__.items() if not k.startswith("_") and not k.endswith("_")},
        }

    def __setstate__(self, state: Dict[str, Any]) -> None:
        raw = state.get("bytes")
        if raw is not None:
            restored = self.from_bytes(
                raw,
                device=state["device"],
                gpu_device_id=state["gpu_device_id"],
                n_jobs=state["n_jobs"],
            )
            self.__dict__.update(restored.__dict__)
            self._vocab_maps = state.get("vocab_maps", [])
            restored._handle = None
            if restored._finalizer is not None:
                restored._finalizer.detach()
        else:
            fresh = self.__class__(**(state.get("init_params") or {}))
            self.__dict__.update(fresh.__dict__)
