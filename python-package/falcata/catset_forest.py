# coding: utf-8
"""CPU & CUDA Categorical-Set Decision Forests (Guillame-Bert et al., arXiv:2009.09991)."""

import ctypes
import weakref
from os import environ
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ._sklearn_params import _SklearnParamsMixin
from .basic import FalcataError, _safe_call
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
_FLC_CS_SET_VOCAB: Any = None
_FLC_CS_GET_VOCAB: Any = None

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
    _FLC_CS_SET_VOCAB = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # handle
        ctypes.c_int32,  # col_idx
        ctypes.c_int32,  # is_string
        ctypes.POINTER(ctypes.c_char_p),  # tokens
        ctypes.c_int32,  # num_tokens
    )(("FLC_CatSetForestSetVocab", _LIB))
    _FLC_CS_GET_VOCAB = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # handle
        ctypes.c_int32,  # col_idx
        ctypes.POINTER(ctypes.c_int32),  # out_is_string
        ctypes.POINTER(ctypes.c_int32),  # out_num_tokens
        ctypes.c_char_p,  # buffer
        ctypes.c_int64,  # buffer_len
        ctypes.POINTER(ctypes.c_int64),  # out_buffer_len
    )(("FLC_CatSetForestGetVocab", _LIB))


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


def _is_csr_tuple(col: Any) -> bool:
    """Detect explicit pre-packed CSR tuple ``(offsets_ndarray, tokens_ndarray, int_vocab_size)``."""
    return (
        isinstance(col, tuple)
        and len(col) == 3
        and isinstance(col[2], (int, np.integer))
        and not isinstance(col[2], bool)
    )


def _validate_int_array(arr_in: Any, name: str, min_val: int, max_val: int, dtype: Any) -> np.ndarray:
    arr = np.asarray(arr_in)
    if arr.ndim != 1:
        raise ValueError(f"CSR {name} must be 1D, got shape {arr.shape}")
    if arr.size > 0:
        if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"CSR {name} must have an integer dtype, got {arr.dtype}")
        lo = int(arr.min())
        hi = int(arr.max())
        if lo < min_val or hi > max_val:
            raise ValueError(f"CSR {name} values [{lo}, {hi}] out of valid range [{min_val}, {max_val}]")
    return np.ascontiguousarray(arr, dtype=dtype)


def _encode_set_column(
    col: Any,
    nrow: int,
    vocab_map: Optional[Dict[str, int]] = None,
    col_is_string: bool = False,
    expected_vocab_size: Optional[int] = None,
    fit: bool = True,
) -> Tuple[np.ndarray, np.ndarray, int, Optional[Dict[str, int]], bool]:
    """Encode a categorical-set column into contiguous ``(offsets[int64], tokens[int32], vocab_size)``.

    Supports:
    - Pre-packed CSR tuple ``(offsets, tokens, vocab_size)`` for zero-overhead C/GPU ingestion.
    - Sequence/iterable of per-row token iterables (integers or hashable strings/objects).
    """
    if _is_csr_tuple(col):
        offs_in, toks_in, vsz = col
        v = _check_int32(int(vsz), "vocab_size")
        offs = _validate_int_array(offs_in, "offsets", 0, (1 << 63) - 1, np.int64)
        if offs.shape[0] != nrow + 1:
            raise ValueError(f"CSR offsets must have shape ({nrow + 1},), got {offs.shape}")
        tok_min = 0 if fit else _INT32_MIN
        tok_max = (v - 1) if fit else _INT32_MAX
        toks = _validate_int_array(toks_in, "tokens", tok_min, tok_max, np.int32)
        if toks.shape[0] != int(offs[-1]):
            raise ValueError(f"CSR tokens length {toks.shape[0]} does not match offsets[-1]={offs[-1]}")
        return offs, toks, v, None, False

    # Materialize outer & inner iterables once so one-shot generators are never silently exhausted.
    rows: List[List[Any]] = [list(row) for row in col]
    if len(rows) != nrow:
        raise ValueError(f"Categorical-set column has {len(rows)} rows, expected {nrow}")

    if fit and vocab_map is None:
        saw_any = False
        is_int_col = True
        max_id = -1
        for row in rows:
            for tok in row:
                saw_any = True
                if isinstance(tok, (int, np.integer)) and not isinstance(tok, bool):
                    iv = _check_int32(int(tok), "token")
                    if iv < 0:
                        raise ValueError(f"Negative integer token ID {iv} during fit")
                    max_id = max(max_id, iv)
                else:
                    is_int_col = False
                    break
            if not is_int_col:
                break

        # An entirely empty training column has no observed tokens: treat it as an empty string-keyed
        # vocabulary so unseen string or int tokens at predict time cleanly become OOV.
        if not saw_any:
            offs = np.zeros(nrow + 1, dtype=np.int64)
            toks = np.empty(0, dtype=np.int32)
            vsz = 1 if expected_vocab_size is None else _check_int32(int(expected_vocab_size), "vocab_size")
            return offs, toks, max(1, vsz), {}, True

        if is_int_col:
            offs = np.empty(nrow + 1, dtype=np.int64)
            offs[0] = 0
            flat: List[int] = []
            for i, row in enumerate(rows):
                for tok in row:
                    flat.append(int(tok))
                offs[i + 1] = len(flat)
            toks = np.asarray(flat, dtype=np.int32)
            vsz = (
                max(1, max_id + 1)
                if expected_vocab_size is None
                else _check_int32(int(expected_vocab_size), "vocab_size")
            )
            return offs, toks, vsz, None, False

        # Build deterministic type-safe sorted string vocabulary map (canonicalized as str for FLCS portability).
        raw_uniq = sorted({tok for row in rows for tok in row}, key=lambda x: (type(x).__qualname__, str(x)))
        str_uniq: List[str] = []
        vmap: Dict[str, int] = {}
        for tok in raw_uniq:
            s = str(tok)
            if "\x00" in s:
                raise ValueError("Categorical-set string tokens must not contain embedded NUL bytes.")
            if s not in vmap:
                vmap[s] = len(str_uniq)
                str_uniq.append(s)
        offs = np.empty(nrow + 1, dtype=np.int64)
        offs[0] = 0
        flat = []
        for i, row in enumerate(rows):
            for tok in row:
                flat.append(vmap[str(tok)])
            offs[i + 1] = len(flat)
        toks = np.asarray(flat, dtype=np.int32)
        vsz = max(1, len(vmap))
        if expected_vocab_size is not None:
            vsz = max(vsz, _check_int32(int(expected_vocab_size), "vocab_size"))
        return offs, toks, vsz, vmap, True

    # Predict path.
    offs = np.empty(nrow + 1, dtype=np.int64)
    offs[0] = 0
    flat = []
    if col_is_string or vocab_map is not None:
        vmap_use = vocab_map or {}
        for i, row in enumerate(rows):
            for tok in row:
                idx = vmap_use.get(str(tok), -1)
                if idx >= 0:
                    flat.append(idx)
            offs[i + 1] = len(flat)
        vsz = int(expected_vocab_size) if expected_vocab_size is not None else max(1, len(vmap_use))
        return offs, np.asarray(flat, dtype=np.int32), vsz, vmap_use, True

    for i, row in enumerate(rows):
        for tok in row:
            if isinstance(tok, (int, np.integer)) and not isinstance(tok, bool):
                iv = int(tok)
                if _INT32_MIN <= iv <= _INT32_MAX:
                    flat.append(iv)
            # Non-integer tokens on an integer-ID column are treated safely as OOV.
        offs[i + 1] = len(flat)
    vsz = int(expected_vocab_size) if expected_vocab_size is not None else 1
    return offs, np.asarray(flat, dtype=np.int32), vsz, None, False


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


class CatSetForest(_SklearnParamsMixin):
    """Native CPU & CUDA Categorical-Set Decision Forest (arXiv:2009.09991).

    Trains gradient-boosted trees (``boosting_type="gbdt"``) or random forests
    (``boosting_type="rf"``) natively on mixed dense numerical features and
    multi-valued categorical-set features (genres, tags, tokens) using exact
    two-way Fisher-ordered min-rank 1D histogram reductions and deterministic
    int64 fixed-point accumulation on both CPU and CUDA.
    """

    def _sklearn_estimator_type(self) -> str:
        return "classifier" if str(self.objective).strip().lower() in ("binary", "multiclass") else "regressor"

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
        self._vocab_maps: List[Optional[Dict[str, int]]] = []
        self._col_is_string: List[bool] = []
        self._fitted_objective_: str = "regression"
        self.vocab_sizes_: List[int] = []
        self.n_num_features_: int = 0
        self.n_set_features_: int = 0
        self.num_class_: int = 1
        self.num_leaves_total_: int = 0
        self.feature_importances_: Optional[np.ndarray] = None

    def _resolve_use_cuda(self) -> int:
        dev = str(self.device).strip().lower()
        if dev == "cpu":
            return 0
        if dev in ("cuda", "gpu"):
            return 1
        if dev == "metal":
            return 2
        if dev == "auto":
            return 3
        raise ValueError(f"Unknown device={self.device!r}; expected 'auto', 'cpu', 'cuda', or 'metal'")

    @staticmethod
    def _read_metadata_from_handle(
        handle: ctypes.c_void_p,
    ) -> Tuple[
        int,
        int,
        int,
        int,
        str,
        List[int],
        np.ndarray,
        List[Optional[Dict[str, int]]],
        List[bool],
    ]:
        n_trees = ctypes.c_int32(0)
        n_num = ctypes.c_int32(0)
        n_set = ctypes.c_int32(0)
        n_cls = ctypes.c_int32(0)
        n_leaves = ctypes.c_int32(0)
        _safe_call(
            _FLC_CS_GET_INFO(
                handle,
                ctypes.byref(n_trees),
                ctypes.byref(n_num),
                ctypes.byref(n_set),
                ctypes.byref(n_cls),
                ctypes.byref(n_leaves),
                None,
                None,
            )
        )
        n_num_val = int(n_num.value)
        n_set_val = int(n_set.value)
        n_cls_val = int(n_cls.value)
        n_leaves_val = int(n_leaves.value)

        obj_code = ctypes.c_int32(0)
        _safe_call(
            _FLC_CS_GET_CONFIG(
                handle,
                ctypes.byref(obj_code),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
        )
        obj_int = int(obj_code.value)
        if obj_int not in _INV_OBJECTIVE_MAP:
            raise FalcataError(f"Unknown serialized objective code {obj_int}.")
        fitted_objective = _INV_OBJECTIVE_MAP[obj_int]

        voc_buf = np.zeros(max(1, n_set_val), dtype=np.int32)
        imp_buf = np.zeros(max(1, n_num_val + n_set_val), dtype=np.float64)
        _safe_call(
            _FLC_CS_GET_INFO(
                handle,
                None,
                None,
                None,
                None,
                None,
                ctypes.c_void_p(voc_buf.ctypes.data) if n_set_val > 0 else None,
                ctypes.c_void_p(imp_buf.ctypes.data),
            )
        )
        vocab_sizes = voc_buf[:n_set_val].tolist()
        feature_importances = imp_buf[: n_num_val + n_set_val].copy()

        # Restore persisted string vocabularies from native handle.
        vmaps: List[Optional[Dict[str, int]]] = []
        col_strs: List[bool] = []
        for c in range(n_set_val):
            is_str = ctypes.c_int32(0)
            n_tok = ctypes.c_int32(0)
            req_len = ctypes.c_int64(0)
            _safe_call(
                _FLC_CS_GET_VOCAB(
                    handle,
                    ctypes.c_int32(c),
                    ctypes.byref(is_str),
                    ctypes.byref(n_tok),
                    None,
                    ctypes.c_int64(0),
                    ctypes.byref(req_len),
                )
            )
            is_s = bool(is_str.value)
            col_strs.append(is_s)
            if is_s:
                n_tok_val = int(n_tok.value)
                req_len_val = int(req_len.value)
                if n_tok_val > 0 and req_len_val > 0:
                    buf = ctypes.create_string_buffer(req_len_val)
                    _safe_call(
                        _FLC_CS_GET_VOCAB(
                            handle,
                            ctypes.c_int32(c),
                            None,
                            None,
                            buf,
                            req_len,
                            ctypes.byref(req_len),
                        )
                    )
                    raw_parts = buf.raw[:req_len_val].split(b"\x00")
                    if len(raw_parts) != n_tok_val + 1 or raw_parts[-1] != b"":
                        raise FalcataError("Corrupted CatSetForest vocabulary table (unexpected NUL byte).")
                    vmaps.append({p.decode("utf-8"): idx for idx, p in enumerate(raw_parts[:n_tok_val])})
                else:
                    vmaps.append({})
            else:
                vmaps.append(None)
        return (
            n_num_val,
            n_set_val,
            n_cls_val,
            n_leaves_val,
            fitted_objective,
            vocab_sizes,
            feature_importances,
            vmaps,
            col_strs,
        )

    def _set_handle(self, handle: ctypes.c_void_p) -> None:
        # Read and validate all metadata BEFORE taking ownership of ``handle`` or
        # registering a finalizer.  If decoding fails (e.g. invalid UTF-8 in a
        # corrupted vocabulary) or a subclass __setattr__ raises, ``self`` stays
        # untouched and the caller's cleanup frees ``handle`` exactly once.
        meta = self._read_metadata_from_handle(handle)
        raw_ptr = int(handle.value or 0)
        new_finalizer = weakref.finalize(self, _free_handle, raw_ptr) if raw_ptr else None
        old_finalizer = self._finalizer
        old_handle = self._handle
        old_meta = (
            self.n_num_features_,
            self.n_set_features_,
            self.num_class_,
            self.num_leaves_total_,
            self._fitted_objective_,
            self.vocab_sizes_,
            self.feature_importances_,
            self._vocab_maps,
            self._col_is_string,
        )
        try:
            (
                self.n_num_features_,
                self.n_set_features_,
                self.num_class_,
                self.num_leaves_total_,
                self._fitted_objective_,
                self.vocab_sizes_,
                self.feature_importances_,
                self._vocab_maps,
                self._col_is_string,
            ) = meta
            self._handle = handle
            self._finalizer = new_finalizer
        except BaseException:
            if new_finalizer is not None:
                new_finalizer.detach()
            self._handle = old_handle
            self._finalizer = old_finalizer
            (
                self.n_num_features_,
                self.n_set_features_,
                self.num_class_,
                self.num_leaves_total_,
                self._fitted_objective_,
                self.vocab_sizes_,
                self.feature_importances_,
                self._vocab_maps,
                self._col_is_string,
            ) = old_meta
            raise
        if old_finalizer is not None:
            old_finalizer()

    def _persist_vocabs_to_handle(
        self,
        handle: ctypes.c_void_p,
        vmaps: List[Optional[Dict[str, int]]],
        col_strs: List[bool],
    ) -> None:
        for c, (vmap, is_s) in enumerate(zip(vmaps, col_strs, strict=True)):
            if not is_s:
                _safe_call(_FLC_CS_SET_VOCAB(handle, ctypes.c_int32(c), ctypes.c_int32(0), None, ctypes.c_int32(0)))
                continue
            vmap_use = vmap or {}
            ordered = [""] * len(vmap_use)
            for tok_str, idx in vmap_use.items():
                ordered[idx] = tok_str
            enc_bytes = [s.encode("utf-8") for s in ordered]
            if any(b"\x00" in b for b in enc_bytes):
                raise ValueError("Categorical-set string tokens must not contain embedded NUL bytes.")
            c_arr = (ctypes.c_char_p * len(enc_bytes))(*enc_bytes) if enc_bytes else None
            _safe_call(
                _FLC_CS_SET_VOCAB(
                    handle,
                    ctypes.c_int32(c),
                    ctypes.c_int32(1),
                    c_arr,
                    ctypes.c_int32(len(enc_bytes)),
                )
            )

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
        vmaps: List[Optional[Dict[str, int]]] = []
        col_strs: List[bool] = []
        for idx, col in enumerate(set_cols_in):
            ev = None if vocab_sizes is None else vocab_sizes[idx]
            offs, toks, vsz, vmap, is_s = _encode_set_column(
                col, nrow, vocab_map=None, col_is_string=False, expected_vocab_size=ev, fit=True
            )
            encoded.append((offs, toks, vsz))
            vmaps.append(vmap)
            col_strs.append(is_s)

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
        owned = True
        try:
            self._persist_vocabs_to_handle(out_handle, vmaps, col_strs)
            self._set_handle(out_handle)
            owned = False
        finally:
            if owned:
                _free_handle(int(out_handle.value or 0))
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

        # Materialize first set column if needed to infer nrow cleanly even for generators.
        if nrow is None:
            first = set_cols_in[0]
            if _is_csr_tuple(first):
                nrow = int(len(first[0])) - 1
            else:
                first_list = list(first)
                set_cols_in[0] = first_list
                nrow = len(first_list)

        encoded: List[Tuple[np.ndarray, np.ndarray, int]] = []
        for idx, col in enumerate(set_cols_in):
            vmap = self._vocab_maps[idx] if idx < len(self._vocab_maps) else None
            is_s = self._col_is_string[idx] if idx < len(self._col_is_string) else False
            offs, toks, vsz, _, _ = _encode_set_column(
                col,
                nrow,
                vocab_map=vmap,
                col_is_string=is_s,
                expected_vocab_size=self.vocab_sizes_[idx],
                fit=False,
            )
            encoded.append((offs, toks, vsz))

        off_arr, tok_arr, voc_arr = _pack_set_columns_ctypes(encoded)
        # Always size output buffer from immutable fitted handle metadata (never mutable self.objective).
        n_out = self.num_class_ if self._fitted_objective_ == "multiclass" else 1
        out = np.empty((nrow, n_out) if n_out > 1 else (nrow,), dtype=np.float64)

        if device is None:
            use_cuda = self._resolve_use_cuda()
        else:
            dev_l = str(device).strip().lower()
            if dev_l == "cpu":
                use_cuda = 0
            elif dev_l in ("cuda", "gpu"):
                use_cuda = 1
            elif dev_l == "metal":
                use_cuda = 2
            elif dev_l == "auto":
                use_cuda = 3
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
        if self._handle is None:
            raise FalcataError("CatSetForest is not fitted yet.")
        if self._fitted_objective_ == "regression":
            raise FalcataError("predict_proba is only available for binary and multiclass objectives.")
        preds = self._predict_impl(X_sets, X_num, raw_score=False, device=device)
        if self._fitted_objective_ == "binary":
            p1 = np.clip(preds, 0.0, 1.0)
            return np.column_stack([1.0 - p1, p1])
        return preds

    def save_model(self, path: Union[str, Path]) -> None:
        """Serialize the fitted C++ model (including string vocabularies) to binary ``FLCS`` format."""
        if self._handle is None:
            raise FalcataError("CatSetForest is not fitted yet.")
        _safe_call(_FLC_CS_SAVE_TO_FILE(self._handle, str(path).encode("utf-8")))

    def to_bytes(self) -> bytes:
        """Serialize the fitted C++ model (including string vocabularies) to an in-memory ``FLCS`` bytes object."""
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
        owned = True
        try:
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
            owned = False
            return inst
        finally:
            if owned:
                _free_handle(int(handle.value or 0))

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
            "device": self.device,
            "gpu_device_id": self.gpu_device_id,
            "n_jobs": self.n_jobs,
            "init_params": None
            if self._handle is not None
            else {k: v for k, v in self.__dict__.items() if not k.startswith("_") and not k.endswith("_")},
        }

    def __setstate__(self, state: Dict[str, Any]) -> None:
        old_finalizer = getattr(self, "_finalizer", None)
        raw = state.get("bytes")
        if raw is not None:
            restored = self.from_bytes(
                raw,
                device=state["device"],
                gpu_device_id=state["gpu_device_id"],
                n_jobs=state["n_jobs"],
            )
            handle = restored._handle
            raw_ptr = int(handle.value or 0) if handle is not None else 0
            new_finalizer = weakref.finalize(self, _free_handle, raw_ptr) if raw_ptr else None
            if restored._finalizer is not None:
                restored._finalizer.detach()
            restored._handle = None
            restored._finalizer = None
            self.__dict__.update(restored.__dict__)
            self._handle = handle
            self._finalizer = new_finalizer
        else:
            fresh = self.__class__(**(state.get("init_params") or {}))
            self.__dict__.update(fresh.__dict__)
        if old_finalizer is not None:
            old_finalizer()
