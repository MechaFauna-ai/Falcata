# coding: utf-8
"""Native C++/CUDA embedded FeaturePool (pairwise numeric interactions + OOF group-by aggregations).

This module is a thin Python wrapper around Falcata's native C++/CUDA ``EmbeddedFeaturePool``
implementation (``FLC_FeaturePoolFitTransform`` / ``FLC_FeaturePoolTransform`` /
``FLC_BoosterSetFeaturePool``).
"""

import ctypes
import json
import operator
from os import environ
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np

from .basic import (
    _C_API_DTYPE_FLOAT32,
    _C_API_DTYPE_FLOAT64,
    FalcataError,
    _safe_call,
)
from .cat_ctr import (
    _encode_dataframe_for_ctr,
    _resolve_ctr_device,
    _resolve_ctr_transform_device,
    _validate_ctr_device,
)
from .compat import PANDAS_INSTALLED, pd_DataFrame
from .libpath import _LIB

__all__ = ["FeaturePool", "parse_datetime_column_native"]

_PANDAS_CAT_TRAILER_PREFIX = "# falcata_pandas_categorical="

_FLC_FP_FIT_TRANSFORM: Any = None
_FLC_FP_FIT_TRANSFORM_V3: Any = None
_FLC_FP_FIT_TRANSFORM_V4: Any = None
_FLC_FP_FIT_TRANSFORM_EX: Any = None
_FLC_FP_TRANSFORM: Any = None
_FLC_FP_TRANSFORM_EX: Any = None
_FLC_FP_GET_INFO: Any = None
_FLC_FP_GET_INFO_V3: Any = None
_FLC_FP_GET_INFO_V4: Any = None
_FLC_FP_FREE: Any = None
_FLC_FP_TO_STRING: Any = None
_FLC_FP_FROM_STRING: Any = None
_FLC_PARSE_DATETIME_STRINGS: Any = None

if environ.get("FALCATA_BUILD_DOC", "False") != "True":
    _FLC_FP_FIT_TRANSFORM = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # data
        ctypes.c_int,  # data_type
        ctypes.c_int64,  # nrow
        ctypes.c_int32,  # ncol
        ctypes.c_int,  # is_row_major
        ctypes.c_void_p,  # num_cols
        ctypes.c_int32,  # num_num_cols
        ctypes.c_void_p,  # cat_cols
        ctypes.c_int32,  # num_cat_cols
        ctypes.c_void_p,  # y
        ctypes.c_int32,  # num_classes
        ctypes.c_void_p,  # fold_ids
        ctypes.c_int32,  # max_interactions
        ctypes.c_int32,  # max_groupby_pairs
        ctypes.c_double,  # groupby_prior
        ctypes.c_double,  # min_interaction_gain
        ctypes.c_int,  # num_threads
        ctypes.c_int,  # out_dtype
        ctypes.c_int,  # copy_orig
        ctypes.c_void_p,  # out_buf
        ctypes.c_int64,  # out_buf_len
        ctypes.POINTER(ctypes.c_int32),  # out_num_cols
        ctypes.POINTER(ctypes.c_void_p),  # out_pool
    )(("FLC_FeaturePoolFitTransform", _LIB))
    _FLC_FP_FIT_TRANSFORM_V3 = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # data
        ctypes.c_int,  # data_type
        ctypes.c_int64,  # nrow
        ctypes.c_int32,  # ncol
        ctypes.c_int,  # is_row_major
        ctypes.c_void_p,  # num_cols
        ctypes.c_int32,  # num_num_cols
        ctypes.c_void_p,  # cat_cols
        ctypes.c_int32,  # num_cat_cols
        ctypes.c_void_p,  # y
        ctypes.c_int32,  # num_classes
        ctypes.c_void_p,  # fold_ids
        ctypes.c_int32,  # max_interactions
        ctypes.c_int32,  # max_groupby_pairs
        ctypes.c_double,  # groupby_prior
        ctypes.c_double,  # min_interaction_gain
        ctypes.c_int32,  # max_freq_cols
        ctypes.c_int,  # enable_row_stats
        ctypes.c_int,  # enable_low_card_int_groupby
        ctypes.c_int,  # num_threads
        ctypes.c_int,  # out_dtype
        ctypes.c_int,  # copy_orig
        ctypes.c_void_p,  # out_buf
        ctypes.c_int64,  # out_buf_len
        ctypes.POINTER(ctypes.c_int32),  # out_num_cols
        ctypes.POINTER(ctypes.c_void_p),  # out_pool
    )(("FLC_FeaturePoolFitTransformV3", _LIB))
    _FLC_FP_FIT_TRANSFORM_V4 = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # data
        ctypes.c_int,  # data_type
        ctypes.c_int64,  # nrow
        ctypes.c_int32,  # ncol
        ctypes.c_int,  # is_row_major
        ctypes.c_void_p,  # num_cols
        ctypes.c_int32,  # num_num_cols
        ctypes.c_void_p,  # cat_cols
        ctypes.c_int32,  # num_cat_cols
        ctypes.c_void_p,  # y
        ctypes.c_int32,  # num_classes
        ctypes.c_void_p,  # fold_ids
        ctypes.c_int32,  # max_interactions
        ctypes.c_int32,  # max_groupby_pairs
        ctypes.c_double,  # groupby_prior
        ctypes.c_double,  # min_interaction_gain
        ctypes.c_int32,  # max_freq_cols
        ctypes.c_int32,  # min_freq_cardinality
        ctypes.c_int,  # enable_row_stats
        ctypes.c_int,  # enable_low_card_int_groupby
        ctypes.c_int32,  # svd_rank
        ctypes.c_int32,  # svd_max_terms
        ctypes.c_uint64,  # svd_seed
        ctypes.c_int,  # num_threads
        ctypes.c_int,  # out_dtype
        ctypes.c_int,  # copy_orig
        ctypes.c_void_p,  # out_buf
        ctypes.c_int64,  # out_buf_len
        ctypes.POINTER(ctypes.c_int32),  # out_num_cols
        ctypes.POINTER(ctypes.c_void_p),  # out_pool
    )(("FLC_FeaturePoolFitTransformV4", _LIB))
    _FLC_FP_FIT_TRANSFORM_EX = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # data
        ctypes.c_int,  # data_type
        ctypes.c_int64,  # nrow
        ctypes.c_int32,  # ncol
        ctypes.c_int,  # is_row_major
        ctypes.c_void_p,  # num_cols
        ctypes.c_int32,  # num_num_cols
        ctypes.c_void_p,  # cat_cols
        ctypes.c_int32,  # num_cat_cols
        ctypes.c_void_p,  # y
        ctypes.c_int32,  # num_classes
        ctypes.c_void_p,  # fold_ids
        ctypes.c_int32,  # max_interactions
        ctypes.c_int32,  # max_groupby_pairs
        ctypes.c_double,  # groupby_prior
        ctypes.c_double,  # min_interaction_gain
        ctypes.c_int32,  # max_freq_cols
        ctypes.c_int32,  # min_freq_cardinality
        ctypes.c_int,  # enable_row_stats
        ctypes.c_int,  # enable_low_card_int_groupby
        ctypes.c_int32,  # svd_rank
        ctypes.c_int32,  # svd_max_terms
        ctypes.c_uint64,  # svd_seed
        ctypes.c_int,  # num_threads
        ctypes.c_int,  # use_cuda
        ctypes.c_int,  # gpu_device_id
        ctypes.c_int,  # out_dtype
        ctypes.c_int,  # copy_orig
        ctypes.c_void_p,  # out_buf
        ctypes.c_int64,  # out_buf_len
        ctypes.POINTER(ctypes.c_int32),  # out_num_cols
        ctypes.POINTER(ctypes.c_void_p),  # out_pool
    )(("FLC_FeaturePoolFitTransformEx", _LIB))
    _FLC_FP_TRANSFORM = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # pool_handle
        ctypes.c_void_p,  # data
        ctypes.c_int,  # data_type
        ctypes.c_int64,  # nrow
        ctypes.c_int32,  # ncol
        ctypes.c_int,  # is_row_major
        ctypes.c_int,  # copy_orig
        ctypes.c_int,  # out_dtype
        ctypes.c_void_p,  # out
        ctypes.c_int64,  # out_len
        ctypes.c_int,  # num_threads
    )(("FLC_FeaturePoolTransform", _LIB))
    _FLC_FP_TRANSFORM_EX = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # pool_handle
        ctypes.c_void_p,  # data
        ctypes.c_int,  # data_type
        ctypes.c_int64,  # nrow
        ctypes.c_int32,  # ncol
        ctypes.c_int,  # is_row_major
        ctypes.c_int,  # copy_orig
        ctypes.c_int,  # out_dtype
        ctypes.c_void_p,  # out
        ctypes.c_int64,  # out_len
        ctypes.c_int,  # num_threads
        ctypes.c_int,  # device_mode
        ctypes.c_int,  # gpu_device_id
    )(("FLC_FeaturePoolTransformEx", _LIB))
    _FLC_FP_GET_INFO = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    )(("FLC_FeaturePoolGetInfo", _LIB))
    _FLC_FP_GET_INFO_V3 = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    )(("FLC_FeaturePoolGetInfoV3", _LIB))
    _FLC_FP_GET_INFO_V4 = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    )(("FLC_FeaturePoolGetInfoV4", _LIB))
    _FLC_FP_FREE = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
    )(("FLC_FeaturePoolFree", _LIB))
    _FLC_FP_TO_STRING = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_char_p,
    )(("FLC_FeaturePoolToString", _LIB))
    _FLC_FP_FROM_STRING = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p),
    )(("FLC_FeaturePoolFromString", _LIB))
    _FLC_PARSE_DATETIME_STRINGS = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_char_p),  # strings
        ctypes.c_int64,  # n_rows
        ctypes.c_int32,  # format_hint
        ctypes.POINTER(ctypes.c_int32),  # out_detected_format
        ctypes.c_void_p,  # out_features
        ctypes.c_int64,  # out_len
    )(("FLC_ParseDatetimeStrings", _LIB))


def parse_datetime_column_native(
    values: Sequence[Any],
    *,
    format_hint: int = 0,
    dtype: Any = np.float64,
) -> Tuple[int, Optional[np.ndarray]]:
    """Detect and/or parse a column of string dates natively in C++ (`FLC_ParseDatetimeStrings`).

    Returns ``(detected_format, features_or_none)`` where ``detected_format`` is ``0`` if
    auto-detection rejected the column as non-datetime, or ``1`` (YMD), ``2`` (DMY), ``3`` (MDY).
    When detected (or when ``format_hint in {1, 2, 3}``), returns a ``(len(values), 6)`` array
    (float64 by default to preserve sub-minute timestamp precision) containing
    ``[epoch_days, year, month, day, day_of_week, day_of_year]``.
    """
    if isinstance(format_hint, (bool, np.bool_)):
        raise ValueError(f"format_hint must be an int in (0, 1, 2, 3), got {format_hint!r}")
    try:
        fmt_hint_i = operator.index(format_hint)
    except TypeError as exc:
        raise ValueError(f"format_hint must be an int in (0, 1, 2, 3), got {format_hint!r}") from exc
    if fmt_hint_i not in (0, 1, 2, 3):
        raise ValueError(f"format_hint must be in (0, 1, 2, 3), got {fmt_hint_i}")

    np_dtype = np.dtype(dtype)
    n_rows = len(values)
    if n_rows == 0:
        if fmt_hint_i == 0:
            return 0, None
        return fmt_hint_i, np.empty((0, 6), dtype=np_dtype)

    c_arr = (ctypes.c_char_p * n_rows)()
    for i, v in enumerate(values):
        if v is None:
            c_arr[i] = None
        elif isinstance(v, float) and np.isnan(v):
            c_arr[i] = None
        elif isinstance(v, bytes):
            c_arr[i] = v
        else:
            s = str(v)
            c_arr[i] = (
                None if (not s or s == "nan" or s == "NaT" or s == "<NA>") else s.encode("utf-8", errors="ignore")
            )
    det_fmt = ctypes.c_int32(0)
    if fmt_hint_i == 0:
        _safe_call(
            _FLC_PARSE_DATETIME_STRINGS(
                c_arr,
                ctypes.c_int64(n_rows),
                ctypes.c_int32(0),
                ctypes.byref(det_fmt),
                ctypes.c_void_p(0),
                ctypes.c_int64(0),
            )
        )
        if int(det_fmt.value) == 0:
            return 0, None
        eff_fmt = int(det_fmt.value)
    else:
        eff_fmt = fmt_hint_i
    out = np.empty((n_rows, 6), dtype=np.float64)
    _safe_call(
        _FLC_PARSE_DATETIME_STRINGS(
            c_arr,
            ctypes.c_int64(n_rows),
            ctypes.c_int32(eff_fmt),
            ctypes.byref(det_fmt),
            ctypes.c_void_p(int(out.ctypes.data)),
            ctypes.c_int64(out.size),
        )
    )
    out_arr = out if np_dtype == np.dtype(np.float64) else out.astype(np_dtype)
    return int(det_fmt.value), out_arr


class FeaturePool:
    """Native C++/CUDA embedded pairwise numeric interactions & fold-clean relative group-by aggregation pool.

    Note that :class:`DiverseEnsemble` in ``"auto"`` mode uses preset-adaptive caps (``max_interactions=16/24``,
    ``max_groupby_pairs=6/8`` with categoricals or ``4`` on compact all-numeric tables, sample-size-aware
    ``min_interaction_gain >= 0.02``).

    Parameters
    ----------
    max_interactions : int, default=24
        Maximum number of pairwise numeric interaction features (diff, sum, prod, safe ratio,
        signed ratio, normalized diff, log-ratio) to retain.
    max_groupby_pairs : int, default=8
        Maximum number of ``(cat_col, num_col)`` (or pseudo-categorical quantile-binned numeric) group-by pairs
        (emitting 5 features each: ``mean``, ``std``, ``z_score``, ``x - mean``, ``x / (|mean| + std + 1e-3)``).
    groupby_prior : float, default=5.0
        Positive empirical-Bayes shrinkage prior for group-by mean and std.
    min_interaction_gain : float, default=0.015
        Minimum signal gain above the stronger constituent feature required to retain a pairwise interaction.
    num_threads : int, default=0
        OpenMP thread count (0 uses Falcata default).
    """

    def __init__(
        self,
        *,
        max_interactions: int = 24,
        max_groupby_pairs: int = 8,
        groupby_prior: float = 5.0,
        min_interaction_gain: float = 0.015,
        max_freq_cols: int = 0,
        min_freq_cardinality: int = 2,
        enable_row_stats: Union[bool, int] = False,
        enable_low_card_int_groupby: bool = False,
        svd_rank: int = 0,
        svd_max_terms: int = 4096,
        svd_seed: int = 42,
        num_threads: int = 0,
        device: str = "cpu",
        gpu_device_id: int = 0,
    ) -> None:
        if isinstance(max_interactions, bool):
            raise ValueError(f"max_interactions must be an int >= 0, got {max_interactions!r}")
        try:
            max_inter_i = operator.index(max_interactions)
        except TypeError as exc:
            raise ValueError(f"max_interactions must be an int >= 0, got {max_interactions!r}") from exc
        if max_inter_i < 0 or max_inter_i > 2147483647:
            raise ValueError(f"max_interactions must be an int in [0, 2147483647], got {max_interactions!r}")

        if isinstance(max_groupby_pairs, bool):
            raise ValueError(f"max_groupby_pairs must be an int >= 0, got {max_groupby_pairs!r}")
        try:
            max_gb_i = operator.index(max_groupby_pairs)
        except TypeError as exc:
            raise ValueError(f"max_groupby_pairs must be an int >= 0, got {max_groupby_pairs!r}") from exc
        if max_gb_i < 0 or max_gb_i > 2147483647:
            raise ValueError(f"max_groupby_pairs must be an int in [0, 2147483647], got {max_groupby_pairs!r}")

        if isinstance(max_freq_cols, bool):
            raise ValueError(f"max_freq_cols must be an int >= 0, got {max_freq_cols!r}")
        try:
            max_freq_i = operator.index(max_freq_cols)
        except TypeError as exc:
            raise ValueError(f"max_freq_cols must be an int >= 0, got {max_freq_cols!r}") from exc
        if max_freq_i < 0 or max_freq_i > 2147483647:
            raise ValueError(f"max_freq_cols must be an int in [0, 2147483647], got {max_freq_cols!r}")

        if isinstance(min_freq_cardinality, (bool, np.bool_)):
            raise ValueError(f"min_freq_cardinality must be an int >= 2, got {min_freq_cardinality!r}")
        try:
            min_freq_card_i = operator.index(min_freq_cardinality)
        except TypeError as exc:
            raise ValueError(f"min_freq_cardinality must be an int >= 2, got {min_freq_cardinality!r}") from exc
        if min_freq_card_i < 2 or min_freq_card_i > 2147483647:
            raise ValueError(f"min_freq_cardinality must be an int in [2, 2147483647], got {min_freq_cardinality!r}")

        if isinstance(svd_rank, (bool, np.bool_)):
            raise ValueError(f"svd_rank must be an int in [0, 32], got {svd_rank!r}")
        try:
            svd_rank_i = operator.index(svd_rank)
        except TypeError as exc:
            raise ValueError(f"svd_rank must be an int in [0, 32], got {svd_rank!r}") from exc
        if not 0 <= svd_rank_i <= 32:
            raise ValueError(f"svd_rank must be an int in [0, 32], got {svd_rank!r}")

        if isinstance(svd_max_terms, (bool, np.bool_)):
            raise ValueError(f"svd_max_terms must be an int in [16, 4096], got {svd_max_terms!r}")
        try:
            svd_max_terms_i = operator.index(svd_max_terms)
        except TypeError as exc:
            raise ValueError(f"svd_max_terms must be an int in [16, 4096], got {svd_max_terms!r}") from exc
        if not 16 <= svd_max_terms_i <= 4096:
            raise ValueError(f"svd_max_terms must be an int in [16, 4096], got {svd_max_terms!r}")

        if isinstance(svd_seed, (bool, np.bool_)):
            raise ValueError(f"svd_seed must be an int in [0, 2**64 - 1], got {svd_seed!r}")
        try:
            svd_seed_i = operator.index(svd_seed)
        except TypeError as exc:
            raise ValueError(f"svd_seed must be an int in [0, 2**64 - 1], got {svd_seed!r}") from exc
        if svd_seed_i < 0 or svd_seed_i >= (1 << 64):
            raise ValueError(f"svd_seed must be an int in [0, 2**64 - 1], got {svd_seed!r}")

        if not np.isfinite(float(groupby_prior)) or float(groupby_prior) <= 0.0:
            raise ValueError(f"groupby_prior must be finite and > 0, got {groupby_prior!r}")
        if not np.isfinite(float(min_interaction_gain)) or float(min_interaction_gain) < 0.0:
            raise ValueError(f"min_interaction_gain must be finite and >= 0, got {min_interaction_gain!r}")
        if isinstance(enable_row_stats, (bool, np.bool_)):
            row_stats_mode = 1 if bool(enable_row_stats) else 0
        else:
            try:
                row_stats_mode = operator.index(enable_row_stats)
            except TypeError as exc:
                raise ValueError(
                    f"enable_row_stats must be bool or int in (0, 1, 2), got {enable_row_stats!r}"
                ) from exc
            if row_stats_mode not in (0, 1, 2):
                raise ValueError(f"enable_row_stats must be bool or int in (0, 1, 2), got {enable_row_stats!r}")
        self.max_interactions = max_inter_i
        self.max_groupby_pairs = max_gb_i
        self.groupby_prior = float(groupby_prior)
        self.min_interaction_gain = float(min_interaction_gain)
        self.max_freq_cols = max_freq_i
        self.min_freq_cardinality = min_freq_card_i
        self.enable_row_stats: int = row_stats_mode
        self.enable_low_card_int_groupby = bool(enable_low_card_int_groupby)
        self.svd_rank = svd_rank_i
        self.svd_max_terms = svd_max_terms_i
        self.svd_seed = svd_seed_i
        self.num_threads = int(num_threads)
        _validate_ctr_device(device, gpu_device_id)
        self.device = device.strip().lower()
        self.gpu_device_id = int(gpu_device_id)

        self._handle: Optional[ctypes.c_void_p] = None
        self.num_input_features_: int = 0
        self.num_generated_features_: int = 0
        self.num_interactions_: int = 0
        self.num_groupby_: int = 0
        self.num_freq_: int = 0
        self.num_row_stats_: int = 0
        self.svd_rank_: int = 0
        self._pandas_categorical: Optional[List[Tuple[int, List[Any]]]] = None

    def _free_handle(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle is not None and _FLC_FP_FREE is not None:
            _FLC_FP_FREE(handle)
        self._handle = None

    def __del__(self) -> None:
        self._free_handle()

    def _refresh_info(self) -> None:
        if self._handle is None:
            self.num_input_features_ = 0
            self.num_generated_features_ = 0
            self.num_interactions_ = 0
            self.num_groupby_ = 0
            self.num_freq_ = 0
            self.num_row_stats_ = 0
            self.svd_rank_ = 0
            return
        n_in = ctypes.c_int32(0)
        n_gen = ctypes.c_int32(0)
        n_inter = ctypes.c_int32(0)
        n_gb = ctypes.c_int32(0)
        n_freq = ctypes.c_int32(0)
        n_rs = ctypes.c_int32(0)
        n_svd = ctypes.c_int32(0)
        _safe_call(
            _FLC_FP_GET_INFO_V4(
                self._handle,
                ctypes.byref(n_in),
                ctypes.byref(n_gen),
                ctypes.byref(n_inter),
                ctypes.byref(n_gb),
                ctypes.byref(n_freq),
                ctypes.byref(n_rs),
                ctypes.byref(n_svd),
            )
        )
        self.num_input_features_ = int(n_in.value)
        self.num_generated_features_ = int(n_gen.value)
        self.num_interactions_ = int(n_inter.value)
        self.num_groupby_ = int(n_gb.value)
        self.num_freq_ = int(n_freq.value)
        self.num_row_stats_ = int(n_rs.value)
        self.svd_rank_ = int(n_svd.value)

    @property
    def is_fitted_(self) -> bool:
        """Whether the pool has been fitted with at least one generated feature."""
        return self._handle is not None and self.num_generated_features_ > 0

    @property
    def feature_names_(self) -> List[str]:
        """Generated feature column names (`__fp_0`, ...)."""
        return [f"__fp_{i}" for i in range(self.num_generated_features_)]

    def fit_transform(
        self,
        X: Any,
        y: Optional[Any] = None,
        *,
        numeric_cols: Optional[Sequence[Union[int, str]]] = None,
        categorical_cols: Optional[Sequence[Union[int, str]]] = None,
        num_classes: int = 1,
        fold_ids: Optional[Any] = None,
        copy_orig: bool = True,
        dtype: Any = np.float32,
        device: Optional[str] = None,
        gpu_device_id: Optional[int] = None,
    ) -> Any:
        """Fit the native C++/CUDA FeaturePool and return transformed training features.

        If no candidate interaction or group-by pair exceeds the signal threshold, ``self.is_fitted_``
        is ``False`` and ``X`` (when ``copy_orig=True``) or an empty ``(nrow, 0)`` array is returned.
        """
        eff_device = self.device if device is None else device
        eff_gpu_id = self.gpu_device_id if gpu_device_id is None else gpu_device_id
        use_cuda, resolved_gpu_id = _resolve_ctr_device(eff_device, eff_gpu_id)
        is_df = PANDAS_INSTALLED and isinstance(X, pd_DataFrame)
        if is_df:
            X_mat, detected_cats, recorded_cats = _encode_dataframe_for_ctr(X)
            col_pos = {c: idx for idx, c in enumerate(X.columns)}

            def _resolve_df_col(c: Union[int, str]) -> int:
                if c in col_pos:
                    return col_pos[c]
                if isinstance(c, str):
                    raise KeyError(f"Column {c!r} not found in DataFrame")
                return operator.index(c)

            cat_idx = [_resolve_df_col(c) for c in categorical_cols] if categorical_cols is not None else detected_cats
            cat_set = set(cat_idx)
            num_idx = (
                [_resolve_df_col(c) for c in numeric_cols]
                if numeric_cols is not None
                else [j for j in range(X.shape[1]) if j not in cat_set]
            )
            self._pandas_categorical = recorded_cats
        else:
            raw_arr = np.asarray(X)
            if raw_arr.ndim != 2:
                raise ValueError(f"X must be 2-D, got shape {raw_arr.shape}")
            X_mat = np.ascontiguousarray(raw_arr, dtype=np.float32 if raw_arr.dtype == np.float32 else np.float64)
            cat_idx = [int(c) for c in categorical_cols] if categorical_cols is not None else []
            cat_set = set(cat_idx)
            num_idx = (
                [int(c) for c in numeric_cols]
                if numeric_cols is not None
                else [j for j in range(X_mat.shape[1]) if j not in cat_set]
            )
            self._pandas_categorical = None

        nrow, ncol = X_mat.shape
        y_arr: Optional[np.ndarray] = None
        y_ptr = ctypes.c_void_p(0)
        if y is not None:
            y_arr = np.ascontiguousarray(np.asarray(y, dtype=np.float64).ravel())
            if y_arr.shape[0] != nrow:
                raise ValueError(f"y length ({y_arr.shape[0]}) != X rows ({nrow})")
            y_ptr = ctypes.c_void_p(int(y_arr.ctypes.data))

        fids_arr: Optional[np.ndarray] = None
        fids_ptr = ctypes.c_void_p(0)
        if fold_ids is not None:
            fids_raw = np.asarray(fold_ids).ravel()
            if fids_raw.shape[0] != nrow:
                raise ValueError(f"fold_ids length ({fids_raw.shape[0]}) != X rows ({nrow})")
            if fids_raw.size > 0:
                if np.issubdtype(fids_raw.dtype, np.floating):
                    if not np.all(np.isfinite(fids_raw)) or not np.all(np.floor(fids_raw) == fids_raw):
                        raise ValueError("fold_ids must contain finite integer values in [0, 255]")
                elif not np.issubdtype(fids_raw.dtype, np.integer):
                    raise ValueError(f"fold_ids must be integer-valued, got dtype {fids_raw.dtype}")
                fids_min = int(np.min(fids_raw))
                fids_max = int(np.max(fids_raw))
                if fids_min < 0 or fids_max > 255:
                    raise ValueError("fold_ids values must lie in [0, 255]")
            fids_arr = np.ascontiguousarray(fids_raw, dtype=np.uint8)
            fids_ptr = ctypes.c_void_p(int(fids_arr.ctypes.data))

        num_arr = np.ascontiguousarray(sorted(set(num_idx)), dtype=np.int32)
        cat_arr = np.ascontiguousarray(sorted(set(cat_idx)), dtype=np.int32)
        num_ptr = ctypes.c_void_p(int(num_arr.ctypes.data)) if len(num_arr) > 0 else ctypes.c_void_p(0)
        cat_ptr = ctypes.c_void_p(int(cat_arr.ctypes.data)) if len(cat_arr) > 0 else ctypes.c_void_p(0)

        in_dtype = _C_API_DTYPE_FLOAT64 if X_mat.dtype == np.float64 else _C_API_DTYPE_FLOAT32
        np_out_dtype = np.dtype(dtype)
        if np_out_dtype == np.dtype(np.float64):
            c_out_dtype = _C_API_DTYPE_FLOAT64
        elif np_out_dtype == np.dtype(np.float32):
            c_out_dtype = _C_API_DTYPE_FLOAT32
        else:
            raise ValueError(f"dtype must be float32 or float64, got {dtype!r}")

        max_gen = (
            self.max_interactions
            + 5 * self.max_groupby_pairs
            + self.max_freq_cols
            + (10 if self.enable_row_stats else 0)
            + self.svd_rank
        )
        c_copy_orig = 0 if is_df else (1 if copy_orig else 0)
        out_cols = (ncol + max_gen) if c_copy_orig else max_gen
        out_buf = np.empty((nrow, out_cols), dtype=np_out_dtype)

        self._free_handle()
        new_handle = ctypes.c_void_p(0)
        out_num_cols = ctypes.c_int32(0)
        _safe_call(
            _FLC_FP_FIT_TRANSFORM_EX(
                ctypes.c_void_p(int(X_mat.ctypes.data)),
                ctypes.c_int(in_dtype),
                ctypes.c_int64(nrow),
                ctypes.c_int32(ncol),
                ctypes.c_int(1),
                num_ptr,
                ctypes.c_int32(len(num_arr)),
                cat_ptr,
                ctypes.c_int32(len(cat_arr)),
                y_ptr,
                ctypes.c_int32(int(num_classes)),
                fids_ptr,
                ctypes.c_int32(self.max_interactions),
                ctypes.c_int32(self.max_groupby_pairs),
                ctypes.c_double(self.groupby_prior),
                ctypes.c_double(self.min_interaction_gain),
                ctypes.c_int32(self.max_freq_cols),
                ctypes.c_int32(self.min_freq_cardinality),
                ctypes.c_int(int(self.enable_row_stats)),
                ctypes.c_int(1 if self.enable_low_card_int_groupby else 0),
                ctypes.c_int32(self.svd_rank),
                ctypes.c_int32(self.svd_max_terms),
                ctypes.c_uint64(self.svd_seed),
                ctypes.c_int(self.num_threads),
                ctypes.c_int(use_cuda),
                ctypes.c_int(resolved_gpu_id),
                ctypes.c_int(c_out_dtype),
                ctypes.c_int(c_copy_orig),
                ctypes.c_void_p(int(out_buf.ctypes.data)) if out_buf.size > 0 else ctypes.c_void_p(0),
                ctypes.c_int64(out_buf.size),
                ctypes.byref(out_num_cols),
                ctypes.byref(new_handle),
            )
        )
        self._handle = new_handle if new_handle.value else None
        self._refresh_info()

        actual_out_cols = int(out_num_cols.value)
        if not self.is_fitted_:
            if is_df:
                return X if copy_orig else pd_DataFrame(index=X.index)
            return (
                np.ascontiguousarray(X_mat, dtype=np_out_dtype)
                if copy_orig
                else np.empty((nrow, 0), dtype=np_out_dtype)
            )

        if actual_out_cols != out_cols:
            out_buf = np.array(out_buf.ravel()[: nrow * actual_out_cols].reshape(nrow, actual_out_cols), copy=True)

        if is_df:
            fp_df = pd_DataFrame(out_buf, index=X.index, columns=self.feature_names_)
            if not copy_orig:
                return fp_df
            import pandas as pd  # noqa: PLC0415

            return pd.concat([X, fp_df], axis=1)
        return out_buf

    def transform(
        self,
        X: Any,
        *,
        copy_orig: bool = True,
        dtype: Any = np.float32,
        device: Optional[str] = None,
        gpu_device_id: Optional[int] = None,
    ) -> Any:
        """Transform rows natively in C++, CUDA or Metal using this fitted FeaturePool.

        ``device`` is ``"cpu"``, ``"cuda"``, ``"metal"`` or ``"auto"`` (CPU or Metal). ``None`` uses the device of the
        pool, except that a pool fitted on CUDA transforms on the CPU, so that it works on machines without a GPU.
        """
        if self._handle is None:
            raise FalcataError("FeaturePool must be fitted before calling transform().")
        eff_gpu_id = self.gpu_device_id if gpu_device_id is None else gpu_device_id
        device_mode, resolved_gpu_id = _resolve_ctr_transform_device(device, self.device, eff_gpu_id)
        is_df = PANDAS_INSTALLED and isinstance(X, pd_DataFrame)
        if is_df:
            X_mat, _, _ = _encode_dataframe_for_ctr(X, pandas_categorical=self._pandas_categorical)
        else:
            raw_arr = np.asarray(X)
            if raw_arr.ndim != 2:
                raise ValueError(f"X must be 2-D, got shape {raw_arr.shape}")
            X_mat = np.ascontiguousarray(raw_arr, dtype=np.float32 if raw_arr.dtype == np.float32 else np.float64)

        nrow, ncol = X_mat.shape
        if ncol < self.num_input_features_:
            raise ValueError(f"Expected at least {self.num_input_features_} columns, got {ncol}")
        in_dtype = _C_API_DTYPE_FLOAT64 if X_mat.dtype == np.float64 else _C_API_DTYPE_FLOAT32
        np_out_dtype = np.dtype(dtype)
        if np_out_dtype == np.dtype(np.float64):
            c_out_dtype = _C_API_DTYPE_FLOAT64
        elif np_out_dtype == np.dtype(np.float32):
            c_out_dtype = _C_API_DTYPE_FLOAT32
        else:
            raise ValueError(f"dtype must be float32 or float64, got {dtype!r}")

        c_copy_orig = 0 if is_df else (1 if copy_orig else 0)
        out_cols = (
            (self.num_input_features_ + self.num_generated_features_) if c_copy_orig else self.num_generated_features_
        )
        out_buf = np.empty((nrow, out_cols), dtype=np_out_dtype)
        _safe_call(
            _FLC_FP_TRANSFORM_EX(
                self._handle,
                ctypes.c_void_p(int(X_mat.ctypes.data)) if nrow > 0 else ctypes.c_void_p(0),
                ctypes.c_int(in_dtype),
                ctypes.c_int64(nrow),
                ctypes.c_int32(ncol),
                ctypes.c_int(1),
                ctypes.c_int(c_copy_orig),
                ctypes.c_int(c_out_dtype),
                ctypes.c_void_p(int(out_buf.ctypes.data)) if nrow > 0 else ctypes.c_void_p(0),
                ctypes.c_int64(out_buf.size),
                ctypes.c_int(self.num_threads),
                ctypes.c_int(device_mode),
                ctypes.c_int(resolved_gpu_id),
            )
        )
        if is_df:
            fp_df = pd_DataFrame(out_buf, index=X.index, columns=self.feature_names_)
            if not copy_orig:
                return fp_df
            import pandas as pd  # noqa: PLC0415

            return pd.concat([X, fp_df], axis=1)
        return out_buf

    def to_string(self) -> str:
        """Serialize this fitted FeaturePool to UTF-8 text (including pandas categorical metadata if present)."""
        if self._handle is None:
            raise FalcataError("FeaturePool must be fitted before serialization.")
        req_len = ctypes.c_int64(0)
        _safe_call(_FLC_FP_TO_STRING(self._handle, ctypes.c_int64(0), ctypes.byref(req_len), None))
        buf = ctypes.create_string_buffer(int(req_len.value))
        _safe_call(_FLC_FP_TO_STRING(self._handle, ctypes.c_int64(req_len.value), ctypes.byref(req_len), buf))
        text = buf.value.decode("utf-8")
        if self._pandas_categorical is not None:
            payload = [[int(col_i), list(cats)] for col_i, cats in self._pandas_categorical]
            if not text.endswith("\n"):
                text += "\n"
            text += f"{_PANDAS_CAT_TRAILER_PREFIX}{json.dumps(payload)}\n"
        return text

    @classmethod
    def from_string(cls, text: str) -> "FeaturePool":
        """Deserialize a FeaturePool from UTF-8 text produced by :meth:`to_string`."""
        pandas_cat: Optional[List[Tuple[int, List[Any]]]] = None
        native_lines: List[str] = []
        for line in text.splitlines():
            if line.startswith(_PANDAS_CAT_TRAILER_PREFIX):
                raw_meta = json.loads(line[len(_PANDAS_CAT_TRAILER_PREFIX) :])
                pandas_cat = [(int(item[0]), list(item[1])) for item in raw_meta]
            else:
                native_lines.append(line)
        native_text = "\n".join(native_lines) + "\n"
        pool = cls()
        new_handle = ctypes.c_void_p(0)
        _safe_call(_FLC_FP_FROM_STRING(native_text.encode("utf-8"), ctypes.byref(new_handle)))
        pool._handle = new_handle
        pool._pandas_categorical = pandas_cat
        pool._refresh_info()
        return pool

    def save(self, path: Union[str, Path]) -> None:
        """Save the serialized FeaturePool to a UTF-8 text file."""
        Path(path).write_text(self.to_string(), encoding="utf-8")

    @classmethod
    def load(cls, path: Union[str, Path]) -> "FeaturePool":
        """Load a FeaturePool from a UTF-8 text file written by :meth:`save`."""
        return cls.from_string(Path(path).read_text(encoding="utf-8"))

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_handle"] = None
        state["_serialized_pool"] = self.to_string() if self._handle is not None else None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        serialized = state.pop("_serialized_pool", None)
        self.__dict__.update(state)
        self.__dict__.setdefault("max_freq_cols", 0)
        self.__dict__.setdefault("min_freq_cardinality", 2)
        self.__dict__.setdefault("enable_row_stats", 0)
        self.__dict__.setdefault("enable_low_card_int_groupby", False)
        self.__dict__.setdefault("svd_rank", 0)
        self.__dict__.setdefault("svd_max_terms", 4096)
        self.__dict__.setdefault("svd_seed", 42)
        self.__dict__.setdefault("num_freq_", 0)
        self.__dict__.setdefault("num_row_stats_", 0)
        self.__dict__.setdefault("svd_rank_", 0)
        self.__dict__.setdefault("device", "cpu")
        self.__dict__.setdefault("gpu_device_id", 0)
        self._handle = None
        if serialized is not None:
            restored = type(self).from_string(serialized)
            self._handle = restored._handle
            restored._handle = None
            if self._pandas_categorical is None:
                self._pandas_categorical = restored._pandas_categorical
            self._refresh_info()
