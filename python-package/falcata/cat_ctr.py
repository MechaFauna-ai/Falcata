# coding: utf-8
"""CatBoost-style 1-way & 2-way categorical CTR (Target Statistics + Frequency) pool.

This module is a thin Python wrapper around Falcata's native C++/CUDA ``EmbeddedCatCTRPool``
implementation (``FLC_CatCTRFitTransform`` / ``FLC_CatCTRTransform`` / ``FLC_BoosterSetCatCTRPool``).

For high-cardinality categorical columns and pairwise categorical interactions (such as
``RESOURCE x MGR_ID``), CatBoost builds online / fold-clean Target Statistics and Frequency
counters across 1-way and 2-way combinations. Fitting a :class:`CatCTRPool` produces leakage-free
out-of-fold (when ``fold_ids`` is given) or multi-permutation Ordered Target Statistics (when
``fold_ids`` is ``None``) for training, and embeds the exact full-data lookup tables inside a
``Booster`` so CPU and CUDA prediction run natively on raw inputs without external sidecars.
"""

import ctypes
import datetime
import json
import warnings
from os import environ
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .basic import (
    _C_API_DTYPE_FLOAT32,
    _C_API_DTYPE_FLOAT64,
    Dataset,
    FalcataError,
    _cuda_predictor_usable,
    _has_metal_predictor,
    _safe_call,
)
from .compat import PANDAS_INSTALLED, pd_DataFrame
from .libpath import _LIB

__all__ = ["CatCTRPool"]

_FLC_CAT_CTR_FIT_TRANSFORM_EX: Any = None
_FLC_CAT_CTR_FIT_ORDERED_PERMS_EX: Any = None
_FLC_CAT_CTR_TRANSFORM: Any = None
_FLC_CAT_CTR_TRANSFORM_EX: Any = None
_FLC_CAT_CTR_POOL_GET_INFO: Any = None
_FLC_CAT_CTR_POOL_GET_NUM_TARGETS: Any = None
_FLC_CAT_CTR_POOL_GET_NUM_RSFC_SPECS: Any = None
_FLC_CAT_CTR_POOL_FREE: Any = None
_FLC_CAT_CTR_POOL_TO_STRING: Any = None
_FLC_CAT_CTR_POOL_FROM_STRING: Any = None

if environ.get("FALCATA_BUILD_DOC", "False") != "True":
    _FLC_CAT_CTR_FIT_TRANSFORM_EX = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # data
        ctypes.c_int,  # data_type
        ctypes.c_int64,  # nrow
        ctypes.c_int32,  # ncol
        ctypes.c_int,  # is_row_major
        ctypes.c_void_p,  # cat_cols
        ctypes.c_int32,  # num_cat_cols
        ctypes.c_void_p,  # num_cols
        ctypes.c_int32,  # num_num_cols
        ctypes.c_void_p,  # y
        ctypes.c_int32,  # num_classes
        ctypes.c_void_p,  # sample_weight
        ctypes.c_void_p,  # fold_ids
        ctypes.c_int,  # max_order
        ctypes.c_int,  # max_pairs
        ctypes.c_int,  # pair_selection_mode
        ctypes.c_int32,  # max_rsfc_specs
        ctypes.c_double,  # rsfc_min_gain
        ctypes.c_void_p,  # priors
        ctypes.c_int,  # num_priors
        ctypes.c_int,  # n_perms
        ctypes.c_uint64,  # seed
        ctypes.c_int,  # num_threads
        ctypes.c_int,  # use_cuda
        ctypes.c_int,  # gpu_device_id
        ctypes.c_int,  # out_dtype
        ctypes.c_int,  # copy_orig
        ctypes.c_void_p,  # out_ctr
        ctypes.c_int64,  # out_ctr_len
        ctypes.POINTER(ctypes.c_int32),  # out_num_cols
        ctypes.POINTER(ctypes.c_void_p),  # out_pool
    )(("FLC_CatCTRFitTransformEx", _LIB))
    _FLC_CAT_CTR_FIT_ORDERED_PERMS_EX = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # data
        ctypes.c_int,  # data_type
        ctypes.c_int64,  # nrow
        ctypes.c_int32,  # ncol
        ctypes.c_int,  # is_row_major
        ctypes.c_void_p,  # cat_cols
        ctypes.c_int32,  # num_cat_cols
        ctypes.c_void_p,  # y
        ctypes.c_int32,  # num_classes
        ctypes.c_void_p,  # sample_weight
        ctypes.c_int,  # max_order
        ctypes.c_int,  # max_pairs
        ctypes.c_int,  # pair_selection_mode
        ctypes.c_void_p,  # priors
        ctypes.c_int,  # num_priors
        ctypes.c_int,  # n_perms
        ctypes.c_uint64,  # seed
        ctypes.c_int,  # num_threads
        ctypes.c_int,  # use_cuda
        ctypes.c_int,  # gpu_device_id
        ctypes.c_int,  # out_dtype
        ctypes.c_int,  # copy_orig
        ctypes.POINTER(ctypes.c_void_p),  # out_perms
        ctypes.c_int64,  # out_perm_len
        ctypes.POINTER(ctypes.c_int32),  # out_num_cols
        ctypes.POINTER(ctypes.c_void_p),  # out_pool
    )(("FLC_CatCTRFitOrderedPermsEx", _LIB))
    _FLC_CAT_CTR_TRANSFORM = ctypes.CFUNCTYPE(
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
        ctypes.c_int,  # num_threads
    )(("FLC_CatCTRTransform", _LIB))
    _FLC_CAT_CTR_TRANSFORM_EX = ctypes.CFUNCTYPE(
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
        ctypes.c_int,  # num_threads
        ctypes.c_int,  # device_mode
        ctypes.c_int,  # gpu_device_id
    )(("FLC_CatCTRTransformEx", _LIB))
    _FLC_CAT_CTR_FIT_NESTED_FOLD = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,  # pool_handle
        ctypes.c_void_p,  # data
        ctypes.c_int,  # data_type
        ctypes.c_int64,  # nrow
        ctypes.c_int32,  # ncol
        ctypes.c_int,  # is_row_major
        ctypes.c_void_p,  # y
        ctypes.c_void_p,  # sample_weight
        ctypes.c_void_p,  # outer_fold_ids
        ctypes.c_int,  # target_fold
        ctypes.c_int,  # inner_nfold
        ctypes.c_uint64,  # seed
        ctypes.c_int,  # num_threads
        ctypes.c_int,  # out_dtype
        ctypes.c_int,  # copy_orig
        ctypes.c_void_p,  # out_ctr
        ctypes.c_int64,  # out_ctr_len
    )(("FLC_CatCTRFitNestedFold", _LIB))
    _FLC_CAT_CTR_POOL_GET_INFO = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64),
    )(("FLC_CatCTRPoolGetInfo", _LIB))
    _FLC_CAT_CTR_POOL_GET_NUM_TARGETS = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
    )(("FLC_CatCTRPoolGetNumTargets", _LIB))
    _FLC_CAT_CTR_POOL_GET_NUM_RSFC_SPECS = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
    )(("FLC_CatCTRPoolGetNumRSFCSpecs", _LIB))
    _FLC_CAT_CTR_POOL_FREE = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
    )(("FLC_CatCTRPoolFree", _LIB))
    _FLC_CAT_CTR_POOL_TO_STRING = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_char_p,
    )(("FLC_CatCTRPoolToString", _LIB))
    _FLC_CAT_CTR_POOL_FROM_STRING = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p),
    )(("FLC_CatCTRPoolFromString", _LIB))


_PANDAS_CAT_TRAILER_PREFIX = "# falcata_pandas_categorical="


def _category_to_json(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, np.generic) and not isinstance(value, (np.datetime64, np.timedelta64)):
        return value.item()
    if isinstance(value, tuple):
        return {"tuple": [_category_to_json(v) for v in value]}
    kind = type(value).__name__
    if kind == "Timestamp" and value.tz is not None:
        return {"timestamp": [value.isoformat(), str(value.tz)]}
    if kind in ("Timestamp", "datetime", "date"):
        return {kind.lower(): value.isoformat()}
    if kind == "Interval":
        return {"interval": [_category_to_json(value.left), _category_to_json(value.right), value.closed]}
    raise TypeError(
        f"Cannot save a pool fitted on pandas categories of type {kind}. Convert the column to strings first, or pickle "
        "the pool."
    )


def _category_from_json(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    import pandas as pd  # noqa: PLC0415

    ((kind, content),) = value.items()
    if kind == "tuple":
        return tuple(_category_from_json(v) for v in content)
    if kind == "interval":
        return pd.Interval(_category_from_json(content[0]), _category_from_json(content[1]), content[2])
    if isinstance(content, list):
        return pd.Timestamp(content[0]).tz_convert(content[1])
    parse = {
        "timestamp": pd.Timestamp,
        "datetime": datetime.datetime.fromisoformat,
        "date": datetime.date.fromisoformat,
    }
    return parse[kind](content)


def _add_pandas_categories(text: str, pandas_categorical: Optional[List[Tuple[int, List[Any]]]]) -> str:
    """Append the pandas categories, whose codes the native pool stores, to its text."""
    if pandas_categorical is None:
        return text
    payload = [[int(col_i), [_category_to_json(v) for v in cats]] for col_i, cats in pandas_categorical]
    if not text.endswith("\n"):
        text += "\n"
    return f"{text}{_PANDAS_CAT_TRAILER_PREFIX}{json.dumps(payload)}\n"


def _split_pandas_categories(text: str) -> Tuple[str, Optional[List[Tuple[int, List[Any]]]]]:
    """Undo :func:`_add_pandas_categories`."""
    pandas_cat: Optional[List[Tuple[int, List[Any]]]] = None
    native_lines: List[str] = []
    for line in text.splitlines():
        if line.startswith(_PANDAS_CAT_TRAILER_PREFIX):
            raw_meta = json.loads(line[len(_PANDAS_CAT_TRAILER_PREFIX) :])
            pandas_cat = [(int(item[0]), [_category_from_json(v) for v in item[1]]) for item in raw_meta]
        else:
            native_lines.append(line)
    return "\n".join(native_lines) + "\n", pandas_cat


def _encode_dataframe_for_ctr(
    df: Any,
    *,
    pandas_categorical: Optional[List[Tuple[int, List[Any]]]] = None,
) -> Tuple[np.ndarray, List[int], List[Tuple[int, List[Any]]]]:
    """Convert a DataFrame to a float64 matrix with categorical columns encoded as 0-based codes (-1 -> NaN)."""
    nrow = len(df)
    ncol = df.shape[1]
    mat = np.empty((nrow, ncol), dtype=np.float64)
    cat_indices: List[int] = []
    recorded_cats: List[Tuple[int, List[Any]]] = []
    cat_map: Dict[int, List[Any]] = dict(pandas_categorical) if pandas_categorical is not None else {}

    for j in range(ncol):
        s = df.iloc[:, j]
        if str(s.dtype) == "category":
            cat_indices.append(j)
            if pandas_categorical is None:
                cats = list(s.cat.categories)
                codes = s.cat.codes.to_numpy(dtype=np.float64, copy=False)
                recorded_cats.append((j, cats))
            else:
                expected = cat_map.get(j)
                if expected is not None and list(s.cat.categories) != expected:
                    codes = s.cat.set_categories(expected).cat.codes.to_numpy(dtype=np.float64, copy=False)
                else:
                    codes = s.cat.codes.to_numpy(dtype=np.float64, copy=False)
            # Negative codes (-1 for NaN / unseen category) map to NaN, matching Dataset/_data_from_pandas.
            mat[:, j] = np.where(codes >= 0.0, codes, np.nan)
        else:
            mat[:, j] = s.to_numpy(dtype=np.float64, na_value=np.nan)
    return (
        np.ascontiguousarray(mat, dtype=np.float64),
        cat_indices,
        (recorded_cats if pandas_categorical is None else list(pandas_categorical)),
    )


def _validate_ctr_device(device: str, gpu_device_id: int) -> Tuple[str, int]:
    """Validate CTR/FeaturePool execution device string and GPU device ordinal."""
    if not isinstance(device, str):
        raise ValueError(f"device must be 'auto', 'cpu', 'cuda', or 'metal', got {device!r}")
    dev = device.strip().lower()
    if dev == "gpu":
        dev = "cuda"
    if dev not in ("auto", "cpu", "cuda", "metal"):
        raise ValueError(f"device must be 'auto', 'cpu', 'cuda', or 'metal', got {device!r}")
    if isinstance(gpu_device_id, bool) or not isinstance(gpu_device_id, (int, np.integer)):
        raise ValueError(f"gpu_device_id must be a non-negative integer, got {gpu_device_id!r}")
    dev_id = int(gpu_device_id)
    if dev_id < 0:
        raise ValueError(f"gpu_device_id must be >= 0, got {dev_id}")
    if dev_id > 2147483647:  # ctypes would wrap it around to another device
        raise ValueError(f"gpu_device_id must be <= 2147483647, got {dev_id}")
    return dev, dev_id


def _resolve_ctr_device(device: str, gpu_device_id: int, *, warn_metal_fit: bool = True) -> Tuple[int, int]:
    """Validate and resolve CTR/FeaturePool fit device into ``(use_cuda, gpu_device_id)``."""
    dev, dev_id = _validate_ctr_device(device, gpu_device_id)
    if dev == "cpu":
        return 0, 0
    if dev == "cuda":
        return 1, dev_id
    if dev == "metal":
        if not _has_metal_predictor():
            raise FalcataError(
                "Apple Metal backend requires a Metal-enabled Falcata build with an available Metal GPU."
            )
        if warn_metal_fit:
            warnings.warn(
                "CatCTRPool/FeaturePool fit runs on CPU when device='metal'; transform() and embedded Booster "
                "prediction execute natively on Apple Metal GPU.",
                RuntimeWarning,
                stacklevel=3,
            )
        return 0, 0
    # "auto": use GPU when built with CUDA and a CUDA GPU is available
    return (1, dev_id) if _cuda_predictor_usable() else (0, 0)


def _resolve_ctr_transform_device(
    device: Optional[str],
    default_device: str,
    gpu_device_id: int,
) -> Tuple[int, int]:
    """Validate and resolve CTR/FeaturePool transform device into ``(device_mode, gpu_device_id)``.

    When ``device is None`` (inherited from the fitted pool's ``self.device``), treats GPU settings
    as portable preferences so pickled pools fitted on CUDA or Metal remain usable on CPU-only hosts.
    When ``device`` is passed explicitly, honors it strictly.
    """
    if device is None:
        dev, dev_id = _validate_ctr_device(default_device, gpu_device_id)
        if dev == "metal":
            return (2, 0) if _has_metal_predictor() else (0, 0)
        if dev == "auto":
            return -1, dev_id
        # "cpu" or inherited "cuda": preserve historical CPU transform portability across hosts.
        return 0, 0
    dev, dev_id = _validate_ctr_device(device, gpu_device_id)
    mode_map = {"cpu": (0, 0), "cuda": (1, dev_id), "metal": (2, 0), "auto": (-1, dev_id)}
    return mode_map[dev]


class CatCTRPool:
    """Native CatBoost-style 1-way, 2-way, and k-way RSFC categorical/numeric CTR pool.

    Parameters
    ----------
    max_order : int or str, default=2
        Maximum categorical combination order: ``"auto"``, ``0`` (RSFC-only categorical hashing with
        no 1-way/2-way CTR specs; requires ``max_rsfc_specs > 0``), ``1`` (1-way only), or ``2``
        (1-way + 2-way pairs).
    max_pairs : int or str, default="auto"
        Maximum number of 2-way pairs to construct when ``max_order`` allows 2-way pairs.
    pair_selection : {"supervised", "unsupervised"}, default="supervised"
        How 2-way categorical pairs are ranked when candidate pairs exceed ``max_pairs``:
        ``"supervised"`` ranks by target-variance gain, while ``"unsupervised"`` uses strictly
        label-independent joint-entropy gain, cell support, and normalized mutual information.
    priors : str or sequence of float, default=(1.0, 10.0)
        Smoothing priors for ``(sum_y + prior * global_prior) / (count + prior)``, or ``"auto"``.
    n_perms : int, default=1
        Number of random permutations for CatBoost Ordered Target Statistics when ``fold_ids`` is ``None``
        (default 1, matching CatBoost's single causal permutation to avoid multi-permutation LOO leakage).
    seed : int, default=0
        Random seed for OTS permutations and RSFC subset sampling.
    num_threads : int, default=0
        OpenMP thread count (0 uses Falcata default).
    max_rsfc_specs : int, default=0
        Maximum number of k-way (``k = 3..5``) Random Subset Feature Compression (RSFC, v3) subsets
        to retain after 2-fold out-of-sample CV screening. ``0`` disables RSFC.
    rsfc_min_gain : float, default=0.015
        Minimum 2-fold out-of-sample CTR validation gain above constituents (super-additive baseline
        for subsets containing quantile-binned continuous columns) required to retain an RSFC subset.
    """

    def __init__(
        self,
        *,
        max_order: Union[int, str] = 2,
        max_pairs: Union[int, str] = "auto",
        pair_selection: str = "supervised",
        priors: Union[str, Sequence[float]] = (1.0, 10.0),
        n_perms: int = 1,
        seed: int = 0,
        num_threads: int = 0,
        max_rsfc_specs: int = 0,
        rsfc_min_gain: float = 0.015,
        device: str = "cpu",
        gpu_device_id: int = 0,
    ) -> None:
        if isinstance(max_order, str):
            if max_order != "auto":
                raise ValueError(f"max_order must be 'auto', 0, 1, or 2, got {max_order!r}")
            self.max_order: Union[int, str] = "auto"
        elif isinstance(max_order, bool) or max_order not in (0, 1, 2):
            raise ValueError(f"max_order must be 'auto', 0, 1, or 2, got {max_order!r}")
        else:
            self.max_order = int(max_order)
        if self.max_order == 0 and int(max_rsfc_specs) <= 0:
            raise ValueError("max_order=0 (RSFC-only) requires max_rsfc_specs > 0")
        if isinstance(max_pairs, str):
            if max_pairs != "auto":
                raise ValueError(f"max_pairs must be 'auto' or an int >= 0, got {max_pairs!r}")
            self.max_pairs: Union[int, str] = "auto"
        elif isinstance(max_pairs, bool) or int(max_pairs) < 0:
            raise ValueError(f"max_pairs must be 'auto' or an int >= 0, got {max_pairs!r}")
        else:
            self.max_pairs = int(max_pairs)
        self.pair_selection = pair_selection
        if isinstance(max_rsfc_specs, bool) or int(max_rsfc_specs) < 0:
            raise ValueError(f"max_rsfc_specs must be an int >= 0, got {max_rsfc_specs!r}")
        if not np.isfinite(float(rsfc_min_gain)) or float(rsfc_min_gain) < 0.0:
            raise ValueError(f"rsfc_min_gain must be finite and >= 0, got {rsfc_min_gain!r}")
        if n_perms < 1:
            raise ValueError(f"n_perms must be >= 1, got {n_perms}")
        if isinstance(priors, str):
            if priors != "auto":
                raise ValueError(f"priors must be 'auto' or non-empty positive finite numbers, got {priors!r}")
            self.priors: Union[str, Tuple[float, ...]] = "auto"
        else:
            priors_tuple = tuple(float(p) for p in priors)
            if not priors_tuple or any((not np.isfinite(p) or p <= 0.0) for p in priors_tuple):
                raise ValueError(f"priors must be 'auto' or non-empty positive finite numbers, got {priors!r}")
            self.priors = priors_tuple
        self.n_perms = int(n_perms)
        self.seed = int(seed)
        self.num_threads = int(num_threads)
        self.max_rsfc_specs = int(max_rsfc_specs)
        self.rsfc_min_gain = float(rsfc_min_gain)
        _validate_ctr_device(device, gpu_device_id)
        self.device = device.strip().lower()
        self.gpu_device_id = int(gpu_device_id)

        self._handle: Optional[ctypes.c_void_p] = None
        self.num_raw_features_: int = 0
        self.num_ctr_features_: int = 0
        self.num_specs_: int = 0
        self.num_rsfc_specs_: int = 0
        self.num_targets_: int = 1
        self.total_entries_: int = 0
        self.categorical_cols_: List[int] = []
        self._pandas_categorical: Optional[List[Tuple[int, List[Any]]]] = None
        self._input_columns: Optional[List[Any]] = None

    def _free_handle(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle is not None and _FLC_CAT_CTR_POOL_FREE is not None:
            _FLC_CAT_CTR_POOL_FREE(handle)
        self._handle = None

    def __del__(self) -> None:
        self._free_handle()

    def _refresh_info(self) -> None:
        if self._handle is None:
            self.num_raw_features_ = 0
            self.num_ctr_features_ = 0
            self.num_specs_ = 0
            self.num_rsfc_specs_ = 0
            self.num_targets_ = 1
            self.total_entries_ = 0
            return
        n_raw = ctypes.c_int32(0)
        n_ctr = ctypes.c_int32(0)
        n_specs = ctypes.c_int32(0)
        n_rsfc = ctypes.c_int32(0)
        n_targets = ctypes.c_int32(1)
        total_entries = ctypes.c_int64(0)
        _safe_call(
            _FLC_CAT_CTR_POOL_GET_INFO(
                self._handle,
                ctypes.byref(n_raw),
                ctypes.byref(n_ctr),
                ctypes.byref(n_specs),
                ctypes.byref(total_entries),
            )
        )
        _safe_call(_FLC_CAT_CTR_POOL_GET_NUM_TARGETS(self._handle, ctypes.byref(n_targets)))
        _safe_call(_FLC_CAT_CTR_POOL_GET_NUM_RSFC_SPECS(self._handle, ctypes.byref(n_rsfc)))
        self.num_raw_features_ = int(n_raw.value)
        self.num_ctr_features_ = int(n_ctr.value)
        self.num_specs_ = int(n_specs.value)
        self.num_rsfc_specs_ = int(n_rsfc.value)
        self.num_targets_ = int(n_targets.value)
        self.total_entries_ = int(total_entries.value)

    @property
    def pair_selection(self) -> str:
        """Pair ranking strategy: ``'supervised'`` or ``'unsupervised'``."""
        return self._pair_selection

    @pair_selection.setter
    def pair_selection(self, value: str) -> None:
        if not isinstance(value, str) or value.strip().lower() not in ("supervised", "unsupervised"):
            raise ValueError(f"pair_selection must be 'supervised' or 'unsupervised', got {value!r}")
        self._pair_selection = value.strip().lower()

    @property
    def _pair_selection_mode(self) -> int:
        return 1 if self._pair_selection == "unsupervised" else 0

    @property
    def is_fitted_(self) -> bool:
        """Whether the pool has been fitted with at least one generated CTR/RSFC feature."""
        return self._handle is not None and self.num_ctr_features_ > 0

    @property
    def ctr_feature_names_(self) -> List[str]:
        """Synthetic column names for the appended CTR columns."""
        return [f"__cat_ctr_{i}" for i in range(self.num_ctr_features_)]

    def fit_transform(
        self,
        X: Any,
        y: Any,
        *,
        categorical_cols: Optional[Sequence[Union[int, str]]] = None,
        numeric_cols: Optional[Sequence[Union[int, str]]] = None,
        sample_weight: Optional[Any] = None,
        fold_ids: Optional[Any] = None,
        copy_orig: bool = True,
        dtype: Any = np.float32,
        num_classes: int = 1,
        device: Optional[str] = None,
        gpu_device_id: Optional[int] = None,
    ) -> Any:
        """Fit the native C++ CTR/RSFC pool and return transformed training features.

        When ``fold_ids`` is provided (with at least 2 distinct folds), each row's CTR lookup
        statistics and RSFC numeric discrete/binned decisions and quantile edges are computed
        strictly from the other folds; note that supervised 2-way pair ranking (when candidate
        pairs exceed ``max_pairs``) and RSFC subset screening inspect positive-weight training
        labels globally before fold-complement statistics are materialized. When ``fold_ids`` is
        ``None`` (or defines fewer than 2 folds), training rows receive CatBoost Ordered Target
        Statistics (strictly causal running prior for multiclass; full-data global prior for
        scalar targets). Set ``num_classes >= 2`` for multiclass targets (exact integer labels in
        ``[0, num_classes)``) to emit per-class posteriors.

        Parameters
        ----------
        X : array-like or pandas.DataFrame
            Training feature matrix of shape ``(n_samples, n_features)``.
        y : array-like
            Training targets of length ``n_samples``.
        categorical_cols : sequence of int or str, optional
            Categorical column indices (or names for DataFrames). Auto-detected from pandas
            ``category`` dtypes when ``X`` is a DataFrame.
        numeric_cols : sequence of int or str, optional
            Numeric/discrete column indices (or names for DataFrames) eligible for RSFC k-way
            subsets when ``max_rsfc_specs > 0``. Defaults to all non-categorical columns.
        sample_weight : array-like, optional
            Non-negative sample weights of length ``n_samples``.
        fold_ids : array-like, optional
            Integer fold IDs in ``[0, 255]`` for fold-clean out-of-fold CTR and RSFC binning.
        copy_orig : bool, default=True
            Whether to return ``[X | ctr_features]`` (``True``) or CTR features only (``False``).
        dtype : numpy dtype, default=np.float32
            Output floating-point dtype (``np.float32`` or ``np.float64``).
        num_classes : int, default=1
            ``1`` for scalar binary/regression, or ``2..64`` for multiclass posteriors.
        """
        if isinstance(num_classes, bool) or not isinstance(num_classes, (int, np.integer)):
            raise ValueError(f"num_classes must be an int >= 1, got {num_classes!r}")
        num_classes_int = int(num_classes)
        if num_classes_int < 1 or num_classes_int > 64:
            raise ValueError(f"num_classes must lie in [1, 64], got {num_classes_int}")
        eff_device = self.device if device is None else device
        eff_gpu_id = self.gpu_device_id if gpu_device_id is None else gpu_device_id
        use_cuda, resolved_gpu_id = _resolve_ctr_device(eff_device, eff_gpu_id)
        is_df = PANDAS_INSTALLED and isinstance(X, pd_DataFrame)
        if is_df:
            X_mat, detected_cats, recorded_cats = _encode_dataframe_for_ctr(X)
            col_pos = {c: idx for idx, c in enumerate(X.columns)}
            if categorical_cols is not None:
                cat_idx = [col_pos[c] if isinstance(c, str) else int(c) for c in categorical_cols]
            else:
                cat_idx = detected_cats
            cat_set = set(cat_idx)
            if numeric_cols is not None:
                num_idx = [col_pos[c] if isinstance(c, str) else int(c) for c in numeric_cols]
            else:
                num_idx = [j for j in range(X.shape[1]) if j not in cat_set]
            new_pandas_categorical: Optional[List[Tuple[int, List[Any]]]] = recorded_cats
            new_input_columns: Optional[List[Any]] = list(X.columns)
        else:
            raw_arr = np.asarray(X)
            if raw_arr.ndim != 2:
                raise ValueError(f"X must be 2-D, got shape {raw_arr.shape}")
            X_mat = np.ascontiguousarray(raw_arr, dtype=np.float32 if raw_arr.dtype == np.float32 else np.float64)
            if categorical_cols is None:
                if self.max_rsfc_specs <= 0:
                    raise ValueError("categorical_cols must be provided when X is not a pandas DataFrame.")
                cat_idx = []
            else:
                if any(isinstance(c, str) for c in categorical_cols):
                    raise ValueError("String column names in categorical_cols require a pandas DataFrame input.")
                cat_idx = [int(c) for c in categorical_cols]
            cat_set = set(cat_idx)
            if numeric_cols is not None:
                if any(isinstance(c, str) for c in numeric_cols):
                    raise ValueError("String column names in numeric_cols require a pandas DataFrame input.")
                num_idx = [int(c) for c in numeric_cols]
            else:
                num_idx = [j for j in range(X_mat.shape[1]) if j not in cat_set]
            new_pandas_categorical = None
            new_input_columns = None

        if not cat_idx and self.max_rsfc_specs <= 0:
            raise ValueError("CatCTRPool requires at least one categorical column when max_rsfc_specs == 0.")

        nrow, ncol = X_mat.shape
        y_arr = np.ascontiguousarray(np.asarray(y, dtype=np.float64).ravel())
        if y_arr.shape[0] != nrow:
            raise ValueError(f"y length ({y_arr.shape[0]}) != X rows ({nrow})")

        sw_arr: Optional[np.ndarray] = None
        sw_ptr = ctypes.c_void_p(0)
        if sample_weight is not None:
            sw_arr = np.ascontiguousarray(np.asarray(sample_weight, dtype=np.float64).ravel())
            if sw_arr.shape[0] != nrow:
                raise ValueError(f"sample_weight length ({sw_arr.shape[0]}) != X rows ({nrow})")
            sw_ptr = ctypes.c_void_p(int(sw_arr.ctypes.data))

        fids_arr: Optional[np.ndarray] = None
        fids_ptr = ctypes.c_void_p(0)
        if fold_ids is not None:
            fids_i64 = np.asarray(fold_ids).ravel()
            if fids_i64.shape[0] != nrow:
                raise ValueError(f"fold_ids length ({fids_i64.shape[0]}) != X rows ({nrow})")
            if np.issubdtype(fids_i64.dtype, np.bool_) or not np.issubdtype(fids_i64.dtype, np.integer):
                raise ValueError(f"fold_ids must have an integer dtype, got {fids_i64.dtype}")
            if fids_i64.size > 0 and (int(fids_i64.min()) < 0 or int(fids_i64.max()) > 255):
                raise ValueError("fold_ids values must lie in [0, 255]")
            fids_arr = np.ascontiguousarray(fids_i64, dtype=np.uint8)
            fids_ptr = ctypes.c_void_p(int(fids_arr.ctypes.data))

        cat_arr = np.ascontiguousarray(sorted(set(cat_idx)), dtype=np.int32)
        num_arr = np.ascontiguousarray(sorted(set(num_idx) - set(cat_idx)), dtype=np.int32)
        cat_ptr = ctypes.c_void_p(int(cat_arr.ctypes.data)) if len(cat_arr) > 0 else ctypes.c_void_p(0)
        num_ptr = ctypes.c_void_p(int(num_arr.ctypes.data)) if len(num_arr) > 0 else ctypes.c_void_p(0)

        c_max_order = (
            0
            if (isinstance(self.max_order, str) and self.max_order == "auto")
            else (-1 if int(self.max_order) == 0 else int(self.max_order))
        )
        c_max_pairs = -1 if (isinstance(self.max_pairs, str) and self.max_pairs == "auto") else int(self.max_pairs)
        if c_max_order == -1:
            alloc_max_pairs = 0
        elif c_max_pairs >= 0:
            alloc_max_pairs = c_max_pairs
        elif num_classes_int > 1 and c_max_order == 0:
            alloc_max_pairs = 10 if num_classes_int <= 6 else 0
        else:
            alloc_max_pairs = 45
        if isinstance(self.priors, str) and self.priors == "auto":
            priors_arr: Optional[np.ndarray] = None
            priors_ptr = ctypes.c_void_p(0)
            num_priors_c = -1
            max_priors_alloc = 1 if num_classes_int > 1 else 3
        else:
            priors_arr = np.ascontiguousarray(self.priors, dtype=np.float64)
            priors_ptr = ctypes.c_void_p(int(priors_arr.ctypes.data))
            num_priors_c = len(priors_arr)
            max_priors_alloc = num_priors_c
        in_dtype = _C_API_DTYPE_FLOAT64 if X_mat.dtype == np.float64 else _C_API_DTYPE_FLOAT32
        np_out_dtype = np.dtype(dtype)
        if np_out_dtype == np.dtype(np.float64):
            c_out_dtype = _C_API_DTYPE_FLOAT64
        elif np_out_dtype == np.dtype(np.float32):
            c_out_dtype = _C_API_DTYPE_FLOAT32
        else:
            raise ValueError(f"dtype must be float32 or float64, got {dtype!r}")

        n_cats = len(cat_arr)
        n_cats_1w = 0 if c_max_order == -1 else n_cats
        eff_allow_pairs = (c_max_order >= 2) or (c_max_order == 0 and (num_classes_int == 1 or num_classes_int <= 6))
        n_pairs = min(alloc_max_pairs, n_cats_1w * (n_cats_1w - 1) // 2) if eff_allow_pairs else 0
        n_specs = n_cats_1w + n_pairs + self.max_rsfc_specs
        n_ctr = n_specs * (1 + num_classes_int * max_priors_alloc)
        c_copy_orig = 0 if is_df else (1 if copy_orig else 0)
        out_cols = (ncol + n_ctr) if c_copy_orig else n_ctr
        out_buf = np.empty((nrow, out_cols), dtype=np_out_dtype)

        new_handle = ctypes.c_void_p(0)
        out_num_cols = ctypes.c_int32(0)
        _safe_call(
            _FLC_CAT_CTR_FIT_TRANSFORM_EX(
                ctypes.c_void_p(int(X_mat.ctypes.data)),
                ctypes.c_int(in_dtype),
                ctypes.c_int64(nrow),
                ctypes.c_int32(ncol),
                ctypes.c_int(1),
                cat_ptr,
                ctypes.c_int32(n_cats),
                num_ptr if self.max_rsfc_specs > 0 else ctypes.c_void_p(0),
                ctypes.c_int32(len(num_arr)) if self.max_rsfc_specs > 0 else ctypes.c_int32(0),
                ctypes.c_void_p(int(y_arr.ctypes.data)),
                ctypes.c_int32(num_classes_int),
                sw_ptr,
                fids_ptr,
                ctypes.c_int(c_max_order),
                ctypes.c_int(c_max_pairs),
                ctypes.c_int(self._pair_selection_mode),
                ctypes.c_int32(self.max_rsfc_specs),
                ctypes.c_double(self.rsfc_min_gain),
                priors_ptr,
                ctypes.c_int(num_priors_c),
                ctypes.c_int(self.n_perms),
                ctypes.c_uint64(self.seed),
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
        self._free_handle()
        self._handle = new_handle if new_handle.value else None
        self._pandas_categorical = new_pandas_categorical
        self._input_columns = new_input_columns
        self._refresh_info()

        actual_out_cols = int(out_num_cols.value)
        if not self.is_fitted_:
            self.categorical_cols_ = []
            self._pandas_categorical = None
            self._input_columns = None
            if is_df:
                return X if copy_orig else pd_DataFrame(index=X.index)
            return (
                np.ascontiguousarray(X_mat, dtype=np_out_dtype)
                if copy_orig
                else np.empty((nrow, 0), dtype=np_out_dtype)
            )
        self.categorical_cols_ = [int(c) for c in cat_arr]

        if actual_out_cols != out_cols:
            out_buf = np.array(out_buf.ravel()[: nrow * actual_out_cols].reshape(nrow, actual_out_cols), copy=True)

        if is_df:
            ctr_df = pd_DataFrame(out_buf, index=X.index, columns=self.ctr_feature_names_)
            if not copy_orig:
                return ctr_df
            import pandas as pd  # noqa: PLC0415

            return pd.concat([X, ctr_df], axis=1)
        return out_buf

    def fit_ordered_perms(
        self,
        X: Any,
        y: Any,
        *,
        n_perms: Optional[int] = None,
        categorical_cols: Optional[Sequence[Union[int, str]]] = None,
        sample_weight: Optional[Any] = None,
        copy_orig: bool = True,
        dtype: Any = np.float32,
        num_classes: int = 1,
        device: Optional[str] = None,
        gpu_device_id: Optional[int] = None,
    ) -> List[Any]:
        """Fit the full-data CTR lookup pool and emit ``M`` separate causal OTS matrices.

        Unlike :meth:`fit_transform` with ``n_perms > 1`` (which averages permutations into a
        single matrix and can leak target information across complementary prefix orders),
        ``fit_ordered_perms`` returns one independent training matrix per permutation using
        strictly causal per-category prefix counts and sums (with a causal running global prior
        for multiclass targets and the full-data global prior for scalar targets, matching
        :meth:`fit_transform`). Pass the resulting aligned :class:`Dataset` views (see
        :meth:`fit_ordered_datasets`) to ``flc.train(..., feature_views=views)`` so iteration ``t``
        grows its tree on permutation ``t % M`` while maintaining exact single-model inference via
        ``booster.set_cat_ctr_pool(pool)``.

        When ``device="cuda"`` (or ``device="auto"`` on a CUDA-capable GPU), both the full-data
        lookup table and all ``M`` causal prefix scans run natively on GPU via CUB radix sort and
        segmented exclusive prefix scan.

        Parameters
        ----------
        X : array-like or pandas.DataFrame
            Training feature matrix of shape ``(n_samples, n_features)``.
        y : array-like
            Training targets of length ``n_samples``.
        n_perms : int, optional
            Number of independent causal permutations to emit. Defaults to ``self.n_perms`` if
            ``>= 1``, or pass e.g. ``n_perms=4`` for CatBoost-style 4-permutation rotating OTS.
        categorical_cols : sequence of int or str, optional
            Categorical column indices (or names for DataFrames). Auto-detected from pandas
            ``category`` dtypes when ``X`` is a DataFrame.
        sample_weight : array-like, optional
            Non-negative sample weights of length ``n_samples``.
        copy_orig : bool, default=True
            Whether each returned matrix contains ``[X | ctr_features]`` (``True``) or CTR
            features only (``False``).
        dtype : numpy dtype, default=np.float32
            Output floating-point dtype (``np.float32`` or ``np.float64``).
        num_classes : int, default=1
            ``1`` for scalar binary/regression, or ``2..64`` for multiclass posteriors.
        device : {"auto", "cpu", "cuda"}, optional
            Execution device for the segmented prefix scan. Defaults to ``self.device``
            (or ``"auto"`` when called via :meth:`fit_ordered_datasets`).
        gpu_device_id : int, optional
            CUDA device ordinal when ``device`` resolves to CUDA.

        Returns
        -------
        perm_matrices : list of numpy.ndarray or pandas.DataFrame
            List of ``n_perms`` strictly causal training matrices.
        """
        if self.max_rsfc_specs > 0 or self.max_order == 0:
            raise ValueError("fit_ordered_perms() requires max_rsfc_specs == 0 and max_order in {'auto', 1, 2}.")
        eff_n_perms = self.n_perms if n_perms is None else int(n_perms)
        if isinstance(n_perms, bool) or eff_n_perms < 1:
            raise ValueError(f"n_perms must be >= 1, got {n_perms!r}")
        if isinstance(num_classes, bool) or not isinstance(num_classes, (int, np.integer)):
            raise ValueError(f"num_classes must be an int >= 1, got {num_classes!r}")
        num_classes_int = int(num_classes)
        if num_classes_int < 1 or num_classes_int > 64:
            raise ValueError(f"num_classes must lie in [1, 64], got {num_classes_int}")

        eff_device = self.device if device is None else device
        eff_gpu_id = self.gpu_device_id if gpu_device_id is None else gpu_device_id
        use_cuda, resolved_gpu_id = _resolve_ctr_device(eff_device, eff_gpu_id)

        is_df = PANDAS_INSTALLED and isinstance(X, pd_DataFrame)
        pending_pandas_cat: Optional[List[Tuple[int, List[Any]]]] = None
        pending_input_cols: Optional[List[Any]] = None
        if is_df:
            X_mat, detected_cats, recorded_cats = _encode_dataframe_for_ctr(X)
            col_pos = {c: idx for idx, c in enumerate(X.columns)}
            if categorical_cols is not None:
                cat_idx = [col_pos[c] if isinstance(c, str) else int(c) for c in categorical_cols]
            else:
                cat_idx = detected_cats
            pending_pandas_cat = recorded_cats
            pending_input_cols = list(X.columns)
        else:
            raw_arr = np.asarray(X)
            if raw_arr.ndim != 2:
                raise ValueError(f"X must be 2-D, got shape {raw_arr.shape}")
            X_mat = np.ascontiguousarray(raw_arr, dtype=np.float32 if raw_arr.dtype == np.float32 else np.float64)
            if categorical_cols is None:
                raise ValueError("categorical_cols must be provided when X is not a pandas DataFrame.")
            if any(isinstance(c, str) for c in categorical_cols):
                raise ValueError("String column names in categorical_cols require a pandas DataFrame input.")
            cat_idx = [int(c) for c in categorical_cols]

        if not cat_idx:
            raise ValueError("fit_ordered_perms() requires at least one categorical column.")

        nrow, ncol = X_mat.shape
        y_arr = np.ascontiguousarray(np.asarray(y, dtype=np.float64).ravel())
        if y_arr.shape[0] != nrow:
            raise ValueError(f"y length ({y_arr.shape[0]}) != X rows ({nrow})")

        sw_arr: Optional[np.ndarray] = None
        sw_ptr = ctypes.c_void_p(0)
        if sample_weight is not None:
            sw_arr = np.ascontiguousarray(np.asarray(sample_weight, dtype=np.float64).ravel())
            if sw_arr.shape[0] != nrow:
                raise ValueError(f"sample_weight length ({sw_arr.shape[0]}) != X rows ({nrow})")
            sw_ptr = ctypes.c_void_p(int(sw_arr.ctypes.data))

        cat_arr = np.ascontiguousarray(sorted(set(cat_idx)), dtype=np.int32)
        cat_ptr = ctypes.c_void_p(int(cat_arr.ctypes.data))

        c_max_order = 0 if (isinstance(self.max_order, str) and self.max_order == "auto") else int(self.max_order)
        c_max_pairs = -1 if (isinstance(self.max_pairs, str) and self.max_pairs == "auto") else int(self.max_pairs)
        if c_max_pairs >= 0:
            alloc_max_pairs = c_max_pairs
        elif num_classes_int > 1 and c_max_order == 0:
            alloc_max_pairs = 10 if num_classes_int <= 6 else 0
        else:
            alloc_max_pairs = 45

        if isinstance(self.priors, str) and self.priors == "auto":
            priors_arr: Optional[np.ndarray] = None
            priors_ptr = ctypes.c_void_p(0)
            num_priors_c = -1
            max_priors_alloc = 1 if num_classes_int > 1 else 3
        else:
            priors_arr = np.ascontiguousarray(self.priors, dtype=np.float64)
            priors_ptr = ctypes.c_void_p(int(priors_arr.ctypes.data))
            num_priors_c = len(priors_arr)
            max_priors_alloc = num_priors_c

        in_dtype = _C_API_DTYPE_FLOAT64 if X_mat.dtype == np.float64 else _C_API_DTYPE_FLOAT32
        np_out_dtype = np.dtype(dtype)
        if np_out_dtype == np.dtype(np.float64):
            c_out_dtype = _C_API_DTYPE_FLOAT64
        elif np_out_dtype == np.dtype(np.float32):
            c_out_dtype = _C_API_DTYPE_FLOAT32
        else:
            raise ValueError(f"dtype must be float32 or float64, got {dtype!r}")

        n_cats = len(cat_arr)
        eff_allow_pairs = (c_max_order >= 2) or (c_max_order == 0 and (num_classes_int == 1 or num_classes_int <= 6))
        n_pairs = min(alloc_max_pairs, n_cats * (n_cats - 1) // 2) if eff_allow_pairs else 0
        n_specs = n_cats + n_pairs
        n_ctr = n_specs * (1 + num_classes_int * max_priors_alloc)
        c_copy_orig = 0 if is_df else (1 if copy_orig else 0)
        out_cols = (ncol + n_ctr) if c_copy_orig else n_ctr

        out_bufs = [np.empty((nrow, out_cols), dtype=np_out_dtype) for _ in range(eff_n_perms)]
        out_ptrs = (ctypes.c_void_p * eff_n_perms)(*[ctypes.c_void_p(int(b.ctypes.data)) for b in out_bufs])

        new_handle = ctypes.c_void_p(0)
        out_num_cols = ctypes.c_int32(0)
        _safe_call(
            _FLC_CAT_CTR_FIT_ORDERED_PERMS_EX(
                ctypes.c_void_p(int(X_mat.ctypes.data)),
                ctypes.c_int(in_dtype),
                ctypes.c_int64(nrow),
                ctypes.c_int32(ncol),
                ctypes.c_int(1),
                cat_ptr,
                ctypes.c_int32(n_cats),
                ctypes.c_void_p(int(y_arr.ctypes.data)),
                ctypes.c_int32(num_classes_int),
                sw_ptr,
                ctypes.c_int(c_max_order),
                ctypes.c_int(c_max_pairs),
                ctypes.c_int(self._pair_selection_mode),
                priors_ptr,
                ctypes.c_int(num_priors_c),
                ctypes.c_int(eff_n_perms),
                ctypes.c_uint64(self.seed),
                ctypes.c_int(self.num_threads),
                ctypes.c_int(use_cuda),
                ctypes.c_int(resolved_gpu_id),
                ctypes.c_int(c_out_dtype),
                ctypes.c_int(c_copy_orig),
                out_ptrs,
                ctypes.c_int64(nrow * out_cols),
                ctypes.byref(out_num_cols),
                ctypes.byref(new_handle),
            )
        )
        # Commit state only after native fit succeeds (strong exception safety).
        self._free_handle()
        self._handle = new_handle if new_handle.value else None
        self._pandas_categorical = pending_pandas_cat
        self._input_columns = pending_input_cols
        self._refresh_info()
        self.categorical_cols_ = [int(c) for c in cat_arr]

        actual_out_cols = int(out_num_cols.value)
        if actual_out_cols != out_cols:
            out_bufs = [
                np.array(b.ravel()[: nrow * actual_out_cols].reshape(nrow, actual_out_cols), copy=True)
                for b in out_bufs
            ]

        if is_df:
            import pandas as pd  # noqa: PLC0415

            results: List[Any] = []
            for b in out_bufs:
                ctr_df = pd_DataFrame(b, index=X.index, columns=self.ctr_feature_names_)
                results.append(pd.concat([X, ctr_df], axis=1) if copy_orig else ctr_df)
            return results
        return out_bufs

    def fit_ordered_datasets(
        self,
        X: Any,
        y: Any,
        *,
        n_perms: int = 4,
        categorical_cols: Optional[Sequence[Union[int, str]]] = None,
        sample_weight: Optional[Any] = None,
        copy_orig: bool = True,
        dtype: Any = np.float32,
        num_classes: int = 1,
        device: str = "auto",
        gpu_device_id: Optional[int] = None,
        dataset_params: Optional[Dict[str, Any]] = None,
        free_raw_data: bool = True,
        **dataset_kwargs: Any,
    ) -> List[Dataset]:
        """Fit the CTR pool and construct ``n_perms`` bin-aligned :class:`Dataset` views.

        This is a convenience wrapper around :meth:`fit_ordered_perms` that constructs
        ``views[0]`` and aligns ``views[1..n_perms-1]`` via ``reference=views[0]`` so they can
        be passed straight into ``flc.train(params, views[0], feature_views=views)``.

        Parameters
        ----------
        X : array-like or pandas.DataFrame
            Training feature matrix of shape ``(n_samples, n_features)``.
        y : array-like
            Training targets of length ``n_samples``.
        n_perms : int, default=4
            Number of independent causal permutations (views).
        categorical_cols : sequence of int or str, optional
            Categorical column indices (or names for DataFrames).
        sample_weight : array-like, optional
            Non-negative sample weights of length ``n_samples``.
        copy_orig : bool, default=True
            Whether each view includes the raw features alongside the CTR features.
        dtype : numpy dtype, default=np.float32
            Floating-point dtype for materialized OTS matrices.
        num_classes : int, default=1
            ``1`` for scalar binary/regression, or ``2..64`` for multiclass posteriors.
        device : {"auto", "cpu", "cuda"}, default="auto"
            Execution device for the segmented prefix scan.
        gpu_device_id : int, optional
            CUDA device ordinal when ``device`` resolves to CUDA.
        dataset_params : dict, optional
            Dataset construction parameters (e.g., ``{"max_bin": 255}``).
        free_raw_data : bool, default=True
            Passed to each constructed :class:`Dataset`.
        **dataset_kwargs : Any
            Additional keyword arguments forwarded to :class:`Dataset` (excluding
            ``label``, ``weight``, ``reference``, ``params``, ``free_raw_data``).

        Returns
        -------
        views : list of Dataset
            Bin-aligned constructed ``Dataset`` views ready for ``flc.train(..., feature_views=views)``.
        """
        perm_mats = self.fit_ordered_perms(
            X,
            y,
            n_perms=n_perms,
            categorical_cols=categorical_cols,
            sample_weight=sample_weight,
            copy_orig=copy_orig,
            dtype=dtype,
            num_classes=num_classes,
            device=device,
            gpu_device_id=gpu_device_id,
        )
        ds_kwargs = dict(dataset_kwargs)
        if "categorical_feature" not in ds_kwargs:
            if copy_orig and self.categorical_cols_:
                ds_kwargs["categorical_feature"] = (
                    "auto" if (PANDAS_INSTALLED and isinstance(X, pd_DataFrame)) else list(self.categorical_cols_)
                )
            else:
                ds_kwargs["categorical_feature"] = []
        eff_ds_params = dict(dataset_params) if dataset_params is not None else {}
        if "device_type" not in eff_ds_params and "device" not in eff_ds_params:
            dev_lower = device.strip().lower()
            if dev_lower == "cpu":
                eff_ds_params["device_type"] = "cpu"
            elif dev_lower in ("cuda", "gpu"):
                eff_ds_params["device_type"] = "cuda"
            elif dev_lower == "metal":
                eff_ds_params["device_type"] = "metal"
        views: List[Dataset] = []
        ref_ds: Optional[Dataset] = None
        for mat in perm_mats:
            ds = Dataset(
                mat,
                label=y,
                weight=sample_weight,
                reference=ref_ds,
                params=eff_ds_params or None,
                free_raw_data=free_raw_data,
                **ds_kwargs,
            ).construct()
            if ref_ds is None:
                ref_ds = ds
            views.append(ds)
        return views

    def transform(
        self,
        X: Any,
        *,
        copy_orig: bool = True,
        dtype: Any = np.float32,
        device: Optional[str] = None,
        gpu_device_id: Optional[int] = None,
    ) -> Any:
        """Transform rows using the fitted full-dataset CTR lookup tables natively in C++, CUDA or Metal.

        ``device`` is ``"cpu"``, ``"cuda"``, ``"metal"`` or ``"auto"`` (CPU or Metal). ``None`` uses the device of the
        pool, except that a pool fitted on CUDA transforms on the CPU, so that it works on machines without a GPU.
        """
        if self._handle is None:
            raise FalcataError("CatCTRPool must be fitted before calling transform().")
        eff_gpu_id = self.gpu_device_id if gpu_device_id is None else gpu_device_id
        device_mode, resolved_gpu_id = _resolve_ctr_transform_device(device, self.device, eff_gpu_id)
        is_df = PANDAS_INSTALLED and isinstance(X, pd_DataFrame)
        if is_df:
            X_mat, _, _ = _encode_dataframe_for_ctr(X, pandas_categorical=self._pandas_categorical)
        else:
            raw_arr = np.asarray(X)
            if raw_arr.ndim != 2:
                raise ValueError(f"X must be 2-D, got shape {raw_arr.shape}")
            # Keep float32 only when input is already float32; promote int32/int64/float64 to float64
            # so integer category IDs >= 2^24 are never rounded before key encoding.
            X_mat = np.ascontiguousarray(raw_arr, dtype=np.float32 if raw_arr.dtype == np.float32 else np.float64)

        nrow, ncol = X_mat.shape
        if ncol < self.num_raw_features_:
            raise ValueError(f"Expected at least {self.num_raw_features_} columns, got {ncol}")
        in_dtype = _C_API_DTYPE_FLOAT64 if X_mat.dtype == np.float64 else _C_API_DTYPE_FLOAT32
        np_out_dtype = np.dtype(dtype)
        if np_out_dtype == np.dtype(np.float64):
            c_out_dtype = _C_API_DTYPE_FLOAT64
        elif np_out_dtype == np.dtype(np.float32):
            c_out_dtype = _C_API_DTYPE_FLOAT32
        else:
            raise ValueError(f"dtype must be float32 or float64, got {dtype!r}")

        c_copy_orig = 0 if is_df else (1 if copy_orig else 0)
        out_cols = (self.num_raw_features_ + self.num_ctr_features_) if c_copy_orig else self.num_ctr_features_
        out_buf = np.empty((nrow, out_cols), dtype=np_out_dtype)
        _safe_call(
            _FLC_CAT_CTR_TRANSFORM_EX(
                self._handle,
                ctypes.c_void_p(int(X_mat.ctypes.data)) if nrow > 0 else ctypes.c_void_p(0),
                ctypes.c_int(in_dtype),
                ctypes.c_int64(nrow),
                ctypes.c_int32(ncol),
                ctypes.c_int(1),
                ctypes.c_int(c_copy_orig),
                ctypes.c_int(c_out_dtype),
                ctypes.c_void_p(int(out_buf.ctypes.data)) if nrow > 0 else ctypes.c_void_p(0),
                ctypes.c_int(self.num_threads),
                ctypes.c_int(device_mode),
                ctypes.c_int(resolved_gpu_id),
            )
        )
        if is_df:
            ctr_df = pd_DataFrame(out_buf, index=X.index, columns=self.ctr_feature_names_)
            if not copy_orig:
                return ctr_df
            import pandas as pd  # noqa: PLC0415

            return pd.concat([X, ctr_df], axis=1)
        return out_buf

    def transform_nested_fold(
        self,
        X: Any,
        y: Any,
        *,
        fold_ids: Any,
        target_fold: int,
        inner_nfold: int = 4,
        sample_weight: Optional[Any] = None,
        seed: Optional[int] = None,
        copy_orig: bool = False,
        dtype: Any = np.float32,
    ) -> Any:
        """Compute strictly nested fold-clean CTR features for outer CV ``target_fold`` natively in C++.

        Conditional on the fixed 1-way/2-way/RSFC spec schema, priors, and any numeric RSFC bin
        edges of this fitted pool, neither labels ``y`` nor ``sample_weight`` on
        ``fold_ids == target_fold`` are ever read, guaranteeing schema alignment with ``transform()``
        at inference time.
        """
        if self._handle is None:
            raise FalcataError("CatCTRPool must be fitted before calling transform_nested_fold().")
        if isinstance(target_fold, (bool, np.bool_)):
            raise ValueError(f"target_fold must be an int in [0, 255], got {target_fold!r}")
        try:
            tf_int = int(target_fold.__index__())
        except (AttributeError, TypeError) as exc:
            raise ValueError(f"target_fold must be an int in [0, 255], got {target_fold!r}") from exc
        if not 0 <= tf_int <= 255:
            raise ValueError(f"target_fold must lie in [0, 255], got {tf_int}")
        if isinstance(inner_nfold, (bool, np.bool_)):
            raise ValueError(f"inner_nfold must be an int in [2, 64], got {inner_nfold!r}")
        try:
            ik_int = int(inner_nfold.__index__())
        except (AttributeError, TypeError) as exc:
            raise ValueError(f"inner_nfold must be an int in [2, 64], got {inner_nfold!r}") from exc
        if not 2 <= ik_int <= 64:
            raise ValueError(f"inner_nfold must lie in [2, 64], got {ik_int}")
        is_df = PANDAS_INSTALLED and isinstance(X, pd_DataFrame)
        if is_df:
            X_mat, _, _ = _encode_dataframe_for_ctr(X, pandas_categorical=self._pandas_categorical)
        else:
            raw_arr = np.asarray(X)
            if raw_arr.ndim != 2:
                raise ValueError(f"X must be 2-D, got shape {raw_arr.shape}")
            X_mat = np.ascontiguousarray(raw_arr, dtype=np.float32 if raw_arr.dtype == np.float32 else np.float64)

        nrow, ncol = X_mat.shape
        if ncol < self.num_raw_features_:
            raise ValueError(f"Expected at least {self.num_raw_features_} columns, got {ncol}")
        y_arr = np.ascontiguousarray(y, dtype=np.float64).ravel()
        if y_arr.shape[0] != nrow:
            raise ValueError(f"y length ({y_arr.shape[0]}) != X rows ({nrow})")
        fids_i64 = np.asarray(fold_ids).ravel()
        if fids_i64.shape[0] != nrow:
            raise ValueError(f"fold_ids length ({fids_i64.shape[0]}) != X rows ({nrow})")
        if not np.issubdtype(fids_i64.dtype, np.integer):
            raise ValueError(f"fold_ids must have an integer dtype, got {fids_i64.dtype}")
        if fids_i64.size > 0 and (int(fids_i64.min()) < 0 or int(fids_i64.max()) > 255):
            raise ValueError("fold_ids values must lie in [0, 255]")
        fids_arr = np.ascontiguousarray(fids_i64, dtype=np.uint8)

        sw_ptr = ctypes.c_void_p(0)
        sw_arr: Optional[np.ndarray] = None
        if sample_weight is not None:
            sw_arr = np.ascontiguousarray(sample_weight, dtype=np.float64).ravel()
            if sw_arr.shape[0] != nrow:
                raise ValueError(f"sample_weight length ({sw_arr.shape[0]}) != X rows ({nrow})")
            sw_ptr = ctypes.c_void_p(int(sw_arr.ctypes.data))

        in_dtype = _C_API_DTYPE_FLOAT64 if X_mat.dtype == np.float64 else _C_API_DTYPE_FLOAT32
        np_out_dtype = np.dtype(dtype)
        if np_out_dtype == np.dtype(np.float64):
            c_out_dtype = _C_API_DTYPE_FLOAT64
        elif np_out_dtype == np.dtype(np.float32):
            c_out_dtype = _C_API_DTYPE_FLOAT32
        else:
            raise ValueError(f"dtype must be float32 or float64, got {dtype!r}")

        c_copy_orig = 0 if is_df else (1 if copy_orig else 0)
        out_cols = (self.num_raw_features_ + self.num_ctr_features_) if c_copy_orig else self.num_ctr_features_
        out_buf = np.empty((nrow, out_cols), dtype=np_out_dtype)
        eff_seed = self.seed if seed is None else int(seed)
        _safe_call(
            _FLC_CAT_CTR_FIT_NESTED_FOLD(
                self._handle,
                ctypes.c_void_p(int(X_mat.ctypes.data)),
                ctypes.c_int(in_dtype),
                ctypes.c_int64(nrow),
                ctypes.c_int32(ncol),
                ctypes.c_int(1),
                ctypes.c_void_p(int(y_arr.ctypes.data)),
                sw_ptr,
                ctypes.c_void_p(int(fids_arr.ctypes.data)),
                ctypes.c_int(tf_int),
                ctypes.c_int(ik_int),
                ctypes.c_uint64(eff_seed & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_int(self.num_threads),
                ctypes.c_int(c_out_dtype),
                ctypes.c_int(c_copy_orig),
                ctypes.c_void_p(int(out_buf.ctypes.data)),
                ctypes.c_int64(out_buf.size),
            )
        )
        if is_df:
            ctr_df = pd_DataFrame(out_buf, index=X.index, columns=self.ctr_feature_names_)
            if not copy_orig:
                return ctr_df
            import pandas as pd  # noqa: PLC0415

            return pd.concat([X, ctr_df], axis=1)
        return out_buf

    def to_string(self) -> str:
        """Serialize this fitted CatCTRPool to UTF-8 text (including pandas categorical metadata if present)."""
        return _add_pandas_categories(self._native_string(), self._pandas_categorical)

    def _native_string(self) -> str:
        if self._handle is None:
            raise FalcataError("CatCTRPool must be fitted before serialization.")
        req_len = ctypes.c_int64(0)
        _safe_call(_FLC_CAT_CTR_POOL_TO_STRING(self._handle, ctypes.c_int64(0), ctypes.byref(req_len), None))
        buf = ctypes.create_string_buffer(int(req_len.value))
        _safe_call(_FLC_CAT_CTR_POOL_TO_STRING(self._handle, ctypes.c_int64(req_len.value), ctypes.byref(req_len), buf))
        return buf.value.decode("utf-8")

    @classmethod
    def from_string(cls, text: str) -> "CatCTRPool":
        """Deserialize a CatCTRPool from UTF-8 text produced by :meth:`to_string`."""
        pool = cls()
        new_handle = ctypes.c_void_p(0)
        native_text, pandas_categorical = _split_pandas_categories(text)
        _safe_call(_FLC_CAT_CTR_POOL_FROM_STRING(native_text.encode("utf-8"), ctypes.byref(new_handle)))
        pool._handle = new_handle
        pool._pandas_categorical = pandas_categorical
        pool._refresh_info()
        return pool

    def save(self, path: Union[str, Path]) -> None:
        """Save this fitted CatCTRPool to a text file."""
        Path(path).write_text(self.to_string(), encoding="utf-8")

    @classmethod
    def load(cls, path: Union[str, Path]) -> "CatCTRPool":
        """Load a CatCTRPool saved by :meth:`save`."""
        return cls.from_string(Path(path).read_text(encoding="utf-8"))

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["_handle"] = None
        state["_serialized_pool"] = self._native_string() if self._handle is not None else None
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        serialized = state.pop("_serialized_pool", None)
        state.pop("_pair_selection_mode", None)
        legacy_pair_sel = state.pop("pair_selection", None)
        if "_pair_selection" not in state:
            state["_pair_selection"] = legacy_pair_sel if legacy_pair_sel is not None else "supervised"
        state.setdefault("max_rsfc_specs", 0)
        state.setdefault("rsfc_min_gain", 0.015)
        state.setdefault("num_rsfc_specs_", 0)
        state.setdefault("device", "cpu")
        state.setdefault("gpu_device_id", 0)
        self.__dict__.update(state)
        self.pair_selection = self._pair_selection
        self._handle = None
        if serialized is not None:
            new_handle = ctypes.c_void_p(0)
            _safe_call(_FLC_CAT_CTR_POOL_FROM_STRING(serialized.encode("utf-8"), ctypes.byref(new_handle)))
            self._handle = new_handle
            self._refresh_info()
