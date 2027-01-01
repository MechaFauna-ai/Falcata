# coding: utf-8
"""Wrapper for C API of Falcata."""

# This import causes lib_falcata.{dll,dylib,so} to be loaded.
# It's intentionally done here, as early as possible, to avoid issues like
# "libgomp.so.1: cannot allocate memory in static TLS block" on aarch64 Linux.
#
# (gcc's libgomp allocates static thread-local storage when dynamically
# loaded; importing the native lib first, before anything else loads its own
# TLS-hungry shared objects, keeps the loader's static TLS block from
# running out.)
from .libpath import _LIB  # isort: skip

import abc
import codecs
import ctypes
import importlib
import inspect
import io
import json
import math
import operator
import os
import warnings
from collections import OrderedDict
from copy import deepcopy
from enum import Enum
from functools import wraps
from os import SEEK_END, environ
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock, RLock, local
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, Iterator, List, Optional, Set, Tuple, Union

import numpy as np

from .compat import (
    PANDAS_INSTALLED,
    _arrow_dataframe_column_names,
    _arrow_dataframe_shape,
    _arrow_dataframe_take,
    _arrow_series_all_ones,
    _ArrowCStreamLike,
    _ArrowLike,
    _export_arrow_c_stream,
    _extract_anndata_matrix,
    _is_anndata,
    _is_arrow_dataframe,
    _is_arrow_object,
    _is_arrow_series,
    _is_scipy_csc,
    _is_scipy_csr,
    _is_scipy_spmatrix,
    concat,
    pd_CategoricalDtype,
    pd_DataFrame,
    pd_Series,
)

if TYPE_CHECKING:
    from typing import Literal, TypeGuard

    import scipy.sparse


__all__ = [
    "Booster",
    "Dataset",
    "FalcataDeprecationWarning",
    "FalcataError",
    "LightGBMError",
    "register_logger",
    "Sequence",
]

# Native network state is shared by boosters on the same thread (THREAD_LOCAL
# in network.cpp). Keep each ownership record alive even if a booster moves threads.
_NETWORK_LOCAL = local()


class _NetworkState:
    def __init__(self) -> None:
        self.refcount = 0
        self.num_inits = 0  # how often a network of several machines was set up
        self.pending_free = False
        self.lock = RLock()


def _get_network_state() -> _NetworkState:
    if not hasattr(_NETWORK_LOCAL, "state"):
        _NETWORK_LOCAL.state = _NetworkState()
    state: _NetworkState = _NETWORK_LOCAL.state
    with state.lock:
        if state.pending_free and state.refcount == 0:
            _safe_call(_LIB.FLC_NetworkFree())
            state.pending_free = False
    return state


def _reset_network_after_error(inits_before: int) -> None:
    """Free the calling thread's native network if a booster that failed since then initialized it.

    ``inits_before`` is ``num_inits`` before that booster was created. The network of another booster is not
    touched if the failed one did not replace it. A failure here is logged and not raised.
    """
    if _get_network_state().num_inits == inits_before:
        return
    try:
        _safe_call(_LIB.FLC_NetworkFree())
        # boosters that are still alive keep the old record, so they cannot free or keep a later network
        _NETWORK_LOCAL.state = _NetworkState()
    except Exception as err:
        _log_warning(f"Could not free the network: {err}")


_BoosterHandle = ctypes.c_void_p
_DatasetHandle = ctypes.c_void_p
_ctypes_int_ptr = Union[
    "ctypes._Pointer[ctypes.c_int32]",
    "ctypes._Pointer[ctypes.c_int64]",
]
_ctypes_int_array = Union[
    "ctypes.Array[ctypes._Pointer[ctypes.c_int32]]",
    "ctypes.Array[ctypes._Pointer[ctypes.c_int64]]",
]
_ctypes_float_ptr = Union[
    "ctypes._Pointer[ctypes.c_float]",
    "ctypes._Pointer[ctypes.c_double]",
    "ctypes._Pointer[ctypes.c_int8]",
    "ctypes._Pointer[ctypes.c_int16]",
    "ctypes._Pointer[ctypes.c_uint8]",
    "ctypes._Pointer[ctypes.c_uint16]",
]
_ctypes_float_array = Union[
    "ctypes.Array[ctypes._Pointer[ctypes.c_float]]",
    "ctypes.Array[ctypes._Pointer[ctypes.c_double]]",
]
_FALCATA_EvalFunctionResultType = Tuple[str, float, bool]
_FALCATA_BoosterBestScoreType = Dict[str, Dict[str, float]]
_FALCATA_BoosterEvalMethodResultType = Tuple[str, str, float, bool]
_FALCATA_BoosterEvalMethodResultWithStandardDeviationType = Tuple[str, str, float, bool, float]
_FALCATA_CategoricalFeatureConfiguration = Union[List[str], List[int], "Literal['auto']"]
_FALCATA_FeatureNameConfiguration = Union[List[str], "Literal['auto']"]
_FALCATA_GroupType = Union[
    List[float],
    List[int],
    np.ndarray,
    pd_Series,
    _ArrowLike,
]
_FALCATA_PositionType = Union[
    np.ndarray,
    pd_Series,
]
_FALCATA_InitScoreType = Union[
    List[float],
    List[List[float]],
    np.ndarray,
    pd_Series,
    pd_DataFrame,
    _ArrowLike,
]
_FALCATA_TrainDataType = Union[
    str,
    Path,
    np.ndarray,
    pd_DataFrame,
    "scipy.sparse.spmatrix",
    "Sequence",
    List["Sequence"],
    List[np.ndarray],
    _ArrowCStreamLike,
]
_FALCATA_LabelType = Union[
    List[float],
    List[int],
    np.ndarray,
    pd_Series,
    pd_DataFrame,
    _ArrowLike,
]
_FALCATA_PredictDataType = Union[
    str,
    Path,
    np.ndarray,
    pd_DataFrame,
    "scipy.sparse.spmatrix",
    _ArrowCStreamLike,
]
_FALCATA_PredictReturnType = Union[
    np.ndarray,
    "scipy.sparse.spmatrix",
    List["scipy.sparse.spmatrix"],
]
_FALCATA_PredictSparseReturnType = Union[
    "scipy.sparse.spmatrix",
    List["scipy.sparse.spmatrix"],
]
_FALCATA_WeightType = Union[
    List[float],
    List[int],
    np.ndarray,
    pd_Series,
    _ArrowLike,
]
_FALCATA_SetFieldType = Union[
    List[List[float]],
    List[List[int]],
    List[float],
    List[int],
    np.ndarray,
    pd_Series,
    pd_DataFrame,
    _ArrowLike,
]

ZERO_THRESHOLD = 1e-35

_MULTICLASS_OBJECTIVES = {"multiclass", "multiclassova", "multiclass_ova", "ova", "ovr", "softmax"}


class FalcataError(Exception):
    """Error thrown by Falcata."""

    pass


#: Backwards-compatible alias for the pre-rename exception name.
LightGBMError = FalcataError


class _LabelColumnChanged(FalcataError):
    """Restoring saved labels would expose the original target as a feature."""


def _is_zero(x: float) -> bool:
    return -ZERO_THRESHOLD <= x <= ZERO_THRESHOLD


def _get_sample_count(total_nrow: int, params: str) -> int:
    sample_cnt = ctypes.c_int(0)
    _safe_call(
        _LIB.FLC_GetSampleCount(
            ctypes.c_int32(total_nrow),
            _c_str(params),
            ctypes.byref(sample_cnt),
        )
    )
    return sample_cnt.value


def _np2d_to_np1d(mat: np.ndarray) -> Tuple[np.ndarray, int]:
    dtype: "np.typing.DTypeLike"
    if mat.dtype in (np.float32, np.float64, np.int8, np.int16, np.uint8, np.uint16, np.float16):
        dtype = mat.dtype
    else:
        dtype = np.float32
    order: "Literal['C', 'F']"
    if mat.flags["F_CONTIGUOUS"]:
        order = "F"
        layout = _C_API_IS_COL_MAJOR
    else:
        order = "C"
        layout = _C_API_IS_ROW_MAJOR
    # ensure dtype and order, copies if either do not match
    data = np.asarray(mat, dtype=dtype, order=order)
    # flatten array without copying
    return data.ravel(order=order), layout


class _MissingType(Enum):
    NONE = "None"
    NAN = "NaN"
    ZERO = "Zero"


class _DummyLogger:
    def info(self, msg: str) -> None:
        print(msg)  # noqa: T201

    def warning(self, msg: str) -> None:
        warnings.warn(msg, stacklevel=3)


_LOGGER: Any = _DummyLogger()
_INFO_METHOD_NAME = "info"
_WARNING_METHOD_NAME = "warning"


def _has_method(logger: Any, method_name: str) -> bool:
    return callable(getattr(logger, method_name, None))


def register_logger(
    logger: Any,
    info_method_name: str = "info",
    warning_method_name: str = "warning",
) -> None:
    """Register custom logger.

    Parameters
    ----------
    logger : Any
        Custom logger.
    info_method_name : str, optional (default="info")
        Method used to log info messages.
    warning_method_name : str, optional (default="warning")
        Method used to log warning messages.
    """
    if not _has_method(logger, info_method_name) or not _has_method(logger, warning_method_name):
        raise TypeError(f"Logger must provide '{info_method_name}' and '{warning_method_name}' method")

    global _LOGGER, _INFO_METHOD_NAME, _WARNING_METHOD_NAME
    _LOGGER = logger
    _INFO_METHOD_NAME = info_method_name
    _WARNING_METHOD_NAME = warning_method_name


def _normalize_native_string(func: Callable[[str], None]) -> Callable[[str], None]:
    """Join log messages from native library which come by chunks."""
    msg_normalized: List[str] = []

    @wraps(func)
    def wrapper(msg: str) -> None:
        nonlocal msg_normalized
        # native Log::Write ends every message with a "\n" chunk, which flushes it
        if msg.strip() == "":
            msg = "".join(msg_normalized)
            msg_normalized = []
            return func(msg)
        else:
            msg_normalized.append(msg)

    return wrapper


def _log_info(msg: str) -> None:
    getattr(_LOGGER, _INFO_METHOD_NAME)(msg)


def _log_warning(msg: str) -> None:
    getattr(_LOGGER, _WARNING_METHOD_NAME)(msg)


@_normalize_native_string
def _log_native(msg: str) -> None:
    getattr(_LOGGER, _INFO_METHOD_NAME)(msg)


def _decode_native_text(msg: bytes) -> str:
    """Decode a log or error message from the native library.

    Messages quote input (data file tokens, column names, paths) that need not be UTF-8,
    and the native side cuts long messages at a fixed byte count, possibly inside a
    multi-byte character: neither may turn into a UnicodeDecodeError.
    """
    return msg.decode("utf-8", errors="replace")


def _log_callback(msg: bytes) -> None:
    """Redirect logs from native library into Python."""
    _log_native(_decode_native_text(msg))


# connect the Python logger to logging in lib_falcata
_DEFAULT_LIB: Any = _LIB
_FLC_PREDICT_MAT_FAST_INIT: Any = None
_FLC_PREDICT_MAT_FAST: Any = None
_FLC_PREDICT_CSR_FAST_INIT: Any = None
_FLC_PREDICT_CSR_FAST: Any = None
_FLC_PREDICT_COLUMNS_FAST_INIT: Any = None
_FLC_PREDICT_COLUMNS_FAST: Any = None
_FLC_FAST_CONFIG_FREE: Any = None
_FLC_DATASET_CREATE_COLUMNS: Any = None
_FLC_PREDICT_COLUMNS: Any = None
if environ.get("FALCATA_BUILD_DOC", "False") != "True":
    _LIB.FLC_GetLastError.restype = ctypes.c_char_p
    callback = ctypes.CFUNCTYPE(None, ctypes.c_char_p)
    _LIB.callback = callback(_log_callback)  # type: ignore[attr-defined]
    if _LIB.FLC_RegisterLogCallback(_LIB.callback) != 0:
        raise FalcataError(_decode_native_text(_LIB.FLC_GetLastError()))
    _FLC_PREDICT_MAT_FAST_INIT = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int32,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_void_p),
    )(("FLC_BoosterPredictForMatFastInit", _LIB))
    _FLC_PREDICT_MAT_FAST = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_void_p,
    )(("FLC_BoosterPredictForMatFast", _LIB))
    _FLC_PREDICT_CSR_FAST_INIT = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_void_p),
    )(("FLC_BoosterPredictForCSRFastInit", _LIB))
    _FLC_PREDICT_CSR_FAST = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_void_p,
    )(("FLC_BoosterPredictForCSRFast", _LIB))
    _FLC_PREDICT_COLUMNS_FAST_INIT = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_void_p),
    )(("FLC_BoosterPredictForColumnArraysFastInit", _LIB))
    _FLC_PREDICT_COLUMNS_FAST = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_void_p,
    )(("FLC_BoosterPredictForColumnArraysFast", _LIB))
    _FLC_FAST_CONFIG_FREE = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
    )(("FLC_FastConfigFree", _LIB))
    _FLC_DATASET_CREATE_COLUMNS = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    )(("FLC_DatasetCreateFromColumnArrays", _LIB))
    _FLC_PREDICT_COLUMNS = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_void_p,
    )(("FLC_BoosterPredictForColumnArrays", _LIB))

_NP_FLOAT64 = np.dtype(np.float64)
_NP_FLOAT32 = np.dtype(np.float32)
_NP_INT32 = np.dtype(np.int32)
_NP_INT64 = np.dtype(np.int64)
_EMPTY_BYTES = b""
_MAX_FAST_PREDICT_CACHE_SIZE = 8
_FAST_KIND_MAT = 0
_FAST_KIND_CSR = 1
_FAST_KIND_COLS = 2
_C_CHAR_FROM_BUFFER = ctypes.c_char.from_buffer
_CTYPES_ADDRESSOF = ctypes.addressof


def _ndarray_data_addr(arr: np.ndarray) -> int:
    """Return raw data pointer address of a numpy array with minimal Python overhead."""
    try:
        return _CTYPES_ADDRESSOF(_C_CHAR_FROM_BUFFER(arr))
    except (TypeError, ValueError):
        return arr.ctypes.data


class _FastConfigHolder:
    """RAII holder for a cached native FastConfigHandle.

    Keeping the handle inside a refcounted holder ensures a concurrent cache clear or eviction
    never frees the native ``FastConfigHandle`` while another thread is actively predicting with
    it (it does not extend the lifetime of the underlying ``Booster`` handle).
    """

    __slots__ = ("handle", "out_width", "_free")

    def __init__(self, handle: ctypes.c_void_p, out_width: int, free_fn: Any) -> None:
        self.handle: Optional[ctypes.c_void_p] = handle
        self.out_width = out_width
        self._free = free_fn

    def __del__(self) -> None:
        handle = self.handle
        if handle is not None:
            self.handle = None
            try:
                free_fn = self._free
                if free_fn is not None:
                    free_fn(handle)
            except (AttributeError, TypeError):
                pass


_NUMERIC_TYPES = (int, float, bool)


def _safe_call(ret: int) -> None:
    """Check the return value from C API call.

    Parameters
    ----------
    ret : int
        The return value from C API calls.
    """
    if ret != 0:
        raise FalcataError(_decode_native_text(_LIB.FLC_GetLastError()))


def _is_numeric(obj: Any) -> bool:
    """Check whether object is a number or not, include numpy number, etc."""
    try:
        float(obj)
        return True
    except (TypeError, ValueError):
        # TypeError: obj is not a string or a number
        # ValueError: invalid literal
        return False


def _is_numpy_1d_array(data: Any) -> bool:
    """Check whether data is a numpy 1-D array."""
    return isinstance(data, np.ndarray) and len(data.shape) == 1


def _is_numpy_column_array(data: Any) -> bool:
    """Check whether data is a column numpy array."""
    if not isinstance(data, np.ndarray):
        return False
    shape = data.shape
    return len(shape) == 2 and shape[1] == 1


def _cast_numpy_array_to_dtype(array: np.ndarray, dtype: "np.typing.DTypeLike") -> np.ndarray:
    """Cast numpy array to given dtype."""
    if array.dtype == dtype:
        return array
    return array.astype(dtype=dtype, copy=False)


def _is_1d_list(data: Any) -> bool:
    """Check whether data is a 1-D list."""
    return isinstance(data, list) and (not data or _is_numeric(data[0]))


def _is_list_of_numpy_arrays(data: Any) -> "TypeGuard[List[np.ndarray]]":
    return isinstance(data, list) and all(isinstance(x, np.ndarray) for x in data)


def _is_list_of_cuda_arrays(data: Any) -> bool:
    return isinstance(data, list) and all(hasattr(x, "__cuda_array_interface__") for x in data)


def _is_list_of_sequences(data: Any) -> "TypeGuard[List[Sequence]]":
    return isinstance(data, list) and all(isinstance(x, Sequence) for x in data)


def _is_1d_collection(data: Any) -> bool:
    """Check whether data is a 1-D collection."""
    return _is_numpy_1d_array(data) or _is_numpy_column_array(data) or _is_1d_list(data) or isinstance(data, pd_Series)


def _list_to_1d_numpy(
    *,
    data: Any,
    dtype: "np.typing.DTypeLike",
    name: str,
) -> np.ndarray:
    """Convert data to numpy 1-D array."""
    if _is_numpy_1d_array(data):
        return _cast_numpy_array_to_dtype(data, dtype)
    elif _is_numpy_column_array(data):
        _log_warning("Converting column-vector to 1d array")
        array = data.ravel()
        return _cast_numpy_array_to_dtype(array, dtype)
    elif _is_1d_list(data):
        return np.asarray(data, dtype=dtype)
    elif isinstance(data, pd_Series):
        _check_for_bad_pandas_dtypes(data.to_frame().dtypes)
        return np.asarray(data, dtype=dtype)  # SparseArray should be supported as well
    else:
        raise TypeError(
            f"Wrong type({type(data).__name__}) for {name}.\nIt should be list, numpy 1-D array or pandas Series"
        )


def _is_numpy_2d_array(data: Any) -> bool:
    """Check whether data is a numpy 2-D array."""
    return isinstance(data, np.ndarray) and len(data.shape) == 2 and data.shape[1] > 1


def _is_2d_list(data: Any) -> bool:
    """Check whether data is a 2-D list."""
    return isinstance(data, list) and len(data) > 0 and _is_1d_list(data[0])


def _is_2d_collection(data: Any) -> bool:
    """Check whether data is a 2-D collection."""
    return _is_numpy_2d_array(data) or _is_2d_list(data) or isinstance(data, pd_DataFrame)


def _arrow_label_columns(frame: Any) -> List[Any]:
    """Return the columns of a Polars frame or an Arrow table."""
    return frame.get_columns() if hasattr(frame, "get_columns") else frame.columns


def _label_matrix_to_numpy(label: Any, dtype: "np.typing.DTypeLike" = np.float32) -> Optional[np.ndarray]:
    """Return a label with several columns as a 2-D array [n_samples, n_targets], and None for any other label.

    Missing values (NaN, or null in pandas, polars and pyarrow data) become NaN.
    """
    matrix: Any
    if isinstance(label, np.ndarray):
        if label.ndim != 2 or label.shape[1] <= 1:
            return None
        matrix = label
    elif isinstance(label, pd_DataFrame):
        if label.shape[1] <= 1:
            return None
        _check_for_bad_pandas_dtypes(label.dtypes)
        matrix = label.to_numpy(dtype=dtype, na_value=np.nan)
    elif _is_arrow_dataframe(label):
        shape = _arrow_dataframe_shape(label)
        if shape is None or shape[1] <= 1:
            return None
        # column by column: the to_numpy() of polars Series and pyarrow ChunkedArrays turns nulls into NaN (None in an
        # object array) and needs neither pandas nor pyarrow
        columns = _arrow_label_columns(label)
        matrix = np.column_stack([np.asarray(column.to_numpy(), dtype=dtype) for column in columns])
    elif isinstance(label, list) and len(label) > 0 and isinstance(label[0], (list, tuple, np.ndarray)):
        matrix = np.asarray(label)
        if matrix.ndim != 2 or matrix.shape[1] <= 1:
            return None
    else:
        return None
    return np.asarray(matrix, dtype=dtype)


_pycapsule_get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
_pycapsule_get_pointer.restype = ctypes.c_void_p
_pycapsule_get_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]


def _extract_arrow_stream_capsule_pointer(pycapsule: object) -> ctypes.c_void_p:
    """Extract the raw pointer from a PyCapsule returned by __arrow_c_stream__."""
    return ctypes.c_void_p(_pycapsule_get_pointer(pycapsule, b"arrow_array_stream"))


def _data_to_2d_numpy(
    data: Any,
    dtype: "np.typing.DTypeLike",
    name: str,
) -> np.ndarray:
    """Convert data to numpy 2-D array."""
    if _is_numpy_2d_array(data):
        return _cast_numpy_array_to_dtype(data, dtype)
    if _is_2d_list(data):
        return np.array(data, dtype=dtype)
    if isinstance(data, pd_DataFrame):
        _check_for_bad_pandas_dtypes(data.dtypes)
        return _cast_numpy_array_to_dtype(data.values, dtype)
    raise TypeError(
        f"Wrong type({type(data).__name__}) for {name}.\n"
        "It should be list of lists, numpy 2-D array or pandas DataFrame"
    )


def _cfloat32_array_to_numpy(*, cptr: "ctypes._Pointer", length: int) -> np.ndarray:
    """Convert a ctypes float pointer array to a numpy array."""
    if isinstance(cptr, ctypes.POINTER(ctypes.c_float)):
        return np.ctypeslib.as_array(cptr, shape=(length,)).copy()
    else:
        raise RuntimeError("Expected float pointer")


def _cfloat64_array_to_numpy(*, cptr: "ctypes._Pointer", length: int) -> np.ndarray:
    """Convert a ctypes double pointer array to a numpy array."""
    if isinstance(cptr, ctypes.POINTER(ctypes.c_double)):
        return np.ctypeslib.as_array(cptr, shape=(length,)).copy()
    else:
        raise RuntimeError("Expected double pointer")


def _cint32_array_to_numpy(*, cptr: "ctypes._Pointer", length: int) -> np.ndarray:
    """Convert a ctypes int pointer array to a numpy array."""
    if isinstance(cptr, ctypes.POINTER(ctypes.c_int32)):
        return np.ctypeslib.as_array(cptr, shape=(length,)).copy()
    else:
        raise RuntimeError("Expected int32 pointer")


def _cint64_array_to_numpy(*, cptr: "ctypes._Pointer", length: int) -> np.ndarray:
    """Convert a ctypes int pointer array to a numpy array."""
    if isinstance(cptr, ctypes.POINTER(ctypes.c_int64)):
        return np.ctypeslib.as_array(cptr, shape=(length,)).copy()
    else:
        raise RuntimeError("Expected int64 pointer")


def _is_higher_better(metric_name: str) -> bool:
    """Whether a higher value of a built-in metric is better."""
    return metric_name in ("r2", "pearson") or metric_name.startswith(
        ("auc", "ndcg@", "map@", "average_precision", "c_index", "era_corr", "era_sharpe")
    )


def _c_str(string: str) -> ctypes.c_char_p:
    """Convert a Python string to C string."""
    return ctypes.c_char_p(string.encode("utf-8"))


def _c_array(ctype: type, values: List[Any]) -> ctypes.Array:
    """Convert a Python array to C array."""
    return (ctype * len(values))(*values)  # type: ignore[operator]


def _json_default_with_numpy(obj: Any) -> Any:
    """Convert numpy classes to JSON serializable objects."""
    if isinstance(obj, (np.integer, np.floating, np.bool_)):
        return obj.item()
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    # returning obj itself made json report "Circular reference detected"
    raise TypeError(
        f"Cannot store a pandas category of type {type(obj).__name__} ({obj!r}) in the model: "
        "only str, int, float and bool categories can be saved. Convert the categories, "
        "e.g. with df[col].cat.rename_categories(str), before training."
    )


def _to_string(x: Union[int, float, str, List]) -> str:
    if isinstance(x, list):
        val_list = ",".join(str(val) for val in x)
        return f"[{val_list}]"
    else:
        return str(x)


_STRICT_PARAM_KEYS = frozenset({"strict_params", "strict_parameter_validation"})


def _resolve_strict_flag(params: Optional[Dict[str, Any]], *, inherited_strict: bool = False) -> bool:
    """Resolve effective strict_params bool honoring canonical > alias precedence and validating bool syntax."""
    if not params:
        return inherited_strict
    raw_key: Optional[str] = None
    raw_val: Any = None
    if "strict_params" in params and params["strict_params"] is not None:
        raw_key = "strict_params"
        raw_val = params["strict_params"]
    elif "strict_parameter_validation" in params and params["strict_parameter_validation"] is not None:
        raw_key = "strict_parameter_validation"
        raw_val = params["strict_parameter_validation"]
    else:
        return inherited_strict
    if isinstance(raw_val, (bool, np.bool_)):
        return bool(raw_val)
    if isinstance(raw_val, str):
        low = raw_val.strip().lower()
        if low in ("true", "+"):
            return True
        if low in ("false", "-"):
            return False
    raise FalcataError(f'Parameter {raw_key} should be "true"/"+" or "false"/"-", got "{raw_val}"')


def _validate_params_if_strict(
    params: Optional[Dict[str, Any]],
    *,
    inherited_strict: bool = False,
) -> bool:
    """Invoke native C++ raw-key validation when ``strict_params=True`` (no-op otherwise).

    Returns the resolved strict boolean so callers can remember it (e.g. on ``Booster``).
    """
    strict = _resolve_strict_flag(params, inherited_strict=inherited_strict)
    if not strict or not params:
        return strict
    raw_keys: List[bytes] = []
    raw_vals: List[bytes] = []
    for key, val in params.items():
        if not isinstance(key, str) or "\x00" in key:
            raise FalcataError(f"Unknown parameter (strict_params=true): {key!r}")
        raw_keys.append(key.encode("utf-8"))
        if val is None:
            raw_vals.append(b"")
        elif callable(val):
            raw_vals.append(b"none")
        else:
            val_str = str(val)
            if "\x00" in val_str:
                val_str = val_str.replace("\x00", "")
            raw_vals.append(val_str.encode("utf-8"))
    n = len(raw_keys)
    keys_arr = (ctypes.c_char_p * n)(*raw_keys)
    vals_arr = (ctypes.c_char_p * n)(*raw_vals)
    _safe_call(_LIB.FLC_ValidateParameterKeys(ctypes.c_int32(n), keys_arr, vals_arr, ctypes.c_int32(1)))
    return True


def _strip_strict_keys(params: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not params:
        return {}
    return {k: v for k, v in params.items() if k not in _STRICT_PARAM_KEYS}


def _param_dict_to_str(data: Optional[Dict[str, Any]]) -> str:
    """Convert Python dictionary to string, which is passed to C API."""
    if data is None or not data:
        return ""
    pairs = []
    for key, val in data.items():
        if isinstance(val, (list, tuple, set)) or _is_numpy_1d_array(val):
            pairs.append(f"{key}={','.join(map(_to_string, val))}")
        elif isinstance(val, (str, Path, _NUMERIC_TYPES)) or _is_numeric(val):
            pairs.append(f"{key}={val}")
        elif val is not None:
            raise TypeError(f"Unknown type of parameter:{key}, got:{type(val).__name__}")
    return " ".join(pairs)


class _TempFile:
    """Proxy class to workaround errors on Windows."""

    def __enter__(self) -> "_TempFile":
        with NamedTemporaryFile(prefix="lightgbm_tmp_", delete=True) as f:
            self.name = f.name
            self.path = Path(self.name)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self.path.is_file():
            self.path.unlink()


# DeprecationWarning is not shown by default, so let's create our own with higher level
# ref: https://peps.python.org/pep-0565/#additional-use-case-for-futurewarning
class FalcataDeprecationWarning(FutureWarning):
    """Custom deprecation warning."""

    pass


class _ConfigAliases:
    # lazy evaluation to allow import without dynamic library, e.g., for docs generation
    aliases = None

    @staticmethod
    def _get_all_param_aliases() -> Dict[str, List[str]]:
        buffer_len = 1 << 20
        tmp_out_len = ctypes.c_int64(0)
        string_buffer = ctypes.create_string_buffer(buffer_len)
        ptr_string_buffer = ctypes.c_char_p(ctypes.addressof(string_buffer))
        _safe_call(
            _LIB.FLC_DumpParamAliases(
                ctypes.c_int64(buffer_len),
                ctypes.byref(tmp_out_len),
                ptr_string_buffer,
            )
        )
        actual_len = tmp_out_len.value
        # if buffer length is not long enough, re-allocate a buffer
        if actual_len > buffer_len:
            string_buffer = ctypes.create_string_buffer(actual_len)
            ptr_string_buffer = ctypes.c_char_p(ctypes.addressof(string_buffer))
            _safe_call(
                _LIB.FLC_DumpParamAliases(
                    ctypes.c_int64(actual_len),
                    ctypes.byref(tmp_out_len),
                    ptr_string_buffer,
                )
            )
        return json.loads(
            string_buffer.value.decode("utf-8"), object_hook=lambda obj: {k: [k] + v for k, v in obj.items()}
        )

    @classmethod
    def get(cls, *args: str) -> Set[str]:
        if cls.aliases is None:
            cls.aliases = cls._get_all_param_aliases()
        ret = set()
        for i in args:
            ret.update(cls.get_sorted(i))
        return ret

    @classmethod
    def get_sorted(cls, name: str) -> List[str]:
        if cls.aliases is None:
            cls.aliases = cls._get_all_param_aliases()
        return cls.aliases.get(name, [name])

    @classmethod
    def get_by_alias(cls, *args: str) -> Set[str]:
        if cls.aliases is None:
            cls.aliases = cls._get_all_param_aliases()
        ret = set(args)
        for arg in args:
            for aliases in cls.aliases.values():
                if arg in aliases:
                    ret.update(aliases)
                    break
        return ret


def _choose_param_value(main_param_name: str, params: Dict[str, Any], default_value: Any) -> Dict[str, Any]:
    """Get a single parameter value, accounting for aliases.

    Parameters
    ----------
    main_param_name : str
        Name of the main parameter to get a value for. One of the keys of ``_ConfigAliases``.
    params : dict
        Dictionary of Falcata parameters.
    default_value : Any
        Default value to use for the parameter, if none is found in ``params``.

    Returns
    -------
    params : dict
        A ``params`` dict with exactly one value for ``main_param_name``, and all aliases ``main_param_name`` removed.
        If both ``main_param_name`` and one or more aliases for it are found, the value of ``main_param_name`` will be preferred.
    """
    # avoid side effects on passed-in parameters
    params = deepcopy(params)

    aliases = _ConfigAliases.get_sorted(main_param_name)
    aliases = [a for a in aliases if a != main_param_name]

    # if main_param_name was provided, keep that value and remove all aliases
    if main_param_name in params.keys():
        for param in aliases:
            params.pop(param, None)
        return params

    # if main param name was not found, search for an alias
    for param in aliases:
        if param in params.keys():
            params[main_param_name] = params[param]
            break

    if main_param_name in params.keys():
        for param in aliases:
            params.pop(param, None)
        return params

    # neither of main_param_name, aliases were found
    params[main_param_name] = default_value

    return params


_MAX_INT32 = (1 << 31) - 1

"""Macro definition of data type in C API of Falcata"""
_C_API_DTYPE_FLOAT32 = 0
_C_API_DTYPE_FLOAT64 = 1
_C_API_DTYPE_INT32 = 2
_C_API_DTYPE_INT64 = 3
_C_API_DTYPE_INT8 = 4
_C_API_DTYPE_INT16 = 5
_C_API_DTYPE_UINT8 = 6
_C_API_DTYPE_UINT16 = 7
_C_API_DTYPE_FLOAT16 = 8
_C_API_DTYPE_UINT32 = 9
_C_API_DTYPE_UINT64 = 10
_C_API_DTYPE_BOOL = 11

"""Macro definition of per-column flags in columnar C API of Falcata"""
_C_API_COLUMN_FLAG_NONE = 0
_C_API_COLUMN_FLAG_NEG_IS_NA = 1

_NUMPY_TO_C_API_DTYPE: Dict[Tuple[str, int], int] = {
    ("f", 2): _C_API_DTYPE_FLOAT16,
    ("f", 4): _C_API_DTYPE_FLOAT32,
    ("f", 8): _C_API_DTYPE_FLOAT64,
    ("i", 1): _C_API_DTYPE_INT8,
    ("i", 2): _C_API_DTYPE_INT16,
    ("i", 4): _C_API_DTYPE_INT32,
    ("i", 8): _C_API_DTYPE_INT64,
    ("u", 1): _C_API_DTYPE_UINT8,
    ("u", 2): _C_API_DTYPE_UINT16,
    ("u", 4): _C_API_DTYPE_UINT32,
    ("u", 8): _C_API_DTYPE_UINT64,
    ("b", 1): _C_API_DTYPE_BOOL,
}
_SIGNED_INT_KIND_SIZES = frozenset({("i", 1), ("i", 2), ("i", 4), ("i", 8)})

"""Macro definition of data order in matrix"""
_C_API_IS_COL_MAJOR = 0
_C_API_IS_ROW_MAJOR = 1

"""Macro definition of prediction type in C API of Falcata"""
_C_API_PREDICT_NORMAL = 0
_C_API_PREDICT_RAW_SCORE = 1
_C_API_PREDICT_LEAF_INDEX = 2
_C_API_PREDICT_CONTRIB = 3
_C_API_PREDICT_INTERACTIONS = 4


def _reshape_interactions(preds: Any, nrow: int, num_class: int, num_features: int) -> Any:
    """Reshape flat SHAP interaction values into ``(nrow, F+1, F+1)`` or ``(nrow, K, F+1, F+1)``."""
    stride = num_features + 1
    shape = (nrow, stride, stride) if num_class == 1 else (nrow, num_class, stride, stride)
    return preds.reshape(shape)


_C_API_VIRTUAL_ENSEMBLE_MEMBERS = 0
_C_API_VIRTUAL_ENSEMBLE_TOTAL_UNCERTAINTY = 1

"""Macro definition of sparse matrix type"""
_C_API_MATRIX_TYPE_CSR = 0
_C_API_MATRIX_TYPE_CSC = 1

"""Macro definition of feature importance type"""
_C_API_FEATURE_IMPORTANCE_SPLIT = 0
_C_API_FEATURE_IMPORTANCE_GAIN = 1

_C_API_TREES_DF_FLAG_HAS_SPLIT = 1 << 0
_C_API_TREES_DF_FLAG_HAS_SINGLE_NODE_TREE = 1 << 1
_C_API_TREES_DF_FLAG_HAS_NUMERIC_SPLIT = 1 << 2
_C_API_TREES_DF_FLAG_HAS_CATEGORICAL_SPLIT = 1 << 3
_C_API_TREES_DF_FLAG_ALL_WEIGHTS_INT = 1 << 4
_C_API_TREES_DF_FLAG_ALL_VALUES_INT = 1 << 5


def _validate_int32_id_array(data: Any, name: str) -> None:
    """Validate that a per-row integer identifier array is 1-D, integer-typed, and within int32 bounds."""
    raw_arr = np.asarray(data)
    if raw_arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {raw_arr.shape}")
    if not np.issubdtype(raw_arr.dtype, np.integer):
        raise ValueError(f"{name} must have an integer dtype, got {raw_arr.dtype}")
    if raw_arr.size > 0:
        i32 = np.iinfo(np.int32)
        if int(raw_arr.min()) < i32.min or int(raw_arr.max()) > i32.max:
            raise ValueError(
                f"{name} values must fit in int32 [{i32.min}, {i32.max}]; "
                f"got [{int(raw_arr.min())}, {int(raw_arr.max())}]"
            )


"""Data type of data field"""
_FIELD_TYPE_MAPPER = {
    "_label_index": _C_API_DTYPE_INT32,
    "label": _C_API_DTYPE_FLOAT32,
    "label_matrix": _C_API_DTYPE_FLOAT32,
    "label_upper_bound": _C_API_DTYPE_FLOAT32,
    "weight": _C_API_DTYPE_FLOAT32,
    "init_score": _C_API_DTYPE_FLOAT64,
    "offset": _C_API_DTYPE_FLOAT64,
    "exposure": _C_API_DTYPE_FLOAT64,
    "group": _C_API_DTYPE_INT32,
    "position": _C_API_DTYPE_INT32,
    "era": _C_API_DTYPE_INT32,
    "constraint_group": _C_API_DTYPE_INT32,
}

"""String name to int feature importance type mapper"""
_FEATURE_IMPORTANCE_TYPE_MAPPER = {
    "split": _C_API_FEATURE_IMPORTANCE_SPLIT,
    "gain": _C_API_FEATURE_IMPORTANCE_GAIN,
}


def _convert_from_sliced_object(data: np.ndarray) -> np.ndarray:
    """Fix the memory of multi-dimensional sliced object."""
    if isinstance(data, np.ndarray) and isinstance(data.base, np.ndarray):
        if not data.flags.c_contiguous:
            _log_warning(
                "Usage of np.ndarray subset (sliced data) is not recommended "
                "due to it will double the peak memory cost in Falcata."
            )
            return np.copy(data)
    return data


def _c_float_array(data: np.ndarray) -> Tuple[_ctypes_float_ptr, int, np.ndarray]:
    """Get pointer of float/small-int numpy array / list."""
    if _is_1d_list(data):
        data = np.asarray(data)
    if _is_numpy_1d_array(data):
        data = _convert_from_sliced_object(data)
        assert data.flags.c_contiguous
        ptr_data: _ctypes_float_ptr
        if data.dtype == np.float32:
            ptr_data = data.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            type_data = _C_API_DTYPE_FLOAT32
        elif data.dtype == np.float64:
            ptr_data = data.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            type_data = _C_API_DTYPE_FLOAT64
        elif data.dtype == np.int8:
            ptr_data = data.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))
            type_data = _C_API_DTYPE_INT8
        elif data.dtype == np.int16:
            ptr_data = data.ctypes.data_as(ctypes.POINTER(ctypes.c_int16))
            type_data = _C_API_DTYPE_INT16
        elif data.dtype == np.uint8:
            ptr_data = data.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            type_data = _C_API_DTYPE_UINT8
        elif data.dtype == np.uint16:
            ptr_data = data.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
            type_data = _C_API_DTYPE_UINT16
        elif data.dtype == np.float16:
            # the C side bins halves through their raw IEEE 754 bit patterns
            ptr_data = data.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
            type_data = _C_API_DTYPE_FLOAT16
        else:
            raise TypeError(
                f"Expected np.float32, np.float64, np.float16 or a small int (np.int8/np.int16/np.uint8/np.uint16), met type({data.dtype})"
            )
    else:
        raise TypeError(f"Unknown type({type(data).__name__})")
    return (ptr_data, type_data, data)  # return `data` to avoid the temporary copy is freed


def _canonical_sparse(matrix: Any) -> Any:
    """Return a CSR / CSC matrix in scipy's canonical format: sorted indices and no duplicate entries.

    The C API walks each CSC column's row indices in order, and takes a duplicate entry once, where scipy
    sums duplicates: a matrix outside the canonical format was trained on, or predicted for, as a different
    matrix. A non-canonical matrix is copied, so the caller's matrix is left as it is.
    """
    if matrix.has_canonical_format:
        return matrix
    matrix = matrix.copy()
    matrix.sum_duplicates()
    return matrix


def _c_int_array(data: np.ndarray) -> Tuple[_ctypes_int_ptr, int, np.ndarray]:
    """Get pointer of int numpy array / list."""
    if _is_1d_list(data):
        data = np.asarray(data)
    if _is_numpy_1d_array(data):
        data = _convert_from_sliced_object(data)
        assert data.flags.c_contiguous
        ptr_data: _ctypes_int_ptr
        if data.dtype == np.int32:
            ptr_data = data.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            type_data = _C_API_DTYPE_INT32
        elif data.dtype == np.int64:
            ptr_data = data.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
            type_data = _C_API_DTYPE_INT64
        else:
            raise TypeError(f"Expected np.int32 or np.int64, met type({data.dtype})")
    else:
        raise TypeError(f"Unknown type({type(data).__name__})")
    return (ptr_data, type_data, data)  # return `data` to avoid the temporary copy is freed


def _is_allowed_numpy_dtype(dtype: type) -> bool:
    float128 = getattr(np, "float128", type(None))
    return issubclass(dtype, (np.integer, np.floating, np.bool_)) and not issubclass(dtype, (np.timedelta64, float128))


def _check_for_bad_pandas_dtypes(pandas_dtypes_series: pd_Series) -> None:
    bad_pandas_dtypes = [
        f"{column_name}: {pandas_dtype}"
        for column_name, pandas_dtype in pandas_dtypes_series.items()
        if not _is_allowed_numpy_dtype(pandas_dtype.type)
    ]
    if bad_pandas_dtypes:
        raise ValueError(
            f"pandas dtypes must be int, float or bool.\nFields with bad pandas dtypes: {', '.join(bad_pandas_dtypes)}"
        )


def _pandas_to_numpy(
    data: pd_DataFrame,
    target_dtype: "np.typing.DTypeLike",
    check_dtypes: bool = True,
) -> np.ndarray:
    if check_dtypes:
        _check_for_bad_pandas_dtypes(data.dtypes)
    try:
        # most common case (no nullable dtypes)
        return data.to_numpy(dtype=target_dtype, copy=False)
    except TypeError:
        # 1.0 <= pd version < 1.1 and nullable dtypes, least common case
        # raises error because array is casted to type(pd.NA) and there's no na_value argument
        return data.astype(target_dtype, copy=False).values
    except ValueError:
        # data has nullable dtypes, but we can specify na_value argument and copy will be made
        return data.to_numpy(dtype=target_dtype, na_value=np.nan)


def _validate_dataframe_feature_names(handle: _BoosterHandle, data: pd_DataFrame) -> None:
    data_names = [str(x) for x in data.columns]
    ptr_names = (ctypes.c_char_p * len(data_names))()
    ptr_names[:] = [x.encode("utf-8") for x in data_names]
    _safe_call(
        _LIB.FLC_BoosterValidateFeatureNames(
            handle,
            ptr_names,
            ctypes.c_int(len(data_names)),
        )
    )


_SMALL_OR_F32_DTYPES = (np.int8, np.int16, np.uint8, np.uint16, np.float32, np.float16, np.bool_)
_SMALL_INT_DTYPES = (np.int8, np.int16, np.uint8, np.uint16)
_SINGLE_BLOCK_ZERO_COPY_DTYPES = (np.float32, np.float64, np.int8, np.int16, np.uint8, np.uint16)


def _single_numeric_block_dtype(data: pd_DataFrame) -> Optional[np.dtype]:
    """Return the numpy dtype if a pandas DataFrame is backed by a single plain-numpy numeric block, else None."""
    mgr = getattr(data, "_mgr", None)
    blocks = getattr(mgr, "blocks", None)
    if blocks is not None and len(blocks) == 1:
        dt = getattr(blocks[0], "dtype", None)
        if isinstance(dt, np.dtype) and _is_allowed_numpy_dtype(dt.type):
            return dt
    return None


def _pandas_cuda_itemsize(data: pd_DataFrame, pandas_categorical: Optional[List[List]] = None) -> Optional[int]:
    """Return the input element byte width (4 or 8) _cuda_predict will use for a DataFrame, or None if ineligible."""
    if len(data.shape) != 2 or data.shape[0] < 1 or data.shape[1] < 1:
        return None
    single_dt = _single_numeric_block_dtype(data)
    if single_dt is not None:
        if pandas_categorical is not None and len(pandas_categorical) != 0:
            return None
        return 4 if single_dt.type in _SMALL_OR_F32_DTYPES else 8
    cat_count = 0
    np_dtypes: List[Any] = []
    valid = True
    for dtype in data.dtypes:
        if isinstance(dtype, pd_CategoricalDtype):
            cat_count += 1
        elif isinstance(dtype, np.dtype):
            if not _is_allowed_numpy_dtype(dtype.type):
                valid = False
                break
            np_dtypes.append(dtype.type)
        else:
            # Nullable pandas numeric/boolean extension dtypes promote to float in _data_from_pandas.
            type_cls = getattr(dtype, "type", None)
            if type_cls is None or not _is_allowed_numpy_dtype(type_cls):
                valid = False
                break
            np_dtypes.append(np.float64)
    if not valid or (pandas_categorical is not None and cat_count != len(pandas_categorical)):
        return None
    if cat_count > 0 or not np_dtypes:
        return 8
    try:
        res = np.result_type(*np_dtypes)
    except TypeError:
        res = None
    return None if res is None else (4 if res in _SMALL_OR_F32_DTYPES else 8)


def _data_from_pandas(
    data: pd_DataFrame,
    feature_name: _FALCATA_FeatureNameConfiguration,
    categorical_feature: _FALCATA_CategoricalFeatureConfiguration,
    pandas_categorical: Optional[List[List]],
) -> Tuple[np.ndarray, List[str], Union[List[str], List[int]], List[List]]:
    if len(data.shape) != 2 or data.shape[0] < 1:
        raise ValueError("Input data must be 2 dimensional and non empty.")

    single_dt = _single_numeric_block_dtype(data)
    if single_dt is not None:
        if pandas_categorical is None:
            pandas_categorical = []
        elif len(pandas_categorical) != 0:
            raise ValueError("train and valid dataset categorical_feature do not match.")
        if feature_name == "auto":
            feature_name = [str(col) for col in data.columns]
        if categorical_feature == "auto":
            categorical_feature = []
        if single_dt.type in _SMALL_INT_DTYPES:
            target_dtype: Any = single_dt
        else:
            target_dtype = np.result_type(single_dt, np.float32)
        return (
            data.to_numpy(dtype=target_dtype, copy=False),
            feature_name,
            categorical_feature,
            pandas_categorical,
        )

    # determine feature names
    if feature_name == "auto":
        feature_name = [str(col) for col in data.columns]

    dtypes_series = data.dtypes
    # determine categorical features
    cat_cols = [
        col for col, dtype in zip(data.columns, dtypes_series, strict=True) if isinstance(dtype, pd_CategoricalDtype)
    ]
    cat_cols_not_ordered: List[str] = [col for col in cat_cols if not data[col].cat.ordered]
    if cat_cols:
        # take shallow copy only when modifying categorical columns
        # whole column modifications don't change the original df
        data = data.copy(deep=False)
    if pandas_categorical is None:  # train dataset
        pandas_categorical = [list(data[col].cat.categories) for col in cat_cols]
    else:
        if len(cat_cols) != len(pandas_categorical):
            raise ValueError("train and valid dataset categorical_feature do not match.")
        for col, category in zip(cat_cols, pandas_categorical, strict=True):
            if list(data[col].cat.categories) != list(category):
                data[col] = data[col].cat.set_categories(category)
    if cat_cols:  # cat_cols is list
        # Convert categorical codes directly via NumPy, keeping float32 when all
        # category indices fit exactly in IEEE-754 float32 (<= 2^24) so a single
        # categorical column does not upcast an otherwise float32 DataFrame to
        # float64 via replace({-1: np.nan}).
        cat_arrays = {}
        for col in cat_cols:
            cat_accessor = data[col].cat
            codes = cat_accessor.codes.to_numpy()
            out_dtype = np.float32 if len(cat_accessor.categories) <= (1 << 24) else np.float64
            arr = codes.astype(out_dtype, copy=True)
            if len(codes) > 0:
                neg_mask = codes < 0
                if neg_mask.any():
                    arr[neg_mask] = np.nan
            cat_arrays[col] = arr
        data[cat_cols] = pd_DataFrame(cat_arrays, index=data.index)
        dtypes_series = data.dtypes

    # use cat cols from DataFrame
    if categorical_feature == "auto":
        categorical_feature = cat_cols_not_ordered

    # Validate column dtypes before np.result_type() so mixed datetime/timedelta/string columns
    # raise Falcata's ValueError instead of NumPy's DTypePromotionError.
    _check_for_bad_pandas_dtypes(dtypes_series)
    df_dtypes = [dtype.type for dtype in dtypes_series]
    # frames of plain numpy-backed small ints skip the float conversion: the C
    # ingestion bins int8/int16/uint8/uint16 natively (such columns have no NA);
    # nullable/categorical/object columns must keep going through floats
    base_result_dtype = np.result_type(*df_dtypes) if df_dtypes else None
    small_int_frame = (
        not cat_cols
        and base_result_dtype is not None
        and all(isinstance(dtype, np.dtype) for dtype in dtypes_series)
        and base_result_dtype in _SMALL_INT_DTYPES
    )
    if small_int_frame:
        target_dtype = base_result_dtype
    else:
        # so that the target dtype considers floats
        df_dtypes.append(np.float32)
        target_dtype = np.result_type(*df_dtypes)

    return (
        _pandas_to_numpy(data, target_dtype=target_dtype, check_dtypes=False),
        feature_name,
        categorical_feature,
        pandas_categorical,
    )


class _PandasColumnTable:
    """Zero-copy columnar descriptor for a pandas DataFrame passed to C++ columnar APIs."""

    __slots__ = (
        "nrow",
        "ncol",
        "data_ptrs",
        "na_mask_ptrs",
        "dtypes",
        "strides",
        "flags",
        "holders",
    )

    def __init__(
        self,
        *,
        nrow: int,
        ncol: int,
        data_ptrs: np.ndarray,
        na_mask_ptrs: Optional[np.ndarray],
        dtypes: np.ndarray,
        strides: np.ndarray,
        flags: Optional[np.ndarray],
        holders: List[Any],
    ) -> None:
        self.nrow = nrow
        self.ncol = ncol
        self.data_ptrs = data_ptrs
        self.na_mask_ptrs = na_mask_ptrs
        self.dtypes = dtypes
        self.strides = strides
        self.flags = flags
        self.holders = holders


def _should_use_pandas_columnar(
    data: pd_DataFrame,
    params: Optional[Dict[str, Any]] = None,
) -> bool:
    """Return True when a pandas DataFrame should take the zero-copy C++ columnar path."""
    if len(data.shape) != 2 or data.shape[0] < 1 or data.shape[1] < 1 or data.shape[0] > _MAX_INT32:
        return False
    if params and params.get("missing_sentinel") not in (None, ""):
        return False
    single_dt = _single_numeric_block_dtype(data)
    if single_dt is not None and single_dt.type in _SINGLE_BLOCK_ZERO_COPY_DTYPES:
        return False
    return True


def _extract_pandas_block_columns(data: pd_DataFrame, nrow: int, ncol: int) -> Optional[List[Any]]:
    """Fast zero-copy extraction of per-column backing arrays via pandas BlockManager."""
    mgr = getattr(data, "_mgr", None)
    blocks = getattr(mgr, "blocks", None)
    if blocks is None:
        return None
    cols: List[Any] = [None] * ncol
    seen = 0
    for block in blocks:
        locs = getattr(block, "mgr_locs", None)
        loc_arr = getattr(locs, "as_array", None) if locs is not None else None
        if loc_arr is None:
            return None
        vals = block.values
        n_locs = len(loc_arr)
        if isinstance(vals, np.ndarray) and vals.ndim == 2 and vals.shape == (n_locs, nrow):
            for i, col_idx in enumerate(loc_arr):
                cols[int(col_idx)] = vals[i]
                seen += 1
        elif n_locs == 1 and getattr(vals, "shape", None) == (nrow,):
            cols[int(loc_arr[0])] = vals
            seen += 1
        else:
            return None
    return cols if seen == ncol else None


def _columns_from_pandas(
    data: pd_DataFrame,
    feature_name: _FALCATA_FeatureNameConfiguration,
    categorical_feature: _FALCATA_CategoricalFeatureConfiguration,
    pandas_categorical: Optional[List[List]],
) -> Tuple[_PandasColumnTable, List[str], Union[List[str], List[int]], List[List]]:
    """Extract per-column zero-copy descriptors from a pandas DataFrame without 2-D consolidation."""
    if len(data.shape) != 2 or data.shape[0] < 1:
        raise ValueError("Input data must be 2 dimensional and non empty.")

    nrow, ncol = data.shape
    columns = data.columns
    if feature_name == "auto":
        feature_name = [str(col) for col in columns]

    raw_cols = _extract_pandas_block_columns(data, nrow, ncol)
    if raw_cols is None:
        raw_cols = [data.iloc[:, j]._values for j in range(ncol)]

    cat_indices: List[int] = []
    cat_cols_not_ordered: List[Any] = []
    for j in range(ncol):
        rc = raw_cols[j]
        dt = rc.dtype
        if isinstance(dt, pd_CategoricalDtype):
            cat_indices.append(j)
            if not rc.ordered:
                cat_cols_not_ordered.append(columns[j])

    out_pandas_categorical: List[List]
    if pandas_categorical is None:
        out_pandas_categorical = [list(raw_cols[j].categories) for j in cat_indices]
    else:
        if len(cat_indices) != len(pandas_categorical):
            raise ValueError("train and valid dataset categorical_feature do not match.")
        out_pandas_categorical = pandas_categorical

    if categorical_feature == "auto":
        categorical_feature = cat_cols_not_ordered

    data_ptrs = np.empty(ncol, dtype=np.uintp)
    dtypes = np.empty(ncol, dtype=np.intc)
    strides = np.empty(ncol, dtype=np.int64)
    na_mask_ptrs: Optional[np.ndarray] = None
    flags: Optional[np.ndarray] = None
    holders: List[Any] = []
    bad_pandas_dtypes: List[str] = []
    cat_pos = 0

    for j in range(ncol):
        rc = raw_cols[j]
        dt = rc.dtype
        if isinstance(dt, pd_CategoricalDtype):
            if pandas_categorical is None:
                codes = rc.codes
            else:
                expected_cats = pandas_categorical[cat_pos]
                if list(rc.categories) != list(expected_cats):
                    codes = rc.set_categories(expected_cats).codes
                else:
                    codes = rc.codes
            cat_pos += 1
            if (
                not isinstance(codes, np.ndarray)
                or (codes.dtype.kind, codes.dtype.itemsize) not in _SIGNED_INT_KIND_SIZES
            ):
                codes = np.asarray(codes, dtype=np.int32)
            elif not codes.dtype.isnative:
                codes = np.ascontiguousarray(codes, dtype=codes.dtype.newbyteorder("="))
            data_ptrs[j] = _ndarray_data_addr(codes)
            dtypes[j] = _NUMPY_TO_C_API_DTYPE[(codes.dtype.kind, codes.dtype.itemsize)]
            strides[j] = codes.strides[0]
            if flags is None:
                flags = np.zeros(ncol, dtype=np.intc)
            flags[j] = _C_API_COLUMN_FLAG_NEG_IS_NA
            holders.append(codes)
        elif isinstance(rc, np.ndarray):
            c_dtype = _NUMPY_TO_C_API_DTYPE.get((dt.kind, dt.itemsize))
            if not _is_allowed_numpy_dtype(dt.type) or c_dtype is None:
                bad_pandas_dtypes.append(f"{columns[j]}: {dt}")
                continue
            arr = rc
            if not arr.dtype.isnative:
                arr = np.ascontiguousarray(arr, dtype=arr.dtype.newbyteorder("="))
            data_ptrs[j] = _ndarray_data_addr(arr)
            dtypes[j] = c_dtype
            strides[j] = arr.strides[0]
            holders.append(arr)
        else:
            type_cls = getattr(dt, "type", None)
            if not isinstance(type_cls, type) or not _is_allowed_numpy_dtype(type_cls):
                bad_pandas_dtypes.append(f"{columns[j]}: {dt}")
                continue
            data_arr = getattr(rc, "_data", None)
            mask_arr = getattr(rc, "_mask", None)
            data_c_dtype = (
                _NUMPY_TO_C_API_DTYPE.get((data_arr.dtype.kind, data_arr.dtype.itemsize))
                if isinstance(data_arr, np.ndarray)
                else None
            )
            if (
                isinstance(data_arr, np.ndarray)
                and isinstance(mask_arr, np.ndarray)
                and data_arr.ndim == 1
                and mask_arr.ndim == 1
                and len(data_arr) == nrow
                and len(mask_arr) == nrow
                and data_c_dtype is not None
                and mask_arr.dtype == np.bool_
            ):
                if not data_arr.dtype.isnative:
                    data_arr = np.ascontiguousarray(data_arr, dtype=data_arr.dtype.newbyteorder("="))
                if mask_arr.strides[0] != 1:
                    mask_arr = np.ascontiguousarray(mask_arr, dtype=np.uint8)
                data_ptrs[j] = data_arr.ctypes.data
                dtypes[j] = data_c_dtype
                strides[j] = data_arr.strides[0]
                if na_mask_ptrs is None:
                    na_mask_ptrs = np.zeros(ncol, dtype=np.uintp)
                na_mask_ptrs[j] = mask_arr.ctypes.data
                holders.append(data_arr)
                holders.append(mask_arr)
            else:
                fallback_dt: "np.typing.DTypeLike" = np.float32 if type_cls in _SMALL_OR_F32_DTYPES else np.float64
                try:
                    arr = rc.to_numpy(dtype=fallback_dt, na_value=np.nan)
                except TypeError:
                    arr = np.asarray(rc.astype(fallback_dt), dtype=fallback_dt)
                if not arr.dtype.isnative:
                    arr = np.ascontiguousarray(arr, dtype=arr.dtype.newbyteorder("="))
                data_ptrs[j] = arr.ctypes.data
                dtypes[j] = _NUMPY_TO_C_API_DTYPE[(arr.dtype.kind, arr.dtype.itemsize)]
                strides[j] = arr.strides[0]
                holders.append(arr)

    if bad_pandas_dtypes:
        raise ValueError(
            f"pandas dtypes must be int, float or bool.\nFields with bad pandas dtypes: {', '.join(bad_pandas_dtypes)}"
        )

    return (
        _PandasColumnTable(
            nrow=nrow,
            ncol=ncol,
            data_ptrs=data_ptrs,
            na_mask_ptrs=na_mask_ptrs,
            dtypes=dtypes,
            strides=strides,
            flags=flags,
            holders=holders,
        ),
        feature_name,
        categorical_feature,
        out_pandas_categorical,
    )


_PICKLE_FORMAT = os.environ.get("FALCATA_PICKLE_FORMAT", "falb").strip().lower()
if _PICKLE_FORMAT not in ("falb", "text"):  # never fail an import over this
    _log_warning(f'Unknown FALCATA_PICKLE_FORMAT "{_PICKLE_FORMAT}", using "falb"')
    _PICKLE_FORMAT = "falb"

_FALB_MAGIC = b"FALB"


def set_pickle_format(fmt: str) -> None:
    """Choose the payload ``pickle`` writes for a Booster.

    Parameters
    ----------
    fmt : str
        ``"falb"`` (default) pickles the compact binary model -- typically ~10x
        smaller than the text payload, with bit-identical predictions.
        ``"text"`` restores the old behaviour, which is what you want when the
        pickle has to be read by stock LightGBM or an older Falcata.

    Notes
    -----
    Unpickling always accepts BOTH payloads regardless of this setting, so
    existing pickles keep working forever. The initial value can also be set
    with the ``FALCATA_PICKLE_FORMAT`` environment variable.
    """
    global _PICKLE_FORMAT
    fmt = fmt.strip().lower()
    if fmt not in ("falb", "text"):
        raise ValueError(f'pickle format must be "falb" or "text", got "{fmt}"')
    _PICKLE_FORMAT = fmt


def get_pickle_format() -> str:
    """Return the payload ``pickle`` currently writes for a Booster."""
    return _PICKLE_FORMAT


_FALB_MAGIC = b"FALB"
_FLCC_MAGIC = b"FLCC"


def _is_falb(blob: bytes) -> bool:
    return len(blob) >= 4 and blob[:4] in (_FALB_MAGIC, _FLCC_MAGIC)


def _dump_pandas_categorical(
    pandas_categorical: Optional[List[List]],
    file_name: Optional[Union[str, Path]] = None,
) -> str:
    categorical_json = json.dumps(pandas_categorical, default=_json_default_with_numpy)
    pandas_str = f"\npandas_categorical:{categorical_json}\n"
    if file_name is not None:
        with open(file_name, "a") as f:
            f.write(pandas_str)
    return pandas_str


def _flcc_payload_end(file: Any, size: int) -> Optional[int]:
    # FLCC v1 (CompositeBoosting::SaveModelToBinary): 92-byte fixed header
    # followed by objective_str, l2_weights (f64), l2_top_col_indices (i32),
    # primary FALB, secondary FALB.
    # FLCC v2 (CompositeBoosting::SaveModelToBinaryV2): 112-byte fixed header
    # storing total_payload_bytes at bytes [8..16).
    # Any pandas_categorical trailer follows immediately after payload_end.
    if size < 16:
        return None
    file.seek(0)
    hdr_prefix = file.read(16)
    if len(hdr_prefix) != 16:
        return None
    version = int.from_bytes(hdr_prefix[4:8], "little")
    result: Optional[int] = None
    if version == 1 and size >= 92:
        file.seek(0)
        flcc_hdr = file.read(92)
        if len(flcc_hdr) == 92:
            obj_len = int.from_bytes(flcc_hdr[64:68], "little")
            w_len = int.from_bytes(flcc_hdr[68:72], "little")
            top_len = int.from_bytes(flcc_hdr[72:76], "little")
            p_len = int.from_bytes(flcc_hdr[76:84], "little")
            s_len = int.from_bytes(flcc_hdr[84:92], "little")
            payload_end = 92 + obj_len + 8 * w_len + 4 * top_len + p_len + s_len
            if payload_end <= size:
                result = payload_end
    elif version in (2, 3):  # v3 adds a signed magnitude section inside the payload
        total_bytes = int.from_bytes(hdr_prefix[8:16], "little")
        if 112 <= total_bytes <= size:
            result = total_bytes
    return result


def _falb_payload_end(file: Any, header: bytes, size: int) -> Optional[int]:
    if len(header) >= 4 and header[:4] == _FLCC_MAGIC:
        return _flcc_payload_end(file, size)
    # FALB v1 (FALB::kVersion in src/boosting/falb.h): 32-byte header
    # followed by 40-byte section entries.
    # Categories are appended after all stored section payloads.
    if len(header) != 32 or int.from_bytes(header[4:8], "little") != 1:
        return None
    section_count = int.from_bytes(header[24:28], "little")
    if section_count > (size - 32) // 40:
        return None
    payload_end = 32 + 40 * section_count
    for _ in range(section_count):
        entry = file.read(40)
        section_offset = int.from_bytes(entry[16:24], "little")
        stored_len = int.from_bytes(entry[24:32], "little")
        if section_offset > size or stored_len > size - section_offset:
            return None
        payload_end = max(payload_end, section_offset + stored_len)
    return payload_end


def _load_pandas_categorical(
    file_name: Optional[Union[str, Path]] = None,
    model_str: Optional[str] = None,
    model_bin: Optional[bytes] = None,
) -> Optional[List[List]]:
    pandas_key = "pandas_categorical:"
    offset = -len(pandas_key)
    if file_name is not None or model_bin is not None:
        with open(file_name, "rb") if file_name is not None else io.BytesIO(model_bin) as f:  # type: ignore[arg-type]
            f.seek(0, SEEK_END)
            size = f.tell()
            f.seek(0)
            header = f.read(32)
            if _is_falb(header):
                payload_end = _falb_payload_end(f, header, size)
                if payload_end is None:
                    return None
                f.seek(payload_end)
                lines = f.readlines()
            else:
                tail_len = min(size, len(pandas_key))
                while True:
                    f.seek(-tail_len, SEEK_END)
                    lines = f.readlines()
                    if len(lines) >= 2 or tail_len == size:
                        break
                    tail_len = min(size, tail_len * 2)
        # Search for a line-aligned trailer before decoding anything. FALB
        # payloads are arbitrary bytes and are not UTF-8 model text.
        marker = pandas_key.encode("ascii")
        trailer = next((line.strip() for line in reversed(lines) if line.startswith(marker)), None)
        if trailer is None:
            return None
        try:
            last_line = trailer.decode("utf-8")
        except UnicodeDecodeError:
            return None
    elif model_str is not None:
        idx = model_str.rfind("\n", 0, offset)
        last_line = model_str[idx:].strip()
    if last_line.startswith(pandas_key):
        return json.loads(last_line[len(pandas_key) :])
    else:
        return None


class Sequence(abc.ABC):
    """
    Generic data access interface.

    Object should support the following operations:

    .. code-block::

        # Get total row number.
        >>> len(seq)
        # Random access by row index. Used for data sampling.
        >>> seq[10]
        # Range data access. Used to read data in batch when constructing Dataset.
        >>> seq[0:100]
        # Optionally specify batch_size to control range data read size.
        >>> seq.batch_size

    - With random access, **data sampling does not need to go through all data**.
    - With range data access, there's **no need to read all data into memory thus reduce memory usage**.

    Attributes
    ----------
    batch_size : int
        Default size of a batch.
    """

    batch_size = 4096  # Defaults to read 4K rows in each batch.

    @abc.abstractmethod
    def __getitem__(self, idx: Union[int, slice, List[int]]) -> np.ndarray:
        """Return data for given row index.

        A basic implementation should look like this:

        .. code-block:: python

            if isinstance(idx, numbers.Integral):
                return self._get_one_line(idx)
            elif isinstance(idx, slice):
                return np.stack([self._get_one_line(i) for i in range(idx.start, idx.stop)])
            elif isinstance(idx, list):
                # Only required if using ``Dataset.subset()``.
                return np.array([self._get_one_line(i) for i in idx])
            else:
                raise TypeError(f"Sequence index must be integer, slice or list, got {type(idx).__name__}")

        Parameters
        ----------
        idx : int, slice[int], list[int]
            Item index.

        Returns
        -------
        result : numpy 1-D array or numpy 2-D array
            1-D array if idx is int, 2-D array if idx is slice or list.
        """
        raise NotImplementedError("Sub-classes of falcata.Sequence must implement __getitem__()")

    @abc.abstractmethod
    def __len__(self) -> int:
        """Return row count of this sequence."""
        raise NotImplementedError("Sub-classes of falcata.Sequence must implement __len__()")


def _ordinal_info(handle: Any) -> Optional[Dict[str, Any]]:
    """Thresholds and expected-value weights of an ordinal_cdf model handle, None for any other objective."""
    num = ctypes.c_int32(0)
    _safe_call(_LIB.FLC_BoosterGetOrdinalInfo(handle, ctypes.c_int32(0), ctypes.byref(num), None, None, None))
    if num.value == 0:
        return None
    thresholds = np.empty(num.value, dtype=np.float64)
    coefficients = np.empty(num.value, dtype=np.float64)
    center = ctypes.c_double(0.0)
    _safe_call(
        _LIB.FLC_BoosterGetOrdinalInfo(
            handle,
            num,
            ctypes.byref(num),
            thresholds.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            coefficients.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(center),
        )
    )
    return {"thresholds": thresholds, "coefficients": coefficients, "center": center.value}


class _InnerPredictor:
    """_InnerPredictor of Falcata.

    Not exposed to user.
    Used only for prediction, usually used for continued training.

    .. note::

        Can be converted from Booster, but cannot be converted to Booster.
    """

    def __init__(
        self,
        booster_handle: _BoosterHandle,
        pandas_categorical: Optional[List[List]],
        pred_parameter: Dict[str, Any],
        manage_handle: bool,
        num_class: Optional[int] = None,
    ):
        """Initialize the _InnerPredictor.

        Parameters
        ----------
        booster_handle : object
            Handle of Booster.
        pandas_categorical : list of list, or None
            If provided, list of categories for ``pandas`` categorical columns.
            Where the ``i``th element of the list contains the categories for the ``i``th categorical feature.
        pred_parameter : dict
            Other parameters for the prediction.
        manage_handle : bool
            If ``True``, free the corresponding Booster on the C++ side when this Python object is deleted.
        num_class : int or None, optional (default=None)
            Number of classes / outputs per row if already known by caller; otherwise queried from C API.
        """
        self._handle = booster_handle
        self.__is_manage_handle = manage_handle
        self.pandas_categorical = pandas_categorical
        self.pred_parameter = _param_dict_to_str(pred_parameter) if pred_parameter else ""

        if num_class is not None:
            self.num_class = num_class
        else:
            out_num_class = ctypes.c_int(0)
            _safe_call(
                _LIB.FLC_BoosterGetNumClasses(
                    self._handle,
                    ctypes.byref(out_num_class),
                )
            )
            self.num_class = out_num_class.value

    @classmethod
    def from_booster(
        cls,
        booster: "Booster",
        pred_parameter: Dict[str, Any],
    ) -> "_InnerPredictor":
        """Initialize an ``_InnerPredictor`` from a ``Booster``.

        Parameters
        ----------
        booster : Booster
            Booster.
        pred_parameter : dict
            Other parameters for the prediction.
        """
        return cls(
            booster_handle=booster._handle,
            pandas_categorical=booster.pandas_categorical,
            pred_parameter=pred_parameter,
            manage_handle=False,
            num_class=getattr(booster, "_Booster__num_class", None),
        )

    @classmethod
    def from_model_file(
        cls,
        model_file: Union[str, Path],
        pred_parameter: Dict[str, Any],
    ) -> "_InnerPredictor":
        """Initialize an ``_InnerPredictor`` from a text file containing a Falcata model.

        Parameters
        ----------
        model_file : str or pathlib.Path
            Path to the model file.
        pred_parameter : dict
            Other parameters for the prediction.
        """
        booster_handle = ctypes.c_void_p()
        out_num_iterations = ctypes.c_int(0)
        _safe_call(
            _LIB.FLC_BoosterCreateFromModelfile(
                _c_str(str(model_file)),
                ctypes.byref(out_num_iterations),
                ctypes.byref(booster_handle),
            )
        )
        return cls(
            booster_handle=booster_handle,
            pandas_categorical=_load_pandas_categorical(file_name=model_file),
            pred_parameter=pred_parameter,
            manage_handle=True,
        )

    def __del__(self) -> None:
        try:
            if self.__is_manage_handle:
                _safe_call(_LIB.FLC_BoosterFree(self._handle))
        except AttributeError:
            pass

    def __getstate__(self) -> Dict[str, Any]:
        this = self.__dict__.copy()
        this.pop("handle", None)
        this.pop("_handle", None)
        return this

    def predict(
        self,
        data: Union[_FALCATA_PredictDataType, _PandasColumnTable],
        start_iteration: int = 0,
        num_iteration: int = -1,
        raw_score: bool = False,
        pred_leaf: bool = False,
        pred_contrib: bool = False,
        data_has_header: bool = False,
        validate_features: bool = False,
        *,
        pred_interactions: bool = False,
    ) -> _FALCATA_PredictReturnType:
        """Predict logic.

        Parameters
        ----------
        data : str, pathlib.Path, numpy array, pandas DataFrame, scipy.sparse, pyarrow Table or polars DataFrame
            Data source for prediction.
            If str or pathlib.Path, it represents the path to a text file (CSV, TSV, or LibSVM).
        start_iteration : int, optional (default=0)
            Start index of the iteration to predict.
        num_iteration : int, optional (default=-1)
            Iteration used for prediction.
        raw_score : bool, optional (default=False)
            Whether to predict raw scores.
        pred_leaf : bool, optional (default=False)
            Whether to predict leaf index.
        pred_contrib : bool, optional (default=False)
            Whether to predict feature contributions.
        data_has_header : bool, optional (default=False)
            Whether data has header.
            Used only for txt data.
        validate_features : bool, optional (default=False)
            If True, ensure that the features used to predict match the ones used to train.
            Used only if data is pandas DataFrame.

        Returns
        -------
        result : numpy array, scipy.sparse or list of scipy.sparse
            Prediction result.
            Can be sparse or a list of sparse objects (each element represents predictions for one class) for feature contributions (when ``pred_contrib=True``).
        """
        if isinstance(data, Dataset):
            raise TypeError("Cannot use Dataset instance for prediction, please use raw data instead")
        if isinstance(data, pd_DataFrame) and validate_features:
            _validate_dataframe_feature_names(self._handle, data)

        if isinstance(data, pd_DataFrame):
            if _should_use_pandas_columnar(data):
                data = _columns_from_pandas(
                    data=data,
                    feature_name=[],
                    categorical_feature=[],
                    pandas_categorical=self.pandas_categorical,
                )[0]
            else:
                data = _data_from_pandas(
                    data=data,
                    feature_name=[],
                    categorical_feature=[],
                    pandas_categorical=self.pandas_categorical,
                )[0]

        if pred_interactions and (pred_leaf or pred_contrib):
            raise ValueError("pred_interactions cannot be combined with pred_leaf or pred_contrib")
        predict_type = _C_API_PREDICT_NORMAL
        if raw_score:
            predict_type = _C_API_PREDICT_RAW_SCORE
        if pred_leaf:
            predict_type = _C_API_PREDICT_LEAF_INDEX
        if pred_contrib:
            predict_type = _C_API_PREDICT_CONTRIB
        if pred_interactions:
            predict_type = _C_API_PREDICT_INTERACTIONS

        # With pred_leaf the output size depends on the number of iterations. The C++ side resolves the range when it
        # predicts, so if another thread trains this Booster after the buffer was sized, a range resolved there
        # (num_iteration <= 0, or one reaching past the end of the model) gets longer and the prediction writes past
        # the buffer. Resolve the range here, once, and size the buffer for that count (see __get_num_preds): the
        # C++ side never predicts more iterations than an explicit num_iteration, and a concurrent rollback only
        # makes the result shorter, which the length checks report.
        empty_leaf_range = False
        if predict_type == _C_API_PREDICT_LEAF_INDEX:
            num_iteration = self.__num_remaining_iterations(start_iteration, num_iteration)
            if num_iteration == 0:
                # No iteration in range, and 0 cannot be passed (it means "all"). Run a raw-score prediction instead,
                # whose size does not depend on the iterations, to validate the data and count its rows.
                empty_leaf_range = True
                predict_type = _C_API_PREDICT_RAW_SCORE

        if _is_anndata(data):
            data, _ = _extract_anndata_matrix(data)
        if isinstance(data, np.ndarray):
            preds, nrow = self.__pred_for_np2d(
                mat=data,
                start_iteration=start_iteration,
                num_iteration=num_iteration,
                predict_type=predict_type,
            )
        elif isinstance(data, (str, Path)):
            preds, nrow = self.__pred_for_file(
                path=data,
                data_has_header=data_has_header,
                start_iteration=start_iteration,
                num_iteration=num_iteration,
                predict_type=predict_type,
            )
        elif _is_scipy_csr(data):
            # TODO: remove 'type: ignore[assignment]' when https://github.com/lightgbm-org/LightGBM/pull/6348 is resolved.
            preds, nrow = self.__pred_for_csr(  # type: ignore[assignment]
                csr=_canonical_sparse(data),
                start_iteration=start_iteration,
                num_iteration=num_iteration,
                predict_type=predict_type,
            )
        elif _is_scipy_csc(data):
            # TODO: remove 'type: ignore[assignment]' when https://github.com/lightgbm-org/LightGBM/pull/6348 is resolved.
            preds, nrow = self.__pred_for_csc(  # type: ignore[assignment]
                csc=_canonical_sparse(data),
                start_iteration=start_iteration,
                num_iteration=num_iteration,
                predict_type=predict_type,
            )
        elif isinstance(data, _PandasColumnTable):
            preds, nrow = self.__pred_for_columns(
                table=data,
                start_iteration=start_iteration,
                num_iteration=num_iteration,
                predict_type=predict_type,
            )
        elif _is_arrow_dataframe(data):
            preds, nrow = self.__pred_for_arrow(
                data=data,
                start_iteration=start_iteration,
                num_iteration=num_iteration,
                predict_type=predict_type,
            )
        elif isinstance(data, list):
            try:
                data = np.array(data)
            except BaseException as err:
                raise ValueError("Cannot convert data list to numpy array.") from err
            preds, nrow = self.__pred_for_np2d(
                mat=data,
                start_iteration=start_iteration,
                num_iteration=num_iteration,
                predict_type=predict_type,
            )
        else:
            try:
                import scipy.sparse  # noqa: PLC0415
            except ImportError as err:
                raise TypeError(
                    f"Cannot predict data for type {type(data).__name__} (scipy is not installed for sparse conversion)"
                ) from err
            try:
                _log_warning("Converting data to scipy sparse matrix.")
                csr = scipy.sparse.csr_matrix(data)
            except BaseException as err:
                raise TypeError(f"Cannot predict data for type {type(data).__name__}") from err
            # TODO: remove 'type: ignore[assignment]' when https://github.com/lightgbm-org/LightGBM/pull/6348 is resolved.
            preds, nrow = self.__pred_for_csr(  # type: ignore[assignment]
                csr=csr,
                start_iteration=start_iteration,
                num_iteration=num_iteration,
                predict_type=predict_type,
            )
        if empty_leaf_range:
            return np.empty((nrow, 0), dtype=np.int32)
        if pred_leaf:
            preds = preds.astype(np.int32)
        if pred_interactions:
            num_feat = ctypes.c_int(0)
            _safe_call(_LIB.FLC_BoosterGetNumFeature(self._handle, ctypes.byref(num_feat)))
            return _reshape_interactions(preds, nrow, self.num_class, num_feat.value)
        is_sparse = type(preds) is not np.ndarray and (isinstance(preds, list) or _is_scipy_spmatrix(preds))
        if not is_sparse and (nrow == 0 or preds.size != nrow or pred_leaf or pred_contrib):
            if nrow == 0:
                width = self.__get_num_preds(
                    start_iteration=start_iteration, num_iteration=num_iteration, nrow=1, predict_type=predict_type
                )
                if width != 1 or pred_leaf or pred_contrib:
                    preds = preds.reshape(0, width)
            elif preds.size % nrow == 0:
                preds = preds.reshape(nrow, -1)
            else:
                raise ValueError(f"Length of predict result ({preds.size}) cannot be divide nrow ({nrow})")
        return preds

    def __num_remaining_iterations(self, start_iteration: int, num_iteration: int) -> int:
        """Resolve an iteration range to the number of iterations it covers now, the way the C++ side clamps it."""
        out_iteration = ctypes.c_int(0)
        _safe_call(_LIB.FLC_BoosterGetCurrentIteration(self._handle, ctypes.byref(out_iteration)))
        total_iterations = out_iteration.value
        remaining = total_iterations - min(max(start_iteration, 0), total_iterations)
        return min(num_iteration, remaining) if num_iteration > 0 else remaining

    def __pred_for_file(
        self,
        *,
        path: Union[str, Path],
        data_has_header: bool,
        start_iteration: int,
        num_iteration: int,
        predict_type: int,
    ) -> Tuple[np.ndarray, int]:
        """Predict for a data file, receiving the predictions in memory (no result file to write and parse)."""
        out_num_row = ctypes.c_int64(0)
        out_len = ctypes.c_int64(0)
        out_result = ctypes.POINTER(ctypes.c_double)()
        _safe_call(
            _LIB.FLC_BoosterPredictForFileToArray(
                self._handle,
                _c_str(str(path)),
                ctypes.c_int(data_has_header),
                ctypes.c_int(predict_type),
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                _c_str(self.pred_parameter),
                ctypes.byref(out_num_row),
                ctypes.byref(out_len),
                ctypes.byref(out_result),
            )
        )
        try:
            if out_len.value > 0:
                preds = np.ctypeslib.as_array(out_result, shape=(out_len.value,)).copy()
            else:
                preds = np.empty(0, dtype=np.float64)
        finally:
            _safe_call(_LIB.FLC_BoosterFreePredictForFileResult(out_result))
        return preds, out_num_row.value

    def __get_num_preds(
        self,
        *,
        start_iteration: int,
        num_iteration: int,
        nrow: int,
        predict_type: int,
    ) -> int:
        """Get size of prediction result."""
        if nrow > _MAX_INT32:
            raise FalcataError(
                "Falcata cannot perform prediction for data "
                f"with number of rows greater than MAX_INT32 ({_MAX_INT32}).\n"
                "You can split your data into chunks "
                "and then concatenate predictions for them"
            )
        if predict_type == _C_API_PREDICT_LEAF_INDEX and num_iteration > 0:
            # predict() resolved the range to this fixed count: size for it rather than asking the C++ side, whose
            # answer would change if another thread trains or rolls back this Booster before the prediction runs
            per_iteration = ctypes.c_int(0)
            _safe_call(_LIB.FLC_BoosterNumModelPerIteration(self._handle, ctypes.byref(per_iteration)))
            return nrow * num_iteration * per_iteration.value
        n_preds = ctypes.c_int64(0)
        _safe_call(
            _LIB.FLC_BoosterCalcNumPredict(
                self._handle,
                ctypes.c_int(nrow),
                ctypes.c_int(predict_type),
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                ctypes.byref(n_preds),
            )
        )
        return n_preds.value

    def __inner_predict_np2d(
        self,
        mat: np.ndarray,
        start_iteration: int,
        num_iteration: int,
        predict_type: int,
        preds: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, int]:
        data, layout = _np2d_to_np1d(mat)
        ptr_data, type_ptr_data, _ = _c_float_array(data)
        nrow = mat.shape[0]
        if predict_type in (_C_API_PREDICT_NORMAL, _C_API_PREDICT_RAW_SCORE) and nrow <= _MAX_INT32:
            n_preds = nrow * self.num_class
        else:
            n_preds = self.__get_num_preds(
                start_iteration=start_iteration,
                num_iteration=num_iteration,
                nrow=nrow,
                predict_type=predict_type,
            )
        if preds is None:
            preds = np.empty(n_preds, dtype=np.float64)
        elif len(preds.shape) != 1 or len(preds) != n_preds:
            raise ValueError("Wrong length of pre-allocated predict array")
        out_num_preds = ctypes.c_int64(0)
        param_cstr = _c_str(self.pred_parameter) if self.pred_parameter else _EMPTY_C_STR
        _safe_call(
            _LIB.FLC_BoosterPredictForMat(
                self._handle,
                ptr_data,
                ctypes.c_int(type_ptr_data),
                ctypes.c_int32(nrow),
                ctypes.c_int32(mat.shape[1]),
                ctypes.c_int(layout),
                ctypes.c_int(predict_type),
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                param_cstr,
                ctypes.byref(out_num_preds),
                preds.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        )
        if n_preds != out_num_preds.value:
            raise ValueError("Wrong length for predict results")
        return preds, nrow

    def __pred_for_np2d(
        self,
        mat: np.ndarray,
        start_iteration: int,
        num_iteration: int,
        predict_type: int,
    ) -> Tuple[np.ndarray, int]:
        """Predict for a 2-D numpy matrix."""
        if len(mat.shape) != 2:
            raise ValueError("Input numpy.ndarray or list must be 2 dimensional")

        nrow = mat.shape[0]
        if nrow > _MAX_INT32:
            sections = np.arange(_MAX_INT32, nrow, _MAX_INT32)
            # __get_num_preds() cannot work with nrow > MAX_INT32, so calculate overall number of predictions piecemeal
            n_preds = [
                self.__get_num_preds(
                    start_iteration=start_iteration,
                    num_iteration=num_iteration,
                    nrow=int(i),
                    predict_type=predict_type,
                )
                for i in np.diff([0] + list(sections) + [nrow])
            ]
            n_preds_sections = np.array([0] + n_preds, dtype=np.intp).cumsum()
            preds = np.empty(sum(n_preds), dtype=np.float64)
            for chunk, (start_idx_pred, end_idx_pred) in zip(
                np.array_split(mat, sections), zip(n_preds_sections, n_preds_sections[1:], strict=True), strict=True
            ):
                # avoid memory consumption by arrays concatenation operations
                self.__inner_predict_np2d(
                    mat=chunk,
                    start_iteration=start_iteration,
                    num_iteration=num_iteration,
                    predict_type=predict_type,
                    preds=preds[start_idx_pred:end_idx_pred],
                )
            return preds, nrow
        else:
            return self.__inner_predict_np2d(
                mat=mat,
                start_iteration=start_iteration,
                num_iteration=num_iteration,
                predict_type=predict_type,
                preds=None,
            )

    def __create_sparse_native(
        self,
        cs: Union["scipy.sparse.csc_matrix", "scipy.sparse.csr_matrix"],
        out_shape: np.ndarray,
        out_ptr_indptr: "ctypes._Pointer",
        out_ptr_indices: "ctypes._Pointer",
        out_ptr_data: "ctypes._Pointer",
        indptr_type: int,
        data_type: int,
        is_csr: bool,
    ) -> _FALCATA_PredictSparseReturnType:
        import scipy.sparse  # noqa: PLC0415

        # create numpy array from output arrays
        data_indices_len = out_shape[0]
        indptr_len = out_shape[1]
        if indptr_type == _C_API_DTYPE_INT32:
            out_indptr = _cint32_array_to_numpy(cptr=out_ptr_indptr, length=indptr_len)
        elif indptr_type == _C_API_DTYPE_INT64:
            out_indptr = _cint64_array_to_numpy(cptr=out_ptr_indptr, length=indptr_len)
        else:
            raise TypeError("Expected int32 or int64 type for indptr")
        if data_type == _C_API_DTYPE_FLOAT32:
            out_data = _cfloat32_array_to_numpy(cptr=out_ptr_data, length=data_indices_len)
        elif data_type == _C_API_DTYPE_FLOAT64:
            out_data = _cfloat64_array_to_numpy(cptr=out_ptr_data, length=data_indices_len)
        else:
            raise TypeError("Expected float32 or float64 type for data")
        out_indices = _cint32_array_to_numpy(cptr=out_ptr_indices, length=data_indices_len)
        # one column per input feature plus the expected value, which sits at the model's feature count (with
        # predict_disable_shape_check=True the input may have fewer columns than the model)
        num_model_features = ctypes.c_int(0)
        _safe_call(_LIB.FLC_BoosterGetNumFeature(self._handle, ctypes.byref(num_model_features)))
        num_output_cols = max(cs.shape[1], num_model_features.value) + 1
        # break up indptr based on number of rows (note more than one matrix in multiclass case)
        per_class_indptr_shape = cs.indptr.shape[0] if is_csr else num_output_cols + 1
        out_indptr_arrays = np.split(out_indptr, out_indptr.shape[0] / per_class_indptr_shape)
        # reformat output into a csr or csc matrix or list of csr or csc matrices
        cs_output_matrices = []
        offset = 0
        for cs_indptr in out_indptr_arrays:
            matrix_indptr_len = cs_indptr[cs_indptr.shape[0] - 1]
            cs_indices = out_indices[offset + cs_indptr[0] : offset + matrix_indptr_len]
            cs_data = out_data[offset + cs_indptr[0] : offset + matrix_indptr_len]
            offset += matrix_indptr_len
            cs_shape = [cs.shape[0], num_output_cols]
            # note: make sure we copy data as it will be deallocated next
            if is_csr:
                cs_output_matrices.append(scipy.sparse.csr_matrix((cs_data, cs_indices, cs_indptr), cs_shape))
            else:
                cs_output_matrices.append(scipy.sparse.csc_matrix((cs_data, cs_indices, cs_indptr), cs_shape))
        # free the temporary native indptr, indices, and data
        _safe_call(
            _LIB.FLC_BoosterFreePredictSparse(
                out_ptr_indptr,
                out_ptr_indices,
                out_ptr_data,
                ctypes.c_int(indptr_type),
                ctypes.c_int(data_type),
            )
        )
        if len(cs_output_matrices) == 1:
            return cs_output_matrices[0]
        return cs_output_matrices

    def __inner_predict_csr(
        self,
        csr: "scipy.sparse.csr_matrix",
        start_iteration: int,
        num_iteration: int,
        predict_type: int,
        preds: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, int]:
        nrow = len(csr.indptr) - 1
        n_preds = self.__get_num_preds(
            start_iteration=start_iteration,
            num_iteration=num_iteration,
            nrow=nrow,
            predict_type=predict_type,
        )
        if preds is None:
            preds = np.empty(n_preds, dtype=np.float64)
        elif len(preds.shape) != 1 or len(preds) != n_preds:
            raise ValueError("Wrong length of pre-allocated predict array")
        out_num_preds = ctypes.c_int64(0)

        ptr_indptr, type_ptr_indptr, _ = _c_int_array(csr.indptr)
        ptr_data, type_ptr_data, _ = _c_float_array(csr.data)

        csr_indices = np.ascontiguousarray(csr.indices, dtype=np.int32)

        _safe_call(
            _LIB.FLC_BoosterPredictForCSR(
                self._handle,
                ptr_indptr,
                ctypes.c_int(type_ptr_indptr),
                csr_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ptr_data,
                ctypes.c_int(type_ptr_data),
                ctypes.c_int64(len(csr.indptr)),
                ctypes.c_int64(len(csr.data)),
                ctypes.c_int64(csr.shape[1]),
                ctypes.c_int(predict_type),
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                _c_str(self.pred_parameter),
                ctypes.byref(out_num_preds),
                preds.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        )
        if n_preds != out_num_preds.value:
            raise ValueError("Wrong length for predict results")
        return preds, nrow

    def __inner_predict_csr_sparse(
        self,
        csr: "scipy.sparse.csr_matrix",
        start_iteration: int,
        num_iteration: int,
        predict_type: int,
    ) -> Tuple[_FALCATA_PredictSparseReturnType, int]:
        ptr_indptr, type_ptr_indptr, __ = _c_int_array(csr.indptr)
        ptr_data, type_ptr_data, _ = _c_float_array(csr.data)
        csr_indices = np.ascontiguousarray(csr.indices, dtype=np.int32)
        matrix_type = _C_API_MATRIX_TYPE_CSR
        out_ptr_indptr: _ctypes_int_ptr
        if type_ptr_indptr == _C_API_DTYPE_INT32:
            out_ptr_indptr = ctypes.POINTER(ctypes.c_int32)()
        else:
            out_ptr_indptr = ctypes.POINTER(ctypes.c_int64)()
        out_ptr_indices = ctypes.POINTER(ctypes.c_int32)()
        out_ptr_data: _ctypes_float_ptr
        if type_ptr_data == _C_API_DTYPE_FLOAT32:
            out_ptr_data = ctypes.POINTER(ctypes.c_float)()
        else:
            out_ptr_data = ctypes.POINTER(ctypes.c_double)()
        out_shape = np.empty(2, dtype=np.int64)
        _safe_call(
            _LIB.FLC_BoosterPredictSparseOutput(
                self._handle,
                ptr_indptr,
                ctypes.c_int(type_ptr_indptr),
                csr_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ptr_data,
                ctypes.c_int(type_ptr_data),
                ctypes.c_int64(len(csr.indptr)),
                ctypes.c_int64(len(csr.data)),
                ctypes.c_int64(csr.shape[1]),
                ctypes.c_int(predict_type),
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                _c_str(self.pred_parameter),
                ctypes.c_int(matrix_type),
                out_shape.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                ctypes.byref(out_ptr_indptr),
                ctypes.byref(out_ptr_indices),
                ctypes.byref(out_ptr_data),
            )
        )
        matrices = self.__create_sparse_native(
            cs=csr,
            out_shape=out_shape,
            out_ptr_indptr=out_ptr_indptr,
            out_ptr_indices=out_ptr_indices,
            out_ptr_data=out_ptr_data,
            indptr_type=type_ptr_indptr,
            data_type=type_ptr_data,
            is_csr=True,
        )
        nrow = len(csr.indptr) - 1
        return matrices, nrow

    def __pred_for_csr(
        self,
        csr: "scipy.sparse.csr_matrix",
        start_iteration: int,
        num_iteration: int,
        predict_type: int,
    ) -> Tuple[_FALCATA_PredictSparseReturnType, int]:
        """Predict for a CSR data."""
        if csr.shape[1] > _MAX_INT32:
            raise ValueError(f"CSR prediction cannot use more than {_MAX_INT32} columns")
        if csr.shape[0] == 0 and predict_type == _C_API_PREDICT_CONTRIB:
            import scipy.sparse  # noqa: PLC0415

            width = (
                self.__get_num_preds(
                    start_iteration=start_iteration, num_iteration=num_iteration, nrow=1, predict_type=predict_type
                )
                // self.num_class
            )
            matrices = [scipy.sparse.csr_matrix((0, width), dtype=np.float64) for _ in range(self.num_class)]
            return (matrices[0] if self.num_class == 1 else matrices), 0
        if predict_type == _C_API_PREDICT_CONTRIB:
            return self.__inner_predict_csr_sparse(
                csr=csr,
                start_iteration=start_iteration,
                num_iteration=num_iteration,
                predict_type=predict_type,
            )
        nrow = len(csr.indptr) - 1
        if nrow > _MAX_INT32:
            sections = [0] + list(np.arange(_MAX_INT32, nrow, _MAX_INT32)) + [nrow]
            # __get_num_preds() cannot work with nrow > MAX_INT32, so calculate overall number of predictions piecemeal
            n_preds = [
                self.__get_num_preds(
                    start_iteration=start_iteration,
                    num_iteration=num_iteration,
                    nrow=int(i),
                    predict_type=predict_type,
                )
                for i in np.diff(sections)
            ]
            n_preds_sections = np.array([0] + n_preds, dtype=np.intp).cumsum()
            preds = np.empty(sum(n_preds), dtype=np.float64)
            for (start_idx, end_idx), (start_idx_pred, end_idx_pred) in zip(
                zip(sections, sections[1:], strict=True),
                zip(n_preds_sections, n_preds_sections[1:], strict=True),
                strict=True,
            ):
                # avoid memory consumption by arrays concatenation operations
                self.__inner_predict_csr(
                    csr=csr[start_idx:end_idx],
                    start_iteration=start_iteration,
                    num_iteration=num_iteration,
                    predict_type=predict_type,
                    preds=preds[start_idx_pred:end_idx_pred],
                )
            return preds, nrow
        else:
            return self.__inner_predict_csr(
                csr=csr,
                start_iteration=start_iteration,
                num_iteration=num_iteration,
                predict_type=predict_type,
                preds=None,
            )

    def __inner_predict_sparse_csc(
        self,
        csc: "scipy.sparse.csc_matrix",
        start_iteration: int,
        num_iteration: int,
        predict_type: int,
    ) -> Tuple[_FALCATA_PredictSparseReturnType, int]:
        ptr_indptr, type_ptr_indptr, __ = _c_int_array(csc.indptr)
        ptr_data, type_ptr_data, _ = _c_float_array(csc.data)
        csc_indices = np.ascontiguousarray(csc.indices, dtype=np.int32)
        matrix_type = _C_API_MATRIX_TYPE_CSC
        out_ptr_indptr: _ctypes_int_ptr
        if type_ptr_indptr == _C_API_DTYPE_INT32:
            out_ptr_indptr = ctypes.POINTER(ctypes.c_int32)()
        else:
            out_ptr_indptr = ctypes.POINTER(ctypes.c_int64)()
        out_ptr_indices = ctypes.POINTER(ctypes.c_int32)()
        out_ptr_data: _ctypes_float_ptr
        if type_ptr_data == _C_API_DTYPE_FLOAT32:
            out_ptr_data = ctypes.POINTER(ctypes.c_float)()
        else:
            out_ptr_data = ctypes.POINTER(ctypes.c_double)()
        out_shape = np.empty(2, dtype=np.int64)
        _safe_call(
            _LIB.FLC_BoosterPredictSparseOutput(
                self._handle,
                ptr_indptr,
                ctypes.c_int(type_ptr_indptr),
                csc_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ptr_data,
                ctypes.c_int(type_ptr_data),
                ctypes.c_int64(len(csc.indptr)),
                ctypes.c_int64(len(csc.data)),
                ctypes.c_int64(csc.shape[0]),
                ctypes.c_int(predict_type),
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                _c_str(self.pred_parameter),
                ctypes.c_int(matrix_type),
                out_shape.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                ctypes.byref(out_ptr_indptr),
                ctypes.byref(out_ptr_indices),
                ctypes.byref(out_ptr_data),
            )
        )
        matrices = self.__create_sparse_native(
            cs=csc,
            out_shape=out_shape,
            out_ptr_indptr=out_ptr_indptr,
            out_ptr_indices=out_ptr_indices,
            out_ptr_data=out_ptr_data,
            indptr_type=type_ptr_indptr,
            data_type=type_ptr_data,
            is_csr=False,
        )
        nrow = csc.shape[0]
        return matrices, nrow

    def __pred_for_csc(
        self,
        csc: "scipy.sparse.csc_matrix",
        start_iteration: int,
        num_iteration: int,
        predict_type: int,
    ) -> Tuple[_FALCATA_PredictSparseReturnType, int]:
        """Predict for a CSC data."""
        nrow = csc.shape[0]
        if nrow > _MAX_INT32:
            return self.__pred_for_csr(
                csr=csc.tocsr(),
                start_iteration=start_iteration,
                num_iteration=num_iteration,
                predict_type=predict_type,
            )
        if predict_type == _C_API_PREDICT_CONTRIB:
            return self.__inner_predict_sparse_csc(
                csc=csc,
                start_iteration=start_iteration,
                num_iteration=num_iteration,
                predict_type=predict_type,
            )
        n_preds = self.__get_num_preds(
            start_iteration=start_iteration,
            num_iteration=num_iteration,
            nrow=nrow,
            predict_type=predict_type,
        )
        preds = np.empty(n_preds, dtype=np.float64)
        out_num_preds = ctypes.c_int64(0)

        ptr_indptr, type_ptr_indptr, __ = _c_int_array(csc.indptr)
        ptr_data, type_ptr_data, _ = _c_float_array(csc.data)

        csc_indices = np.ascontiguousarray(csc.indices, dtype=np.int32)

        _safe_call(
            _LIB.FLC_BoosterPredictForCSC(
                self._handle,
                ptr_indptr,
                ctypes.c_int(type_ptr_indptr),
                csc_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ptr_data,
                ctypes.c_int(type_ptr_data),
                ctypes.c_int64(len(csc.indptr)),
                ctypes.c_int64(len(csc.data)),
                ctypes.c_int64(csc.shape[0]),
                ctypes.c_int(predict_type),
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                _c_str(self.pred_parameter),
                ctypes.byref(out_num_preds),
                preds.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        )
        if n_preds != out_num_preds.value:
            raise ValueError("Wrong length for predict results")
        return preds, nrow

    def __pred_for_arrow(
        self,
        data: _ArrowCStreamLike,
        start_iteration: int,
        num_iteration: int,
        predict_type: int,
    ) -> Tuple[np.ndarray, int]:
        """Predict for an Arrow-compatible table/DataFrame."""
        shape = _arrow_dataframe_shape(data)
        assert shape is not None
        nrow = shape[0]
        # Prepare prediction output array
        n_preds = self.__get_num_preds(
            start_iteration=start_iteration,
            num_iteration=num_iteration,
            nrow=nrow,
            predict_type=predict_type,
        )
        preds = np.empty(n_preds, dtype=np.float64)
        out_num_preds = ctypes.c_int64(0)

        # Export Arrow table/DataFrame via Arrow PyCapsule Interface and run prediction
        pycapsule = _export_arrow_c_stream(data)
        _safe_call(
            _LIB.FLC_BoosterPredictForArrowStream(
                self._handle,
                _extract_arrow_stream_capsule_pointer(pycapsule),
                ctypes.c_int(predict_type),
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                _c_str(self.pred_parameter),
                ctypes.byref(out_num_preds),
                preds.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        )
        if n_preds != out_num_preds.value:
            raise ValueError("Wrong length for predict results")
        return preds, nrow

    def __pred_for_columns(
        self,
        table: _PandasColumnTable,
        start_iteration: int,
        num_iteration: int,
        predict_type: int,
    ) -> Tuple[np.ndarray, int]:
        """Predict directly from per-column typed host buffers."""
        nrow = table.nrow
        if predict_type in (_C_API_PREDICT_NORMAL, _C_API_PREDICT_RAW_SCORE) and nrow <= _MAX_INT32:
            n_preds = nrow * self.num_class
        else:
            n_preds = self.__get_num_preds(
                start_iteration=start_iteration,
                num_iteration=num_iteration,
                nrow=nrow,
                predict_type=predict_type,
            )
        preds = np.empty(n_preds, dtype=np.float64)
        out_num_preds = ctypes.c_int64(0)
        param_bytes = self.pred_parameter.encode("utf-8") if self.pred_parameter else _EMPTY_BYTES
        na_ptr = table.na_mask_ptrs.ctypes.data if table.na_mask_ptrs is not None else 0
        flags_ptr = table.flags.ctypes.data if table.flags is not None else 0
        _safe_call(
            _FLC_PREDICT_COLUMNS(
                self._handle,
                nrow,
                table.ncol,
                table.data_ptrs.ctypes.data,
                na_ptr,
                table.dtypes.ctypes.data,
                table.strides.ctypes.data,
                flags_ptr,
                predict_type,
                start_iteration,
                num_iteration,
                param_bytes,
                ctypes.byref(out_num_preds),
                preds.ctypes.data,
            )
        )
        if n_preds != out_num_preds.value:
            raise ValueError("Wrong length for predict results")
        return preds, nrow

    def current_iteration(self) -> int:
        """Get the index of the current iteration.

        Returns
        -------
        cur_iter : int
            The index of the current iteration.
        """
        out_cur_iter = ctypes.c_int(0)
        _safe_call(
            _LIB.FLC_BoosterGetCurrentIteration(
                self._handle,
                ctypes.byref(out_cur_iter),
            )
        )
        return out_cur_iter.value

    @property
    def is_average_output(self) -> bool:
        """Return True if this predictor averages its trees' outputs across iterations (random forest)."""
        out_avg = ctypes.c_int(0)
        _safe_call(_LIB.FLC_BoosterGetAverageOutput(self._handle, ctypes.byref(out_avg)))
        return out_avg.value != 0

    def _normalize_init_score(self, init_score: np.ndarray) -> None:
        """Normalize raw scores in place for continuation into a summing booster."""
        if init_score.size > 0 and self._handle is not None:
            _safe_call(
                _LIB.FLC_BoosterNormalizeInitScore(
                    self._handle,
                    init_score.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ctypes.c_int64(init_score.size),
                )
            )

    @property
    def has_cat_ctr_pool(self) -> bool:
        """Return True if this predictor has an embedded CatBoost CTR pool."""
        out_has = ctypes.c_int(0)
        _safe_call(_LIB.FLC_BoosterHasCatCTRPool(self._handle, ctypes.byref(out_has), None, None))
        return out_has.value != 0

    @property
    def has_feature_pool(self) -> bool:
        """Return True if this predictor has an embedded FeaturePool."""
        out_has = ctypes.c_int(0)
        _safe_call(_LIB.FLC_BoosterHasFeaturePool(self._handle, ctypes.byref(out_has), None, None))
        return out_has.value != 0

    @property
    def has_oblique_pool(self) -> bool:
        """Return True if this predictor has an embedded oblique projection pool."""
        out_has = ctypes.c_int(0)
        _safe_call(_LIB.FLC_BoosterHasObliquePool(self._handle, ctypes.byref(out_has), None, None))
        return out_has.value != 0


class Dataset:
    """
    Dataset in Falcata.

    Falcata does not train on raw data.
    It discretizes continuous features into histogram bins, tries to combine categorical features,
    and automatically handles missing and infinite values.

    This class handles that preprocessing, and holds that alternative representation of the input data.
    """

    def __init__(
        self,
        data: _FALCATA_TrainDataType,
        label: Optional[_FALCATA_LabelType] = None,
        reference: Optional["Dataset"] = None,
        weight: Optional[_FALCATA_WeightType] = None,
        group: Optional[_FALCATA_GroupType] = None,
        init_score: Optional[_FALCATA_InitScoreType] = None,
        feature_name: _FALCATA_FeatureNameConfiguration = "auto",
        categorical_feature: _FALCATA_CategoricalFeatureConfiguration = "auto",
        params: Optional[Dict[str, Any]] = None,
        free_raw_data: bool = True,
        position: Optional[_FALCATA_PositionType] = None,
        label_upper_bound: Optional[_FALCATA_LabelType] = None,
        era: Optional[_FALCATA_PositionType] = None,
        constraint_group: Optional[_FALCATA_PositionType] = None,
        offset: Optional[_FALCATA_InitScoreType] = None,
        exposure: Optional[_FALCATA_InitScoreType] = None,
        layer: Optional[str] = None,
    ):
        """Initialize Dataset.

        Parameters
        ----------
        data : str, pathlib.Path, numpy array, pandas DataFrame, scipy.sparse, AnnData, Sequence, list of Sequence, list of numpy array, pyarrow Table or polars DataFrame
            Data source of Dataset.
            If str or pathlib.Path, it represents the path to a text file (CSV, TSV, or LibSVM) or a Falcata Dataset binary file.
            For sparse inputs (``scipy.sparse`` CSR/CSC matrices and arrays, or sparse ``AnnData``), binning runs
            directly on the sparse representation without densifying. Both stored zeros and absent entries represent
            numeric zero (``0.0``), never missing values (unlike XGBoost, which treats absent entries as missing);
            pass ``params={"zero_as_missing": True}`` only if zeros should explicitly be treated as missing.
        label : list, numpy 1-D array, pandas Series / one-column DataFrame, pyarrow ChunkedArray, polars Series or None, optional (default=None)
            Label of the data.
        reference : Dataset or None, optional (default=None)
            If this is Dataset for validation, training data should be used as reference.
        weight : list, numpy 1-D array, pandas Series, pyarrow ChunkedArray, polars Series or None, optional (default=None)
            Weight for each instance. Weights should be non-negative.
        group : list, numpy 1-D array, pandas Series, pyarrow ChunkedArray, polars Series or None, optional (default=None)
            Group/query data.
            Only used in the learning-to-rank task.
            sum(group) = n_samples.
            For example, if you have a 100-document dataset with ``group = [10, 20, 40, 10, 10, 10]``, that means that you have 6 groups,
            where the first 10 records are in the first group, records 11-30 are in the second group, records 31-70 are in the third group, etc.
        init_score : list, list of lists (for multi-class task), numpy array, pandas Series, pandas DataFrame (for multi-class task), pyarrow ChunkedArray, pyarrow Table (for multi-class task), polars Series, polars DataFrame (for multi-class task) or None, optional (default=None)
            Init score for Dataset.
        feature_name : list of str, or 'auto', optional (default="auto")
            Feature names.
            If 'auto' and data is pandas DataFrame, pyarrow Table, or polars DataFrame, data columns names are used.
        categorical_feature : list of str or int, or 'auto', optional (default="auto")
            Categorical features.
            If list of int, interpreted as indices.
            If list of str, interpreted as feature names (need to specify ``feature_name`` as well).
            If 'auto' and data is pandas DataFrame, pandas unordered categorical columns are used.
            All values in categorical features will be cast to int32 and thus should be less than int32 max value (2147483647).
            Large values could be memory consuming. Consider using consecutive integers starting from zero.
            All negative values in categorical features will be treated as missing values.
            The output cannot be monotonically constrained with respect to a categorical feature.
            Floating point numbers in categorical features will be rounded towards 0.
        params : dict or None, optional (default=None)
            Other parameters for Dataset.
        free_raw_data : bool, optional (default=True)
            If True, raw data is freed after constructing inner Dataset.
        position : numpy 1-D array, pandas Series or None, optional (default=None)
            Position of items used in unbiased learning-to-rank task.
        label_upper_bound : list, numpy 1-D array, pandas Series or None, optional (default=None)
            Optional upper label bounds for right-, left-, or interval-censored ``survival_aft`` data.
        era : list, numpy 1-D array, pandas Series or None, optional (default=None)
            Optional 1-D integer era/time-period identifiers per row used for era-aware splitting
            (``era_split_mode="mean" | "boltzmann" | "directional" | "directional_gain"``).
            Unique integer IDs are remapped in sorted ascending order to dense ``0 .. num_eras - 1``.
        constraint_group : list, numpy 1-D array, pandas Series or None, optional (default=None)
            Optional 1-D integer sensitive/protected group identifiers per row used by
            fairness-constrained boosting (``objective="fairgbm"``) and fairness disparity metrics.
            Unique integer IDs are remapped in sorted ascending order to dense zero-based indices.
        """
        self._handle: Optional[_DatasetHandle] = None
        self.data = data
        self._label: Optional[_FALCATA_LabelType] = label
        self._raw_label: Optional[_FALCATA_LabelType] = label
        self.reference = reference
        self.weight = weight
        self.group = group
        self.position = position
        self.label_upper_bound = label_upper_bound
        self._label_upper_bound_cleared = False
        self.era = era
        self._weight_cleared = False
        self._era_cleared = False
        self.constraint_group = constraint_group
        self._constraint_group_cleared = False
        if sum(x is not None for x in (init_score, offset, exposure)) > 1:
            raise ValueError("Specify at most one of init_score, offset, or exposure.")
        self.layer = layer
        self.init_score = init_score
        self.offset = offset
        self.exposure = exposure
        self.feature_name: _FALCATA_FeatureNameConfiguration = feature_name
        self.categorical_feature: _FALCATA_CategoricalFeatureConfiguration = categorical_feature
        self.params = deepcopy(params)
        self.free_raw_data = free_raw_data
        self.used_indices: Optional[List[int]] = None
        self._need_slice = True
        self._predictor: Optional[_InnerPredictor] = None
        self.pandas_categorical: Optional[List[List]] = None
        self._params_back_up: Optional[Dict[str, Any]] = None
        self.version = 0
        self._label_matrix_cache: Optional[Tuple[int, int, Optional[np.ndarray]]] = None
        self._file_label_index: Optional[int] = None
        self._start_row = 0  # Used when pushing rows one by one.
        # By default, Falcata assigns features names like Column_0, Column_1, etc.
        # These may be overridden during construction if that raw training data is in a format
        # that includes feature names (like a pandas DataFrame) or if the 'feature_name' keyword argument
        # is explicitly set.
        #
        # This is here mostly for scikit-learn's benefit, as it tracks whether input data had feature names.
        self._has_non_default_feature_names: bool = False

    def __del__(self) -> None:
        try:
            self._free_handle()
        except AttributeError:
            pass

    def __setstate__(self, state: Dict[str, Any]) -> None:
        """Accept unconstructed datasets pickled with a public label field."""
        if "label" in state:
            state["_label"] = state.pop("label")
        if "_raw_label" not in state:
            Dataset.__init__(self, data=state["data"], label=state.get("_label"))
        state.setdefault("_file_label_index", None)
        self.__dict__.update(state)

    @property
    def label(self) -> Optional[_FALCATA_LabelType]:
        """The input before construction, then a detached copy of the native first target on demand."""
        if self._label is None:
            if self._handle is not None:
                self._label = self.get_field("label")
            elif isinstance(self._raw_label, np.ndarray):
                # Between freeing the handle and rebuilding, expose the same first target as get_field("label").
                raw = self._raw_label
                first = raw[:, 0] if raw.ndim == 2 else raw
                self._label = np.nan_to_num(first, posinf=1e38, neginf=-1e38)
        return self._label

    @label.setter
    def label(self, value: Optional[_FALCATA_LabelType]) -> None:
        self._label = value

    def _create_sample_indices(self, *, total_nrow: int) -> np.ndarray:
        """Get an array of randomly chosen indices from this ``Dataset``.

        Indices are sampled without replacement.

        Parameters
        ----------
        total_nrow : int
            Total number of rows to sample from.
            If this value is greater than the value of parameter ``bin_construct_sample_cnt``, only ``bin_construct_sample_cnt`` indices will be used.
            If Dataset has multiple input data, this should be the sum of rows of every file.

        Returns
        -------
        indices : numpy array
            Indices for sampled data.
        """
        param_str = _param_dict_to_str(self.get_params())
        sample_cnt = _get_sample_count(total_nrow, param_str)
        indices = np.empty(sample_cnt, dtype=np.int32)
        ptr_data, _, _ = _c_int_array(indices)
        actual_sample_cnt = ctypes.c_int32(0)

        _safe_call(
            _LIB.FLC_SampleIndices(
                ctypes.c_int32(total_nrow),
                _c_str(param_str),
                ptr_data,
                ctypes.byref(actual_sample_cnt),
            )
        )
        assert sample_cnt == actual_sample_cnt.value
        return indices

    def _init_from_ref_dataset(
        self,
        total_nrow: int,
        ref_dataset: _DatasetHandle,
    ) -> "Dataset":
        """Create dataset from a reference dataset.

        Parameters
        ----------
        total_nrow : int
            Number of rows expected to add to dataset.
        ref_dataset : object
            Handle of reference dataset to extract metadata from.

        Returns
        -------
        self : Dataset
            Constructed Dataset object.
        """
        self._handle = ctypes.c_void_p()
        param_str = _param_dict_to_str(self.params)
        _safe_call(
            _LIB.FLC_DatasetCreateByReferenceEx(
                ref_dataset,
                ctypes.c_int64(total_nrow),
                _c_str(param_str),
                ctypes.byref(self._handle),
            )
        )
        return self

    def _init_from_sample(
        self,
        sample_data: List[np.ndarray],
        sample_indices: List[np.ndarray],
        sample_cnt: int,
        total_nrow: int,
    ) -> "Dataset":
        """Create Dataset from sampled data structures.

        Parameters
        ----------
        sample_data : list of numpy array
            Sample data for each column.
        sample_indices : list of numpy array
            Sample data row index for each column.
        sample_cnt : int
            Number of samples.
        total_nrow : int
            Total number of rows for all input files.

        Returns
        -------
        self : Dataset
            Constructed Dataset object.
        """
        ncol = len(sample_indices)
        assert len(sample_data) == ncol, "#sample data column != #column indices"

        for i in range(ncol):
            if sample_data[i].dtype != np.double:
                raise ValueError(f"sample_data[{i}] type {sample_data[i].dtype} is not double")
            if sample_indices[i].dtype != np.int32:
                raise ValueError(f"sample_indices[{i}] type {sample_indices[i].dtype} is not int32")

        # c type: double**
        # each double* element points to start of each column of sample data.
        sample_col_ptr: _ctypes_float_array = (ctypes.POINTER(ctypes.c_double) * ncol)()
        # c type int**
        # each int* points to start of indices for each column
        indices_col_ptr: _ctypes_int_array = (ctypes.POINTER(ctypes.c_int32) * ncol)()
        for i in range(ncol):
            sample_col_ptr[i] = _c_float_array(sample_data[i])[0]
            indices_col_ptr[i] = _c_int_array(sample_indices[i])[0]

        num_per_col = np.array([len(d) for d in sample_indices], dtype=np.int32)
        num_per_col_ptr, _, _ = _c_int_array(num_per_col)

        self._handle = ctypes.c_void_p()
        params_str = _param_dict_to_str(self.params)
        _safe_call(
            _LIB.FLC_DatasetCreateFromSampledColumn(
                ctypes.cast(sample_col_ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_double))),
                ctypes.cast(indices_col_ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_int32))),
                ctypes.c_int32(ncol),
                num_per_col_ptr,
                ctypes.c_int32(sample_cnt),
                ctypes.c_int32(total_nrow),
                ctypes.c_int64(total_nrow),
                _c_str(params_str),
                ctypes.byref(self._handle),
            )
        )
        return self

    def _push_rows(self, data: np.ndarray) -> "Dataset":
        """Add rows to Dataset.

        Parameters
        ----------
        data : numpy 1-D array
            New data to add to the Dataset.

        Returns
        -------
        self : Dataset
            Dataset object.
        """
        nrow, ncol = data.shape
        data, _ = _np2d_to_np1d(np.ascontiguousarray(data))
        data_ptr, data_type, _ = _c_float_array(data)

        _safe_call(
            _LIB.FLC_DatasetPushRows(
                self._handle,
                data_ptr,
                data_type,
                ctypes.c_int32(nrow),
                ctypes.c_int32(ncol),
                ctypes.c_int32(self._start_row),
            )
        )
        self._start_row += nrow
        return self

    def get_params(self) -> Dict[str, Any]:
        """Get the used parameters in the Dataset.

        Returns
        -------
        params : dict
            The used parameters in this Dataset object.
        """
        if self.params is not None:
            # no min_data, nthreads and verbose in this function
            dataset_params = _ConfigAliases.get(
                "bin_construct_sample_cnt",
                "categorical_feature",
                "data_random_seed",
                "enable_bundle",
                "feature_pre_filter",
                "forcedbins_filename",
                "group_column",
                "header",
                "ignore_column",
                "is_enable_sparse",
                "label_column",
                "linear_tree",
                "max_bin",
                "max_bin_by_feature",
                "max_cat_bins",
                "min_data_in_bin",
                "pre_partition",
                "precise_float_parser",
                "split_axis",
                "tail_bin_fraction",
                "two_round",
                "use_missing",
                "weight_column",
                "zero_as_missing",
            )
            return {k: v for k, v in self.params.items() if k in dataset_params}
        else:
            return {}

    def _free_handle(self) -> "Dataset":
        if self._handle is not None:
            _safe_call(_LIB.FLC_DatasetFree(self._handle))
            self._handle = None
        self._need_slice = True
        if self.used_indices is not None:
            self.data = None
        return self

    def free_device_data(self) -> "Dataset":
        """Release this dataset's GPU columns, keeping it fully usable.

        They upload again on the next device use, so this is a memory
        hint, not a teardown. A no-op on CPU datasets.

        The case it exists for: a large dataset that is loaded only to be
        subset. The child owns its own columns once built, so the parent's
        can go back to the card immediately instead of sitting there for
        the whole run.

        Do not call this while a Booster is training on the dataset. The
        CUDA tree learner caches a raw pointer to the columns, and the
        next device use builds a *new* set rather than refilling the old
        one, so an in-flight booster would be left pointing at freed
        memory. Release between fits, or on a dataset nothing is training
        on -- such as a parent you have finished subsetting.

        Returns
        -------
        self : Dataset
            Dataset with its device columns released.
        """
        if self._handle is not None:
            _safe_call(_LIB.FLC_DatasetFreeDeviceData(self._handle))
        return self

    def _set_init_score_by_predictor(
        self,
        predictor: Optional[_InnerPredictor],
        data: Union[_FALCATA_TrainDataType, _PandasColumnTable],
        used_indices: Optional[Union[List[int], np.ndarray]],
    ) -> "Dataset":
        data_has_header = False
        if isinstance(data, (str, Path)) and self.params is not None:
            # check data has header or not
            data_has_header = any(self.params.get(alias, False) for alias in _ConfigAliases.get("header"))
        num_data = self.num_data()
        if predictor is not None:
            init_score: Union[np.ndarray, "scipy.sparse.spmatrix"] = predictor.predict(
                data=data,
                raw_score=True,
                data_has_header=data_has_header,
            )
            init_score = np.ascontiguousarray(init_score.ravel(), dtype=np.float64)
            if init_score.size > 0 and isinstance(predictor, _InnerPredictor):
                predictor._normalize_init_score(init_score)
            if used_indices is not None:
                assert not self._need_slice
                if isinstance(data, (str, Path)):
                    assert num_data == len(used_indices)
                    init_score = init_score.reshape(-1, predictor.num_class)[used_indices].ravel()
            if predictor.num_class > 1:
                # Native init scores are class-major; predictor output is row-major.
                init_score = (
                    np.asarray(init_score, dtype=np.float64).reshape(num_data, predictor.num_class).ravel(order="F")
                )
        elif self.init_score is not None:
            init_score = np.full_like(self.init_score, fill_value=0.0, dtype=np.float64)
        else:
            return self
        self.set_init_score(init_score)
        return self

    def _lazy_init(
        self,
        data: Optional[_FALCATA_TrainDataType],
        label: Optional[_FALCATA_LabelType],
        reference: Optional["Dataset"],
        weight: Optional[_FALCATA_WeightType],
        group: Optional[_FALCATA_GroupType],
        init_score: Optional[_FALCATA_InitScoreType],
        predictor: Optional[_InnerPredictor],
        feature_name: _FALCATA_FeatureNameConfiguration,
        categorical_feature: _FALCATA_CategoricalFeatureConfiguration,
        params: Optional[Dict[str, Any]],
        position: Optional[_FALCATA_PositionType],
        label_upper_bound: Optional[_FALCATA_LabelType] = None,
        era: Optional[_FALCATA_PositionType] = None,
        constraint_group: Optional[_FALCATA_PositionType] = None,
    ) -> "Dataset":
        if data is None:
            self._handle = None
            return self
        if reference is not None:
            self.pandas_categorical = reference.pandas_categorical
            categorical_feature = reference.categorical_feature
        data_obj: Union[_FALCATA_TrainDataType, _PandasColumnTable]
        if _is_anndata(data):
            ad_mat, ad_var_names = _extract_anndata_matrix(data, layer=self.layer)
            data_obj = ad_mat
            if feature_name == "auto" and ad_var_names is not None:
                feature_name = ad_var_names
        elif isinstance(data, pd_DataFrame):
            if _should_use_pandas_columnar(data, params=params):
                data_obj, feature_name, categorical_feature, self.pandas_categorical = _columns_from_pandas(
                    data=data,
                    feature_name=feature_name,
                    categorical_feature=categorical_feature,
                    pandas_categorical=self.pandas_categorical,
                )
            else:
                data_obj, feature_name, categorical_feature, self.pandas_categorical = _data_from_pandas(
                    data=data,
                    feature_name=feature_name,
                    categorical_feature=categorical_feature,
                    pandas_categorical=self.pandas_categorical,
                )
        else:
            data_obj = data
        if feature_name == "auto" and not isinstance(data_obj, _PandasColumnTable) and _is_arrow_dataframe(data_obj):
            col_names = _arrow_dataframe_column_names(data_obj)
            if col_names is not None:
                feature_name = col_names

        # 'feature_name == "auto"' after the block above means no feature names were provided
        # by either the data type (DataFrame/pyarrow) or the user's 'feature_name' argument.
        # Falcata will assign auto-generated names like Column_0, Column_1, etc.
        self._has_non_default_feature_names = feature_name != "auto"

        # process for args
        params = {} if params is None else params
        args_names = inspect.signature(self.__class__._lazy_init).parameters.keys()
        for key in params.keys():
            if key in args_names:
                _log_warning(
                    f"{key} keyword has been found in `params` and will be ignored.\n"
                    f"Please use {key} argument of the Dataset constructor to pass this parameter."
                )
        # get categorical features
        if isinstance(categorical_feature, list):
            categorical_indices = set()
            feature_dict = {}
            if isinstance(feature_name, list):
                feature_dict = {name: i for i, name in enumerate(feature_name)}
            for name in categorical_feature:
                if isinstance(name, str) and name in feature_dict:
                    categorical_indices.add(feature_dict[name])
                elif isinstance(name, int):
                    categorical_indices.add(name)
                else:
                    raise TypeError(f"Wrong type({type(name).__name__}) or unknown name({name}) in categorical_feature")
            if categorical_indices:
                for cat_alias in _ConfigAliases.get("categorical_feature"):
                    if cat_alias in params:
                        # If the params[cat_alias] is equal to categorical_indices, do not report the warning.
                        if not (isinstance(params[cat_alias], list) and set(params[cat_alias]) == categorical_indices):
                            _log_warning(f"{cat_alias} in param dict is overridden.")
                        params.pop(cat_alias, None)
                params["categorical_column"] = sorted(categorical_indices)

        _validate_params_if_strict(params)
        params_str = _param_dict_to_str(params)
        self.params = params
        file_index = self._file_label_index
        # process for reference dataset
        ref_dataset = None
        if isinstance(reference, Dataset):
            ref_dataset = reference.construct()._handle
        elif reference is not None:
            raise TypeError("Reference dataset should be None or dataset instance")
        # start construct data
        if isinstance(data_obj, np.ndarray):
            self.__init_from_np2d(mat=data_obj, params_str=params_str, ref_dataset=ref_dataset)
        elif isinstance(data_obj, _PandasColumnTable):
            self.__init_from_column_arrays(table=data_obj, params_str=params_str, ref_dataset=ref_dataset)
        elif isinstance(data_obj, (str, Path)):
            self._handle = ctypes.c_void_p()
            _safe_call(
                _LIB.FLC_DatasetCreateFromFile(
                    _c_str(str(data_obj)),
                    _c_str(params_str),
                    ref_dataset,
                    ctypes.byref(self._handle),
                )
            )
            if label is None or file_index is not None:
                idx = self.get_field("_label_index")
                assert idx is not None
                actual_index = int(idx[0])
                # A binary cache selects no text column. Keep the original position across cache loads.
                if file_index is None:
                    file_index = actual_index
                elif actual_index >= 0 and actual_index != file_index:
                    raise _LabelColumnChanged("Cannot change label_column on rebuild. Create a new Dataset instead.")
        elif _is_scipy_csr(data_obj):
            self.__init_from_csr(csr=_canonical_sparse(data_obj), params_str=params_str, ref_dataset=ref_dataset)
        elif _is_scipy_csc(data_obj):
            self.__init_from_csc(csc=_canonical_sparse(data_obj), params_str=params_str, ref_dataset=ref_dataset)
        elif hasattr(data_obj, "__cuda_array_interface__"):
            self.__init_from_cuda_array_interface(data=data_obj, params_str=params_str, ref_dataset=ref_dataset)
        elif _is_arrow_dataframe(data_obj):
            self.__init_from_arrow(data=data_obj, params_str=params_str, ref_dataset=ref_dataset)
        elif isinstance(data_obj, list) and len(data_obj) > 0:
            if _is_list_of_cuda_arrays(data_obj):
                self.__init_from_list_cuda_arrays(mats=data_obj, params_str=params_str, ref_dataset=ref_dataset)
            elif _is_list_of_numpy_arrays(data_obj):
                self.__init_from_list_np2d(mats=data_obj, params_str=params_str, ref_dataset=ref_dataset)
            elif _is_list_of_sequences(data_obj):
                self.__init_from_seqs(seqs=data_obj, ref_dataset=ref_dataset)
            else:
                raise TypeError("Data list can only be of ndarray, CUDA array or Sequence")
        elif isinstance(data_obj, Sequence):
            self.__init_from_seqs(seqs=[data_obj], ref_dataset=ref_dataset)
        else:
            try:
                import scipy.sparse  # noqa: PLC0415
            except ImportError as err:
                raise TypeError(
                    f"Cannot initialize Dataset from {type(data_obj).__name__} (scipy is not installed for sparse conversion)"
                ) from err
            try:
                csr = scipy.sparse.csr_matrix(data_obj)
                self.__init_from_csr(csr=csr, params_str=params_str, ref_dataset=ref_dataset)
            except BaseException as err:
                raise TypeError(f"Cannot initialize Dataset from {type(data_obj).__name__}") from err
        if label is not None:
            self.set_label(label)
        self._file_label_index = file_index
        if self._field_length("label") == 0:
            raise ValueError("Label should not be None")
        if weight is not None:
            self.set_weight(weight)
        elif self._weight_cleared:
            self.set_field("weight", None)
        if group is not None:
            self.set_group(group)
        if position is not None:
            self.set_position(position)
        if label_upper_bound is not None:
            self.set_label_upper_bound(label_upper_bound)
        if era is not None:
            self.set_era(era)
        elif self._era_cleared:
            self.set_field("era", None)
        if constraint_group is not None:
            self.set_constraint_group(constraint_group)
        elif self._constraint_group_cleared:
            self.set_field("constraint_group", None)
        if isinstance(predictor, _InnerPredictor):
            if self._predictor is None and init_score is not None:
                _log_warning("The init_score will be overridden by the prediction of init_model.")
            self._set_init_score_by_predictor(predictor=predictor, data=data_obj, used_indices=None)
        elif self.offset is not None:
            self.set_offset(self.offset)
        elif self.exposure is not None:
            self.set_exposure(self.exposure)
        elif init_score is not None:
            self.set_init_score(init_score)
        elif predictor is not None:
            raise TypeError(f"Wrong predictor type {type(predictor).__name__}")
        # set feature names
        return self.set_feature_name(feature_name)

    @staticmethod
    def _yield_row_from_seqlist(seqs: List[Sequence], indices: Iterable[int]) -> Iterator[np.ndarray]:
        offset = 0
        seq_id = 0
        seq = seqs[seq_id]
        for row_id in indices:
            assert row_id >= offset, "sample indices are expected to be monotonic"
            while row_id >= offset + len(seq):
                offset += len(seq)
                seq_id += 1
                seq = seqs[seq_id]
            id_in_seq = row_id - offset
            row = seq[id_in_seq]
            yield row if row.flags["OWNDATA"] else row.copy()

    def __sample(self, *, seqs: List[Sequence], total_nrow: int) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Sample data from seqs.

        Mimics behavior in c_api.cpp:FLC_DatasetCreateFromMats()

        Returns
        -------
            sampled_rows, sampled_row_indices
        """
        indices = self._create_sample_indices(total_nrow=total_nrow)

        # Select sampled rows, transpose to column order.
        sampled = np.array(list(self._yield_row_from_seqlist(seqs, indices)))
        sampled_1d, _ = _np2d_to_np1d(sampled)
        sampled = sampled_1d.astype(np.float64).reshape(sampled.shape).T

        filtered = []
        filtered_idx = []
        sampled_row_range = np.arange(len(indices), dtype=np.int32)
        for col in sampled:
            col_predicate = (np.abs(col) > ZERO_THRESHOLD) | np.isnan(col)
            filtered_col = col[col_predicate]
            filtered_row_idx = sampled_row_range[col_predicate]

            filtered.append(filtered_col)
            filtered_idx.append(filtered_row_idx)

        return filtered, filtered_idx

    def __init_from_seqs(
        self,
        *,
        seqs: List[Sequence],
        ref_dataset: Optional[_DatasetHandle],
    ) -> "Dataset":
        """
        Initialize data from list of Sequence objects.

        Sequence: Generic Data Access Object
            Supports random access and access by batch if properly defined by user

        Data scheme uniformity are trusted, not checked
        """
        total_nrow = sum(len(seq) for seq in seqs)

        # create validation dataset from ref_dataset
        if ref_dataset is not None:
            self._init_from_ref_dataset(total_nrow, ref_dataset)
        else:
            param_str = _param_dict_to_str(self.get_params())
            sample_cnt = _get_sample_count(total_nrow, param_str)

            sample_data, col_indices = self.__sample(seqs=seqs, total_nrow=total_nrow)
            self._init_from_sample(sample_data, col_indices, sample_cnt, total_nrow)

        # the batches must add up to the rows the Dataset was made for: a negative batch_size pushed nothing and
        # a batch shorter than its slice left rows unpushed, and either way the Dataset was trained on rows that
        # were never filled in
        for seq in seqs:
            nrow = len(seq)
            batch_size = getattr(seq, "batch_size", None) or Sequence.batch_size
            if not isinstance(batch_size, (int, np.integer)) or batch_size <= 0:
                raise ValueError(f"Sequence.batch_size must be a positive integer, got {batch_size!r}")
            for start in range(0, nrow, batch_size):
                end = min(start + batch_size, nrow)
                batch = np.asarray(seq[start:end])
                if batch.ndim != 2 or batch.shape[0] != end - start:
                    raise ValueError(
                        f"Sequence returned a batch of shape {batch.shape} for rows [{start}, {end}): "
                        f"expected {end - start} rows"
                    )
                self._push_rows(batch)
        return self

    def __init_from_np2d(
        self,
        *,
        mat: np.ndarray,
        params_str: str,
        ref_dataset: Optional[_DatasetHandle],
    ) -> "Dataset":
        """Initialize data from a 2-D numpy matrix."""
        if len(mat.shape) != 2:
            raise ValueError("Input numpy.ndarray must be 2 dimensional")

        self._handle = ctypes.c_void_p()
        data, layout = _np2d_to_np1d(mat)
        ptr_data, type_ptr_data, _ = _c_float_array(data)
        _safe_call(
            _LIB.FLC_DatasetCreateFromMat(
                ptr_data,
                ctypes.c_int(type_ptr_data),
                ctypes.c_int32(mat.shape[0]),
                ctypes.c_int32(mat.shape[1]),
                ctypes.c_int(layout),
                _c_str(params_str),
                ref_dataset,
                ctypes.byref(self._handle),
            )
        )
        return self

    def __init_from_column_arrays(
        self,
        *,
        table: _PandasColumnTable,
        params_str: str,
        ref_dataset: Optional[_DatasetHandle],
    ) -> "Dataset":
        """Initialize data directly from per-column typed host buffers."""
        self._handle = ctypes.c_void_p()
        na_ptr = table.na_mask_ptrs.ctypes.data if table.na_mask_ptrs is not None else 0
        flags_ptr = table.flags.ctypes.data if table.flags is not None else 0
        _safe_call(
            _FLC_DATASET_CREATE_COLUMNS(
                table.nrow,
                table.ncol,
                table.data_ptrs.ctypes.data,
                na_ptr,
                table.dtypes.ctypes.data,
                table.strides.ctypes.data,
                flags_ptr,
                params_str.encode("utf-8"),
                ref_dataset,
                ctypes.byref(self._handle),
            )
        )
        return self

    @staticmethod
    def _cuda_matrix_info(data: Any) -> Tuple[int, int, int, int, int]:
        """Parse ``__cuda_array_interface__`` into ``(device_ptr, nrow, ncol, layout, c_api_dtype)``."""
        cai = data.__cuda_array_interface__
        shape = tuple(cai["shape"])
        if len(shape) != 2:
            raise ValueError("CUDA array must be 2 dimensional")
        nrow, ncol = shape
        typestr = cai["typestr"]
        dtype_map = {
            "<f4": _C_API_DTYPE_FLOAT32,
            "<f8": _C_API_DTYPE_FLOAT64,
            "|i1": _C_API_DTYPE_INT8,
            "<i2": _C_API_DTYPE_INT16,
            "|u1": _C_API_DTYPE_UINT8,
            "<u2": _C_API_DTYPE_UINT16,
            "<f2": _C_API_DTYPE_FLOAT16,
        }
        if typestr not in dtype_map:
            raise ValueError(
                f"CUDA array dtype {typestr} is not supported; "
                "use float32, float64, float16, int8, int16, uint8 or uint16"
            )
        itemsize = int(typestr[2:])
        strides = cai.get("strides")
        if strides is None or tuple(strides) == (ncol * itemsize, itemsize):
            layout = 1  # C order (row-major)
        elif tuple(strides) == (itemsize, nrow * itemsize):
            layout = 0  # Fortran order (column-major)
        else:
            raise ValueError("CUDA array must be C- or Fortran-contiguous")
        ptr = cai["data"][0]
        if not ptr:
            raise ValueError("CUDA array has no data pointer")
        return ptr, nrow, ncol, layout, dtype_map[typestr]

    def __init_from_cuda_array_interface(
        self,
        *,
        data: Any,
        params_str: str,
        ref_dataset: Optional[_DatasetHandle],
    ) -> "Dataset":
        """Initialize data from an object exposing ``__cuda_array_interface__`` (e.g. a CuPy array).

        The matrix stays in device memory: bin boundaries are found from a sampled
        copy of the rows and the data is binned on the GPU (requires a CUDA build
        and ``device_type="cuda"``). For cuDF DataFrames pass ``df.values``.
        """
        ptr, nrow, ncol, layout, dtype_code = self._cuda_matrix_info(data)
        self._handle = ctypes.c_void_p()
        _safe_call(
            _LIB.FLC_DatasetCreateFromMatDevice(
                ctypes.c_void_p(ptr),
                ctypes.c_int(dtype_code),
                ctypes.c_int32(nrow),
                ctypes.c_int32(ncol),
                ctypes.c_int(layout),
                _c_str(params_str),
                ref_dataset,
                ctypes.byref(self._handle),
            )
        )
        return self

    def __init_from_list_cuda_arrays(
        self,
        *,
        mats: List[Any],
        params_str: str,
        ref_dataset: Optional[_DatasetHandle],
    ) -> "Dataset":
        """Initialize data from a list of ``__cuda_array_interface__`` row chunks.

        The chunks are the row-wise pieces of one matrix (same columns and
        dtype; the concatenation order is the dataset row order). Bin
        boundaries are found from a sample drawn across all chunks and each
        chunk is binned on the GPU at its row offset -- byte-identical to
        building from the equal concatenated matrix. Requires a CUDA build
        and ``device_type="cuda"``.
        """
        infos = [self._cuda_matrix_info(mat) for mat in mats]
        ncol = infos[0][2]
        dtype_code = infos[0][4]
        for _, _, chunk_ncol, _, chunk_dtype in infos:
            if chunk_ncol != ncol:
                raise ValueError("Input arrays must have same number of columns")
            if chunk_dtype != dtype_code:
                raise ValueError("Input chunks must have same type")
        total_nrow = sum(info[1] for info in infos)
        builder = ctypes.c_void_p()
        _safe_call(
            _LIB.FLC_DatasetDeviceBuilderCreate(
                ctypes.c_int32(total_nrow),
                ctypes.c_int32(ncol),
                ctypes.c_int(dtype_code),
                _c_str(params_str),
                ref_dataset,
                ctypes.byref(builder),
            )
        )
        finished = False
        try:
            if ref_dataset is None:
                for ptr, nrow, _, layout, _ in infos:
                    _safe_call(
                        _LIB.FLC_DatasetDeviceBuilderSampleChunk(
                            builder,
                            ctypes.c_void_p(ptr),
                            ctypes.c_int32(nrow),
                            ctypes.c_int(layout),
                            ctypes.c_int(1),
                        )
                    )
            for ptr, nrow, _, layout, _ in infos:
                _safe_call(
                    _LIB.FLC_DatasetDeviceBuilderPushChunk(
                        builder,
                        ctypes.c_void_p(ptr),
                        ctypes.c_int32(nrow),
                        ctypes.c_int(layout),
                        ctypes.c_int(1),
                    )
                )
            self._handle = ctypes.c_void_p()
            _safe_call(_LIB.FLC_DatasetDeviceBuilderFinish(builder, ctypes.byref(self._handle)))
            finished = True
        finally:
            # Finish frees the builder on success; a failed call above leaves it alive
            if not finished:
                _safe_call(_LIB.FLC_DatasetDeviceBuilderFree(builder))
        return self

    def __init_from_list_np2d(
        self,
        *,
        mats: List[np.ndarray],
        params_str: str,
        ref_dataset: Optional[_DatasetHandle],
    ) -> "Dataset":
        """Initialize data from a list of 2-D numpy matrices."""
        ncol = mats[0].shape[1]
        nrow = np.empty((len(mats),), np.int32)
        ptr_data = (ctypes.c_void_p * len(mats))()
        layouts = (ctypes.c_int * len(mats))()

        holders = []
        type_ptr_data = -1

        for i, mat in enumerate(mats):
            if len(mat.shape) != 2:
                raise ValueError("Input numpy.ndarray must be 2 dimensional")

            if mat.shape[1] != ncol:
                raise ValueError("Input arrays must have same number of columns")

            nrow[i] = mat.shape[0]

            mat, layout = _np2d_to_np1d(mat)

            chunk_ptr_data, chunk_type_ptr_data, holder = _c_float_array(mat)
            if type_ptr_data != -1 and chunk_type_ptr_data != type_ptr_data:
                raise ValueError("Input chunks must have same type")
            ptr_data[i] = ctypes.cast(chunk_ptr_data, ctypes.c_void_p)
            layouts[i] = layout
            type_ptr_data = chunk_type_ptr_data
            holders.append(holder)

        self._handle = ctypes.c_void_p()
        _safe_call(
            _LIB.FLC_DatasetCreateFromMats(
                ctypes.c_int32(len(mats)),
                ctypes.cast(ptr_data, ctypes.POINTER(ctypes.POINTER(ctypes.c_double))),
                ctypes.c_int(type_ptr_data),
                nrow.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_int32(ncol),
                layouts,
                _c_str(params_str),
                ref_dataset,
                ctypes.byref(self._handle),
            )
        )
        return self

    def __init_from_csr(
        self,
        *,
        csr: "scipy.sparse.csr_matrix",
        params_str: str,
        ref_dataset: Optional[_DatasetHandle],
    ) -> "Dataset":
        """Initialize data from a CSR matrix."""
        if len(csr.indices) != len(csr.data):
            raise ValueError(f"Length mismatch: {len(csr.indices)} vs {len(csr.data)}")
        self._handle = ctypes.c_void_p()

        ptr_indptr, type_ptr_indptr, __ = _c_int_array(csr.indptr)
        ptr_data, type_ptr_data, _ = _c_float_array(csr.data)

        if csr.shape[1] > _MAX_INT32:
            raise ValueError(f"CSR data cannot use more than {_MAX_INT32} columns")
        csr_indices = np.ascontiguousarray(csr.indices, dtype=np.int32)

        _safe_call(
            _LIB.FLC_DatasetCreateFromCSR(
                ptr_indptr,
                ctypes.c_int(type_ptr_indptr),
                csr_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ptr_data,
                ctypes.c_int(type_ptr_data),
                ctypes.c_int64(len(csr.indptr)),
                ctypes.c_int64(len(csr.data)),
                ctypes.c_int64(csr.shape[1]),
                _c_str(params_str),
                ref_dataset,
                ctypes.byref(self._handle),
            )
        )
        return self

    def __init_from_csc(
        self,
        *,
        csc: "scipy.sparse.csc_matrix",
        params_str: str,
        ref_dataset: Optional[_DatasetHandle],
    ) -> "Dataset":
        """Initialize data from a CSC matrix."""
        if len(csc.indices) != len(csc.data):
            raise ValueError(f"Length mismatch: {len(csc.indices)} vs {len(csc.data)}")
        self._handle = ctypes.c_void_p()

        ptr_indptr, type_ptr_indptr, __ = _c_int_array(csc.indptr)
        ptr_data, type_ptr_data, _ = _c_float_array(csc.data)

        if csc.shape[0] > _MAX_INT32:
            raise ValueError(f"CSC data cannot use more than {_MAX_INT32} rows")
        csc_indices = np.ascontiguousarray(csc.indices, dtype=np.int32)

        _safe_call(
            _LIB.FLC_DatasetCreateFromCSC(
                ptr_indptr,
                ctypes.c_int(type_ptr_indptr),
                csc_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ptr_data,
                ctypes.c_int(type_ptr_data),
                ctypes.c_int64(len(csc.indptr)),
                ctypes.c_int64(len(csc.data)),
                ctypes.c_int64(csc.shape[0]),
                _c_str(params_str),
                ref_dataset,
                ctypes.byref(self._handle),
            )
        )
        return self

    def __init_from_arrow(
        self,
        *,
        data: _ArrowCStreamLike,
        params_str: str,
        ref_dataset: Optional[_DatasetHandle],
    ) -> "Dataset":
        """Initialize data from an Arrow-compatible table/DataFrame."""
        # Export Arrow table/DataFrame via Arrow PyCapsule Interface
        pycapsule = _export_arrow_c_stream(data)

        # Create dataset
        self._handle = ctypes.c_void_p()
        _safe_call(
            _LIB.FLC_DatasetCreateFromArrowStream(
                _extract_arrow_stream_capsule_pointer(pycapsule),
                _c_str(params_str),
                ref_dataset,
                ctypes.byref(self._handle),
            )
        )
        return self

    @staticmethod
    def _compare_params_for_warning(
        *,
        params: Dict[str, Any],
        other_params: Dict[str, Any],
        ignore_keys: Set[str],
    ) -> bool:
        """Compare two dictionaries with params ignoring some keys.

        It is only for the warning purpose.

        Parameters
        ----------
        params : dict
            One dictionary with parameters to compare.
        other_params : dict
            Another dictionary with parameters to compare.
        ignore_keys : set
            Keys that should be ignored during comparing two dictionaries.

        Returns
        -------
        compare_result : bool
          Returns whether two dictionaries with params are equal.
        """
        for k, v in other_params.items():
            if k not in ignore_keys:
                if k not in params or params[k] != v:
                    return False
        for k, v in params.items():
            if k not in ignore_keys:
                if k not in other_params or v != other_params[k]:
                    return False
        return True

    def construct(self) -> "Dataset":
        """Lazy init.

        Returns
        -------
        self : Dataset
            Constructed Dataset object.
        """
        if self._handle is not None:
            return self
        saved_state = (
            self.data,
            self._label,
            self._raw_label,
            self.weight,
            self.group,
            self.position,
            self.label_upper_bound,
            self._label_upper_bound_cleared,
            self.era,
            self._era_cleared,
            self._weight_cleared,
            self.constraint_group,
            self._constraint_group_cleared,
            self.init_score,
            self.offset,
            self.exposure,
            self.feature_name,
            self._has_non_default_feature_names,
            deepcopy(self.params),
            deepcopy(self._params_back_up),
            deepcopy(self.pandas_categorical),
            self._need_slice,
            self.version,
            self._start_row,
            self._file_label_index,
        )
        try:
            return self._construct()
        except BaseException as error:
            # Free any incomplete native handle created before a later step (such as a wrong-length
            # field) failed, and restore Python-side state so retries fail consistently or succeed
            # cleanly once the bad field/parameter is fixed.
            try:
                if self._handle is not None:
                    if self._handle.value:
                        self._free_handle()
                    else:
                        self._handle = None
            finally:
                self._handle = None
                (
                    self.data,
                    self._label,
                    self._raw_label,
                    self.weight,
                    self.group,
                    self.position,
                    self.label_upper_bound,
                    self._label_upper_bound_cleared,
                    self.era,
                    self._era_cleared,
                    self._weight_cleared,
                    self.constraint_group,
                    self._constraint_group_cleared,
                    self.init_score,
                    self.offset,
                    self.exposure,
                    self.feature_name,
                    self._has_non_default_feature_names,
                    self.params,
                    self._params_back_up,
                    self.pandas_categorical,
                    self._need_slice,
                    self.version,
                    self._start_row,
                    self._file_label_index,
                ) = saved_state
                if isinstance(error, _LabelColumnChanged):
                    # Direct construction and cv() have no train() cleanup to undo the parameter update.
                    self._reverse_update_params()
            raise

    def _construct(self) -> "Dataset":
        if self._handle is None:
            if self.reference is not None:
                reference_params = self.reference.get_params()
                params = self.get_params()
                if params != reference_params:
                    if not self._compare_params_for_warning(
                        params=params,
                        other_params=reference_params,
                        ignore_keys=_ConfigAliases.get("categorical_feature"),
                    ):
                        _log_warning("Overriding the parameters from Reference Dataset.")
                    self._update_params(reference_params)
                if self.used_indices is None:
                    # create valid
                    self._lazy_init(
                        data=self.data,
                        label=self._raw_label if self._raw_label is not None else self.label,
                        reference=self.reference,
                        weight=self.weight,
                        group=self.group,
                        position=self.position,
                        label_upper_bound=self.label_upper_bound,
                        era=self.era,
                        constraint_group=self.constraint_group,
                        init_score=self.init_score,
                        predictor=self._predictor,
                        feature_name=self.feature_name,
                        categorical_feature="auto",
                        params=self.params,
                    )
                else:
                    # validate subset parameters before constructing reference dataset bins
                    _validate_params_if_strict(self.params)
                    # construct subset
                    used_indices = _list_to_1d_numpy(
                        data=self.used_indices,
                        dtype=np.int32,
                        name="used_indices",
                    )
                    assert used_indices.flags.c_contiguous
                    if self.reference.group is not None:
                        group_info = np.array(self.reference.group).astype(np.int32, copy=False)
                        _, self.group = np.unique(
                            np.repeat(range(len(group_info)), repeats=group_info)[self.used_indices], return_counts=True
                        )
                    self._handle = ctypes.c_void_p()
                    params_str = _param_dict_to_str(self.params)
                    _safe_call(
                        _LIB.FLC_DatasetGetSubset(
                            self.reference.construct()._handle,
                            used_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                            ctypes.c_int32(used_indices.shape[0]),
                            _c_str(params_str),
                            ctypes.byref(self._handle),
                        )
                    )
                    if not self.free_raw_data:
                        self.get_data()
                    if self._raw_label is not None:
                        self.set_label(self._raw_label)
                    if self.group is not None:
                        self.set_group(self.group)
                    if self.position is not None:
                        self.set_position(self.position)
                    if self.label_upper_bound is not None:
                        self.set_label_upper_bound(self.label_upper_bound)
                    elif self._label_upper_bound_cleared:
                        self.set_field("label_upper_bound", None)
                    if self.era is not None:
                        self.set_era(self.era)
                    elif self._era_cleared:
                        self.set_field("era", None)
                    if self.constraint_group is not None:
                        self.set_constraint_group(self.constraint_group)
                    elif self._constraint_group_cleared:
                        self.set_field("constraint_group", None)
                    # Weights queued via set_weight() before construction were
                    # silently dropped on the subset path: group and position
                    # are re-applied here but weight never was (the fresh-
                    # dataset branch delivers it through _lazy_init). Observed
                    # as bit-identical models across scale_weights 2..16 on
                    # the CUDA quantized path, 2026-08-08.
                    if self.weight is not None:
                        self.set_weight(self.weight)
                    elif self._weight_cleared:
                        self.set_field("weight", None)
                    if self._field_length("label") == 0:
                        raise ValueError("Label should not be None.")
                    if (
                        isinstance(self._predictor, _InnerPredictor)
                        and self._predictor is not self.reference._predictor
                    ):
                        self.get_data()
                        self._set_init_score_by_predictor(
                            predictor=self._predictor, data=self.data, used_indices=used_indices
                        )
            else:
                # create train
                self._lazy_init(
                    data=self.data,
                    label=self._raw_label if self._raw_label is not None else self.label,
                    reference=None,
                    weight=self.weight,
                    group=self.group,
                    init_score=self.init_score,
                    predictor=self._predictor,
                    feature_name=self.feature_name,
                    categorical_feature=self.categorical_feature,
                    params=self.params,
                    position=self.position,
                    label_upper_bound=self.label_upper_bound,
                    era=self.era,
                    constraint_group=self.constraint_group,
                )
            if self.free_raw_data:
                self.data = None
                self._raw_label = None
            self.feature_name = self.get_feature_name()
            self._params_back_up = None
        return self

    def create_valid(
        self,
        data: _FALCATA_TrainDataType,
        label: Optional[_FALCATA_LabelType] = None,
        weight: Optional[_FALCATA_WeightType] = None,
        group: Optional[_FALCATA_GroupType] = None,
        init_score: Optional[_FALCATA_InitScoreType] = None,
        params: Optional[Dict[str, Any]] = None,
        position: Optional[_FALCATA_PositionType] = None,
        label_upper_bound: Optional[_FALCATA_LabelType] = None,
        era: Optional[_FALCATA_PositionType] = None,
        constraint_group: Optional[_FALCATA_PositionType] = None,
    ) -> "Dataset":
        """Create validation data align with current Dataset.

        Parameters
        ----------
        data : str, pathlib.Path, numpy array, pandas DataFrame, scipy.sparse, Sequence, list of Sequence, list of numpy array, pyarrow Table or polars DataFrame
            Data source of Dataset.
            If str or pathlib.Path, it represents the path to a text file (CSV, TSV, or LibSVM) or a Falcata Dataset binary file.
        label : list, numpy 1-D array, pandas Series / one-column DataFrame, pyarrow ChunkedArray, polars Series or None, optional (default=None)
            Label of the data.
        weight : list, numpy 1-D array, pandas Series, pyarrow ChunkedArray, polars Series or None, optional (default=None)
            Weight for each instance. Weights should be non-negative.
        group : list, numpy 1-D array, pandas Series, pyarrow ChunkedArray, polars Series or None, optional (default=None)
            Group/query data.
            Only used in the learning-to-rank task.
            sum(group) = n_samples.
            For example, if you have a 100-document dataset with ``group = [10, 20, 40, 10, 10, 10]``, that means that you have 6 groups,
            where the first 10 records are in the first group, records 11-30 are in the second group, records 31-70 are in the third group, etc.
        init_score : list, list of lists (for multi-class task), numpy array, pandas Series, pandas DataFrame (for multi-class task), pyarrow ChunkedArray, pyarrow Table (for multi-class task), polars Series, polars DataFrame (for multi-class task) or None, optional (default=None)
            Init score for Dataset.
        params : dict or None, optional (default=None)
            Other parameters for validation Dataset.
        position : numpy 1-D array, pandas Series or None, optional (default=None)
            Position of items used in unbiased learning-to-rank task.
        label_upper_bound : list, numpy 1-D array, pandas Series or None, optional (default=None)
            Optional upper label bounds for right-, left-, or interval-censored ``survival_aft`` data.
        era : list, numpy 1-D array, pandas Series or None, optional (default=None)
            Optional 1-D integer era identifiers per row.
        constraint_group : list, numpy 1-D array, pandas Series or None, optional (default=None)
            Optional 1-D integer fairness constraint group identifiers per row.

        Returns
        -------
        valid : Dataset
            Validation Dataset with reference to self.
        """
        ret = Dataset(
            data,
            label=label,
            reference=self,
            weight=weight,
            group=group,
            position=position,
            label_upper_bound=label_upper_bound,
            era=era,
            constraint_group=constraint_group,
            init_score=init_score,
            params=params,
            free_raw_data=self.free_raw_data,
        )
        ret._predictor = self._predictor
        ret.pandas_categorical = self.pandas_categorical
        return ret

    def subset(
        self,
        used_indices: List[int],
        params: Optional[Dict[str, Any]] = None,
    ) -> "Dataset":
        """Get subset of current Dataset.

        Parameters
        ----------
        used_indices : list of int
            Indices used to create the subset.
        params : dict or None, optional (default=None)
            These parameters will be passed to Dataset constructor.

        Returns
        -------
        subset : Dataset
            Subset of the current Dataset.
        """
        if params is None:
            params = self.params
        ret = Dataset(
            None,
            reference=self,
            feature_name=self.feature_name,
            categorical_feature=self.categorical_feature,
            params=params,
            free_raw_data=self.free_raw_data,
        )
        ret._predictor = self._predictor
        ret.pandas_categorical = self.pandas_categorical
        ret.used_indices = sorted(used_indices)
        return ret

    def save_binary(self, filename: Union[str, Path]) -> "Dataset":
        """Save Dataset to a binary file.

        .. note::

            Please note that `init_score` is not saved in binary file.
            If you need it, please set it again after loading Dataset.

        Parameters
        ----------
        filename : str or pathlib.Path
            Name of the output file.

        Returns
        -------
        self : Dataset
            Returns self.
        """
        _safe_call(
            _LIB.FLC_DatasetSaveBinary(
                self.construct()._handle,
                _c_str(str(filename)),
            )
        )
        return self

    def _get_label_matrix(self) -> Optional[np.ndarray]:
        """``get_field("label_matrix")``, copied out of the core only once per version of the fields."""
        assert self._handle is not None
        key = (self._handle.value or 0, self.version)
        if self._label_matrix_cache is None or self._label_matrix_cache[:2] != key:
            self._label_matrix_cache = (*key, self.get_field("label_matrix"))
        return self._label_matrix_cache[2]

    def _free_handle_to_rebuild(self) -> "Dataset":
        """Keep the native labels for reconstruction, including all targets and missing values."""
        if self._handle is not None:
            labels = self.get_field("label_matrix")
            if labels is not None:
                # Restore infinities for native validation. Finite labels at the clamp limit are
                # indistinguishable from infinities and face the same checks after a rebuild.
                limit = np.float32(1e38)
                labels[labels >= limit] = np.inf
                labels[labels <= -limit] = -np.inf
            self._raw_label = labels
        return self._free_handle()

    def _update_params(self, params: Optional[Dict[str, Any]]) -> "Dataset":
        if not params:
            return self
        params = _strip_strict_keys(deepcopy(params))
        if not params:
            return self

        def update() -> None:
            self._params_back_up = deepcopy(self.params) or {}
            if not self.params:
                self.params = params
            else:
                self.params.update(params)

        if self._handle is None:
            update()
        elif params is not None:
            ret = _LIB.FLC_DatasetUpdateParamChecking(
                _c_str(_param_dict_to_str(self.params)),
                _c_str(_param_dict_to_str(params)),
            )
            if ret != 0:
                # could be updated if data is not freed
                if self.data is not None:
                    update()
                    self._free_handle_to_rebuild()
                else:
                    raise FalcataError(_decode_native_text(_LIB.FLC_GetLastError()))
        return self

    def _reverse_update_params(self) -> "Dataset":
        if self._handle is None and self._params_back_up is not None:
            self.params = self._params_back_up
            self._params_back_up = None
        return self

    def _field_updated(self, field_name: str) -> None:
        self.version += 1
        if field_name.strip() in {"label", "target"}:
            self._file_label_index = None
            self._label = None
            self._raw_label = None

    def set_field(
        self,
        field_name: str,
        data: Optional[_FALCATA_SetFieldType],
    ) -> "Dataset":
        """Set property into the Dataset.

        Parameters
        ----------
        field_name : str
            The field name of the information.
        data : list, list of lists (for multi-class task), numpy array, pandas Series, pandas DataFrame (for multi-class task), pyarrow ChunkedArray, pyarrow Table (for multi-class task), polars Series, polars DataFrame (for multi-class task) or None
            The data to be set.

        Returns
        -------
        self : Dataset
            Dataset with set property.
        """
        if self._handle is None:
            raise Exception(f"Cannot set {field_name} before construct dataset")
        if field_name == "_label_index":
            raise FalcataError("_label_index is read-only")
        if data is None:
            # set to None
            _safe_call(
                _LIB.FLC_DatasetSetField(
                    self._handle,
                    _c_str(field_name),
                    None,
                    ctypes.c_int(0),
                    ctypes.c_int(_FIELD_TYPE_MAPPER[field_name]),
                )
            )
            return self

        # If the data is Arrow, we can just pass it to C
        if _is_arrow_object(data):
            pycapsule = _export_arrow_c_stream(data)
            _safe_call(
                _LIB.FLC_DatasetSetFieldFromArrowStream(
                    self._handle,
                    _c_str(field_name),
                    _extract_arrow_stream_capsule_pointer(pycapsule),
                )
            )
            self._field_updated(field_name)
            return self

        dtype: "np.typing.DTypeLike"
        if field_name in {"init_score", "offset", "exposure"}:
            dtype = np.float64
            if _is_1d_collection(data):
                data = _list_to_1d_numpy(data=data, dtype=dtype, name=field_name)
            elif field_name == "init_score" and _is_2d_collection(data):
                data = _data_to_2d_numpy(data=data, dtype=dtype, name=field_name)
                data = data.ravel(order="F")
            else:
                raise TypeError(
                    f"{field_name} must be list, numpy 1-D array or pandas Series."
                    + (
                        "\nIn multiclass classification init_score can also be a list of lists, numpy 2-D array or pandas DataFrame."
                        if field_name == "init_score"
                        else ""
                    )
                )
        else:
            if field_name in {"era", "constraint_group"}:
                _validate_int32_id_array(data, field_name)
                dtype = np.int32
            elif field_name in {"group", "position"}:
                dtype = np.int32
            else:
                dtype = np.float32
            data = _list_to_1d_numpy(data=data, dtype=dtype, name=field_name)

        if len(data) > _MAX_INT32:
            # FLC_DatasetSetField takes an int element count, and ctypes.c_int wraps silently: 2**28 rows x 17
            # classes of init_score arrived as exactly 2**28 entries and passed as a one-class init score
            raise ValueError(
                f"Field {field_name} has {len(data)} entries, more than the {_MAX_INT32} a Dataset field can hold"
            )
        ptr_data: Union[_ctypes_float_ptr, _ctypes_int_ptr]
        if data.dtype == np.float32 or data.dtype == np.float64:
            ptr_data, type_data, _ = _c_float_array(data)
        elif data.dtype == np.int32:
            ptr_data, type_data, _ = _c_int_array(data)
        else:
            raise TypeError(f"Expected np.float32/64 or np.int32, met type({data.dtype})")
        if type_data != _FIELD_TYPE_MAPPER[field_name]:
            raise TypeError("Input type error for set_field")
        _safe_call(
            _LIB.FLC_DatasetSetField(
                self._handle,
                _c_str(field_name),
                ptr_data,
                ctypes.c_int(len(data)),
                ctypes.c_int(type_data),
            )
        )
        self._field_updated(field_name)
        return self

    def get_field(self, field_name: str) -> Optional[np.ndarray]:
        """Get property from the Dataset.

        Can only be run on a constructed Dataset.

        Unlike ``get_group()``, ``get_init_score()``, ``get_label()``, ``get_position()``, and ``get_weight()``,
        this method ignores any raw data passed into ``lgb.Dataset()`` on the Python side, and will only read
        data from the constructed C++ ``Dataset`` object.

        Parameters
        ----------
        field_name : str
            The field name of the information.

        Returns
        -------
        info : numpy array or None
            A numpy array with information from the Dataset.
        """
        if self._handle is None:
            raise Exception(f"Cannot get {field_name} before construct Dataset")
        tmp_out_len = ctypes.c_int(0)
        out_type = ctypes.c_int(0)
        ret = ctypes.POINTER(ctypes.c_void_p)()
        _safe_call(
            _LIB.FLC_DatasetGetField(
                self._handle,
                _c_str(field_name),
                ctypes.byref(tmp_out_len),
                ctypes.byref(ret),
                ctypes.byref(out_type),
            )
        )
        if out_type.value != _FIELD_TYPE_MAPPER[field_name]:
            raise TypeError("Return type error for get_field")
        if tmp_out_len.value == 0:
            return None
        if out_type.value == _C_API_DTYPE_INT32:
            arr = _cint32_array_to_numpy(
                cptr=ctypes.cast(ret, ctypes.POINTER(ctypes.c_int32)),
                length=tmp_out_len.value,
            )
        elif out_type.value == _C_API_DTYPE_FLOAT32:
            arr = _cfloat32_array_to_numpy(
                cptr=ctypes.cast(ret, ctypes.POINTER(ctypes.c_float)),
                length=tmp_out_len.value,
            )
        elif out_type.value == _C_API_DTYPE_FLOAT64:
            arr = _cfloat64_array_to_numpy(
                cptr=ctypes.cast(ret, ctypes.POINTER(ctypes.c_double)),
                length=tmp_out_len.value,
            )
        else:
            raise TypeError("Unknown type")
        if field_name in {"init_score", "label_matrix"}:
            num_data = self.num_data()
            num_classes = arr.size // num_data
            if num_classes > 1:
                arr = arr.reshape((num_data, num_classes), order="F")
        return arr

    def set_categorical_feature(
        self,
        categorical_feature: _FALCATA_CategoricalFeatureConfiguration,
    ) -> "Dataset":
        """Set categorical features.

        Parameters
        ----------
        categorical_feature : list of str or int, or 'auto'
            Names or indices of categorical features.

        Returns
        -------
        self : Dataset
            Dataset with set categorical features.
        """
        if self.categorical_feature == categorical_feature:
            return self
        if self.data is not None:
            if self.categorical_feature is None:
                self.categorical_feature = categorical_feature
                return self._free_handle_to_rebuild()
            elif categorical_feature == "auto":
                return self
            else:
                if self.categorical_feature != "auto":
                    _log_warning(
                        "categorical_feature in Dataset is overridden.\n"
                        f"New categorical_feature is {list(categorical_feature)}"
                    )
                self.categorical_feature = categorical_feature
                return self._free_handle_to_rebuild()
        else:
            raise FalcataError(
                "Cannot set categorical feature after freed raw data, "
                "set free_raw_data=False when construct Dataset to avoid this."
            )

    def _set_predictor(
        self,
        predictor: Optional[_InnerPredictor],
    ) -> "Dataset":
        """Set predictor for continued training.

        It is not recommended for user to call this function.
        Please use init_model argument in engine.train() or engine.cv() instead.
        """
        if predictor is None and self._predictor is None:
            return self
        elif isinstance(predictor, _InnerPredictor) and isinstance(self._predictor, _InnerPredictor):
            if (predictor == self._predictor) and (
                predictor.current_iteration() == self._predictor.current_iteration()
            ):
                return self
        if self._handle is None:
            self._predictor = predictor
        elif self.data is not None:
            self._predictor = predictor
            self._set_init_score_by_predictor(
                predictor=self._predictor,
                data=self.data,
                used_indices=None,
            )
        elif self.used_indices is not None and self.reference is not None and self.reference.data is not None:
            self._predictor = predictor
            self._set_init_score_by_predictor(
                predictor=self._predictor,
                data=self.reference.data,
                used_indices=self.used_indices,
            )
        else:
            raise FalcataError(
                "Cannot set predictor after freed raw data, "
                "set free_raw_data=False when construct Dataset to avoid this."
            )
        return self

    def set_reference(self, reference: "Dataset") -> "Dataset":
        """Set reference Dataset.

        Parameters
        ----------
        reference : Dataset
            Reference that is used as a template to construct the current Dataset.

        Returns
        -------
        self : Dataset
            Dataset with set reference.
        """
        self.set_categorical_feature(reference.categorical_feature).set_feature_name(
            reference.feature_name
        )._set_predictor(reference._predictor)
        # we're done if self and reference share a common upstream reference
        if self.get_ref_chain().intersection(reference.get_ref_chain()):
            return self
        if self.data is not None:
            self.reference = reference
            return self._free_handle_to_rebuild()
        else:
            raise FalcataError(
                "Cannot set reference after freed raw data, "
                "set free_raw_data=False when construct Dataset to avoid this."
            )

    def set_feature_name(self, feature_name: _FALCATA_FeatureNameConfiguration) -> "Dataset":
        """Set feature name.

        Parameters
        ----------
        feature_name : list of str
            Feature names.

        Returns
        -------
        self : Dataset
            Dataset with set feature name.
        """
        if self._handle is not None and feature_name is not None and feature_name != "auto":
            if len(feature_name) != self.num_feature():
                raise ValueError(
                    f"Length of feature_name({len(feature_name)}) and num_feature({self.num_feature()}) don't match"
                )
            c_feature_name = [_c_str(name) for name in feature_name]
            _safe_call(
                _LIB.FLC_DatasetSetFeatureNames(
                    self._handle,
                    _c_array(ctypes.c_char_p, c_feature_name),
                    ctypes.c_int(len(feature_name)),
                )
            )
        if feature_name != "auto":
            self.feature_name = feature_name
            self._has_non_default_feature_names = True
        return self

    def set_label(self, label: Optional[_FALCATA_LabelType]) -> "Dataset":
        """Set label of Dataset.

        Parameters
        ----------
        label : list, numpy array, pandas Series or DataFrame, pyarrow ChunkedArray or Table, polars Series or DataFrame, or None
            The label information to be set into Dataset.
            Multi-target objectives such as ``multi_regression`` take one column per target; a NaN there is a missing
            label, which only leaves that target of that row out of training and evaluation.

        Returns
        -------
        self : Dataset
            Dataset with set label.
        """
        if self._handle is not None:
            label_array: Union[np.ndarray, _ArrowLike]
            label_matrix = _label_matrix_to_numpy(label)
            if label_matrix is not None:
                if label_matrix.shape[0] != self.num_data():
                    raise ValueError(
                        f"Label has {label_matrix.shape[0]} rows, but the Dataset has {self.num_data()} rows"
                    )
                # multi-target label matrix (objective="multi_regression" with
                # num_class = number of targets): flatten column-major so the
                # stored layout is [target * num_data + i]
                label_array = np.ravel(label_matrix, order="F")
            elif isinstance(label, pd_DataFrame):
                label_array = np.ravel(_pandas_to_numpy(label, target_dtype=np.float32))
            elif _is_arrow_dataframe(label):
                columns = _arrow_label_columns(label)
                if len(columns) != 1:
                    raise ValueError("Expected at least one label column")
                label_array = np.asarray(columns[0].to_numpy(), dtype=np.float32)
            elif _is_arrow_object(label):
                label_array = label
            else:
                label_array = _list_to_1d_numpy(data=label, dtype=np.float32, name="label")
            self.set_field("label", label_array)
        else:
            self._file_label_index = None
            self.label = label
            self._raw_label = label
        return self

    def _field_length(self, field_name: str) -> int:
        """Return the number of values in a field of the constructed Dataset, without copying them."""
        length, data, field_type = ctypes.c_int(0), ctypes.POINTER(ctypes.c_void_p)(), ctypes.c_int(0)
        _safe_call(
            _LIB.FLC_DatasetGetField(
                self._handle, _c_str(field_name), ctypes.byref(length), ctypes.byref(data), ctypes.byref(field_type)
            )
        )
        return length.value

    def set_weight(
        self,
        weight: Optional[_FALCATA_WeightType],
    ) -> "Dataset":
        """Set weight of each instance.

        Parameters
        ----------
        weight : list, numpy 1-D array, pandas Series, pyarrow ChunkedArray, polars Series or None
            Weight to be set for each data point. Weights should be non-negative.
            ``None`` removes the weights, also from a Dataset that is already constructed.

        Returns
        -------
        self : Dataset
            Dataset with set weight.
        """
        if self._handle is None:
            # checked when the Dataset is constructed, which sets them again
            self.weight = weight
            self._weight_cleared = weight is None
            return self
        if weight is not None:
            is_arrow = _is_arrow_series(weight)
            if not is_arrow:
                weight = _list_to_1d_numpy(data=weight, dtype=np.float32, name="weight")
            if len(weight) == 0 and self.num_data() > 0:
                raise ValueError("weight is empty; use None to remove the weights")
            # weights that are all one are no weights; the wrong number of them is an error of set_field
            if len(weight) == self.num_data() and (_arrow_series_all_ones(weight) if is_arrow else np.all(weight == 1)):
                weight = None
        if weight is not None:
            self.set_field("weight", weight)
            self.weight = self.get_field("weight")  # original values can be modified at cpp side
        else:
            # without weights there is nothing to remove, and a Booster on this Dataset need not start over
            if self._field_length("weight") > 0:
                self.set_field("weight", None)
            self.weight = None
        self._weight_cleared = weight is None
        return self

    def set_init_score(
        self,
        init_score: Optional[_FALCATA_InitScoreType],
    ) -> "Dataset":
        """Set init score of Booster to start from.

        Parameters
        ----------
        init_score : list, list of lists (for multi-class task), numpy array, pandas Series, pandas DataFrame (for multi-class task), pyarrow ChunkedArray, pyarrow Table (for multi-class task), polars Series, polars DataFrame (for multi-class task) or None
            Init score for Booster.

        Returns
        -------
        self : Dataset
            Dataset with set init score.
        """
        if self._handle is not None and init_score is not None:
            self.set_field("init_score", init_score)
            self.init_score = self.get_field("init_score")  # original values can be modified at cpp side
        else:
            self.init_score = init_score
        return self

    def set_offset(
        self,
        offset: Optional[_FALCATA_InitScoreType],
    ) -> "Dataset":
        """Set additive link-scale offset (e.g. ``log(exposure)``) for count/GLM objectives.

        Unlike ``init_score``, setting an offset preserves automatic intercept estimation
        (``boost_from_average``) on log-link count objectives.
        """
        if self._handle is not None and offset is not None:
            self.set_field("offset", offset)
            self.offset = self.get_field("offset")
            self.init_score = self.offset
            self.exposure = None
        else:
            self.offset = offset
            self.exposure = None
        return self

    def set_exposure(
        self,
        exposure: Optional[_FALCATA_InitScoreType],
    ) -> "Dataset":
        """Set multiplicative strictly-positive exposure (e.g. library size or person-years).

        Stored internally on the link scale as ``offset = log(exposure)``.
        """
        if self._handle is not None and exposure is not None:
            self.set_field("exposure", exposure)
            self.offset = self.get_field("offset")
            self.init_score = self.offset
            self.exposure = exposure
        else:
            self.exposure = exposure
            self.offset = None
        return self

    def get_offset(self) -> Optional[_FALCATA_InitScoreType]:
        """Get the link-scale offset of the Dataset, if set."""
        if self._handle is not None:
            return self.get_field("offset")
        return self.offset

    def set_group(
        self,
        group: Optional[_FALCATA_GroupType],
    ) -> "Dataset":
        """Set group size of Dataset (used for ranking).

        Parameters
        ----------
        group : list, numpy 1-D array, pandas Series, pyarrow ChunkedArray, polars Series or None
            Group/query data.
            Only used in the learning-to-rank task.
            sum(group) = n_samples.
            For example, if you have a 100-document dataset with ``group = [10, 20, 40, 10, 10, 10]``, that means that you have 6 groups,
            where the first 10 records are in the first group, records 11-30 are in the second group, records 31-70 are in the third group, etc.

        Returns
        -------
        self : Dataset
            Dataset with set group.
        """
        if self._handle is not None and group is not None:
            if not _is_arrow_series(group):
                group = _list_to_1d_numpy(data=group, dtype=np.int32, name="group")
            self.set_field("group", group)
            # original values can be modified at cpp side
            constructed_group = self.get_field("group")
            if constructed_group is not None:
                self.group = np.diff(constructed_group)
            else:
                self.group = group
        else:
            self.group = group
        return self

    def set_position(
        self,
        position: Optional[_FALCATA_PositionType],
    ) -> "Dataset":
        """Set position of Dataset (used for ranking).

        Parameters
        ----------
        position : numpy 1-D array, pandas Series or None, optional (default=None)
            Position of items used in unbiased learning-to-rank task.

        Returns
        -------
        self : Dataset
            Dataset with set position.
        """
        if self._handle is not None:
            if position is not None:
                position = _list_to_1d_numpy(data=position, dtype=np.int32, name="position")
                self.set_field("position", position)
                self.position = self.get_field("position")  # original values can be modified at cpp side
            else:
                self.set_field("position", None)
                self.position = None
        else:
            self.position = position
        return self

    def set_label_upper_bound(
        self,
        label_upper_bound: Optional[_FALCATA_LabelType],
    ) -> "Dataset":
        """Set upper label bounds of Dataset (used for censored survival_aft)."""
        if self._handle is not None:
            if label_upper_bound is None:
                self.set_field("label_upper_bound", None)
                self.label_upper_bound = None
                self._label_upper_bound_cleared = True
            else:
                arr = _list_to_1d_numpy(data=label_upper_bound, dtype=np.float32, name="label_upper_bound")
                self.set_field("label_upper_bound", arr)
                self.label_upper_bound = self.get_field("label_upper_bound")
                self._label_upper_bound_cleared = False
        else:
            self.label_upper_bound = label_upper_bound
            self._label_upper_bound_cleared = label_upper_bound is None
        return self

    def get_label_upper_bound(self) -> Optional[np.ndarray]:
        """Get upper label bounds of Dataset (used for censored survival_aft).

        Returns
        -------
        label_upper_bound : numpy 1-D array or None
            Upper label bounds of the Dataset, or None if unset.
        """
        if self._handle is not None:
            self.label_upper_bound = self.get_field("label_upper_bound")
        if self.label_upper_bound is None:
            return None
        return np.asarray(self.label_upper_bound, dtype=np.float32)

    def set_era(
        self,
        era: Optional[_FALCATA_PositionType],
    ) -> "Dataset":
        """Set per-row integer era identifiers (used for era-aware tree splitting).

        Inputs must be 1-D integer values within ``int32`` range (floats and out-of-range
        64-bit integers raise ``ValueError`` rather than silently truncating or wrapping).
        Unique IDs are remapped in sorted ascending order to dense ``0 .. num_eras - 1``
        when the Dataset is constructed.
        """
        if era is not None:
            raw_arr = np.asarray(era)
            if raw_arr.ndim != 1:
                raise ValueError(f"era must be 1-D, got shape {raw_arr.shape}")
            if not np.issubdtype(raw_arr.dtype, np.integer):
                raise ValueError(f"era must have an integer dtype, got {raw_arr.dtype}")
            if raw_arr.size > 0:
                i32 = np.iinfo(np.int32)
                if int(raw_arr.min()) < i32.min or int(raw_arr.max()) > i32.max:
                    raise ValueError(
                        f"era values must fit in int32 [{i32.min}, {i32.max}]; "
                        f"got [{int(raw_arr.min())}, {int(raw_arr.max())}]"
                    )
        if self._handle is not None:
            if era is None:
                self.set_field("era", None)
                self.era = None
                self._era_cleared = True
            else:
                arr = _list_to_1d_numpy(data=era, dtype=np.int32, name="era")
                self.set_field("era", arr)
                self.era = self.get_field("era")
                self._era_cleared = False
        else:
            self.era = era
            self._era_cleared = era is None
        return self

    def get_era(self) -> Optional[np.ndarray]:
        """Get era identifiers of Dataset, or None if unset.

        Returns raw input before ``construct()`` and dense sorted ``0 .. num_eras - 1``
        indices after ``construct()``.
        """
        if self._handle is not None:
            self.era = self.get_field("era")
        if self.era is None:
            return None
        return np.asarray(self.era, dtype=np.int32)

    def set_constraint_group(
        self,
        constraint_group: Optional[_FALCATA_PositionType],
    ) -> "Dataset":
        """Set per-row integer fairness constraint group identifiers.

        Inputs must be 1-D integer values within ``int32`` range. Unique group IDs are
        remapped in sorted ascending order to dense zero-based indices on construction.
        """
        if constraint_group is not None:
            _validate_int32_id_array(constraint_group, "constraint_group")
        if self._handle is not None:
            if constraint_group is None:
                self.set_field("constraint_group", None)
                self.constraint_group = None
                self._constraint_group_cleared = True
            else:
                arr = _list_to_1d_numpy(data=constraint_group, dtype=np.int32, name="constraint_group")
                self.set_field("constraint_group", arr)
                self.constraint_group = self.get_field("constraint_group")
                self._constraint_group_cleared = False
        else:
            self.constraint_group = constraint_group
            self._constraint_group_cleared = constraint_group is None
        return self

    def get_constraint_group(self) -> Optional[np.ndarray]:
        """Get fairness constraint group identifiers of Dataset, or None if unset.

        Returns raw input before ``construct()`` and dense sorted zero-based group
        indices after ``construct()``.
        """
        if self._handle is not None:
            self.constraint_group = self.get_field("constraint_group")
        if self.constraint_group is None:
            return None
        _validate_int32_id_array(self.constraint_group, "constraint_group")
        return np.asarray(self.constraint_group, dtype=np.int32)

    def get_feature_name(self) -> List[str]:
        """Get the names of columns (features) in the Dataset.

        Returns
        -------
        feature_names : list of str
            The names of columns (features) in the Dataset.
        """
        if self._handle is None:
            raise FalcataError("Cannot get feature_name before construct dataset")
        num_feature = self.num_feature()
        tmp_out_len = ctypes.c_int(0)
        reserved_string_buffer_size = 255
        required_string_buffer_size = ctypes.c_size_t(0)
        string_buffers = [ctypes.create_string_buffer(reserved_string_buffer_size) for _ in range(num_feature)]
        ptr_string_buffers = (ctypes.c_char_p * num_feature)(*map(ctypes.addressof, string_buffers))  # type: ignore[misc]
        _safe_call(
            _LIB.FLC_DatasetGetFeatureNames(
                self._handle,
                ctypes.c_int(num_feature),
                ctypes.byref(tmp_out_len),
                ctypes.c_size_t(reserved_string_buffer_size),
                ctypes.byref(required_string_buffer_size),
                ptr_string_buffers,
            )
        )
        if num_feature != tmp_out_len.value:
            raise ValueError("Length of feature names doesn't equal with num_feature")
        actual_string_buffer_size = required_string_buffer_size.value
        # if buffer length is not long enough, reallocate buffers
        if reserved_string_buffer_size < actual_string_buffer_size:
            string_buffers = [ctypes.create_string_buffer(actual_string_buffer_size) for _ in range(num_feature)]
            ptr_string_buffers = (ctypes.c_char_p * num_feature)(*map(ctypes.addressof, string_buffers))  # type: ignore[misc]
            _safe_call(
                _LIB.FLC_DatasetGetFeatureNames(
                    self._handle,
                    ctypes.c_int(num_feature),
                    ctypes.byref(tmp_out_len),
                    ctypes.c_size_t(actual_string_buffer_size),
                    ctypes.byref(required_string_buffer_size),
                    ptr_string_buffers,
                )
            )
        return [string_buffers[i].value.decode("utf-8") for i in range(num_feature)]

    def get_label(self) -> Optional[_FALCATA_LabelType]:
        """Get the label of the Dataset.

        Returns
        -------
        label : list, numpy array, pandas Series or DataFrame, pyarrow ChunkedArray or Table, polars Series or DataFrame, or None
            The label information from the Dataset.
            For a constructed ``Dataset``, this will only return a numpy array. For multi-target labels it holds the
            first target only: ``get_field("label_matrix")`` returns all of them, with NaN for missing labels.
        """
        label = self.label
        if label is None and self._handle is None:
            raise Exception("Cannot get label before construct Dataset")
        return label

    def get_weight(self) -> Optional[_FALCATA_WeightType]:
        """Get the weight of the Dataset.

        Returns
        -------
        weight : list, numpy 1-D array, pandas Series, pyarrow ChunkedArray, polars Series or None
            Weight for each data point from the Dataset. Weights should be non-negative.
            For a constructed ``Dataset``, this will only return ``None`` or a numpy array.
        """
        if self.weight is None:
            self.weight = self.get_field("weight")
        return self.weight

    def get_init_score(self) -> Optional[_FALCATA_InitScoreType]:
        """Get the initial score of the Dataset.

        Returns
        -------
        init_score : list, list of lists (for multi-class task), numpy array, pandas Series, pandas DataFrame (for multi-class task), pyarrow ChunkedArray, pyarrow Table (for multi-class task), polars Series, polars DataFrame (for multi-class task) or None
            Init score of Booster.
            For a constructed ``Dataset``, this will only return ``None`` or a numpy array.
        """
        if self.init_score is None:
            self.init_score = self.get_field("init_score")
        return self.init_score

    def get_data(self) -> Optional[_FALCATA_TrainDataType]:
        """Get the raw data of the Dataset.

        Returns
        -------
        data : str, pathlib.Path, numpy array, pandas DataFrame, scipy.sparse, Sequence, list of Sequence, list of numpy array, pyarrow Table, polars DataFrame, or None
            Raw data used in the Dataset construction.
        """
        if self._handle is None:
            raise Exception("Cannot get data before construct Dataset")
        if self._need_slice and self.used_indices is not None and self.reference is not None:
            self.data = self.reference.data
            if self.data is not None:
                if isinstance(self.data, np.ndarray) or _is_scipy_spmatrix(self.data):
                    self.data = self.data[self.used_indices, :]
                elif isinstance(self.data, pd_DataFrame):
                    self.data = self.data.iloc[self.used_indices].copy()
                elif isinstance(self.data, Sequence):
                    self.data = self.data[self.used_indices]
                elif _is_arrow_dataframe(self.data):
                    indices = np.array(self.used_indices)
                    subset_data = _arrow_dataframe_take(self.data, indices)
                    if subset_data is not None:
                        self.data = subset_data
                    else:
                        _log_warning(
                            f"Cannot subset {type(self.data).__name__} type of raw data.\nReturning original raw data"
                        )
                elif _is_list_of_sequences(self.data) and len(self.data) > 0:
                    self.data = np.array(list(self._yield_row_from_seqlist(self.data, self.used_indices)))
                else:
                    _log_warning(
                        f"Cannot subset {type(self.data).__name__} type of raw data.\nReturning original raw data"
                    )
            self._need_slice = False
        if self.data is None:
            raise FalcataError(
                "Cannot call `get_data` after freed raw data, "
                "set free_raw_data=False when construct Dataset to avoid this."
            )
        return self.data

    def get_group(self) -> Optional[_FALCATA_GroupType]:
        """Get the group of the Dataset.

        Returns
        -------
        group : list, numpy 1-D array, pandas Series, pyarrow ChunkedArray, polars Series or None
            Group/query data.
            Only used in the learning-to-rank task.
            sum(group) = n_samples.
            For example, if you have a 100-document dataset with ``group = [10, 20, 40, 10, 10, 10]``, that means that you have 6 groups,
            where the first 10 records are in the first group, records 11-30 are in the second group, records 31-70 are in the third group, etc.
            For a constructed ``Dataset``, this will only return ``None`` or a numpy array.
        """
        if self.group is None:
            self.group = self.get_field("group")
            if self.group is not None:
                # group data from Falcata is boundaries data, need to convert to group size
                self.group = np.diff(self.group)
        return self.group

    def get_position(self) -> Optional[_FALCATA_PositionType]:
        """Get the position of the Dataset.

        Returns
        -------
        position : numpy 1-D array, pandas Series or None
            Position of items used in unbiased learning-to-rank task.
            For a constructed ``Dataset``, this will only return ``None`` or a numpy array.
        """
        if self.position is None:
            self.position = self.get_field("position")
        return self.position

    def num_data(self) -> int:
        """Get the number of rows in the Dataset.

        Returns
        -------
        number_of_rows : int
            The number of rows in the Dataset.
        """
        if self._handle is not None:
            ret = ctypes.c_int(0)
            _safe_call(
                _LIB.FLC_DatasetGetNumData(
                    self._handle,
                    ctypes.byref(ret),
                )
            )
            return ret.value
        else:
            raise FalcataError("Cannot get num_data before construct dataset")

    def num_feature(self) -> int:
        """Get the number of columns (features) in the Dataset.

        Returns
        -------
        number_of_columns : int
            The number of columns (features) in the Dataset.
        """
        if self._handle is not None:
            ret = ctypes.c_int(0)
            _safe_call(
                _LIB.FLC_DatasetGetNumFeature(
                    self._handle,
                    ctypes.byref(ret),
                )
            )
            return ret.value
        else:
            raise FalcataError("Cannot get num_feature before construct dataset")

    def feature_num_bin(self, feature: Union[int, str]) -> int:
        """Get the number of bins for a feature.

        Parameters
        ----------
        feature : int or str
            Index or name of the feature.

        Returns
        -------
        number_of_bins : int
            The number of constructed bins for the feature in the Dataset.
        """
        if self._handle is not None:
            if isinstance(feature, str):
                feature_index = self.feature_name.index(feature)
            else:
                feature_index = feature
            ret = ctypes.c_int(0)
            _safe_call(
                _LIB.FLC_DatasetGetFeatureNumBin(
                    self._handle,
                    ctypes.c_int(feature_index),
                    ctypes.byref(ret),
                )
            )
            return ret.value
        else:
            raise FalcataError("Cannot get feature_num_bin before construct dataset")

    def get_ref_chain(self, ref_limit: int = 100) -> Set["Dataset"]:
        """Get a chain of Dataset objects.

        Starts with r, then goes to r.reference (if exists),
        then to r.reference.reference, etc.
        until we hit ``ref_limit`` or a reference loop.

        Parameters
        ----------
        ref_limit : int, optional (default=100)
            The limit number of references.

        Returns
        -------
        ref_chain : set of Dataset
            Chain of references of the Datasets.
        """
        head = self
        ref_chain: Set[Dataset] = set()
        while len(ref_chain) < ref_limit:
            if isinstance(head, Dataset):
                ref_chain.add(head)
                if (head.reference is not None) and (head.reference not in ref_chain):
                    head = head.reference
                else:
                    break
            else:
                break
        return ref_chain

    def add_features_from(self, other: "Dataset") -> "Dataset":
        """Add features from other Dataset to the current Dataset.

        Both Datasets must be constructed before calling this method.

        Parameters
        ----------
        other : Dataset
            The Dataset to take features from.

        Returns
        -------
        self : Dataset
            Dataset with the new features added.
        """
        if self._handle is None or other._handle is None:
            raise ValueError("Both source and target Datasets must be constructed before adding features")
        _safe_call(
            _LIB.FLC_DatasetAddFeaturesFrom(
                self._handle,
                other._handle,
            )
        )
        was_none = self.data is None
        old_self_data_type = type(self.data).__name__
        if other.data is None:
            self.data = None
        elif self.data is not None:
            if isinstance(self.data, np.ndarray):
                if isinstance(other.data, np.ndarray):
                    self.data = np.hstack((self.data, other.data))
                elif _is_scipy_spmatrix(other.data):
                    self.data = np.hstack((self.data, other.data.toarray()))
                elif isinstance(other.data, pd_DataFrame):
                    self.data = np.hstack((self.data, other.data.values))
                else:
                    self.data = None
            elif _is_scipy_spmatrix(self.data):
                import scipy.sparse  # noqa: PLC0415

                sparse_format = self.data.getformat()
                if isinstance(other.data, np.ndarray) or _is_scipy_spmatrix(other.data):
                    self.data = scipy.sparse.hstack((self.data, other.data), format=sparse_format)
                elif isinstance(other.data, pd_DataFrame):
                    self.data = scipy.sparse.hstack((self.data, other.data.values), format=sparse_format)
                else:
                    self.data = None
            elif isinstance(self.data, pd_DataFrame):
                if not PANDAS_INSTALLED:
                    raise FalcataError(
                        "Cannot add features to DataFrame type of raw data "
                        "without pandas installed. "
                        "Install pandas and restart your session."
                    )
                if isinstance(other.data, np.ndarray):
                    self.data = concat((self.data, pd_DataFrame(other.data)), axis=1, ignore_index=True)
                elif _is_scipy_spmatrix(other.data):
                    self.data = concat((self.data, pd_DataFrame(other.data.toarray())), axis=1, ignore_index=True)
                elif isinstance(other.data, pd_DataFrame):
                    self.data = concat((self.data, other.data), axis=1, ignore_index=True)
                else:
                    self.data = None
            else:
                self.data = None
        if self.data is None:
            err_msg = (
                f"Cannot add features from {type(other.data).__name__} type of raw data to "
                f"{old_self_data_type} type of raw data.\n"
            )
            err_msg += (
                "Set free_raw_data=False when construct Dataset to avoid this" if was_none else "Freeing raw data"
            )
            _log_warning(err_msg)
        self.feature_name = self.get_feature_name()
        _log_warning(
            "Resetting categorical features.\n"
            "You can set new categorical features via ``set_categorical_feature`` method"
        )
        self.categorical_feature = "auto"
        self.pandas_categorical = None
        return self

    def _dump_text(self, filename: Union[str, Path]) -> "Dataset":
        """Save Dataset to a text file.

        This format cannot be loaded back in by Falcata, but is useful for debugging purposes.

        Parameters
        ----------
        filename : str or pathlib.Path
            Name of the output file.

        Returns
        -------
        self : Dataset
            Returns self.
        """
        _safe_call(
            _LIB.FLC_DatasetDumpText(
                self.construct()._handle,
                _c_str(str(filename)),
            )
        )
        return self


_CUDA_PREDICTOR_USABLE: Optional[bool] = None

# The cost model by which ``Booster.predict(device=None)`` chooses the predictor for a host numpy array of a
# ``device_type="cuda"`` model (``_auto_predict_on_cuda``): the constants' names, in the C API's order.
_AUTO_CUDA_COST_KEYS = (
    "cpu_s_per_split",
    "cpu_s_per_value",
    "gpu_load_s",
    "gpu_pack_s_per_tree",
    "gpu_call_s",
    "gpu_copy_bytes_per_s",
    "gpu_splits_per_s",
    "margin",
    "max_buffer_bytes",
    "max_free_fraction",
)


def _auto_cuda_cost_defaults() -> Dict[str, float]:
    """Return the core's cost constants for this host (``src/boosting/predict_device_router.hpp``)."""
    values = (ctypes.c_double * len(_AUTO_CUDA_COST_KEYS))()
    if environ.get("FALCATA_BUILD_DOC", "False") != "True":
        _safe_call(_LIB.FLC_GetAutoCudaCostDefaults(values))
    return {key: values[i] for i, key in enumerate(_AUTO_CUDA_COST_KEYS)}


_AUTO_CUDA_COST = _auto_cuda_cost_defaults()


def _device_values_to_numpy(values: Any) -> Any:
    """Copy a CUDA or MPS device array to NumPy and return anything else unchanged."""
    if _is_mps_tensor(values):
        return values.detach().cpu().numpy()
    if not hasattr(values, "__cuda_array_interface__"):
        return values
    if type(values).__module__.startswith("torch"):
        return values.detach().cpu().numpy()
    import cupy  # noqa: PLC0415

    return cupy.asnumpy(cupy.asarray(values))


def _numpy_to_device_of(values: np.ndarray, like: Any) -> Any:
    """Return host ``values`` as an array of the library and on the device of the prediction ``like``."""
    if isinstance(like, np.ndarray):
        return values
    if type(like).__module__.startswith("torch"):
        import torch  # noqa: PLC0415

        return torch.from_numpy(values).to(dtype=like.dtype, device=like.device)
    import cupy  # noqa: PLC0415

    with like.device:
        return cupy.asarray(values)


def _offset_argument(offset: Optional[Any], exposure: Optional[Any]) -> Tuple[Any, bool]:
    """Return the one given of ``offset`` and ``exposure``, and whether it is the exposure."""
    if offset is not None and exposure is not None:
        raise ValueError("Specify at most one of offset or exposure.")
    return (offset, False) if exposure is None else (exposure, True)


def _link_scale_offset(offset: Any, is_exposure: bool) -> np.ndarray:
    """Validate a prediction offset or exposure and return it on the link scale, in host memory."""
    values = np.asarray(_device_values_to_numpy(offset), dtype=np.float64).ravel()
    if not is_exposure:
        if not np.all(np.isfinite(values)):
            raise ValueError("offset must contain finite values.")
        return values
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError("exposure must contain finite strictly positive values.")
    return np.log(values)


def _add_link_offset(scores: Any, link_offset: np.ndarray) -> Any:
    """Add a link-scale offset, one value or one per row, to every output of ``scores``, where ``scores`` are."""
    n_rows = int(scores.shape[0])
    if link_offset.size not in (1, n_rows):
        raise ValueError(f"offset/exposure length ({link_offset.size}) must match number of rows ({n_rows}).")
    if link_offset.size == 1:
        return scores + float(link_offset[0])
    column = link_offset[:, None] if scores.ndim == 2 else link_offset
    return scores + _numpy_to_device_of(np.ascontiguousarray(column), scores)


def _device_values_like(values: Any, like: Any) -> Any:
    """Return ``values`` as a contiguous 1-D float64 array of the library and on the CUDA device of ``like``."""
    if not hasattr(values, "__cuda_array_interface__") and not type(values).__module__.startswith("torch"):
        values = np.ascontiguousarray(values, dtype=np.float64)  # torch takes no negative strides or foreign byte order
    if type(like).__module__.startswith("torch"):
        import torch  # noqa: PLC0415

        return torch.as_tensor(values, dtype=torch.float64, device=like.device).reshape(-1).contiguous()
    import cupy  # noqa: PLC0415

    with like.device:
        return cupy.ascontiguousarray(cupy.asarray(values, dtype=cupy.float64).ravel())


def _cuda_predictor_usable() -> bool:
    """Whether the native CUDA predictor can run here: a CUDA build, the NVIDIA driver and a device (checked once)."""
    global _CUDA_PREDICTOR_USABLE
    if _CUDA_PREDICTOR_USABLE is None:
        out = ctypes.c_int(0)
        _safe_call(_LIB.FLC_HasCUDAPredictor(ctypes.byref(out)))
        _CUDA_PREDICTOR_USABLE = bool(out.value)
    return _CUDA_PREDICTOR_USABLE


_METAL_PREDICTOR_USABLE: Optional[bool] = None


def _is_mps_tensor(data: Any) -> bool:
    """Return True if ``data`` is a PyTorch tensor residing on Apple Silicon MPS."""
    dev = getattr(data, "device", None)
    return dev is not None and getattr(dev, "type", None) == "mps"


def _has_metal_predictor() -> bool:
    """Whether the native Metal predictor can run here: a Metal build and a Metal device (checked once)."""
    global _METAL_PREDICTOR_USABLE
    if _METAL_PREDICTOR_USABLE is None:
        out = ctypes.c_int(0)
        _safe_call(_LIB.FLC_HasMetalPredictor(ctypes.byref(out)))
        _METAL_PREDICTOR_USABLE = bool(out.value)
    return _METAL_PREDICTOR_USABLE


def _resolve_device_type(device_type: Any) -> str:
    """Resolve and canonicalize ``device_type`` via native C API ``FLC_ResolveDeviceType``."""
    raw = "" if device_type is None else str(device_type)
    out_len = ctypes.c_int64(0)
    _safe_call(_LIB.FLC_ResolveDeviceType(_c_str(raw), ctypes.c_int64(0), ctypes.byref(out_len), None))
    buf = ctypes.create_string_buffer(int(out_len.value))
    _safe_call(_LIB.FLC_ResolveDeviceType(_c_str(raw), ctypes.c_int64(out_len.value), ctypes.byref(out_len), buf))
    return buf.value.decode("utf-8")


def _gpu_device_key(kwargs: Dict[str, Any]) -> int:
    """Return the ``gpu_device_id`` of a prediction's parameters, or -1 (the current device) when none is given."""
    for alias in _ConfigAliases.get("gpu_device_id"):
        if alias in kwargs:
            try:
                return int(kwargs[alias])
            except (TypeError, ValueError):
                return -1
    return -1


def _cpu_predict_threads(kwargs: Dict[str, Any]) -> int:
    """Return the threads the CPU predictor would use for a prediction with these parameters.

    OpenMP's default: OMP_NUM_THREADS, or this process's CPUs.
    """
    for alias in _ConfigAliases.get("num_threads"):
        if alias in kwargs:
            try:
                n = int(kwargs[alias])
            except (TypeError, ValueError):
                n = 0
            if n > 0:
                return n
    try:
        n = int(environ.get("OMP_NUM_THREADS", "").split(",")[0])
        if n > 0:
            return n
    except ValueError:
        pass
    sched_getaffinity = getattr(os, "sched_getaffinity", None)
    if sched_getaffinity is not None:
        return max(1, len(sched_getaffinity(0)))
    return max(1, os.cpu_count() or 1)


def _auto_cuda_estimate(
    *,
    nrow: int,
    ncol: int,
    in_itemsize: int,
    out_bytes_per_row: int,
    splits_per_row: float,
    free_device_bytes: float,
    num_trees: int,
    packed: bool,
    loaded: bool,
    threads: int,
) -> Dict[str, Any]:
    """Evaluate the native C++ auto-CUDA prediction cost model (``FLC_EvaluateAutoCudaCost``)."""
    cost_arr = (ctypes.c_double * 10)(*(float(_AUTO_CUDA_COST[k]) for k in _AUTO_CUDA_COST_KEYS))
    use_cuda = ctypes.c_int(0)
    diag = (ctypes.c_double * 5)()
    _safe_call(
        _LIB.FLC_EvaluateAutoCudaCost(
            ctypes.c_int64(nrow),
            ctypes.c_int32(ncol),
            ctypes.c_int(in_itemsize),
            ctypes.c_int64(out_bytes_per_row),
            ctypes.c_double(splits_per_row),
            ctypes.c_double(free_device_bytes),
            ctypes.c_int32(num_trees),
            ctypes.c_int(1 if packed else 0),
            ctypes.c_int(1 if loaded else 0),
            ctypes.c_int(threads),
            cost_arr,
            ctypes.byref(use_cuda),
            diag,
        )
    )
    return {
        "device": "cuda" if use_cuda.value != 0 else "cpu",
        "cpu_s": float(diag[0]),
        "cuda_s": float(diag[1]),
        "buffer_bytes": float(diag[2]),
        "free_device_bytes": float(diag[3]),
        "fits": bool(diag[4] != 0.0),
    }


_EMPTY_C_STR = ctypes.c_char_p(b"")
_DEVICE_TYPE_ALIASES_CACHE: List[Tuple[str, ...]] = []


def _get_device_type_aliases() -> Tuple[str, ...]:
    if not _DEVICE_TYPE_ALIASES_CACHE:
        _DEVICE_TYPE_ALIASES_CACHE.append(tuple(_ConfigAliases.get("device_type")))
    return _DEVICE_TYPE_ALIASES_CACHE[0]


def _cuda_array_parts(data: Any, cai: Dict[str, Any]) -> Tuple[Any, int, int, int, int, int, int, Dict[str, Any]]:
    """Read a 2-D ``__cuda_array_interface__`` array.

    Returns ``(array, pointer, dtype code, rows, cols, row stride, col stride, cai)``.
    The array is converted to float32 first when it is neither float32 nor float64 (CuPy and PyTorch only; the CPU
    predictor converts such inputs to float32 too). Strides are in elements.
    """
    if len(cai["shape"]) != 2:
        raise ValueError(f"A device array for prediction must be 2-dimensional, got shape {tuple(cai['shape'])}")
    typestr = cai["typestr"]
    if typestr[1:] not in ("f4", "f8"):
        if hasattr(data, "astype") and type(data).__module__.startswith("cupy"):
            data = data.astype("float32")
        elif type(data).__module__.startswith("torch"):
            data = data.float()
        else:
            raise TypeError(
                f"A device array for prediction must be float32 or float64 (got {typestr}); convert it first"
            )
        cai = data.__cuda_array_interface__
        typestr = cai["typestr"]
    itemsize = 4 if typestr[1:] == "f4" else 8
    nrow, ncol = map(int, cai["shape"])
    strides = cai.get("strides")
    if strides is None:
        row_stride, col_stride = ncol, 1
    else:
        if strides[0] % itemsize or strides[1] % itemsize:
            raise ValueError(f"Device array strides {tuple(strides)} are not multiples of the item size {itemsize}")
        row_stride, col_stride = strides[0] // itemsize, strides[1] // itemsize
    dtype_code = _C_API_DTYPE_FLOAT32 if itemsize == 4 else _C_API_DTYPE_FLOAT64
    return data, int(cai["data"][0]), dtype_code, nrow, ncol, row_stride, col_stride, cai


def _cuda_array_stream(data: Any, cai: Dict[str, Any]) -> int:
    """Return the stream a device array was written on: the interface's own, else the producer library's current one."""
    stream = cai.get("stream")
    if stream is not None:
        return int(stream)
    module = type(data).__module__
    if module.startswith("torch"):
        import torch  # noqa: PLC0415

        return int(torch.cuda.current_stream(data.device).cuda_stream)
    if module.startswith("cupy"):
        import cupy  # noqa: PLC0415

        return int(cupy.cuda.get_current_stream().ptr)
    return 0  # the legacy default stream, which waits for every blocking stream


def _empty_like_device(data: Any, shape: Tuple[int, ...], dtype: Any, data_ptr: Optional[int] = None) -> Any:
    """Allocate an uninitialized device array of the input's library (CuPy for other producers) on its device."""
    if type(data).__module__.startswith("torch"):
        import torch  # noqa: PLC0415

        return torch.empty(shape, dtype=torch.float64 if dtype == np.float64 else torch.int32, device=data.device)
    import cupy  # noqa: PLC0415

    if isinstance(data, cupy.ndarray):
        device = data.device
        if device.id == cupy.cuda.runtime.getDevice():
            return cupy.empty(shape, dtype=dtype)
        with device:
            return cupy.empty(shape, dtype=dtype)
    ptr = data_ptr if data_ptr is not None else int(data.__cuda_array_interface__["data"][0])
    with cupy.cuda.Device(_cuda_pointer_device(ptr)):
        return cupy.empty(shape, dtype=dtype)


def _cuda_pointer_device(ptr: int) -> int:
    import cupy  # noqa: PLC0415

    return int(cupy.cuda.runtime.pointerGetAttributes(ptr).device)


_FALCATA_CustomObjectiveFunction = Callable[
    [np.ndarray, Dataset],
    Tuple[np.ndarray, np.ndarray],
]
_FALCATA_CustomEvalFunction = Union[
    Callable[
        [np.ndarray, Dataset],
        _FALCATA_EvalFunctionResultType,
    ],
    Callable[
        [np.ndarray, Dataset],
        List[_FALCATA_EvalFunctionResultType],
    ],
]


def _decode_owned_utf8(out_str: ctypes.c_void_p, out_len: int) -> str:
    try:
        if out_len <= 0 or not out_str.value:
            return ""
        buf = (ctypes.c_char * out_len).from_address(out_str.value)
        return codecs.utf_8_decode(buf)[0]
    finally:
        _LIB.FLC_FreeOwnedBuffer(out_str)


def _refit_target_to_numpy(target: _FALCATA_LabelType) -> np.ndarray:
    """Convert one label vector, of any type that Dataset.set_label takes, to a float32 array."""
    if isinstance(target, pd_DataFrame):
        if len(target.columns) > 1:
            raise ValueError("DataFrame for label cannot have multiple columns")
        return np.ravel(_pandas_to_numpy(target, target_dtype=np.float32))
    if isinstance(target, (np.ndarray, pd_Series, list)):
        return _list_to_1d_numpy(data=target, dtype=np.float32, name="target")
    if not hasattr(target, "to_numpy") and _is_arrow_object(target):
        import pyarrow as pa  # noqa: PLC0415

        target = pa.chunked_array(target) if hasattr(target, "__arrow_c_stream__") else pa.array(target)
    if _is_arrow_object(target) and hasattr(target, "to_numpy"):
        try:
            target = target.to_numpy(zero_copy_only=False)  # booleans and nulls need a copy
        except (TypeError, ValueError):  # a ChunkedArray of older pyarrow, or another Arrow library
            target = target.to_numpy()
    return _list_to_1d_numpy(data=target, dtype=np.float32, name="target")


class Booster:
    """Booster in Falcata."""

    #: What the last prediction on the CUDA predictor held on the device and how it split a host input:
    #: ``model_device_bytes`` (the packed model, cached until the model changes), ``buffer_device_bytes`` (the
    #: call's input and output buffers), ``num_chunks`` and ``chunk_rows``. None before the first one.
    cuda_predict_stats: Optional[Dict[str, int]] = None

    def __init__(
        self,
        params: Optional[Dict[str, Any]] = None,
        train_set: Optional[Dataset] = None,
        model_file: Optional[Union[str, Path]] = None,
        model_str: Optional[str] = None,
        model_bin: Optional[bytes] = None,
    ):
        """Initialize the Booster.

        Parameters
        ----------
        params : dict or None, optional (default=None)
            Parameters for Booster.
        train_set : Dataset or None, optional (default=None)
            Training dataset.
        model_file : str, pathlib.Path or None, optional (default=None)
            Path to the model file.
        model_str : str or None, optional (default=None)
            Model will be loaded from this string.
        """
        self._handle = ctypes.c_void_p()
        self._fast_predict_cache: Dict[Tuple[int, int, int, int, bytes, int, int, int], _FastConfigHolder] = {}
        self._fast_predict_lock = Lock()
        self._network = False
        self._network_state: Optional[_NetworkState] = None
        self.__need_reload_eval_info = True
        self.__num_dataset = 0
        self._train_data_name = "training"
        self.__set_objective_to_none = False
        self._strict_params = False
        self.best_iteration = -1
        self.best_score: _FALCATA_BoosterBestScoreType = {}
        params = {} if params is None else deepcopy(params)
        if train_set is not None:
            # Training task
            if not isinstance(train_set, Dataset):
                raise TypeError(f"Training data should be Dataset instance, met {type(train_set).__name__}")
            # Validate parameters BEFORE network init, dataset bin construction, or GPU allocation.
            effective_params = {**(train_set.params or {}), **params} if train_set._handle is None else params
            self._strict_params = _validate_params_if_strict(effective_params)
            params = _choose_param_value(
                main_param_name="machines",
                params=params,
                default_value=None,
            )
            # if "machines" is given, assume user wants to do distributed learning, and set up network
            if params["machines"] is None:
                params.pop("machines", None)
            else:
                machines = params["machines"]
                if isinstance(machines, str):
                    num_machines_from_machine_list = len(machines.split(","))
                elif isinstance(machines, (list, set)):
                    num_machines_from_machine_list = len(machines)
                    machines = ",".join(machines)
                else:
                    raise ValueError("Invalid machines in params.")

                params = _choose_param_value(
                    main_param_name="num_machines",
                    params=params,
                    default_value=num_machines_from_machine_list,
                )
                params = _choose_param_value(
                    main_param_name="local_listen_port",
                    params=params,
                    default_value=12400,
                )
                self.set_network(
                    machines=machines,
                    local_listen_port=params["local_listen_port"],
                    listen_time_out=params.get("time_out", 120),
                    num_machines=params["num_machines"],
                )
            # construct booster object
            train_set.construct()
            # copy the parameters from train_set
            params.update(_strip_strict_keys(train_set.get_params()))
            params_str = _param_dict_to_str(params)
            self.__init_predictor = train_set._predictor
            if self.__init_predictor is None:
                _safe_call(
                    _LIB.FLC_BoosterCreate(
                        train_set._handle,
                        _c_str(params_str),
                        ctypes.byref(self._handle),
                    )
                )
            else:
                _safe_call(
                    _LIB.FLC_BoosterCreateContinued(
                        train_set._handle,
                        self.__init_predictor._handle,
                        _c_str(params_str),
                        ctypes.byref(self._handle),
                    )
                )
            # save reference to data
            self.train_set = train_set
            self.valid_sets: List[Dataset] = []
            self.name_valid_sets: List[str] = []
            self.__num_dataset = 1
            out_num_class = ctypes.c_int(0)
            _safe_call(
                _LIB.FLC_BoosterGetNumClasses(
                    self._handle,
                    ctypes.byref(out_num_class),
                )
            )
            self.__num_class = out_num_class.value
            # buffer for inner predict
            self.__inner_predict_buffer: List[Optional[np.ndarray]] = [None]
            self.__is_predicted_cur_iter = [False]
            self.__get_eval_info()
            self.pandas_categorical = train_set.pandas_categorical
            self.train_set_version = train_set.version
        elif model_file is not None:
            # Prediction task. Sniff the magic rather than trusting the
            # extension: a renamed model still loads.
            with open(model_file, "rb") as _f:
                _head = _f.read(4)
            if _head == _FALB_MAGIC:
                with open(model_file, "rb") as _f:
                    self.model_from_binary(_f.read())
                self.pandas_categorical = _load_pandas_categorical(file_name=model_file)
                if params:
                    _log_warning("Ignoring params argument, using parameters from model file.")
                self.params = self._get_loaded_param()
                return
            out_num_iterations = ctypes.c_int(0)
            _safe_call(
                _LIB.FLC_BoosterCreateFromModelfile(
                    _c_str(str(model_file)),
                    ctypes.byref(out_num_iterations),
                    ctypes.byref(self._handle),
                )
            )
            out_num_class = ctypes.c_int(0)
            _safe_call(
                _LIB.FLC_BoosterGetNumClasses(
                    self._handle,
                    ctypes.byref(out_num_class),
                )
            )
            self.__num_class = out_num_class.value
            self.pandas_categorical = _load_pandas_categorical(file_name=model_file)
            if params:
                _log_warning("Ignoring params argument, using parameters from model file.")
            params = self._get_loaded_param()
        elif model_str is not None:
            self.model_from_string(model_str)
            if params:
                _log_warning("Ignoring params argument, using parameters from model string.")
            params = self._get_loaded_param()
        elif model_bin is not None:
            self.model_from_binary(model_bin)
            if params:
                _log_warning("Ignoring params argument, using parameters from model bytes.")
            params = self._get_loaded_param()
        else:
            raise TypeError(
                "Need at least one training dataset or model file or model string "
                "or model bytes to create Booster instance"
            )
        self.params = params

    @classmethod
    def _from_handle(cls, handle: ctypes.c_void_p) -> "Booster":
        """Wrap an already-created native BoosterHandle (used by native importers)."""
        self = cls.__new__(cls)
        self._handle = handle
        self._fast_predict_cache = {}
        self._fast_predict_lock = Lock()
        self._network = False
        self._network_state = None
        self.__need_reload_eval_info = True
        self.__num_dataset = 0
        self._train_data_name = "training"
        self.__set_objective_to_none = False
        self.best_iteration = -1
        self.best_score = {}
        self.__inner_predict_buffer = []
        self.__is_predicted_cur_iter = []
        out_num_class = ctypes.c_int(0)
        try:
            _safe_call(
                _LIB.FLC_BoosterGetNumClasses(
                    handle,
                    ctypes.byref(out_num_class),
                )
            )
            self.__num_class = out_num_class.value
            self.pandas_categorical = None
            self.params = self._get_loaded_param()
        except Exception:
            self._handle = ctypes.c_void_p()
            _LIB.FLC_BoosterFree(handle)
            raise
        return self

    def _clear_fast_predict_cache(self) -> None:
        cache = getattr(self, "_fast_predict_cache", None)
        if cache:
            lock = getattr(self, "_fast_predict_lock", None)
            if lock is not None:
                with lock:
                    cache.clear()
            else:
                cache.clear()

    def __del__(self) -> None:
        try:
            self._clear_fast_predict_cache()
        except Exception:
            pass
        try:
            if self._network:
                self.free_network()
        except AttributeError:
            pass
        try:
            if self._handle is not None:
                _safe_call(_LIB.FLC_BoosterFree(self._handle))
        except AttributeError:
            pass

    def __copy__(self) -> "Booster":
        return self.__deepcopy__(None)

    def _clone_handle(self, start_iteration: int = 0, num_iteration: int = -1) -> ctypes.c_void_p:
        new_handle = ctypes.c_void_p()
        _safe_call(
            _LIB.FLC_BoosterClone(
                self._handle,
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                ctypes.byref(new_handle),
            )
        )
        return new_handle

    def _clone_in_place(
        self,
        start_iteration: int,
        num_iteration: int,
    ) -> "Booster":
        new_handle = self._clone_handle(
            start_iteration=start_iteration,
            num_iteration=num_iteration,
        )
        out_num_class = ctypes.c_int(0)
        try:
            _safe_call(_LIB.FLC_BoosterGetNumClasses(new_handle, ctypes.byref(out_num_class)))
        except Exception:
            _LIB.FLC_BoosterFree(new_handle)
            raise
        self._replace_model_handle(new_handle)
        self.__num_class = out_num_class.value
        self.pandas_categorical = deepcopy(self.pandas_categorical)
        return self

    def __deepcopy__(self, *args: Any, **kwargs: Any) -> "Booster":
        new_handle = self._clone_handle(start_iteration=0, num_iteration=-1)
        cloned = Booster._from_handle(new_handle)
        cloned.pandas_categorical = deepcopy(self.pandas_categorical)
        cloned.best_iteration = self.best_iteration
        cloned.best_score = deepcopy(self.best_score)
        return cloned

    def __getstate__(self) -> Dict[str, Any]:
        this = self.__dict__.copy()
        # A serialized model does not own this process's native network or FastConfig handles.
        this["_network"] = False
        this.pop("_network_state", None)
        this.pop("_fast_predict_cache", None)
        this.pop("_fast_predict_lock", None)
        handle = this["_handle"]
        this.pop("train_set", None)
        this.pop("valid_sets", None)
        this["_Booster__inner_predict_buffer"] = []
        this["_Booster__is_predicted_cur_iter"] = []
        this["_Booster__num_dataset"] = 0
        if handle is not None:
            # FALB/FLCC by default: same model, ~10x less to write and read (including linear trees
            # via kFlagHasLinearTrees and CompositeBoosting via FLCC). Opt out with
            # set_pickle_format("text") or FALCATA_PICKLE_FORMAT=text when the pickle must be
            # readable by stock LightGBM or older Falcata.
            if _PICKLE_FORMAT == "falb":
                # stats and diagnostics are not optional here: the text format
                # carries them, so leaving them out would make the choice of
                # pickle format change results. Without them split_gain comes
                # back zero, and feature_importance() -- which only counts
                # splits whose gain is positive -- reports zeros for a model
                # that predicts perfectly well.
                this["_handle"] = self._model_to_binary_payload(
                    num_iteration=-1, with_stats=True, with_diagnostics=True
                )
            else:
                this["_handle"] = self.model_to_string(num_iteration=-1)
        return this

    def __setstate__(self, state: Dict[str, Any]) -> None:
        # Accepts BOTH payloads, forever: text pickles predate the binary
        # format and must keep loading regardless of the current setting.
        model = state.get("_handle", state.get("handle", None))
        if model is not None:
            handle = ctypes.c_void_p()
            out_num_iterations = ctypes.c_int(0)
            if isinstance(model, bytes) and _is_falb(model):
                _safe_call(
                    _LIB.FLC_BoosterCreateFromBinary(
                        model,
                        ctypes.c_int64(len(model)),
                        ctypes.byref(out_num_iterations),
                        ctypes.byref(handle),
                    )
                )
            else:
                if isinstance(model, bytes):
                    model = model.decode("utf-8")
                _safe_call(
                    _LIB.FLC_BoosterLoadModelFromString(
                        _c_str(model),
                        ctypes.byref(out_num_iterations),
                        ctypes.byref(handle),
                    )
                )
            out_num_class = ctypes.c_int(0)
            try:
                _safe_call(_LIB.FLC_BoosterGetNumClasses(handle, ctypes.byref(out_num_class)))
            except Exception:
                _LIB.FLC_BoosterFree(handle)
                raise
            state["_handle"] = handle
            state["_Booster__num_class"] = out_num_class.value
        self.__dict__.update(state)
        self.__num_dataset = 0
        # Also discard ownership flags from pickles written by older versions.
        self._network = False
        self._network_state = None
        self._fast_predict_cache = {}
        self._fast_predict_lock = Lock()

    def _get_loaded_param(self) -> Dict[str, Any]:
        buffer_len = 1 << 20
        tmp_out_len = ctypes.c_int64(0)
        string_buffer = ctypes.create_string_buffer(buffer_len)
        ptr_string_buffer = ctypes.c_char_p(ctypes.addressof(string_buffer))
        _safe_call(
            _LIB.FLC_BoosterGetLoadedParam(
                self._handle,
                ctypes.c_int64(buffer_len),
                ctypes.byref(tmp_out_len),
                ptr_string_buffer,
            )
        )
        actual_len = tmp_out_len.value
        # if buffer length is not long enough, re-allocate a buffer
        if actual_len > buffer_len:
            string_buffer = ctypes.create_string_buffer(actual_len)
            ptr_string_buffer = ctypes.c_char_p(ctypes.addressof(string_buffer))
            _safe_call(
                _LIB.FLC_BoosterGetLoadedParam(
                    self._handle,
                    ctypes.c_int64(actual_len),
                    ctypes.byref(tmp_out_len),
                    ptr_string_buffer,
                )
            )
        return json.loads(string_buffer.value.decode("utf-8"))

    def free_dataset(self) -> "Booster":
        """Free Booster's Datasets.

        Returns
        -------
        self : Booster
            Booster without Datasets.
        """
        if self.__dict__.get("train_set") is not None:
            # The native training booster keeps pointers to its Datasets, which are freed with them: detach it
            # first by cloning the model in memory (as ``train()`` does with ``keep_training_booster=False``), so a
            # later update(), reset_parameter() or eval_train() fails cleanly instead of reading the freed Datasets.
            self._clone_in_place(start_iteration=0, num_iteration=-1)
        self._drop_datasets()
        return self

    def _drop_datasets(self) -> None:
        self.__dict__.pop("train_set", None)
        self.__dict__.pop("valid_sets", None)
        self.__dict__.pop("_feature_view_datasets", None)
        self.__num_dataset = 0

    def _free_buffer(self) -> "Booster":
        self.__inner_predict_buffer = []
        self.__is_predicted_cur_iter = []
        return self

    def _replace_model_handle(self, new_handle: ctypes.c_void_p) -> None:
        """Replace the native model and invalidate state tied to the old handle."""
        cache = getattr(self, "_fast_predict_cache", None)
        lock = getattr(self, "_fast_predict_lock", None)
        if lock is not None:
            with lock:
                if cache:
                    cache.clear()
                old_handle = self._handle
                self._handle = new_handle
        else:
            if cache:
                cache.clear()
            old_handle = self._handle
            self._handle = new_handle
        self._drop_datasets()
        self._free_buffer()
        if old_handle:
            _safe_call(_LIB.FLC_BoosterFree(old_handle))

    def set_network(
        self,
        machines: Union[List[str], Set[str], str],
        local_listen_port: int = 12400,
        listen_time_out: int = 120,
        num_machines: int = 1,
    ) -> "Booster":
        """Set the network configuration.

        The native network is shared by boosters on the calling thread. Each
        call initializes it, while repeated calls on this booster retain one
        ownership reference.

        Parameters
        ----------
        machines : list, set or str
            Names of machines.
        local_listen_port : int, optional (default=12400)
            TCP listen port for local machines.
        listen_time_out : int, optional (default=120)
            Socket time-out in minutes.
        num_machines : int, optional (default=1)
            The number of machines for distributed learning application.

        Returns
        -------
        self : Booster
            Booster with set network.
        """
        if isinstance(machines, (list, set)):
            machines = ",".join(machines)
        state = _get_network_state()
        if self._network and self._network_state is not state:
            self.free_network()
        with state.lock:
            # A cross-thread release may have happened after state lookup.
            if state.pending_free:
                _safe_call(_LIB.FLC_NetworkFree())
                state.pending_free = False
            acquired = not self._network
            if acquired:
                state.refcount += 1
                self._network_state = state
                self._network = True
            try:
                # Always initialize: peers may be starting a new distributed session.
                _safe_call(
                    _LIB.FLC_NetworkInit(
                        _c_str(machines),
                        ctypes.c_int(local_listen_port),
                        ctypes.c_int(listen_time_out),
                        ctypes.c_int(num_machines),
                    )
                )
                if num_machines > 1:
                    state.num_inits += 1
            except Exception:
                if acquired:
                    state.refcount -= 1
                    self._network = False
                    self._network_state = None
                raise
        return self

    def free_network(self) -> "Booster":
        """Release this booster's network ownership.

        The native network is freed after the last owner releases it. Repeated
        calls on a booster without network ownership have no effect. If released
        from another thread, native cleanup waits until the owning thread next
        accesses its network state or exits.

        Returns
        -------
        self : Booster
            Booster with freed network.
        """
        state = self._network_state
        if state is None:
            return self
        with state.lock:
            if self._network:
                if state.refcount == 1:
                    if getattr(_NETWORK_LOCAL, "state", None) is state:
                        _safe_call(_LIB.FLC_NetworkFree())
                    else:
                        # Native TLS cannot be freed from another thread. Defer
                        # until the owner thread next accesses its network state;
                        # native thread exit also releases its resources.
                        state.pending_free = True
                state.refcount -= 1
                self._network = False
                self._network_state = None
        return self

    def _trees_to_dataframe_from_dump(self) -> pd_DataFrame:
        """Fallback JSON-based dataframe export used for vector-leaf models."""

        def _is_split_node(tree: Dict[str, Any]) -> bool:
            return "split_index" in tree.keys()

        def create_node_record(
            tree: Dict[str, Any],
            node_depth: int = 1,
            tree_index: Optional[int] = None,
            feature_names: Optional[List[str]] = None,
            parent_node: Optional[str] = None,
        ) -> Dict[str, Any]:
            def _get_node_index(
                tree: Dict[str, Any],
                tree_index: Optional[int],
            ) -> str:
                tree_num = f"{tree_index}-" if tree_index is not None else ""
                is_split = _is_split_node(tree)
                node_type = "S" if is_split else "L"
                # if a single node tree it won't have `leaf_index` so return 0
                node_num = tree.get("split_index" if is_split else "leaf_index", 0)
                return f"{tree_num}{node_type}{node_num}"

            def _get_split_feature(
                *,
                tree: Dict[str, Any],
                feature_names: Optional[List[str]],
            ) -> Optional[str]:
                if _is_split_node(tree):
                    if feature_names is not None:
                        feature_name = feature_names[tree["split_feature"]]
                    else:
                        feature_name = tree["split_feature"]
                else:
                    feature_name = None
                return feature_name

            def _is_single_node_tree(tree: Dict[str, Any]) -> bool:
                # a 1-leaf tree's root carries no leaf_index (nor leaf_weight); a linear one
                # also carries leaf_const / leaf_features / leaf_coeff
                return not _is_split_node(tree) and "leaf_index" not in tree

            node: Dict[str, Union[int, str, None]] = OrderedDict()
            node["tree_index"] = tree_index
            node["node_depth"] = node_depth
            node["node_index"] = _get_node_index(tree, tree_index)
            node["left_child"] = None
            node["right_child"] = None
            node["parent_index"] = parent_node
            node["split_feature"] = _get_split_feature(tree=tree, feature_names=feature_names)
            node["split_gain"] = None
            node["threshold"] = None
            node["decision_type"] = None
            node["missing_direction"] = None
            node["missing_type"] = None
            node["value"] = None
            node["weight"] = None
            node["count"] = None

            if _is_split_node(tree):
                node["left_child"] = _get_node_index(tree["left_child"], tree_index)
                node["right_child"] = _get_node_index(tree["right_child"], tree_index)
                node["split_gain"] = tree["split_gain"]
                node["threshold"] = tree["threshold"]
                node["decision_type"] = tree["decision_type"]
                node["missing_direction"] = "left" if tree["default_left"] else "right"
                node["missing_type"] = tree["missing_type"]
                node["value"] = tree["internal_value"]
                node["weight"] = tree["internal_weight"]
                node["count"] = tree["internal_count"]
            else:
                node["value"] = tree["leaf_value"]
                if not _is_single_node_tree(tree):
                    node["weight"] = tree["leaf_weight"]
                    node["count"] = tree["leaf_count"]

            return node

        def tree_dict_to_node_list(
            tree: Dict[str, Any],
            node_depth: int = 1,
            tree_index: Optional[int] = None,
            feature_names: Optional[List[str]] = None,
            parent_node: Optional[str] = None,
        ) -> List[Dict[str, Any]]:
            node = create_node_record(
                tree=tree,
                node_depth=node_depth,
                tree_index=tree_index,
                feature_names=feature_names,
                parent_node=parent_node,
            )

            res = [node]

            if _is_split_node(tree):
                for child in ("left_child", "right_child"):
                    subtree_list = tree_dict_to_node_list(
                        tree=tree[child],
                        node_depth=node_depth + 1,
                        tree_index=tree_index,
                        feature_names=feature_names,
                        parent_node=node["node_index"],
                    )
                    res.extend(subtree_list)
            return res

        model_dict = self.dump_model()
        feature_names = model_dict["feature_names"]
        model_list = []
        for tree in model_dict["tree_info"]:
            model_list.extend(
                tree_dict_to_node_list(
                    tree=tree["tree_structure"], tree_index=tree["tree_index"], feature_names=feature_names
                )
            )

        return pd_DataFrame(model_list, columns=model_list[0].keys())

    def trees_to_dataframe(self) -> pd_DataFrame:
        """Parse the fitted model and return in an easy-to-read pandas DataFrame.

        The returned DataFrame has the following columns.

            - ``tree_index`` : int64, which tree a node belongs to. 0-based, so a value of ``6``, for example, means "this node is in the 7th tree".
            - ``node_depth`` : int64, how far a node is from the root of the tree. The root node has a value of ``1``, its direct children are ``2``, etc.
            - ``node_index`` : str, unique identifier for a node.
            - ``left_child`` : str, ``node_index`` of the child node to the left of a split. ``None`` for leaf nodes.
            - ``right_child`` : str, ``node_index`` of the child node to the right of a split. ``None`` for leaf nodes.
            - ``parent_index`` : str, ``node_index`` of this node's parent. ``None`` for the root node.
            - ``split_feature`` : str, name of the feature used for splitting. ``None`` for leaf nodes.
            - ``split_gain`` : float64, gain from adding this split to the tree. ``NaN`` for leaf nodes.
            - ``threshold`` : float64, value of the feature used to decide which side of the split a record will go down. ``NaN`` for leaf nodes.
            - ``decision_type`` : str, logical operator describing how to compare a value to ``threshold``.
              For example, ``split_feature = "Column_10", threshold = 15, decision_type = "<="`` means that
              records where ``Column_10 <= 15`` follow the left side of the split, otherwise follows the right side of the split. ``None`` for leaf nodes.
            - ``missing_direction`` : str, split direction that missing values should go to. ``None`` for leaf nodes.
            - ``missing_type`` : str, describes what types of values are treated as missing.
            - ``value`` : float64, predicted value for this leaf node, multiplied by the learning rate.
            - ``weight`` : float64 or int64, sum of Hessian (second-order derivative of objective), summed over observations that fall in this node.
            - ``count`` : int64, number of records in the training data that fall into this node.

        Returns
        -------
        result : pandas DataFrame
            Returns a pandas DataFrame of the parsed model.
        """
        if not PANDAS_INSTALLED:
            raise FalcataError(
                "This method cannot be run without pandas installed. "
                "You must install pandas and restart your session to use this method."
            )

        if self.num_trees() == 0:
            raise FalcataError("There are no trees in this Booster and thus nothing to parse")

        leaf_dim = self._leaf_value_dim()
        num_iteration = self.best_iteration
        out_num_nodes = ctypes.c_int64(0)
        out_node_index_buf_len = ctypes.c_int64(0)
        out_cat_threshold_buf_len = ctypes.c_int64(0)
        if leaf_dim > 1:
            out_leaf_dim = ctypes.c_int32(0)
            _safe_call(
                _LIB.FLC_BoosterGetTreesToDataFrameVectorSizes(
                    self._handle,
                    ctypes.c_int(0),
                    ctypes.c_int(num_iteration),
                    ctypes.byref(out_num_nodes),
                    ctypes.byref(out_node_index_buf_len),
                    ctypes.byref(out_cat_threshold_buf_len),
                    ctypes.byref(out_leaf_dim),
                )
            )
            leaf_dim = int(out_leaf_dim.value)
        else:
            _safe_call(
                _LIB.FLC_BoosterGetTreesToDataFrameSizes(
                    self._handle,
                    ctypes.c_int(0),
                    ctypes.c_int(num_iteration),
                    ctypes.byref(out_num_nodes),
                    ctypes.byref(out_node_index_buf_len),
                    ctypes.byref(out_cat_threshold_buf_len),
                )
            )
        num_nodes = out_num_nodes.value
        node_index_buf_len = out_node_index_buf_len.value
        cat_threshold_buf_len = out_cat_threshold_buf_len.value
        if num_nodes == 0:
            raise FalcataError("There are no trees in this Booster and thus nothing to parse")

        tree_index = np.empty(num_nodes, dtype=np.int64)
        node_depth = np.empty(num_nodes, dtype=np.int64)
        node_index_offsets = np.empty(num_nodes + 1, dtype=np.int64)
        node_index_buf = np.empty(node_index_buf_len, dtype=np.uint8)
        left_child_row = np.empty(num_nodes, dtype=np.int32)
        right_child_row = np.empty(num_nodes, dtype=np.int32)
        parent_row = np.empty(num_nodes, dtype=np.int32)
        split_feature_idx = np.empty(num_nodes, dtype=np.int32)
        split_gain = np.empty(num_nodes, dtype=np.float64)
        threshold = np.empty(num_nodes, dtype=np.float64)
        if cat_threshold_buf_len > 0:
            cat_offs_arr = np.empty(num_nodes + 1, dtype=np.int64)
            cat_buf_arr = np.empty(cat_threshold_buf_len, dtype=np.uint8)
            cat_threshold_offsets: Optional[np.ndarray] = cat_offs_arr
            cat_threshold_buf: Optional[np.ndarray] = cat_buf_arr
            cat_offsets_ptr = cat_offs_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
            cat_buf_ptr = cat_buf_arr.ctypes.data_as(ctypes.c_char_p)
        else:
            cat_threshold_offsets = None
            cat_threshold_buf = None
            cat_offsets_ptr = ctypes.POINTER(ctypes.c_int64)()
            cat_buf_ptr = ctypes.c_char_p(None)
        decision_type_code = np.empty(num_nodes, dtype=np.int8)
        missing_direction_code = np.empty(num_nodes, dtype=np.int8)
        missing_type_code = np.empty(num_nodes, dtype=np.int8)
        value = np.empty(num_nodes, dtype=np.float64)
        vec_values: Optional[np.ndarray] = np.empty((num_nodes, leaf_dim), dtype=np.float64) if leaf_dim > 1 else None
        weight = np.empty(num_nodes, dtype=np.float64)
        count = np.empty(num_nodes, dtype=np.int64)
        flags = ctypes.c_uint32(0)

        if vec_values is not None:
            _safe_call(
                _LIB.FLC_BoosterTreesToDataFrameVector(
                    self._handle,
                    ctypes.c_int(0),
                    ctypes.c_int(num_iteration),
                    ctypes.c_int64(num_nodes),
                    ctypes.c_int64(node_index_buf_len),
                    ctypes.c_int64(cat_threshold_buf_len),
                    ctypes.c_int32(leaf_dim),
                    tree_index.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    node_depth.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    node_index_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    node_index_buf.ctypes.data_as(ctypes.c_char_p),
                    left_child_row.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    right_child_row.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    parent_row.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    split_feature_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    split_gain.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    threshold.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    cat_offsets_ptr,
                    cat_buf_ptr,
                    decision_type_code.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                    missing_direction_code.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                    missing_type_code.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                    value.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    vec_values.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    weight.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    count.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    ctypes.byref(flags),
                )
            )
        else:
            _safe_call(
                _LIB.FLC_BoosterTreesToDataFrame(
                    self._handle,
                    ctypes.c_int(0),
                    ctypes.c_int(num_iteration),
                    ctypes.c_int64(num_nodes),
                    ctypes.c_int64(node_index_buf_len),
                    ctypes.c_int64(cat_threshold_buf_len),
                    tree_index.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    node_depth.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    node_index_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    node_index_buf.ctypes.data_as(ctypes.c_char_p),
                    left_child_row.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    right_child_row.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    parent_row.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    split_feature_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    split_gain.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    threshold.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    cat_offsets_ptr,
                    cat_buf_ptr,
                    decision_type_code.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                    missing_direction_code.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                    missing_type_code.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                    value.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    weight.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    count.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    ctypes.byref(flags),
                )
            )

        flag_bits = flags.value
        has_split = bool(flag_bits & _C_API_TREES_DF_FLAG_HAS_SPLIT)
        has_single_node = bool(flag_bits & _C_API_TREES_DF_FLAG_HAS_SINGLE_NODE_TREE)
        has_numeric_split = bool(flag_bits & _C_API_TREES_DF_FLAG_HAS_NUMERIC_SPLIT)
        has_categorical_split = bool(flag_bits & _C_API_TREES_DF_FLAG_HAS_CATEGORICAL_SPLIT)
        all_weights_int = bool(flag_bits & _C_API_TREES_DF_FLAG_ALL_WEIGHTS_INT)
        all_values_int = bool(flag_bits & _C_API_TREES_DF_FLAG_ALL_VALUES_INT)

        default_str_dtype: Any = pd_Series(["a"]).dtype
        use_arrow_str = getattr(default_str_dtype, "storage", None) == "pyarrow" and hasattr(
            default_str_dtype, "__from_arrow__"
        )
        pa: Any = None
        pc: Any = None
        if use_arrow_str:
            try:
                pa = importlib.import_module("pyarrow")
                pc = importlib.import_module("pyarrow.compute")
            except ImportError:
                use_arrow_str = False

        if vec_values is not None:
            vec_lists = vec_values.tolist()
            if not has_split:
                value_col: Any = vec_lists
            else:
                val_list = value.tolist()
                lc_list = left_child_row.tolist()
                value_col = [vec_lists[i] if lc_list[i] < 0 else val_list[i] for i in range(num_nodes)]
        else:
            value_col = value.astype(np.int64) if all_values_int else value

        if not has_split:
            if use_arrow_str:
                pa_node = pa.Array.from_buffers(
                    pa.large_string(),
                    num_nodes,
                    [None, pa.py_buffer(node_index_offsets), pa.py_buffer(node_index_buf)],
                )
                node_index_col: Any = default_str_dtype.__from_arrow__(pa_node)
            else:
                node_str = node_index_buf.tobytes().decode("ascii")
                off_list = node_index_offsets.tolist()
                node_index_col = [node_str[off_list[i] : off_list[i + 1]] for i in range(num_nodes)]

            return pd_DataFrame(
                {
                    "tree_index": tree_index,
                    "node_depth": node_depth,
                    "node_index": node_index_col,
                    "left_child": np.full(num_nodes, None, dtype=object),
                    "right_child": np.full(num_nodes, None, dtype=object),
                    "parent_index": np.full(num_nodes, None, dtype=object),
                    "split_feature": np.full(num_nodes, None, dtype=object),
                    "split_gain": np.full(num_nodes, None, dtype=object),
                    "threshold": np.full(num_nodes, None, dtype=object),
                    "decision_type": np.full(num_nodes, None, dtype=object),
                    "missing_direction": np.full(num_nodes, None, dtype=object),
                    "missing_type": np.full(num_nodes, None, dtype=object),
                    "value": value_col,
                    "weight": np.full(num_nodes, None, dtype=object),
                    "count": np.full(num_nodes, None, dtype=object),
                },
                copy=False,
            )

        feature_names = self.feature_name()
        weight_col: np.ndarray = weight.astype(np.int64) if (not has_single_node and all_weights_int) else weight
        if has_single_node:
            count_col: np.ndarray = count.astype(np.float64)
            count_col[count < 0] = np.nan
        else:
            count_col = count

        if use_arrow_str:
            data_buf = pa.py_buffer(node_index_buf)
            pa_node = pa.Array.from_buffers(
                pa.large_string(),
                num_nodes,
                [None, pa.py_buffer(node_index_offsets), data_buf],
            )
            valid_bits = np.full((num_nodes + 8) >> 3, 255, dtype=np.uint8)
            valid_bits[num_nodes >> 3] = 255 ^ (1 << (num_nodes & 7))
            off_n1 = np.empty(num_nodes + 2, dtype=np.int64)
            off_n1[: num_nodes + 1] = node_index_offsets
            off_n1[num_nodes + 1] = node_index_offsets[num_nodes]
            pa_node_n1 = pa.Array.from_buffers(
                pa.large_string(),
                num_nodes + 1,
                [pa.py_buffer(valid_bits), pa.py_buffer(off_n1), data_buf],
            )
            left_child_row[left_child_row < 0] = num_nodes
            right_child_row[right_child_row < 0] = num_nodes
            parent_row[parent_row < 0] = num_nodes
            node_index_col = default_str_dtype.__from_arrow__(pa_node)
            left_child_col: Any = default_str_dtype.__from_arrow__(
                pc.take(pa_node_n1, left_child_row, boundscheck=False)
            )
            right_child_col: Any = default_str_dtype.__from_arrow__(
                pc.take(pa_node_n1, right_child_row, boundscheck=False)
            )
            parent_index_col: Any = default_str_dtype.__from_arrow__(pc.take(pa_node_n1, parent_row, boundscheck=False))
            num_feat = len(feature_names)
            split_feature_idx[split_feature_idx < 0] = num_feat
            pa_feat_lookup = pa.array([*feature_names, None], type=pa.large_string())
            split_feature_col: Any = default_str_dtype.__from_arrow__(
                pc.take(pa_feat_lookup, split_feature_idx, boundscheck=False)
            )
            decision_type_col: Any = default_str_dtype.__from_arrow__(
                pc.take(pa.array([None, "<=", "=="], type=pa.large_string()), decision_type_code, boundscheck=False)
            )
            missing_direction_col: Any = default_str_dtype.__from_arrow__(
                pc.take(
                    pa.array([None, "right", "left"], type=pa.large_string()),
                    missing_direction_code,
                    boundscheck=False,
                )
            )
            missing_type_col: Any = default_str_dtype.__from_arrow__(
                pc.take(
                    pa.array([None, "None", "Zero", "NaN"], type=pa.large_string()),
                    missing_type_code,
                    boundscheck=False,
                )
            )
        else:
            node_str = node_index_buf.tobytes().decode("ascii")
            off_list = node_index_offsets.tolist()
            node_lookup = np.empty(num_nodes + 1, dtype=object)
            node_lookup[:num_nodes] = [node_str[off_list[i] : off_list[i + 1]] for i in range(num_nodes)]
            node_lookup[num_nodes] = None
            node_index_col = node_lookup[:num_nodes]
            left_child_col = node_lookup[left_child_row]
            right_child_col = node_lookup[right_child_row]
            parent_index_col = node_lookup[parent_row]
            feat_lookup = np.empty(len(feature_names) + 1, dtype=object)
            feat_lookup[:-1] = feature_names
            feat_lookup[-1] = None
            split_feature_col = feat_lookup[split_feature_idx]
            decision_type_col = np.array([None, "<=", "=="], dtype=object)[decision_type_code]
            missing_direction_col = np.array([None, "right", "left"], dtype=object)[missing_direction_code]
            missing_type_col = np.array([None, "None", "Zero", "NaN"], dtype=object)[missing_type_code]

        threshold_col: Any
        if not has_categorical_split:
            threshold_col = threshold
        elif not has_numeric_split:
            if use_arrow_str:
                if cat_threshold_buf_len > 0 and cat_threshold_offsets is not None and cat_threshold_buf is not None:
                    cat_valid = np.packbits(decision_type_code == 2, bitorder="little")
                    pa_thr = pa.Array.from_buffers(
                        pa.large_string(),
                        num_nodes,
                        [pa.py_buffer(cat_valid), pa.py_buffer(cat_threshold_offsets), pa.py_buffer(cat_threshold_buf)],
                    )
                    threshold_col = default_str_dtype.__from_arrow__(pa_thr)
                else:
                    threshold_col = default_str_dtype.__from_arrow__(
                        pc.take(
                            pa.array([None, None, ""], type=pa.large_string()),
                            decision_type_code,
                            boundscheck=False,
                        )
                    )
            else:
                threshold_col = np.full(num_nodes, None, dtype=object)
                cat_rows = np.flatnonzero(decision_type_code == 2)
                if cat_threshold_buf_len > 0 and cat_threshold_offsets is not None and cat_threshold_buf is not None:
                    cat_str = cat_threshold_buf.tobytes().decode("ascii")
                    cat_offs = cat_threshold_offsets
                    threshold_col[cat_rows] = [cat_str[cat_offs[i] : cat_offs[i + 1]] for i in cat_rows.tolist()]
                else:
                    threshold_col[cat_rows] = ""
        else:
            threshold_col = np.full(num_nodes, None, dtype=object)
            num_mask = decision_type_code == 1
            threshold_col[num_mask] = threshold[num_mask]
            cat_rows = np.flatnonzero(decision_type_code == 2)
            if cat_threshold_buf_len > 0 and cat_threshold_offsets is not None and cat_threshold_buf is not None:
                cat_str = cat_threshold_buf.tobytes().decode("ascii")
                cat_offs = cat_threshold_offsets
                threshold_col[cat_rows] = [cat_str[cat_offs[i] : cat_offs[i + 1]] for i in cat_rows.tolist()]
            else:
                threshold_col[cat_rows] = ""

        return pd_DataFrame(
            {
                "tree_index": tree_index,
                "node_depth": node_depth,
                "node_index": node_index_col,
                "left_child": left_child_col,
                "right_child": right_child_col,
                "parent_index": parent_index_col,
                "split_feature": split_feature_col,
                "split_gain": split_gain,
                "threshold": threshold_col,
                "decision_type": decision_type_col,
                "missing_direction": missing_direction_col,
                "missing_type": missing_type_col,
                "value": value_col,
                "weight": weight_col,
                "count": count_col,
            },
            copy=False,
        )

    def set_train_data_name(self, name: str) -> "Booster":
        """Set the name to the training Dataset.

        Parameters
        ----------
        name : str
            Name for the training Dataset.

        Returns
        -------
        self : Booster
            Booster with set training Dataset name.
        """
        self._train_data_name = name
        return self

    def add_valid(self, data: Dataset, name: str) -> "Booster":
        """Add validation data.

        Parameters
        ----------
        data : Dataset
            Validation data.
        name : str
            Name of validation data.

        Returns
        -------
        self : Booster
            Booster with set validation data.
        """
        if not isinstance(data, Dataset):
            raise TypeError(f"Validation data should be Dataset instance, met {type(data).__name__}")
        if data._predictor is not self.__init_predictor:
            raise FalcataError("Add validation data failed, you should use same predictor for these data")
        _safe_call(
            _LIB.FLC_BoosterAddValidData(
                self._handle,
                data.construct()._handle,
            )
        )
        self.valid_sets.append(data)
        self.name_valid_sets.append(name)
        self.__num_dataset += 1
        self.__inner_predict_buffer.append(None)
        self.__is_predicted_cur_iter.append(False)
        return self

    def _outputs_class_shares(self) -> bool:
        """Whether the raw outputs are class shares, as in a multiclass random forest."""
        out = ctypes.c_int(0)
        _safe_call(_LIB.FLC_BoosterOutputsClassShares(self._handle, ctypes.byref(out)))
        return bool(out.value)

    def _leaf_value_dim(self) -> int:
        """Get the number of values stored per leaf; > 1 marks a vector-leaf model."""
        out = ctypes.c_int(0)
        _safe_call(
            _LIB.FLC_BoosterGetLeafValueDim(
                self._handle,
                ctypes.byref(out),
            )
        )
        return out.value

    def reset_parameter(self, params: Dict[str, Any]) -> "Booster":
        """Reset parameters of Booster.

        Parameters
        ----------
        params : dict
            New parameters for Booster.

        Returns
        -------
        self : Booster
            Booster with new parameters.
        """
        self._strict_params = _validate_params_if_strict(
            params, inherited_strict=getattr(self, "_strict_params", False)
        )
        params_str = _param_dict_to_str(params)
        if params_str:
            _safe_call(
                _LIB.FLC_BoosterResetParameter(
                    self._handle,
                    _c_str(params_str),
                )
            )
            self._clear_fast_predict_cache()
            # Refresh cached output count when a pre-training ordinal_cdf threshold reset changes num_class.
            out_num_class = ctypes.c_int(0)
            _safe_call(_LIB.FLC_BoosterGetNumClasses(self._handle, ctypes.byref(out_num_class)))
            if out_num_class.value != self.__num_class:
                self.__num_class = out_num_class.value
                self.__inner_predict_buffer = [None] * self.__num_dataset
                self.__is_predicted_cur_iter = [False] * self.__num_dataset
            # a reset can rebuild the metrics (objective, eval_at, ...), changing their number and names
            self.__need_reload_eval_info = True
        self.params.update(params)
        return self

    def set_row_mult(self, row_mult: Optional[np.ndarray]) -> "Booster":
        """Set or clear a 1-byte-per-row ``uint8`` sample multiplicity vector on this Booster.

        Parameters
        ----------
        row_mult : numpy 1-D array of uint8/int/bool, or None
            Per-row integer multiplicities in ``[0, 255]`` matching the training dataset length:
            ``0`` excludes the row, ``1`` includes it 1x, and ``2..255`` replicates its gradient
            and hessian with zero data copying. Pass ``None`` to clear.

        Returns
        -------
        self : Booster
            Booster with updated row multiplicities.
        """
        if row_mult is None:
            _safe_call(
                _LIB.FLC_BoosterSetRowMult(
                    self._handle,
                    ctypes.POINTER(ctypes.c_uint8)(),
                    ctypes.c_int32(0),
                )
            )
            return self
        arr = np.asarray(row_mult)
        if arr.ndim != 1:
            raise ValueError(f"row_mult must be a 1-D array, got shape {arr.shape}")
        if arr.shape[0] > 0x7FFFFFFF:
            raise ValueError(f"row_mult length ({arr.shape[0]}) exceeds int32 maximum")
        if arr.dtype == np.bool_:
            arr_u8 = np.ascontiguousarray(arr, dtype=np.uint8)
        elif arr.dtype == np.uint8:
            arr_u8 = np.ascontiguousarray(arr)
        elif np.issubdtype(arr.dtype, np.integer):
            if arr.size > 0 and (int(arr.min()) < 0 or int(arr.max()) > 255):
                raise ValueError(f"row_mult entries must lie in [0, 255], got [{int(arr.min())}, {int(arr.max())}]")
            arr_u8 = np.ascontiguousarray(arr, dtype=np.uint8)
        else:
            raise ValueError(f"row_mult must have integer or bool dtype, got {arr.dtype}")
        _safe_call(
            _LIB.FLC_BoosterSetRowMult(
                self._handle,
                arr_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_int32(arr_u8.shape[0]),
            )
        )
        return self

    def set_feature_views(self, datasets: Optional[Iterable[Dataset]]) -> "Booster":
        """Attach or clear aligned training Dataset views for per-tree rotating Ordered Target Statistics.

        When ``M`` aligned training ``Dataset`` views are attached (for example, produced by
        :meth:`CatCTRPool.fit_ordered_datasets`), boosting iteration ``t`` grows its tree on
        ``datasets[t % M]`` while keeping accumulated training and validation scores intact
        (no re-scoring of prior trees). Pass ``None`` or an empty iterable to clear.

        Parameters
        ----------
        datasets : iterable of Dataset, or None
            Sequence of bin-aligned training ``Dataset`` views (constructed with
            ``reference=datasets[0]``). Pass ``None`` or ``[]`` to clear rotating views.

        Returns
        -------
        self : Booster
            Booster with updated rotating feature views.
        """
        if datasets is None:
            _safe_call(
                _LIB.FLC_BoosterSetFeatureViews(
                    self._handle,
                    ctypes.POINTER(ctypes.c_void_p)(),
                    ctypes.c_int32(0),
                )
            )
            self._feature_view_datasets: List[Dataset] = []
            return self
        views = list(datasets)
        if not views:
            _safe_call(
                _LIB.FLC_BoosterSetFeatureViews(
                    self._handle,
                    ctypes.POINTER(ctypes.c_void_p)(),
                    ctypes.c_int32(0),
                )
            )
            self._feature_view_datasets = []
            return self
        handles = (ctypes.c_void_p * len(views))()
        for i, ds in enumerate(views):
            if not isinstance(ds, Dataset):
                raise TypeError(
                    f"Every element in feature_views must be a Dataset instance, got '{type(ds).__name__}' at index {i}."
                )
            ds_handle = ds.construct()._handle
            if ds_handle is None:
                raise FalcataError(f"feature_views[{i}] has a null Dataset handle.")
            handles[i] = ds_handle
        _safe_call(
            _LIB.FLC_BoosterSetFeatureViews(
                self._handle,
                handles,
                ctypes.c_int32(len(views)),
            )
        )
        # Keep strong Python references so GC never frees Datasets while native C++ holds pointers.
        self._feature_view_datasets = views
        return self

    def update(
        self,
        train_set: Optional[Dataset] = None,
        fobj: Optional[_FALCATA_CustomObjectiveFunction] = None,
    ) -> bool:
        """Update Booster for one iteration.

        Parameters
        ----------
        train_set : Dataset or None, optional (default=None)
            Training data.
            If None, last training data is used.
        fobj : callable or None, optional (default=None)
            Customized objective function.
            Should accept two parameters: preds, train_data,
            and return (grad, hess).

                preds : numpy 1-D array or numpy 2-D array (for multi-class task)
                    The predicted values.
                    Predicted values are returned before any transformation,
                    e.g. they are raw margin instead of probability of positive class for binary task.
                train_data : Dataset
                    The training dataset.
                grad : numpy 1-D array or numpy 2-D array (for multi-class task)
                    The value of the first order derivative (gradient) of the loss
                    with respect to the elements of preds for each sample point.
                hess : numpy 1-D array or numpy 2-D array (for multi-class task)
                    The value of the second order derivative (Hessian) of the loss
                    with respect to the elements of preds for each sample point.

            For multi-class task, preds are numpy 2-D array of shape = [n_samples, n_classes],
            and grad and hess should be returned in the same format.

        Returns
        -------
        produced_empty_tree : bool
            ``True`` if the tree(s) produced by this iteration did not have any splits.
            This usually means that training is "finished" (calling ``update()`` again
            will not change the model's predictions). However, that is not always the
            case. For example, if you have added any randomness (like column sampling by
            setting ``feature_fraction_bynode < 1.0``), it is possible that another call
            to ``update()`` would produce a non-empty tree.
        """
        # need reset training data
        if train_set is None and self.train_set_version != self.train_set.version:
            train_set = self.train_set
            is_the_same_train_set = False
        else:
            is_the_same_train_set = train_set is self.train_set and self.train_set_version == train_set.version
        if train_set is not None and not is_the_same_train_set:
            if not isinstance(train_set, Dataset):
                raise TypeError(f"Training data should be Dataset instance, met {type(train_set).__name__}")
            if train_set._predictor is not self.__init_predictor:
                raise FalcataError("Replace training data failed, you should use same predictor for these data")
            _safe_call(
                _LIB.FLC_BoosterResetTrainingData(
                    self._handle,
                    train_set.construct()._handle,
                )
            )
            self._clear_fast_predict_cache()
            # The native reset checks alignment against the previous Dataset.
            # Keep its Python owner alive and commit bookkeeping only on success.
            # C++ ResetTrainingData clears feature_view_datasets_ only when train_data changes.
            if train_set is not self.train_set:
                self._feature_view_datasets = []
            self.train_set = train_set
            self.__inner_predict_buffer[0] = None
            self.train_set_version = self.train_set.version
        produced_empty_tree = ctypes.c_int(0)
        if fobj is None:
            if self.__set_objective_to_none:
                raise FalcataError("Cannot update due to null objective function.")
            _safe_call(
                _LIB.FLC_BoosterUpdateOneIter(
                    self._handle,
                    ctypes.byref(produced_empty_tree),
                )
            )
            self._clear_fast_predict_cache()
            self.__is_predicted_cur_iter = [False for _ in range(self.__num_dataset)]
            return produced_empty_tree.value == 1
        else:
            if int(self.params.get("trees_per_gradient", 1)) > 1:
                # before the objective is reset below, so that a refusal leaves the booster as it was
                raise FalcataError("trees_per_gradient > 1 is not supported with a custom objective")
            if not self.__set_objective_to_none:
                self.reset_parameter({"objective": "none"}).__set_objective_to_none = True
            grad, hess = fobj(self.__inner_predict(data_idx=0), self.train_set)
            return self.__boost(grad=grad, hess=hess)

    def _sync_train_set_if_needed(self) -> None:
        """Reset native training data if the attached Dataset's version changed."""
        if self.train_set_version != self.train_set.version:
            train_set = self.train_set
            if not isinstance(train_set, Dataset):
                raise TypeError(f"Training data should be Dataset instance, met {type(train_set).__name__}")
            if train_set._predictor is not self.__init_predictor:
                raise FalcataError("Replace training data failed, you should use same predictor for these data")
            _safe_call(
                _LIB.FLC_BoosterResetTrainingData(
                    self._handle,
                    train_set.construct()._handle,
                )
            )
            self._clear_fast_predict_cache()
            self.train_set = train_set
            self.__inner_predict_buffer[0] = None
            self.train_set_version = self.train_set.version

    def _check_can_update_builtin(self) -> None:
        self._sync_train_set_if_needed()
        if self.__set_objective_to_none:
            raise FalcataError("Cannot update due to null objective function.")

    def _mark_updated(self) -> None:
        self._clear_fast_predict_cache()
        self.__is_predicted_cur_iter = [False for _ in range(self.__num_dataset)]

    def _get_num_inner_eval(self) -> int:
        self.__get_eval_info()
        return self.__num_inner_eval

    def _update_many(
        self,
        num_iters: int,
        *,
        stop_on_empty_tree: bool = False,
    ) -> Tuple[int, bool]:
        """Update Booster for multiple iterations inside C++ (built-in objective only)."""
        if num_iters < 0:
            raise ValueError(f"num_iters must be non-negative, got {num_iters}")
        self._sync_train_set_if_needed()
        if self.__set_objective_to_none:
            raise FalcataError("Cannot update due to null objective function.")
        completed_iters = ctypes.c_int(0)
        produced_empty_tree = ctypes.c_int(0)
        try:
            _safe_call(
                _LIB.FLC_BoosterUpdateManyIters(
                    self._handle,
                    ctypes.c_int(num_iters),
                    ctypes.c_int(1 if stop_on_empty_tree else 0),
                    ctypes.byref(completed_iters),
                    ctypes.byref(produced_empty_tree),
                )
            )
        finally:
            if num_iters > 0:
                self._clear_fast_predict_cache()
                self.__is_predicted_cur_iter = [False for _ in range(self.__num_dataset)]
        return completed_iters.value, produced_empty_tree.value == 1

    def _get_eval_metadata(
        self,
        *,
        include_train: bool,
    ) -> Tuple[List[int], List[Tuple[str, str, bool]]]:
        """Return C++ dataset indices and per-slot (dataset_name, metric_name, higher_better) metadata."""
        self.__get_eval_info()
        data_indices: List[int] = []
        data_names: List[str] = []
        if include_train:
            data_indices.append(0)
            data_names.append(self._train_data_name)
        for i in range(1, self.__num_dataset):
            data_indices.append(i)
            data_names.append(self.name_valid_sets[i - 1])
        slot_meta: List[Tuple[str, str, bool]] = [
            (ds_name, self.__name_inner_eval[m], self.__higher_better_inner_eval[m])
            for ds_name in data_names
            for m in range(self.__num_inner_eval)
        ]
        return data_indices, slot_meta

    def _update_many_with_eval(
        self,
        *,
        num_iters: int,
        init_iteration: int,
        start_step: int,
        total_iters: int,
        eval_freq: int,
        eval_data_indices: np.ndarray,
        stopping_rounds: int,
        min_iterations: int,
        early_stop_active: Optional[np.ndarray],
        higher_better: Optional[np.ndarray],
        min_delta: Optional[np.ndarray],
        es_has_best: Optional[ctypes.c_int],
        es_best_score: Optional[np.ndarray],
        es_best_iter: Optional[np.ndarray],
        es_evals_since_best: Optional[np.ndarray],
        es_best_score_rows: Optional[np.ndarray],
        out_eval_results: Optional[np.ndarray],
        out_last_eval_results: Optional[np.ndarray],
    ) -> Tuple[int, int, int, int]:
        """Run multiple boosting iterations with built-in evaluation and optional early stopping inside C++."""
        self._sync_train_set_if_needed()
        if self.__set_objective_to_none:
            raise FalcataError("Cannot update due to null objective function.")
        null_int_p = ctypes.POINTER(ctypes.c_int)()
        null_int8_p = ctypes.POINTER(ctypes.c_int8)()
        null_double_p = ctypes.POINTER(ctypes.c_double)()

        eval_indices_ptr = (
            eval_data_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int)) if len(eval_data_indices) > 0 else null_int_p
        )
        completed_iters = ctypes.c_int(0)
        num_evals = ctypes.c_int(0)
        stop_reason = ctypes.c_int(0)
        winning_slot = ctypes.c_int(-1)
        try:
            _safe_call(
                _LIB.FLC_BoosterUpdateManyItersWithEval(
                    self._handle,
                    ctypes.c_int(num_iters),
                    ctypes.c_int(init_iteration),
                    ctypes.c_int(start_step),
                    ctypes.c_int(total_iters),
                    ctypes.c_int(eval_freq),
                    ctypes.c_int(len(eval_data_indices)),
                    eval_indices_ptr,
                    ctypes.c_int(stopping_rounds),
                    ctypes.c_int(min_iterations),
                    early_stop_active.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))
                    if early_stop_active is not None
                    else null_int8_p,
                    higher_better.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))
                    if higher_better is not None
                    else null_int8_p,
                    min_delta.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                    if min_delta is not None
                    else null_double_p,
                    ctypes.byref(es_has_best) if es_has_best is not None else null_int_p,
                    es_best_score.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                    if es_best_score is not None
                    else null_double_p,
                    es_best_iter.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
                    if es_best_iter is not None
                    else null_int_p,
                    es_evals_since_best.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
                    if es_evals_since_best is not None
                    else null_int_p,
                    es_best_score_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                    if es_best_score_rows is not None
                    else null_double_p,
                    ctypes.byref(completed_iters),
                    ctypes.byref(num_evals),
                    ctypes.byref(stop_reason),
                    ctypes.byref(winning_slot),
                    out_eval_results.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                    if out_eval_results is not None
                    else null_double_p,
                    out_last_eval_results.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                    if out_last_eval_results is not None
                    else null_double_p,
                )
            )
        finally:
            if num_iters > 0:
                self._clear_fast_predict_cache()
                self.__is_predicted_cur_iter = [False for _ in range(self.__num_dataset)]
        return completed_iters.value, num_evals.value, stop_reason.value, winning_slot.value

    def __boost(
        self,
        *,
        grad: np.ndarray,
        hess: np.ndarray,
    ) -> bool:
        """Boost Booster for one iteration with customized gradient statistics.

        .. note::

            Score is returned before any transformation,
            e.g. it is raw margin instead of probability of positive class for binary task.
            For multi-class task, score are numpy 2-D array of shape = [n_samples, n_classes],
            and grad and hess should be returned in the same format.

        Parameters
        ----------
        grad : numpy 1-D array or numpy 2-D array (for multi-class task)
            The value of the first order derivative (gradient) of the loss
            with respect to the elements of score for each sample point.
        hess : numpy 1-D array or numpy 2-D array (for multi-class task)
            The value of the second order derivative (Hessian) of the loss
            with respect to the elements of score for each sample point.

        Returns
        -------
        produced_empty_tree : bool
            ``True`` if the tree(s) produced by this iteration did not have any splits.
            This usually means that training is "finished" (calling ``__boost()`` again
            will not change the model's predictions). However, that is not always the
            case. For example, if you have added any randomness (like column sampling by
            setting ``feature_fraction_bynode < 1.0``), it is possible that another call
            to ``__boost()`` would produce a non-empty tree.
        """
        if self.__num_class > 1:
            grad = grad.ravel(order="F")
            hess = hess.ravel(order="F")
        grad = _list_to_1d_numpy(data=grad, dtype=np.float32, name="gradient")
        hess = _list_to_1d_numpy(data=hess, dtype=np.float32, name="hessian")
        assert grad.flags.c_contiguous
        assert hess.flags.c_contiguous
        if len(grad) != len(hess):
            raise ValueError(f"Lengths of gradient ({len(grad)}) and Hessian ({len(hess)}) don't match")
        num_train_data = self.train_set.num_data()
        if len(grad) != num_train_data * self.__num_class:
            raise ValueError(
                f"Lengths of gradient ({len(grad)}) and Hessian ({len(hess)}) "
                f"don't match training data length ({num_train_data}) * "
                f"number of models per one iteration ({self.__num_class})"
            )
        produced_empty_tree = ctypes.c_int(0)
        _safe_call(
            _LIB.FLC_BoosterUpdateOneIterCustom(
                self._handle,
                grad.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                hess.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(produced_empty_tree),
            )
        )
        self._clear_fast_predict_cache()
        self.__is_predicted_cur_iter = [False for _ in range(self.__num_dataset)]
        return produced_empty_tree.value == 1

    def rollback_one_iter(self) -> "Booster":
        """Rollback one iteration.

        Returns
        -------
        self : Booster
            Booster with rolled back one iteration.
        """
        _safe_call(_LIB.FLC_BoosterRollbackOneIter(self._handle))
        self._clear_fast_predict_cache()
        self.__is_predicted_cur_iter = [False for _ in range(self.__num_dataset)]
        return self

    @staticmethod
    def _validate_c_int_iteration(target_iteration: int) -> ctypes.c_int:
        if isinstance(target_iteration, bool) or not isinstance(target_iteration, (int, np.integer)):
            raise TypeError(f"target_iteration must be an int, got {type(target_iteration).__name__}")
        val = int(target_iteration)
        if val < -(1 << 31) or val > (1 << 31) - 1:
            raise OverflowError(f"target_iteration out of 32-bit signed integer range: {val}")
        return ctypes.c_int(val)

    def rollback_to_iteration(self, target_iteration: int) -> "Booster":
        """Rollback to a specific total iteration count, restoring exact tree scales and rebuilding scores once.

        Parameters
        ----------
        target_iteration : int
            Target total iteration count to keep (must be >= 0 and >= initial ``init_model`` iterations).

        Returns
        -------
        self : Booster
            Booster rolled back to ``target_iteration``.
        """
        c_target = self._validate_c_int_iteration(target_iteration)
        _safe_call(_LIB.FLC_BoosterRollbackToIteration(self._handle, c_target))
        self._clear_fast_predict_cache()
        self.__is_predicted_cur_iter = [False for _ in range(self.__num_dataset)]
        return self

    def _needs_prefix_rollback(self, target_iteration: int) -> bool:
        """Return True if keeping iterations past ``target_iteration`` alters predictions or objective state."""
        c_target = self._validate_c_int_iteration(target_iteration)
        needed = ctypes.c_int(0)
        _safe_call(_LIB.FLC_BoosterNeedsPrefixRollback(self._handle, c_target, ctypes.byref(needed)))
        return needed.value != 0

    def current_iteration(self) -> int:
        """Get the index of the current iteration.

        Returns
        -------
        cur_iter : int
            The index of the current iteration.
        """
        out_cur_iter = ctypes.c_int(0)
        _safe_call(
            _LIB.FLC_BoosterGetCurrentIteration(
                self._handle,
                ctypes.byref(out_cur_iter),
            )
        )
        return out_cur_iter.value

    def oob_stop_iterations(self) -> np.ndarray:
        """Get when ``oob_early_stopping_window`` stopped each output (target) of the model.

        The values are not part of saved model files.

        Returns
        -------
        iterations : numpy 1-D array of int
            For each output, the number of iterations of the model when it stopped, or 0 if it has not stopped.
            Empty if ``oob_early_stopping_window`` is 0.
        """
        out_len = ctypes.c_int(0)
        _safe_call(_LIB.FLC_BoosterGetOOBStopIterations(self._handle, ctypes.c_int(0), ctypes.byref(out_len), None))
        iterations = np.zeros(out_len.value, dtype=np.intc)
        if out_len.value > 0:
            _safe_call(
                _LIB.FLC_BoosterGetOOBStopIterations(
                    self._handle,
                    ctypes.c_int(out_len.value),
                    ctypes.byref(out_len),
                    iterations.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                )
            )
        return iterations

    def num_model_per_iteration(self) -> int:
        """Get number of models per iteration.

        Returns
        -------
        model_per_iter : int
            The number of models per iteration.
        """
        model_per_iter = ctypes.c_int(0)
        _safe_call(
            _LIB.FLC_BoosterNumModelPerIteration(
                self._handle,
                ctypes.byref(model_per_iter),
            )
        )
        return model_per_iter.value

    def num_trees(self) -> int:
        """Get number of weak sub-models.

        Returns
        -------
        num_trees : int
            The number of weak sub-models.
        """
        num_trees = ctypes.c_int(0)
        _safe_call(
            _LIB.FLC_BoosterNumberOfTotalModel(
                self._handle,
                ctypes.byref(num_trees),
            )
        )
        return num_trees.value

    @property
    def negbin_dispersion(self) -> Optional[float]:
        """Return the Negative Binomial size/dispersion parameter ``r`` if trained with ``negative_binomial``, else ``None``."""
        model_str = self.model_to_string(num_iteration=0)
        for line in model_str.splitlines():
            if line.startswith("objective="):
                tokens = line[len("objective=") :].split()
                if tokens and tokens[0] == "negative_binomial":
                    for tok in tokens[1:]:
                        if tok.startswith("dispersion:"):
                            try:
                                return float(tok.split(":", 1)[1])
                            except ValueError:
                                return None
                return None
        return None

    def upper_bound(self) -> float:
        """Get upper bound value of a model.

        Returns
        -------
        upper_bound : float
            Upper bound value of the model.
        """
        ret = ctypes.c_double(0)
        _safe_call(
            _LIB.FLC_BoosterGetUpperBoundValue(
                self._handle,
                ctypes.byref(ret),
            )
        )
        return ret.value

    def lower_bound(self) -> float:
        """Get lower bound value of a model.

        Returns
        -------
        lower_bound : float
            Lower bound value of the model.
        """
        ret = ctypes.c_double(0)
        _safe_call(
            _LIB.FLC_BoosterGetLowerBoundValue(
                self._handle,
                ctypes.byref(ret),
            )
        )
        return ret.value

    def eval(
        self,
        data: Dataset,
        name: str,
        feval: Optional[Union[_FALCATA_CustomEvalFunction, List[_FALCATA_CustomEvalFunction]]] = None,
    ) -> List[_FALCATA_BoosterEvalMethodResultType]:
        """Evaluate for data.

        Parameters
        ----------
        data : Dataset
            Data for the evaluating.
        name : str
            Name of the data.
        feval : callable, list of callable, or None, optional (default=None)
            Customized evaluation function.
            Each evaluation function should accept two parameters: preds, eval_data,
            and return (metric_name, metric_value, maximize) or list of such tuples.

                preds : numpy 1-D array or numpy 2-D array (for multi-class task)
                    The predicted values.
                    For multi-class task, preds are numpy 2-D array of shape = [n_samples, n_classes].
                    If custom objective function is used, predicted values are returned before any transformation,
                    e.g. they are raw margin instead of probability of positive class for binary task in this case.
                eval_data : Dataset
                    A ``Dataset`` to evaluate.
                metric_name : str
                    Unique identifier for the metric (e.g. "custom_adjusted_mse").
                metric_value : float
                    Value of the evaluation metric.
                maximize : bool
                    Are higher values better? e.g. ``True`` for AUC and ``False`` for binary error.

        Returns
        -------
        result : list
            List with (dataset_name, metric_name, metric_value, maximize) tuples.
        """
        if not isinstance(data, Dataset):
            raise TypeError("Can only eval for Dataset instance")
        data_idx = -1
        if data is self.train_set:
            data_idx = 0
        else:
            for i in range(len(self.valid_sets)):
                if data is self.valid_sets[i]:
                    data_idx = i + 1
                    break
        # need to push new valid data
        if data_idx == -1:
            self.add_valid(data, name)
            data_idx = self.__num_dataset - 1

        return self.__inner_eval(data_name=name, data_idx=data_idx, feval=feval)

    def eval_train(
        self,
        feval: Optional[Union[_FALCATA_CustomEvalFunction, List[_FALCATA_CustomEvalFunction]]] = None,
    ) -> List[_FALCATA_BoosterEvalMethodResultType]:
        """Evaluate for training data.

        Parameters
        ----------
        feval : callable, list of callable, or None, optional (default=None)
            Customized evaluation function.
            Each evaluation function should accept two parameters: preds, eval_data,
            and return (metric_name, metric_value, maximize) or list of such tuples.

                preds : numpy 1-D array or numpy 2-D array (for multi-class task)
                    The predicted values.
                    For multi-class task, preds are numpy 2-D array of shape = [n_samples, n_classes].
                    If custom objective function is used, predicted values are returned before any transformation,
                    e.g. they are raw margin instead of probability of positive class for binary task in this case.
                eval_data : Dataset
                    The training dataset.
                metric_name : str
                    Unique identifier for the metric (e.g. "custom_adjusted_mse").
                metric_value : float
                    Value of the evaluation metric.
                maximize : bool
                    Are higher values better? e.g. ``True`` for AUC and ``False`` for binary error.

        Returns
        -------
        result : list
            List with (train_dataset_name, metric_name, metric_value, maximize) tuples.
        """
        return self.__inner_eval(data_name=self._train_data_name, data_idx=0, feval=feval)

    def eval_valid(
        self,
        feval: Optional[Union[_FALCATA_CustomEvalFunction, List[_FALCATA_CustomEvalFunction]]] = None,
    ) -> List[_FALCATA_BoosterEvalMethodResultType]:
        """Evaluate for validation data.

        Parameters
        ----------
        feval : callable, list of callable, or None, optional (default=None)
            Customized evaluation function.
            Each evaluation function should accept two parameters: preds, eval_data,
            and return (metric_name, metric_value, maximize) or list of such tuples.

                preds : numpy 1-D array or numpy 2-D array (for multi-class task)
                    The predicted values.
                    For multi-class task, preds are numpy 2-D array of shape = [n_samples, n_classes].
                    If custom objective function is used, predicted values are returned before any transformation,
                    e.g. they are raw margin instead of probability of positive class for binary task in this case.
                eval_data : Dataset
                    The validation dataset.
                metric_name : str
                    Unique identifier for the metric (e.g. "custom_adjusted_mse").
                metric_value : float
                    Value of the evaluation metric.
                maximize : bool
                    Are higher values better? e.g. ``True`` for AUC and ``False`` for binary error.

        Returns
        -------
        result : list
            List with (validation_dataset_name, metric_name, metric_value, maximize) tuples.
        """
        return [
            item
            for i in range(1, self.__num_dataset)
            for item in self.__inner_eval(data_name=self.name_valid_sets[i - 1], data_idx=i, feval=feval)
        ]

    def save_model(
        self,
        filename: Union[str, Path],
        num_iteration: Optional[int] = None,
        start_iteration: int = 0,
        importance_type: str = "split",
        format: str = "auto",
        **binary_kwargs: Any,
    ) -> "Booster":
        """Save Booster to file.

        Parameters
        ----------
        filename : str or pathlib.Path
            Filename to save Booster.
        num_iteration : int or None, optional (default=None)
            Index of the iteration that should be saved.
            If None, if the best iteration exists, it is saved; otherwise, all iterations are saved.
            If <= 0, all iterations are saved.
        start_iteration : int, optional (default=0)
            Start index of the iteration that should be saved.
        importance_type : str, optional (default="split")
            What type of feature importance should be saved.
            If "split", result contains numbers of times the feature is used in a model.
            If "gain", result contains total gains of splits which use the feature.
        format : str, optional (default="auto")
            ``"txt"`` writes the LightGBM text model, which stock LightGBM and
            treelite/FIL can read. ``"falb"`` writes the Falcata binary format:
            roughly 10x smaller with bit-identical predictions, but only
            Falcata can read it. ``"auto"`` picks by file extension --
            ``.falb`` means binary, anything else means text.
        **binary_kwargs
            Extra options forwarded to :meth:`model_to_binary` for binary
            formats (``with_stats``, ``with_diagnostics``, ``f32_leaves``,
            ``compress_level``).

        Returns
        -------
        self : Booster
            Returns self.
        """
        if format not in ("auto", "txt", "text", "falb"):
            raise ValueError(f'save_model format must be "auto", "txt" or "falb", got "{format}"')
        if format == "auto":
            suffixes = [x.lower() for x in Path(str(filename)).suffixes]
            # tolerate model.falb.gz / model.txt.gz
            stripped = [x for x in suffixes if x != ".gz"]
            format = "falb" if stripped and stripped[-1] == ".falb" else "txt"
        if format == "falb":
            # serialized first: categories that cannot be stored must fail before a file is written
            categorical_str = _dump_pandas_categorical(self.pandas_categorical)
            blob = self._model_to_binary_payload(
                num_iteration=num_iteration,
                start_iteration=start_iteration,
                importance_type=importance_type,
                **binary_kwargs,
            )
            with open(filename, "wb") as f:
                f.write(blob)
                # appended AFTER the binary payload: the loader addresses sections
                # through its table and ignores trailing bytes, so both formats
                # carry the pandas categories the same way
                f.write(categorical_str.encode("utf-8"))
            return self
        if binary_kwargs:
            raise ValueError(f"binary options {sorted(binary_kwargs)} are not valid for a text model")
        if num_iteration is None:
            num_iteration = self.best_iteration
        importance_type_int = _FEATURE_IMPORTANCE_TYPE_MAPPER[importance_type]
        # serialized first: categories that cannot be stored must fail before the native save writes the file
        categorical_str = _dump_pandas_categorical(self.pandas_categorical)
        _safe_call(
            _LIB.FLC_BoosterSaveModel(
                self._handle,
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                ctypes.c_int(importance_type_int),
                _c_str(str(filename)),
            )
        )
        with open(filename, "a") as f:
            f.write(categorical_str)
        return self

    def model_to_binary(
        self,
        num_iteration: Optional[int] = None,
        start_iteration: int = 0,
        importance_type: str = "split",
        with_stats: bool = False,
        with_diagnostics: bool = False,
        f32_leaves: bool = False,
        compress_level: int = 6,
    ) -> bytes:
        """Serialize the Booster in the FALB binary format.

        Parameters
        ----------
        num_iteration : int or None, optional (default=None)
            Index of the iteration that should be saved.
            If None, if the best iteration exists, it is saved; otherwise, all iterations are saved.
            If <= 0, all iterations are saved.
        start_iteration : int, optional (default=0)
            Start index of the iteration that should be saved.
        importance_type : str, optional (default="split")
            What type of feature importance should be saved.
        with_stats : bool, optional (default=False)
            Include per-node counts and weights. Needed by ``pred_contrib``
            (TreeSHAP), ``trees_to_dataframe`` and ``dump_model``; they roughly
            triple the file, which is why they are off by default.
        with_diagnostics : bool, optional (default=False)
            Include ``split_gain`` / ``internal_value``. Needed by
            ``feature_importance("gain")``.
        f32_leaves : bool, optional (default=False)
            Store leaf values as float32. LOSSY (~1e-8 relative on predictions)
            but ~35% smaller. The default keeps predictions bit-identical to
            the text model.
        compress_level : int, optional (default=6)
            zlib level 0-9. 0 leaves every section uncompressed and mmap-able;
            9 is marginally smaller than 6 for many times the write cost.

        Returns
        -------
        model_bin : bytes
            The serialized model. When the Booster carries pandas categories,
            they follow the binary payload as the same ``pandas_categorical:``
            trailer :meth:`save_model` writes, so :meth:`model_from_binary`
            restores them; the FALB reader ignores bytes after the payload.
        """
        blob = self._model_to_binary_payload(
            num_iteration=num_iteration,
            start_iteration=start_iteration,
            importance_type=importance_type,
            with_stats=with_stats,
            with_diagnostics=with_diagnostics,
            f32_leaves=f32_leaves,
            compress_level=compress_level,
        )
        if self.pandas_categorical is not None:
            blob += _dump_pandas_categorical(self.pandas_categorical).encode("utf-8")
        return blob

    def _model_to_binary_payload(
        self,
        num_iteration: Optional[int] = None,
        start_iteration: int = 0,
        importance_type: str = "split",
        with_stats: bool = False,
        with_diagnostics: bool = False,
        f32_leaves: bool = False,
        compress_level: int = 6,
    ) -> bytes:
        if num_iteration is None:
            num_iteration = self.best_iteration
        importance_type_int = _FEATURE_IMPORTANCE_TYPE_MAPPER[importance_type]
        flags = (
            ctypes.c_int(int(with_stats)),
            ctypes.c_int(int(with_diagnostics)),
            ctypes.c_int(int(f32_leaves)),
            ctypes.c_int(int(compress_level)),
        )

        out_len = ctypes.c_int64(0)
        out_buf = ctypes.c_void_p()
        _safe_call(
            _LIB.FLC_BoosterSaveModelToBinaryOwned(
                self._handle,
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                ctypes.c_int(importance_type_int),
                *flags,
                ctypes.byref(out_len),
                ctypes.byref(out_buf),
            )
        )
        try:
            return ctypes.string_at(out_buf, out_len.value)
        finally:
            _LIB.FLC_FreeOwnedBuffer(out_buf)

    def export_treelite_json(
        self,
        filename: Optional[Union[str, Path]] = None,
        start_iteration: int = 0,
        num_iteration: Optional[int] = None,
        expand_pools: bool = True,
        raw_score: bool = False,
    ) -> str:
        """Export the Booster to Treelite v4/v5 JSON (matching ``dump_as_json``).

        When ``expand_pools=True``, splits on 1-way ``CatCTRPool`` features,
        1-way ``FeaturePool`` frequency features (when missing/key-0 routes
        identically to unseen categories), and 1-term affine ``ObliquePool``
        projections are rewritten into native Treelite splits on raw features.
        Vector-leaf models use Treelite ``leaf_vector_shape`` and array-valued
        ``leaf_value`` nodes; multi-column pools and sparse oblique splits emit
        complete ``falcata_preprocessing`` tables.

        A split that only separates missing values has the threshold ``+inf``, which JSON cannot
        hold. It is written as the largest double, so only an input of ``+inf`` can be routed
        differently.

        Parameters
        ----------
        filename : str, pathlib.Path, or None, optional (default=None)
            If provided, write the UTF-8 JSON to this path in addition to returning it.
        start_iteration : int, optional (default=0)
            Start index of the iteration that should be exported.
        num_iteration : int or None, optional (default=None)
            Number of iterations to export. If None, uses ``best_iteration`` if set,
            otherwise all iterations.
        expand_pools : bool, optional (default=True)
            Whether to eliminate eligible 1-way embedded pools into raw feature splits.
        raw_score : bool, optional (default=False)
            If True, emit ``identity`` postprocessor and un-averaged raw margins.

        Returns
        -------
        json_str : str
            Treelite v4/v5 JSON representation of the model.
        """
        if num_iteration is None:
            num_iteration = self.best_iteration
        out_len = ctypes.c_int64(0)
        out_buf = ctypes.c_void_p()
        _safe_call(
            _LIB.FLC_BoosterExportTreeliteJsonOwned(
                self._handle,
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                ctypes.c_int(1 if expand_pools else 0),
                ctypes.c_int(1 if raw_score else 0),
                ctypes.byref(out_len),
                ctypes.byref(out_buf),
            )
        )
        try:
            text = ctypes.string_at(out_buf, out_len.value).decode("utf-8")
        finally:
            _LIB.FLC_FreeOwnedBuffer(out_buf)
        if filename is not None:
            Path(filename).write_text(text, encoding="utf-8")
        return text

    def to_treelite(
        self,
        start_iteration: int = 0,
        num_iteration: Optional[int] = None,
        expand_pools: bool = True,
        raw_score: bool = False,
    ) -> Any:
        """Build a native ``treelite.Model`` object using the optional ``treelite`` package.

        Requires ``treelite >= 4.0`` (optional dependency; not needed for Falcata runtime
        or for :meth:`export_treelite_json`). Raises ``ValueError`` if the exported model
        still requires external ``falcata_preprocessing`` (use :meth:`export_onnx` for
        self-contained multi-column pool inference).

        A split that only separates missing values has the threshold ``+inf``, which JSON cannot
        hold. It is written as the largest double, so only an input of ``+inf`` can be routed
        differently.

        Parameters
        ----------
        start_iteration : int, optional (default=0)
            Start index of the iteration that should be exported.
        num_iteration : int or None, optional (default=None)
            Number of iterations to export. If None, uses ``best_iteration`` if set.
        expand_pools : bool, optional (default=True)
            Whether to eliminate eligible 1-way embedded pools into raw feature splits.
        raw_score : bool, optional (default=False)
            If True, emit ``identity`` postprocessor and un-averaged raw margins.

        Returns
        -------
        model : treelite.Model
            Compiled Treelite model ready for ``treelite.gtil.predict`` or ``tl2cgen``.
        """
        try:
            from treelite.model_builder import (  # noqa: PLC0415
                Metadata,
                ModelBuilder,
                PostProcessorFunc,
                TreeAnnotation,
            )
        except ImportError as exc:
            raise ImportError(
                "to_treelite() requires the optional 'treelite>=4.0' package. "
                "Install it with `pip install treelite` or use export_treelite_json()."
            ) from exc

        doc = json.loads(
            self.export_treelite_json(
                start_iteration=start_iteration,
                num_iteration=num_iteration,
                expand_pools=expand_pools,
                raw_score=raw_score,
            )
        )
        if "falcata_preprocessing" in doc:
            raise ValueError(
                "This model requires multi-column or uneliminated preprocessing (falcata_preprocessing) "
                "that standalone Treelite trees cannot express. Use export_onnx() for self-contained inference "
                "or export_treelite_json() to inspect the trees alongside falcata_preprocessing."
            )

        pp_kwargs: Dict[str, Any] = {}
        if doc["postprocessor"] in ("sigmoid", "multiclass_ova"):
            pp_kwargs["sigmoid_alpha"] = float(doc.get("sigmoid_alpha", 1.0))
        builder = ModelBuilder(
            threshold_type=doc["threshold_type"],
            leaf_output_type=doc["leaf_output_type"],
            metadata=Metadata(
                num_feature=int(doc["num_feature"]),
                task_type=str(doc["task_type"]),
                average_tree_output=bool(doc["average_tree_output"]),
                num_target=int(doc["num_target"]),
                num_class=[int(c) for c in doc["num_class"]],
                leaf_vector_shape=tuple(int(x) for x in doc["leaf_vector_shape"]),
            ),
            tree_annotation=TreeAnnotation(
                num_tree=len(doc["trees"]),
                target_id=[int(x) for x in doc["target_id"]],
                class_id=[int(x) for x in doc["class_id"]],
            ),
            postprocessor=PostProcessorFunc(name=str(doc["postprocessor"]), **pp_kwargs),
            base_scores=[float(x) for x in doc["base_scores"]],
        )
        for tree in doc["trees"]:
            builder.start_tree()
            for node in tree["nodes"]:
                builder.start_node(int(node["node_id"]))
                if "leaf_value" in node:
                    builder.leaf(node["leaf_value"])
                elif node["node_type"] == "categorical_test_node":
                    builder.categorical_test(
                        feature_id=int(node["split_feature_id"]),
                        category_list=[int(c) for c in node["category_list"]],
                        default_left=bool(node["default_left"]),
                        category_list_right_child=bool(node["category_list_right_child"]),
                        left_child_key=int(node["left_child"]),
                        right_child_key=int(node["right_child"]),
                    )
                else:
                    builder.numerical_test(
                        feature_id=int(node["split_feature_id"]),
                        threshold=float(node["threshold"]),
                        default_left=bool(node["default_left"]),
                        opname=str(node["comparison_op"]),
                        left_child_key=int(node["left_child"]),
                        right_child_key=int(node["right_child"]),
                    )
                builder.end_node()
            builder.end_tree()
        return builder.commit()

    def export_onnx(
        self,
        filename: Optional[Union[str, Path]] = None,
        start_iteration: int = 0,
        num_iteration: Optional[int] = None,
        model_name: str = "falcata_model",
        raw_score: bool = False,
    ) -> bytes:
        """Export the Booster to a standalone ONNX protobuf binary (``.onnx``).

        Compiles embedded ``CatCTRPool`` (1-way/2-way), ``FeaturePool`` (interactions,
        group-by, frequency), ``ObliquePool`` (v1 affine + NA summary blocks), sparse
        oblique tree splits, scalar or vector-leaf trees (``ai.onnx.ml.TreeEnsembleRegressor``
        opset 3), and output link transforms into a single self-contained ONNX graph
        (IR v8, opset 18 + ``ai.onnx.ml`` v3) operating on raw ``float32[N, P_raw]`` inputs.

        Parameters
        ----------
        filename : str, pathlib.Path, or None, optional (default=None)
            If provided, write the binary ``.onnx`` protobuf to this path in addition
            to returning it.
        start_iteration : int, optional (default=0)
            Start index of the iteration that should be exported.
        num_iteration : int or None, optional (default=None)
            Number of iterations to export. If None, uses ``best_iteration`` if set,
            otherwise all iterations.
        model_name : str, optional (default="falcata_model")
            Graph name written into the ONNX protobuf.
        raw_score : bool, optional (default=False)
            If True, omit the objective link/post-transform and output raw margins.

        Returns
        -------
        onnx_bytes : bytes
            Serialized ONNX ``ModelProto`` protobuf bytes.
        """
        if num_iteration is None:
            num_iteration = self.best_iteration
        out_len = ctypes.c_int64(0)
        out_buf = ctypes.c_void_p()
        _safe_call(
            _LIB.FLC_BoosterExportOnnxOwned(
                self._handle,
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                _c_str(model_name),
                ctypes.c_int(1 if raw_score else 0),
                ctypes.byref(out_len),
                ctypes.byref(out_buf),
            )
        )
        try:
            payload = ctypes.string_at(out_buf, out_len.value)
        finally:
            _LIB.FLC_FreeOwnedBuffer(out_buf)
        if filename is not None:
            Path(filename).write_bytes(payload)
        return payload

    def export_pmml(
        self,
        filename: Optional[Union[str, Path]] = None,
        start_iteration: int = 0,
        num_iteration: Optional[int] = None,
        model_name: str = "falcata_model",
        raw_score: bool = False,
    ) -> str:
        """Export the Booster to PMML 4.4 XML format.

        Emits ``<DataDictionary>``, ``<TransformationDictionary>`` (for embedded pools
        and sparse oblique hyperplanes), and ``<MiningModel>`` tree segmentation.

        Parameters
        ----------
        filename : str, pathlib.Path, or None, optional (default=None)
            If provided, write the UTF-8 XML to this path in addition to returning it.
        start_iteration : int, optional (default=0)
            Start index of the iteration that should be exported.
        num_iteration : int or None, optional (default=None)
            Number of iterations to export. If None, uses ``best_iteration`` if set,
            otherwise all iterations.
        model_name : str, optional (default="falcata_model")
            Model name written into the PMML header and ``MiningModel``.
        raw_score : bool, optional (default=False)
            If True, omit the output link transformation.

        Returns
        -------
        pmml_xml : str
            PMML 4.4 XML representation of the model.
        """
        if num_iteration is None:
            num_iteration = self.best_iteration
        out_len = ctypes.c_int64(0)
        out_buf = ctypes.c_void_p()
        _safe_call(
            _LIB.FLC_BoosterExportPmmlOwned(
                self._handle,
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                _c_str(model_name),
                ctypes.c_int(1 if raw_score else 0),
                ctypes.byref(out_len),
                ctypes.byref(out_buf),
            )
        )
        try:
            text = ctypes.string_at(out_buf, out_len.value).decode("utf-8")
        finally:
            _LIB.FLC_FreeOwnedBuffer(out_buf)
        if filename is not None:
            Path(filename).write_text(text, encoding="utf-8")
        return text

    def to_lightgbm(
        self,
        num_iteration: Optional[int] = None,
        start_iteration: int = 0,
        importance_type: str = "split",
    ) -> Any:
        """Convert the Booster to a stock ``lightgbm.Booster``, for tools that accept only LightGBM models.

        Requires the optional ``lightgbm>=4.0`` package. The result predicts as this Booster does; a model
        for which it would not raises ``FalcataError`` with the reason (sparse oblique splits, vector
        or linear leaves, embedded feature pools as in ``DiverseEnsemble``, composite models, and objectives
        LightGBM lacks). Parameters LightGBM does not know are left out.

        Parameters
        ----------
        num_iteration : int or None, optional (default=None)
            Number of iterations to convert. If None, the iterations ``predict()`` uses: up to
            ``best_iteration`` if it is set and ``start_iteration <= 0``, otherwise all. If <= 0, all.
        start_iteration : int, optional (default=0)
            Start index of the iteration that should be converted.
        importance_type : str, optional (default="split")
            Feature importance written into the model, ``"split"`` or ``"gain"``.

        Returns
        -------
        booster : lightgbm.Booster
            The converted model.
        """
        if num_iteration is None:
            num_iteration = self.best_iteration if start_iteration <= 0 else -1
        out_len = ctypes.c_int64(0)
        out_buf = ctypes.c_void_p()
        out_warnings = ctypes.c_void_p()
        _safe_call(
            _LIB.FLC_BoosterExportLightGBMOwned(
                self._handle,
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                ctypes.c_int(_FEATURE_IMPORTANCE_TYPE_MAPPER[importance_type]),
                ctypes.byref(out_len),
                ctypes.byref(out_buf),
                ctypes.byref(out_warnings),
            )
        )
        try:
            model_str = ctypes.string_at(out_buf, out_len.value).decode("utf-8")
            model_warnings = ctypes.string_at(out_warnings).decode("utf-8").splitlines()
        finally:
            _LIB.FLC_FreeOwnedBuffer(out_buf)
            _LIB.FLC_FreeOwnedBuffer(out_warnings)
        try:
            import lightgbm  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "to_lightgbm() requires the optional 'lightgbm>=4.0' package. Install it with `pip install lightgbm`."
            ) from exc
        if lightgbm.Booster is Booster:
            raise ImportError("to_lightgbm() needs the real lightgbm package, but sys.modules['lightgbm'] is falcata.")
        converted = lightgbm.Booster(model_str=model_str)
        for warning in model_warnings:  # whatever the verbosity: wrong SHAP values would go unnoticed
            _log_warning(warning)
        # not through the text, whose JSON has no tuples or intervals
        converted.pandas_categorical = deepcopy(self.pandas_categorical)
        try:
            saved = _load_pandas_categorical(model_str=_dump_pandas_categorical(self.pandas_categorical))
        except (TypeError, ValueError):
            saved = None
        if saved != self.pandas_categorical:
            _log_warning(
                "The pandas categories of this model cannot be saved as JSON, for example intervals or tuples. The "
                "converted model predicts correctly, but it cannot be saved and loaded, and SHAP and MLflow can fail. Train on string categories to avoid this."
            )
        return converted

    def model_from_binary(self, model_bin: bytes) -> "Booster":
        """Load the Booster from a FALB binary payload.

        Parameters
        ----------
        model_bin : bytes
            Model produced by :meth:`model_to_binary` or ``save_model`` with a
            binary format.

        Returns
        -------
        self : Booster
            Returns self.
        """
        if not _is_falb(model_bin):
            raise ValueError("not a FALB binary model (bad magic)")
        out_num_iterations = ctypes.c_int(0)
        new_handle = ctypes.c_void_p()
        _safe_call(
            _LIB.FLC_BoosterCreateFromBinary(
                model_bin,
                ctypes.c_int64(len(model_bin)),
                ctypes.byref(out_num_iterations),
                ctypes.byref(new_handle),
            )
        )
        out_num_class = ctypes.c_int(0)
        try:
            _safe_call(_LIB.FLC_BoosterGetNumClasses(new_handle, ctypes.byref(out_num_class)))
        except Exception:
            _LIB.FLC_BoosterFree(new_handle)
            raise
        self._replace_model_handle(new_handle)
        self.__dict__["_Booster__num_class"] = out_num_class.value
        self.pandas_categorical = _load_pandas_categorical(model_bin=bytes(model_bin))
        self.params = self._get_loaded_param()
        return self

    def shuffle_models(
        self,
        start_iteration: int = 0,
        end_iteration: int = -1,
    ) -> "Booster":
        """Shuffle models.

        Parameters
        ----------
        start_iteration : int, optional (default=0)
            The first iteration that will be shuffled.
        end_iteration : int, optional (default=-1)
            The last iteration that will be shuffled.
            If <= 0, means the last available iteration.

        Returns
        -------
        self : Booster
            Booster with shuffled models.
        """
        _safe_call(
            _LIB.FLC_BoosterShuffleModels(
                self._handle,
                ctypes.c_int(start_iteration),
                ctypes.c_int(end_iteration),
            )
        )
        self._clear_fast_predict_cache()
        return self

    def model_from_string(self, model_str: str) -> "Booster":
        """Load Booster from a string.

        Parameters
        ----------
        model_str : str
            Model will be loaded from this string.

        Returns
        -------
        self : Booster
            Loaded Booster object.
        """
        out_num_iterations = ctypes.c_int(0)
        new_handle = ctypes.c_void_p()
        _safe_call(
            _LIB.FLC_BoosterLoadModelFromString(
                _c_str(model_str),
                ctypes.byref(out_num_iterations),
                ctypes.byref(new_handle),
            )
        )
        out_num_class = ctypes.c_int(0)
        try:
            _safe_call(_LIB.FLC_BoosterGetNumClasses(new_handle, ctypes.byref(out_num_class)))
        except Exception:
            _LIB.FLC_BoosterFree(new_handle)
            raise
        self._replace_model_handle(new_handle)
        self.__num_class = out_num_class.value
        self.pandas_categorical = _load_pandas_categorical(model_str=model_str)
        return self

    def model_to_string(
        self,
        num_iteration: Optional[int] = None,
        start_iteration: int = 0,
        importance_type: str = "split",
    ) -> str:
        """Save Booster to string.

        Parameters
        ----------
        num_iteration : int or None, optional (default=None)
            Index of the iteration that should be saved.
            If None, if the best iteration exists, it is saved; otherwise, all iterations are saved.
            If <= 0, all iterations are saved.
        start_iteration : int, optional (default=0)
            Start index of the iteration that should be saved.
        importance_type : str, optional (default="split")
            What type of feature importance should be saved.
            If "split", result contains numbers of times the feature is used in a model.
            If "gain", result contains total gains of splits which use the feature.

        Returns
        -------
        str_repr : str
            String representation of Booster.
        """
        if num_iteration is None:
            num_iteration = self.best_iteration
        importance_type_int = _FEATURE_IMPORTANCE_TYPE_MAPPER[importance_type]
        out_len = ctypes.c_int64(0)
        out_str = ctypes.c_void_p()
        _safe_call(
            _LIB.FLC_BoosterSaveModelToStringOwned(
                self._handle,
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                ctypes.c_int(importance_type_int),
                ctypes.byref(out_len),
                ctypes.byref(out_str),
            )
        )
        ret = _decode_owned_utf8(out_str, out_len.value)
        ret += _dump_pandas_categorical(self.pandas_categorical)
        return ret

    def compress(self, method: str, **kwargs: Any) -> Any:
        """Losslessly compress this trained Booster using the specified compressor.

        Parameters
        ----------
        method : str
            Compression method name (e.g. ``"optimal"``, ``"dynamic"``,
            ``"v-quickscorer"``, ``"rapidscorer"``, ``"compiler-fil"``,
            ``"lossless-encoding"``, ``"born-again"``, ``"add"``).
        **kwargs : Any
            Compressor-specific keyword arguments.

        Returns
        -------
        compressed : CompressedModel
            Compressed representation exposing ``.predict(...)`` and ``.stats``.
        """
        from .compressor import compress as _compress  # noqa: PLC0415

        return _compress(self, method=method, **kwargs)

    def export_fpga(
        self,
        out_dir: Union[str, Path],
        *,
        target: str = "generic",
        clock_ns: float = 4.0,
        input: str = "float32",  # noqa: A002
        frac_bits: Union[str, int] = "auto",
        tolerance: float = 1e-6,
        reload: str = "none",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Export this trained Booster to synthesisable Verilog-2001 and a bit-exact C++ reference header.

        See :func:`falcata.fpga.export_fpga` for full parameter documentation.
        """
        from .fpga import export_fpga as _export_fpga  # noqa: PLC0415

        return _export_fpga(
            self,
            out_dir,
            target=target,
            clock_ns=clock_ns,
            input=input,
            frac_bits=frac_bits,
            tolerance=tolerance,
            reload=reload,
            **kwargs,
        )

    def dump_model(
        self,
        num_iteration: Optional[int] = None,
        start_iteration: int = 0,
        importance_type: str = "split",
        object_hook: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Dump Booster to JSON format.

        Parameters
        ----------
        num_iteration : int or None, optional (default=None)
            Index of the iteration that should be dumped.
            If None, if the best iteration exists, it is dumped; otherwise, all iterations are dumped.
            If <= 0, all iterations are dumped.
        start_iteration : int, optional (default=0)
            Start index of the iteration that should be dumped.
        importance_type : str, optional (default="split")
            What type of feature importance should be dumped.
            If "split", result contains numbers of times the feature is used in a model.
            If "gain", result contains total gains of splits which use the feature.
        object_hook : callable or None, optional (default=None)
            If not None, ``object_hook`` is a function called while parsing the json
            string returned by the C API. It may be used to alter the json, to store
            specific values while building the json structure. It avoids
            walking through the structure again. It saves a significant amount
            of time if the number of trees is huge.
            Signature is ``def object_hook(node: dict) -> dict``.
            None is equivalent to ``lambda node: node``.
            See documentation of ``json.loads()`` for further details.

        Returns
        -------
        json_repr : dict
            JSON format of Booster.
        """
        if num_iteration is None:
            num_iteration = self.best_iteration
        importance_type_int = _FEATURE_IMPORTANCE_TYPE_MAPPER[importance_type]
        out_len = ctypes.c_int64(0)
        out_str = ctypes.c_void_p()
        _safe_call(
            _LIB.FLC_BoosterDumpModelOwned(
                self._handle,
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                ctypes.c_int(importance_type_int),
                ctypes.byref(out_len),
                ctypes.byref(out_str),
            )
        )
        json_str = _decode_owned_utf8(out_str, out_len.value)
        ret = json.loads(json_str, object_hook=object_hook)
        ret["pandas_categorical"] = json.loads(
            json.dumps(
                self.pandas_categorical,
                default=_json_default_with_numpy,
            )
        )
        return ret

    def _dump_single_tree(
        self,
        tree_index: int,
        object_hook: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Dump a single tree and minimal model metadata to JSON format."""
        tree_index = operator.index(tree_index)
        if tree_index < -0x80000000 or tree_index > 0x7FFFFFFF:
            raise FalcataError(f"Tree index {tree_index} is out of range")
        out_len = ctypes.c_int64(0)
        out_str = ctypes.c_void_p()
        _safe_call(
            _LIB.FLC_BoosterDumpSingleTreeOwned(
                self._handle,
                ctypes.c_int(tree_index),
                ctypes.byref(out_len),
                ctypes.byref(out_str),
            )
        )
        json_str = _decode_owned_utf8(out_str, out_len.value)
        ret = json.loads(json_str, object_hook=object_hook)
        if self.pandas_categorical is None:
            ret["pandas_categorical"] = None
        else:
            ret["pandas_categorical"] = json.loads(
                json.dumps(
                    self.pandas_categorical,
                    default=_json_default_with_numpy,
                )
            )
        return ret

    def _trained_on_cuda(self) -> bool:
        params = getattr(self, "params", None)
        if not params:
            return False
        aliases = _DEVICE_TYPE_ALIASES_CACHE[0] if _DEVICE_TYPE_ALIASES_CACHE else _get_device_type_aliases()
        for alias in aliases:
            if alias in params and str(params[alias]).lower() in ("cuda", "gpu"):
                return True
        return False

    def _trained_on_metal(self) -> bool:
        params = getattr(self, "params", None)
        if not params:
            return False
        aliases = _DEVICE_TYPE_ALIASES_CACHE[0] if _DEVICE_TYPE_ALIASES_CACHE else _get_device_type_aliases()
        for alias in aliases:
            if alias in params and str(params[alias]).lower() == "metal":
                return True
        return False

    def _predict_device(  # noqa: PLR0911
        self,
        data: Any,
        device: Optional[str],
        kwargs: Dict[str, Any],
        on_device: bool,
        start_iteration: int = 0,
        num_iteration: int = -1,
        predict_type: int = _C_API_PREDICT_NORMAL,
    ) -> str:
        """Pick the predictor ("cuda", "metal", or "cpu") from the documented rules of ``predict(device=...)``.

        The choice never depends on a failure: once a device predictor is chosen, its errors are raised.
        """
        if device == "auto":
            device = None
        if device is not None and device not in ("cpu", "cuda", "gpu", "metal"):
            raise ValueError(f"device must be None, 'auto', 'cpu', 'cuda', or 'metal', got {device!r}")
        is_mps = _is_mps_tensor(data)
        if is_mps:
            if device == "cpu":
                raise ValueError("device='cpu' cannot read an MPS tensor: copy it to the host first (.cpu())")
            if device in ("cuda", "gpu"):
                raise ValueError("device='cuda' cannot read an MPS tensor")
            if self.is_composite:
                raise FalcataError(
                    "CompositeBoosting does not support MPS tensor input; copy to CPU (.cpu().numpy()) first."
                )
            return "metal"
        if device == "cpu":
            if on_device:
                raise ValueError("device='cpu' cannot read a device array: copy it to the host first")
            return "cpu"
        if device == "metal":
            if on_device:
                raise ValueError("device='metal' cannot read a CUDA device array: copy it to the host first")
            return "metal"
        if on_device or device in ("cuda", "gpu"):
            return "cuda"
        # device=None, a host input: a dense 2-D numpy array or eligible pandas DataFrame of a CUDA-configured model
        # goes to the GPU when the cost model expects the GPU to finish first with buffers that fit AND this machine
        # can run it (see predict). Every check that can say "CPU" runs on the host first: only a request headed for
        # the GPU touches CUDA (_auto_predict_on_cuda), so a process that predicts on the CPU never initializes it
        self._last_auto_predict: Optional[Dict[str, Any]] = None
        chosen = "cpu"
        if predict_type not in (_C_API_PREDICT_CONTRIB, _C_API_PREDICT_INTERACTIONS) and self._trained_on_cuda():
            if isinstance(data, np.ndarray) and data.ndim == 2 and data.shape[0] > 0:
                in_itemsize: Optional[int] = 8 if data.dtype == np.float64 else 4
                nrow, ncol = data.shape
            elif isinstance(data, pd_DataFrame):
                in_itemsize = _pandas_cuda_itemsize(data, self.pandas_categorical)
                nrow, ncol = data.shape if in_itemsize is not None else (0, 0)
            else:
                in_itemsize = None
                nrow, ncol = 0, 0
            if in_itemsize is not None and self._auto_predict_on_cuda_shape(
                nrow, ncol, in_itemsize, start_iteration, num_iteration, predict_type, kwargs
            ):
                chosen = "cuda"
        early_stop = bool(kwargs.get("pred_early_stop", False))
        metal_predict_ok = (
            predict_type in (_C_API_PREDICT_NORMAL, _C_API_PREDICT_RAW_SCORE)
            if self.is_composite
            else predict_type not in (_C_API_PREDICT_CONTRIB, _C_API_PREDICT_INTERACTIONS)
        )
        if chosen == "cpu" and not early_stop and metal_predict_ok and self._trained_on_metal():
            if isinstance(data, np.ndarray) and data.ndim == 2 and data.shape[0] > 0:
                metal_itemsize: Optional[int] = 8 if data.dtype == np.float64 else 4
                metal_nrow, metal_ncol = data.shape
            elif isinstance(data, pd_DataFrame):
                metal_itemsize = _pandas_cuda_itemsize(data, self.pandas_categorical)
                metal_nrow, metal_ncol = data.shape if metal_itemsize is not None else (0, 0)
            else:
                metal_itemsize = None
                metal_nrow, metal_ncol = 0, 0
            if metal_itemsize is not None and self._auto_predict_on_metal_shape(
                nrow=metal_nrow,
                ncol=metal_ncol,
                in_itemsize=metal_itemsize,
                predict_type=predict_type,
                start_iteration=start_iteration,
                num_iteration=num_iteration,
            ):
                chosen = "metal"
        return chosen

    def _predict_output_width(self, predict_type: int, start_iteration: int, num_iteration: int) -> int:
        """Return the values per row of a prediction, as ``FLC_BoosterCalcNumPredict`` counts them.

        That is what the CUDA predictor allocates: every target of a vector-leaf model, every class, a leaf index per
        tree, the contributions of every feature and class.
        """
        per_row = ctypes.c_int64(0)
        _safe_call(
            _LIB.FLC_BoosterCalcNumPredict(
                self._handle,
                ctypes.c_int(1),
                ctypes.c_int(predict_type),
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                ctypes.byref(per_row),
            )
        )
        return int(per_row.value)

    def _cost_inputs(self, start_iteration: int, num_iteration: int, what: int, kwargs: Dict[str, Any]) -> List[float]:
        values = (ctypes.c_double * 3)()
        device_params = {k: v for k, v in kwargs.items() if k in _ConfigAliases.get("gpu_device_id")}
        _safe_call(
            _LIB.FLC_BoosterCUDAPredictCostInputs(
                self._handle,
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                _c_str(_param_dict_to_str(device_params)) if device_params else _EMPTY_C_STR,
                ctypes.c_int(what),
                values,
            )
        )
        return [float(v) for v in values]

    def _auto_predict_on_cuda(
        self, data: np.ndarray, start_iteration: int, num_iteration: int, predict_type: int, kwargs: Dict[str, Any]
    ) -> bool:
        """Apply the cost rule of ``predict(device=None)`` to a host array (constants: ``_AUTO_CUDA_COST``)."""
        nrow, ncol = data.shape
        in_itemsize = 8 if data.dtype == np.float64 else 4
        return self._auto_predict_on_cuda_shape(
            nrow, ncol, in_itemsize, start_iteration, num_iteration, predict_type, kwargs
        )

    def _auto_predict_on_cuda_shape(
        self,
        nrow: int,
        ncol: int,
        in_itemsize: int,
        start_iteration: int,
        num_iteration: int,
        predict_type: int,
        kwargs: Dict[str, Any],
    ) -> bool:
        """Apply the cost rule of ``predict(device=None)`` from ``(nrow, ncol, in_itemsize)``.

        Delegates the entire 3-stage lazy cost rule to native ``FLC_BoosterChoosePredictDevice`` in a single C-ABI
        call. Constants live in ``_AUTO_CUDA_COST`` and are passed through as overrides so tests and callers can
        tune them. CUDA is touched last (Stage 2): requests over the fixed buffer cap (Stage 0) or won by the CPU
        even against a warm GPU with the model packed (Stage 1) never probe CUDA. The estimate and ``probe_stage``
        are stored in ``self._last_auto_predict``.
        """
        cost_arr = (ctypes.c_double * 10)(*(float(_AUTO_CUDA_COST[k]) for k in _AUTO_CUDA_COST_KEYS))
        device_params = {k: v for k, v in kwargs.items() if k in _ConfigAliases.get("gpu_device_id")}
        param_cstr = _c_str(_param_dict_to_str(device_params)) if device_params else _EMPTY_C_STR
        use_cuda = ctypes.c_int(0)
        diag = (ctypes.c_double * 6)()
        _safe_call(
            _LIB.FLC_BoosterChoosePredictDevice(
                self._handle,
                ctypes.c_int64(nrow),
                ctypes.c_int32(ncol),
                ctypes.c_int(in_itemsize),
                ctypes.c_int(predict_type),
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                param_cstr,
                ctypes.c_int(_cpu_predict_threads(kwargs)),
                ctypes.c_int(-1),
                cost_arr,
                ctypes.byref(use_cuda),
                diag,
            )
        )
        self._last_auto_predict = {
            "device": "cuda" if use_cuda.value != 0 else "cpu",
            "cpu_s": float(diag[0]),
            "cuda_s": float(diag[1]),
            "buffer_bytes": float(diag[2]),
            "free_device_bytes": float(diag[3]),
            "fits": bool(diag[4] != 0.0),
            "probe_stage": int(diag[5]),
        }
        return use_cuda.value != 0

    def _auto_predict_on_metal_shape(
        self,
        *,
        nrow: int,
        ncol: int,
        in_itemsize: int,
        predict_type: int,
        start_iteration: int,
        num_iteration: int,
    ) -> bool:
        """Delegate ``predict(device=None)`` Metal routing to native ``FLC_BoosterChoosePredictDeviceMetal``."""
        use_metal = ctypes.c_int(0)
        _safe_call(
            _LIB.FLC_BoosterChoosePredictDeviceMetal(
                self._handle,
                ctypes.c_int64(nrow),
                ctypes.c_int32(ncol),
                ctypes.c_int(in_itemsize),
                ctypes.c_int(predict_type),
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                ctypes.byref(use_metal),
            )
        )
        return use_metal.value != 0

    def _cuda_predict(
        self,
        data: Any,
        start_iteration: int,
        num_iteration: int,
        predict_type: int,
        kwargs: Dict[str, Any],
        cai: Optional[Dict[str, Any]],
        deterministic: bool = False,
        ordinal_mean: bool = False,
    ) -> Any:
        """Predict a dense 2-D numpy or device array with the native CUDA predictor; the result is where the input is."""
        on_device = cai is not None
        stream = 0
        if cai is not None:
            data, ptr, dtype_code, nrow, ncol, row_stride, col_stride, cai = _cuda_array_parts(data, cai)
            stream = _cuda_array_stream(data, cai)
        else:
            if not isinstance(data, np.ndarray):
                raise TypeError(
                    "The CUDA predictor takes a 2-D numpy array, pandas DataFrame, SciPy CSR/CSC matrix, "
                    "Arrow table/RecordBatch, or a device array (__cuda_array_interface__), "
                    f"got {type(data).__name__}"
                )
            if data.ndim != 2:
                raise ValueError("Input numpy.ndarray or list must be 2 dimensional")
            if data.dtype not in (np.float32, np.float64):
                data = data.astype(np.float32)  # as the CPU predictor reads every other dtype (exactly)
            if not (data.flags["C_CONTIGUOUS"] or data.flags["F_CONTIGUOUS"]):
                data = np.ascontiguousarray(data)
            nrow, ncol = data.shape
            if data.flags["C_CONTIGUOUS"]:
                row_stride, col_stride = ncol, 1
            else:
                row_stride, col_stride = 1, nrow
            ptr = data.ctypes.data
            dtype_code = _C_API_DTYPE_FLOAT32 if data.dtype == np.float32 else _C_API_DTYPE_FLOAT64
        if ordinal_mean:
            out_dtype: Any = np.float64
            width = 1
        elif predict_type == _C_API_PREDICT_LEAF_INDEX:
            # resolve the range here and pass it explicitly: the C++ side never predicts more iterations than an
            # explicit num_iteration, so the buffer stays large enough if another thread trains meanwhile
            num_class = self.num_model_per_iteration()
            total = self.current_iteration()
            remaining = total - min(max(start_iteration, 0), total)
            num_iteration = min(num_iteration, remaining) if num_iteration > 0 else remaining
            width = num_class * num_iteration
            if num_iteration == 0:
                out_shape: Tuple[int, ...] = (nrow, 0)
                if on_device:
                    return _empty_like_device(data, out_shape, np.int32, ptr)
                return np.empty(out_shape, dtype=np.int32)
            out_dtype = np.int32
        else:
            out_dtype = np.float64
            per_row = ctypes.c_int64(0)
            _safe_call(
                _LIB.FLC_BoosterCalcNumPredict(
                    self._handle,
                    ctypes.c_int(1),
                    ctypes.c_int(predict_type),
                    ctypes.c_int(start_iteration),
                    ctypes.c_int(num_iteration),
                    ctypes.byref(per_row),
                )
            )
            width = per_row.value
        out_shape = (
            (nrow, width)
            if (
                width != 1
                or predict_type in (_C_API_PREDICT_LEAF_INDEX, _C_API_PREDICT_CONTRIB, _C_API_PREDICT_INTERACTIONS)
            )
            else (nrow,)
        )
        if on_device:
            out: Any = _empty_like_device(data, out_shape, out_dtype, ptr)
            out_ptr = (
                out.data.ptr
                if type(out).__module__.startswith("cupy")
                else int(out.__cuda_array_interface__["data"][0])
            )
        else:
            out = np.empty(out_shape, dtype=out_dtype)
            out_ptr = out.ctypes.data
        out_len = ctypes.c_int64(0)
        stats = (ctypes.c_int64 * 4)()
        param_cstr = _c_str(_param_dict_to_str(kwargs)) if kwargs else _EMPTY_C_STR
        if ordinal_mean:
            _safe_call(
                _LIB.FLC_BoosterPredictOrdinalMeanForMatCUDA(
                    self._handle,
                    ctypes.c_void_p(ptr),
                    ctypes.c_int(dtype_code),
                    ctypes.c_int64(nrow),
                    ctypes.c_int32(ncol),
                    ctypes.c_int64(row_stride),
                    ctypes.c_int64(col_stride),
                    ctypes.c_int(1 if on_device else 0),
                    ctypes.c_void_p(stream),
                    ctypes.c_int(start_iteration),
                    ctypes.c_int(num_iteration),
                    param_cstr,
                    ctypes.c_int(1 if deterministic else 0),
                    ctypes.byref(out_len),
                    ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_double)),
                    stats,
                )
            )
        else:
            _safe_call(
                _LIB.FLC_BoosterPredictForMatCUDA(
                    self._handle,
                    ctypes.c_void_p(ptr),
                    ctypes.c_int(dtype_code),
                    ctypes.c_int64(nrow),
                    ctypes.c_int32(ncol),
                    ctypes.c_int64(row_stride),
                    ctypes.c_int64(col_stride),
                    ctypes.c_int(1 if on_device else 0),
                    ctypes.c_void_p(stream),
                    ctypes.c_int(predict_type),
                    ctypes.c_int(start_iteration),
                    ctypes.c_int(num_iteration),
                    param_cstr,
                    ctypes.c_int(1 if deterministic else 0),
                    ctypes.byref(out_len),
                    ctypes.c_void_p(out_ptr),
                    stats,
                )
            )
        if out_len.value != nrow * width:
            raise FalcataError(f"CUDA predictor wrote {out_len.value} values, expected {nrow * width}")
        self.cuda_predict_stats = {
            "model_device_bytes": int(stats[0]),
            "buffer_device_bytes": int(stats[1]),
            "num_chunks": int(stats[2]),
            "chunk_rows": int(stats[3]),
        }
        if predict_type == _C_API_PREDICT_INTERACTIONS:
            out = _reshape_interactions(out, nrow, self.num_model_per_iteration(), self.num_feature())
        return out

    def _cuda_alloc_host_output(
        self,
        nrow: int,
        start_iteration: int,
        num_iteration: int,
        predict_type: int,
    ) -> Tuple[int, int, np.ndarray, bool]:
        """Resolve output shape and allocate host buffer for CUDA CSR/CSC/Arrow prediction."""
        if predict_type == _C_API_PREDICT_LEAF_INDEX and not self.is_composite:
            num_class = self.num_model_per_iteration()
            total = self.current_iteration()
            remaining = total - min(max(start_iteration, 0), total)
            num_iteration = min(num_iteration, remaining) if num_iteration > 0 else remaining
            width = num_class * num_iteration
            if num_iteration == 0:
                return num_iteration, 0, np.empty((nrow, 0), dtype=np.int32), True
            out_dtype: Any = np.int32
        else:
            out_dtype = np.int32 if predict_type == _C_API_PREDICT_LEAF_INDEX else np.float64
            per_row = ctypes.c_int64(0)
            _safe_call(
                _LIB.FLC_BoosterCalcNumPredict(
                    self._handle,
                    ctypes.c_int(1),
                    ctypes.c_int(predict_type),
                    ctypes.c_int(start_iteration),
                    ctypes.c_int(num_iteration),
                    ctypes.byref(per_row),
                )
            )
            width = int(per_row.value)
        out_shape: Tuple[int, ...] = (
            (nrow, width)
            if (
                width != 1
                or predict_type in (_C_API_PREDICT_LEAF_INDEX, _C_API_PREDICT_CONTRIB, _C_API_PREDICT_INTERACTIONS)
            )
            else (nrow,)
        )
        return num_iteration, width, np.empty(out_shape, dtype=out_dtype), False

    def _cuda_predict_sparse_contrib(
        self,
        cs: Any,
        is_csr: bool,
        start_iteration: int,
        num_iteration: int,
        kwargs: Dict[str, Any],
        deterministic: bool = False,
    ) -> Any:
        """Predict sparse TreeSHAP contributions for CSR/CSC natively on CUDA, matching CPU sparse return types."""
        import scipy.sparse  # noqa: PLC0415

        nrow = cs.shape[0]
        if nrow == 0:
            num_model_features = self.num_feature()
            num_output_cols = max(cs.shape[1], num_model_features) + 1
            num_class = self.num_model_per_iteration()
            cls = scipy.sparse.csr_matrix if is_csr else scipy.sparse.csc_matrix
            dtype = cs.data.dtype if cs.data.dtype in (np.float32, np.float64) else np.float64
            matrices = [cls((0, num_output_cols), dtype=dtype) for _ in range(num_class)]
            return matrices[0] if num_class == 1 else matrices

        cs_data = cs.data
        if cs_data.dtype not in (np.float32, np.float64):
            cs_data = cs_data.astype(np.float32)
        ptr_indptr, type_ptr_indptr, _indptr_ref = _c_int_array(cs.indptr)
        ptr_data, type_ptr_data, _data_ref = _c_float_array(cs_data)
        cs_indices = np.ascontiguousarray(cs.indices, dtype=np.int32)
        matrix_type = _C_API_MATRIX_TYPE_CSR if is_csr else _C_API_MATRIX_TYPE_CSC
        out_ptr_indptr: _ctypes_int_ptr = (
            ctypes.POINTER(ctypes.c_int32)()
            if type_ptr_indptr == _C_API_DTYPE_INT32
            else ctypes.POINTER(ctypes.c_int64)()
        )
        out_ptr_indices = ctypes.POINTER(ctypes.c_int32)()
        out_ptr_data: _ctypes_float_ptr = (
            ctypes.POINTER(ctypes.c_float)()
            if type_ptr_data == _C_API_DTYPE_FLOAT32
            else ctypes.POINTER(ctypes.c_double)()
        )
        out_shape = np.empty(2, dtype=np.int64)
        stats = (ctypes.c_int64 * 4)()
        param_cstr = _c_str(_param_dict_to_str(kwargs)) if kwargs else _EMPTY_C_STR
        _safe_call(
            _LIB.FLC_BoosterPredictSparseOutputCUDA(
                self._handle,
                ptr_indptr,
                ctypes.c_int(type_ptr_indptr),
                cs_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ptr_data,
                ctypes.c_int(type_ptr_data),
                ctypes.c_int64(len(cs.indptr)),
                ctypes.c_int64(len(cs_data)),
                ctypes.c_int64(cs.shape[1] if is_csr else cs.shape[0]),
                ctypes.c_int(_C_API_PREDICT_CONTRIB),
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                param_cstr,
                ctypes.c_int(matrix_type),
                ctypes.c_int(1 if deterministic else 0),
                out_shape.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                ctypes.byref(out_ptr_indptr),
                ctypes.byref(out_ptr_indices),
                ctypes.byref(out_ptr_data),
                stats,
            )
        )
        try:
            data_indices_len = int(out_shape[0])
            indptr_len = int(out_shape[1])
            if type_ptr_indptr == _C_API_DTYPE_INT32:
                out_indptr = _cint32_array_to_numpy(cptr=out_ptr_indptr, length=indptr_len)
            else:
                out_indptr = _cint64_array_to_numpy(cptr=out_ptr_indptr, length=indptr_len)
            if type_ptr_data == _C_API_DTYPE_FLOAT32:
                out_data = _cfloat32_array_to_numpy(cptr=out_ptr_data, length=data_indices_len)
            else:
                out_data = _cfloat64_array_to_numpy(cptr=out_ptr_data, length=data_indices_len)
            out_indices = _cint32_array_to_numpy(cptr=out_ptr_indices, length=data_indices_len)
            num_output_cols = max(cs.shape[1], self.num_feature()) + 1
            per_class_indptr_shape = cs.indptr.shape[0] if is_csr else num_output_cols + 1
            out_indptr_arrays = np.split(out_indptr, out_indptr.shape[0] // per_class_indptr_shape)
            cs_output_matrices = []
            offset = 0
            for cs_indptr in out_indptr_arrays:
                matrix_indptr_len = int(cs_indptr[cs_indptr.shape[0] - 1])
                m_indices = out_indices[offset + int(cs_indptr[0]) : offset + matrix_indptr_len]
                m_data = out_data[offset + int(cs_indptr[0]) : offset + matrix_indptr_len]
                offset += matrix_indptr_len
                cs_shape = (cs.shape[0], num_output_cols)
                if is_csr:
                    cs_output_matrices.append(
                        scipy.sparse.csr_matrix((m_data.copy(), m_indices.copy(), cs_indptr.copy()), cs_shape)
                    )
                else:
                    cs_output_matrices.append(
                        scipy.sparse.csc_matrix((m_data.copy(), m_indices.copy(), cs_indptr.copy()), cs_shape)
                    )
        finally:
            _safe_call(
                _LIB.FLC_BoosterFreePredictSparse(
                    out_ptr_indptr,
                    out_ptr_indices,
                    out_ptr_data,
                    ctypes.c_int(type_ptr_indptr),
                    ctypes.c_int(type_ptr_data),
                )
            )
        self.cuda_predict_stats = {
            "model_device_bytes": int(stats[0]),
            "buffer_device_bytes": int(stats[1]),
            "num_chunks": int(stats[2]),
            "chunk_rows": int(stats[3]),
        }
        return cs_output_matrices[0] if len(cs_output_matrices) == 1 else cs_output_matrices

    def _cuda_predict_csr(
        self,
        csr: Any,
        start_iteration: int,
        num_iteration: int,
        predict_type: int,
        kwargs: Dict[str, Any],
        deterministic: bool = False,
        ordinal_mean: bool = False,
    ) -> Any:
        """Predict a SciPy CSR sparse matrix natively on CUDA without host densification."""
        csr = _canonical_sparse(csr)
        if csr.shape[1] > _MAX_INT32:
            raise ValueError(f"CSR prediction cannot use more than {_MAX_INT32} columns")
        if predict_type == _C_API_PREDICT_CONTRIB:
            return self._cuda_predict_sparse_contrib(csr, True, start_iteration, num_iteration, kwargs, deterministic)
        nrow = len(csr.indptr) - 1
        if ordinal_mean:
            width = 1
            out = np.empty((nrow,), dtype=np.float64)
        else:
            num_iteration, width, out, empty_leaf = self._cuda_alloc_host_output(
                nrow, start_iteration, num_iteration, predict_type
            )
            if empty_leaf:
                return out
        csr_data = csr.data if csr.data.dtype in (np.float32, np.float64) else csr.data.astype(np.float32)
        ptr_indptr, type_ptr_indptr, _indptr_ref = _c_int_array(csr.indptr)
        ptr_data, type_ptr_data, _data_ref = _c_float_array(csr_data)
        csr_indices = np.ascontiguousarray(csr.indices, dtype=np.int32)
        out_len = ctypes.c_int64(0)
        stats = (ctypes.c_int64 * 4)()
        param_cstr = _c_str(_param_dict_to_str(kwargs)) if kwargs else _EMPTY_C_STR
        if ordinal_mean:
            _safe_call(
                _LIB.FLC_BoosterPredictOrdinalMeanForCSRCUDA(
                    self._handle,
                    ptr_indptr,
                    ctypes.c_int(type_ptr_indptr),
                    csr_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    ptr_data,
                    ctypes.c_int(type_ptr_data),
                    ctypes.c_int64(len(csr.indptr)),
                    ctypes.c_int64(len(csr_data)),
                    ctypes.c_int64(csr.shape[1]),
                    ctypes.c_int(start_iteration),
                    ctypes.c_int(num_iteration),
                    param_cstr,
                    ctypes.c_int(1 if deterministic else 0),
                    ctypes.byref(out_len),
                    out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    stats,
                )
            )
        else:
            _safe_call(
                _LIB.FLC_BoosterPredictForCSRCUDA(
                    self._handle,
                    ptr_indptr,
                    ctypes.c_int(type_ptr_indptr),
                    csr_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    ptr_data,
                    ctypes.c_int(type_ptr_data),
                    ctypes.c_int64(len(csr.indptr)),
                    ctypes.c_int64(len(csr_data)),
                    ctypes.c_int64(csr.shape[1]),
                    ctypes.c_int(predict_type),
                    ctypes.c_int(start_iteration),
                    ctypes.c_int(num_iteration),
                    param_cstr,
                    ctypes.c_int(1 if deterministic else 0),
                    ctypes.byref(out_len),
                    ctypes.c_void_p(out.ctypes.data),
                    stats,
                )
            )
        if out_len.value != nrow * width:
            raise FalcataError(f"CUDA CSR predictor wrote {out_len.value} values, expected {nrow * width}")
        self.cuda_predict_stats = {
            "model_device_bytes": int(stats[0]),
            "buffer_device_bytes": int(stats[1]),
            "num_chunks": int(stats[2]),
            "chunk_rows": int(stats[3]),
        }
        if predict_type == _C_API_PREDICT_INTERACTIONS:
            out = _reshape_interactions(out, nrow, self.num_model_per_iteration(), self.num_feature())
        return out

    def _cuda_predict_csc(
        self,
        csc: Any,
        start_iteration: int,
        num_iteration: int,
        predict_type: int,
        kwargs: Dict[str, Any],
        deterministic: bool = False,
        ordinal_mean: bool = False,
    ) -> Any:
        """Predict a SciPy CSC sparse matrix natively on CUDA without host densification."""
        csc = _canonical_sparse(csc)
        nrow = csc.shape[0]
        if nrow > _MAX_INT32:
            return self._cuda_predict_csr(
                csc.tocsr(),
                start_iteration,
                num_iteration,
                predict_type,
                kwargs,
                deterministic,
                ordinal_mean=ordinal_mean,
            )
        if predict_type == _C_API_PREDICT_CONTRIB:
            return self._cuda_predict_sparse_contrib(csc, False, start_iteration, num_iteration, kwargs, deterministic)
        if ordinal_mean:
            width = 1
            out = np.empty((nrow,), dtype=np.float64)
        else:
            num_iteration, width, out, empty_leaf = self._cuda_alloc_host_output(
                nrow, start_iteration, num_iteration, predict_type
            )
            if empty_leaf:
                return out
        csc_data = csc.data if csc.data.dtype in (np.float32, np.float64) else csc.data.astype(np.float32)
        ptr_colptr, type_ptr_colptr, _colptr_ref = _c_int_array(csc.indptr)
        ptr_data, type_ptr_data, _data_ref = _c_float_array(csc_data)
        csc_indices = np.ascontiguousarray(csc.indices, dtype=np.int32)
        out_len = ctypes.c_int64(0)
        stats = (ctypes.c_int64 * 4)()
        param_cstr = _c_str(_param_dict_to_str(kwargs)) if kwargs else _EMPTY_C_STR
        if ordinal_mean:
            _safe_call(
                _LIB.FLC_BoosterPredictOrdinalMeanForCSCCUDA(
                    self._handle,
                    ptr_colptr,
                    ctypes.c_int(type_ptr_colptr),
                    csc_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    ptr_data,
                    ctypes.c_int(type_ptr_data),
                    ctypes.c_int64(len(csc.indptr)),
                    ctypes.c_int64(len(csc_data)),
                    ctypes.c_int64(nrow),
                    ctypes.c_int(start_iteration),
                    ctypes.c_int(num_iteration),
                    param_cstr,
                    ctypes.c_int(1 if deterministic else 0),
                    ctypes.byref(out_len),
                    out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    stats,
                )
            )
        else:
            _safe_call(
                _LIB.FLC_BoosterPredictForCSCCUDA(
                    self._handle,
                    ptr_colptr,
                    ctypes.c_int(type_ptr_colptr),
                    csc_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    ptr_data,
                    ctypes.c_int(type_ptr_data),
                    ctypes.c_int64(len(csc.indptr)),
                    ctypes.c_int64(len(csc_data)),
                    ctypes.c_int64(nrow),
                    ctypes.c_int(predict_type),
                    ctypes.c_int(start_iteration),
                    ctypes.c_int(num_iteration),
                    param_cstr,
                    ctypes.c_int(1 if deterministic else 0),
                    ctypes.byref(out_len),
                    ctypes.c_void_p(out.ctypes.data),
                    stats,
                )
            )
        if out_len.value != nrow * width:
            raise FalcataError(f"CUDA CSC predictor wrote {out_len.value} values, expected {nrow * width}")
        self.cuda_predict_stats = {
            "model_device_bytes": int(stats[0]),
            "buffer_device_bytes": int(stats[1]),
            "num_chunks": int(stats[2]),
            "chunk_rows": int(stats[3]),
        }
        if predict_type == _C_API_PREDICT_INTERACTIONS:
            out = _reshape_interactions(out, nrow, self.num_model_per_iteration(), self.num_feature())
        return out

    def _cuda_predict_arrow(
        self,
        data: Any,
        start_iteration: int,
        num_iteration: int,
        predict_type: int,
        kwargs: Dict[str, Any],
        deterministic: bool = False,
        ordinal_mean: bool = False,
    ) -> np.ndarray:
        """Predict an Arrow-compatible Table/RecordBatch/DataFrame natively on CUDA via Arrow C Stream."""
        shape = _arrow_dataframe_shape(data)
        assert shape is not None
        nrow = shape[0]
        if ordinal_mean:
            width = 1
            out = np.empty((nrow,), dtype=np.float64)
        else:
            num_iteration, width, out, empty_leaf = self._cuda_alloc_host_output(
                nrow, start_iteration, num_iteration, predict_type
            )
            if empty_leaf:
                return out
        pycapsule = _export_arrow_c_stream(data)
        out_len = ctypes.c_int64(0)
        stats = (ctypes.c_int64 * 4)()
        param_cstr = _c_str(_param_dict_to_str(kwargs)) if kwargs else _EMPTY_C_STR
        if ordinal_mean:
            _safe_call(
                _LIB.FLC_BoosterPredictOrdinalMeanForArrowStreamCUDA(
                    self._handle,
                    _extract_arrow_stream_capsule_pointer(pycapsule),
                    ctypes.c_int(start_iteration),
                    ctypes.c_int(num_iteration),
                    param_cstr,
                    ctypes.c_int(1 if deterministic else 0),
                    ctypes.byref(out_len),
                    out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    stats,
                )
            )
        else:
            _safe_call(
                _LIB.FLC_BoosterPredictForArrowStreamCUDA(
                    self._handle,
                    _extract_arrow_stream_capsule_pointer(pycapsule),
                    ctypes.c_int(predict_type),
                    ctypes.c_int(start_iteration),
                    ctypes.c_int(num_iteration),
                    param_cstr,
                    ctypes.c_int(1 if deterministic else 0),
                    ctypes.byref(out_len),
                    ctypes.c_void_p(out.ctypes.data),
                    stats,
                )
            )
        if out_len.value != nrow * width:
            raise FalcataError(f"CUDA Arrow predictor wrote {out_len.value} values, expected {nrow * width}")
        self.cuda_predict_stats = {
            "model_device_bytes": int(stats[0]),
            "buffer_device_bytes": int(stats[1]),
            "num_chunks": int(stats[2]),
            "chunk_rows": int(stats[3]),
        }
        if predict_type == _C_API_PREDICT_INTERACTIONS:
            out = _reshape_interactions(out, nrow, self.num_model_per_iteration(), self.num_feature())
        return out

    def _predict_contrib_to_input_cuda(
        self,
        data: Any,
        *,
        start_iteration: int = 0,
        num_iteration: Optional[int] = None,
        derived_from: Optional[np.ndarray] = None,
        num_source_columns: int = 0,
        validate_features: bool = False,
        device: Optional[str] = None,
        deterministic: Optional[bool] = None,
        data_has_header: bool = False,
        **kwargs: Any,
    ) -> Optional[np.ndarray]:
        """Predict exact TreeSHAP contributions folded onto input columns on CUDA, or return None if not CUDA."""
        _ = data_has_header
        if num_iteration is None:
            num_iteration = self.best_iteration if start_iteration <= 0 else -1
        if kwargs and "use_fil" in kwargs:
            raise TypeError(
                "predict() no longer takes use_fil: the Forest Inference Library path was removed; Falcata predicts "
                "on the GPU with its own CUDA predictor (see the device argument)"
            )
        if _is_anndata(data):
            ad_layer = kwargs.pop("layer", None)
            data, _ = _extract_anndata_matrix(data, layer=ad_layer)
        if device == "auto":
            device = None
        is_host_known = (
            type(data) is np.ndarray
            or isinstance(data, pd_DataFrame)
            or (_is_scipy_csr(data) and type(data).__module__.startswith("scipy.sparse"))
            or (_is_scipy_csc(data) and type(data).__module__.startswith("scipy.sparse"))
        )
        cai = None if is_host_known else getattr(data, "__cuda_array_interface__", None)
        if cai is None and device == "cpu":
            return None
        if cai is None and device is None and not self._trained_on_cuda() and not self._trained_on_metal():
            return None
        chosen = self._predict_device(
            data, device, kwargs, cai is not None, start_iteration, num_iteration, _C_API_PREDICT_CONTRIB
        )
        if chosen != "cuda":
            return None

        if cai is None and isinstance(data, pd_DataFrame):
            if validate_features:
                _validate_dataframe_feature_names(self._handle, data)
            data = _data_from_pandas(
                data=data,
                feature_name=[],
                categorical_feature=[],
                pandas_categorical=self.pandas_categorical,
            )[0]
        if deterministic is None:
            deterministic = device is None and cai is None and not _is_mps_tensor(data)

        derived_arr: Optional[np.ndarray] = None
        if derived_from is not None:
            derived_arr = np.ascontiguousarray(derived_from, dtype=np.int32)
            src_ptr: Any = derived_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            n_src = int(num_source_columns)
        else:
            src_ptr = None
            n_src = 0

        per_row = ctypes.c_int64(0)
        _safe_call(
            _LIB.FLC_BoosterContribToInput(
                self._handle,
                None,
                ctypes.c_int64(0),
                ctypes.c_int64(1),
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                src_ptr,
                ctypes.c_int32(n_src),
                ctypes.c_int64(0),
                ctypes.byref(per_row),
                None,
            )
        )
        width = int(per_row.value)
        num_outputs = self.num_model_per_iteration()
        param_cstr = _c_str(_param_dict_to_str(kwargs)) if kwargs else _EMPTY_C_STR
        out_len = ctypes.c_int64(0)
        stats = (ctypes.c_int64 * 4)()

        if cai is None and _is_scipy_csr(data):
            csr = _canonical_sparse(data)
            nrow = len(csr.indptr) - 1
            ncol = csr.shape[1]
            out = np.empty(nrow * width, dtype=np.float64)
            csr_data = csr.data if csr.data.dtype in (np.float32, np.float64) else csr.data.astype(np.float32)
            ptr_indptr, type_ptr_indptr, _indptr_ref = _c_int_array(csr.indptr)
            ptr_data, type_ptr_data, _data_ref = _c_float_array(csr_data)
            csr_indices = np.ascontiguousarray(csr.indices, dtype=np.int32)
            _safe_call(
                _LIB.FLC_BoosterPredictContribToInputForCSRCUDA(
                    self._handle,
                    ptr_indptr,
                    ctypes.c_int(type_ptr_indptr),
                    csr_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    ptr_data,
                    ctypes.c_int(type_ptr_data),
                    ctypes.c_int64(len(csr.indptr)),
                    ctypes.c_int64(len(csr_data)),
                    ctypes.c_int64(ncol),
                    ctypes.c_int(start_iteration),
                    ctypes.c_int(num_iteration),
                    param_cstr,
                    ctypes.c_int(1 if deterministic else 0),
                    src_ptr,
                    ctypes.c_int32(n_src),
                    ctypes.byref(out_len),
                    out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    stats,
                )
            )
        elif cai is None and _is_scipy_csc(data):
            csc = _canonical_sparse(data)
            nrow = csc.shape[0]
            if nrow > _MAX_INT32:
                return self._predict_contrib_to_input_cuda(
                    csc.tocsr(),
                    start_iteration=start_iteration,
                    num_iteration=num_iteration,
                    derived_from=derived_arr,
                    num_source_columns=n_src,
                    validate_features=validate_features,
                    device="cuda",
                    deterministic=deterministic,
                    **kwargs,
                )
            out = np.empty(nrow * width, dtype=np.float64)
            csc_data = csc.data if csc.data.dtype in (np.float32, np.float64) else csc.data.astype(np.float32)
            ptr_colptr, type_ptr_colptr, _colptr_ref = _c_int_array(csc.indptr)
            ptr_data, type_ptr_data, _data_ref = _c_float_array(csc_data)
            csc_indices = np.ascontiguousarray(csc.indices, dtype=np.int32)
            _safe_call(
                _LIB.FLC_BoosterPredictContribToInputForCSCCUDA(
                    self._handle,
                    ptr_colptr,
                    ctypes.c_int(type_ptr_colptr),
                    csc_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    ptr_data,
                    ctypes.c_int(type_ptr_data),
                    ctypes.c_int64(len(csc.indptr)),
                    ctypes.c_int64(len(csc_data)),
                    ctypes.c_int64(nrow),
                    ctypes.c_int(start_iteration),
                    ctypes.c_int(num_iteration),
                    param_cstr,
                    ctypes.c_int(1 if deterministic else 0),
                    src_ptr,
                    ctypes.c_int32(n_src),
                    ctypes.byref(out_len),
                    out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    stats,
                )
            )
        elif cai is None and _is_arrow_dataframe(data):
            shape = _arrow_dataframe_shape(data)
            assert shape is not None
            nrow = int(shape[0])
            out = np.empty(nrow * width, dtype=np.float64)
            pycapsule = _export_arrow_c_stream(data)
            _safe_call(
                _LIB.FLC_BoosterPredictContribToInputForArrowStreamCUDA(
                    self._handle,
                    _extract_arrow_stream_capsule_pointer(pycapsule),
                    ctypes.c_int(start_iteration),
                    ctypes.c_int(num_iteration),
                    param_cstr,
                    ctypes.c_int(1 if deterministic else 0),
                    src_ptr,
                    ctypes.c_int32(n_src),
                    ctypes.byref(out_len),
                    out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    stats,
                )
            )
        else:
            on_device = cai is not None
            stream = 0
            if cai is not None:
                data, ptr, dtype_code, nrow, ncol, row_stride, col_stride, cai = _cuda_array_parts(data, cai)
                stream = _cuda_array_stream(data, cai)
            else:
                if not isinstance(data, np.ndarray):
                    raise TypeError(
                        "The CUDA predictor takes a 2-D numpy array, pandas DataFrame, SciPy CSR/CSC matrix, "
                        "Arrow table/RecordBatch, or a device array (__cuda_array_interface__), "
                        f"got {type(data).__name__}"
                    )
                if data.ndim != 2:
                    raise ValueError("Input numpy.ndarray or list must be 2 dimensional")
                if data.dtype not in (np.float32, np.float64):
                    data = data.astype(np.float32)
                if not (data.flags["C_CONTIGUOUS"] or data.flags["F_CONTIGUOUS"]):
                    data = np.ascontiguousarray(data)
                nrow, ncol = data.shape
                if data.flags["C_CONTIGUOUS"]:
                    row_stride, col_stride = ncol, 1
                else:
                    row_stride, col_stride = 1, nrow
                ptr = data.ctypes.data
                dtype_code = _C_API_DTYPE_FLOAT32 if data.dtype == np.float32 else _C_API_DTYPE_FLOAT64
            out = np.empty(nrow * width, dtype=np.float64)
            _safe_call(
                _LIB.FLC_BoosterPredictContribToInputForMatCUDA(
                    self._handle,
                    ctypes.c_void_p(ptr),
                    ctypes.c_int(dtype_code),
                    ctypes.c_int64(nrow),
                    ctypes.c_int32(ncol),
                    ctypes.c_int64(row_stride),
                    ctypes.c_int64(col_stride),
                    ctypes.c_int(1 if on_device else 0),
                    ctypes.c_void_p(stream),
                    ctypes.c_int(start_iteration),
                    ctypes.c_int(num_iteration),
                    param_cstr,
                    ctypes.c_int(1 if deterministic else 0),
                    src_ptr,
                    ctypes.c_int32(n_src),
                    ctypes.c_int(0),
                    ctypes.byref(out_len),
                    out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    stats,
                )
            )

        if out_len.value != nrow * width:
            raise FalcataError(f"CUDA contrib-fold predictor wrote {out_len.value} values, expected {nrow * width}")
        self.cuda_predict_stats = {
            "model_device_bytes": int(stats[0]),
            "buffer_device_bytes": int(stats[1]),
            "num_chunks": int(stats[2]),
            "chunk_rows": int(stats[3]),
        }
        return out.reshape(nrow, num_outputs, width // num_outputs)

    def _metal_predict(  # noqa: PLR0911
        self,
        *,
        data: Any,
        start_iteration: int,
        num_iteration: int,
        predict_type: int,
        kwargs: Dict[str, Any],
        deterministic: bool = False,
    ) -> Any:
        """Predict with the native Apple Silicon Metal predictor.

        Supports dense 2-D NumPy arrays (and pandas DataFrames converted before dispatch),
        SciPy CSR/CSC sparse matrices, Arrow/Polars tables, and PyTorch MPS tensors
        (zero-copy GPU-to-GPU via ``FLC_BoosterPredictForMTLBuffer``).
        """
        if deterministic:
            param_dict = dict(kwargs) if kwargs else {}
            param_dict.setdefault("deterministic", True)
            param_cstr = _c_str(_param_dict_to_str(param_dict))
        elif kwargs:
            param_cstr = _c_str(_param_dict_to_str(kwargs))
        else:
            param_cstr = _EMPTY_C_STR

        def _resolve_out_width() -> Tuple[int, int, bool]:
            if predict_type == _C_API_PREDICT_LEAF_INDEX:
                num_class = self.num_model_per_iteration()
                total = self.current_iteration()
                remaining = total - min(max(start_iteration, 0), total)
                eff_num_iter = min(num_iteration, remaining) if num_iteration > 0 else remaining
                return num_class * eff_num_iter, eff_num_iter, (eff_num_iter == 0)
            return self._predict_output_width(predict_type, start_iteration, num_iteration), num_iteration, False

        width, eff_num_iteration, empty_leaf = _resolve_out_width()

        if _is_mps_tensor(data):
            import torch  # noqa: PLC0415

            if predict_type == _C_API_PREDICT_INTERACTIONS:
                raise FalcataError(
                    "pred_interactions is not supported for PyTorch MPS tensors on Metal; "
                    "copy to CPU (.cpu().numpy()) first."
                )
            if data.ndim != 2:
                raise ValueError("Input MPS tensor must be 2 dimensional")
            if data.dtype != torch.float32:
                data = data.to(torch.float32)
            if data.is_contiguous():
                is_row_major = 1
            elif data.t().is_contiguous():
                is_row_major = 0
            else:
                data = data.contiguous()
                is_row_major = 1
            nrow, ncol = int(data.shape[0]), int(data.shape[1])
            if empty_leaf:
                return torch.empty((nrow, 0), dtype=torch.int32, device=data.device)
            out_shape: Tuple[int, ...] = (
                (nrow, width)
                if (
                    width != 1
                    or predict_type in (_C_API_PREDICT_LEAF_INDEX, _C_API_PREDICT_CONTRIB, _C_API_PREDICT_INTERACTIONS)
                )
                else (nrow,)
            )
            if predict_type == _C_API_PREDICT_LEAF_INDEX:
                out_tensor = torch.empty(out_shape, dtype=torch.int32, device=data.device)
                out_dtype_code = _C_API_DTYPE_INT32
            else:
                out_tensor = torch.empty(out_shape, dtype=torch.float32, device=data.device)
                out_dtype_code = _C_API_DTYPE_FLOAT32
            if nrow == 0:
                if predict_type == _C_API_PREDICT_INTERACTIONS:
                    return out_tensor.reshape(
                        0, self.num_model_per_iteration(), self.num_feature() + 1, self.num_feature() + 1
                    )
                return out_tensor
            torch.mps.synchronize()
            in_mtl_ptr = int(data.untyped_storage().data_ptr())
            in_byte_off = int(data.storage_offset()) * int(data.element_size())
            out_mtl_ptr = int(out_tensor.untyped_storage().data_ptr())
            out_byte_off = int(out_tensor.storage_offset()) * int(out_tensor.element_size())
            out_len = ctypes.c_int64(0)
            _safe_call(
                _LIB.FLC_BoosterPredictForMTLBuffer(
                    self._handle,
                    ctypes.c_void_p(in_mtl_ptr),
                    ctypes.c_int64(in_byte_off),
                    ctypes.c_int(_C_API_DTYPE_FLOAT32),
                    ctypes.c_int32(nrow),
                    ctypes.c_int32(ncol),
                    ctypes.c_int(is_row_major),
                    ctypes.c_int(predict_type),
                    ctypes.c_int(start_iteration),
                    ctypes.c_int(eff_num_iteration),
                    param_cstr,
                    ctypes.c_void_p(out_mtl_ptr),
                    ctypes.c_int64(out_byte_off),
                    ctypes.c_int(out_dtype_code),
                    ctypes.byref(out_len),
                    None,
                )
            )
            if out_len.value != nrow * width:
                raise FalcataError(f"Metal predictor wrote {out_len.value} values, expected {nrow * width}")
            if predict_type == _C_API_PREDICT_INTERACTIONS:
                n_cls = self.num_model_per_iteration()
                nf1 = self.num_feature() + 1
                if n_cls == 1:
                    return out_tensor.reshape(nrow, nf1, nf1)
                return out_tensor.reshape(nrow, n_cls, nf1, nf1)
            return out_tensor

        if _is_scipy_csr(data):
            csr = _canonical_sparse(data)
            nrow = len(csr.indptr) - 1
            ncol = csr.shape[1]
            if empty_leaf:
                return np.empty((nrow, 0), dtype=np.int32)
            out_shape = (
                (nrow, width)
                if (
                    width != 1
                    or predict_type in (_C_API_PREDICT_LEAF_INDEX, _C_API_PREDICT_CONTRIB, _C_API_PREDICT_INTERACTIONS)
                )
                else (nrow,)
            )
            indptr = np.ascontiguousarray(csr.indptr, dtype=np.int32 if csr.indptr.dtype == np.int32 else np.int64)
            indices = np.ascontiguousarray(csr.indices, dtype=np.int32)
            if csr.data.dtype not in (np.float32, np.float64):
                vals = np.ascontiguousarray(
                    csr.data, dtype=np.float64 if csr.data.dtype in (np.int64, np.uint64) else np.float32
                )
            else:
                vals = np.ascontiguousarray(csr.data)
            indptr_type = _C_API_DTYPE_INT32 if indptr.dtype == np.int32 else _C_API_DTYPE_INT64
            data_type = _C_API_DTYPE_FLOAT32 if vals.dtype == np.float32 else _C_API_DTYPE_FLOAT64
            out = np.empty(out_shape, dtype=np.float64)
            out_len = ctypes.c_int64(0)
            _safe_call(
                _LIB.FLC_BoosterPredictForCSRMetal(
                    self._handle,
                    ctypes.c_void_p(indptr.ctypes.data),
                    ctypes.c_int(indptr_type),
                    indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    ctypes.c_void_p(vals.ctypes.data),
                    ctypes.c_int(data_type),
                    ctypes.c_int64(len(indptr)),
                    ctypes.c_int64(len(vals)),
                    ctypes.c_int64(ncol),
                    ctypes.c_int(predict_type),
                    ctypes.c_int(start_iteration),
                    ctypes.c_int(eff_num_iteration),
                    param_cstr,
                    ctypes.byref(out_len),
                    ctypes.c_void_p(out.ctypes.data),
                )
            )
            if out_len.value != nrow * width:
                raise FalcataError(f"Metal predictor wrote {out_len.value} values, expected {nrow * width}")
            if predict_type == _C_API_PREDICT_LEAF_INDEX:
                return out.astype(np.int32)
            if predict_type == _C_API_PREDICT_INTERACTIONS:
                return _reshape_interactions(out, nrow, self.num_model_per_iteration(), self.num_feature())
            return out

        if _is_scipy_csc(data):
            csc = _canonical_sparse(data)
            nrow, _ncol = csc.shape
            if empty_leaf:
                return np.empty((nrow, 0), dtype=np.int32)
            out_shape = (
                (nrow, width)
                if (
                    width != 1
                    or predict_type in (_C_API_PREDICT_LEAF_INDEX, _C_API_PREDICT_CONTRIB, _C_API_PREDICT_INTERACTIONS)
                )
                else (nrow,)
            )
            col_ptr = np.ascontiguousarray(csc.indptr, dtype=np.int32 if csc.indptr.dtype == np.int32 else np.int64)
            row_indices = np.ascontiguousarray(csc.indices, dtype=np.int32)
            if csc.data.dtype not in (np.float32, np.float64):
                vals = np.ascontiguousarray(
                    csc.data, dtype=np.float64 if csc.data.dtype in (np.int64, np.uint64) else np.float32
                )
            else:
                vals = np.ascontiguousarray(csc.data)
            col_ptr_type = _C_API_DTYPE_INT32 if col_ptr.dtype == np.int32 else _C_API_DTYPE_INT64
            data_type = _C_API_DTYPE_FLOAT32 if vals.dtype == np.float32 else _C_API_DTYPE_FLOAT64
            out = np.empty(out_shape, dtype=np.float64)
            out_len = ctypes.c_int64(0)
            _safe_call(
                _LIB.FLC_BoosterPredictForCSCMetal(
                    self._handle,
                    ctypes.c_void_p(col_ptr.ctypes.data),
                    ctypes.c_int(col_ptr_type),
                    row_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    ctypes.c_void_p(vals.ctypes.data),
                    ctypes.c_int(data_type),
                    ctypes.c_int64(len(col_ptr)),
                    ctypes.c_int64(len(vals)),
                    ctypes.c_int64(nrow),
                    ctypes.c_int(predict_type),
                    ctypes.c_int(start_iteration),
                    ctypes.c_int(eff_num_iteration),
                    param_cstr,
                    ctypes.byref(out_len),
                    ctypes.c_void_p(out.ctypes.data),
                )
            )
            if out_len.value != nrow * width:
                raise FalcataError(f"Metal predictor wrote {out_len.value} values, expected {nrow * width}")
            if predict_type == _C_API_PREDICT_LEAF_INDEX:
                return out.astype(np.int32)
            if predict_type == _C_API_PREDICT_INTERACTIONS:
                return _reshape_interactions(out, nrow, self.num_model_per_iteration(), self.num_feature())
            return out

        if _is_arrow_dataframe(data):
            shape = _arrow_dataframe_shape(data)
            assert shape is not None
            nrow = int(shape[0])
            if empty_leaf:
                return np.empty((nrow, 0), dtype=np.int32)
            out_shape = (
                (nrow, width)
                if (
                    width != 1
                    or predict_type in (_C_API_PREDICT_LEAF_INDEX, _C_API_PREDICT_CONTRIB, _C_API_PREDICT_INTERACTIONS)
                )
                else (nrow,)
            )
            out = np.empty(out_shape, dtype=np.float64)
            out_len = ctypes.c_int64(0)
            pycapsule = _export_arrow_c_stream(data)
            _safe_call(
                _LIB.FLC_BoosterPredictForArrowStreamMetal(
                    self._handle,
                    _extract_arrow_stream_capsule_pointer(pycapsule),
                    ctypes.c_int(predict_type),
                    ctypes.c_int(start_iteration),
                    ctypes.c_int(eff_num_iteration),
                    param_cstr,
                    ctypes.byref(out_len),
                    ctypes.c_void_p(out.ctypes.data),
                )
            )
            if out_len.value != nrow * width:
                raise FalcataError(f"Metal predictor wrote {out_len.value} values, expected {nrow * width}")
            if predict_type == _C_API_PREDICT_LEAF_INDEX:
                return out.astype(np.int32)
            if predict_type == _C_API_PREDICT_INTERACTIONS:
                return _reshape_interactions(out, nrow, self.num_model_per_iteration(), self.num_feature())
            return out

        if not isinstance(data, np.ndarray):
            raise TypeError(
                "The Metal predictor takes a 2-D numpy array, pandas/Arrow/Polars DataFrame, "
                f"CSR/CSC sparse matrix, or PyTorch MPS tensor, got {type(data).__name__}"
            )
        if data.ndim != 2:
            raise ValueError("Input numpy.ndarray or list must be 2 dimensional")
        if data.dtype not in (np.float32, np.float64):
            data = data.astype(np.float32)
        if not (data.flags["C_CONTIGUOUS"] or data.flags["F_CONTIGUOUS"]):
            data = np.ascontiguousarray(data)
        nrow, ncol = data.shape
        is_row_major = 1 if data.flags["C_CONTIGUOUS"] else 0
        ptr = data.ctypes.data
        dtype_code = _C_API_DTYPE_FLOAT32 if data.dtype == np.float32 else _C_API_DTYPE_FLOAT64
        if empty_leaf:
            return np.empty((nrow, 0), dtype=np.int32)
        out_shape = (
            (nrow, width)
            if (
                width != 1
                or predict_type in (_C_API_PREDICT_LEAF_INDEX, _C_API_PREDICT_CONTRIB, _C_API_PREDICT_INTERACTIONS)
            )
            else (nrow,)
        )
        out_len = ctypes.c_int64(0)
        if predict_type == _C_API_PREDICT_LEAF_INDEX:
            out_i32 = np.empty(out_shape, dtype=np.int32)
            _safe_call(
                _LIB.FLC_BoosterPredictLeafForMatMetal(
                    self._handle,
                    ctypes.c_void_p(ptr),
                    ctypes.c_int(dtype_code),
                    ctypes.c_int32(nrow),
                    ctypes.c_int32(ncol),
                    ctypes.c_int(is_row_major),
                    ctypes.c_int(start_iteration),
                    ctypes.c_int(eff_num_iteration),
                    param_cstr,
                    ctypes.byref(out_len),
                    ctypes.c_void_p(out_i32.ctypes.data),
                )
            )
            if out_len.value != nrow * width:
                raise FalcataError(f"Metal predictor wrote {out_len.value} values, expected {nrow * width}")
            return out_i32
        out = np.empty(out_shape, dtype=np.float64)
        _safe_call(
            _LIB.FLC_BoosterPredictForMatMetal(
                self._handle,
                ctypes.c_void_p(ptr),
                ctypes.c_int(dtype_code),
                ctypes.c_int32(nrow),
                ctypes.c_int32(ncol),
                ctypes.c_int(is_row_major),
                ctypes.c_int(predict_type),
                ctypes.c_int(start_iteration),
                ctypes.c_int(eff_num_iteration),
                param_cstr,
                ctypes.byref(out_len),
                ctypes.c_void_p(out.ctypes.data),
            )
        )
        if out_len.value != nrow * width:
            raise FalcataError(f"Metal predictor wrote {out_len.value} values, expected {nrow * width}")
        if predict_type == _C_API_PREDICT_INTERACTIONS:
            return _reshape_interactions(out, nrow, self.num_model_per_iteration(), self.num_feature())
        return out

    def _create_fast_predict_config(
        self,
        key: Tuple[int, int, int, int, bytes, int, int, int],
        kind: int,
        predict_type: int,
        start_iteration: int,
        num_iteration: int,
        param_bytes: bytes,
        dtype_code: int,
        layout: int,
        ncol: int,
    ) -> _FastConfigHolder:
        cache = self._fast_predict_cache
        with self._fast_predict_lock:
            entry = cache.get(key)
            if entry is not None:
                return entry
            out_width = ctypes.c_int64(0)
            fast_handle = ctypes.c_void_p()
            if kind == _FAST_KIND_MAT:
                _safe_call(
                    _FLC_PREDICT_MAT_FAST_INIT(
                        self._handle,
                        predict_type,
                        start_iteration,
                        num_iteration,
                        dtype_code,
                        ncol,
                        layout,
                        param_bytes,
                        ctypes.byref(out_width),
                        ctypes.byref(fast_handle),
                    )
                )
            elif kind == _FAST_KIND_CSR:
                _safe_call(
                    _FLC_PREDICT_CSR_FAST_INIT(
                        self._handle,
                        predict_type,
                        start_iteration,
                        num_iteration,
                        dtype_code,
                        ncol,
                        param_bytes,
                        ctypes.byref(out_width),
                        ctypes.byref(fast_handle),
                    )
                )
            else:
                _safe_call(
                    _FLC_PREDICT_COLUMNS_FAST_INIT(
                        self._handle,
                        predict_type,
                        start_iteration,
                        num_iteration,
                        ncol,
                        param_bytes,
                        ctypes.byref(out_width),
                        ctypes.byref(fast_handle),
                    )
                )
            entry = _FastConfigHolder(fast_handle, out_width.value, _FLC_FAST_CONFIG_FREE)
            if len(cache) >= _MAX_FAST_PREDICT_CACHE_SIZE:
                del cache[next(iter(cache))]
            cache[key] = entry
            return entry

    def _evict_fast_predict_config(
        self,
        key: Tuple[int, int, int, int, bytes, int, int, int],
        stale_entry: _FastConfigHolder,
    ) -> None:
        with self._fast_predict_lock:
            if self._fast_predict_cache.get(key) is stale_entry:
                del self._fast_predict_cache[key]

    def _cpu_predict_np2d_fast(
        self,
        data: np.ndarray,
        dtype: np.dtype,
        nrow: int,
        ncol: int,
        start_iteration: int,
        num_iteration: int,
        predict_type: int,
        kwargs: Dict[str, Any],
    ) -> np.ndarray:
        """Low-latency CPU prediction for dense 2-D float32/float64 numpy arrays using cached FastConfig."""
        flags = data.flags
        if flags.c_contiguous:
            mat = data
            layout = _C_API_IS_ROW_MAJOR
        elif flags.f_contiguous:
            mat = data
            layout = _C_API_IS_COL_MAJOR
        else:
            mat = np.ascontiguousarray(data)
            layout = _C_API_IS_ROW_MAJOR
        dtype_code = _C_API_DTYPE_FLOAT64 if dtype == _NP_FLOAT64 else _C_API_DTYPE_FLOAT32
        param_bytes = _param_dict_to_str(kwargs).encode("utf-8") if kwargs else _EMPTY_BYTES
        key = (_FAST_KIND_MAT, predict_type, start_iteration, num_iteration, param_bytes, dtype_code, layout, ncol)
        in_ptr = (
            0
            if nrow == 0
            else (_ndarray_data_addr(mat) if (layout == _C_API_IS_ROW_MAJOR and ncol > 0) else mat.ctypes.data)
        )
        for attempt in range(2):
            entry = self._fast_predict_cache.get(key)
            if entry is None:
                entry = self._create_fast_predict_config(
                    key,
                    _FAST_KIND_MAT,
                    predict_type,
                    start_iteration,
                    num_iteration,
                    param_bytes,
                    dtype_code,
                    layout,
                    ncol,
                )
            out_width = entry.out_width
            if out_width == 1 and predict_type not in (
                _C_API_PREDICT_CONTRIB,
                _C_API_PREDICT_LEAF_INDEX,
                _C_API_PREDICT_INTERACTIONS,
            ):
                preds = np.empty(nrow, _NP_FLOAT64)
            else:
                preds = np.empty((nrow, out_width), _NP_FLOAT64)
            out_ptr = _ndarray_data_addr(preds) if (nrow > 0 and out_width > 0) else 0
            ret = _FLC_PREDICT_MAT_FAST(
                entry.handle,
                in_ptr,
                nrow,
                None,
                out_ptr,
            )
            if ret == 0:
                if predict_type == _C_API_PREDICT_LEAF_INDEX:
                    return preds.astype(np.int32)
                if predict_type == _C_API_PREDICT_INTERACTIONS:
                    return _reshape_interactions(preds, nrow, self.num_model_per_iteration(), self.num_feature())
                return preds
            msg = _decode_native_text(_LIB.FLC_GetLastError())
            if attempt == 0 and predict_type == _C_API_PREDICT_LEAF_INDEX and "Create a new FastConfig" in msg:
                self._evict_fast_predict_config(key, entry)
                continue
            raise FalcataError(msg)
        raise FalcataError(_decode_native_text(_LIB.FLC_GetLastError()))

    def _cpu_predict_csr_fast(
        self,
        csr: "scipy.sparse.csr_matrix",
        nrow: int,
        ncol: int,
        start_iteration: int,
        num_iteration: int,
        predict_type: int,
        kwargs: Dict[str, Any],
    ) -> np.ndarray:
        """Low-latency CPU prediction for scipy CSR matrices using cached FastConfig."""
        indptr = csr.indptr
        if not indptr.flags.c_contiguous:
            indptr = np.ascontiguousarray(indptr)
        indptr_type = _C_API_DTYPE_INT32 if indptr.dtype == _NP_INT32 else _C_API_DTYPE_INT64

        csr_data = csr.data
        if not csr_data.flags.c_contiguous:
            csr_data = np.ascontiguousarray(csr_data)
        dtype_code = _C_API_DTYPE_FLOAT64 if csr_data.dtype == _NP_FLOAT64 else _C_API_DTYPE_FLOAT32

        csr_indices = csr.indices
        if csr_indices.dtype != _NP_INT32 or not csr_indices.flags.c_contiguous:
            csr_indices = np.ascontiguousarray(csr_indices, dtype=np.int32)

        param_bytes = _param_dict_to_str(kwargs).encode("utf-8") if kwargs else _EMPTY_BYTES
        key = (_FAST_KIND_CSR, predict_type, start_iteration, num_iteration, param_bytes, dtype_code, 0, ncol)
        nelem = len(csr_data)
        if nrow == 0:
            indptr_ptr = 0
            indices_ptr = 0
            data_ptr = 0
        else:
            indptr_ptr = _ndarray_data_addr(indptr)
            if nelem > 0:
                indices_ptr = _ndarray_data_addr(csr_indices)
                data_ptr = _ndarray_data_addr(csr_data)
            else:
                indices_ptr = 0
                data_ptr = 0
        for attempt in range(2):
            entry = self._fast_predict_cache.get(key)
            if entry is None:
                entry = self._create_fast_predict_config(
                    key,
                    _FAST_KIND_CSR,
                    predict_type,
                    start_iteration,
                    num_iteration,
                    param_bytes,
                    dtype_code,
                    0,
                    ncol,
                )
            out_width = entry.out_width
            if out_width == 1 and predict_type not in (_C_API_PREDICT_LEAF_INDEX, _C_API_PREDICT_INTERACTIONS):
                preds = np.empty(nrow, _NP_FLOAT64)
            else:
                preds = np.empty((nrow, out_width), _NP_FLOAT64)
            out_ptr = _ndarray_data_addr(preds) if (nrow > 0 and out_width > 0) else 0
            ret = _FLC_PREDICT_CSR_FAST(
                entry.handle,
                indptr_ptr,
                indptr_type,
                indices_ptr,
                data_ptr,
                nrow + 1,
                nelem,
                None,
                out_ptr,
            )
            if ret == 0:
                if predict_type == _C_API_PREDICT_LEAF_INDEX:
                    return preds.astype(np.int32)
                if predict_type == _C_API_PREDICT_INTERACTIONS:
                    return _reshape_interactions(preds, nrow, self.num_model_per_iteration(), self.num_feature())
                return preds
            msg = _decode_native_text(_LIB.FLC_GetLastError())
            if attempt == 0 and predict_type == _C_API_PREDICT_LEAF_INDEX and "Create a new FastConfig" in msg:
                self._evict_fast_predict_config(key, entry)
                continue
            raise FalcataError(msg)
        raise FalcataError(_decode_native_text(_LIB.FLC_GetLastError()))

    def _cpu_predict_columns_fast(
        self,
        table: _PandasColumnTable,
        start_iteration: int,
        num_iteration: int,
        predict_type: int,
        kwargs: Dict[str, Any],
    ) -> np.ndarray:
        """Low-latency CPU prediction for mixed-dtype/categorical pandas DataFrames using cached FastConfig."""
        nrow = table.nrow
        ncol = table.ncol
        param_bytes = _param_dict_to_str(kwargs).encode("utf-8") if kwargs else _EMPTY_BYTES
        key = (_FAST_KIND_COLS, predict_type, start_iteration, num_iteration, param_bytes, 0, 0, ncol)
        data_ptrs_addr = _ndarray_data_addr(table.data_ptrs)
        na_ptr = _ndarray_data_addr(table.na_mask_ptrs) if table.na_mask_ptrs is not None else 0
        dtypes_addr = _ndarray_data_addr(table.dtypes)
        strides_addr = _ndarray_data_addr(table.strides)
        flags_ptr = _ndarray_data_addr(table.flags) if table.flags is not None else 0
        for attempt in range(2):
            entry = self._fast_predict_cache.get(key)
            if entry is None:
                entry = self._create_fast_predict_config(
                    key,
                    _FAST_KIND_COLS,
                    predict_type,
                    start_iteration,
                    num_iteration,
                    param_bytes,
                    0,
                    0,
                    ncol,
                )
            out_width = entry.out_width
            if out_width == 1 and predict_type not in (
                _C_API_PREDICT_CONTRIB,
                _C_API_PREDICT_LEAF_INDEX,
                _C_API_PREDICT_INTERACTIONS,
            ):
                preds = np.empty(nrow, _NP_FLOAT64)
            else:
                preds = np.empty((nrow, out_width), _NP_FLOAT64)
            out_ptr = _ndarray_data_addr(preds) if (nrow > 0 and out_width > 0) else 0
            ret = _FLC_PREDICT_COLUMNS_FAST(
                entry.handle,
                nrow,
                data_ptrs_addr,
                na_ptr,
                dtypes_addr,
                strides_addr,
                flags_ptr,
                None,
                out_ptr,
            )
            if ret == 0:
                if predict_type == _C_API_PREDICT_LEAF_INDEX:
                    return preds.astype(np.int32)
                if predict_type == _C_API_PREDICT_INTERACTIONS:
                    return _reshape_interactions(preds, nrow, self.num_model_per_iteration(), self.num_feature())
                return preds
            msg = _decode_native_text(_LIB.FLC_GetLastError())
            if attempt == 0 and predict_type == _C_API_PREDICT_LEAF_INDEX and "Create a new FastConfig" in msg:
                self._evict_fast_predict_config(key, entry)
                continue
            raise FalcataError(msg)
        raise FalcataError(_decode_native_text(_LIB.FLC_GetLastError()))

    def _predict_with_offset(
        self,
        data: _FALCATA_PredictDataType,
        start_iteration: int,
        num_iteration: Optional[int],
        raw_score: bool,
        data_has_header: bool,
        validate_features: bool,
        device: Optional[str],
        deterministic: Optional[bool],
        offset: Optional[Any],
        exposure: Optional[Any],
        kwargs: Dict[str, Any],
    ) -> Any:
        values, is_exposure = _offset_argument(offset, exposure)
        # Resolve an open-ended iteration range once so raw prediction and random-forest averaging use the same trees.
        eff_num_iter = num_iteration
        if eff_num_iter is None:
            eff_num_iter = self.best_iteration if start_iteration <= 0 else -1
        if eff_num_iter <= 0:
            total_iter = self.current_iteration()
            start = max(0, start_iteration)
            if total_iter > start:
                eff_num_iter = total_iter - start
        raw_pred = self.predict(
            data=data,
            start_iteration=start_iteration,
            num_iteration=eff_num_iter,
            raw_score=True,
            pred_leaf=False,
            pred_contrib=False,
            data_has_header=data_has_header,
            validate_features=validate_features,
            device=device,
            deterministic=deterministic,
            **kwargs,
        )
        return self._apply_offset(
            raw_pred, values, is_exposure, raw_score, start_iteration, eff_num_iter, deterministic=deterministic
        )

    def _apply_offset(
        self,
        scores: Any,
        offset: Any,
        is_exposure: bool,
        raw_score: bool,
        start_iteration: int = 0,
        num_iteration: Optional[int] = None,
        *,
        from_prediction: bool = False,
        deterministic: Optional[bool] = False,
    ) -> Any:
        """Add an offset to raw scores or predictions (``FLC_BoosterApplyOffset``) where ``scores`` are, and convert them."""
        if num_iteration is None:
            num_iteration = self.best_iteration if start_iteration <= 0 else -1
        n_rows = int(scores.shape[0])
        # empty device arrays have no address
        on_device = hasattr(scores, "__cuda_array_interface__") and n_rows > 0
        stream = 0
        if on_device:
            cai = scores.__cuda_array_interface__
            values = _device_values_like(offset, scores)
            stream = _cuda_array_stream(scores, cai)
            out = scores
            score_ptr, offset_ptr = (int(a.__cuda_array_interface__["data"][0]) for a in (scores, values))
            n_offset = int(values.shape[0])
        else:
            values = np.asarray(_device_values_to_numpy(offset), dtype=np.float64).ravel()
            out = np.array(_device_values_to_numpy(scores), dtype=np.float64, order="C")
            score_ptr, offset_ptr, n_offset = out.ctypes.data, values.ctypes.data, values.size
        if n_offset not in (1, n_rows):
            raise ValueError(f"offset/exposure length ({n_offset}) must match number of rows ({n_rows}).")
        try:
            _safe_call(
                _LIB.FLC_BoosterApplyOffset(
                    self._handle,
                    ctypes.c_void_p(score_ptr),
                    ctypes.c_int64(n_rows),
                    ctypes.c_int(1 if from_prediction else 0),
                    ctypes.c_void_p(offset_ptr),
                    ctypes.c_int64(n_offset),
                    ctypes.c_int(1 if is_exposure else 0),
                    ctypes.c_int(1 if raw_score else 0),
                    ctypes.c_int(start_iteration),
                    ctypes.c_int(num_iteration),
                    ctypes.c_int(1 if on_device else 0),
                    ctypes.c_void_p(stream),
                    ctypes.c_int(1 if deterministic else 0),
                    ctypes.c_void_p(score_ptr),
                )
            )
        except FalcataError as err:
            if "must contain finite" in str(err):
                raise ValueError(str(err)) from None
            raise
        return _numpy_to_device_of(out, scores) if isinstance(out, np.ndarray) else out

    def _has_output_transform(self) -> bool:
        """Return True if this Booster's objective applies a non-identity output conversion."""
        out = ctypes.c_int(0)
        _safe_call(_LIB.FLC_BoosterHasOutputTransform(self._handle, ctypes.byref(out)))
        return bool(out.value)

    def _convert_output_scores(self, raw_scores: np.ndarray) -> np.ndarray:
        """Apply the Booster's objective inverse-link output conversion to raw scores."""
        arr = np.ascontiguousarray(raw_scores, dtype=np.float64)
        out = np.empty_like(arr, dtype=np.float64)
        n_rows = int(arr.shape[0]) if arr.ndim >= 1 else 0
        if n_rows == 0:
            return out
        _safe_call(
            _LIB.FLC_BoosterConvertOutput(
                self._handle,
                ctypes.c_int64(n_rows),
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        )
        return out

    def predict(  # noqa: PLR0911
        self,
        data: _FALCATA_PredictDataType,
        start_iteration: int = 0,
        num_iteration: Optional[int] = None,
        raw_score: bool = False,
        pred_leaf: bool = False,
        pred_contrib: bool = False,
        data_has_header: bool = False,
        validate_features: bool = False,
        device: Optional[str] = None,
        deterministic: Optional[bool] = None,
        *,
        pred_interactions: bool = False,
        offset: Optional[Any] = None,
        exposure: Optional[Any] = None,
        **kwargs: Any,
    ) -> _FALCATA_PredictReturnType:
        """Make a prediction.

        Parameters
        ----------
        data : str, pathlib.Path, numpy array, pandas DataFrame, scipy.sparse, pyarrow Table or polars DataFrame
            Data source for prediction.
            If str or pathlib.Path, it represents the path to a text file (CSV, TSV, or LibSVM).
        start_iteration : int, optional (default=0)
            Start index of the iteration to predict.
            If <= 0, starts from the first iteration.
        num_iteration : int or None, optional (default=None)
            Total number of iterations used in the prediction.
            If None, if the best iteration exists and start_iteration <= 0, the best iteration is used;
            otherwise, all iterations from ``start_iteration`` are used (no limits).
            If <= 0, all iterations from ``start_iteration`` are used (no limits).
        raw_score : bool, optional (default=False)
            Whether to predict raw scores.
        pred_leaf : bool, optional (default=False)
            Whether to predict leaf index.
        pred_contrib : bool, optional (default=False)
            Whether to predict feature contributions using exact Gauss-Legendre Quadrature-TreeSHAP.

            .. note::

                Unlike the shap package, with ``pred_contrib`` we return a matrix with an extra
                column, where the last column is the expected value.
                Pass ``pred_interactions=True`` for native CPU and CUDA exact pairwise SHAP interaction values.
        pred_interactions : bool, optional (default=False)
            Whether to predict exact pairwise SHAP interaction values using Gauss-Legendre
            Quadrature-TreeSHAP (supported on both CPU and ``device="cuda"``, bit-identical across both).
            Returns a tensor of shape ``(n_samples, n_features + 1, n_features + 1)`` for single-output
            models or ``(n_samples, n_classes, n_features + 1, n_features + 1)`` for multiclass models,
            where entry ``[..., -1, -1]`` is the expected value, off-diagonal ``[..., i, j]`` is
            ``phi_{i, j} / 2``, each row sums to the first-order SHAP contribution, and the grand sum
            equals the raw margin prediction. Cannot be combined with ``pred_leaf`` or ``pred_contrib``.

        data_has_header : bool, optional (default=False)
            Whether the data has header.
            Used only if data is str.
        validate_features : bool, optional (default=False)
            If True, ensure that the features used to predict match the ones used to train.
            Used only if data is pandas DataFrame.
        device : str or None, optional (default=None)
            Which predictor evaluates the trees: ``"cuda"`` (Falcata's native GPU predictor), ``"metal"``
            (Falcata's native Apple Silicon Metal predictor), ``"cpu"``, or ``None`` to choose by these rules:

            - a device array (CuPy, PyTorch, or any ``__cuda_array_interface__`` producer) is predicted on
              its GPU, and the result is a device array of the same library (CuPy for other producers);
            - a 2-D numpy array or eligible pandas DataFrame of a model configured with ``device_type="cuda"``,
              without ``pred_contrib``, on a build and machine that can run the CUDA predictor,
              is predicted on the GPU only when a cost estimate expects the GPU to finish first by a clear margin and
              the call's device buffers fit (its rows and result, at most 256 MiB and at most a tenth of the free
              device memory; a device whose free memory cannot be read means the CPU). The estimate
              weighs the rows, the split nodes a row passes in the predicted trees, the columns, the copies to and
              from the device, the CPU predictor's threads, and whether this process has loaded the CUDA
              predictor yet and this model is already on the device. Its constants were measured on one machine
              (an RTX 5090 with a 16-core CPU; docs/performance.md, section 8), so on other hardware it can miss
              a speedup; pass ``device="cuda"`` or ``device="cpu"`` to choose. Whichever predictor it picks, the
              result is the CPU predictor's bit for bit (see ``deterministic``) and a numpy array. Every check
              that can choose the CPU runs on the host first, so a call that ends on the CPU never initializes
              CUDA; a call the estimate sends to the GPU initializes CUDA in this process, like ``device="cuda"``.
              A process that forks children which use the GPU should predict with ``device="cpu"`` before
              forking;
            - everything else (other inputs, ``pred_contrib`` on a host array) uses the CPU
              predictor.

            Both predictors send every row to the same leaves: leaf indices and feature contributions of the
            CUDA predictor are bit-identical to the CPU predictor's. Raw scores (and the normal predictions
            converted from them by the same code) are bit-identical in the deterministic mode; the default mode
            of ``device="cuda"`` and of device arrays adds the leaf values in another fixed order, which changes
            the last digits (see ``deterministic``). A failure of the CUDA predictor is raised, never retried on
            the CPU.
            ``pred_early_stop`` is supported natively on the GPU with exact CPU-parity gating and in-order
            accumulation. ``Booster.cuda_predict_stats`` reports the device memory of the last CUDA prediction (the
            cached model and the call's own buffers) and how a host input was split into row chunks.
        deterministic : bool or None, optional (default=None)
            How the GPU predictor (CUDA or Metal) adds each output's leaf values; the CPU predictor always adds
            them in tree order and ignores this. ``None`` is ``True`` when ``device=None`` sends a host array to
            the GPU (so that the choice of predictor never changes a result) and ``False`` otherwise
            (``device="cuda"``, ``device="metal"``, or device arrays).

            - ``False`` (fast): on CUDA, sums in a fixed pairwise order -- groups of 8 iterations in tree order,
              then a binary tree over the groups -- so a row gets the same bits in any batch, call, and GPU.
              On Metal, uses fast float32 / double-float accumulation whose kernel schedule can vary with batch
              shape (slightly changing the last float32 digits across batches).
            - ``True``: in tree order using exact IEEE-754 float64 arithmetic, as the CPU predictor does: raw
              scores and normal predictions are bit-identical to ``device="cpu"`` in any batch, at a lower speed
              on small batches.

            Vector-leaf models always add in tree order.
        offset : float, array-like or None, optional (default=None)
            One value, or one per row, added once to the raw score of every output, before the objective converts
            it. A log-link objective such as ``poisson`` multiplies its prediction by ``exp(offset)``. A random
            forest converts the average of its trees plus the offset, while its raw scores are their sum.
            An offset common to all classes cancels in the softmax of ``multiclass``. A multiclass random forest
            has no softmax: it normalizes its class shares plus the offset, so its probabilities do change.
            NumPy and device arrays are accepted for any kind of ``data``; the result is where it is without
            ``offset``. Not available for ``pred_leaf``, ``pred_contrib`` and ``pred_interactions``.
        exposure : float, array-like or None, optional (default=None)
            Positive values: the same as ``offset=log(exposure)``. Specify at most one of the two.
        **kwargs
            Other parameters for the prediction.

        Returns
        -------
        result : numpy array, scipy.sparse or list of scipy.sparse
            Prediction result.
            Can be sparse or a list of sparse objects (each element represents predictions for one class) for feature contributions (when ``pred_contrib=True``).
        """
        if num_iteration is None:
            if start_iteration <= 0:
                num_iteration = self.best_iteration
            else:
                num_iteration = -1
        if kwargs and "use_fil" in kwargs:
            raise TypeError(
                "predict() no longer takes use_fil: the Forest Inference Library path was removed; Falcata predicts "
                "on the GPU with its own CUDA predictor (see the device argument)"
            )
        if _is_anndata(data):
            ad_layer = kwargs.pop("layer", None)
            data, _ = _extract_anndata_matrix(data, layer=ad_layer)
        is_ndarray = type(data) is np.ndarray
        is_exact_df = type(data) is pd_DataFrame
        is_exact_csr = _is_scipy_csr(data) and type(data).__module__.startswith("scipy.sparse")
        if pred_interactions and (pred_leaf or pred_contrib):
            raise ValueError("pred_interactions cannot be combined with pred_leaf or pred_contrib")
        if offset is not None and exposure is not None:
            raise ValueError("Specify at most one of offset or exposure.")
        if (offset is not None or exposure is not None) and (pred_leaf or pred_contrib or pred_interactions):
            raise ValueError("offset/exposure cannot be combined with pred_leaf, pred_contrib, or pred_interactions.")
        if offset is not None or exposure is not None:
            return self._predict_with_offset(
                data=data,
                start_iteration=start_iteration,
                num_iteration=num_iteration,
                raw_score=raw_score,
                data_has_header=data_has_header,
                validate_features=validate_features,
                device=device,
                deterministic=deterministic,
                offset=offset,
                exposure=exposure,
                kwargs=kwargs,
            )
        predict_type = _C_API_PREDICT_NORMAL
        if raw_score:
            predict_type = _C_API_PREDICT_RAW_SCORE
        if pred_leaf:
            predict_type = _C_API_PREDICT_LEAF_INDEX
        if pred_contrib:
            predict_type = _C_API_PREDICT_CONTRIB
        if pred_interactions:
            predict_type = _C_API_PREDICT_INTERACTIONS
        if device == "auto":
            device = None
        if is_ndarray or is_exact_df or is_exact_csr:
            cai = None
            if device == "cpu":
                chosen = "cpu"
            elif device is None and not self._trained_on_cuda() and not self._trained_on_metal():
                self._last_auto_predict = None
                chosen = "cpu"
            else:
                chosen = self._predict_device(data, device, kwargs, False, start_iteration, num_iteration, predict_type)
        else:
            cai = getattr(data, "__cuda_array_interface__", None)
            chosen = self._predict_device(
                data, device, kwargs, cai is not None, start_iteration, num_iteration, predict_type
            )
        if chosen in ("cuda", "metal"):
            if cai is None and isinstance(data, pd_DataFrame):
                if validate_features:
                    _validate_dataframe_feature_names(self._handle, data)
                data = _data_from_pandas(
                    data=data,
                    feature_name=[],
                    categorical_feature=[],
                    pandas_categorical=self.pandas_categorical,
                )[0]
            if deterministic is None:
                # device=None chose the GPU for a host array/DataFrame: the in-order sum, so that the result is the
                # CPU predictor's bit for bit whichever predictor the cost rule picked
                deterministic = device is None and cai is None and not _is_mps_tensor(data)
            if chosen == "cuda":
                if cai is None and _is_scipy_csr(data):
                    out: _FALCATA_PredictReturnType = self._cuda_predict_csr(
                        csr=data,
                        start_iteration=start_iteration,
                        num_iteration=num_iteration,
                        predict_type=predict_type,
                        kwargs=kwargs,
                        deterministic=deterministic,
                    )
                elif cai is None and _is_scipy_csc(data):
                    out = self._cuda_predict_csc(
                        csc=data,
                        start_iteration=start_iteration,
                        num_iteration=num_iteration,
                        predict_type=predict_type,
                        kwargs=kwargs,
                        deterministic=deterministic,
                    )
                elif cai is None and _is_arrow_dataframe(data):
                    out = self._cuda_predict_arrow(
                        data=data,
                        start_iteration=start_iteration,
                        num_iteration=num_iteration,
                        predict_type=predict_type,
                        kwargs=kwargs,
                        deterministic=deterministic,
                    )
                else:
                    out = self._cuda_predict(
                        data=data,
                        start_iteration=start_iteration,
                        num_iteration=num_iteration,
                        predict_type=predict_type,
                        kwargs=kwargs,
                        cai=cai,
                        deterministic=deterministic,
                    )
            else:
                out = self._metal_predict(
                    data=data,
                    start_iteration=start_iteration,
                    num_iteration=num_iteration,
                    predict_type=predict_type,
                    kwargs=kwargs,
                    deterministic=deterministic,
                )
            return out
        if _LIB is _DEFAULT_LIB:
            if (
                type(data) is np.ndarray
                and _FLC_PREDICT_MAT_FAST is not None
                and not (pred_leaf and pred_contrib)
                and data.ndim == 2
            ):
                dtype = data.dtype
                nrow, ncol = data.shape
                if (dtype == _NP_FLOAT64 or dtype == _NP_FLOAT32) and 0 <= nrow <= _MAX_INT32:
                    return self._cpu_predict_np2d_fast(
                        data,
                        dtype,
                        nrow,
                        ncol,
                        start_iteration,
                        num_iteration,
                        predict_type,
                        kwargs,
                    )
            if _is_scipy_csr(data) and _FLC_PREDICT_CSR_FAST is not None and predict_type != _C_API_PREDICT_CONTRIB:
                csr = _canonical_sparse(data)
                nrow = len(csr.indptr) - 1
                ncol = csr.shape[1]
                data_dtype = csr.data.dtype
                indptr_dtype = csr.indptr.dtype
                if (
                    0 <= nrow <= _MAX_INT32
                    and 0 < ncol < _MAX_INT32
                    and csr.indptr.ndim == 1
                    and csr.data.ndim == 1
                    and csr.indices.ndim == 1
                    and (data_dtype == _NP_FLOAT64 or data_dtype == _NP_FLOAT32)
                    and (indptr_dtype == _NP_INT32 or indptr_dtype == _NP_INT64)
                ):
                    return self._cpu_predict_csr_fast(
                        csr,
                        nrow,
                        ncol,
                        start_iteration,
                        num_iteration,
                        predict_type,
                        kwargs,
                    )
            if (
                isinstance(data, pd_DataFrame)
                and not (pred_leaf and pred_contrib)
                and len(data.shape) == 2
                and 1 <= data.shape[0] <= _MAX_INT32
                and data.shape[1] >= 1
            ):
                single_dt = _single_numeric_block_dtype(data)
                if (
                    single_dt is not None
                    and (single_dt == _NP_FLOAT64 or single_dt == _NP_FLOAT32)
                    and _FLC_PREDICT_MAT_FAST is not None
                ):
                    if validate_features:
                        _validate_dataframe_feature_names(self._handle, data)
                    if self.pandas_categorical is not None and len(self.pandas_categorical) != 0:
                        raise ValueError("train and valid dataset categorical_feature do not match.")
                    mat = data.to_numpy(dtype=single_dt, copy=False)
                    return self._cpu_predict_np2d_fast(
                        mat,
                        mat.dtype,
                        mat.shape[0],
                        mat.shape[1],
                        start_iteration,
                        num_iteration,
                        predict_type,
                        kwargs,
                    )
                if (
                    _FLC_PREDICT_COLUMNS_FAST is not None
                    and (single_dt is None or single_dt.type not in _SINGLE_BLOCK_ZERO_COPY_DTYPES)
                    and not (kwargs and kwargs.get("missing_sentinel") not in (None, ""))
                ):
                    if validate_features:
                        _validate_dataframe_feature_names(self._handle, data)
                    col_table = _columns_from_pandas(
                        data=data,
                        feature_name=[],
                        categorical_feature=[],
                        pandas_categorical=self.pandas_categorical,
                    )[0]
                    return self._cpu_predict_columns_fast(
                        table=col_table,
                        start_iteration=start_iteration,
                        num_iteration=num_iteration,
                        predict_type=predict_type,
                        kwargs=kwargs,
                    )
        predictor = _InnerPredictor.from_booster(
            booster=self,
            pred_parameter=kwargs,
        )
        return predictor.predict(
            data=data,
            start_iteration=start_iteration,
            num_iteration=num_iteration,
            raw_score=raw_score,
            pred_leaf=pred_leaf,
            pred_contrib=pred_contrib,
            pred_interactions=pred_interactions,
            data_has_header=data_has_header,
            validate_features=validate_features,
        )

    def shap_explanation(
        self,
        data: Any,
        start_iteration: int = 0,
        num_iteration: Optional[int] = None,
        *,
        output_names: Optional[Iterable[Any]] = None,
        **kwargs: Any,
    ) -> Any:
        """Explain predictions as a ``shap.Explanation``, ready for shap's plots.

        Needs the ``shap`` package, imported only when this is called. The values come from Falcata's own exact
        TreeSHAP (``pred_contrib=True``), not from shap's explainers, and differ from the ``pred_contrib`` matrix in
        two ways:

        - they are contributions of the columns of the input. A model with embedded pools (target statistics,
          feature interactions, oblique projections) also splits on features it computes from those columns; each
          computed feature's contribution is divided over the columns it comes from, an oblique projection by
          absolute weight and most others equally;
        - for a random forest they are divided by the number of trees per output, because its output is an average.

        For every row ``values.sum(axis=1) + base_values`` is the margin the model's output transform (such as the
        sigmoid) is applied to.

        Parameters
        ----------
        data : numpy array, pandas DataFrame, scipy.sparse, pyarrow Table, polars DataFrame or device array
            Rows to explain.
        start_iteration : int, optional (default=0)
            Start index of the iteration to explain.
        num_iteration : int or None, optional (default=None)
            Number of iterations to explain, with the meaning it has in ``predict()``.
        output_names : sequence or None, optional (default=None)
            Names of the classes or targets of a model with more than one output.
        **kwargs
            Other arguments of ``predict()``, such as ``device="cuda"``.

        Returns
        -------
        explanation : shap.Explanation
            ``values`` has shape (rows, columns), or (rows, columns, outputs) for a model with several outputs, and
            ``base_values`` (rows,) or (rows, outputs). For a DataFrame with categorical columns ``data`` holds the
            category codes and ``display_data`` the original values.

        Raises
        ------
        FalcataError
            For models without exact contributions: linear trees, sparse oblique splits, vector leaves, and
            composites with a clipped, log1p-target, random Fourier feature, neural or stacked part.
        """
        from .explain import _shap_explanation  # noqa: PLC0415

        return _shap_explanation(
            self,
            data,
            predict=self.predict,
            start_iteration=start_iteration,
            num_iteration=num_iteration,
            output_names=output_names,
            **kwargs,
        )

    def predict_virtual_ensemble(
        self,
        data: _FALCATA_PredictDataType,
        virtual_ensembles_count: int = 10,
        predict_type: str = "total_uncertainty",
        start_iteration: int = 0,
        num_iteration: Optional[int] = None,
        raw_score: bool = False,
        validate_features: bool = False,
        device: Optional[str] = None,
        deterministic: Optional[bool] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Predict virtual ensemble members or epistemic/aleatoric uncertainty in a single pass.

        Evaluates ``virtual_ensembles_count`` truncated prefix models spanning
        ``[start_iteration, end_iteration]`` while walking every tree in the forest once.
        Pairs with ``objective="rmse_with_uncertainty"`` and SGLB (``langevin=True``,
        ``model_shrink_rate > 0``) to decompose total predictive uncertainty into
        knowledge (epistemic) and data (aleatoric) uncertainty (Malinin et al., ICLR 2021).

        Parameters
        ----------
        data : numpy array, pandas DataFrame, or scipy sparse matrix
            Input features to predict on.
        virtual_ensembles_count : int, optional (default=10)
            Number of virtual ensemble prefix models (>= 2).
        predict_type : str, optional (default="total_uncertainty")
            - ``"total_uncertainty"`` (or ``"TotalUncertainty"``): aggregated summary per row:
              * ``rmse_with_uncertainty``: ``(n, 3)`` -> ``[mean, knowledge_var, data_var]``
              * binary classification: ``(n, 3)`` -> ``[mean_prob, knowledge_mi, data_entropy]``
              * multiclass classification: ``(n, 3)`` -> ``[total_entropy, knowledge_mi, data_entropy]``
              * scalar regression/survival/ranking: ``(n, 2)`` -> ``[mean, knowledge_var]``
              * multi-target regression (``C > 1``): ``(n, C, 2)`` -> ``[mean_c, knowledge_var_c]``
            - ``"virt_ensembles"`` (or ``"VirtEnsembles"`` / ``"members"``):
              predictions of each virtual member, shape ``(n, K)`` (1 output) or ``(n, K, C)`` (``C > 1``).
        start_iteration : int, optional (default=0)
            First virtual prefix endpoint ``e_0`` (each virtual member sums trees ``0 .. e_m - 1``).
            When ``<= 0``, defaults to ``max(1, end_iteration // 2)`` (burn-in cutoff). If fewer than
            ``virtual_ensembles_count`` distinct iterations remain in ``[start_iteration, end_iteration]``,
            ``e_0`` is shifted earlier so all ``K`` endpoints are strictly increasing.
        num_iteration : int or None, optional (default=None)
            Absolute final iteration endpoint ``end_iteration`` (unlike :meth:`predict`, this is an absolute
            end rather than an offset from ``start_iteration``). If None, uses ``best_iteration`` if set,
            else all iterations.
        raw_score : bool, optional (default=False)
            If True, skip the objective's output transform (for multi-output objectives such as
            ``rmse_with_uncertainty``, ``total_uncertainty`` with ``raw_score=True`` returns shape
            ``(n, C, 2)`` with mean and variance of each raw channel; not supported with
            ``total_uncertainty`` on ``average_output`` Random Forests).
        validate_features : bool, optional (default=False)
            If True and ``data`` is a pandas DataFrame, verify feature names match training.
        device : str or None, optional (default=None)
            ``"cpu"``, ``"cuda"``/``"gpu"``, ``"metal"``, or ``None`` (auto-routes like :meth:`predict`).
        deterministic : bool or None, optional (default=None)
            When predicting on CUDA, forces exact tree-order summation (defaults to True under ``device=None``,
            False under explicit ``device="cuda"``).
        **kwargs
            Additional prediction parameters (e.g. ``num_threads``, ``gpu_device_id``, ``predict_disable_shape_check``).

        Returns
        -------
        result : numpy.ndarray
            Virtual ensemble predictions or decomposed uncertainty estimates.
        """
        pt_norm = str(predict_type).strip().lower()
        if pt_norm in ("total_uncertainty", "totaluncertainty", "uncertainty"):
            ve_type = _C_API_VIRTUAL_ENSEMBLE_TOTAL_UNCERTAINTY
        elif pt_norm in ("virt_ensembles", "virtensembles", "members"):
            ve_type = _C_API_VIRTUAL_ENSEMBLE_MEMBERS
        else:
            raise ValueError(f"predict_type must be 'total_uncertainty' or 'virt_ensembles', got {predict_type!r}")
        if virtual_ensembles_count < 2:
            raise ValueError(f"virtual_ensembles_count must be >= 2, got {virtual_ensembles_count}")

        if num_iteration is None:
            num_iteration = self.best_iteration if self.best_iteration > 0 else -1

        if isinstance(data, pd_DataFrame):
            if validate_features:
                _validate_dataframe_feature_names(self._handle, data)
            if data.shape[0] == 0:
                mat = np.empty((0, data.shape[1]), dtype=np.float32)
            else:
                mat = _data_from_pandas(
                    data=data,
                    feature_name=[],
                    categorical_feature=[],
                    pandas_categorical=self.pandas_categorical,
                )[0]
        elif _is_scipy_spmatrix(data):
            mat = data.toarray()
        else:
            mat = np.asarray(data)

        if mat.ndim != 2:
            raise ValueError(f"Expected 2D input for predict_virtual_ensemble, got {mat.ndim}D array")

        if device == "auto":
            device = None
        if device == "cpu":
            chosen = "cpu"
        elif device is None and not (self._trained_on_cuda() or self._trained_on_metal()):
            chosen = "cpu"
        else:
            chosen = self._predict_device(mat, device, kwargs, False, 0, num_iteration, _C_API_PREDICT_RAW_SCORE)
        device_code = 2 if chosen == "metal" else (1 if chosen == "cuda" else 0)
        if deterministic is None:
            deterministic = device is None if device_code != 0 else False

        if mat.dtype not in (np.float32, np.float64):
            mat = mat.astype(np.float32 if device_code != 0 else np.float64, copy=False)
        if not (mat.flags.c_contiguous or mat.flags.f_contiguous):
            mat = np.ascontiguousarray(mat)

        nrow, ncol = mat.shape
        is_row_major = 1 if mat.flags.c_contiguous else 0
        ptr_data = mat.ctypes.data_as(ctypes.c_void_p)
        type_ptr_data = _C_API_DTYPE_FLOAT32 if mat.dtype == np.float32 else _C_API_DTYPE_FLOAT64
        param_str = _c_str(_param_dict_to_str(kwargs)) if kwargs else _EMPTY_C_STR

        width_c = ctypes.c_int32(0)
        _safe_call(
            _LIB.FLC_BoosterVirtualEnsembleOutputWidth(
                self._handle,
                ctypes.c_int(virtual_ensembles_count),
                ctypes.c_int(ve_type),
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                ctypes.c_int(1 if raw_score else 0),
                ctypes.byref(width_c),
            )
        )
        width = int(width_c.value)
        out_preds = np.empty(nrow * width, dtype=np.float64)
        out_len = ctypes.c_int64(0)
        out_width = ctypes.c_int32(0)
        _safe_call(
            _LIB.FLC_BoosterPredictVirtualEnsembleForMatEx(
                self._handle,
                ptr_data,
                ctypes.c_int(type_ptr_data),
                ctypes.c_int32(nrow),
                ctypes.c_int32(ncol),
                ctypes.c_int(is_row_major),
                ctypes.c_int(virtual_ensembles_count),
                ctypes.c_int(ve_type),
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                ctypes.c_int(1 if raw_score else 0),
                ctypes.c_int(device_code),
                ctypes.c_int(1 if deterministic else 0),
                param_str,
                ctypes.c_int64(out_preds.size),
                ctypes.byref(out_len),
                ctypes.byref(out_width),
                out_preds.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        )
        num_out = self._predict_output_width(_C_API_PREDICT_RAW_SCORE, 0, num_iteration)
        if ve_type == _C_API_VIRTUAL_ENSEMBLE_MEMBERS:
            if num_out == 1:
                return out_preds.reshape((nrow, virtual_ensembles_count))
            return out_preds.reshape((nrow, virtual_ensembles_count, num_out))
        if num_out > 1 and width == 2 * num_out:
            return out_preds.reshape((nrow, num_out, 2))
        return out_preds.reshape((nrow, width))

    def _prepare_pgbm_matrix(
        self,
        data: _FALCATA_PredictDataType,
        validate_features: bool,
        device: Optional[str],
        start_iteration: int,
        num_iteration: int,
        kwargs: Dict[str, Any],
    ) -> Tuple[np.ndarray, int]:
        if isinstance(data, pd_DataFrame):
            if validate_features:
                _validate_dataframe_feature_names(self._handle, data)
            if data.shape[0] == 0:
                mat = np.empty((0, data.shape[1]), dtype=np.float32)
            else:
                mat = _data_from_pandas(
                    data=data,
                    feature_name=[],
                    categorical_feature=[],
                    pandas_categorical=self.pandas_categorical,
                )[0]
        elif _is_scipy_spmatrix(data):
            mat = data.toarray()
        else:
            mat = np.asarray(data)

        if mat.ndim != 2:
            raise ValueError(f"Expected 2D input for PGBM prediction/calibration, got {mat.ndim}D array")
        if mat.shape[0] > 2_147_483_647 or mat.shape[1] > 2_147_483_647:
            raise ValueError(f"Matrix shape {mat.shape} exceeds int32 C API limit")

        if device == "auto":
            device = None
        if device == "cpu":
            chosen = "cpu"
        elif device is None and not (self._trained_on_cuda() or self._trained_on_metal()):
            chosen = "cpu"
        else:
            chosen = self._predict_device(
                mat, device, kwargs, False, start_iteration, num_iteration, _C_API_PREDICT_LEAF_INDEX
            )
        device_code = 2 if chosen == "metal" else (1 if chosen == "cuda" else 0)
        if mat.dtype not in (np.float32, np.float64):
            mat = mat.astype(np.float32 if device_code != 0 else np.float64, copy=False)
        if not (mat.flags.c_contiguous or mat.flags.f_contiguous):
            mat = np.ascontiguousarray(mat)
        return mat, device_code

    def predict_pgbm(
        self,
        data: _FALCATA_PredictDataType,
        *,
        start_iteration: int = 0,
        num_iteration: Optional[int] = None,
        tree_correlation: Optional[float] = None,
        init_var: Optional[float] = None,
        raw_score: bool = False,
        validate_features: bool = False,
        device: Optional[str] = None,
        **kwargs: Any,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict PGBM-style propagated mean and variance for each row.

        Requires a Booster trained with ``pgbm_leaf_variance=True``. Uses the
        per-leaf delta-method variances recorded during training and propagates
        predictive variance through the ensemble:
        ``var_t = max(0, var_{t-1} + v_t - 2 * tree_correlation * sqrt(var_{t-1} * v_t))``.

        Parameters
        ----------
        data : numpy.ndarray, pandas.DataFrame, or scipy.sparse matrix
            2D feature matrix to predict.
        start_iteration : int, optional (default=0)
            First iteration index (0-based).
        num_iteration : int or None, optional (default=None)
            Number of iterations to evaluate. If None, uses ``best_iteration`` if set,
            else all remaining iterations.
        tree_correlation : float or None, optional (default=None)
            Cross-tree correlation in ``[-1.0, 0.5]``. If None, uses the model's stored
            ``pgbm_tree_correlation`` (default ``0.03`` or calibrated value).
        init_var : float or None, optional (default=None)
            Override for baseline variance ``V_0 >= 0.0``. If None, uses the model's
            stored baseline variance (default ``0.0``).
        raw_score : bool, optional (default=False)
            If True, skip objective output transforms and return raw-space ``(mean, var)``.
        validate_features : bool, optional (default=False)
            If True and ``data`` is a pandas DataFrame, verify feature names match training.
        device : str or None, optional (default=None)
            ``"cpu"``, ``"cuda"``/``"gpu"``, ``"metal"``, or ``None`` (auto-routes like :meth:`predict`).
        **kwargs
            Additional prediction parameters (e.g. ``num_threads``, ``gpu_device_id``).

        Returns
        -------
        mean : numpy.ndarray of shape (nrow,)
            Predicted mean for each row.
        variance : numpy.ndarray of shape (nrow,)
            Propagated predictive variance for each row (always ``>= 0.0``).
        """
        if num_iteration is None:
            num_iteration = self.best_iteration if self.best_iteration > 0 else -1
        tc_c = None
        tc_ptr = None
        if tree_correlation is not None:
            tc = float(tree_correlation)
            if not math.isfinite(tc) or tc < -1.0 or tc > 0.5:
                raise ValueError(f"tree_correlation must be finite and in [-1.0, 0.5], got {tree_correlation!r}")
            tc_c = ctypes.c_double(tc)
            tc_ptr = ctypes.byref(tc_c)
        iv_c = None
        iv_ptr = None
        if init_var is not None:
            iv = float(init_var)
            if not math.isfinite(iv) or iv < 0.0:
                raise ValueError(f"init_var must be finite and >= 0.0, got {init_var!r}")
            iv_c = ctypes.c_double(iv)
            iv_ptr = ctypes.byref(iv_c)

        mat, device_code = self._prepare_pgbm_matrix(
            data, validate_features, device, start_iteration, num_iteration, kwargs
        )
        nrow, ncol = mat.shape
        is_row_major = 1 if mat.flags.c_contiguous else 0
        ptr_data = mat.ctypes.data_as(ctypes.c_void_p)
        type_ptr_data = _C_API_DTYPE_FLOAT32 if mat.dtype == np.float32 else _C_API_DTYPE_FLOAT64
        param_str = _c_str(_param_dict_to_str(kwargs)) if kwargs else _EMPTY_C_STR

        out_buf = np.empty(nrow * 2, dtype=np.float64)
        out_len = ctypes.c_int64(0)
        _safe_call(
            _LIB.FLC_BoosterPredictPGBMForMatEx(
                self._handle,
                ptr_data,
                ctypes.c_int(type_ptr_data),
                ctypes.c_int32(nrow),
                ctypes.c_int32(ncol),
                ctypes.c_int(is_row_major),
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                tc_ptr,
                iv_ptr,
                ctypes.c_int(1 if raw_score else 0),
                ctypes.c_int(device_code),
                param_str,
                ctypes.c_int64(out_buf.size),
                ctypes.byref(out_len),
                out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        )
        out_2d = out_buf.reshape((nrow, 2))
        return out_2d[:, 0].copy(), out_2d[:, 1].copy()

    def partial_dependence(
        self,
        features: Any,
        X: Optional[Any] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Compute 1D, 2D, or k-D partial dependence using Falcata's native C++/CUDA engine.

        See :func:`falcata.partial_dependence` for full parameter documentation.
        """
        from .explain import partial_dependence as _partial_dependence  # noqa: PLC0415

        return _partial_dependence(self, features, X=X, **kwargs)

    def predict_pgbm_interval(
        self,
        data: _FALCATA_PredictDataType,
        *,
        alpha: float = 0.1,
        start_iteration: int = 0,
        num_iteration: Optional[int] = None,
        tree_correlation: Optional[float] = None,
        init_var: Optional[float] = None,
        raw_score: bool = False,
        validate_features: bool = False,
        device: Optional[str] = None,
        **kwargs: Any,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict symmetric Gaussian ``(1 - alpha)`` intervals from PGBM mean and variance.

        Parameters
        ----------
        data : numpy.ndarray, pandas.DataFrame, or scipy.sparse matrix
            2D feature matrix to predict.
        alpha : float, optional (default=0.1)
            Miscoverage level in ``(0, 1)`` (e.g. ``0.1`` for 90% intervals).
        start_iteration : int, optional (default=0)
            First iteration index (0-based).
        num_iteration : int or None, optional (default=None)
            Number of iterations to evaluate.
        tree_correlation : float or None, optional (default=None)
            Cross-tree correlation in ``[-1.0, 0.5]`` (None uses model default).
        init_var : float or None, optional (default=None)
            Baseline variance override ``>= 0.0`` (None uses model baseline variance, default ``0.0``).
        raw_score : bool, optional (default=False)
            If True, compute intervals in raw-score space.
        validate_features : bool, optional (default=False)
            If True and ``data`` is a pandas DataFrame, verify feature names match training.
        device : str or None, optional (default=None)
            ``"cpu"``, ``"cuda"``/``"gpu"``, or ``None``.
        **kwargs
            Additional prediction parameters.

        Returns
        -------
        mean : numpy.ndarray of shape (nrow,)
            Predicted mean.
        lower : numpy.ndarray of shape (nrow,)
            Lower interval bound ``mean - z_{1 - alpha/2} * sqrt(variance)``.
        upper : numpy.ndarray of shape (nrow,)
            Upper interval bound ``mean + z_{1 - alpha/2} * sqrt(variance)``.
        """
        alpha_f = float(alpha)
        if not math.isfinite(alpha_f) or not (0.0 < alpha_f < 1.0):
            raise ValueError(f"alpha must be finite and strictly in (0, 1), got {alpha!r}")
        mean, var = self.predict_pgbm(
            data,
            start_iteration=start_iteration,
            num_iteration=num_iteration,
            tree_correlation=tree_correlation,
            init_var=init_var,
            raw_score=raw_score,
            validate_features=validate_features,
            device=device,
            **kwargs,
        )
        mean_c = np.ascontiguousarray(mean, dtype=np.float64)
        var_c = np.ascontiguousarray(var, dtype=np.float64)
        nrow = int(mean_c.shape[0])
        lower = np.empty(nrow, dtype=np.float64)
        upper = np.empty(nrow, dtype=np.float64)
        _safe_call(
            _LIB.FLC_BoosterPGBMIntervals(
                mean_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if nrow > 0 else None,
                var_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if nrow > 0 else None,
                ctypes.c_int64(nrow),
                ctypes.c_double(alpha_f),
                lower.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if nrow > 0 else None,
                upper.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if nrow > 0 else None,
            )
        )
        return mean, lower, upper

    def calibrate_pgbm(
        self,
        data: _FALCATA_PredictDataType,
        label: _FALCATA_LabelType,
        *,
        sample_weight: Optional[_FALCATA_WeightType] = None,
        start_iteration: int = 0,
        num_iteration: Optional[int] = None,
        init_var: Optional[float] = None,
        raw_score: bool = False,
        validate_features: bool = False,
        device: Optional[str] = None,
        update_booster: bool = True,
        **kwargs: Any,
    ) -> Tuple[float, float]:
        """Calibrate ``pgbm_tree_correlation`` in ``[-1.0, 0.5]`` by minimizing Gaussian NLL on validation data.

        Parameters
        ----------
        data : numpy.ndarray, pandas.DataFrame, or scipy.sparse matrix
            2D validation feature matrix.
        label : array-like of shape (nrow,)
            Validation target values.
        sample_weight : array-like of shape (nrow,) or None, optional (default=None)
            Optional non-negative sample weights.
        start_iteration : int, optional (default=0)
            First iteration index (0-based).
        num_iteration : int or None, optional (default=None)
            Number of iterations to evaluate.
        init_var : float or None, optional (default=None)
            Override for baseline variance ``V_0 >= 0.0`` (None uses model baseline variance).
        raw_score : bool, optional (default=False)
            If True, calibrate in raw-score space.
        validate_features : bool, optional (default=False)
            If True and ``data`` is a pandas DataFrame, verify feature names match training.
        device : str or None, optional (default=None)
            ``"cpu"``, ``"cuda"``/``"gpu"``, or ``None``.
        update_booster : bool, optional (default=True)
            If True, store the calibrated correlation as this Booster's default ``pgbm_tree_correlation``
            (persisted across future :meth:`predict_pgbm` calls and model serialization).
        **kwargs
            Additional prediction parameters.

        Returns
        -------
        tree_correlation : float
            Calibrated ``tree_correlation`` in ``[-1.0, 0.5]``.
        best_nll : float
            Achieved validation Gaussian NLL at the calibrated correlation.
        """
        if num_iteration is None:
            num_iteration = self.best_iteration if self.best_iteration > 0 else -1
        iv_c = None
        iv_ptr = None
        if init_var is not None:
            iv = float(init_var)
            if not math.isfinite(iv) or iv < 0.0:
                raise ValueError(f"init_var must be finite and >= 0.0, got {init_var!r}")
            iv_c = ctypes.c_double(iv)
            iv_ptr = ctypes.byref(iv_c)

        mat, device_code = self._prepare_pgbm_matrix(
            data, validate_features, device, start_iteration, num_iteration, kwargs
        )
        nrow, ncol = mat.shape
        y = np.ascontiguousarray(np.asarray(label, dtype=np.float64)).ravel()
        if y.shape[0] != nrow:
            raise ValueError(f"label length ({y.shape[0]}) does not match data rows ({nrow})")
        w_ptr = None
        if sample_weight is not None:
            w = np.ascontiguousarray(np.asarray(sample_weight, dtype=np.float64)).ravel()
            if w.shape[0] != nrow:
                raise ValueError(f"sample_weight length ({w.shape[0]}) does not match data rows ({nrow})")
            w_ptr = w.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        is_row_major = 1 if mat.flags.c_contiguous else 0
        ptr_data = mat.ctypes.data_as(ctypes.c_void_p)
        type_ptr_data = _C_API_DTYPE_FLOAT32 if mat.dtype == np.float32 else _C_API_DTYPE_FLOAT64
        param_str = _c_str(_param_dict_to_str(kwargs)) if kwargs else _EMPTY_C_STR

        out_corr = ctypes.c_double(0.0)
        out_nll = ctypes.c_double(0.0)
        _safe_call(
            _LIB.FLC_BoosterCalibratePGBMEx(
                self._handle,
                ptr_data,
                ctypes.c_int(type_ptr_data),
                ctypes.c_int32(nrow),
                ctypes.c_int32(ncol),
                ctypes.c_int(is_row_major),
                y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                w_ptr,
                ctypes.c_int(start_iteration),
                ctypes.c_int(num_iteration),
                iv_ptr,
                ctypes.c_int(1 if raw_score else 0),
                ctypes.c_int(device_code),
                ctypes.c_int(1 if update_booster else 0),
                param_str,
                ctypes.byref(out_corr),
                ctypes.byref(out_nll),
            )
        )
        return float(out_corr.value), float(out_nll.value)

    def ordinal_info(self) -> Optional[Dict[str, Any]]:
        """Get the thresholds and expected-value weights of an ``objective="ordinal_cdf"`` Booster.

        Returns
        -------
        info : dict or None
            None for any other objective. Otherwise ``thresholds`` (ascending; output ``k`` of :meth:`predict` is
            ``P(y >= t)`` for ``t > 0`` and ``P(y <= t)`` for ``t <= 0``), ``coefficients`` (the signed interval
            width of each threshold) and ``center``: the expected value is ``center + probabilities @ coefficients``.
        """
        return _ordinal_info(self._handle)

    def _ordinal_expected_value(self, probabilities: Any) -> Any:
        """Reduce ordinal_cdf tail probabilities to one expected value per row, in the memory they are in."""
        cai = getattr(probabilities, "__cuda_array_interface__", None)
        stream = 0
        if cai is not None:
            if cai["typestr"][1:] != "f8":
                is_torch = type(probabilities).__module__.startswith("torch")
                probabilities = probabilities.double() if is_torch else probabilities.astype("float64")
                cai = probabilities.__cuda_array_interface__
            probabilities, ptr, _, nrow, ncol, row_stride, col_stride, cai = _cuda_array_parts(probabilities, cai)
            if col_stride != 1 or row_stride != ncol:
                raise ValueError("ordinal_cdf probabilities on the device must be C-contiguous")
            stream = _cuda_array_stream(probabilities, cai)
            out: Any = _empty_like_device(probabilities, (nrow,), np.float64, ptr)
            out_ptr = (
                out.data.ptr
                if type(out).__module__.startswith("cupy")
                else int(out.__cuda_array_interface__["data"][0])
            )
        else:
            probabilities = np.ascontiguousarray(probabilities, dtype=np.float64)
            nrow, ncol = probabilities.shape
            ptr = probabilities.ctypes.data
            out = np.empty(nrow, dtype=np.float64)
            out_ptr = out.ctypes.data
        _safe_call(
            _LIB.FLC_BoosterOrdinalExpectedValue(
                self._handle,
                ctypes.cast(ptr, ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int64(nrow),
                ctypes.c_int32(ncol),
                ctypes.c_int(0 if cai is None else 1),
                ctypes.c_void_p(stream),
                ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_double)),
            )
        )
        return out

    def predict_ordinal_mean(self, data: _FALCATA_PredictDataType, **kwargs: Any) -> Any:
        """Predict the expected value ``E[y | x]`` with an ``objective="ordinal_cdf"`` Booster.

        :meth:`predict` returns one tail probability per threshold. This method sums them, each times the width of
        its interval (see :meth:`ordinal_info`).

        Parameters
        ----------
        data : numpy.ndarray, pandas.DataFrame, scipy.sparse matrix or device array
            Data source for prediction.
        **kwargs
            Other arguments of :meth:`predict`, except ``raw_score``, ``pred_leaf``, ``pred_contrib`` and
            ``pred_interactions``.

        Returns
        -------
        result : numpy.ndarray or device array of shape (nrow,)
            Expected values. A device array input gives a device array of the same library.
        """
        for forbidden in ("raw_score", "pred_leaf", "pred_contrib", "pred_interactions"):
            if kwargs.pop(forbidden, False):
                raise ValueError(f"predict_ordinal_mean does not support {forbidden}=True.")
        if self.ordinal_info() is None:
            raise ValueError('predict_ordinal_mean needs a Booster with objective="ordinal_cdf".')
        if _is_mps_tensor(data):
            raise TypeError("predict_ordinal_mean does not support MPS tensors. Pass data.cpu().numpy() instead.")
        if hasattr(data, "__cuda_array_interface__") and any(kwargs.get(k) is not None for k in ("offset", "exposure")):
            raise TypeError("predict_ordinal_mean supports offset and exposure only with host data.")
        if kwargs.get("offset") is None and kwargs.get("exposure") is None and not isinstance(data, (str, Path)):
            native_kwargs = dict(kwargs)
            start_iteration = native_kwargs.pop("start_iteration", 0)
            num_iteration = native_kwargs.pop("num_iteration", None)
            if num_iteration is None:
                num_iteration = self.best_iteration if start_iteration <= 0 else -1
            validate_features = native_kwargs.pop("validate_features", False)
            device = native_kwargs.pop("device", None)
            deterministic = native_kwargs.pop("deterministic", None)
            native_kwargs.pop("data_has_header", None)
            if "use_fil" in native_kwargs:
                raise TypeError(
                    "predict() no longer takes use_fil: the Forest Inference Library path was removed; Falcata predicts "
                    "on the GPU with its own CUDA predictor (see the device argument)"
                )
            src = data
            if _is_anndata(src):
                ad_layer = native_kwargs.pop("layer", None)
                src, _ = _extract_anndata_matrix(src, layer=ad_layer)
            if device == "auto":
                device = None
            cai = getattr(src, "__cuda_array_interface__", None)
            chosen = self._predict_device(
                src, device, native_kwargs, cai is not None, start_iteration, num_iteration, _C_API_PREDICT_NORMAL
            )
            if chosen == "cuda":
                if cai is None and isinstance(src, pd_DataFrame):
                    if validate_features:
                        _validate_dataframe_feature_names(self._handle, src)
                    src = _data_from_pandas(
                        data=src,
                        feature_name=[],
                        categorical_feature=[],
                        pandas_categorical=self.pandas_categorical,
                    )[0]
                if deterministic is None:
                    deterministic = device is None and cai is None and not _is_mps_tensor(src)
                if cai is None and _is_scipy_csr(src):
                    return self._cuda_predict_csr(
                        csr=src,
                        start_iteration=start_iteration,
                        num_iteration=num_iteration,
                        predict_type=_C_API_PREDICT_NORMAL,
                        kwargs=native_kwargs,
                        deterministic=deterministic,
                        ordinal_mean=True,
                    )
                if cai is None and _is_scipy_csc(src):
                    return self._cuda_predict_csc(
                        csc=src,
                        start_iteration=start_iteration,
                        num_iteration=num_iteration,
                        predict_type=_C_API_PREDICT_NORMAL,
                        kwargs=native_kwargs,
                        deterministic=deterministic,
                        ordinal_mean=True,
                    )
                if cai is None and _is_arrow_dataframe(src):
                    return self._cuda_predict_arrow(
                        data=src,
                        start_iteration=start_iteration,
                        num_iteration=num_iteration,
                        predict_type=_C_API_PREDICT_NORMAL,
                        kwargs=native_kwargs,
                        deterministic=deterministic,
                        ordinal_mean=True,
                    )
                return self._cuda_predict(
                    data=src,
                    start_iteration=start_iteration,
                    num_iteration=num_iteration,
                    predict_type=_C_API_PREDICT_NORMAL,
                    kwargs=native_kwargs,
                    cai=cai,
                    deterministic=deterministic,
                    ordinal_mean=True,
                )
            if device is None:
                kwargs = {**kwargs, "device": chosen}
        return self._ordinal_expected_value(self.predict(data, **kwargs))

    def predict_dist_interval(
        self,
        data: _FALCATA_PredictDataType,
        *,
        alpha: float = 0.1,
        family: Optional[str] = None,
        start_iteration: int = 0,
        num_iteration: Optional[int] = None,
        validate_features: bool = False,
        device: Optional[str] = None,
        **kwargs: Any,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict exact ``(1 - alpha)`` central quantile intervals for a distributional Booster.

        Delegates quantile inversion to the native C++ core (``FLC_BoosterDistributionalIntervals``)
        using the Booster's authoritative stored objective metadata. Supports ``normal``,
        ``laplace``, ``lognormal``, and ``student_t`` families with zero SciPy dependency.

        Parameters
        ----------
        data : numpy.ndarray, pandas.DataFrame, or scipy.sparse matrix
            2D feature matrix to predict.
        alpha : float, optional (default=0.1)
            Miscoverage level strictly in ``(0, 1)`` (e.g. ``0.1`` for 90% intervals).
        family : str or None, optional (default=None)
            Optional distribution family assertion; if provided, must match the Booster's
            authoritative native distributional family.
        start_iteration : int, optional (default=0)
            Start index of iteration to predict.
        num_iteration : int or None, optional (default=None)
            Number of iterations to predict.
        validate_features : bool, optional (default=False)
            If True and ``data`` is a pandas DataFrame, verify feature names match training.
        device : str or None, optional (default=None)
            ``"cpu"``, ``"cuda"``/``"gpu"``, or ``None``.
        **kwargs
            Additional arguments forwarded to :meth:`predict` (excluding ``raw_score``,
            ``pred_leaf``, ``pred_contrib``, and ``pred_early_stop``).

        Returns
        -------
        point : numpy.ndarray of shape (nrow,)
            Point prediction (location for normal/laplace/student_t; median ``exp(loc)`` for lognormal).
        lower : numpy.ndarray of shape (nrow,)
            Lower ``alpha / 2`` quantile bound.
        upper : numpy.ndarray of shape (nrow,)
            Upper ``1 - alpha / 2`` quantile bound.
        """
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.floating, np.integer)):
            raise TypeError(f"alpha must be a finite real number in (0, 1), got {type(alpha).__name__}")
        alpha_f = float(alpha)
        if not math.isfinite(alpha_f) or not (0.0 < alpha_f < 1.0):
            raise ValueError(f"alpha must be finite and strictly in (0, 1), got {alpha!r}")
        for forbidden in ("raw_score", "pred_leaf", "pred_contrib", "pred_early_stop"):
            if forbidden in kwargs and kwargs[forbidden]:
                raise ValueError(f"predict_dist_interval does not support {forbidden}=True.")
            kwargs.pop(forbidden, None)

        raw_preds = self.predict(
            data,
            start_iteration=start_iteration,
            num_iteration=num_iteration,
            raw_score=False,
            validate_features=validate_features,
            device=device,
            **kwargs,
        )
        if not isinstance(raw_preds, np.ndarray):
            if hasattr(raw_preds, "get") and callable(raw_preds.get):
                raw_preds = raw_preds.get()
            elif hasattr(raw_preds, "detach") and hasattr(raw_preds, "cpu"):
                raw_preds = raw_preds.detach().cpu().numpy()
            else:
                raise TypeError(
                    f"predict_dist_interval expects host numpy predictions, got {type(raw_preds).__name__}; "
                    "pass a host array or specify device='cpu'/'cuda' with host inputs."
                )
        preds = np.ascontiguousarray(raw_preds, dtype=np.float64)
        if preds.ndim != 2:
            raise ValueError(f"Expected 2D distributional parameter array, got shape {preds.shape}")
        nrow, ncol = int(preds.shape[0]), int(preds.shape[1])
        out_point = np.empty(nrow, dtype=np.float64)
        out_lower = np.empty(nrow, dtype=np.float64)
        out_upper = np.empty(nrow, dtype=np.float64)
        fam_c = _c_str(str(family)) if family is not None else None
        _safe_call(
            _LIB.FLC_BoosterDistributionalIntervals(
                self._handle,
                preds.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if nrow > 0 else None,
                ctypes.c_int64(nrow),
                ctypes.c_int32(ncol),
                ctypes.c_double(alpha_f),
                fam_c,
                out_point.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if nrow > 0 else None,
                out_lower.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if nrow > 0 else None,
                out_upper.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if nrow > 0 else None,
            )
        )
        return out_point, out_lower, out_upper

    def _check_refit_supported(self) -> None:
        """Raise an error for models that refit() and refit_many() do not support."""
        if self._leaf_value_dim() > 1:
            # fence here, before any work: the merge into the scratch booster
            # below would otherwise fail with an opaque metadata-inconsistency
            # error
            raise FalcataError("refit() is unsupported for vector-leaf models.")
        if self.has_cat_ctr_pool:
            raise FalcataError(
                "refit() is not supported directly on a Booster with an embedded CatCTR pool; "
                "call clear_cat_ctr_pool(), refit on the transformed features, and re-attach with set_cat_ctr_pool()."
            )
        if self.has_feature_pool:
            raise FalcataError(
                "refit() is not supported directly on a Booster with an embedded FeaturePool; "
                "call clear_feature_pool(), refit on the transformed features, and re-attach with set_feature_pool()."
            )
        if self.has_oblique_pool:
            raise FalcataError(
                "refit() is not supported directly on a Booster with an embedded oblique pool; "
                "call clear_oblique_pool(), refit on the transformed features, and re-attach with set_oblique_pool()."
            )
        if self.__set_objective_to_none:
            raise FalcataError("Cannot refit due to null objective function.")

    def _refit_dataset(
        self,
        *,
        data: _FALCATA_TrainDataType,
        label: _FALCATA_LabelType,
        reference: Optional[Dataset],
        weight: Optional[_FALCATA_WeightType],
        group: Optional[_FALCATA_GroupType],
        init_score: Optional[_FALCATA_InitScoreType],
        feature_name: _FALCATA_FeatureNameConfiguration,
        categorical_feature: _FALCATA_CategoricalFeatureConfiguration,
        dataset_params: Optional[Dict[str, Any]],
        free_raw_data: bool,
        constraint_group: Optional[_FALCATA_PositionType],
    ) -> Tuple[Dataset, Dict[str, Any]]:
        """Create the Dataset of a refit and the parameters of the refit Booster."""
        out_is_linear = ctypes.c_int(0)
        _safe_call(
            _LIB.FLC_BoosterGetLinear(
                self._handle,
                ctypes.byref(out_is_linear),
            )
        )
        new_params = _choose_param_value(
            main_param_name="linear_tree",
            params=self.params,
            default_value=None,
        )
        new_params["linear_tree"] = bool(out_is_linear.value)
        new_params.update(dataset_params or {})
        # refit grows no trees that could stop; dropped before the Dataset checks it against the other parameters
        new_params.pop("oob_early_stopping_window", None)
        if not out_is_linear.value and str(new_params["linear_tree"]).strip().lower() in ("false", "-", "0"):
            # a linear_split_gain model without any split has no linear leaves
            new_params.pop("linear_split_gain", None)

        # 'categorical_feature' can end up in self.params when a Booster
        # is created from a model string or file... pre-process to ensure it's passed
        # via a keyword argument to the Dataset constructor instead of 'params'.
        new_params = _choose_param_value(
            main_param_name="categorical_feature",
            params=new_params,
            default_value=None,
        )
        cat_features_from_params = new_params.pop("categorical_feature")

        # reconcile params and keyword argument
        if cat_features_from_params:
            if categorical_feature == "auto":
                categorical_feature = cat_features_from_params
            elif cat_features_from_params != categorical_feature:
                error_msg = (
                    "'categorical_feature' value passed to Booster.refit() is different from  "
                    "'categorical_feature' value found in Booster.params. "
                    "Preferring the value passed via keyword argument. "
                    "Using refit() to change which columns are treated as categorical is not supported. "
                    "If you have a valid use case for this, please open an issue at https://github.com/MechaFauna-ai/Falcata/issues."
                )
                raise FalcataError(error_msg)

        train_set = Dataset(
            data=data,
            label=label,
            reference=reference,
            weight=weight,
            group=group,
            init_score=init_score,
            feature_name=feature_name,
            categorical_feature=categorical_feature,
            params=new_params,
            free_raw_data=free_raw_data,
            constraint_group=constraint_group,
        )
        return train_set, new_params

    @staticmethod
    def _refits_on_cuda(params: Dict[str, Any]) -> bool:
        device = _choose_param_value(main_param_name="device_type", params=params, default_value=None)["device_type"]
        return _resolve_device_type(device) in ("cuda", "gpu")

    def _refit_leaf_preds(
        self,
        data: _FALCATA_TrainDataType,
        params: Dict[str, Any],
        validate_features: bool,
        kwargs: Dict[str, Any],
    ) -> np.ndarray:
        """Leaf index of every row in every tree, computed on the device the refit runs on."""
        if self._refits_on_cuda(params):
            if isinstance(data, (str, Path, list)):  # the CPU predictor also refuses a list of matrices, as in refit()
                _log_warning(
                    "Computing the leaves of a file or list on the CPU: the CUDA predictor does not read them."
                )
            else:
                if _is_scipy_spmatrix(data) and not (_is_scipy_csr(data) or _is_scipy_csc(data)):
                    data = data.tocsr()  # as the CPU predictor converts the other formats
                leaves = self.predict(
                    data,
                    num_iteration=-1,
                    pred_leaf=True,
                    validate_features=validate_features,
                    **{"device": "cuda", **kwargs},
                )
                return np.ascontiguousarray(leaves, dtype=np.int32).reshape(len(leaves), -1)
        predictor = _InnerPredictor.from_booster(booster=self, pred_parameter=deepcopy(kwargs))
        return predictor.predict(  # type: ignore[return-value]
            data=data,
            start_iteration=-1,
            pred_leaf=True,
            validate_features=validate_features,
        )

    def refit(
        self,
        data: _FALCATA_TrainDataType,
        label: _FALCATA_LabelType,
        decay_rate: float = 0.9,
        reference: Optional[Dataset] = None,
        weight: Optional[_FALCATA_WeightType] = None,
        group: Optional[_FALCATA_GroupType] = None,
        init_score: Optional[_FALCATA_InitScoreType] = None,
        feature_name: _FALCATA_FeatureNameConfiguration = "auto",
        categorical_feature: _FALCATA_CategoricalFeatureConfiguration = "auto",
        dataset_params: Optional[Dict[str, Any]] = None,
        free_raw_data: bool = True,
        validate_features: bool = False,
        constraint_group: Optional[_FALCATA_PositionType] = None,
        **kwargs: Any,
    ) -> "Booster":
        """Refit the existing Booster by new data.

        Parameters
        ----------
        data : str, pathlib.Path, numpy array, pandas DataFrame, scipy.sparse, Sequence, list of Sequence, list of numpy array, pyarrow Table or polars DataFrame
            Data source for refit.
            If str or pathlib.Path, it represents the path to a text file (CSV, TSV, or LibSVM).
        label : list, numpy 1-D array, pandas Series / one-column DataFrame, pyarrow ChunkedArray, polars Series or None
            Label for refit.
        decay_rate : float, optional (default=0.9)
            Decay rate of refit,
            will use ``leaf_output = decay_rate * old_leaf_output + (1.0 - decay_rate) * new_leaf_output`` to refit trees.
        reference : Dataset or None, optional (default=None)
            Reference for ``data``.

        weight : list, numpy 1-D array, pandas Series, pyarrow ChunkedArray, polars Series or None, optional (default=None)
            Weight for each ``data`` instance. Weights should be non-negative.

        group : list, numpy 1-D array, pandas Series, pyarrow ChunkedArray, polars Series or None, optional (default=None)
            Group/query size for ``data``.
            Only used in the learning-to-rank task.
            sum(group) = n_samples.
            For example, if you have a 100-document dataset with ``group = [10, 20, 40, 10, 10, 10]``, that means that you have 6 groups,
            where the first 10 records are in the first group, records 11-30 are in the second group, records 31-70 are in the third group, etc.

        init_score : list, list of lists (for multi-class task), numpy array, pandas Series, pandas DataFrame (for multi-class task), pyarrow ChunkedArray, pyarrow Table (for multi-class task), polars Series, polars DataFrame (for multi-class task) or None, optional (default=None)
            Init score for ``data``.

        feature_name : list of str, or 'auto', optional (default="auto")
            Feature names for ``data``.
            If 'auto' and data is pandas DataFrame, data columns names are used.

        categorical_feature : list of str or int, or 'auto', optional (default="auto")
            Categorical features for ``data``.
            If list of int, interpreted as indices.
            If list of str, interpreted as feature names (need to specify ``feature_name`` as well).
            If 'auto' and data is pandas DataFrame, pandas unordered categorical columns are used.
            All values in categorical features will be cast to int32 and thus should be less than int32 max value (2147483647).
            Large values could be memory consuming. Consider using consecutive integers starting from zero.
            All negative values in categorical features will be treated as missing values.
            The output cannot be monotonically constrained with respect to a categorical feature.
            Floating point numbers in categorical features will be rounded towards 0.

        dataset_params : dict or None, optional (default=None)
            Other parameters for Dataset ``data``.

        free_raw_data : bool, optional (default=True)
            If True, raw data is freed after constructing inner Dataset for ``data``.

        validate_features : bool, optional (default=False)
            If True, ensure that the features used to refit the model match the original ones.
            Used only if data is pandas DataFrame.

        **kwargs
            Other parameters for refit.
            These parameters will be passed to ``predict`` method.

        Returns
        -------
        result : Booster
            Refitted Booster.
        """
        self._check_refit_supported()
        predictor = _InnerPredictor.from_booster(booster=self, pred_parameter=deepcopy(kwargs))
        leaf_preds: np.ndarray = predictor.predict(  # type: ignore[assignment]
            data=data,
            start_iteration=-1,
            pred_leaf=True,
            validate_features=validate_features,
        )
        nrow, ncol = leaf_preds.shape
        train_set, new_params = self._refit_dataset(
            data=data,
            label=label,
            reference=reference,
            weight=weight,
            group=group,
            init_score=init_score,
            feature_name=feature_name,
            categorical_feature=categorical_feature,
            dataset_params=dataset_params,
            free_raw_data=free_raw_data,
            constraint_group=constraint_group,
        )
        new_params["refit_decay_rate"] = decay_rate
        ordinal_info = self.ordinal_info()
        if ordinal_info is not None:
            new_params["ordinal_thresholds"] = ordinal_info["thresholds"].tolist()
        new_booster = Booster(new_params, train_set)
        state = _get_network_state()
        with state.lock:
            if self._network and self._network_state is state and not new_booster._network:
                state.refcount += 1
                new_booster._network_state = state
                new_booster._network = True
        # Copy models
        _safe_call(
            _LIB.FLC_BoosterMerge(
                new_booster._handle,
                predictor._handle,
            )
        )
        leaf_preds = leaf_preds.reshape(-1)
        ptr_data, _, _ = _c_int_array(leaf_preds)
        _safe_call(
            _LIB.FLC_BoosterRefit(
                new_booster._handle,
                ptr_data,
                ctypes.c_int32(nrow),
                ctypes.c_int32(ncol),
            )
        )
        return new_booster

    def refit_many(
        self,
        data: _FALCATA_TrainDataType,
        targets: Union[List[_FALCATA_LabelType], np.ndarray, pd_DataFrame],
        decay_rate: float = 0.9,
        reference: Optional[Dataset] = None,
        weight: Optional[_FALCATA_WeightType] = None,
        group: Optional[_FALCATA_GroupType] = None,
        init_score: Optional[_FALCATA_InitScoreType] = None,
        feature_name: _FALCATA_FeatureNameConfiguration = "auto",
        categorical_feature: _FALCATA_CategoricalFeatureConfiguration = "auto",
        dataset_params: Optional[Dict[str, Any]] = None,
        validate_features: bool = False,
        constraint_group: Optional[_FALCATA_PositionType] = None,
        **kwargs: Any,
    ) -> List["Booster"]:
        """Refit this Booster to several targets on the same data.

        Gives the same models as one ``refit`` call per target, each starting from this Booster, but bins the data
        and computes the leaf of every row once.

        Parameters
        ----------
        data : str, pathlib.Path, numpy array, pandas DataFrame, scipy.sparse, list of numpy array, pyarrow Table or polars DataFrame
            Data source for refit.
        targets : list of label vectors, or 2-D numpy array or pandas DataFrame with one target per column
            Labels for refit, each with one value per row of ``data``.
        decay_rate : float, optional (default=0.9)
            Decay rate of refit, see ``refit``.
        reference, weight, group, init_score, feature_name, categorical_feature, dataset_params, validate_features, constraint_group
            As in ``refit``. They apply to every target.
        **kwargs
            Other parameters for refit.
            These parameters will be passed to ``predict`` method.

        Returns
        -------
        result : list of Booster
            One refitted Booster per target. Unlike the result of ``refit`` they hold no training data;
            to train one further, pass it to ``train`` as ``init_model``.
        """
        self._check_refit_supported()
        network = {**self.params, **(dataset_params or {})}
        machines = _choose_param_value("machines", network, None)["machines"]
        num_machines = _choose_param_value("num_machines", network, 1)["num_machines"]
        if self._network or machines or int(num_machines) > 1:
            raise FalcataError("refit_many() does not support distributed learning; call refit() for each target.")
        if isinstance(targets, pd_DataFrame):
            targets = [targets.iloc[:, i] for i in range(targets.shape[1])]
        elif isinstance(targets, np.ndarray):
            if targets.ndim != 2:
                raise ValueError(
                    f"targets must be a list of label vectors or a 2-D array, got {targets.ndim} dimensions"
                )
            targets = list(targets.T)
        labels = [_refit_target_to_numpy(target) for target in targets]
        if not labels:
            raise ValueError("targets must hold at least one label vector")
        if any(len(label) != len(labels[0]) for label in labels):
            raise ValueError("All targets must have the same length")
        label_matrix = np.stack(labels)

        train_set, params = self._refit_dataset(
            data=data,
            label=labels[0],
            reference=reference,
            weight=weight,
            group=group,
            init_score=init_score,
            feature_name=feature_name,
            categorical_feature=categorical_feature,
            dataset_params=dataset_params,
            free_raw_data=True,
            constraint_group=constraint_group,
        )
        params["refit_decay_rate"] = decay_rate
        # as Booster(params, train_set) does
        _validate_params_if_strict({**(train_set.params or {}), **params})
        train_set.construct()
        params.update(_strip_strict_keys(train_set.get_params()))
        if label_matrix.shape[1] != train_set.num_data():
            raise ValueError(f"Targets have {label_matrix.shape[1]} values, but data has {train_set.num_data()} rows")

        handles = (ctypes.c_void_p * len(labels))()
        params_str = _c_str(_param_dict_to_str(params))
        # a dense matrix is traversed by the native refit; the other inputs by the native predictor for their format
        dense = data
        if isinstance(data, pd_DataFrame) and self._refits_on_cuda(params):
            if validate_features:
                _validate_dataframe_feature_names(self._handle, data)
            dense = _data_from_pandas(
                data=data,
                feature_name=[],
                categorical_feature=[],
                pandas_categorical=self.pandas_categorical,
            )[0]
        mat: Optional[np.ndarray] = dense if isinstance(dense, np.ndarray) and dense.ndim == 2 else None
        ptr_targets = label_matrix.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        if mat is not None:
            if mat.dtype not in (np.float32, np.float64):
                mat = mat.astype(np.float32)  # as the predictor reads the other types
            flat, layout = _np2d_to_np1d(mat)
            ptr_data, type_ptr_data, _ = _c_float_array(flat)
            _safe_call(
                _LIB.FLC_BoosterRefitManyForMat(
                    self._handle,
                    ptr_data,
                    ctypes.c_int(type_ptr_data),
                    ctypes.c_int32(mat.shape[0]),
                    ctypes.c_int32(mat.shape[1]),
                    ctypes.c_int(layout),
                    _c_str(_param_dict_to_str(kwargs)),
                    train_set._handle,
                    params_str,
                    ptr_targets,
                    ctypes.c_int32(len(labels)),
                    handles,
                )
            )
        else:
            # a snapshot, as the native call takes one: another thread may change this Booster between the two steps
            source = deepcopy(self)
            leaf_preds = source._refit_leaf_preds(data, params, validate_features, kwargs)
            nrow, ncol = leaf_preds.shape
            leaf_preds = leaf_preds.reshape(-1)
            ptr_leaves, _, _ = _c_int_array(leaf_preds)
            _safe_call(
                _LIB.FLC_BoosterRefitMany(
                    source._handle,
                    ptr_leaves,
                    ctypes.c_int32(nrow),
                    ctypes.c_int32(ncol),
                    train_set._handle,
                    params_str,
                    ptr_targets,
                    ctypes.c_int32(len(labels)),
                    handles,
                )
            )
        pending = [ctypes.c_void_p(handle) for handle in handles]
        result = []
        try:
            while pending:
                booster = Booster._from_handle(pending.pop(0))  # owns the handle, also when it fails
                booster.pandas_categorical = deepcopy(train_set.pandas_categorical)
                booster.params = deepcopy(params)
                result.append(booster)
        finally:
            for handle in pending:
                _LIB.FLC_BoosterFree(handle)
        return result

    def get_leaf_output(self, tree_id: int, leaf_id: int) -> float:
        """Get the output of a leaf.

        Parameters
        ----------
        tree_id : int
            The index of the tree.
        leaf_id : int
            The index of the leaf in the tree.

        Returns
        -------
        result : float
            The output of the leaf.
        """
        ret = ctypes.c_double(0)
        _safe_call(
            _LIB.FLC_BoosterGetLeafValue(
                self._handle,
                ctypes.c_int(tree_id),
                ctypes.c_int(leaf_id),
                ctypes.byref(ret),
            )
        )
        return ret.value

    def set_leaf_output(
        self,
        tree_id: int,
        leaf_id: int,
        value: float,
    ) -> "Booster":
        """Set the output of a leaf.

        .. note::

            This changes the model only. It does not update the scores the Booster keeps for its training data and
            for the validation data added with ``add_valid()``. ``eval_train()``, ``eval_valid()``, early stopping
            and any further training (``update()``) go on using the scores computed before the change. ``predict()``
            and saved models use the new value. To evaluate the changed model, predict on the data, or pass a newly
            constructed Dataset to ``eval()``, which scores it with the current trees.

        Parameters
        ----------
        tree_id : int
            The index of the tree.
        leaf_id : int
            The index of the leaf in the tree.
        value : float
            Value to set as the output of the leaf.

        Returns
        -------
        self : Booster
            Booster with the leaf output set.
        """
        _safe_call(
            _LIB.FLC_BoosterSetLeafValue(
                self._handle,
                ctypes.c_int(tree_id),
                ctypes.c_int(leaf_id),
                ctypes.c_double(value),
            )
        )
        self._clear_fast_predict_cache()
        return self

    def num_feature(self) -> int:
        """Get number of features.

        Returns
        -------
        num_feature : int
            The number of features.
        """
        out_num_feature = ctypes.c_int(0)
        _safe_call(
            _LIB.FLC_BoosterGetNumFeature(
                self._handle,
                ctypes.byref(out_num_feature),
            )
        )
        return out_num_feature.value

    @property
    def is_composite(self) -> bool:
        """Whether this Booster wraps a native C++ ``CompositeBoosting``."""
        if self._handle is None:
            return False
        out_comp = ctypes.c_int(0)
        _safe_call(_LIB.FLC_BoosterIsComposite(self._handle, ctypes.byref(out_comp), None))
        return bool(out_comp.value)

    @property
    def composite_kind(self) -> Optional[str]:
        """Return ``'additive_residual'``, ``'l2_residual_stack'``, ``'hybrid_additive'``, or ``None`` if non-composite."""
        if self._handle is None:
            return None
        out_comp = ctypes.c_int(0)
        out_kind = ctypes.c_int(-1)
        _safe_call(_LIB.FLC_BoosterIsComposite(self._handle, ctypes.byref(out_comp), ctypes.byref(out_kind)))
        if not out_comp.value:
            return None
        if out_kind.value == 0:
            return "additive_residual"
        if out_kind.value == 1:
            return "l2_residual_stack"
        if out_kind.value == 2:
            return "hybrid_additive"
        return None

    @classmethod
    def create_composite_additive(
        cls,
        primary: Optional["Booster"],
        secondary: "Booster",
        *,
        clip_bounds: Optional[Tuple[float, float]] = None,
        fallback_intercept: float = 0.0,
        objective: Optional[str] = None,
    ) -> "Booster":
        """Create a native C++ additive-residual ``CompositeBoosting`` Booster.

        Evaluates ``primary_raw(X) + clip(secondary_raw(X), clip_lo, clip_hi)`` natively in C++
        and applies ``objective_function->ConvertOutput(...)`` once.
        """
        if secondary is None or secondary._handle is None:
            raise ValueError("secondary must be a valid Booster")
        if primary is not None and primary._handle is None:
            raise ValueError("primary must be a valid Booster or None")
        if primary is not None:
            p_pcat = primary.pandas_categorical
            s_pcat = secondary.pandas_categorical
            if p_pcat is not None and s_pcat is not None and p_pcat != s_pcat:
                raise ValueError(
                    "primary and secondary have incompatible pandas_categorical schemas; "
                    "both submodels must share the same categorical encoding."
                )
        has_clip = 0
        clip_lo = 0.0
        clip_hi = 0.0
        if clip_bounds is not None:
            bounds_tuple = tuple(clip_bounds)
            if len(bounds_tuple) != 2:
                raise ValueError(f"clip_bounds must be a 2-tuple (lo, hi), got length {len(bounds_tuple)}")
            has_clip = 1
            clip_lo = float(bounds_tuple[0])
            clip_hi = float(bounds_tuple[1])
        out_handle = ctypes.c_void_p()
        _safe_call(
            _LIB.FLC_BoosterCreateCompositeAdditive(
                primary._handle if primary is not None else ctypes.c_void_p(0),
                secondary._handle,
                ctypes.c_int(has_clip),
                ctypes.c_double(clip_lo),
                ctypes.c_double(clip_hi),
                ctypes.c_double(float(fallback_intercept)),
                _c_str(objective) if objective else None,
                ctypes.byref(out_handle),
            )
        )
        bst = cls._from_handle(out_handle)
        if (primary is not None and primary._trained_on_metal()) or secondary._trained_on_metal():
            bst.params["device_type"] = "metal"
        if primary is not None:
            n_raw = bst.num_feature()
            p_names = primary.feature_name()[:n_raw]
            s_names = secondary.feature_name()[:n_raw]
            if len(p_names) == n_raw and len(s_names) == n_raw and p_names != s_names:
                raise ValueError(f"primary and secondary raw feature names do not match: {p_names!r} != {s_names!r}")
        pcat = (
            primary.pandas_categorical
            if (primary is not None and primary.pandas_categorical is not None)
            else secondary.pandas_categorical
        )
        if pcat is not None:
            bst.pandas_categorical = deepcopy(pcat)
        return bst

    @classmethod
    def create_composite_l2_stack(
        cls,
        l1_strided: "Booster",
        l2_residual: "Booster",
        *,
        weights: Iterable[float],
        intercept: float = 0.0,
        sig_scale: float = 1.0,
        top_col_indices: Iterable[int] = (),
        objective: Optional[str] = None,
    ) -> "Booster":
        """Create a native C++ L2 residual stacked ``CompositeBoosting`` Booster.

        Evaluates the L1 strided Booster, assembles L2 meta-features natively in C++, evaluates
        the L2 residual Booster, adds ``(z_l1 / sig_scale) + delta``, and applies
        ``objective_function->ConvertOutput(...)`` once.
        """
        if l1_strided is None or l1_strided._handle is None:
            raise ValueError("l1_strided must be a valid Booster")
        if l2_residual is None or l2_residual._handle is None:
            raise ValueError("l2_residual must be a valid Booster")
        w_arr = np.ascontiguousarray([float(v) for v in weights], dtype=np.float64)
        if w_arr.ndim != 1 or w_arr.size == 0:
            raise ValueError("weights must be a non-empty 1-D sequence")
        parsed_top: List[int] = []
        for c in top_col_indices:
            if isinstance(c, (bool, np.bool_)):
                raise ValueError(f"top_col_indices must contain integer column indices, got {c!r}")
            try:
                parsed_top.append(operator.index(c))
            except TypeError as exc:
                raise ValueError(f"top_col_indices must contain integer column indices, got {c!r}") from exc
        top_arr = np.ascontiguousarray(parsed_top, dtype=np.int32)
        top_ptr = top_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if top_arr.size > 0 else None
        out_handle = ctypes.c_void_p()
        _safe_call(
            _LIB.FLC_BoosterCreateCompositeL2Stack(
                l1_strided._handle,
                l2_residual._handle,
                w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int(int(w_arr.size)),
                ctypes.c_double(float(intercept)),
                ctypes.c_double(float(sig_scale)),
                top_ptr,
                ctypes.c_int(int(top_arr.size)),
                _c_str(objective) if objective else None,
                ctypes.byref(out_handle),
            )
        )
        bst = cls._from_handle(out_handle)
        if l1_strided._trained_on_metal() or l2_residual._trained_on_metal():
            bst.params["device_type"] = "metal"
        if l1_strided.pandas_categorical is not None:
            bst.pandas_categorical = deepcopy(l1_strided.pandas_categorical)
        return bst

    @classmethod
    def create_signed_magnitude(
        cls, size: "Booster", direction: "Booster", *, magnitude_cap: Optional[float] = None
    ) -> "Booster":
        """Combine a size model and a ``cross_entropy`` direction model into one signed Booster.

        Predicts the mean over the K outputs of ``min(max(0, size), magnitude_cap) * (2 * sigmoid(direction) - 1)``.
        For several seeds or folds, first merge each head with ``merge_boosters(..., strided_members=True)`` in the same
        order, so that every pair is combined before averaging. Models with a ``best_iteration`` keep only the trees up
        to it. Both must have been trained on the same feature names in the same order. The result is stored as
        ``FLCC`` v3.
        """
        if magnitude_cap is not None and not (np.isfinite(magnitude_cap) and magnitude_cap > 0):
            raise ValueError(f"magnitude_cap must be a finite number > 0 or None, got {magnitude_cap!r}")
        if size.pandas_categorical != direction.pandas_categorical:
            raise ValueError("size and direction have incompatible pandas_categorical schemas")
        out_handle = ctypes.c_void_p()
        _safe_call(
            _LIB.FLC_BoosterCreateSignedMagnitude(
                size._handle,
                direction._handle,
                ctypes.c_int(size.best_iteration),
                ctypes.c_int(direction.best_iteration),
                ctypes.c_double(magnitude_cap or 0.0),
                ctypes.byref(out_handle),
            )
        )
        bst = cls._from_handle(out_handle)
        if size._trained_on_metal() or direction._trained_on_metal():
            bst.params["device_type"] = "metal"
        elif size._trained_on_cuda() or direction._trained_on_cuda():
            bst.params["device_type"] = "cuda"
        bst.pandas_categorical = deepcopy(size.pandas_categorical)
        return bst

    @classmethod
    def _add_signed_magnitude_terms(
        cls,
        base: Optional["Booster"],
        terms: List[Tuple["Booster", float]],
        intercept: float,
        pandas_categorical: Optional[List[List]],
    ) -> "Booster":
        members = ([base] if base is not None else []) + [term for term, _ in terms]
        ref_pcat = pandas_categorical
        for m in members:
            if m.pandas_categorical is not None:
                if ref_pcat is not None and m.pandas_categorical != ref_pcat:
                    raise ValueError(
                        "Submodels in create_composite_hybrid have incompatible pandas_categorical schemas."
                    )
                ref_pcat = m.pandas_categorical
        weights = np.ascontiguousarray([float(w) for _, w in terms], dtype=np.float64)
        out_handle = ctypes.c_void_p()
        _safe_call(
            _LIB.FLC_BoosterAddSignedMagnitudeTerms(
                base._handle if base is not None else None,
                (ctypes.c_void_p * len(terms))(*[term._handle for term, _ in terms]),
                weights.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int32(len(terms)),
                ctypes.c_double(intercept),
                ctypes.byref(out_handle),
            )
        )
        bst = cls._from_handle(out_handle)
        if any(m._trained_on_metal() for m in members):
            bst.params["device_type"] = "metal"
        elif any(m._trained_on_cuda() for m in members):
            bst.params["device_type"] = "cuda"
        if ref_pcat is not None:
            bst.pandas_categorical = deepcopy(ref_pcat)
        return bst

    @classmethod
    def create_composite_hybrid(
        cls,
        *,
        num_raw_features: int = 0,
        primary: Optional["Booster"] = None,
        linear: Optional["Booster"] = None,
        linear_weight: float = 1.0,
        linear_clip_bounds: Optional[Tuple[float, float]] = None,
        log1p_terms: Iterable[Tuple["Booster", float, float, float, float]] = (),
        rff_model: Optional[Any] = None,
        rff_weight: float = 1.0,
        rff_col_indices: Optional[Iterable[int]] = None,
        neural_terms: Iterable[Tuple[Any, float, Iterable[int], Iterable[int]]] = (),
        neural_group_ids: Optional[Iterable[int]] = None,
        signed_magnitude_terms: Iterable[Tuple["Booster", float]] = (),
        scalar_intercept: float = 0.0,
        class_intercepts: Optional[Iterable[float]] = None,
        temperature: float = 1.0,
        is_binary: bool = False,
        num_classes: int = 1,
        objective: Optional[str] = None,
        pandas_categorical: Optional[List[List]] = None,
    ) -> "Booster":
        """Create a native C++ hybrid additive ``CompositeBoosting`` Booster (``FLCC`` v2).

        Combines an optional primary GBDT, optional clipped/weighted linear-tree GBDT, optional
        ``log1p`` Duan-smearing GBDT terms ``(booster, weight, smearing, z_lo, z_hi)``, optional
        ``RFFKernelModel``, optional ``NeuralTabularModel`` terms ``(model, weight, num_cols, cat_cols)``,
        scalar or per-class intercepts, and optional temperature scaling into one native ``Booster``
        supporting ``.save_model()`` (``FLCC`` v2 / text), ``predict()``, and ``compress("auto")``.

        ``signed_magnitude_terms`` takes ``(booster, weight)`` pairs with Boosters from
        :meth:`create_signed_magnitude`. Models with such terms are stored as ``FLCC`` v3.

        When ``objective`` is ``None``, the output link is inferred from ``is_binary`` and ``num_classes``
        (``"multiclass num_class:<C>"`` for ``num_classes > 1``, ``"binary sigmoid:1"`` when
        ``is_binary=True``, otherwise ``"regression"``). Pass ``objective`` explicitly to use custom
        objectives or non-unit binary sigmoid scaling (e.g. ``"binary sigmoid:2.0"``).
        """
        import contextlib  # noqa: PLC0415

        from .neural_tabular import NeuralTabularModel  # noqa: PLC0415

        if primary is not None and primary._handle is None:
            raise ValueError("primary must be a valid Booster or None")
        if linear is not None and linear._handle is None:
            raise ValueError("linear must be a valid Booster or None")

        signed_list = list(signed_magnitude_terms)
        if signed_list:
            log1p_terms = list(log1p_terms)
            neural_terms = list(neural_terms)
            if num_raw_features <= 0 and primary is None and linear is None and not log1p_terms:
                num_raw_features = signed_list[0][0].num_feature()
            base: Optional["Booster"] = None
            if primary is not None or linear is not None or log1p_terms or rff_model is not None or neural_terms:
                base = cls.create_composite_hybrid(
                    num_raw_features=num_raw_features,
                    primary=primary,
                    linear=linear,
                    linear_weight=linear_weight,
                    linear_clip_bounds=linear_clip_bounds,
                    log1p_terms=log1p_terms,
                    rff_model=rff_model,
                    rff_weight=rff_weight,
                    rff_col_indices=rff_col_indices,
                    neural_terms=neural_terms,
                    neural_group_ids=neural_group_ids,
                    scalar_intercept=scalar_intercept,
                    class_intercepts=class_intercepts,
                    temperature=temperature,
                    is_binary=is_binary,
                    num_classes=num_classes,
                    objective=objective,
                    pandas_categorical=pandas_categorical,
                )
            elif is_binary or num_classes > 1 or class_intercepts is not None or temperature != 1.0:
                raise ValueError("signed_magnitude_terms need a single-output model with an identity output")
            elif objective is not None and objective.split() != ["regression"]:
                raise ValueError(f"signed_magnitude_terms alone need objective='regression', got {objective!r}")
            elif num_raw_features > 0 and num_raw_features != signed_list[0][0].num_feature():
                raise ValueError(
                    f"num_raw_features={num_raw_features}, but the signed magnitude terms were trained on "
                    f"{signed_list[0][0].num_feature()} features"
                )
            return cls._add_signed_magnitude_terms(
                base, signed_list, 0.0 if base is not None else float(scalar_intercept), pandas_categorical
            )

        log_list = list(log1p_terms)
        n_log = len(log_list)
        gbdt_members: List["Booster"] = []
        if primary is not None:
            gbdt_members.append(primary)
        if linear is not None:
            gbdt_members.append(linear)
        for entry in log_list:
            lb = entry[0]
            if lb is None or lb._handle is None:
                raise ValueError("Each log1p term must start with a valid Booster")
            gbdt_members.append(lb)

        ref_pcat: Optional[List[List]] = deepcopy(pandas_categorical) if pandas_categorical is not None else None
        for m in gbdt_members:
            if m.pandas_categorical is not None:
                if ref_pcat is None:
                    ref_pcat = deepcopy(m.pandas_categorical)
                elif m.pandas_categorical != ref_pcat:
                    raise ValueError(
                        "Submodels in create_composite_hybrid have incompatible pandas_categorical schemas."
                    )

        has_clip = 0
        clip_lo = 0.0
        clip_hi = 0.0
        if linear_clip_bounds is not None:
            bt = tuple(linear_clip_bounds)
            if len(bt) != 2:
                raise ValueError(f"linear_clip_bounds must be a 2-tuple (lo, hi), got length {len(bt)}")
            has_clip = 1
            clip_lo = float(bt[0])
            clip_hi = float(bt[1])

        log_h_arr: Any = None
        log_w_arr: Optional[np.ndarray] = None
        log_s_arr: Optional[np.ndarray] = None
        log_zlo_arr: Optional[np.ndarray] = None
        log_zhi_arr: Optional[np.ndarray] = None
        if n_log > 0:
            log_h_arr = (ctypes.c_void_p * n_log)(*[entry[0]._handle for entry in log_list])
            log_w_arr = np.ascontiguousarray([float(entry[1]) for entry in log_list], dtype=np.float64)
            log_s_arr = np.ascontiguousarray([float(entry[2]) for entry in log_list], dtype=np.float64)
            log_zlo_arr = np.ascontiguousarray([float(entry[3]) for entry in log_list], dtype=np.float64)
            log_zhi_arr = np.ascontiguousarray([float(entry[4]) for entry in log_list], dtype=np.float64)

        rff_bytes_arr: Optional[np.ndarray] = None
        rff_bytes_ptr: Any = None
        rff_bytes_len = 0
        rff_cols_arr: Optional[np.ndarray] = None
        rff_cols_ptr: Any = None
        n_rff_cols = 0
        if rff_model is not None:
            rff_raw = rff_model if isinstance(rff_model, (bytes, bytearray)) else rff_model.to_bytes()
            rff_bytes_arr = np.frombuffer(rff_raw, dtype=np.uint8)
            rff_bytes_ptr = rff_bytes_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            rff_bytes_len = int(rff_bytes_arr.size)
            if rff_col_indices is not None:
                rff_cols_arr = np.ascontiguousarray([operator.index(c) for c in rff_col_indices], dtype=np.int32)
                n_rff_cols = int(rff_cols_arr.size)
                if n_rff_cols > 0:
                    rff_cols_ptr = rff_cols_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))

        nt_list = list(neural_terms)
        n_nt = len(nt_list)
        nt_grp_arr: Optional[np.ndarray] = None
        if neural_group_ids is not None:
            nt_grp_list = [operator.index(g) for g in neural_group_ids]
            if len(nt_grp_list) != n_nt:
                raise ValueError(
                    f"neural_group_ids length ({len(nt_grp_list)}) must match neural_terms length ({n_nt})"
                )
            if n_nt > 0:
                nt_grp_arr = np.ascontiguousarray(nt_grp_list, dtype=np.int32)

        for nm, _, _, _ in nt_list:
            if not isinstance(nm, NeuralTabularModel):
                raise TypeError(f"Each neural term must provide a NeuralTabularModel instance, got {type(nm).__name__}")

        ci_arr: Optional[np.ndarray] = None
        ci_ptr: Any = None
        n_ci = 0
        if class_intercepts is not None:
            ci_arr = np.ascontiguousarray([float(v) for v in class_intercepts], dtype=np.float64)
            n_ci = int(ci_arr.size)
            if n_ci > 0:
                ci_ptr = ci_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        out_handle = ctypes.c_void_p()
        with contextlib.ExitStack() as lock_stack:
            # Acquire participating NeuralTabularModel locks in deterministic id() order to prevent
            # concurrent fit_cv() handle replacement/free during native cloning.
            unique_nt_models = sorted({id(nm): nm for nm, _, _, _ in nt_list}.items())
            for _, nm in unique_nt_models:
                lock_stack.enter_context(nm._lock)

            nt_h_arr: Any = None
            nt_w_arr: Optional[np.ndarray] = None
            nt_num_idx_arr: Optional[np.ndarray] = None
            nt_num_off_arr: Optional[np.ndarray] = None
            nt_cat_idx_arr: Optional[np.ndarray] = None
            nt_cat_off_arr: Optional[np.ndarray] = None
            if n_nt > 0:
                handles_nt: List[Any] = []
                ws_nt: List[float] = []
                num_flat: List[int] = []
                num_offs: List[int] = [0]
                cat_flat: List[int] = []
                cat_offs: List[int] = [0]
                for nm, nw, n_cols_it, c_cols_it in nt_list:
                    h = nm._handle
                    if h is None:
                        raise ValueError("Each neural term must provide a fitted NeuralTabularModel")
                    handles_nt.append(h)
                    ws_nt.append(float(nw))
                    num_flat.extend(operator.index(c) for c in n_cols_it)
                    num_offs.append(len(num_flat))
                    cat_flat.extend(operator.index(c) for c in c_cols_it)
                    cat_offs.append(len(cat_flat))
                nt_h_arr = (ctypes.c_void_p * n_nt)(*handles_nt)
                nt_w_arr = np.ascontiguousarray(ws_nt, dtype=np.float64)
                nt_num_off_arr = np.ascontiguousarray(num_offs, dtype=np.int32)
                nt_cat_off_arr = np.ascontiguousarray(cat_offs, dtype=np.int32)
                if num_flat:
                    nt_num_idx_arr = np.ascontiguousarray(num_flat, dtype=np.int32)
                if cat_flat:
                    nt_cat_idx_arr = np.ascontiguousarray(cat_flat, dtype=np.int32)

            _safe_call(
                _LIB.FLC_BoosterCreateCompositeHybrid(
                    ctypes.c_int32(int(num_raw_features)),
                    primary._handle if primary is not None else ctypes.c_void_p(0),
                    linear._handle if linear is not None else ctypes.c_void_p(0),
                    ctypes.c_double(float(linear_weight)),
                    ctypes.c_int(has_clip),
                    ctypes.c_double(clip_lo),
                    ctypes.c_double(clip_hi),
                    log_h_arr,
                    log_w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if log_w_arr is not None else None,
                    log_s_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if log_s_arr is not None else None,
                    log_zlo_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if log_zlo_arr is not None else None,
                    log_zhi_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if log_zhi_arr is not None else None,
                    ctypes.c_int32(n_log),
                    rff_bytes_ptr,
                    ctypes.c_int64(rff_bytes_len),
                    ctypes.c_double(float(rff_weight)),
                    rff_cols_ptr,
                    ctypes.c_int32(n_rff_cols),
                    nt_h_arr,
                    nt_w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if nt_w_arr is not None else None,
                    nt_grp_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if nt_grp_arr is not None else None,
                    nt_num_idx_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                    if nt_num_idx_arr is not None
                    else None,
                    nt_num_off_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                    if nt_num_off_arr is not None
                    else None,
                    nt_cat_idx_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                    if nt_cat_idx_arr is not None
                    else None,
                    nt_cat_off_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                    if nt_cat_off_arr is not None
                    else None,
                    ctypes.c_int32(n_nt),
                    ctypes.c_double(float(scalar_intercept)),
                    ci_ptr,
                    ctypes.c_int32(n_ci),
                    ctypes.c_double(float(temperature)),
                    ctypes.c_int(1 if is_binary else 0),
                    ctypes.c_int32(int(num_classes)),
                    _c_str(objective) if objective else None,
                    ctypes.byref(out_handle),
                )
            )
        bst = cls._from_handle(out_handle)
        if (
            (primary is not None and primary._trained_on_metal())
            or (linear is not None and linear._trained_on_metal())
            or any(b._trained_on_metal() for b, *_ in log_list)
        ):
            bst.params["device_type"] = "metal"
        if ref_pcat is not None:
            bst.pandas_categorical = ref_pcat
        return bst

    @property
    def has_cat_ctr_pool(self) -> bool:
        """Whether this Booster has an embedded native CatBoost-style categorical CTR pool."""
        has_pool = ctypes.c_int(0)
        _safe_call(_LIB.FLC_BoosterHasCatCTRPool(self._handle, ctypes.byref(has_pool), None, None))
        return bool(has_pool.value)

    def cat_ctr_pool_info(self) -> Optional[Tuple[int, int]]:
        """Return ``(num_raw_features, num_ctr_features)`` if a CatCTR pool is embedded, else ``None``."""
        has_pool = ctypes.c_int(0)
        num_raw = ctypes.c_int32(0)
        num_ctr = ctypes.c_int32(0)
        _safe_call(
            _LIB.FLC_BoosterHasCatCTRPool(
                self._handle,
                ctypes.byref(has_pool),
                ctypes.byref(num_raw),
                ctypes.byref(num_ctr),
            )
        )
        if not has_pool.value:
            return None
        return (int(num_raw.value), int(num_ctr.value))

    def set_cat_ctr_pool(self, pool: Any) -> "Booster":
        """Embed a fitted ``CatCTRPool`` natively inside this C++ Booster.

        Once attached, ``predict()`` on CPU and CUDA accepts raw ``num_raw_features`` input
        columns directly (NumPy, pandas DataFrames with categoricals, CuPy/PyTorch CUDA
        tensors, CSR/CSC) and computes 1-way & 2-way CTR lookup tables natively in C++/CUDA
        before any embedded oblique pool. Persists across ``save_model()`` (text & ``.falb``),
        ``model_to_string()``, and pickling.
        """
        handle = getattr(pool, "_handle", None) if pool is not None else None
        if pool is not None and handle is None:
            raise FalcataError("CatCTRPool must be fitted before attaching to a Booster.")
        _safe_call(
            _LIB.FLC_BoosterSetCatCTRPool(
                self._handle,
                handle if handle is not None else ctypes.c_void_p(0),
            )
        )
        self._clear_fast_predict_cache()
        return self

    def clear_cat_ctr_pool(self) -> "Booster":
        """Remove any embedded CatBoost CTR pool from this Booster."""
        _safe_call(_LIB.FLC_BoosterSetCatCTRPool(self._handle, ctypes.c_void_p(0)))
        self._clear_fast_predict_cache()
        return self

    @property
    def has_feature_pool(self) -> bool:
        """Whether this Booster has an embedded native FeaturePool (interactions + group-by aggregations)."""
        has_pool = ctypes.c_int(0)
        _safe_call(_LIB.FLC_BoosterHasFeaturePool(self._handle, ctypes.byref(has_pool), None, None))
        return bool(has_pool.value)

    def feature_pool_info(self) -> Optional[Tuple[int, int]]:
        """Return ``(num_input_features, num_generated_features)`` if a FeaturePool is embedded, else ``None``."""
        has_pool = ctypes.c_int(0)
        num_in = ctypes.c_int32(0)
        num_gen = ctypes.c_int32(0)
        _safe_call(
            _LIB.FLC_BoosterHasFeaturePool(
                self._handle,
                ctypes.byref(has_pool),
                ctypes.byref(num_in),
                ctypes.byref(num_gen),
            )
        )
        if not has_pool.value:
            return None
        return (int(num_in.value), int(num_gen.value))

    def set_feature_pool(self, pool: Any) -> "Booster":
        """Embed a fitted ``FeaturePool`` natively inside this C++ Booster.

        When composing multiple embedded pools, attach them in reverse execution order:
        ``set_oblique_pool()`` -> ``set_feature_pool()`` -> ``set_cat_ctr_pool()``.
        """
        if pool is not None:
            from .feature_pool import FeaturePool  # noqa: PLC0415

            if not isinstance(pool, FeaturePool):
                raise TypeError(f"pool must be a FeaturePool or None, got {type(pool).__name__}")
            handle = pool._handle
            if handle is None:
                raise FalcataError("FeaturePool must be fitted before attaching to a Booster.")
        else:
            handle = None
        _safe_call(
            _LIB.FLC_BoosterSetFeaturePool(
                self._handle,
                handle if handle is not None else ctypes.c_void_p(0),
            )
        )
        self._clear_fast_predict_cache()
        return self

    def clear_feature_pool(self) -> "Booster":
        """Remove any embedded FeaturePool from this Booster."""
        _safe_call(_LIB.FLC_BoosterSetFeaturePool(self._handle, ctypes.c_void_p(0)))
        self._clear_fast_predict_cache()
        return self

    @property
    def has_oblique_pool(self) -> bool:
        """Whether this Booster has an embedded native sparse oblique projection pool."""
        has_pool = ctypes.c_int(0)
        _safe_call(_LIB.FLC_BoosterHasObliquePool(self._handle, ctypes.byref(has_pool), None, None))
        return bool(has_pool.value)

    def oblique_pool_info(self) -> Optional[Tuple[int, int]]:
        """Return ``(num_raw_features, num_projections)`` if an oblique pool is embedded, else ``None``."""
        has_pool = ctypes.c_int(0)
        num_raw = ctypes.c_int32(0)
        num_proj = ctypes.c_int32(0)
        _safe_call(
            _LIB.FLC_BoosterHasObliquePool(
                self._handle,
                ctypes.byref(has_pool),
                ctypes.byref(num_raw),
                ctypes.byref(num_proj),
            )
        )
        if not has_pool.value:
            return None
        return (int(num_raw.value), int(num_proj.value))

    def set_oblique_pool(
        self,
        pool: Any,
        *,
        num_raw_features: Optional[int] = None,
        raw_col_indices: Optional[Union[List[int], Tuple[int, ...], np.ndarray]] = None,
        zero_terms: bool = False,
        na_summary_blocks: int = 0,
        na_raw_limit: int = 0,
    ) -> "Booster":
        """Embed a fitted ``ObliquePool`` (and/or row-missingness summary) natively inside this C++ Booster.

        Once attached, ``predict()`` on CPU and CUDA accepts raw ``num_raw_features`` input
        columns directly (NumPy, pandas DataFrames with categoricals, CuPy/PyTorch CUDA
        tensors, CSR/CSC) and computes oblique projections and optional NA summary counts
        natively in C++/CUDA without any external sidecar or Python transform. Persists across
        ``save_model()`` (text & ``.falb``), ``model_to_string()``, and pickling.

        Parameters
        ----------
        pool : ObliquePool or None
            Fitted ``ObliquePool`` instance (may be ``None`` when ``na_summary_blocks > 0``).
        num_raw_features : int or None, optional (default=None)
            Total raw input column count (including non-projected/categorical columns).
            Defaults to ``pool.num_features_``.
        raw_col_indices : sequence of int or None, optional (default=None)
            Mapping from each pool numeric column ``0..pool.num_features_-1`` to its raw
            input column index in ``0..num_raw_features-1`` (required when ``num_raw_features``
            differs from ``pool.num_features_``).
        zero_terms : bool, optional (default=False)
            If True, attach a zero-term schema placeholder (zero projection compute) when
            all oblique trees were pruned out of the model.
        na_summary_blocks : int, optional (default=0)
            Number of column-block missingness summary counts appended after projections
            (``1 + na_summary_blocks`` features: ``[total_na, blk_0_na, ...]``). 0 disables.
        na_raw_limit : int, optional (default=0)
            Number of leading raw columns scanned for NaN (0 scans all ``num_raw_features``).
        """
        na_blocks = int(na_summary_blocks)
        na_lim = int(na_raw_limit)
        rg_offsets_raw: Optional[np.ndarray] = None
        rg_knots_x_raw: Optional[np.ndarray] = None
        rg_knots_z_raw: Optional[np.ndarray] = None
        if pool is None:
            if na_blocks <= 0:
                raise ValueError("pool cannot be None unless na_summary_blocks > 0")
            if num_raw_features is None or int(num_raw_features) < 1:
                raise ValueError("num_raw_features (>= 1) is required when pool is None")
            n_raw = int(num_raw_features)
            n_proj = 0
            center = np.zeros(n_raw, dtype=np.float64)
            scale = np.ones(n_raw, dtype=np.float64)
            offsets = np.zeros(1, dtype=np.int64)
            cols = np.empty(0, dtype=np.int32)
            weights = np.empty(0, dtype=np.float64)
        else:
            if getattr(pool, "feature_idx_", None) is None or getattr(pool, "weights_", None) is None:
                raise FalcataError("ObliquePool must be fitted before attaching to a Booster.")
            pool_n_feat = int(pool.num_features_)
            n_proj = int(pool.num_projections)
            n_raw = pool_n_feat if num_raw_features is None else int(num_raw_features)
            if raw_col_indices is not None:
                col_map = np.asarray(list(raw_col_indices), dtype=np.int32)
                if col_map.ndim != 1 or len(col_map) != pool_n_feat:
                    raise ValueError(
                        f"raw_col_indices must have length {pool_n_feat} (pool.num_features_), got {col_map.shape}"
                    )
                if np.any(col_map < 0) or np.any(col_map >= n_raw):
                    raise ValueError(f"raw_col_indices entries must lie in [0, {n_raw})")
                if len(np.unique(col_map)) != pool_n_feat:
                    raise ValueError("raw_col_indices must not contain duplicate column indices")
            elif n_raw != pool_n_feat:
                raise ValueError(
                    f"raw_col_indices is required when num_raw_features ({n_raw}) != pool.num_features_ ({pool_n_feat})"
                )
            else:
                col_map = None

            center = np.zeros(n_raw, dtype=np.float64)
            scale = np.ones(n_raw, dtype=np.float64)
            if zero_terms:
                split_imp = self.feature_importance(importance_type="split")
                if n_raw + n_proj <= len(split_imp) and int(np.sum(split_imp[n_raw : n_raw + n_proj])) > 0:
                    raise ValueError(
                        "zero_terms=True cannot be used when trees still split on oblique projection columns."
                    )
                offsets = np.zeros(n_proj + 1, dtype=np.int64)
                cols = np.empty(0, dtype=np.int32)
                weights = np.empty(0, dtype=np.float64)
            else:
                pool_center = np.asarray(pool.center_, dtype=np.float64)
                pool_scale = np.asarray(pool.scale_, dtype=np.float64)
                if pool_center.shape != (pool_n_feat,) or pool_scale.shape != (pool_n_feat,):
                    raise ValueError(
                        f"pool.center_ {pool_center.shape} and pool.scale_ {pool_scale.shape} "
                        f"must have shape ({pool_n_feat},)"
                    )
                if col_map is None:
                    center[:] = pool_center
                    scale[:] = pool_scale
                else:
                    center[col_map] = pool_center
                    scale[col_map] = pool_scale
                lengths = [len(idx) for idx in pool.feature_idx_]
                offsets = np.zeros(n_proj + 1, dtype=np.int64)
                np.cumsum(lengths, out=offsets[1:])
                total_terms = int(offsets[-1])
                if total_terms > 0:
                    raw_idx = np.ascontiguousarray(np.concatenate(pool.feature_idx_), dtype=np.int32)
                    cols = np.ascontiguousarray(col_map[raw_idx], dtype=np.int32) if col_map is not None else raw_idx
                    weights = np.ascontiguousarray(np.concatenate(pool.weights_), dtype=np.float64)
                else:
                    cols = np.empty(0, dtype=np.int32)
                    weights = np.empty(0, dtype=np.float64)
                if getattr(pool, "has_rank_gauss_", False) and total_terms > 0:
                    from .oblique import _validate_rank_gauss_arrays  # noqa: PLC0415

                    p_rg_off, _, _ = _validate_rank_gauss_arrays(
                        pool_n_feat,
                        getattr(pool, "rg_offsets_", None),
                        getattr(pool, "rg_knots_x_", None),
                        getattr(pool, "rg_knots_z_", None),
                    )
                    p_rg_x = np.ascontiguousarray(pool.rg_knots_x_, dtype=np.float64)
                    p_rg_z = np.ascontiguousarray(pool.rg_knots_z_, dtype=np.float64)
                    if len(p_rg_x) == 0:
                        pass
                    elif col_map is None:
                        rg_offsets_raw = p_rg_off
                        rg_knots_x_raw = p_rg_x
                        rg_knots_z_raw = p_rg_z
                    else:
                        raw_x_by_col: List[Optional[np.ndarray]] = [None] * n_raw
                        raw_z_by_col: List[Optional[np.ndarray]] = [None] * n_raw
                        for pi in range(pool_n_feat):
                            lo, hi = int(p_rg_off[pi]), int(p_rg_off[pi + 1])
                            if hi > lo:
                                rc = int(col_map[pi])
                                raw_x_by_col[rc] = p_rg_x[lo:hi]
                                raw_z_by_col[rc] = p_rg_z[lo:hi]
                        rg_offsets_raw = np.zeros(n_raw + 1, dtype=np.int64)
                        x_chunks: List[np.ndarray] = []
                        z_chunks: List[np.ndarray] = []
                        acc_k = 0
                        for rc in range(n_raw):
                            xc = raw_x_by_col[rc]
                            zc = raw_z_by_col[rc]
                            if xc is not None and zc is not None:
                                acc_k += len(xc)
                                x_chunks.append(xc)
                                z_chunks.append(zc)
                            rg_offsets_raw[rc + 1] = acc_k
                        if x_chunks:
                            rg_knots_x_raw = np.ascontiguousarray(np.concatenate(x_chunks), dtype=np.float64)
                            rg_knots_z_raw = np.ascontiguousarray(np.concatenate(z_chunks), dtype=np.float64)
                        else:
                            rg_offsets_raw = None

        cols_ptr = ctypes.c_void_p(int(cols.ctypes.data) if len(cols) > 0 else 0)
        weights_ptr = ctypes.c_void_p(int(weights.ctypes.data) if len(weights) > 0 else 0)
        if rg_offsets_raw is not None and rg_knots_x_raw is not None and rg_knots_z_raw is not None:
            _safe_call(
                _LIB.FLC_BoosterSetObliquePoolV2(
                    self._handle,
                    ctypes.c_int32(n_raw),
                    ctypes.c_int32(n_proj),
                    ctypes.c_void_p(int(offsets.ctypes.data)),
                    cols_ptr,
                    weights_ptr,
                    ctypes.c_void_p(int(center.ctypes.data)),
                    ctypes.c_void_p(int(scale.ctypes.data)),
                    ctypes.c_int32(na_blocks),
                    ctypes.c_int32(na_lim),
                    ctypes.c_void_p(int(rg_offsets_raw.ctypes.data)),
                    ctypes.c_void_p(int(rg_knots_x_raw.ctypes.data)),
                    ctypes.c_void_p(int(rg_knots_z_raw.ctypes.data)),
                )
            )
        elif na_blocks > 0 or na_lim > 0 or n_proj == 0:
            _safe_call(
                _LIB.FLC_BoosterSetObliquePoolEx(
                    self._handle,
                    ctypes.c_int32(n_raw),
                    ctypes.c_int32(n_proj),
                    ctypes.c_void_p(int(offsets.ctypes.data)),
                    cols_ptr,
                    weights_ptr,
                    ctypes.c_void_p(int(center.ctypes.data)),
                    ctypes.c_void_p(int(scale.ctypes.data)),
                    ctypes.c_int32(na_blocks),
                    ctypes.c_int32(na_lim),
                )
            )
        else:
            _safe_call(
                _LIB.FLC_BoosterSetObliquePool(
                    self._handle,
                    ctypes.c_int32(n_raw),
                    ctypes.c_int32(n_proj),
                    ctypes.c_void_p(int(offsets.ctypes.data)),
                    cols_ptr,
                    weights_ptr,
                    ctypes.c_void_p(int(center.ctypes.data)),
                    ctypes.c_void_p(int(scale.ctypes.data)),
                )
            )
        self._clear_fast_predict_cache()
        return self

    def clear_oblique_pool(self) -> "Booster":
        """Remove any embedded sparse oblique projection pool from this Booster."""
        _safe_call(_LIB.FLC_BoosterClearObliquePool(self._handle))
        self._clear_fast_predict_cache()
        return self

    def feature_name(self) -> List[str]:
        """Get names of features.

        Returns
        -------
        result : list of str
            List with names of features.
        """
        num_feature = self.num_feature()
        # Get name of features
        tmp_out_len = ctypes.c_int(0)
        reserved_string_buffer_size = 255
        required_string_buffer_size = ctypes.c_size_t(0)
        string_buffers = [ctypes.create_string_buffer(reserved_string_buffer_size) for _ in range(num_feature)]
        ptr_string_buffers = (ctypes.c_char_p * num_feature)(*map(ctypes.addressof, string_buffers))  # type: ignore[misc]
        _safe_call(
            _LIB.FLC_BoosterGetFeatureNames(
                self._handle,
                ctypes.c_int(num_feature),
                ctypes.byref(tmp_out_len),
                ctypes.c_size_t(reserved_string_buffer_size),
                ctypes.byref(required_string_buffer_size),
                ptr_string_buffers,
            )
        )
        if num_feature != tmp_out_len.value:
            raise ValueError("Length of feature names doesn't equal with num_feature")
        actual_string_buffer_size = required_string_buffer_size.value
        # if buffer length is not long enough, reallocate buffers
        if reserved_string_buffer_size < actual_string_buffer_size:
            string_buffers = [ctypes.create_string_buffer(actual_string_buffer_size) for _ in range(num_feature)]
            ptr_string_buffers = (ctypes.c_char_p * num_feature)(*map(ctypes.addressof, string_buffers))  # type: ignore[misc]
            _safe_call(
                _LIB.FLC_BoosterGetFeatureNames(
                    self._handle,
                    ctypes.c_int(num_feature),
                    ctypes.byref(tmp_out_len),
                    ctypes.c_size_t(actual_string_buffer_size),
                    ctypes.byref(required_string_buffer_size),
                    ptr_string_buffers,
                )
            )
        return [string_buffers[i].value.decode("utf-8") for i in range(num_feature)]

    def feature_importance(
        self,
        importance_type: str = "split",
        iteration: Optional[int] = None,
        per_output: bool = False,
    ) -> np.ndarray:
        """Get feature importances.

        Parameters
        ----------
        importance_type : str, optional (default="split")
            How the importance is calculated.
            If "split", result contains numbers of times the feature is used in a model.
            If "gain", result contains total gains of splits which use the feature.
        iteration : int or None, optional (default=None)
            Limit number of iterations in the feature importance calculation.
            If None, if the best iteration exists, it is used; otherwise, all trees are used.
            If <= 0, all trees are used (no limits).
        per_output : bool, optional (default=False)
            If True, return the importances of every raw output of the model (target, class, ...) separately.
            Their sum over the outputs is the result for ``per_output=False``.
            For ``tree_mode="vector_leaf"``, where one tree serves all outputs, only "gain" is available: the gain of
            each split is divided between the outputs in proportion to the squared difference the split makes to them.
            That is each output's own gain for ``multi_regression`` without leaf regularization (``lambda_l2``, or
            ``cat_l2`` on categorical splits), gradient quantization (``quant_mode``) or sketching (``sketch_method``,
            on by default above 16 outputs), and an approximation otherwise.

        Returns
        -------
        result : numpy array
            Array with feature importances, of shape ``(num_feature,)``,
            or ``(num_output, num_feature)`` if ``per_output=True``.
        """
        if iteration is None:
            iteration = self.best_iteration
        importance_type_int = _FEATURE_IMPORTANCE_TYPE_MAPPER[importance_type]
        if per_output:
            num_output = max(self._leaf_value_dim(), self.num_model_per_iteration())
            result: np.ndarray = np.empty((num_output, self.num_feature()), dtype=np.float64)
            out_len = ctypes.c_int64(0)
            out_num_output = ctypes.c_int(0)
            _safe_call(
                _LIB.FLC_BoosterFeatureImportancePerOutput(
                    self._handle,
                    ctypes.c_int(iteration),
                    ctypes.c_int(importance_type_int),
                    ctypes.c_int64(result.size),
                    ctypes.byref(out_len),
                    ctypes.byref(out_num_output),
                    result.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
            )
            if (out_num_output.value, out_len.value) != (num_output, result.size):
                raise ValueError("Wrong length for feature importances per output")
        else:
            result = np.empty(self.num_feature(), dtype=np.float64)
            _safe_call(
                _LIB.FLC_BoosterFeatureImportance(
                    self._handle,
                    ctypes.c_int(iteration),
                    ctypes.c_int(importance_type_int),
                    result.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
            )
        if importance_type_int == _C_API_FEATURE_IMPORTANCE_SPLIT:
            return result.astype(np.int32)
        else:
            return result

    def _get_split_thresholds(self, feature_idx: int, num_iteration: int) -> np.ndarray:
        """Collect all numeric split thresholds for ``feature_idx`` via the C++ scan API."""
        out_len = ctypes.c_int64(0)
        out_buf = ctypes.c_void_p()
        _safe_call(
            _LIB.FLC_BoosterGetSplitThresholdsOwned(
                self._handle,
                ctypes.c_int(0),
                ctypes.c_int(num_iteration),
                ctypes.c_int(feature_idx),
                ctypes.byref(out_len),
                ctypes.byref(out_buf),
            )
        )
        try:
            n = out_len.value
            if n == 0:
                return np.empty(0, dtype=np.float64)
            result = np.empty(n, dtype=np.float64)
            ctypes.memmove(result.ctypes.data, out_buf, n * ctypes.sizeof(ctypes.c_double))
            return result
        finally:
            if out_buf.value is not None:
                _LIB.FLC_FreeOwnedDoubleBuffer(out_buf)

    def get_split_value_histogram(
        self,
        feature: Union[int, str],
        bins: Optional[Union[int, str]] = None,
        xgboost_style: bool = False,
    ) -> Union[Tuple[np.ndarray, np.ndarray], np.ndarray, pd_DataFrame]:
        """Get split value histogram for the specified feature.

        Parameters
        ----------
        feature : int or str
            The feature name or index the histogram is calculated for.
            If int, interpreted as index.
            If str, interpreted as name.

            .. warning::

                Categorical features are not supported.

        bins : int, str or None, optional (default=None)
            The maximum number of bins.
            If None, or int and > number of unique split values and ``xgboost_style=True``,
            the number of bins equals number of unique split values.
            If str, it should be one from the list of the supported values by ``numpy.histogram()`` function.
        xgboost_style : bool, optional (default=False)
            Whether the returned result should be in the same form as it is in XGBoost.
            If False, the returned value is tuple of 2 numpy arrays as it is in ``numpy.histogram()`` function.
            If True, the returned value is matrix, in which the first column is the right edges of non-empty bins
            and the second one is the histogram values.

        Returns
        -------
        result_tuple : tuple of 2 numpy arrays
            If ``xgboost_style=False``, the values of the histogram of used splitting values for the specified feature
            and the bin edges.
        result_array_like : numpy array or pandas DataFrame (if pandas is installed)
            If ``xgboost_style=True``, the histogram of used splitting values for the specified feature.
        """
        num_iteration = self.best_iteration
        feature_indices: List[int]
        if isinstance(feature, str):
            feature_indices = [idx for idx, name in enumerate(self.feature_name()) if name == feature]
        elif isinstance(feature, (int, np.integer, np.bool_)):
            idx = int(feature)
            feature_indices = [idx] if 0 <= idx <= 0x7FFFFFFF else []
        elif isinstance(feature, (float, np.floating)):
            if np.isfinite(feature) and float(feature).is_integer():
                idx = int(feature)
                feature_indices = [idx] if 0 <= idx <= 0x7FFFFFFF else []
            else:
                feature_indices = []
        else:
            feature_indices = []

        if not feature_indices:
            values = np.empty(0, dtype=np.float64)
        elif len(feature_indices) == 1:
            values = self._get_split_thresholds(feature_indices[0], num_iteration)
        else:
            chunks = [self._get_split_thresholds(idx, num_iteration) for idx in feature_indices]
            values = np.concatenate(chunks)

        if bins is None or isinstance(bins, int) and xgboost_style:
            n_unique = len(np.unique(values))
            bins = max(min(n_unique, bins) if bins is not None else n_unique, 1)
        hist, bin_edges = np.histogram(values, bins=bins)
        if xgboost_style:
            ret = np.column_stack((bin_edges[1:], hist))
            ret = ret[ret[:, 1] > 0]
            if PANDAS_INSTALLED:
                return pd_DataFrame(ret, columns=["SplitValue", "Count"])
            else:
                return ret
        else:
            return hist, bin_edges

    def __inner_eval(
        self,
        *,
        data_name: str,
        data_idx: int,
        feval: Optional[Union[_FALCATA_CustomEvalFunction, List[_FALCATA_CustomEvalFunction]]],
    ) -> List[_FALCATA_BoosterEvalMethodResultType]:
        """Evaluate training or validation data."""
        if data_idx >= self.__num_dataset:
            raise ValueError("Data_idx should be smaller than number of dataset")
        self.__get_eval_info()
        ret = []
        if self.__num_inner_eval > 0:
            result = np.empty(self.__num_inner_eval, dtype=np.float64)
            tmp_out_len = ctypes.c_int(0)
            _safe_call(
                _LIB.FLC_BoosterGetEval(
                    self._handle,
                    ctypes.c_int(data_idx),
                    ctypes.byref(tmp_out_len),
                    result.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
            )
            if tmp_out_len.value != self.__num_inner_eval:
                raise ValueError("Wrong length of eval results")
            for i in range(self.__num_inner_eval):
                ret.append((data_name, self.__name_inner_eval[i], result[i], self.__higher_better_inner_eval[i]))
        if callable(feval):
            feval = [feval]
        if feval is not None:
            if data_idx == 0:
                cur_data = self.train_set
            else:
                cur_data = self.valid_sets[data_idx - 1]
            for eval_function in feval:
                if eval_function is None:
                    continue
                feval_ret = eval_function(self.__inner_predict(data_idx=data_idx), cur_data)
                if isinstance(feval_ret, list):
                    for metric_name, metric_value, maximize in feval_ret:
                        ret.append((data_name, metric_name, metric_value, maximize))
                else:
                    metric_name, metric_value, maximize = feval_ret
                    ret.append((data_name, metric_name, metric_value, maximize))
        return ret

    def __inner_predict(self, *, data_idx: int) -> np.ndarray:
        """Predict for training and validation dataset."""
        if data_idx >= self.__num_dataset:
            raise ValueError("Data_idx should be smaller than number of dataset")
        if self.__inner_predict_buffer[data_idx] is None:
            if data_idx == 0:
                n_preds = self.train_set.num_data() * self.__num_class
            else:
                n_preds = self.valid_sets[data_idx - 1].num_data() * self.__num_class
            self.__inner_predict_buffer[data_idx] = np.empty(n_preds, dtype=np.float64)
        # avoid to predict many time in one iteration
        if not self.__is_predicted_cur_iter[data_idx]:
            tmp_out_len = ctypes.c_int64(0)
            data_ptr = self.__inner_predict_buffer[data_idx].ctypes.data_as(ctypes.POINTER(ctypes.c_double))  # type: ignore[union-attr]
            _safe_call(
                _LIB.FLC_BoosterGetPredict(
                    self._handle,
                    ctypes.c_int(data_idx),
                    ctypes.byref(tmp_out_len),
                    data_ptr,
                )
            )
            if tmp_out_len.value != len(self.__inner_predict_buffer[data_idx]):  # type: ignore[arg-type]
                raise ValueError(f"Wrong length of predict results for data {data_idx}")
            self.__is_predicted_cur_iter[data_idx] = True
        result: np.ndarray = self.__inner_predict_buffer[data_idx]  # type: ignore[assignment]
        if self.__num_class > 1:
            num_data = result.size // self.__num_class
            result = result.reshape(num_data, self.__num_class, order="F")
        return result

    def __get_eval_info(self) -> None:
        """Get inner evaluation count and names."""
        if self.__need_reload_eval_info:
            self.__need_reload_eval_info = False
            out_num_eval = ctypes.c_int(0)
            # Get num of inner evals
            _safe_call(
                _LIB.FLC_BoosterGetEvalCounts(
                    self._handle,
                    ctypes.byref(out_num_eval),
                )
            )
            self.__num_inner_eval = out_num_eval.value
            if self.__num_inner_eval > 0:
                # Get name of eval metrics
                tmp_out_len = ctypes.c_int(0)
                reserved_string_buffer_size = 255
                required_string_buffer_size = ctypes.c_size_t(0)
                string_buffers = [
                    ctypes.create_string_buffer(reserved_string_buffer_size) for _ in range(self.__num_inner_eval)
                ]
                ptr_string_buffers = (ctypes.c_char_p * self.__num_inner_eval)(*map(ctypes.addressof, string_buffers))  # type: ignore[misc]
                _safe_call(
                    _LIB.FLC_BoosterGetEvalNames(
                        self._handle,
                        ctypes.c_int(self.__num_inner_eval),
                        ctypes.byref(tmp_out_len),
                        ctypes.c_size_t(reserved_string_buffer_size),
                        ctypes.byref(required_string_buffer_size),
                        ptr_string_buffers,
                    )
                )
                if self.__num_inner_eval != tmp_out_len.value:
                    raise ValueError("Length of eval names doesn't equal with num_evals")
                actual_string_buffer_size = required_string_buffer_size.value
                # if buffer length is not long enough, reallocate buffers
                if reserved_string_buffer_size < actual_string_buffer_size:
                    string_buffers = [
                        ctypes.create_string_buffer(actual_string_buffer_size) for _ in range(self.__num_inner_eval)
                    ]
                    ptr_string_buffers = (ctypes.c_char_p * self.__num_inner_eval)(
                        *map(ctypes.addressof, string_buffers)
                    )  # type: ignore[misc]
                    _safe_call(
                        _LIB.FLC_BoosterGetEvalNames(
                            self._handle,
                            ctypes.c_int(self.__num_inner_eval),
                            ctypes.byref(tmp_out_len),
                            ctypes.c_size_t(actual_string_buffer_size),
                            ctypes.byref(required_string_buffer_size),
                            ptr_string_buffers,
                        )
                    )
                self.__name_inner_eval = [string_buffers[i].value.decode("utf-8") for i in range(self.__num_inner_eval)]
                self.__higher_better_inner_eval = [_is_higher_better(name) for name in self.__name_inner_eval]


def predict_many(
    boosters: List["Booster"],
    data: Any,
    start_iteration: Any = 0,
    num_iteration: Any = None,
    raw_score: bool = False,
    deterministic: bool = False,
    device: Optional[str] = None,
    **kwargs: Any,
) -> List[Any]:
    """Predict with several boosters in one call, on the GPU (CUDA or Apple Silicon Metal) or the CPU.

    Each job is one booster on one input, and gets exactly what
    ``booster.predict(data, device=..., start_iteration=..., num_iteration=..., raw_score=..., deterministic=...)``
    returns for it. On CUDA, jobs share kernel launches in the default summation mode (minimizing launch
    overhead for many small predictions). On Apple Silicon with a Metal build, ``device="metal"`` or
    ``device=None`` (when CUDA is unavailable) runs each job natively on the Metal GPU through
    ``FLC_BoostersPredictForMatMetal`` with zero-copy unified-memory input reads. On the CPU
    (``FLC_BoostersPredictForMat``), small jobs run side by side, one per thread, and large jobs use every thread.

    Parameters
    ----------
    boosters : list of Booster
        The booster of each job; one booster may appear in several jobs (e.g. at several ``num_iteration``).
    data : 2-D array, or list of 2-D arrays
        One input for every job, or one per job: all numpy arrays (the results are numpy arrays), or all device
        arrays (CuPy, PyTorch, any ``__cuda_array_interface__``) on one CUDA GPU (the results are device arrays of the
        same library). The inputs of one call are all float32 or all float64; other dtypes are read as float32.
        An input given to several jobs is copied to the device once on CUDA and read zero-copy on unified-memory Metal.
    start_iteration : int or list of int, optional (default=0)
        For every job, or per job, as in ``Booster.predict``.
    num_iteration : int, None, or list of them, optional (default=None)
        For every job, or per job, as in ``Booster.predict`` (None: the best iteration if there is one and
        ``start_iteration <= 0``, else every iteration from ``start_iteration``).
    raw_score : bool, optional (default=False)
        Whether to predict raw scores.
    deterministic : bool, optional (default=False)
        As in ``Booster.predict``: True adds each output's leaf values in tree order (bit-identical to the CPU
        predictor); its jobs then run one after the other. The CPU always adds in tree order.
    device : {'cuda', 'gpu', 'metal', 'cpu', None}, optional (default=None)
        Backend to use. ``None`` selects CUDA when usable, else Metal on Apple Silicon, else the CPU. ``'cpu'`` takes
        numpy arrays only.
    **kwargs
        Other parameters for the prediction, shared by every job (``predict_disable_shape_check``,
        ``gpu_device_id``).

    Returns
    -------
    results : list
        One prediction per job, in the order of ``boosters``.
    """
    if device is not None and device not in ("cuda", "gpu", "metal", "cpu"):
        raise ValueError(f"predict_many: device must be None, 'cuda', 'gpu', 'metal', or 'cpu', got {device!r}")
    boosters = list(boosters)
    n = len(boosters)
    if n == 0:
        return []
    inputs = list(data) if isinstance(data, (list, tuple)) else [data] * n
    starts = list(start_iteration) if isinstance(start_iteration, (list, tuple)) else [start_iteration] * n
    nums = list(num_iteration) if isinstance(num_iteration, (list, tuple)) else [num_iteration] * n
    if not (len(inputs) == len(starts) == len(nums) == n):
        raise ValueError(
            f"predict_many: {n} boosters, {len(inputs)} inputs, {len(starts)} start_iteration and "
            f"{len(nums)} num_iteration values"
        )
    first_cai = getattr(inputs[0], "__cuda_array_interface__", None)
    on_device = first_cai is not None
    if device == "metal":
        if on_device:
            raise ValueError("predict_many(device='metal') cannot read a CUDA device array: copy it to the host first")
        if not _has_metal_predictor():
            raise FalcataError(
                "predict_many(device='metal') needs the Metal predictor: a Metal build of Falcata and a Metal GPU"
            )
        backend = "metal"
    elif device == "cpu":
        if on_device:
            raise ValueError("predict_many(device='cpu') cannot read a CUDA device array: copy it to the host first")
        backend = "cpu"
    elif device in ("cuda", "gpu") or on_device:
        if not _cuda_predictor_usable():
            raise FalcataError("predict_many needs the CUDA predictor: a CUDA build of Falcata and a usable GPU")
        backend = "cuda"
    else:
        if _cuda_predictor_usable():
            backend = "cuda"
        elif _has_metal_predictor():
            backend = "metal"
        else:
            requested = str(_choose_param_value("device_type", kwargs, "cpu")["device_type"]).strip().lower()
            if requested in ("cuda", "gpu", "metal"):
                raise FalcataError(
                    f"predict_many: device_type={requested!r} was requested, but no GPU predictor is usable"
                )
            backend = "cpu"
    prepared: Dict[int, Tuple[Any, int, int, int, int, int, int]] = {}
    parts = []
    stream = 0
    for x in inputs:
        key = id(x)
        if key not in prepared:
            cai = first_cai if x is inputs[0] else getattr(x, "__cuda_array_interface__", None)
            if (cai is not None) != on_device:
                raise TypeError("predict_many: the inputs must be all numpy arrays or all device arrays")
            if cai is not None:
                device_parts = _cuda_array_parts(x, cai)
                prepared[key] = device_parts[:7]
                if not stream:
                    stream = _cuda_array_stream(device_parts[0], device_parts[7])
            else:
                if not isinstance(x, np.ndarray) or x.ndim != 2:
                    raise TypeError("predict_many takes 2-D numpy arrays or 2-D device arrays")
                if x.dtype not in (np.float32, np.float64):
                    x = x.astype(np.float32)  # as the CPU predictor reads every other dtype (exactly)
                if not (x.flags["C_CONTIGUOUS"] or x.flags["F_CONTIGUOUS"]):
                    x = np.ascontiguousarray(x)
                nrow, ncol = x.shape
                rs, cs = (ncol, 1) if x.flags["C_CONTIGUOUS"] else (1, nrow)
                code = _C_API_DTYPE_FLOAT32 if x.dtype == np.float32 else _C_API_DTYPE_FLOAT64
                prepared[key] = (x, x.ctypes.data, code, nrow, ncol, rs, cs)
        parts.append(prepared[key])
    codes = {p[2] for p in parts}
    if len(codes) != 1:
        raise TypeError("predict_many: the inputs of one call must be all float32 or all float64")
    predict_type = _C_API_PREDICT_RAW_SCORE if raw_score else _C_API_PREDICT_NORMAL
    outs: List[Any] = []
    widths = []
    resolved = []
    for b, p, start, num in zip(boosters, parts, starts, nums, strict=True):
        if num is None:
            num = b.best_iteration if start <= 0 else -1
        resolved.append((int(start), int(num)))
        per_row = ctypes.c_int64(0)
        _safe_call(
            _LIB.FLC_BoosterCalcNumPredict(
                b._handle,
                ctypes.c_int(1),
                ctypes.c_int(predict_type),
                ctypes.c_int(int(start)),
                ctypes.c_int(int(num)),
                ctypes.byref(per_row),
            )
        )
        width = per_row.value
        shape = (p[3], width) if width != 1 else (p[3],)
        outs.append(
            _empty_like_device(p[0], shape, np.float64, p[1]) if on_device else np.empty(shape, dtype=np.float64)
        )
        widths.append(width)
    c_handles = (ctypes.c_void_p * n)(*[b._handle.value for b in boosters])
    c_data = (ctypes.c_void_p * n)(*[p[1] for p in parts])
    for p in parts:
        if max(p[3], abs(p[5]), abs(p[6])) > _MAX_INT32:
            raise ValueError(
                "predict_many: rows and strides of a job must fit in 32 bits; predict a larger matrix with "
                "Booster.predict"
            )
    c_nrow = (ctypes.c_int32 * n)(*[p[3] for p in parts])
    c_ncol = (ctypes.c_int32 * n)(*[p[4] for p in parts])
    c_start = (ctypes.c_int * n)(*[r[0] for r in resolved])
    c_num = (ctypes.c_int * n)(*[r[1] for r in resolved])
    c_len = (ctypes.c_int64 * n)()
    dtype_code = codes.pop()
    param_cstr = _c_str(_param_dict_to_str(kwargs))
    if backend != "cuda":
        c_is_row_major = (ctypes.c_int * n)(*[1 if p[0].flags["C_CONTIGUOUS"] else 0 for p in parts])
        c_out_host = (ctypes.POINTER(ctypes.c_double) * n)(
            *[o.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) for o in outs]
        )
    if backend == "cpu":
        _safe_call(
            _LIB.FLC_BoostersPredictForMat(
                ctypes.c_int(n),
                c_handles,
                c_data,
                ctypes.c_int(dtype_code),
                c_nrow,
                c_ncol,
                c_is_row_major,
                ctypes.c_int(predict_type),
                c_start,
                c_num,
                param_cstr,
                c_out_host,
                c_len,
            )
        )
    elif backend == "metal":
        _safe_call(
            _LIB.FLC_BoostersPredictForMatMetal(
                ctypes.c_int(n),
                c_handles,
                c_data,
                ctypes.c_int(dtype_code),
                c_nrow,
                c_ncol,
                c_is_row_major,
                ctypes.c_int(predict_type),
                c_start,
                c_num,
                param_cstr,
                ctypes.c_int(1 if deterministic else 0),
                c_out_host,
                c_len,
            )
        )
    else:
        c_rs = (ctypes.c_int32 * n)(*[p[5] for p in parts])
        c_cs = (ctypes.c_int32 * n)(*[p[6] for p in parts])
        ptrs = [int(o.__cuda_array_interface__["data"][0]) if on_device else o.ctypes.data for o in outs]
        c_out = (ctypes.c_void_p * n)(*ptrs)
        _safe_call(
            _LIB.FLC_BoostersPredictForMatCUDA(
                ctypes.c_int(n),
                c_handles,
                c_data,
                ctypes.c_int(dtype_code),
                c_nrow,
                c_ncol,
                c_rs,
                c_cs,
                ctypes.c_int(1 if on_device else 0),
                ctypes.c_void_p(stream),
                ctypes.c_int(predict_type),
                c_start,
                c_num,
                param_cstr,
                ctypes.c_int(1 if deterministic else 0),
                c_out,
                c_len,
            )
        )
    for i in range(n):
        if c_len[i] != parts[i][3] * widths[i]:
            raise FalcataError(f"predict_many: job {i} wrote {c_len[i]} values, expected {parts[i][3] * widths[i]}")
    return outs


def _cv_boosters_update_many_with_eval(
    boosters: List[Booster],
    *,
    num_iters: int,
    init_iteration: int,
    start_step: int,
    total_iters: int,
    eval_freq: int,
    eval_data_indices: np.ndarray,
    stopping_rounds: int,
    min_iterations: int,
    early_stop_active: Optional[np.ndarray],
    higher_better: Optional[np.ndarray],
    min_delta: Optional[np.ndarray],
    es_has_best: Optional[ctypes.c_int],
    es_best_score: Optional[np.ndarray],
    es_best_iter: Optional[np.ndarray],
    es_evals_since_best: Optional[np.ndarray],
    es_best_mean_rows: Optional[np.ndarray],
    es_best_std_rows: Optional[np.ndarray],
    out_eval_means: Optional[np.ndarray],
    out_eval_stds: Optional[np.ndarray],
    out_last_eval_means: Optional[np.ndarray],
    out_last_eval_stds: Optional[np.ndarray],
) -> Tuple[int, int, int, int]:
    """Run multiple CV boosting iterations with built-in cross-fold eval and optional early stopping inside C++."""
    if not boosters:
        raise ValueError("boosters must be non-empty.")
    for booster in boosters:
        booster._check_can_update_builtin()

    for name, arr, expected_dtype in (
        ("eval_data_indices", eval_data_indices, np.dtype(np.intc)),
        ("early_stop_active", early_stop_active, np.dtype(np.int8)),
        ("higher_better", higher_better, np.dtype(np.int8)),
        ("min_delta", min_delta, np.dtype(np.float64)),
        ("es_best_score", es_best_score, np.dtype(np.float64)),
        ("es_best_iter", es_best_iter, np.dtype(np.intc)),
        ("es_evals_since_best", es_evals_since_best, np.dtype(np.intc)),
        ("es_best_mean_rows", es_best_mean_rows, np.dtype(np.float64)),
        ("es_best_std_rows", es_best_std_rows, np.dtype(np.float64)),
        ("out_eval_means", out_eval_means, np.dtype(np.float64)),
        ("out_eval_stds", out_eval_stds, np.dtype(np.float64)),
        ("out_last_eval_means", out_last_eval_means, np.dtype(np.float64)),
        ("out_last_eval_stds", out_last_eval_stds, np.dtype(np.float64)),
    ):
        if arr is not None:
            if not arr.flags.c_contiguous:
                raise ValueError(f"{name} must be C-contiguous.")
            if arr.dtype != expected_dtype:
                raise ValueError(f"{name} must have dtype {expected_dtype}, got {arr.dtype}.")

    num_slots = len(eval_data_indices) * boosters[0]._get_num_inner_eval()
    if num_slots > 0:
        for name, arr, min_size in (
            ("early_stop_active", early_stop_active, num_slots),
            ("higher_better", higher_better, num_slots),
            ("min_delta", min_delta, num_slots),
            ("es_best_score", es_best_score, num_slots),
            ("es_best_iter", es_best_iter, num_slots),
            ("es_evals_since_best", es_evals_since_best, num_slots),
            ("es_best_mean_rows", es_best_mean_rows, num_slots * num_slots),
            ("es_best_std_rows", es_best_std_rows, num_slots * num_slots),
            ("out_last_eval_means", out_last_eval_means, num_slots),
            ("out_last_eval_stds", out_last_eval_stds, num_slots),
        ):
            if arr is not None and arr.size < min_size:
                raise ValueError(f"{name} must have at least {min_size} elements, got {arr.size}.")
        if num_iters > 0 and eval_freq >= 1 and (out_eval_means is not None or out_eval_stds is not None):
            if eval_freq == 1:
                expected_evals = num_iters
            else:
                end_step = start_step + num_iters
                expected_evals = (end_step // eval_freq) - (start_step // eval_freq)
                if end_step == total_iters and total_iters % eval_freq != 0:
                    expected_evals += 1
            min_eval_elems = expected_evals * num_slots
            for name, arr in (("out_eval_means", out_eval_means), ("out_eval_stds", out_eval_stds)):
                if arr is not None and arr.size < min_eval_elems:
                    raise ValueError(f"{name} must have at least {min_eval_elems} elements, got {arr.size}.")

    null_int_p = ctypes.POINTER(ctypes.c_int)()
    null_int8_p = ctypes.POINTER(ctypes.c_int8)()
    null_double_p = ctypes.POINTER(ctypes.c_double)()

    num_folds = len(boosters)
    c_handles = (ctypes.c_void_p * num_folds)(
        *[b._handle.value if isinstance(b._handle, ctypes.c_void_p) else b._handle for b in boosters]
    )
    eval_indices_ptr = (
        eval_data_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int)) if len(eval_data_indices) > 0 else null_int_p
    )
    completed_iters = ctypes.c_int(0)
    num_evals = ctypes.c_int(0)
    stop_reason = ctypes.c_int(0)
    winning_slot = ctypes.c_int(-1)
    try:
        _safe_call(
            _LIB.FLC_CVBoostersUpdateManyItersWithEval(
                c_handles,
                ctypes.c_int(num_folds),
                ctypes.c_int(num_iters),
                ctypes.c_int(init_iteration),
                ctypes.c_int(start_step),
                ctypes.c_int(total_iters),
                ctypes.c_int(eval_freq),
                ctypes.c_int(len(eval_data_indices)),
                eval_indices_ptr,
                ctypes.c_int(stopping_rounds),
                ctypes.c_int(min_iterations),
                early_stop_active.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))
                if early_stop_active is not None
                else null_int8_p,
                higher_better.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))
                if higher_better is not None
                else null_int8_p,
                min_delta.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if min_delta is not None else null_double_p,
                ctypes.byref(es_has_best) if es_has_best is not None else null_int_p,
                es_best_score.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                if es_best_score is not None
                else null_double_p,
                es_best_iter.ctypes.data_as(ctypes.POINTER(ctypes.c_int)) if es_best_iter is not None else null_int_p,
                es_evals_since_best.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
                if es_evals_since_best is not None
                else null_int_p,
                es_best_mean_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                if es_best_mean_rows is not None
                else null_double_p,
                es_best_std_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                if es_best_std_rows is not None
                else null_double_p,
                ctypes.byref(completed_iters),
                ctypes.byref(num_evals),
                ctypes.byref(stop_reason),
                ctypes.byref(winning_slot),
                out_eval_means.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                if out_eval_means is not None
                else null_double_p,
                out_eval_stds.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                if out_eval_stds is not None
                else null_double_p,
                out_last_eval_means.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                if out_last_eval_means is not None
                else null_double_p,
                out_last_eval_stds.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                if out_last_eval_stds is not None
                else null_double_p,
            )
        )
    finally:
        if num_iters > 0:
            for booster in boosters:
                booster._mark_updated()
    return completed_iters.value, num_evals.value, stop_reason.value, winning_slot.value
