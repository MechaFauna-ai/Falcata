# coding: utf-8
"""Compatibility library."""

import sys
from functools import lru_cache
from typing import TYPE_CHECKING, Any, List, Optional, Protocol, Tuple, Union

import numpy as np

"""sklearn"""
# scikit-learn is not imported here. falcata.compat used to import it at module level, so
# ``import falcata`` loaded scikit-learn, and with it scikit-learn's bundled OpenMP runtime
# next to the one lib_falcata uses, even in programs that never touch the scikit-learn API
# (https://github.com/MechaFauna-ai/Falcata/issues/764). The scikit-learn shims now live in
# falcata._sklearn_compat, which the module __getattr__ below imports the first time one of
# these names is looked up, e.g. when falcata.sklearn is imported.
#
# One consequence: scikit-learn used to be imported here before pandas, for
# https://github.com/lightgbm-org/LightGBM/issues/6509 (static TLS exhaustion on aarch64
# Linux). It is now imported whenever falcata.sklearn is first used. lib_falcata itself is
# still loaded first, see the top of basic.py.
_SKLEARN_COMPAT_NAMES = frozenset(
    {
        "SKLEARN_INSTALLED",
        "SKLEARN_CHECK_SAMPLE_WEIGHT_HAS_ALLOW_ZERO_WEIGHTS_ARG",
        "FalcataNotFittedError",
        "_FalcataAssertAllFinite",
        "_FalcataBaseCrossValidator",
        "_FalcataCheckClassificationTargets",
        "_FalcataCheckSampleWeight",
        "_FalcataClassifierBase",
        "_FalcataColumnOr1d",
        "_FalcataComputeSampleWeight",
        "_FalcataGroupKFold",
        "_FalcataLabelEncoder",
        "_FalcataModelBase",
        "_FalcataRegressorBase",
        "_FalcataOutlierBase",
        "_FalcataStratifiedKFold",
        "_FalcataValidateData",
        "_sklearn_version",
    }
)

if TYPE_CHECKING:
    # for type checkers only; at runtime the module __getattr__ below provides these names
    from ._sklearn_compat import (  # noqa: F401
        SKLEARN_CHECK_SAMPLE_WEIGHT_HAS_ALLOW_ZERO_WEIGHTS_ARG,
        SKLEARN_INSTALLED,
        FalcataNotFittedError,
        _FalcataAssertAllFinite,
        _FalcataBaseCrossValidator,
        _FalcataCheckClassificationTargets,
        _FalcataCheckSampleWeight,
        _FalcataClassifierBase,
        _FalcataColumnOr1d,
        _FalcataComputeSampleWeight,
        _FalcataGroupKFold,
        _FalcataLabelEncoder,
        _FalcataModelBase,
        _FalcataOutlierBase,
        _FalcataRegressorBase,
        _FalcataStratifiedKFold,
        _FalcataValidateData,
        _sklearn_version,
    )


def __getattr__(name: str) -> Any:
    if name in _SKLEARN_COMPAT_NAMES:
        from . import _sklearn_compat  # noqa: PLC0415

        value = getattr(_sklearn_compat, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# additional optional imports only for type hints
if TYPE_CHECKING:
    from typing import TypeGuard

    import scipy.sparse

    # sklearn.utils.Tags can be imported unconditionally once
    # falcata's minimum scikit-learn version is 1.6 or higher
    try:
        from sklearn.utils import Tags as _sklearn_Tags
    except ImportError:
        _sklearn_Tags = None

"""pandas"""
try:
    from pandas import DataFrame as pd_DataFrame
    from pandas import Series as pd_Series
    from pandas import concat

    try:
        from pandas import CategoricalDtype as pd_CategoricalDtype
    except ImportError:
        from pandas.api.types import CategoricalDtype as pd_CategoricalDtype
    PANDAS_INSTALLED = True
except ImportError:
    PANDAS_INSTALLED = False

    class pd_Series:  # type: ignore
        """Dummy class for pandas.Series."""

        def __init__(self, *args: Any, **kwargs: Any):
            pass

    class pd_DataFrame:  # type: ignore
        """Dummy class for pandas.DataFrame."""

        def __init__(self, *args: Any, **kwargs: Any):
            pass

    class pd_CategoricalDtype:  # type: ignore
        """Dummy class for pandas.CategoricalDtype."""

        def __init__(self, *args: Any, **kwargs: Any):
            pass

    concat = None

"""scipy.sparse (lazy)"""


def _is_scipy_spmatrix(obj: Any) -> "TypeGuard[scipy.sparse.spmatrix]":
    """Check whether ``obj`` is a ``scipy.sparse`` matrix or sparse array without importing ``scipy``."""
    ss = sys.modules.get("scipy.sparse")
    if ss is None:
        return False
    sparray = getattr(ss, "sparray", None)
    if sparray is not None:
        return isinstance(obj, (ss.spmatrix, sparray))
    return isinstance(obj, ss.spmatrix)


def _is_scipy_csr(obj: Any) -> "TypeGuard[scipy.sparse.csr_matrix]":
    """Check whether ``obj`` is a ``scipy.sparse`` CSR matrix or CSR array without importing ``scipy``."""
    ss = sys.modules.get("scipy.sparse")
    if ss is None:
        return False
    csr_array = getattr(ss, "csr_array", None)
    if csr_array is not None:
        return isinstance(obj, (ss.csr_matrix, csr_array))
    return isinstance(obj, ss.csr_matrix)


def _is_scipy_csc(obj: Any) -> "TypeGuard[scipy.sparse.csc_matrix]":
    """Check whether ``obj`` is a ``scipy.sparse`` CSC matrix or CSC array without importing ``scipy``."""
    ss = sys.modules.get("scipy.sparse")
    if ss is None:
        return False
    csc_array = getattr(ss, "csc_array", None)
    if csc_array is not None:
        return isinstance(obj, (ss.csc_matrix, csc_array))
    return isinstance(obj, ss.csc_matrix)


"""anndata (lazy)"""


def _is_anndata(obj: Any) -> bool:
    """Check whether ``obj`` is an ``anndata.AnnData`` without eagerly importing ``anndata``."""
    ad = sys.modules.get("anndata")
    if ad is not None:
        ad_cls = getattr(ad, "AnnData", None)
        if ad_cls is not None and isinstance(obj, ad_cls):
            return True
    # Duck-type fallback for lightweight AnnData-compatible views / subclasses.
    return (
        type(obj).__name__ == "AnnData" and hasattr(obj, "X") and hasattr(obj, "var_names") and hasattr(obj, "layers")
    )


def _extract_anndata_matrix(
    adata: Any,
    layer: Optional[str] = None,
) -> Tuple[Any, Optional[List[str]]]:
    """Extract the matrix (``.X`` or ``.layers[layer]``) and ``var_names`` from AnnData without densifying."""
    if layer is not None:
        if layer not in adata.layers:
            raise KeyError(f"Layer {layer!r} not found in AnnData.layers (available: {list(adata.layers.keys())}).")
        mat = adata.layers[layer]
    else:
        mat = adata.X
    if mat is None:
        raise ValueError("AnnData matrix is None; pass a non-empty `.X` or specify `layer`.")
    var_names: Optional[List[str]] = None
    if hasattr(adata, "var_names") and adata.var_names is not None:
        var_names = [str(v) for v in adata.var_names]
    return mat, var_names


"""Arrow PyCapsule Interface"""


class _ArrowCStreamLike(Protocol):
    """Protocol for objects implementing the Arrow PyCapsule C Stream interface."""

    def __len__(self) -> int: ...

    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any: ...


class _ArrowCArrayLike(Protocol):
    """Protocol for objects implementing the Arrow PyCapsule C Array interface."""

    def __len__(self) -> int: ...

    def __arrow_c_array__(self, requested_schema: Any = None) -> Any: ...


_ArrowLike = Union[_ArrowCStreamLike, _ArrowCArrayLike]


def _arrow_dataframe_shape(obj: Any) -> Optional[Tuple[int, int]]:
    """Return ``(nrows, ncols)`` for a 2-D Arrow-compatible table/DataFrame, else ``None``."""
    shape = getattr(obj, "shape", None)
    if isinstance(shape, tuple) and len(shape) == 2:
        return (int(shape[0]), int(shape[1]))
    num_rows = getattr(obj, "num_rows", None)
    num_columns = getattr(obj, "num_columns", None)
    if isinstance(num_rows, int) and isinstance(num_columns, int):
        return (num_rows, num_columns)
    return None


@lru_cache(maxsize=1)
def _has_pyarrow_spec() -> bool:
    import importlib.util  # noqa: PLC0415

    return importlib.util.find_spec("pyarrow") is not None


def _pyarrow_available() -> bool:
    """Return whether ``pyarrow`` is importable without importing it."""
    return "pyarrow" in sys.modules or _has_pyarrow_spec()


def _is_arrow_dataframe(obj: Any) -> "TypeGuard[_ArrowCStreamLike]":
    """Check whether ``obj`` is a 2-D Arrow-compatible table/DataFrame (excluding pandas)."""
    if type(obj) is np.ndarray or isinstance(obj, (pd_DataFrame, pd_Series)):
        return False
    if hasattr(obj, "__arrow_c_stream__"):
        return _arrow_dataframe_shape(obj) is not None
    # Polars 1.0.x does not expose __arrow_c_stream__ on DataFrame, only to_arrow().
    pl = sys.modules.get("polars")
    return pl is not None and isinstance(obj, pl.DataFrame)


def _is_arrow_series(obj: Any) -> "TypeGuard[_ArrowLike]":
    """Check whether ``obj`` is a 1-D Arrow-compatible array/Series (excluding pandas)."""
    if type(obj) is np.ndarray or isinstance(obj, (pd_DataFrame, pd_Series)):
        return False
    if hasattr(obj, "__arrow_c_stream__"):
        return _arrow_dataframe_shape(obj) is None and not hasattr(obj, "schema")
    if hasattr(obj, "__arrow_c_array__"):
        return _arrow_dataframe_shape(obj) is None and not hasattr(obj, "schema") and _pyarrow_available()
    # Polars 1.0.x does not expose __arrow_c_stream__ on Series, only to_arrow().
    pl = sys.modules.get("polars")
    return pl is not None and isinstance(obj, pl.Series)


def _is_arrow_object(obj: Any) -> "TypeGuard[_ArrowLike]":
    """Check whether ``obj`` is a 1-D or 2-D Arrow-compatible object (excluding pandas)."""
    if type(obj) is np.ndarray or isinstance(obj, (pd_DataFrame, pd_Series)):
        return False
    if hasattr(obj, "__arrow_c_stream__"):
        return True
    if hasattr(obj, "__arrow_c_array__"):
        return _pyarrow_available()
    pl = sys.modules.get("polars")
    return pl is not None and isinstance(obj, (pl.DataFrame, pl.Series))


def _arrow_dataframe_column_names(obj: Any) -> Optional[List[str]]:
    """Return column names for a 2-D Arrow-compatible table/DataFrame without consuming its stream."""
    col_names = getattr(obj, "column_names", None)
    if isinstance(col_names, list):
        return list(col_names)
    columns = getattr(obj, "columns", None)
    if isinstance(columns, list) and (len(columns) == 0 or isinstance(columns[0], str)):
        return list(columns)
    schema = getattr(obj, "schema", None)
    if schema is not None:
        names = getattr(schema, "names", None)
        if isinstance(names, list):
            return list(names)
        if callable(names):
            return list(names())
    return None


def _export_arrow_c_stream(obj: Any) -> object:
    """Export an Arrow-compatible object to an ``arrow_array_stream`` PyCapsule."""
    arrow_c_stream = getattr(obj, "__arrow_c_stream__", None)
    if arrow_c_stream is not None:
        return arrow_c_stream()
    # Polars 1.0.x exposes to_arrow() before __arrow_c_stream__ was added.
    to_arrow = getattr(obj, "to_arrow", None)
    if to_arrow is not None:
        arrow_obj = to_arrow()
        arrow_c_stream = getattr(arrow_obj, "__arrow_c_stream__", None)
        if arrow_c_stream is not None:
            return arrow_c_stream()
        obj = arrow_obj
    # 1-D Arrow arrays (e.g. pyarrow.Array or custom __arrow_c_array__ exporters)
    # only expose __arrow_c_array__; wrap them in a single-chunk stream via pyarrow.
    if hasattr(obj, "__arrow_c_array__"):
        try:
            import pyarrow as pa  # noqa: PLC0415
        except ImportError as err:
            raise TypeError(
                f"Object of type {type(obj).__name__} only supports __arrow_c_array__ "
                "(pyarrow is required to wrap it as an Arrow stream)."
            ) from err
        arr = obj if isinstance(obj, pa.Array) else pa.array(obj)
        return pa.chunked_array([arr]).__arrow_c_stream__()
    raise TypeError(f"Object of type {type(obj).__name__} does not support the Arrow C Stream interface.")


def _arrow_series_all_ones(obj: Any) -> bool:
    """Check whether every element in a 1-D Arrow-compatible series/array equals 1."""
    try:
        pl = sys.modules.get("polars")
        if pl is not None and isinstance(obj, pl.Series):
            return obj.null_count() == 0 and bool((obj == 1).all())
        pa = sys.modules.get("pyarrow")
        if pa is not None and isinstance(obj, (pa.ChunkedArray, pa.Array)):
            if obj.null_count != 0:
                return False
            chunks = obj.chunks if isinstance(obj, pa.ChunkedArray) else (obj,)
            return all(len(chunk) == 0 or bool(np.all(chunk.to_numpy(zero_copy_only=False) == 1)) for chunk in chunks)
        arr = np.asarray(obj)
        return arr.dtype != object and bool(np.all(arr == 1))
    except Exception:
        return False


def _arrow_dataframe_take(obj: Any, indices: np.ndarray) -> Optional[Any]:
    """Subset rows of a 2-D Arrow-compatible table/DataFrame by integer indices.

    Returns ``None`` if the object cannot be subsetted.
    """
    take = getattr(obj, "take", None)
    if callable(take):
        return take(indices)
    pl = sys.modules.get("polars")
    if pl is not None and isinstance(obj, pl.DataFrame):
        return obj[indices]
    if hasattr(obj, "__getitem__"):
        try:
            return obj[indices]
        except (TypeError, KeyError, IndexError):
            pass
    if hasattr(obj, "__arrow_c_stream__") and _pyarrow_available():
        import pyarrow as pa  # noqa: PLC0415

        return pa.table(obj).take(indices)
    return None


"""cpu_count()"""


def _FalcataCpuCount(only_physical_cores: bool = True) -> int:
    ret: int
    try:
        from joblib import cpu_count  # noqa: I001,PLC0415

        ret = cpu_count(only_physical_cores=only_physical_cores)
    except ImportError:
        try:
            from psutil import cpu_count  # noqa: I001,PLC0415

            ret = cpu_count(logical=not only_physical_cores) or 1
        except ImportError:
            # stdlib cannot count physical cores: fall back to the logical count (as LightGBM does)
            from multiprocessing import cpu_count  # noqa: I001,PLC0415

            ret = cpu_count()
    return ret


__all__: List[str] = []
