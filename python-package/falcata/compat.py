# coding: utf-8
"""Compatibility library."""

from typing import TYPE_CHECKING, Any, List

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
        "_FalcataComputeSampleWeight",
        "_FalcataGroupKFold",
        "_FalcataLabelEncoder",
        "_FalcataModelBase",
        "_FalcataRegressorBase",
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
        _FalcataComputeSampleWeight,
        _FalcataGroupKFold,
        _FalcataLabelEncoder,
        _FalcataModelBase,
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


# additional scikit-learn imports only for type hints
if TYPE_CHECKING:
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
