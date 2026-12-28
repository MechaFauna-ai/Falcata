# coding: utf-8
"""Falcata, Light Gradient Boosting Machine.

Contributors: https://github.com/MechaFauna-ai/Falcata/graphs/contributors.
"""

import importlib as _importlib
import sys as _sys
from importlib.machinery import ModuleSpec as _ModuleSpec
from importlib.util import find_spec as _find_spec
from pathlib import Path
from types import ModuleType as _ModuleType
from typing import TYPE_CHECKING as _TYPE_CHECKING
from typing import Any as _Any
from typing import Dict as _Dict
from typing import List as _List
from typing import Optional as _Optional

# .basic is intentionally loaded as early as possible, to dlopen() lib_falcata.{dll,dylib,so}
# and its dependencies as early as possible
from ._version import _resolve_version_info
from .basic import Booster, Dataset, Sequence, get_pickle_format, predict_many, register_logger, set_pickle_format
from .bio_io import dataset_bit_widths, dataset_from_packed_bits, read_plink_bed, read_plink_pgen
from .callback import EarlyStopException, early_stopping, log_evaluation, record_evaluation, reset_parameter
from .cat_ctr import CatCTRPool
from .catset_forest import CatSetForest
from .causal import CausalForest, UpliftForest, auuc_score, qini_auc_score, uplift_at_k
from .compressor import (
    AddModel,
    AutoCompressedModel,
    BornAgainModel,
    CompiledCModel,
    CompiledFilGpuModel,
    CompiledLlvmModel,
    CompiledTensorModel,
    CompressedModel,
    CompressorStats,
    EnsembleProfile,
    LosslessEncodedModel,
    QuickScorerModel,
    available_compressors,
    compress,
    inspect_booster_structure,
)
from .conformal import (
    ConformalClassifier,
    ConformalRegressor,
    conformal_classification_metrics,
    conformal_group_coverage,
    conformal_quantile,
    conformal_regression_metrics,
)
from .cross_fit_teacher import CrossFitTeacherResult, cross_fit_teacher
from .diverse_ensemble import (
    DiverseEnsemble,
    ModelSpec,
    SelectionResult,
    default_diverse_specs,
    imbalanced_diverse_specs,
    select_ensemble_weights,
)
from .ebm import EBMClassifier, EBMRegressor
from .engine import CVBooster, cv, train
from .ensemble import (
    Bags,
    Ensemble,
    GroupBlendResult,
    GroupKFold,
    LogUniform,
    TimeSeriesSplit,
    fit_caruana_greedy,
    fit_group_balanced_blend,
    fit_multiclass_temperature_cv,
    fit_non_negative_logistic,
    fit_non_negative_ridge,
    merge_boosters,
    optimize_binary_threshold,
)
from .evaluation import PairedBootstrapResult, paired_group_bootstrap
from .explain import GbmStepResult, gbm_step, partial_dependence
from .feature_pool import FeaturePool
from .fit_many import FitManyBinnedMatrix, FitManyResult, fit_many
from .fpga import export_fpga
from .hurdle import HurdleReconciliation, reconcile_hurdle
from .ibug import IBUGRegressor
from .imbalance import (
    BalancedROS,
    BalancedRUS,
    Bootstrap,
    FoldMask,
    ImbalanceProfile,
    Subsample,
    build_row_mult,
    compose_row_mult,
    find_tomek_links,
    find_tomek_links_cv,
    imbalance_profile,
    prior_odds_shift,
    recalibrate_prior,
)
from .importers import from_catboost, from_xgboost
from .isolation import IsolationForest
from .libpath import _LIB_PATH
from .many_target import many_target_importance
from .neural_tabular import NeuralTabularModel
from .oblique import ObliquePool
from .rff_kernel import RFFKernelModel
from .signed_magnitude import SignedMagnitude, build_signed_magnitude_targets
from .survival_forest import (
    RandomSurvivalForest,
    concordance_index,
    cox_predict_survival_function,
    integrated_brier_score,
    uno_concordance_index,
)

try:
    from .plotting import create_tree_digraph, plot_importance, plot_metric, plot_split_value_histogram, plot_tree
except ImportError:
    pass

# The scikit-learn and Dask estimators are imported on first use, through the module
# __getattr__ below (PEP 562), not here: falcata.sklearn imports scikit-learn, and importing
# it eagerly loaded scikit-learn's bundled OpenMP runtime next to lib_falcata's in every
# program, including those that never use these estimators
# (https://github.com/MechaFauna-ai/Falcata/issues/764).
#
# The LGBM* names are backwards-compatible aliases for the pre-rename class names, kept so
# that code written against the LightGBM-era spelling keeps working. They are the same
# objects, not subclasses.
_LAZY_ATTRS = {
    "FalcataModel": ("sklearn", "FalcataModel"),
    "FalcataRegressor": ("sklearn", "FalcataRegressor"),
    "FalcataClassifier": ("sklearn", "FalcataClassifier"),
    "FalcataRanker": ("sklearn", "FalcataRanker"),
    "FalcataExtraTreesRegressor": ("ranger", "FalcataExtraTreesRegressor"),
    "FalcataExtraTreesClassifier": ("ranger", "FalcataExtraTreesClassifier"),
    "FalcataRandomForestRegressor": ("ranger", "FalcataRandomForestRegressor"),
    "FalcataRandomForestClassifier": ("ranger", "FalcataRandomForestClassifier"),
    "ranger": ("ranger", "ranger"),
    "FalcataIsolationForest": ("sklearn", "FalcataIsolationForest"),
    "LGBMModel": ("sklearn", "FalcataModel"),
    "LGBMRegressor": ("sklearn", "FalcataRegressor"),
    "LGBMClassifier": ("sklearn", "FalcataClassifier"),
    "LGBMRanker": ("sklearn", "FalcataRanker"),
    "DaskFalcataRegressor": ("dask", "DaskFalcataRegressor"),
    "DaskFalcataClassifier": ("dask", "DaskFalcataClassifier"),
    "DaskFalcataRanker": ("dask", "DaskFalcataRanker"),
    "DaskLGBMRegressor": ("dask", "DaskFalcataRegressor"),
    "DaskLGBMClassifier": ("dask", "DaskFalcataClassifier"),
    "DaskLGBMRanker": ("dask", "DaskFalcataRanker"),
}
_LAZY_SUBMODULES = frozenset({"sklearn", "dask", "impute", "multilabel", "irf", "grn", "select"})

if _TYPE_CHECKING:
    # let type checkers see the real classes
    from . import irf
    from .dask import DaskFalcataClassifier, DaskFalcataRanker, DaskFalcataRegressor
    from .sklearn import FalcataClassifier, FalcataIsolationForest, FalcataModel, FalcataRanker, FalcataRegressor

    LGBMModel = FalcataModel
    LGBMRegressor = FalcataRegressor
    LGBMClassifier = FalcataClassifier
    LGBMRanker = FalcataRanker
    DaskLGBMRegressor = DaskFalcataRegressor
    DaskLGBMClassifier = DaskFalcataClassifier
    DaskLGBMRanker = DaskFalcataRanker


def __getattr__(name: str) -> _Any:
    if name in _LAZY_SUBMODULES:
        module_name, attr = name, None
    elif name in _LAZY_ATTRS:
        module_name, attr = _LAZY_ATTRS[name]
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    # As when these were imported eagerly inside 'try: ... except ImportError: pass', a
    # submodule that cannot be imported leaves its names absent: AttributeError here,
    # ImportError for 'from falcata import ...'.
    try:
        module = _importlib.import_module(f"{__name__}.{module_name}")
    except ImportError as err:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from err
    value = module if attr is None else getattr(module, attr)
    if module_name in _LAZY_ATTRS:  # the import has just put the module in the place of the function ranger()
        globals()[module_name] = getattr(module, _LAZY_ATTRS[module_name][1] or module_name)
    globals()[name] = value
    return value


def __dir__() -> _List[str]:
    return sorted(set(globals()) | _LAZY_SUBMODULES | set(_LAZY_ATTRS))


class _FalcataModule(_ModuleType):
    """Module type that lets ``sys.modules["lightgbm"] = falcata`` stand in for LightGBM.

    Some tools read ``lightgbm.__dict__[name]`` for each name in ``__all__``, which skips the module
    ``__getattr__`` above. Only while falcata stands in for LightGBM, ``__dict__`` loads the lazy names first.
    """

    @property
    def __dict__(self) -> _Dict[str, _Any]:  # type: ignore[override]
        names = _ModuleType.__dict__["__dict__"].__get__(self)  # type: ignore[index]
        if _sys.modules.get("lightgbm") is self:
            for name in names.get("__all__", ()):
                if name not in names:
                    getattr(self, name, None)
        return names

    def __reduce__(self) -> _Any:
        # cloudpickle and joblib pickle a plain module by name, but not a subclass of the module type
        return _importlib.import_module, (self.__name__,)


class _LightGBMSubmoduleFinder:
    """Resolve ``lightgbm.<submodule>`` to ``falcata.<submodule>`` while falcata stands in for LightGBM.

    Python would otherwise load a second copy of the submodule, whose classes are not falcata's.
    """

    @staticmethod
    def find_spec(fullname: str, path: _Any = None, target: _Any = None) -> _Any:
        if not fullname.startswith("lightgbm.") or "lightgbm" not in _sys.modules:
            return None
        if _sys.modules["lightgbm"] is not _sys.modules.get(__name__):
            return None
        if _find_spec(__name__ + fullname[len("lightgbm") :]) is None:
            return None
        return _ModuleSpec(fullname, _LightGBMSubmoduleFinder)  # type: ignore[arg-type]

    @staticmethod
    def create_module(spec: _Any) -> _Any:
        module = _importlib.import_module(__name__ + spec.name[len("lightgbm") :])
        spec.loader_state = module.__spec__
        return module

    @staticmethod
    def exec_module(module: _Any) -> None:
        # the submodule has run already; only give it back its own spec, which the import system replaced
        module.__spec__ = module.__spec__.loader_state


_sys.modules[__name__].__class__ = _FalcataModule
_sys.meta_path.insert(0, _LightGBMSubmoduleFinder)  # type: ignore[arg-type]

__version__, _VERSION_SOURCE, _VERSION_FILE = _resolve_version_info(Path(__file__).resolve().parent)


def get_version_info() -> _Dict[str, _Optional[str]]:
    """Return version and native-library provenance for the imported ``falcata`` package.

    Returns
    -------
    info : dict of str to str or None
        Dictionary with keys:

        - ``"version"``: Package version string (same as ``falcata.__version__``),
          or ``"unknown"`` if no authoritative ``VERSION.txt`` was found.
        - ``"version_source"``: One of ``"packaged"`` (in-package ``VERSION.txt``),
          ``"source_checkout"`` (repository-root ``VERSION.txt``), or ``"unknown"``.
        - ``"version_file"``: Path to the ``VERSION.txt`` that supplied ``version``,
          or ``None`` when ``version_source == "unknown"``.
        - ``"library_path"``: Path to the loaded native ``lib_falcata`` shared library,
          or ``None`` when running with ``FALCATA_BUILD_DOC=True``.
    """
    return {
        "version": __version__,
        "version_source": _VERSION_SOURCE,
        "version_file": str(_VERSION_FILE) if _VERSION_FILE is not None else None,
        "library_path": _LIB_PATH,
    }


__all__ = [
    "get_version_info",
    "many_target_importance",
    "PairedBootstrapResult",
    "paired_group_bootstrap",
    "CrossFitTeacherResult",
    "cross_fit_teacher",
    "from_catboost",
    "from_xgboost",
    "CatCTRPool",
    "CatSetForest",
    "CausalForest",
    "UpliftForest",
    "qini_auc_score",
    "auuc_score",
    "uplift_at_k",
    "ConformalRegressor",
    "ConformalClassifier",
    "conformal_quantile",
    "conformal_regression_metrics",
    "conformal_classification_metrics",
    "conformal_group_coverage",
    "HurdleReconciliation",
    "reconcile_hurdle",
    "FeaturePool",
    "FitManyBinnedMatrix",
    "FitManyResult",
    "fit_many",
    "impute",
    "multilabel",
    "grn",
    "select",
    "EBMRegressor",
    "EBMClassifier",
    "IBUGRegressor",
    "IsolationForest",
    "NeuralTabularModel",
    "ObliquePool",
    "RFFKernelModel",
    "RandomSurvivalForest",
    "concordance_index",
    "uno_concordance_index",
    "integrated_brier_score",
    "cox_predict_survival_function",
    "get_pickle_format",
    "set_pickle_format",
    "Dataset",
    "Booster",
    "AddModel",
    "AutoCompressedModel",
    "BornAgainModel",
    "CompiledCModel",
    "CompiledFilGpuModel",
    "CompiledLlvmModel",
    "CompiledTensorModel",
    "CompressedModel",
    "CompressorStats",
    "EnsembleProfile",
    "LosslessEncodedModel",
    "QuickScorerModel",
    "available_compressors",
    "compress",
    "dataset_bit_widths",
    "dataset_from_packed_bits",
    "read_plink_bed",
    "read_plink_pgen",
    "export_fpga",
    "inspect_booster_structure",
    "predict_many",
    "CVBooster",
    "Sequence",
    "register_logger",
    "train",
    "cv",
    "gbm_step",
    "GbmStepResult",
    "partial_dependence",
    "Bags",
    "LogUniform",
    "GroupKFold",
    "TimeSeriesSplit",
    "Ensemble",
    "merge_boosters",
    "GroupBlendResult",
    "fit_group_balanced_blend",
    "fit_non_negative_ridge",
    "fit_non_negative_logistic",
    "fit_caruana_greedy",
    "fit_multiclass_temperature_cv",
    "optimize_binary_threshold",
    "ModelSpec",
    "SignedMagnitude",
    "build_signed_magnitude_targets",
    "SelectionResult",
    "DiverseEnsemble",
    "default_diverse_specs",
    "imbalanced_diverse_specs",
    "select_ensemble_weights",
    "Subsample",
    "Bootstrap",
    "FoldMask",
    "BalancedRUS",
    "BalancedROS",
    "build_row_mult",
    "imbalance_profile",
    "ImbalanceProfile",
    "compose_row_mult",
    "find_tomek_links",
    "find_tomek_links_cv",
    "prior_odds_shift",
    "recalibrate_prior",
    "FalcataModel",
    "LGBMModel",
    "FalcataRegressor",
    "LGBMRegressor",
    "FalcataClassifier",
    "LGBMClassifier",
    "FalcataRanker",
    "FalcataExtraTreesRegressor",
    "FalcataExtraTreesClassifier",
    "FalcataRandomForestRegressor",
    "FalcataRandomForestClassifier",
    "ranger",
    "FalcataIsolationForest",
    "LGBMRanker",
    "DaskFalcataRegressor",
    "DaskLGBMRegressor",
    "DaskFalcataClassifier",
    "DaskLGBMClassifier",
    "DaskFalcataRanker",
    "DaskLGBMRanker",
    "log_evaluation",
    "record_evaluation",
    "reset_parameter",
    "early_stopping",
    "EarlyStopException",
    "plot_importance",
    "plot_split_value_histogram",
    "plot_metric",
    "plot_tree",
    "create_tree_digraph",
    "irf",
]
