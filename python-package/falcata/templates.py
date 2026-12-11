# coding: utf-8
"""Empirically validated hyperparameter templates and heterogeneous ensemble recipes.

Inspired by TF-DF / YDF versioned hyperparameter templates (``better_default@v1``,
``benchmark_rank1@v1``) and tailored for Falcata's GPU-native GBDT and Batched
Ensembles (``diverse_ensemble@v1``).
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .ensemble import Bags
from .imbalance import Subsample

__all__ = [
    "EnsembleRecipe",
    "list_templates",
    "get_template",
    "get_ensemble_recipe",
]

_VALID_TASKS = frozenset({"binary", "regression", "multiclass", "focal"})

# Versioned single-model hyperparameter templates (never mutated in place).
_SINGLE_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "better_default@v1": {
        "num_leaves": 63,
        "max_depth": -1,
        "min_data_in_leaf": 20,
        "learning_rate": 0.05,
        "num_iterations": 300,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "cat_smooth": 10.0,
        "cat_l2": 10.0,
    },
    "benchmark_rank1@v1": {
        "num_leaves": 127,
        "max_depth": -1,
        "min_data_in_leaf": 20,
        "learning_rate": 0.03,
        "num_iterations": 600,
        "feature_fraction": 0.7,
        "feature_fraction_bynode": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l1": 0.1,
        "lambda_l2": 5.0,
        "path_smooth": 10.0,
        "cat_smooth": 20.0,
        "cat_l2": 10.0,
    },
}

# Curated 8-member diversity schedule spanning shallow/deep trees, greedy vs extra_trees,
# light vs strong L2 regularization, and narrow vs wide feature subsampling.
_DIVERSE_ENSEMBLE_V1_BASE: Dict[str, Any] = {
    "learning_rate": 0.05,
    "num_iterations": 300,
    "cat_smooth": 15.0,
    "cat_l2": 10.0,
    "verbosity": -1,
}

_DIVERSE_ENSEMBLE_V1_PROFILES: Tuple[Dict[str, Any], ...] = (
    # 0: Balanced standard GBDT (medium capacity, light regularization)
    {
        "num_leaves": 31,
        "max_depth": 6,
        "min_data_in_leaf": 20,
        "feature_fraction": 0.85,
        "lambda_l2": 1.0,
        "extra_trees": False,
        "learning_rate": 0.05,
    },
    # 1: Extremely randomized medium tree (strong split-threshold decorrelation)
    {
        "num_leaves": 63,
        "max_depth": 8,
        "min_data_in_leaf": 15,
        "feature_fraction": 0.70,
        "lambda_l2": 1.0,
        "extra_trees": True,
        "learning_rate": 0.06,
    },
    # 2: Deep high-capacity standard GBDT with strong L2 regularization
    {
        "num_leaves": 127,
        "max_depth": -1,
        "min_data_in_leaf": 30,
        "feature_fraction": 0.75,
        "lambda_l2": 5.0,
        "extra_trees": False,
        "learning_rate": 0.04,
    },
    # 3: Deep extremely randomized tree with narrow feature subsampling
    {
        "num_leaves": 127,
        "max_depth": 10,
        "min_data_in_leaf": 25,
        "feature_fraction": 0.55,
        "lambda_l2": 3.0,
        "extra_trees": True,
        "learning_rate": 0.05,
    },
    # 4: Shallow high-bias / low-variance compact GBDT
    {
        "num_leaves": 15,
        "max_depth": 5,
        "min_data_in_leaf": 40,
        "feature_fraction": 0.90,
        "lambda_l2": 2.0,
        "extra_trees": False,
        "learning_rate": 0.07,
    },
    # 5: Heavily L2-regularized smooth GBDT
    {
        "num_leaves": 63,
        "max_depth": 7,
        "min_data_in_leaf": 50,
        "feature_fraction": 0.65,
        "lambda_l2": 15.0,
        "extra_trees": False,
        "learning_rate": 0.04,
    },
    # 6: High-capacity extra_trees with strong regularization
    {
        "num_leaves": 255,
        "max_depth": -1,
        "min_data_in_leaf": 40,
        "feature_fraction": 0.60,
        "lambda_l2": 10.0,
        "extra_trees": True,
        "learning_rate": 0.05,
    },
    # 7: Medium standard GBDT with narrow column subsampling
    {
        "num_leaves": 63,
        "max_depth": 8,
        "min_data_in_leaf": 20,
        "feature_fraction": 0.50,
        "lambda_l2": 5.0,
        "extra_trees": False,
        "learning_rate": 0.05,
    },
)

_ENSEMBLE_TEMPLATES: Dict[str, Tuple[Dict[str, Any], Tuple[Dict[str, Any], ...], float]] = {
    "diverse_ensemble@v1": (_DIVERSE_ENSEMBLE_V1_BASE, _DIVERSE_ENSEMBLE_V1_PROFILES, 0.8),
}


@dataclass(frozen=True)
class EnsembleRecipe:
    """Validated specification for constructing a heterogeneous :class:`falcata.Ensemble`."""

    name: str
    params: Dict[str, Any]
    members: Bags
    overrides: Dict[str, List[Any]]
    num_boost_round: int
    pack: str = "bucketed"


def _task_params(task: str, num_class: Optional[int]) -> Dict[str, Any]:
    t = str(task).lower()
    if t not in _VALID_TASKS:
        raise ValueError(f"Unsupported task={task!r}; expected one of {sorted(_VALID_TASKS)}")
    if t == "binary":
        if num_class is not None and int(num_class) != 1:
            raise ValueError(f"task='binary' expects num_class=None or 1, got {num_class}")
        return {"objective": "binary"}
    if t == "focal":
        if num_class is not None and int(num_class) != 1:
            raise ValueError(f"task='focal' expects num_class=None or 1, got {num_class}")
        return {"objective": "binary_focal"}
    if t == "regression":
        if num_class is not None and int(num_class) != 1:
            raise ValueError(f"task='regression' expects num_class=None or 1, got {num_class}")
        return {"objective": "regression"}
    # multiclass
    if num_class is None or int(num_class) < 2:
        raise ValueError(f"task='multiclass' requires num_class >= 2, got {num_class!r}")
    return {"objective": "multiclass", "num_class": int(num_class)}


def list_templates(*, kind: str = "all") -> List[str]:
    """Return sorted names of available versioned hyperparameter templates.

    Parameters
    ----------
    kind : {"all", "single", "ensemble"}, default="all"
        Filter templates by whether they target single boosters or ``flc.Ensemble``.
    """
    if kind == "single":
        return sorted(_SINGLE_TEMPLATES.keys())
    if kind == "ensemble":
        return sorted(_ENSEMBLE_TEMPLATES.keys())
    if kind == "all":
        return sorted(list(_SINGLE_TEMPLATES.keys()) + list(_ENSEMBLE_TEMPLATES.keys()))
    raise ValueError(f"kind must be 'all', 'single', or 'ensemble', got {kind!r}")


def get_template(
    name: str,
    *,
    task: str = "binary",
    num_class: Optional[int] = None,
    device: Optional[str] = None,
    **overrides: Any,
) -> Dict[str, Any]:
    """Return a validated parameter dictionary for a versioned single-model template.

    Parameters
    ----------
    name : str
        Template identifier, e.g. ``"better_default@v1"`` or ``"benchmark_rank1@v1"``.
    task : {"binary", "regression", "multiclass", "focal"}, default="binary"
        Learning task used to set ``objective`` (and ``num_class`` for multiclass).
    num_class : int or None, default=None
        Number of classes when ``task="multiclass"``.
    device : str or None, default=None
        Optional ``device_type`` override (e.g. ``"cuda"`` or ``"cpu"``).
    **overrides : Any
        Additional Falcata parameters merged on top of the template defaults.
    """
    if name in _ENSEMBLE_TEMPLATES:
        raise ValueError(
            f"Template {name!r} is an ensemble recipe; call get_ensemble_recipe({name!r}, ...) "
            f"or Ensemble.from_template({name!r}, ...) instead."
        )
    if name not in _SINGLE_TEMPLATES:
        raise ValueError(f"Unknown template {name!r}; available single templates: {list_templates(kind='single')}")

    params = deepcopy(_SINGLE_TEMPLATES[name])
    params.update(_task_params(task, num_class))
    if device is not None:
        params["device_type"] = str(device)
    params.update(overrides)
    return params


def get_ensemble_recipe(
    name: str = "diverse_ensemble@v1",
    *,
    task: str = "binary",
    num_class: Optional[int] = None,
    k: Optional[int] = None,
    device: str = "cuda",
    base_seed: int = 42,
    subsample: Optional[float] = None,
    num_boost_round: Optional[int] = None,
    params: Optional[Dict[str, Any]] = None,
    overrides: Optional[Dict[str, Sequence[Any]]] = None,
    pack: str = "bucketed",
) -> EnsembleRecipe:
    """Build a heterogeneous :class:`EnsembleRecipe` for :class:`falcata.Ensemble`.

    Parameters
    ----------
    name : str, default="diverse_ensemble@v1"
        Ensemble recipe identifier (see :func:`list_templates(kind="ensemble")`).
    task : {"binary", "regression", "focal"}, default="binary"
        Task for the ensemble (note: GPU ``flc.Ensemble`` supports single-output
        objectives: ``"binary"``, ``"regression"``, and ``"focal"``).
    num_class : int or None, default=None
        Optional class count validation.
    k : int or None, default=None
        Number of ensemble members. Defaults to the recipe's curated member count (8).
        Values other than the default deterministically slice or cycle the profile table.
    device : str, default="cuda"
        ``device_type`` for the ensemble base parameters.
    base_seed : int, default=42
        Base RNG seed passed to :class:`falcata.Bags`.
    subsample : float or None, default=None
        Row subsampling fraction per member (defaults to the recipe's 0.8). Pass ``1.0``
        to disable row subsampling (e.g., when supplying ``fold_ids`` to ``fit()``).
    num_boost_round : int or None, default=None
        Boosting iterations per member (defaults to the recipe's ``num_iterations``).
    params : dict or None, default=None
        Extra base parameters merged into the recipe's ``params``.
    overrides : dict or None, default=None
        Extra per-member override lists merged on top of the recipe's ``overrides``.
    pack : {"bucketed", "lockstep"}, default="bucketed"
        Packing mode for :class:`falcata.Ensemble`.
    """
    if name not in _ENSEMBLE_TEMPLATES:
        raise ValueError(
            f"Unknown ensemble recipe {name!r}; available ensemble recipes: {list_templates(kind='ensemble')}"
        )
    if str(task).lower() == "multiclass":
        raise ValueError(
            "flc.Ensemble currently supports single-output tasks ('binary', 'regression', 'focal'); "
            "for multiclass use get_template('better_default@v1', task='multiclass', num_class=...)."
        )

    base_template, profiles, default_sub = _ENSEMBLE_TEMPLATES[name]
    n_members = len(profiles) if k is None else int(k)
    if n_members < 1:
        raise ValueError(f"k must be >= 1, got {n_members}")

    base_params = deepcopy(base_template)
    base_params.update(_task_params(task, num_class))
    base_params["device_type"] = str(device)
    if params is not None:
        base_params.update(params)

    rounds = int(base_params.pop("num_iterations", 300)) if num_boost_round is None else int(num_boost_round)
    if rounds <= 0:
        raise ValueError(f"num_boost_round must be > 0, got {rounds}")

    keys = sorted(profiles[0].keys())
    member_overrides: Dict[str, List[Any]] = {key: [] for key in keys}
    for i in range(n_members):
        prof = profiles[i % len(profiles)]
        for key in keys:
            member_overrides[key].append(prof[key])
    if overrides is not None:
        for key, vals in overrides.items():
            member_overrides[key] = list(vals)

    sub_frac = default_sub if subsample is None else float(subsample)
    if not (0.0 < sub_frac <= 1.0):
        raise ValueError(f"subsample must be in (0, 1], got {sub_frac}")
    rows_spec = Subsample(sub_frac) if sub_frac < 1.0 else None
    members = Bags(k=n_members, rows=rows_spec, seeds="per_member", base_seed=int(base_seed))

    return EnsembleRecipe(
        name=name,
        params=base_params,
        members=members,
        overrides=member_overrides,
        num_boost_round=rounds,
        pack=pack,
    )
