# coding: utf-8
"""Thin Python wrapper for Falcata's C++ hyperparameter template & ensemble recipe registry.

All canonical template definitions (``better_default@v1``, ``benchmark_rank1@v1``,
``diverse_ensemble@v1``), task/parameter validation, alias canonicalization, and per-member
profile resolution live natively in ``lib_falcata`` behind ``FLC_ListTemplates``,
``FLC_GetTemplateParams``, and ``FLC_GetEnsembleRecipe``.
"""

from __future__ import annotations

import ctypes
import json
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from .basic import _LIB, FalcataError, _c_str, _safe_call
from .ensemble import Bags
from .imbalance import Subsample

__all__ = [
    "EnsembleRecipe",
    "list_templates",
    "get_template",
    "get_ensemble_recipe",
]


@dataclass(frozen=True)
class EnsembleRecipe:
    """Validated specification for constructing a heterogeneous :class:`falcata.Ensemble`."""

    name: str
    params: Dict[str, Any]
    members: Bags
    overrides: Dict[str, List[Any]]
    num_boost_round: int
    pack: str = "bucketed"
    feature_sampling: str = "per_member"


def _to_json_scalar(val: Any) -> Any:
    if isinstance(val, np.generic):
        return val.item()
    return val


def _serialize_override_sequences(overrides: Dict[str, Sequence[Any]]) -> str:
    payload: Dict[str, List[Any]] = {}
    for key, vals in overrides.items():
        if isinstance(vals, (str, bytes)) or not isinstance(vals, (Sequence, np.ndarray)):
            raise ValueError(f"Override '{key}' must be a sequence of per-member values, got {type(vals).__name__}")
        seq = vals.tolist() if isinstance(vals, np.ndarray) else [_to_json_scalar(v) for v in vals]
        payload[str(key)] = seq
    return json.dumps(payload)


def _call_json_api(invoker: Callable[[int, Any, Any], int]) -> Any:
    """Call a Falcata two-step JSON string C API function and parse the returned UTF-8 payload."""
    buf_len = 4096
    out_len = ctypes.c_int64(0)
    buf = ctypes.create_string_buffer(buf_len)
    try:
        _safe_call(invoker(buf_len, ctypes.byref(out_len), buf))
        needed = int(out_len.value)
        if needed > buf_len:
            buf = ctypes.create_string_buffer(needed)
            _safe_call(invoker(needed, ctypes.byref(out_len), buf))
    except FalcataError as exc:
        raise ValueError(str(exc)) from None
    return json.loads(buf.value.decode("utf-8"))


def list_templates(*, kind: str = "all") -> List[str]:
    """Return sorted names of available versioned hyperparameter templates from C++."""
    kind_c = _c_str(str(kind))
    names = _call_json_api(lambda blen, olen, buf: _LIB.FLC_ListTemplates(kind_c, ctypes.c_int64(blen), olen, buf))
    return [str(x) for x in names]


def get_template(
    name: str,
    *,
    task: str = "binary",
    num_class: Optional[int] = None,
    device: Optional[str] = None,
    **overrides: Any,
) -> Dict[str, Any]:
    """Return a validated parameter dictionary for a versioned single-model template from C++."""
    name_c = _c_str(str(name))
    task_c = _c_str(str(task))
    nc = 0 if num_class is None else int(num_class)
    dev_c = _c_str(str(device)) if device is not None else None
    extra_c = (
        _c_str(json.dumps({str(key): _to_json_scalar(val) for key, val in overrides.items()})) if overrides else None
    )
    params: Dict[str, Any] = _call_json_api(
        lambda blen, olen, buf: _LIB.FLC_GetTemplateParams(
            name_c,
            task_c,
            ctypes.c_int(nc),
            dev_c,
            extra_c,
            ctypes.c_int64(blen),
            olen,
            buf,
        )
    )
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
    feature_sampling: str = "per_member",
    pack: str = "bucketed",
) -> EnsembleRecipe:
    """Build a heterogeneous :class:`EnsembleRecipe` resolved in C++ for :class:`falcata.Ensemble`."""
    if k is not None and int(k) < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if num_boost_round is not None and int(num_boost_round) <= 0:
        raise ValueError(f"num_boost_round must be > 0, got {num_boost_round}")
    if subsample is not None and (not math.isfinite(float(subsample)) or not (0.0 < float(subsample) <= 1.0)):
        raise ValueError(f"subsample must be in (0, 1], got {subsample}")

    name_c = _c_str(str(name))
    task_c = _c_str(str(task))
    nc = 0 if num_class is None else int(num_class)
    k_val = -1 if k is None else int(k)
    dev_c = _c_str(str(device))
    sub_val = math.nan if subsample is None else float(subsample)
    rounds_val = -1 if num_boost_round is None else int(num_boost_round)
    fs_c = _c_str(str(feature_sampling))
    pack_c = _c_str(str(pack))
    extra_params_c = (
        _c_str(json.dumps({str(key): _to_json_scalar(val) for key, val in params.items()})) if params else None
    )
    extra_ov_c = _c_str(_serialize_override_sequences(overrides)) if overrides else None

    spec: Dict[str, Any] = _call_json_api(
        lambda blen, olen, buf: _LIB.FLC_GetEnsembleRecipe(
            name_c,
            task_c,
            ctypes.c_int(nc),
            ctypes.c_int(k_val),
            dev_c,
            ctypes.c_int(int(base_seed)),
            ctypes.c_double(sub_val),
            ctypes.c_int(rounds_val),
            fs_c,
            pack_c,
            extra_params_c,
            extra_ov_c,
            ctypes.c_int64(blen),
            olen,
            buf,
        )
    )

    sub_frac = float(spec["subsample"])
    rows_spec = Subsample(sub_frac) if sub_frac < 1.0 else None
    members = Bags(
        k=int(spec["k"]),
        rows=rows_spec,
        seeds="per_member",
        base_seed=int(spec["base_seed"]),
    )

    return EnsembleRecipe(
        name=str(spec["name"]),
        params=dict(spec["params"]),
        members=members,
        overrides={key: list(vals) for key, vals in spec["overrides"].items()},
        num_boost_round=int(spec["num_boost_round"]),
        pack=str(spec["pack"]),
        feature_sampling=str(spec["feature_sampling"]),
    )
