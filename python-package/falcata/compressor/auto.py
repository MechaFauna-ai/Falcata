# coding: utf-8
"""Thin Python ctypes wrapper around C++ ``Falcata::Compressor::AutoCompressorModel``.

All selection heuristics (``optimal``), empirical micro-tuning and parity checks
(``dynamic``/``auto``), per-tree ``hybrid`` CPU partitioning, per-call CPU↔CUDA
cost-model routing, and Painsky & Rosset lossless persistence live in C++
(``src/compressor/auto_compressor.cpp``).
"""

import ctypes
import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from ..basic import _LIB, Booster, FalcataError, _safe_call
from .base import (
    CompressedModel,
    CompressorStats,
    _pack_pandas_categorical_footer,
    _to_dense_host_matrix,
    _unpack_pandas_categorical_footer,
    register_compressor,
)

__all__ = [
    "AutoCompressedModel",
    "EnsembleProfile",
    "compress_dynamic",
    "compress_hybrid",
    "compress_optimal",
    "inspect_booster_structure",
]

_INSPECT_SUMMARY_LEN = 20

_MODE_MAP = {"optimal": 0, "dynamic": 1, "auto": 1, "hybrid": 2}
_GOAL_MAP = {"speed": 0, "size": 1, "interpretability": 2}
_DEVICE_MAP = {"auto": 0, "cpu": 1, "cuda": 2, "gpu": 2}
_GPU_BACKEND_MAP = {"auto": 0, "compiler-fil": 1, "native-cuda": 2, "none": 3}


@dataclass
class EnsembleProfile:
    """Structural summary returned by C++ ``FLC_BoosterInspectStructure``."""

    num_trees: int
    total_nodes: int
    total_leaves: int
    min_leaves: int
    max_leaves: int
    max_depth: int
    num_features: int
    has_cat: bool
    has_oblique: bool
    is_linear: bool
    average_output: bool
    num_tree_per_iteration: int
    leaf_value_dim: int
    is_binary: bool
    num_trees_le_32: int
    num_trees_33_64: int
    num_trees_gt_64: int
    total_splits: int
    unique_thresholds: int
    num_class: int
    per_tree_leaves: np.ndarray

    @property
    def is_single_output_axis_aligned(self) -> bool:
        """Return True when the model is a single-output axis-aligned numerical forest."""
        return (
            self.num_trees > 0
            and self.num_tree_per_iteration == 1
            and self.leaf_value_dim == 1
            and not self.has_cat
            and not self.has_oblique
            and not self.is_linear
        )

    @property
    def threshold_dedup_ratio(self) -> float:
        """Return ratio of total splits to unique (feature, threshold) pairs."""
        return float(self.total_splits) / float(max(1, self.unique_thresholds))

    @property
    def is_heterogeneous_for_hybrid(self) -> bool:
        """Return True when both shallow (<= 64 leaves) and deep (> 64) trees exist."""
        return self.num_trees_gt_64 > 0 and (self.num_trees_le_32 + self.num_trees_33_64) >= 8


def inspect_booster_structure(booster: Booster) -> EnsembleProfile:
    """Inspect a Booster's structural profile via C++ ``FLC_BoosterInspectStructure``."""
    num_trees_est = booster.num_trees()
    summary = np.zeros(_INSPECT_SUMMARY_LEN, dtype=np.int64)
    per_tree = np.zeros(max(num_trees_est, 1), dtype=np.int32)
    _safe_call(
        _LIB.FLC_BoosterInspectStructure(
            booster._handle,
            summary.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            per_tree.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int32(per_tree.size),
        )
    )
    num_trees = int(summary[0])
    if num_trees > per_tree.size:
        per_tree = np.zeros(num_trees, dtype=np.int32)
        _safe_call(
            _LIB.FLC_BoosterInspectStructure(
                booster._handle,
                summary.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                per_tree.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_int32(num_trees),
            )
        )
    return EnsembleProfile(
        num_trees=num_trees,
        total_nodes=int(summary[1]),
        total_leaves=int(summary[2]),
        min_leaves=int(summary[3]),
        max_leaves=int(summary[4]),
        max_depth=int(summary[5]),
        num_features=int(summary[6]),
        has_cat=bool(summary[7]),
        has_oblique=bool(summary[8]),
        is_linear=bool(summary[9]),
        average_output=bool(summary[10]),
        num_tree_per_iteration=int(summary[11]),
        leaf_value_dim=int(summary[12]),
        is_binary=bool(summary[13]),
        num_trees_le_32=int(summary[14]),
        num_trees_33_64=int(summary[15]),
        num_trees_gt_64=int(summary[16]),
        total_splits=int(summary[17]),
        unique_thresholds=int(summary[18]),
        num_class=int(summary[19]),
        per_tree_leaves=per_tree[:num_trees].copy(),
    )


def _read_plan_json(handle: ctypes.c_void_p) -> Dict[str, Any]:
    out_len = ctypes.c_int64(0)
    out_buf = ctypes.c_void_p()
    _safe_call(_LIB.FLC_AutoGetPlanJsonOwned(handle, ctypes.byref(out_len), ctypes.byref(out_buf)))
    try:
        raw = ctypes.string_at(out_buf.value, out_len.value) if out_buf.value is not None else b"{}"
    finally:
        if out_buf.value is not None:
            _LIB.FLC_FreeOwnedBuffer(out_buf)
    return dict(json.loads(raw.decode("utf-8")))


def _extract_cuda_array(data: Any) -> Optional[Tuple[int, int, int, bool]]:
    """Return ``(dev_ptr, nrow, ncol, is_f64)`` for contiguous 2-D CUDA arrays, else None."""
    cai = getattr(data, "__cuda_array_interface__", None)
    if not isinstance(cai, dict):
        return None
    shape = cai.get("shape")
    if not isinstance(shape, tuple) or len(shape) != 2:
        return None
    strides = cai.get("strides")
    typestr = str(cai.get("typestr", ""))
    if typestr.endswith("f4"):
        itemsize, is_f64 = 4, False
    elif typestr.endswith("f8"):
        itemsize, is_f64 = 8, True
    else:
        return None
    nrow, ncol = int(shape[0]), int(shape[1])
    if strides is not None and strides != (ncol * itemsize, itemsize):
        return None
    ptr = int(cai["data"][0])
    return ptr, nrow, ncol, is_f64


class AutoCompressedModel(CompressedModel):
    """Thin Python handle wrapping C++ ``Falcata::Compressor::AutoCompressorModel``."""

    def __init__(
        self,
        handle: ctypes.c_void_p,
        *,
        plan: Optional[Dict[str, Any]] = None,
        pre_transform: Optional[Callable[[Any], Any]] = None,
        pandas_categorical: Optional[List[List[Any]]] = None,
    ) -> None:
        self._handle: Optional[ctypes.c_void_p] = handle
        self.plan: Dict[str, Any] = plan if plan is not None else _read_plan_json(handle)
        self._num_output_per_row: int = int(self.plan.get("num_output_per_row", 1))
        self.last_device_: str = "cpu"
        stats = CompressorStats(
            method=str(self.plan.get("mode", "optimal")),
            compress_time_s=float(self.plan.get("compress_time_s", 0.0)),
            original_num_trees=int(self.plan.get("original_num_trees", 0)),
            original_num_nodes=int(self.plan.get("original_num_nodes", 0)),
            original_num_leaves=int(self.plan.get("original_num_leaves", 0)),
            original_size_bytes=int(self.plan.get("original_size_bytes", 0)),
            compressed_size_bytes=int(self.plan.get("compressed_size_bytes", 0)),
            extra={"plan": self.plan},
        )
        super().__init__(
            method=stats.method,
            stats=stats,
            pre_transform=pre_transform,
            pandas_categorical=pandas_categorical,
        )

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle is not None and handle.value:
            try:
                _LIB.FLC_AutoFree(handle)
            except Exception:
                pass
            self._handle = None

    @property
    def cpu_method(self) -> str:
        """Return the C++-selected CPU backend name."""
        return str(self.plan["cpu_method"])

    @property
    def gpu_method(self) -> str:
        """Return the C++-selected GPU backend name (or ``'none'``)."""
        return str(self.plan["gpu_method"])

    @property
    def crossover_rows(self) -> Optional[int]:
        """Return the C++-computed CPU↔CUDA batch-size crossover in rows."""
        val = self.plan.get("crossover_rows")
        return int(val) if val is not None else None

    def predict(
        self,
        data: Any,
        *,
        raw_score: bool = False,
        num_threads: Optional[int] = None,
        device: Optional[str] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Dispatch inference directly to C++ ``FLC_AutoPredictFloat32/Float64``."""
        if self._handle is None or not self._handle.value:
            raise FalcataError("AutoCompressedModel has been freed.")
        x = self._prepare_input(data)
        if device is None:
            dev_override = -1
        else:
            key = device.strip().lower()
            if key not in _DEVICE_MAP:
                raise ValueError(f"device must be 'auto', 'cpu', or 'cuda', got {device!r}")
            dev_override = _DEVICE_MAP[key]

        n_threads = 0 if num_threads is None else int(num_threads)
        used_dev = ctypes.c_int(0)
        out_len = ctypes.c_int64(0)

        cuda_info = _extract_cuda_array(x)
        if cuda_info is not None:
            ptr, nrow, ncol, is_f64 = cuda_info
            out = np.empty(nrow * self._num_output_per_row, dtype=np.float64)
            if is_f64:
                _safe_call(
                    _LIB.FLC_AutoPredictFloat64(
                        self._handle,
                        ctypes.c_void_p(ptr),
                        ctypes.c_int64(nrow),
                        ctypes.c_int32(ncol),
                        ctypes.c_int(1 if raw_score else 0),
                        ctypes.c_int(n_threads),
                        ctypes.c_int(dev_override),
                        ctypes.c_int(1),
                        ctypes.byref(used_dev),
                        ctypes.byref(out_len),
                        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    )
                )
            else:
                _safe_call(
                    _LIB.FLC_AutoPredictFloat32(
                        self._handle,
                        ctypes.c_void_p(ptr),
                        ctypes.c_int64(nrow),
                        ctypes.c_int32(ncol),
                        ctypes.c_int(1 if raw_score else 0),
                        ctypes.c_int(n_threads),
                        ctypes.c_int(dev_override),
                        ctypes.c_int(1),
                        ctypes.byref(used_dev),
                        ctypes.byref(out_len),
                        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    )
                )
        else:
            arr = _to_dense_host_matrix(
                x,
                pandas_categorical=self._pandas_categorical,
                dtype_policy="f32_or_f64",
            )
            nrow, ncol = int(arr.shape[0]), int(arr.shape[1])
            out = np.empty(nrow * self._num_output_per_row, dtype=np.float64)
            if arr.dtype == np.float64:
                _safe_call(
                    _LIB.FLC_AutoPredictFloat64(
                        self._handle,
                        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        ctypes.c_int64(nrow),
                        ctypes.c_int32(ncol),
                        ctypes.c_int(1 if raw_score else 0),
                        ctypes.c_int(n_threads),
                        ctypes.c_int(dev_override),
                        ctypes.c_int(0),
                        ctypes.byref(used_dev),
                        ctypes.byref(out_len),
                        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    )
                )
            else:
                _safe_call(
                    _LIB.FLC_AutoPredictFloat32(
                        self._handle,
                        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        ctypes.c_int64(nrow),
                        ctypes.c_int32(ncol),
                        ctypes.c_int(1 if raw_score else 0),
                        ctypes.c_int(n_threads),
                        ctypes.c_int(dev_override),
                        ctypes.c_int(0),
                        ctypes.byref(used_dev),
                        ctypes.byref(out_len),
                        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    )
                )

        self.last_device_ = "cuda" if used_dev.value != 0 else "cpu"
        if self._num_output_per_row > 1:
            return out.reshape(nrow, self._num_output_per_row)
        return out

    def to_booster(self) -> Booster:
        """Clone and return the equivalent Falcata Booster from C++."""
        if self._handle is None or not self._handle.value:
            raise FalcataError("AutoCompressedModel has been freed.")
        out_bst = ctypes.c_void_p()
        _safe_call(_LIB.FLC_AutoGetBooster(self._handle, ctypes.byref(out_bst)))
        bst = Booster._from_handle(out_bst)
        if self._pandas_categorical:
            bst.pandas_categorical = deepcopy(self._pandas_categorical)
        return bst

    def to_bytes(self) -> bytes:
        """Serialize via C++ ``FLC_AutoSerializeOwned`` (Painsky & Rosset + plan header)."""
        if self._handle is None or not self._handle.value:
            raise FalcataError("AutoCompressedModel has been freed.")
        out_len = ctypes.c_int64(0)
        out_buf = ctypes.c_void_p()
        _safe_call(_LIB.FLC_AutoSerializeOwned(self._handle, ctypes.byref(out_len), ctypes.byref(out_buf)))
        try:
            payload = ctypes.string_at(out_buf.value, out_len.value) if out_buf.value is not None else b""
        finally:
            if out_buf.value is not None:
                _LIB.FLC_FreeOwnedBuffer(out_buf)
        return _pack_pandas_categorical_footer(payload, self._pandas_categorical)

    def save(self, path: Union[str, Path]) -> None:
        """Serialize via C++ ``FLC_AutoSerializeOwned`` (Painsky & Rosset + plan header)."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(self.to_bytes())

    @classmethod
    def from_bytes(
        cls,
        payload: bytes,
        *,
        eager_gpu: bool = False,
    ) -> "AutoCompressedModel":
        """Deserialize via C++ ``FLC_AutoDeserialize`` and rebuild runtime engines in C++."""
        raw, pd_cat = _unpack_pandas_categorical_footer(payload)
        out_handle = ctypes.c_void_p()
        _safe_call(
            _LIB.FLC_AutoDeserialize(
                raw,
                ctypes.c_int64(len(raw)),
                ctypes.c_int(1 if eager_gpu else 0),
                ctypes.byref(out_handle),
            )
        )
        return cls(out_handle, pandas_categorical=pd_cat)

    @classmethod
    def load(
        cls,
        path: Union[str, Path],
        *,
        eager_gpu: bool = False,
    ) -> "AutoCompressedModel":
        """Deserialize via C++ ``FLC_AutoDeserialize`` and rebuild runtime engines in C++."""
        return cls.from_bytes(Path(path).read_bytes(), eager_gpu=eager_gpu)

    def __getstate__(self) -> Dict[str, Any]:
        return {"payload": self.to_bytes(), "pre_transform": self._pre_transform}

    def __setstate__(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, dict):
            raise TypeError(f"Expected dict state for {type(self).__name__}, got {type(state).__name__}")
        payload = state["payload"]
        pre_transform = state.get("pre_transform")
        if not isinstance(payload, (bytes, bytearray)):
            raise TypeError(f"Expected bytes payload for {type(self).__name__}, got {type(payload).__name__}")
        restored = type(self).from_bytes(bytes(payload))
        handle = restored._handle
        restored._handle = None
        old_handle = getattr(self, "_handle", None)
        self._handle = None
        if (
            old_handle is not None
            and old_handle.value
            and old_handle.value != (handle.value if handle is not None else None)
        ):
            try:
                _LIB.FLC_AutoFree(old_handle)
            except Exception:
                pass
        restored_dict = restored.__dict__.copy()
        restored_dict["_handle"] = handle
        self.__dict__.update(restored_dict)
        self._pre_transform = pre_transform


def _compress_auto_impl(
    booster: Booster,
    *,
    mode: str,
    goal: str = "speed",
    device: str = "auto",
    sign_only: bool = False,
    target_threads: Optional[int] = None,
    allow_aot: Optional[bool] = None,
    hybrid_leaf_cutoff: int = 64,
    gpu_backend: str = "auto",
    eager_gpu: bool = False,
    time_budget_s: float = 2.0,
    parity_atol: float = 1e-4,
    X_sample: Optional[Any] = None,
) -> AutoCompressedModel:
    mode_key = mode.strip().lower()
    goal_key = goal.strip().lower()
    dev_key = device.strip().lower()
    gpu_key = gpu_backend.strip().lower()
    if mode_key not in _MODE_MAP:
        raise ValueError(f"Unknown auto compression mode {mode!r}")
    if goal_key not in _GOAL_MAP:
        raise ValueError(f"goal must be 'speed', 'size', or 'interpretability', got {goal!r}")
    if dev_key not in _DEVICE_MAP:
        raise ValueError(f"device must be 'auto', 'cpu', or 'cuda', got {device!r}")
    if gpu_key not in _GPU_BACKEND_MAP:
        raise ValueError(f"gpu_backend must be 'auto', 'compiler-fil', 'native-cuda', or 'none', got {gpu_backend!r}")

    cal_arr: Optional[np.ndarray] = None
    cal_ptr: Any = None
    cal_rows = 0
    cal_cols = 0
    if X_sample is not None:
        arr = _to_dense_host_matrix(
            X_sample,
            pandas_categorical=getattr(booster, "pandas_categorical", None),
            dtype_policy="f32",
        )
        cal_arr = np.ascontiguousarray(arr[:16384], dtype=np.float32)
        cal_ptr = cal_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        cal_rows = int(cal_arr.shape[0])
        cal_cols = int(cal_arr.shape[1])

    aot_flag = -1 if allow_aot is None else (1 if allow_aot else 0)
    out_handle = ctypes.c_void_p()
    out_time = ctypes.c_double(0.0)
    _safe_call(
        _LIB.FLC_CompressAuto(
            booster._handle,
            ctypes.c_int(_MODE_MAP[mode_key]),
            ctypes.c_int(_GOAL_MAP[goal_key]),
            ctypes.c_int(_DEVICE_MAP[dev_key]),
            ctypes.c_int(1 if sign_only else 0),
            ctypes.c_int(0 if target_threads is None else int(target_threads)),
            ctypes.c_int(aot_flag),
            ctypes.c_int(int(hybrid_leaf_cutoff)),
            ctypes.c_int(_GPU_BACKEND_MAP[gpu_key]),
            ctypes.c_int(1 if eager_gpu else 0),
            ctypes.c_double(float(time_budget_s)),
            ctypes.c_double(float(parity_atol)),
            cal_ptr,
            ctypes.c_int64(cal_rows),
            ctypes.c_int32(cal_cols),
            ctypes.byref(out_handle),
            ctypes.byref(out_time),
        )
    )
    del cal_arr
    return AutoCompressedModel(out_handle, pandas_categorical=getattr(booster, "pandas_categorical", None))


def compress_optimal(
    booster: Booster,
    *,
    goal: str = "speed",
    device: str = "auto",
    sign_only: bool = False,
    target_threads: Optional[int] = None,
    allow_aot: bool = False,
    hybrid_leaf_cutoff: int = 64,
    gpu_backend: str = "auto",
    eager_gpu: bool = False,
) -> AutoCompressedModel:
    """Zero-cost (< 1 ms) analytical CPU/GPU compression planner implemented in C++."""
    return _compress_auto_impl(
        booster,
        mode="optimal",
        goal=goal,
        device=device,
        sign_only=sign_only,
        target_threads=target_threads,
        allow_aot=allow_aot,
        hybrid_leaf_cutoff=hybrid_leaf_cutoff,
        gpu_backend=gpu_backend,
        eager_gpu=eager_gpu,
    )


def compress_dynamic(
    booster: Booster,
    *,
    X_sample: Optional[Any] = None,
    goal: str = "speed",
    device: str = "auto",
    sign_only: bool = False,
    target_threads: Optional[int] = None,
    allow_aot: Optional[bool] = None,
    time_budget_s: float = 2.0,
    hybrid_leaf_cutoff: int = 64,
    gpu_backend: str = "auto",
    parity_atol: float = 1e-4,
) -> AutoCompressedModel:
    """Empirical C++ micro-tuner and self-calibrated CPU↔CUDA router."""
    return _compress_auto_impl(
        booster,
        mode="dynamic",
        goal=goal,
        device=device,
        sign_only=sign_only,
        target_threads=target_threads,
        allow_aot=allow_aot,
        hybrid_leaf_cutoff=hybrid_leaf_cutoff,
        gpu_backend=gpu_backend,
        time_budget_s=time_budget_s,
        parity_atol=parity_atol,
        X_sample=X_sample,
    )


def compress_hybrid(
    booster: Booster,
    *,
    leaf_cutoff: int = 64,
    device: str = "cpu",
    gpu_backend: str = "auto",
) -> AutoCompressedModel:
    """Per-tree C++ hybrid CPU partitioner (QuickScorer shallow + FlatForestF32 deep)."""
    return _compress_auto_impl(
        booster,
        mode="hybrid",
        goal="speed",
        device=device,
        hybrid_leaf_cutoff=leaf_cutoff,
        gpu_backend=gpu_backend,
    )


register_compressor(["optimal"], compress_optimal)
register_compressor(["dynamic", "auto"], compress_dynamic)
register_compressor(["hybrid"], compress_hybrid)
