# coding: utf-8
"""Native Model Compilers: Treelite-C, LLVM IR (lleaves), Tensor/GEMM (Hummingbird), and GPU FIL."""

import ctypes
import struct
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from ..basic import _LIB, Booster, FalcataError, _safe_call
from .base import CompressedModel, CompressorStats, _to_dense_host_matrix, register_compressor

__all__ = [
    "CompiledCModel",
    "CompiledLlvmModel",
    "CompiledTensorModel",
    "CompiledFilGpuModel",
    "compile_c",
    "compile_llvm",
    "compile_tensor",
    "compile_fil",
    "compile_model",
]

_NATIVE_BACKEND_C = 0
_NATIVE_BACKEND_LLVM = 1


class _SharedHandle:
    """Reference-counted owner for a raw native handle so shallow copies never double-free."""

    def __init__(self, handle: ctypes.c_void_p, free_fn: Callable[[ctypes.c_void_p], Any]) -> None:
        self.handle: Optional[ctypes.c_void_p] = handle
        self._free_fn = free_fn

    def __del__(self) -> None:
        h = getattr(self, "handle", None)
        if h is not None:
            self.handle = None
            try:
                self._free_fn(h)
            except Exception:
                pass


def _serialize_legacy_tensor_blocks(state: Dict[str, Any]) -> bytes:
    """Convert a legacy pre-v1.5 NumPy-backed ``CompiledTensorModel`` pickle dict into native binary bytes."""
    blocks = state.get("_blocks", [])
    nf = int(state.get("_num_features", 0))
    nb = len(blocks)
    xform_kind = int(state.get("_output_transform_kind", 0))
    avg_div = float(state.get("_average_divisor", 1.0))
    const_bias = float(state.get("_constant_bias", 0.0))
    xform_param = float(state.get("_output_transform_param", 1.0))
    parts: List[bytes] = [struct.pack("<iiiddd", nf, nb, xform_kind, avg_div, const_bias, xform_param)]
    for blk in blocks:
        feat_idx = np.ascontiguousarray(blk["feat_idx"], dtype=np.int32)
        thresholds = np.ascontiguousarray(blk["thresholds"], dtype=np.float32)
        def_left = np.asarray(blk["def_left"], dtype=bool)
        zero_missing = np.asarray(blk.get("zero_missing", np.zeros_like(def_left)), dtype=bool)
        packed_flags = (def_left.astype(np.uint8) | (zero_missing.astype(np.uint8) << 1)).astype(np.uint8)
        c_matrix = np.ascontiguousarray(blk["c_matrix"], dtype=np.float32)
        d_bias = np.ascontiguousarray(blk["d_bias"], dtype=np.float32)
        leaf_values = np.ascontiguousarray(blk["leaf_values"], dtype=np.float64)
        ni = int(feat_idx.size)
        nl = int(leaf_values.size)
        nt = max(1, nl - ni) if nl > 0 else 0
        parts.append(struct.pack("<iii", nt, ni, nl))
        if ni > 0:
            parts.append(feat_idx.tobytes())
            parts.append(thresholds.tobytes())
            parts.append(packed_flags.tobytes())
            parts.append(c_matrix.tobytes())
        if nl > 0:
            parts.append(d_bias.tobytes())
            parts.append(leaf_values.tobytes())
    return b"".join(parts)


class _CompiledNativeBase(CompressedModel):
    """Base thin wrapper over a C++ ``CompiledNativeHandle`` (Treelite-C or LLVM IR)."""

    def __init__(
        self,
        handle: ctypes.c_void_p,
        method: str,
        stats: CompressorStats,
        *,
        pre_transform: Optional[Callable[[Any], Any]] = None,
        pandas_categorical: Optional[List[List[Any]]] = None,
    ) -> None:
        super().__init__(
            method=method,
            stats=stats,
            pre_transform=pre_transform,
            pandas_categorical=pandas_categorical,
        )
        self._owner: Optional[_SharedHandle] = _SharedHandle(handle, _LIB.FLC_CompiledNativeFree)

    def __copy__(self) -> "_CompiledNativeBase":
        cls = type(self)
        dup = cls.__new__(cls)
        dup.__dict__.update(self.__dict__)
        return dup

    def __getstate__(self) -> Dict[str, Any]:
        raise TypeError(f"{type(self).__name__} wraps a loaded native shared library and cannot be pickled.")

    def __deepcopy__(self, memo: Dict[int, Any]) -> Any:
        raise TypeError(f"{type(self).__name__} wraps a loaded native shared library and cannot be deep-copied.")

    def predict(
        self,
        data: Any,
        *,
        raw_score: bool = False,
        num_threads: Optional[int] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Predict using the native compiled shared library via ``FLC_CompiledNativePredictFloat32``."""
        owner = getattr(self, "_owner", None)
        handle = owner.handle if owner is not None else None
        if handle is None:
            raise FalcataError(f"{type(self).__name__} handle has been freed.")
        X = _to_dense_host_matrix(
            self._prepare_input(data),
            pandas_categorical=self._pandas_categorical,
            dtype_policy="f32",
        )
        n_rows, n_cols = X.shape
        out = np.empty(n_rows, dtype=np.float64)
        nthreads = -1 if num_threads is None else int(num_threads)
        _safe_call(
            _LIB.FLC_CompiledNativePredictFloat32(
                handle,
                X.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_int64(n_rows),
                ctypes.c_int(n_cols),
                ctypes.c_int(1 if raw_score else 0),
                ctypes.c_int(nthreads),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        )
        return out


class CompiledCModel(_CompiledNativeBase):
    """Treelite/TL2cgen-style native C codegen model compiled in C++."""

    def __init__(
        self,
        handle: ctypes.c_void_p,
        stats: CompressorStats,
        *,
        pre_transform: Optional[Callable[[Any], Any]] = None,
        pandas_categorical: Optional[List[List[Any]]] = None,
    ) -> None:
        super().__init__(
            handle=handle,
            method="compiler-c",
            stats=stats,
            pre_transform=pre_transform,
            pandas_categorical=pandas_categorical,
        )


class CompiledLlvmModel(_CompiledNativeBase):
    """lleaves-style direct LLVM IR (.ll) model compiled in C++."""

    def __init__(
        self,
        handle: ctypes.c_void_p,
        stats: CompressorStats,
        *,
        pre_transform: Optional[Callable[[Any], Any]] = None,
        pandas_categorical: Optional[List[List[Any]]] = None,
    ) -> None:
        super().__init__(
            handle=handle,
            method="compiler-llvm",
            stats=stats,
            pre_transform=pre_transform,
            pandas_categorical=pandas_categorical,
        )


class CompiledTensorModel(CompressedModel):
    """Hummingbird-style GEMM tensor-ops model executed natively in C++."""

    def __init__(
        self,
        handle: ctypes.c_void_p,
        stats: CompressorStats,
        *,
        batch_size: int = 4096,
        pre_transform: Optional[Callable[[Any], Any]] = None,
        pandas_categorical: Optional[List[List[Any]]] = None,
    ) -> None:
        super().__init__(
            method="compiler-tensor",
            stats=stats,
            pre_transform=pre_transform,
            pandas_categorical=pandas_categorical,
        )
        self._batch_size = max(1, int(batch_size))
        self._owner: Optional[_SharedHandle] = _SharedHandle(handle, _LIB.FLC_TensorModelFree)

    def _serialize_native(self) -> bytes:
        owner = getattr(self, "_owner", None)
        handle = owner.handle if owner is not None else None
        if handle is None:
            raise FalcataError("CompiledTensorModel handle has been freed.")
        out_len = ctypes.c_int64(0)
        out_buf = ctypes.c_void_p()
        _safe_call(_LIB.FLC_TensorModelSerializeOwned(handle, ctypes.byref(out_len), ctypes.byref(out_buf)))
        try:
            return ctypes.string_at(out_buf.value, out_len.value) if (out_len.value > 0 and out_buf.value) else b""
        finally:
            _LIB.FLC_FreeOwnedBuffer(out_buf)

    @staticmethod
    def _deserialize_native(payload: bytes, batch_size: int) -> _SharedHandle:
        out_handle = ctypes.c_void_p()
        buf = ctypes.create_string_buffer(payload, len(payload)) if payload else None
        _safe_call(
            _LIB.FLC_TensorModelDeserialize(
                buf if buf is not None else ctypes.c_void_p(0),
                ctypes.c_int64(len(payload)),
                ctypes.c_int(max(1, int(batch_size))),
                ctypes.byref(out_handle),
            )
        )
        return _SharedHandle(out_handle, _LIB.FLC_TensorModelFree)

    def __copy__(self) -> "CompiledTensorModel":
        cls = type(self)
        dup = cls.__new__(cls)
        dup.__dict__.update(self.__dict__)
        return dup

    def __getstate__(self) -> Dict[str, Any]:
        state = {k: v for k, v in self.__dict__.items() if k != "_owner"}
        state["_native_tensor_bytes"] = self._serialize_native()
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, dict):
            raise TypeError(f"Expected dict state for {type(self).__name__}, got {type(state).__name__}")
        state_copy = dict(state)
        raw_bytes = state_copy.pop("_native_tensor_bytes", None)
        batch_size = max(1, int(state_copy.get("_batch_size", 4096)))
        if raw_bytes is None:
            # Backward-compatible load of legacy pre-v1.5 NumPy-backed CompiledTensorModel pickles.
            raw_bytes = _serialize_legacy_tensor_blocks(state_copy)
            for legacy_key in (
                "_blocks",
                "_num_features",
                "_average_divisor",
                "_constant_bias",
                "_output_transform_kind",
                "_output_transform_param",
            ):
                state_copy.pop(legacy_key, None)
        elif not isinstance(raw_bytes, (bytes, bytearray)):
            raise TypeError(
                f"Expected bytes _native_tensor_bytes for {type(self).__name__}, got {type(raw_bytes).__name__}"
            )
        owner = self._deserialize_native(bytes(raw_bytes), batch_size)
        self.__dict__.update(state_copy)
        self._batch_size = batch_size
        self._owner = owner

    def predict(
        self,
        data: Any,
        *,
        raw_score: bool = False,
        num_threads: Optional[int] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Evaluate the Hummingbird GEMM ensemble natively via ``FLC_TensorModelPredictFloat32``."""
        owner = getattr(self, "_owner", None)
        handle = owner.handle if owner is not None else None
        if handle is None:
            raise FalcataError("CompiledTensorModel handle has been freed.")
        X = _to_dense_host_matrix(
            self._prepare_input(data),
            pandas_categorical=self._pandas_categorical,
            dtype_policy="f32",
        )
        n_rows, n_cols = X.shape
        out = np.empty(n_rows, dtype=np.float64)
        nthreads = -1 if num_threads is None else int(num_threads)
        _safe_call(
            _LIB.FLC_TensorModelPredictFloat32(
                handle,
                X.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_int64(n_rows),
                ctypes.c_int(n_cols),
                ctypes.c_int(1 if raw_score else 0),
                ctypes.c_int(nthreads),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        )
        return out


class CompiledFilGpuModel(CompressedModel):
    """cuML FIL-style GPU forest inference model (BFS 16B nodes + smem row cache + warp-coop CUDA)."""

    def __init__(
        self,
        handle: ctypes.c_void_p,
        stats: CompressorStats,
        *,
        pre_transform: Optional[Callable[[Any], Any]] = None,
        pandas_categorical: Optional[List[List[Any]]] = None,
    ) -> None:
        super().__init__(
            method="compiler-fil",
            stats=stats,
            pre_transform=pre_transform,
            pandas_categorical=pandas_categorical,
        )
        self._owner: Optional[_SharedHandle] = _SharedHandle(handle, _LIB.FLC_FilGpuFree)

    def __copy__(self) -> "CompiledFilGpuModel":
        cls = type(self)
        dup = cls.__new__(cls)
        dup.__dict__.update(self.__dict__)
        return dup

    def __getstate__(self) -> Dict[str, Any]:
        raise TypeError("CompiledFilGpuModel wraps CUDA device memory and cannot be pickled.")

    def __deepcopy__(self, memo: Dict[int, Any]) -> Any:
        raise TypeError("CompiledFilGpuModel wraps CUDA device memory and cannot be deep-copied.")

    def predict(
        self,
        data: Any,
        *,
        raw_score: bool = False,
        num_threads: Optional[int] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Run end-to-end GPU FIL inference (H2D + CUDA kernel + D2H)."""
        owner = getattr(self, "_owner", None)
        handle = owner.handle if owner is not None else None
        if handle is None:
            raise FalcataError("CompiledFilGpuModel handle has been freed.")
        X = _to_dense_host_matrix(
            self._prepare_input(data),
            pandas_categorical=self._pandas_categorical,
            dtype_policy="f32",
        )
        n_rows, n_cols = X.shape
        out = np.empty(n_rows, dtype=np.float64)
        _safe_call(
            _LIB.FLC_FilGpuPredictFloat32(
                handle,
                X.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_int64(n_rows),
                ctypes.c_int(n_cols),
                ctypes.c_int(1 if raw_score else 0),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        )
        return out

    def benchmark_device_kernel_ms(
        self,
        data: Any,
        *,
        raw_score: bool = False,
        repeats: int = 30,
    ) -> Tuple[float, np.ndarray]:
        """Measure pure GPU kernel latency (ms) excluding PCIe H2D/D2H transfers."""
        owner = getattr(self, "_owner", None)
        handle = owner.handle if owner is not None else None
        if handle is None:
            raise FalcataError("CompiledFilGpuModel handle has been freed.")
        X = _to_dense_host_matrix(
            self._prepare_input(data),
            pandas_categorical=self._pandas_categorical,
            dtype_policy="f32",
        )
        n_rows, n_cols = X.shape
        out = np.empty(n_rows, dtype=np.float64)
        kernel_ms = ctypes.c_double(0.0)
        _safe_call(
            _LIB.FLC_FilGpuBenchmarkDeviceMs(
                handle,
                X.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_int64(n_rows),
                ctypes.c_int(n_cols),
                ctypes.c_int(1 if raw_score else 0),
                ctypes.c_int(int(repeats)),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(kernel_ms),
            )
        )
        return float(kernel_ms.value), out


def _compile_native(
    booster: Booster,
    *,
    backend_kind: int,
    method: str,
    opt_level: int,
    compiler_override: Optional[str],
    source_key: str,
) -> Tuple[ctypes.c_void_p, CompressorStats]:
    if booster._handle is None:
        raise FalcataError("Cannot compile an uninitialized Booster.")
    orig_size_bytes = len(booster.model_to_string().encode("utf-8"))
    out_handle = ctypes.c_void_p()
    stats_buf = (ctypes.c_int64 * 7)()
    times_buf = (ctypes.c_double * 3)()
    compiler_buf = ctypes.create_string_buffer(1024)
    compiler_arg = compiler_override.encode("utf-8") if compiler_override is not None else None
    _safe_call(
        _LIB.FLC_CompileNativeModel(
            booster._handle,
            ctypes.c_int(backend_kind),
            ctypes.c_int(int(opt_level)),
            compiler_arg,
            ctypes.byref(out_handle),
            stats_buf,
            times_buf,
            compiler_buf,
            ctypes.c_int64(len(compiler_buf)),
        )
    )
    cc_used = compiler_buf.value.decode("utf-8", errors="replace")
    stats = CompressorStats(
        method=method,
        compress_time_s=float(times_buf[2]),
        original_num_trees=int(stats_buf[0]),
        original_num_nodes=int(stats_buf[1]),
        original_num_leaves=int(stats_buf[2]),
        original_size_bytes=orig_size_bytes,
        compressed_size_bytes=int(stats_buf[6]),
        extra={
            "backend": method,
            "compiler": cc_used,
            "opt_level": int(opt_level),
            "emit_time_s": float(times_buf[0]),
            "compile_time_s": float(times_buf[1]),
            source_key: int(stats_buf[5]),
            "so_bytes": int(stats_buf[6]),
        },
    )
    return out_handle, stats


def compile_c(
    booster: Booster,
    *,
    opt_level: int = 2,
    compiler: Optional[str] = None,
) -> CompiledCModel:
    """Compile a Falcata ``Booster`` into native C code (Treelite/TL2cgen style)."""
    handle, stats = _compile_native(
        booster,
        backend_kind=_NATIVE_BACKEND_C,
        method="compiler-c",
        opt_level=opt_level,
        compiler_override=compiler,
        source_key="source_bytes",
    )
    return CompiledCModel(
        handle=handle,
        stats=stats,
        pandas_categorical=getattr(booster, "pandas_categorical", None),
    )


def compile_llvm(
    booster: Booster,
    *,
    opt_level: int = 2,
    clang_bin: Optional[str] = None,
) -> CompiledLlvmModel:
    """Compile a Falcata ``Booster`` directly via SSA LLVM IR (lleaves style)."""
    handle, stats = _compile_native(
        booster,
        backend_kind=_NATIVE_BACKEND_LLVM,
        method="compiler-llvm",
        opt_level=opt_level,
        compiler_override=clang_bin,
        source_key="ir_bytes",
    )
    return CompiledLlvmModel(
        handle=handle,
        stats=stats,
        pandas_categorical=getattr(booster, "pandas_categorical", None),
    )


def compile_tensor(
    booster: Booster,
    *,
    max_leaves_per_block: int = 1024,
    batch_size: int = 4096,
) -> CompiledTensorModel:
    """Compile a Falcata ``Booster`` into Hummingbird-style GEMM tensor operations."""
    if booster._handle is None:
        raise FalcataError("Cannot compile an uninitialized Booster.")
    eff_batch_size = max(1, int(batch_size))
    orig_size_bytes = len(booster.model_to_string().encode("utf-8"))
    out_handle = ctypes.c_void_p()
    stats_buf = (ctypes.c_int64 * 7)()
    compress_time = ctypes.c_double(0.0)
    _safe_call(
        _LIB.FLC_CompileTensorModel(
            booster._handle,
            ctypes.c_int(int(max_leaves_per_block)),
            ctypes.c_int(eff_batch_size),
            ctypes.byref(out_handle),
            stats_buf,
            ctypes.byref(compress_time),
        )
    )
    stats = CompressorStats(
        method="compiler-tensor",
        compress_time_s=float(compress_time.value),
        original_num_trees=int(stats_buf[0]),
        original_num_nodes=int(stats_buf[1]),
        original_num_leaves=int(stats_buf[2]),
        original_size_bytes=orig_size_bytes,
        compressed_size_bytes=int(stats_buf[6]),
        extra={
            "backend": "compiler-tensor",
            "num_blocks": int(stats_buf[5]),
            "max_leaves_per_block": int(max_leaves_per_block) if int(max_leaves_per_block) > 0 else 1024,
            "batch_size": eff_batch_size,
            "matrix_bytes": int(stats_buf[6]),
        },
    )
    return CompiledTensorModel(
        handle=out_handle,
        stats=stats,
        batch_size=eff_batch_size,
        pandas_categorical=getattr(booster, "pandas_categorical", None),
    )


def compile_fil(booster: Booster) -> CompiledFilGpuModel:
    """Compile a Falcata ``Booster`` into a cuML FIL-style GPU forest layout (CUDA)."""
    if booster._handle is None:
        raise FalcataError("Cannot compile an uninitialized Booster.")
    orig_size_bytes = len(booster.model_to_string().encode("utf-8"))
    out_handle = ctypes.c_void_p()
    stats_buf = (ctypes.c_int64 * 6)()
    compress_time = ctypes.c_double(0.0)
    _safe_call(
        _LIB.FLC_CompileFilGpu(
            booster._handle,
            ctypes.byref(out_handle),
            stats_buf,
            ctypes.byref(compress_time),
        )
    )
    stats = CompressorStats(
        method="compiler-fil",
        compress_time_s=float(compress_time.value),
        original_num_trees=int(stats_buf[0]),
        original_num_nodes=int(stats_buf[1]),
        original_num_leaves=int(stats_buf[2]),
        original_size_bytes=orig_size_bytes,
        compressed_size_bytes=int(stats_buf[5]),
        extra={
            "backend": "compiler-fil",
            "original_max_depth": int(stats_buf[3]),
            "num_features": int(stats_buf[4]),
            "gpu_bytes": int(stats_buf[5]),
        },
    )
    return CompiledFilGpuModel(
        handle=out_handle,
        stats=stats,
        pandas_categorical=getattr(booster, "pandas_categorical", None),
    )


def compile_model(booster: Booster, *, backend: str = "c", **kwargs: Any) -> CompressedModel:
    """Compile a Falcata ``Booster`` using the selected compiler backend (c, llvm, tensor, fil)."""
    key = backend.strip().lower().replace("_", "-")
    if key in ("c", "tl2cgen", "treelite"):
        return compile_c(booster, **kwargs)
    if key in ("llvm", "lleaves"):
        return compile_llvm(booster, **kwargs)
    if key in ("tensor", "gemm", "hummingbird"):
        return compile_tensor(booster, **kwargs)
    if key in ("fil", "cuml-fil", "gpu-fil"):
        return compile_fil(booster)
    raise ValueError(f"Unknown compiler backend {backend!r}; expected 'c', 'llvm', 'tensor', or 'fil'.")


register_compressor(["compiler", "compile"], compile_model)
register_compressor(["compiler-c", "tl2cgen", "treelite"], compile_c)
register_compressor(["compiler-llvm", "lleaves"], compile_llvm)
register_compressor(["compiler-tensor", "hummingbird"], compile_tensor)
register_compressor(["compiler-fil", "cuml-fil", "fil"], compile_fil)
