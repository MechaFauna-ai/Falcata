# coding: utf-8
"""Native Model Compilers: Treelite-C, LLVM IR (lleaves), Tensor/GEMM (Hummingbird), and GPU FIL."""

import ctypes
import os
import shutil
import struct
import subprocess
import tempfile
import time
from pathlib import Path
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


def _apply_scalar_output_transform(out: np.ndarray, kind: int, param: float) -> np.ndarray:
    """Apply Falcata ObjectiveFunction::OutputTransformKind to a 1-D raw-score array."""
    if kind == 1:  # kSigmoid
        z = np.clip(-param * out, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(z))
    if kind == 3:  # kExp
        return np.exp(out)
    if kind == 4:  # kRegSqrt
        return np.copysign(out * out, out)
    if kind == 5:  # kSoftplus
        return np.maximum(out, 0.0) + np.log1p(np.exp(-np.abs(out)))
    return out


def _find_compiler(preferred: Tuple[str, ...]) -> str:
    for cand in preferred:
        found = shutil.which(cand)
        if found:
            return found
    raise FalcataError(f"None of {preferred} found on PATH; cannot compile native model.")


class CompiledCModel(CompressedModel):
    """Treelite/TL2cgen-style native C codegen model compiled to a shared library."""

    def __init__(
        self,
        so_path: Path,
        tmpdir: tempfile.TemporaryDirectory[str],
        stats: CompressorStats,
        *,
        num_features: int = 0,
        pre_transform: Optional[Callable[[Any], Any]] = None,
        pandas_categorical: Optional[List[List[Any]]] = None,
    ) -> None:
        super().__init__(
            method="compiler-c",
            stats=stats,
            pre_transform=pre_transform,
            pandas_categorical=pandas_categorical,
        )
        self._tmpdir = tmpdir
        self._so_path = so_path
        self._num_features = int(num_features)
        self._lib = ctypes.CDLL(str(so_path))
        self._fn = self._lib.predict_batch_f32
        self._fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
        ]
        self._fn.restype = None

    def predict(
        self,
        data: Any,
        *,
        raw_score: bool = False,
        num_threads: Optional[int] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Predict using the GCC/Clang-compiled native tree shared library."""
        X = _to_dense_host_matrix(
            self._prepare_input(data),
            pandas_categorical=self._pandas_categorical,
            dtype_policy="f32",
        )
        n_rows, n_cols = X.shape
        if n_cols < self._num_features:
            raise FalcataError(
                f"CompiledCModel predict: input has {n_cols} columns, expected at least {self._num_features}."
            )
        out = np.empty(n_rows, dtype=np.float64)
        nthreads = (os.cpu_count() or 1) if num_threads is None else int(num_threads)
        self._fn(
            X.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int64(n_rows),
            ctypes.c_int(n_cols),
            ctypes.c_int(1 if raw_score else 0),
            ctypes.c_int(nthreads),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return out


class CompiledLlvmModel(CompressedModel):
    """lleaves-style direct LLVM IR (.ll) compiled to native code via Clang/LLVM."""

    def __init__(
        self,
        so_path: Path,
        tmpdir: tempfile.TemporaryDirectory[str],
        stats: CompressorStats,
        *,
        num_features: int = 0,
        pre_transform: Optional[Callable[[Any], Any]] = None,
        pandas_categorical: Optional[List[List[Any]]] = None,
    ) -> None:
        super().__init__(
            method="compiler-llvm",
            stats=stats,
            pre_transform=pre_transform,
            pandas_categorical=pandas_categorical,
        )
        self._tmpdir = tmpdir
        self._so_path = so_path
        self._num_features = int(num_features)
        self._lib = ctypes.CDLL(str(so_path))
        self._fn_addr = ctypes.cast(self._lib.predict_range_f32, ctypes.c_void_p)

    def predict(
        self,
        data: Any,
        *,
        raw_score: bool = False,
        num_threads: Optional[int] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Predict using the LLVM-compiled native range kernel via OpenMP dispatch."""
        X = _to_dense_host_matrix(
            self._prepare_input(data),
            pandas_categorical=self._pandas_categorical,
            dtype_policy="f32",
        )
        n_rows, n_cols = X.shape
        if n_cols < self._num_features:
            raise FalcataError(
                f"CompiledLlvmModel predict: input has {n_cols} columns, expected at least {self._num_features}."
            )
        out = np.empty(n_rows, dtype=np.float64)
        nthreads = -1 if num_threads is None else int(num_threads)
        _safe_call(
            _LIB.FLC_CompilerRunLlvmRangeParallel(
                self._fn_addr,
                X.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_int64(n_rows),
                ctypes.c_int(n_cols),
                ctypes.c_int(1 if raw_score else 0),
                ctypes.c_int(nthreads),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        )
        return out


class CompiledTensorModel(CompressedModel):
    """Hummingbird-style GEMM tensor-ops model (X[:, A] <= B -> (I @ C == D) @ E)."""

    def __init__(
        self,
        blocks: List[Dict[str, np.ndarray]],
        *,
        num_features: int,
        average_divisor: float,
        constant_bias: float,
        output_transform_kind: int,
        output_transform_param: float,
        batch_size: int,
        stats: CompressorStats,
        pre_transform: Optional[Callable[[Any], Any]] = None,
        pandas_categorical: Optional[List[List[Any]]] = None,
    ) -> None:
        super().__init__(
            method="compiler-tensor",
            stats=stats,
            pre_transform=pre_transform,
            pandas_categorical=pandas_categorical,
        )
        self._blocks = blocks
        self._num_features = int(num_features)
        self._average_divisor = average_divisor
        self._constant_bias = constant_bias
        self._output_transform_kind = int(output_transform_kind)
        self._output_transform_param = float(output_transform_param)
        self._batch_size = max(1, int(batch_size))

    def predict(
        self,
        data: Any,
        *,
        raw_score: bool = False,
        num_threads: Optional[int] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Evaluate the ensemble via BLAS matrix multiplications (Hummingbird GEMM)."""
        X = _to_dense_host_matrix(
            self._prepare_input(data),
            pandas_categorical=self._pandas_categorical,
            dtype_policy="f32",
        )
        n_rows, n_cols = X.shape
        if n_cols < self._num_features:
            raise FalcataError(
                f"CompiledTensorModel predict: input has {n_cols} columns, expected at least {self._num_features}."
            )
        out = np.full(n_rows, self._constant_bias, dtype=np.float64)
        bs = self._batch_size

        for start in range(0, n_rows, bs):
            end = min(n_rows, start + bs)
            Xb = X[start:end]
            acc = np.zeros(end - start, dtype=np.float64)
            for blk in self._blocks:
                vals = Xb[:, blk["feat_idx"]]
                def_left = blk["def_left"]
                base_ind = np.where(def_left, ~(vals > blk["thresholds"]), vals <= blk["thresholds"])
                if blk["has_zero_missing"]:
                    # include/Falcata/meta.h defines kZeroThreshold = 1e-35f (exact float32).
                    z_lim = np.float32(1e-35)
                    is_zero_missing = blk["zero_missing"] & (np.isnan(vals) | ((vals >= -z_lim) & (vals <= z_lim)))
                    base_ind = np.where(is_zero_missing, def_left, base_ind)
                ind = base_ind.astype(np.float32)
                # Core Hummingbird GEMM: (B, N_int) @ (N_int, N_leaf) == D_bias
                matches = (ind @ blk["c_matrix"]) >= (blk["d_bias"] - 0.5)
                acc += matches.astype(np.float64) @ blk["leaf_values"]
            out[start:end] += acc

        if not raw_score:
            if self._average_divisor > 1.0:
                out /= self._average_divisor
            out = _apply_scalar_output_transform(out, self._output_transform_kind, self._output_transform_param)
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
        self._handle: Optional[ctypes.c_void_p] = handle

    def __del__(self) -> None:
        h = getattr(self, "_handle", None)
        if h is not None:
            self._handle = None
            try:
                _LIB.FLC_FilGpuFree(h)
            except Exception:
                pass

    def predict(
        self,
        data: Any,
        *,
        raw_score: bool = False,
        num_threads: Optional[int] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Run end-to-end GPU FIL inference (H2D + CUDA kernel + D2H)."""
        if self._handle is None:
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
                self._handle,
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
        if self._handle is None:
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
                self._handle,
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


def compile_c(
    booster: Booster,
    *,
    opt_level: int = 2,
    compiler: Optional[str] = None,
) -> CompiledCModel:
    """Compile a Falcata ``Booster`` into native C code (Treelite/TL2cgen style)."""
    if booster._handle is None:
        raise FalcataError("Cannot compile an uninitialized Booster.")
    t_all = time.perf_counter()
    orig_size_bytes = len(booster.model_to_string().encode("utf-8"))

    out_len = ctypes.c_int64(0)
    out_buf = ctypes.c_void_p()
    stats_buf = (ctypes.c_int64 * 6)()
    emit_s = ctypes.c_double(0.0)
    _safe_call(
        _LIB.FLC_CompilerEmitCSourceOwned(
            booster._handle,
            ctypes.byref(out_len),
            ctypes.byref(out_buf),
            stats_buf,
            ctypes.byref(emit_s),
        )
    )
    try:
        src = ctypes.string_at(out_buf.value, out_len.value) if (out_len.value > 0 and out_buf.value) else b""
    finally:
        _LIB.FLC_FreeOwnedBuffer(out_buf)

    cc = compiler if compiler is not None else _find_compiler(("gcc", "clang", "cc"))
    tmpdir = tempfile.TemporaryDirectory(prefix="falcata_tl2cgen_")
    c_path = Path(tmpdir.name) / "model.c"
    so_path = Path(tmpdir.name) / "model.so"
    c_path.write_bytes(src)

    t_cc = time.perf_counter()
    cmd = [
        cc,
        f"-O{int(opt_level)}",
        "-march=native",
        "-fopenmp",
        "-shared",
        "-fPIC",
        str(c_path),
        "-lm",
        "-o",
        str(so_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        tmpdir.cleanup()
        raise FalcataError(f"C compilation failed ({' '.join(cmd)}):\n{res.stderr}")
    cc_s = time.perf_counter() - t_cc
    total_s = time.perf_counter() - t_all
    so_size = so_path.stat().st_size

    stats = CompressorStats(
        method="compiler-c",
        compress_time_s=total_s,
        original_num_trees=int(stats_buf[0]),
        original_num_nodes=int(stats_buf[1]),
        original_num_leaves=int(stats_buf[2]),
        original_size_bytes=orig_size_bytes,
        compressed_size_bytes=so_size,
        extra={
            "backend": "compiler-c",
            "compiler": cc,
            "opt_level": int(opt_level),
            "emit_time_s": float(emit_s.value),
            "compile_time_s": float(cc_s),
            "source_bytes": int(stats_buf[5]),
            "so_bytes": so_size,
        },
    )
    return CompiledCModel(
        so_path=so_path,
        tmpdir=tmpdir,
        stats=stats,
        num_features=int(stats_buf[4]),
        pandas_categorical=getattr(booster, "pandas_categorical", None),
    )


def compile_llvm(
    booster: Booster,
    *,
    opt_level: int = 2,
    clang_bin: Optional[str] = None,
) -> CompiledLlvmModel:
    """Compile a Falcata ``Booster`` directly via SSA LLVM IR (lleaves style)."""
    if booster._handle is None:
        raise FalcataError("Cannot compile an uninitialized Booster.")
    t_all = time.perf_counter()
    orig_size_bytes = len(booster.model_to_string().encode("utf-8"))

    out_len = ctypes.c_int64(0)
    out_buf = ctypes.c_void_p()
    stats_buf = (ctypes.c_int64 * 6)()
    emit_s = ctypes.c_double(0.0)
    _safe_call(
        _LIB.FLC_CompilerEmitLlvmIrOwned(
            booster._handle,
            ctypes.byref(out_len),
            ctypes.byref(out_buf),
            stats_buf,
            ctypes.byref(emit_s),
        )
    )
    try:
        ir = ctypes.string_at(out_buf.value, out_len.value) if (out_len.value > 0 and out_buf.value) else b""
    finally:
        _LIB.FLC_FreeOwnedBuffer(out_buf)

    clang = clang_bin if clang_bin is not None else _find_compiler(("clang",))
    tmpdir = tempfile.TemporaryDirectory(prefix="falcata_llvm_")
    ll_path = Path(tmpdir.name) / "model.ll"
    so_path = Path(tmpdir.name) / "model.so"
    ll_path.write_bytes(ir)

    t_cc = time.perf_counter()
    cmd = [
        clang,
        f"-O{int(opt_level)}",
        "-march=native",
        "-Wno-override-module",
        "-shared",
        "-fPIC",
        "-x",
        "ir",
        str(ll_path),
        "-lm",
        "-o",
        str(so_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        tmpdir.cleanup()
        raise FalcataError(f"LLVM IR compilation failed ({' '.join(cmd)}):\n{res.stderr}")
    cc_s = time.perf_counter() - t_cc
    total_s = time.perf_counter() - t_all
    so_size = so_path.stat().st_size

    stats = CompressorStats(
        method="compiler-llvm",
        compress_time_s=total_s,
        original_num_trees=int(stats_buf[0]),
        original_num_nodes=int(stats_buf[1]),
        original_num_leaves=int(stats_buf[2]),
        original_size_bytes=orig_size_bytes,
        compressed_size_bytes=so_size,
        extra={
            "backend": "compiler-llvm",
            "compiler": clang,
            "opt_level": int(opt_level),
            "emit_time_s": float(emit_s.value),
            "compile_time_s": float(cc_s),
            "ir_bytes": int(stats_buf[5]),
            "so_bytes": so_size,
        },
    )
    return CompiledLlvmModel(
        so_path=so_path,
        tmpdir=tmpdir,
        stats=stats,
        num_features=int(stats_buf[4]),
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
    t_all = time.perf_counter()
    orig_size_bytes = len(booster.model_to_string().encode("utf-8"))

    out_len = ctypes.c_int64(0)
    out_buf = ctypes.c_void_p()
    stats_buf = (ctypes.c_int64 * 6)()
    emit_s = ctypes.c_double(0.0)
    _safe_call(
        _LIB.FLC_CompilerExtractHummingbirdOwned(
            booster._handle,
            ctypes.c_int(int(max_leaves_per_block)),
            ctypes.byref(out_len),
            ctypes.byref(out_buf),
            stats_buf,
            ctypes.byref(emit_s),
        )
    )
    try:
        raw = ctypes.string_at(out_buf.value, out_len.value) if (out_len.value > 0 and out_buf.value) else b""
    finally:
        _LIB.FLC_FreeOwnedBuffer(out_buf)

    pos = 0
    nf, nb, xform_kind, avg_div, const_bias, xform_param = struct.unpack_from("<iiiddd", raw, pos)
    pos += struct.calcsize("<iiiddd")
    blocks: List[Dict[str, Any]] = []
    mem_bytes = 0
    for _ in range(nb):
        _nt, ni, nl = struct.unpack_from("<iii", raw, pos)
        pos += 12
        feat_idx = np.frombuffer(raw, dtype=np.int32, count=ni, offset=pos).copy()
        pos += ni * 4
        thresholds = np.frombuffer(raw, dtype=np.float32, count=ni, offset=pos).copy()
        pos += ni * 4
        packed_flags = np.frombuffer(raw, dtype=np.uint8, count=ni, offset=pos).copy()
        def_left = (packed_flags & 1) != 0
        zero_missing = ((packed_flags >> 1) & 3) == 1
        pos += ni
        c_matrix = np.frombuffer(raw, dtype=np.float32, count=ni * nl, offset=pos).reshape(ni, nl).copy()
        pos += ni * nl * 4
        d_bias = np.frombuffer(raw, dtype=np.float32, count=nl, offset=pos).copy()
        pos += nl * 4
        leaf_values = np.frombuffer(raw, dtype=np.float64, count=nl, offset=pos).copy()
        pos += nl * 8
        mem_bytes += feat_idx.nbytes + thresholds.nbytes + c_matrix.nbytes + d_bias.nbytes + leaf_values.nbytes
        blocks.append(
            {
                "feat_idx": feat_idx,
                "thresholds": thresholds,
                "def_left": def_left,
                "zero_missing": zero_missing,
                "has_zero_missing": bool(np.any(zero_missing)),
                "c_matrix": c_matrix,
                "d_bias": d_bias,
                "leaf_values": leaf_values,
            }
        )

    total_s = time.perf_counter() - t_all
    stats = CompressorStats(
        method="compiler-tensor",
        compress_time_s=total_s,
        original_num_trees=int(stats_buf[0]),
        original_num_nodes=int(stats_buf[1]),
        original_num_leaves=int(stats_buf[2]),
        original_size_bytes=orig_size_bytes,
        compressed_size_bytes=mem_bytes,
        extra={
            "backend": "compiler-tensor",
            "num_blocks": nb,
            "max_leaves_per_block": int(max_leaves_per_block),
            "batch_size": int(batch_size),
            "matrix_bytes": mem_bytes,
        },
    )
    return CompiledTensorModel(
        blocks=blocks,
        num_features=nf,
        average_divisor=avg_div,
        constant_bias=const_bias,
        output_transform_kind=xform_kind,
        output_transform_param=xform_param,
        batch_size=batch_size,
        stats=stats,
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
