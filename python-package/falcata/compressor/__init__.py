# coding: utf-8
"""Lossless forest compression algorithms for Falcata."""

from .base import CompressedModel, CompressorStats, available_compressors, compress, register_compressor
from .compilers import (
    CompiledCModel,
    CompiledFilGpuModel,
    CompiledLlvmModel,
    CompiledTensorModel,
    compile_c,
    compile_fil,
    compile_llvm,
    compile_model,
    compile_tensor,
)

__all__ = [
    "CompiledCModel",
    "CompiledFilGpuModel",
    "CompiledLlvmModel",
    "CompiledTensorModel",
    "CompressedModel",
    "CompressorStats",
    "available_compressors",
    "compile_c",
    "compile_fil",
    "compile_llvm",
    "compile_model",
    "compile_tensor",
    "compress",
    "register_compressor",
]
