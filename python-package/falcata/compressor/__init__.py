# coding: utf-8
"""Lossless tree-ensemble compression engines for Falcata."""

from .add import AddModel, compress_add
from .auto import (
    AutoCompressedModel,
    EnsembleProfile,
    compress_dynamic,
    compress_hybrid,
    compress_optimal,
    inspect_booster_structure,
)
from .base import CompressedModel, CompressorStats, available_compressors, compress, register_compressor
from .born_again import BornAgainModel, compress_born_again
from .compilers import (
    CompiledCModel,
    CompiledFilGpuModel,
    CompiledLlvmModel,
    CompiledTensorModel,
    compile_c,
    compile_fil,
    compile_llvm,
    compile_tensor,
)
from .lossless_encoding import LosslessEncodedModel, compress_lossless_encoding
from .quickscorer import QuickScorerModel, compress_quickscorer

__all__ = [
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
    "compile_c",
    "compile_fil",
    "compile_llvm",
    "compile_tensor",
    "compress",
    "compress_add",
    "compress_born_again",
    "compress_dynamic",
    "compress_hybrid",
    "compress_lossless_encoding",
    "compress_optimal",
    "compress_quickscorer",
    "inspect_booster_structure",
    "register_compressor",
]
