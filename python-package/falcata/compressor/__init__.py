# coding: utf-8
"""Lossless forest compression algorithms for Falcata."""

from .base import CompressedModel, CompressorStats, available_compressors, compress, register_compressor
from .quickscorer import (
    QuickScorerModel,
    compress_quickscorer,
    compress_rapidscorer,
    compress_v_quickscorer,
)

__all__ = [
    "CompressedModel",
    "CompressorStats",
    "QuickScorerModel",
    "available_compressors",
    "compress",
    "compress_quickscorer",
    "compress_rapidscorer",
    "compress_v_quickscorer",
    "register_compressor",
]
