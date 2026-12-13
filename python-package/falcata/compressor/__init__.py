# coding: utf-8
"""Lossless forest compression algorithms for Falcata."""

from .base import CompressedModel, CompressorStats, available_compressors, compress, register_compressor
from .lossless_encoding import LosslessEncodedModel, compress_lossless_encoding

__all__ = [
    "CompressedModel",
    "CompressorStats",
    "LosslessEncodedModel",
    "available_compressors",
    "compress",
    "compress_lossless_encoding",
    "register_compressor",
]
