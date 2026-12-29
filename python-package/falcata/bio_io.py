# coding: utf-8
"""Zero-expansion sub-byte Dataset loaders for PLINK (.bed/.pgen) and packed bit arrays."""

import ctypes
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

from .basic import _LIB, Dataset, _param_dict_to_str, _safe_call


def _c_str(s: str) -> ctypes.c_char_p:
    return ctypes.c_char_p(s.encode("utf-8"))


def _wrap_dataset_handle(
    handle: ctypes.c_void_p,
    *,
    label: Optional[Any] = None,
    weight: Optional[Any] = None,
    params: Optional[Dict[str, Any]] = None,
) -> Dataset:
    """Wrap an already-constructed native DatasetHandle into a ``falcata.Dataset``."""
    eff_params: Dict[str, Any] = {"enable_bundle": False, "feature_pre_filter": False}
    if params:
        eff_params.update(params)
    ds = Dataset(data=None, label=label, weight=weight, params=eff_params, free_raw_data=True)
    ds._handle = handle
    if label is not None:
        ds.set_label(label)
    if weight is not None:
        ds.set_weight(weight)
    return ds


def dataset_from_packed_bits(
    packed: np.ndarray,
    *,
    n_rows: int,
    n_cols: int,
    bits_per_value: int = 1,
    row_major: bool = True,
    bitorder: str = "big",
    missing_code: int = -1,
    label: Optional[Any] = None,
    weight: Optional[Any] = None,
    params: Optional[Dict[str, Any]] = None,
) -> Dataset:
    """Create a ``falcata.Dataset`` directly from a packed 1-bit or 2-bit uint8 buffer.

    Never expands values to bytes or floats on the host. Accepts output of
    ``np.packbits(X, axis=1, bitorder='big'|'little')`` (``row_major=True``) or
    column-major ``np.packbits(X, axis=0, ...)`` (``row_major=False``).
    """
    if bits_per_value not in (1, 2):
        raise ValueError(f"bits_per_value must be 1 or 2, got {bits_per_value}.")
    if bitorder not in ("big", "little"):
        raise ValueError(f"bitorder must be 'big' or 'little', got {bitorder!r}.")
    buf = np.ascontiguousarray(packed, dtype=np.uint8)
    vals_per_byte = 8 // bits_per_value
    expected_bytes = (
        int(n_rows) * ((int(n_cols) + vals_per_byte - 1) // vals_per_byte)
        if row_major
        else int(n_cols) * ((int(n_rows) + vals_per_byte - 1) // vals_per_byte)
    )
    if buf.nbytes < expected_bytes:
        raise ValueError(f"Packed buffer too small: need at least {expected_bytes} bytes, got {buf.nbytes}.")
    param_str = _param_dict_to_str(params)
    handle = ctypes.c_void_p()
    _safe_call(
        _LIB.FLC_DatasetCreateFromPackedBits(
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int32(int(n_rows)),
            ctypes.c_int32(int(n_cols)),
            ctypes.c_int32(int(bits_per_value)),
            ctypes.c_int32(1 if row_major else 0),
            ctypes.c_int32(1 if bitorder == "big" else 0),
            ctypes.c_int32(int(missing_code)),
            _c_str(param_str),
            ctypes.byref(handle),
        )
    )
    return _wrap_dataset_handle(handle, label=label, weight=weight, params=params)


def read_plink_bed(
    prefix_or_bed: Union[str, Path],
    *,
    bim_path: Optional[Union[str, Path]] = None,
    fam_path: Optional[Union[str, Path]] = None,
    n_samples: int = 0,
    n_variants: int = 0,
    a1_dosage: bool = False,
    load_fam_label: bool = True,
    label: Optional[Any] = None,
    weight: Optional[Any] = None,
    params: Optional[Dict[str, Any]] = None,
) -> Dataset:
    """Create a ``falcata.Dataset`` directly from PLINK 1 ``.bed`` (+ ``.bim``/``.fam``).

    Reads 2-bit genotypes directly into Falcata's 2-bit (or 1-bit for biallelic 0/1) packed
    columns without ever expanding genotypes to bytes on the host.
    """
    p = Path(prefix_or_bed)
    bed = p if p.suffix == ".bed" else p.with_suffix(".bed")
    stem = bed.with_suffix("")
    if bim_path is None and stem.with_suffix(".bim").exists():
        bim_path = stem.with_suffix(".bim")
    if fam_path is None and stem.with_suffix(".fam").exists():
        fam_path = stem.with_suffix(".fam")

    param_str = _param_dict_to_str(params)
    handle = ctypes.c_void_p()
    _safe_call(
        _LIB.FLC_DatasetCreateFromPlinkBed(
            _c_str(str(bed)),
            _c_str(str(bim_path)) if bim_path is not None else None,
            _c_str(str(fam_path)) if fam_path is not None else None,
            ctypes.c_int32(int(n_samples)),
            ctypes.c_int32(int(n_variants)),
            ctypes.c_int32(1 if a1_dosage else 0),
            ctypes.c_int32(1 if (load_fam_label and label is None) else 0),
            _c_str(param_str),
            ctypes.byref(handle),
        )
    )
    return _wrap_dataset_handle(handle, label=label, weight=weight, params=params)


def read_plink_pgen(
    prefix_or_pgen: Union[str, Path],
    *,
    pvar_path: Optional[Union[str, Path]] = None,
    psam_path: Optional[Union[str, Path]] = None,
    n_samples: int = 0,
    n_variants: int = 0,
    label: Optional[Any] = None,
    weight: Optional[Any] = None,
    params: Optional[Dict[str, Any]] = None,
) -> Dataset:
    """Create a ``falcata.Dataset`` directly from PLINK 2 ``.pgen`` (+ ``.pvar``/``.psam``).

    Supports modes ``0x02``, ``0x03``, and ``0x10`` (2-bit raw, 1-bit biallelic, LD-compressed,
    and sparse difflist variants) directly into 1-bit/2-bit packed columns without byte expansion.

    .. warning::
        Valid ``.pgen`` files can load with wrong genotypes and no error; others are rejected
        (https://github.com/MechaFauna-ai/Falcata/issues/1521). Convert them with ``plink2 --make-bed``
        and use ``read_plink_bed(..., a1_dosage=True)``, which then counts ALT alleles as a ``.pgen`` file does.
    """
    p = Path(prefix_or_pgen)
    pgen = p if p.suffix == ".pgen" else p.with_suffix(".pgen")
    stem = pgen.with_suffix("")
    if pvar_path is None:
        if stem.with_suffix(".pvar").exists():
            pvar_path = stem.with_suffix(".pvar")
        elif stem.with_suffix(".bim").exists():
            pvar_path = stem.with_suffix(".bim")
    if psam_path is None:
        if stem.with_suffix(".psam").exists():
            psam_path = stem.with_suffix(".psam")
        elif stem.with_suffix(".fam").exists():
            psam_path = stem.with_suffix(".fam")

    param_str = _param_dict_to_str(params)
    handle = ctypes.c_void_p()
    _safe_call(
        _LIB.FLC_DatasetCreateFromPlinkPgen(
            _c_str(str(pgen)),
            _c_str(str(pvar_path)) if pvar_path is not None else None,
            _c_str(str(psam_path)) if psam_path is not None else None,
            ctypes.c_int32(int(n_samples)),
            ctypes.c_int32(int(n_variants)),
            _c_str(param_str),
            ctypes.byref(handle),
        )
    )
    return _wrap_dataset_handle(handle, label=label, weight=weight, params=params)


def dataset_bit_widths(dataset: Dataset) -> Tuple[np.ndarray, int]:
    """Return ``(bit_widths, host_bin_bytes)`` for a constructed ``falcata.Dataset``.

    ``bit_widths`` is a uint8 array of length ``num_total_features`` with per-feature bin
    bit widths in ``{1, 2, 4, 8, 16, 32}`` (``0`` for sparse or unused/trivial columns).
    """
    dataset.construct()
    assert dataset._handle is not None
    n_feat = ctypes.c_int32(0)
    host_bytes = ctypes.c_uint64(0)
    _safe_call(
        _LIB.FLC_DatasetGetFeatureBitWidths(
            dataset._handle,
            None,
            ctypes.c_int32(0),
            ctypes.byref(n_feat),
            ctypes.byref(host_bytes),
        )
    )
    out = np.zeros(int(n_feat.value), dtype=np.uint8)
    if n_feat.value > 0:
        _safe_call(
            _LIB.FLC_DatasetGetFeatureBitWidths(
                dataset._handle,
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                n_feat,
                ctypes.byref(n_feat),
                ctypes.byref(host_bytes),
            )
        )
    return out, int(host_bytes.value)
