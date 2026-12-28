# coding: utf-8
"""Coherent three-class probabilities from the independent heads of a signed hurdle model."""

import ctypes
from typing import Any, List, NamedTuple, Tuple

import numpy as np

from .basic import _C_API_DTYPE_FLOAT32, _C_API_DTYPE_FLOAT64, _LIB, _safe_call
from .oblique import _allocate_cuda_output, _cuda_stream_and_device, _is_cuda_array, _is_cupy_array, _is_torch_tensor

__all__ = ["HurdleReconciliation", "reconcile_hurdle"]

_POLICIES = {"report": 0, "mean_preserving": 1, "proportional": 2}
_DTYPE_CODES = {np.dtype(np.float32): _C_API_DTYPE_FLOAT32, np.dtype(np.float64): _C_API_DTYPE_FLOAT64}


class HurdleReconciliation(NamedTuple):
    """Result of :func:`reconcile_hurdle`; the arrays are on the device when the inputs were."""

    masses: Any
    """``(n_rows, 3)`` probabilities of a negative, zero and positive target."""
    cond_means: Any
    """``(n_rows, 2)`` pooled magnitudes given a negative and given a positive target (0 where that sign has no mass)."""
    signed_mean: Any
    """``(n_rows,)`` signed means; only ``policy="proportional"`` changes them."""
    excess_count: int
    """Number of rows whose pooled sign probabilities summed to more than one, before any correction."""
    max_excess: float
    """Largest ``p_pos + p_neg - 1`` over the rows (0 if none is positive), before any correction."""


def _host_heads(heads: List[Any]) -> List[np.ndarray]:
    if any(np.ma.is_masked(h) for h in heads):
        raise ValueError("masked values are missing predictions and cannot be pooled")
    arrays = [np.asarray(h) for h in heads]
    if any(np.iscomplexobj(a) for a in arrays):
        raise TypeError("probabilities and magnitudes must be real numbers")
    dtype = np.float32 if all(a.dtype == np.float32 for a in arrays) else np.float64
    return [np.require(a, dtype=dtype, requirements=["C", "A"]) for a in arrays]


def _device_heads(heads: List[Any]) -> List[Any]:
    """Return C-contiguous device arrays of one floating-point dtype, converting on the device where needed."""
    # One library means one current stream, on which the conversions below and the native call run in order.
    if not (all(_is_cupy_array(h) for h in heads) or all(_is_torch_tensor(h) for h in heads)):
        raise TypeError("device inputs must be four CuPy arrays or four PyTorch CUDA tensors")
    dtypes = {np.dtype(h.__cuda_array_interface__["typestr"]) for h in heads}
    if any(d.kind == "c" for d in dtypes):
        raise TypeError("probabilities and magnitudes must be real numbers")
    dtype = np.dtype(np.float32) if dtypes == {np.dtype(np.float32)} else np.dtype(np.float64)
    out = []
    for h in heads:
        if _is_torch_tensor(h):
            import torch  # noqa: PLC0415

            out.append(h.to(torch.float32 if dtype == np.float32 else torch.float64).resolve_neg().contiguous())
        else:
            import cupy  # noqa: PLC0415

            with h.device:  # the input's device, not the current one
                out.append(cupy.ascontiguousarray(h, dtype=dtype))
    return out


def reconcile_hurdle(
    p_pos: Any,
    p_neg: Any,
    mag_pos: Any,
    mag_neg: Any,
    *,
    policy: str = "report",
    num_threads: int = 0,
    device: str = "cpu",
) -> HurdleReconciliation:
    """Pool the heads of a signed hurdle model over seeds and make the sign probabilities coherent.

    Binary models for ``P(y > 0)`` and ``P(y < 0)`` that are trained independently can sum to more than one, which
    implies a negative ``P(y = 0)``. The probabilities and the probability-weighted magnitudes are averaged over the
    seeds, the conditional magnitudes ``a`` and ``b`` are derived from those averages, and ``policy`` is applied once
    to each pooled row. The inputs are not modified. See ``FLC_HurdleReconcile`` in the C API.

    Parameters
    ----------
    p_pos, p_neg : array-like of shape (n_rows,) or (n_rows, n_seeds)
        Probabilities of a positive and of a negative target.
    mag_pos, mag_neg : array-like of the same shape
        Conditional means of ``y`` given ``y > 0`` and of ``-y`` given ``y < 0``, both non-negative.
    policy : {"report", "mean_preserving", "proportional"}, optional (default="report")
        What to do with rows whose excess ``e = p_pos + p_neg - 1`` is positive. Other rows are never changed.

        - ``"report"``: nothing; the zero mass of such a row is negative.
        - ``"mean_preserving"``: subtract ``e*b/(a+b)`` from ``p_pos`` and ``e*a/(a+b)`` from ``p_neg``, which keeps
          the signed mean ``p_pos*a - p_neg*b``. The event probabilities and unsigned moments can change.
        - ``"proportional"``: divide both by their sum, which changes the signed mean.
    num_threads : int, optional (default=0)
        CPU threads, 0 for the default. Not used for CUDA or Metal execution.
    device : {"cpu", "metal", "auto"}, optional (default="cpu")
        Backend for host arrays: ``"cpu"`` (default), ``"metal"`` (Apple Silicon GPU, 0-ULP bit-exact),
        or ``"auto"``. Must not be ``"metal"`` when inputs are CUDA device arrays.

    Returns
    -------
    result : HurdleReconciliation

    Notes
    -----
    Host inputs run on CPU by default or on Apple Silicon Metal when ``device="metal"``. When the four inputs are CuPy
    arrays, or PyTorch CUDA tensors, the work runs on their GPU and the row outputs stay there. Values that are not
    finite, probabilities outside [0, 1] and negative magnitudes raise ``FalcataError`` before anything is reconciled.
    """
    if policy not in _POLICIES:
        raise ValueError(f"policy must be one of {sorted(_POLICIES)}, got {policy!r}")
    dev_str = str(device).strip().lower()
    if dev_str not in ("cpu", "metal", "auto"):
        raise ValueError(f"device must be 'cpu', 'metal', or 'auto', got {device!r}")
    heads = [p_pos, p_neg, mag_pos, mag_neg]
    on_device = [_is_cuda_array(h) for h in heads]
    if any(on_device) and not all(on_device):
        raise TypeError("p_pos, p_neg, mag_pos and mag_neg must all be host arrays or all be CUDA arrays")
    is_device = on_device[0]
    if is_device and dev_str == "metal":
        raise ValueError("device='metal' cannot be used with CUDA device arrays")
    if is_device:
        device_mode = 1
    elif dev_str == "metal":
        device_mode = 2
    else:
        # "cpu" or "auto" on host arrays: hardware-FP64 multi-core CPU is faster for host memory
        device_mode = 0
    arrays: List[Any] = _device_heads(heads) if is_device else _host_heads(heads)
    shape = tuple(arrays[0].shape)
    if any(tuple(a.shape) != shape for a in arrays):
        raise ValueError(f"the four inputs must have the same shape, got {[tuple(a.shape) for a in arrays]}")
    if len(shape) not in (1, 2):
        raise ValueError(f"inputs must have shape (n_rows,) or (n_rows, n_seeds), got {shape}")
    n_rows, n_seeds = shape[0], shape[1] if len(shape) == 2 else 1

    out_shapes: Tuple[Any, ...] = ((n_rows, 3), (n_rows, 2), (n_rows,))
    outputs: Tuple[Any, ...]
    out_ptrs: Tuple[int, ...]
    if is_device:
        device_id, stream = _cuda_stream_and_device(arrays[0])
        outputs, out_ptrs = zip(
            *(_allocate_cuda_output(arrays[0], s, np.dtype(np.float64)) for s in out_shapes), strict=True
        )
        cais = [a.__cuda_array_interface__ for a in arrays]
        in_ptrs = [int(c["data"][0]) for c in cais]
        dtype = np.dtype(cais[0]["typestr"])
    else:
        device_id, stream = -1, 0
        outputs = tuple(np.empty(s, dtype=np.float64) for s in out_shapes)
        out_ptrs = tuple(o.ctypes.data for o in outputs)
        in_ptrs = [a.ctypes.data for a in arrays]
        dtype = arrays[0].dtype

    count = ctypes.c_int64(0)
    max_excess = ctypes.c_double(0.0)
    _safe_call(
        _LIB.FLC_HurdleReconcileEx(
            *(ctypes.c_void_p(p) for p in in_ptrs),
            ctypes.c_int(_DTYPE_CODES[dtype]),
            ctypes.c_int64(n_rows),
            ctypes.c_int32(n_seeds),
            ctypes.c_int64(n_seeds),
            ctypes.c_int64(1),
            ctypes.c_int(_POLICIES[policy]),
            ctypes.c_int(device_mode),
            ctypes.c_int(device_id),
            ctypes.c_void_p(stream),
            ctypes.c_int(num_threads),
            *(ctypes.c_void_p(p) for p in out_ptrs),
            ctypes.byref(count),
            ctypes.byref(max_excess),
        )
    )
    masses, cond_means, signed_mean = outputs
    return HurdleReconciliation(masses, cond_means, signed_mean, count.value, max_excess.value)
