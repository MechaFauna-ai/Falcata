# coding: utf-8
"""First-class FPGA Verilog export for trained Falcata models."""

import ctypes
import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np

from .basic import _LIB, Booster, _safe_call

__all__ = ["export_fpga"]


def export_fpga(
    model: Booster,
    out_dir: Union[str, Path],
    *,
    target: str = "generic",
    clock_ns: float = 4.0,
    input: str = "float32",  # noqa: A002
    frac_bits: Union[str, int] = "auto",
    tolerance: float = 1e-6,
    reload: str = "none",
    share_comparators: bool = True,
    calibration_data: Optional[np.ndarray] = None,
    max_calib_rows: int = 256,
    num_synthetic_rows: int = 256,
    start_iteration: int = 0,
    num_iteration: Optional[int] = None,
    adder_levels_per_stage: int = 1,
    axi_stream: bool = False,
    emit_argmax: bool = False,
    seed: int = 42,
    write_test_vectors: bool = True,
) -> Dict[str, Any]:
    """Export a trained Falcata Booster to synthesisable Verilog-2001 and a bit-exact C++ reference.

    Also writes a self-checking testbench, edge-case vectors, and vendor/open synthesis scripts.

    Parameters
    ----------
    model : Booster
        Trained Falcata Booster (GBDT or Random Forest).
    out_dir : str or Path
        Destination directory for generated RTL, reference, testbench, and scripts.
    target : str, default="generic"
        Target FPGA part or family name (e.g. ``"generic"``, ``"xc7a100tcsg324-1"``,
        ``"xc7a200t"``, ``"gw2ar-18"``).
    clock_ns : float, default=4.0
        Target clock period in nanoseconds (4.0 ns = 250 MHz).
    input : {"float32", "binned"}, default="float32"
        Input encoding: raw 32-bit IEEE-754 floats (exact comparisons) or
        8-bit pre-binned indices.
    frac_bits : "auto" or int, default="auto"
        Fractional bits for fixed-point leaf accumulation. ``"auto"`` chooses
        the smallest width meeting ``tolerance``.
    tolerance : float, default=1e-6
        Maximum score quantization error bound when ``frac_bits="auto"``.
    reload : {"none", "leaves"}, default="none"
        Model reload capability (``"none"`` = constant leaves; ``"leaves"`` =
        register-reloadable leaf values over a small write bus).
    share_comparators : bool, default=True
        Share one hardware comparator per distinct ``(feature, threshold)`` pair.
        Set ``False`` for per-node comparator ablation.
    calibration_data : np.ndarray or None, optional
        Optional 2D calibration matrix whose rows are included in ``tb/vectors.hex``.
    max_calib_rows : int, default=256
        Maximum rows sampled from ``calibration_data``.
    num_synthetic_rows : int, default=256
        Number of synthetic random rows included in ``tb/vectors.hex``.
    start_iteration : int, default=0
        First boosting iteration to export.
    num_iteration : int or None, optional
        Number of boosting iterations to export (``None`` exports all remaining).
    adder_levels_per_stage : int, default=1
        Adder tree levels per pipeline register stage (1 = register every level).
    axi_stream : bool, default=False
        Also generate an AXI4-Stream wrapper ``rtl/falcata_model_axis.v``.
    emit_argmax : bool, default=False
        For multiclass models, also emit a combinational ``argmax`` output port.
    seed : int, default=42
        RNG seed for synthetic test vectors.
    write_test_vectors : bool, default=True
        Emit ``tb/`` vectors, testbench, and ``sim/Makefile``.

    Returns
    -------
    report : dict
        Parsed contents of ``report.json`` containing comparator counts,
        sharing ratio, adder count, pipeline depth, error bounds, and
        pre-synthesis resource estimates.
    """
    if not isinstance(model, Booster):
        unwrapped = getattr(model, "booster_", None)
        if not isinstance(unwrapped, Booster):
            raise TypeError(f"Expected a falcata.Booster (or fitted sklearn wrapper), got {type(model).__name__}")
        model = unwrapped

    def _require_int(name: str, val: Any) -> int:
        if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
            raise TypeError(f"FPGA export option '{name}' must be an integer, got {type(val).__name__}")
        iv = int(val)
        if iv < -(1 << 31) or iv > (1 << 31) - 1:
            raise ValueError(f"FPGA export option '{name}'={iv} is outside 32-bit signed integer range")
        return iv

    if isinstance(frac_bits, str):
        fb_val: Union[str, int] = frac_bits
    else:
        fb_val = _require_int("frac_bits", frac_bits)

    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or int(seed) < 0:
        raise ValueError("FPGA export option 'seed' must be a non-negative integer")

    options: Dict[str, Any] = {
        "target": str(target),
        "clock_ns": float(clock_ns),
        "input": str(input),
        "frac_bits": fb_val,
        "tolerance": float(tolerance),
        "reload": str(reload),
        "share_comparators": bool(share_comparators),
        "max_calib_rows": _require_int("max_calib_rows", max_calib_rows),
        "num_synthetic_rows": _require_int("num_synthetic_rows", num_synthetic_rows),
        "start_iteration": _require_int("start_iteration", start_iteration),
        "num_iteration": -1 if num_iteration is None else _require_int("num_iteration", num_iteration),
        "adder_levels_per_stage": _require_int("adder_levels_per_stage", adder_levels_per_stage),
        "emit_axi_stream": bool(axi_stream),
        "emit_argmax": bool(emit_argmax),
        "seed": int(seed),
        "write_test_vectors": bool(write_test_vectors),
    }
    options_bytes = json.dumps(options).encode("utf-8")
    out_dir_path = Path(out_dir)
    out_dir_bytes = str(out_dir_path).encode("utf-8")

    calib_ptr = ctypes.c_void_p(0)
    calib_nrow = 0
    calib_ncol = 0
    calib_arr: Optional[np.ndarray] = None
    if calibration_data is not None:
        calib_arr = np.require(calibration_data, dtype=np.float32, requirements=["C", "A"])
        if calib_arr.ndim != 2:
            raise ValueError(f"calibration_data must be 2D, got shape {calib_arr.shape}")
        if calib_arr.shape[0] > (1 << 31) - 1 or calib_arr.shape[1] > (1 << 31) - 1:
            raise ValueError(f"calibration_data dimensions {calib_arr.shape} exceed int32 range")
        expected_f = model.num_feature()
        if calib_arr.shape[0] > 0 and calib_arr.shape[1] != expected_f:
            raise ValueError(f"calibration_data has {calib_arr.shape[1]} columns, expected {expected_f} model features")
        calib_nrow, calib_ncol = int(calib_arr.shape[0]), int(calib_arr.shape[1])
        calib_ptr = ctypes.c_void_p(calib_arr.ctypes.data)

    buf_size = 65536
    out_buf = ctypes.create_string_buffer(buf_size)
    out_len = ctypes.c_int64(0)

    _safe_call(
        _LIB.FLC_BoosterExportFpga(
            model._handle,
            ctypes.c_char_p(options_bytes),
            ctypes.c_char_p(out_dir_bytes),
            calib_ptr,
            ctypes.c_int32(calib_nrow),
            ctypes.c_int32(calib_ncol),
            ctypes.c_int64(buf_size),
            ctypes.byref(out_len),
            out_buf,
        )
    )

    if out_len.value <= buf_size:
        return json.loads(out_buf.value.decode("utf-8"))
    with open(out_dir_path / "report.json", "r", encoding="utf-8") as fh:
        return json.load(fh)
