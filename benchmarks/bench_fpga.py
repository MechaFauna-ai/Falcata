#!/usr/bin/env python3
# coding: utf-8
"""Comprehensive benchmark & feasibility evaluation for Falcata FPGA export.

Measures:
  1. Full model grid: T in {10, 100, 1000} x L in {15, 63, 255} x F in {20, 100, 500}
     + production-scale model (T=2000, L=127, F=100)
     - Export time, distinct comparators, sharing ratio, pipeline depth, error bounds
     - Compiled C++ single-core single-row CPU latency (10^6 rows, p50 / p99 / tight mean)
     - Real Yosys Xilinx 7-series post-synthesis LUT6 / FF / CARRY4 / logic depth
  2. Real open-source Place & Route (5 seeds per cell):
     - Sipeed Tang Nano 20K (Gowin GW2AR-18, 20,736 LUT4) via Yosys + nextpnr-himbaechel
     - Lattice ECP5-85K (LFE5U-85F, 83,640 LUT4) via Yosys + nextpnr-ecp5 --out-of-context
  3. All design-doc ablations (exact Yosys Xilinx 7-series post-synthesis):
     - Shared comparator bank vs per-node comparators (H2)
     - Exact float32 (32-bit) vs pre-binned (8-bit)
     - Exact 32-bit float32 vs Conifer-style 12-bit / 16-bit fixed-point comparator area (H4)
       + routing disagreement & accuracy loss on real datasets
     - Fractional bits sweep (16, 20, 24, 28, 32)
     - Constant leaves (reload="none") vs reloadable leaves (reload="leaves")
  4. End-to-end Verilator bit-exact simulation on grid samples.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python-package"))
import falcata as flc  # noqa: E402

OSS_BIN = Path(os.environ["FALCATA_OSS_CAD_BIN"]) if os.environ.get("FALCATA_OSS_CAD_BIN") else None
CPU_BENCH_BIN = Path(os.environ.get("FALCATA_FPGA_CPU_BENCH", str(REPO_ROOT / "build/bench_fpga_cpu_latency")))
WORK_DIR = Path(os.environ.get("FALCATA_FPGA_BENCH_WORK", str(REPO_ROOT / ".bench_fpga_work")))
OUT_JSON = REPO_ROOT / "docs/2026-12-20_fpga-export-benchmark-results.json"

# Device capacities (LUT6 for AMD/Xilinx, LUT4 for Gowin/Lattice)
CHIPS = {
    "tang_nano_20k": {"lut_type": "LUT4", "luts": 20736, "ffs": 15552},
    "ecp5_85k": {"lut_type": "LUT4", "luts": 83640, "ffs": 83640},
    "artix7_100t": {"lut_type": "LUT6", "luts": 63400, "ffs": 126800},
    "artix7_200t": {"lut_type": "LUT6", "luts": 134600, "ffs": 269200},
    "alveo_u55c": {"lut_type": "LUT6", "luts": 1304000, "ffs": 2608000},
}


def eda_env() -> Dict[str, str]:
    env = os.environ.copy()
    if OSS_BIN is not None and OSS_BIN.is_dir():
        env["PATH"] = f"{OSS_BIN}:{env.get('PATH', '')}"
    return env


def make_tabular_dataset(n: int, f: int, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, f)).astype(np.float32)
    # Mix realistic nonlinear interactions across the first min(f, 30) informative features + noise features
    k = min(f, 30)
    w = rng.uniform(-1.0, 1.0, size=k).astype(np.float32)
    y = X[:, :k] @ w
    for i in range(0, min(k - 1, 16), 2):
        y += 0.6 * np.sin(X[:, i]) * X[:, i + 1]
    y += 0.3 * (X[:, 0] ** 2 - X[:, 1] ** 2)
    y += 0.25 * rng.standard_normal(n).astype(np.float32)
    return X, y.astype(np.float32)


def parse_yosys_xilinx_stat(stat_text: str) -> Dict[str, int]:
    # Extract the final top-level design block (after "=== design hierarchy ===").
    idx = stat_text.rfind("=== design hierarchy ===")
    block = stat_text[idx:] if idx >= 0 else stat_text
    cells: Dict[str, int] = {}
    for m in re.finditer(r"^\s+(\d+)\s+([A-Z0-9_]+)\s*$", block, re.MULTILINE):
        cells[m.group(2)] = int(m.group(1))
    total_luts = sum(cells.get(k, 0) for k in ["LUT1", "LUT2", "LUT3", "LUT4", "LUT5", "LUT6"])
    total_ffs = sum(cells.get(k, 0) for k in ["FDRE", "FDSE", "FDCE", "FDPE", "LDCE"])
    return {
        "lut_total": total_luts,
        "lut1": cells.get("LUT1", 0),
        "lut2": cells.get("LUT2", 0),
        "lut3": cells.get("LUT3", 0),
        "lut4": cells.get("LUT4", 0),
        "lut5": cells.get("LUT5", 0),
        "lut6": cells.get("LUT6", 0),
        "carry4": cells.get("CARRY4", 0),
        "muxf7": cells.get("MUXF7", 0),
        "muxf8": cells.get("MUXF8", 0),
        "ff_total": total_ffs,
        "srl16e": cells.get("SRL16E", 0),
        "dsp": cells.get("DSP48E1", 0),
        "bram": cells.get("RAMB18E1", 0) + cells.get("RAMB36E1", 0),
    }


def parse_ltp_depth(ltp_text: str) -> int:
    m = re.search(r"Longest topological path in .* \(length=(\d+)\)", ltp_text)
    if m:
        return int(m.group(1))
    nums = [int(x) for x in re.findall(r"^\s+(\d+):", ltp_text, re.MULTILINE)]
    return max(nums) if nums else 0


def run_yosys_xilinx7(
    export_dir: Path,
    top: str = "falcata_model",
    rtl_glob: Optional[str] = None,
    timeout_s: int = 420,
    use_cache: bool = True,
) -> Dict[str, Any]:
    rtl = rtl_glob or (
        f"{export_dir}/rtl/comparators.v {export_dir}/rtl/tree_*.v "
        f"{export_dir}/rtl/adder_tree.v {export_dir}/rtl/falcata_model.v"
    )
    stat_file = export_dir / f"syn/xc7_{top}.stat"
    ltp_file = export_dir / f"syn/xc7_{top}.ltp"
    if use_cache and stat_file.is_file() and ltp_file.is_file() and stat_file.stat().st_size > 100:
        parsed = parse_yosys_xilinx_stat(stat_file.read_text())
        parsed["ltp_levels"] = parse_ltp_depth(ltp_file.read_text())
        parsed["synth_time_s"] = 0.0
        parsed["cached"] = True
        parsed["ok"] = True
        return parsed
    cmd = (
        f"yosys -q -p 'read_verilog {rtl}; "
        f"synth_xilinx -family xc7 -top {top} -noiopad; "
        f"tee -o {stat_file} stat; tee -o {ltp_file} ltp'"
    )
    t0 = time.perf_counter()
    try:
        res = subprocess.run(
            cmd, shell=True, env=eda_env(), capture_output=True, text=True, timeout=timeout_s, check=False
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"timeout after {timeout_s}s", "synth_time_s": float(timeout_s)}
    elapsed_s = time.perf_counter() - t0
    if res.returncode != 0:
        return {"ok": False, "error": res.stderr[-400:], "synth_time_s": round(elapsed_s, 3)}
    parsed = parse_yosys_xilinx_stat(stat_file.read_text())
    parsed["ltp_levels"] = parse_ltp_depth(ltp_file.read_text())
    parsed["synth_time_s"] = round(elapsed_s, 3)
    parsed["ok"] = True
    return parsed


def run_cpu_latency(model_file: Path, num_rows: int) -> Dict[str, Any]:
    res = subprocess.run(
        [str(CPU_BENCH_BIN), str(model_file), str(num_rows)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(res.stdout.strip())


def run_ecp5_pnr_5seeds(export_dir: Path, seeds: List[int], freq_mhz: float = 100.0) -> Dict[str, Any]:
    rtl = (
        f"{export_dir}/rtl/comparators.v {export_dir}/rtl/tree_*.v "
        f"{export_dir}/rtl/adder_tree.v {export_dir}/rtl/falcata_model.v"
    )
    json_net = export_dir / "syn/ecp5_bench.json"
    t0 = time.perf_counter()
    r_syn = subprocess.run(
        f"yosys -q -p 'read_verilog {rtl}; synth_ecp5 -noiopad -top falcata_model -json {json_net}'",
        shell=True,
        env=eda_env(),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    synth_s = time.perf_counter() - t0
    if r_syn.returncode != 0:
        return {"ok": False, "stage": "synth", "error": r_syn.stderr[-400:]}

    def _one_seed(seed: int) -> Dict[str, Any]:
        ts = time.perf_counter()
        try:
            rp = subprocess.run(
                [
                    "nextpnr-ecp5",
                    "--85k",
                    "--package",
                    "CABGA381",
                    "--speed",
                    "8",
                    "--seed",
                    str(seed),
                    "--freq",
                    str(freq_mhz),
                    "--timing-allow-fail",
                    "--out-of-context",
                    "--json",
                    str(json_net),
                ],
                env=eda_env(),
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "seed": seed,
                "ok": False,
                "rc": -1,
                "fmax_mhz": None,
                "lut4_used": None,
                "lut4_cap": 83640,
                "ff_used": None,
                "ff_cap": 83640,
                "pnr_time_s": 180.0,
            }
        dt = time.perf_counter() - ts
        txt = rp.stdout + "\n" + rp.stderr
        fmax_matches = re.findall(r"Max frequency for clock '[^']+':\s*([\d.]+)\s*MHz", txt)
        m_comb = re.search(r"TRELLIS_COMB:\s*(\d+)/\s*(\d+)", txt)
        m_ff = re.search(r"TRELLIS_FF:\s*(\d+)/\s*(\d+)", txt)
        routed_fmax = float(fmax_matches[-1]) if fmax_matches else None
        ok = (rp.returncode == 0) and (routed_fmax is not None)
        return {
            "seed": seed,
            "ok": ok,
            "timing_met": bool(ok and routed_fmax >= freq_mhz),
            "rc": rp.returncode,
            "fmax_mhz": routed_fmax,
            "lut4_used": int(m_comb.group(1)) if m_comb else None,
            "lut4_cap": int(m_comb.group(2)) if m_comb else 83640,
            "ff_used": int(m_ff.group(1)) if m_ff else None,
            "ff_cap": int(m_ff.group(2)) if m_ff else 83640,
            "pnr_time_s": round(dt, 2),
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(seeds)) as ex:
        runs = list(ex.map(_one_seed, seeds))

    ok_runs = [r for r in runs if r["ok"] and r["fmax_mhz"] is not None]
    if not ok_runs:
        return {"ok": False, "stage": "pnr", "synth_time_s": round(synth_s, 2), "runs": runs}
    fmaxs = [r["fmax_mhz"] for r in ok_runs]
    return {
        "ok": True,
        "synth_time_s": round(synth_s, 2),
        "lut4_used": ok_runs[0]["lut4_used"],
        "lut4_pct": round(100.0 * ok_runs[0]["lut4_used"] / 83640.0, 2),
        "ff_used": ok_runs[0]["ff_used"],
        "ff_pct": round(100.0 * ok_runs[0]["ff_used"] / 83640.0, 2),
        "fmax_median_mhz": round(statistics.median(fmaxs), 2),
        "fmax_best_mhz": round(max(fmaxs), 2),
        "fmax_min_mhz": round(min(fmaxs), 2),
        "pnr_median_s": round(statistics.median(r["pnr_time_s"] for r in ok_runs), 2),
        "runs": runs,
    }


def run_gowin_pnr_5seeds(export_dir: Path, seeds: List[int], freq_mhz: float = 50.0) -> Dict[str, Any]:
    rtl = (
        f"{export_dir}/rtl/comparators.v {export_dir}/rtl/tree_*.v "
        f"{export_dir}/rtl/adder_tree.v {export_dir}/rtl/falcata_model.v "
        f"{export_dir}/syn/gowin_ooc_top.v"
    )
    json_net = export_dir / "syn/gowin_bench.json"
    t0 = time.perf_counter()
    r_syn = subprocess.run(
        f"yosys -q -p 'read_verilog {rtl}; synth_gowin -family gw2a -top falcata_gowin_ooc_top -json {json_net}'",
        shell=True,
        env=eda_env(),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    synth_s = time.perf_counter() - t0
    if r_syn.returncode != 0:
        return {"ok": False, "stage": "synth", "error": r_syn.stderr[-400:]}

    def _one_seed(seed: int) -> Dict[str, Any]:
        ts = time.perf_counter()
        try:
            rp = subprocess.run(
                [
                    "nextpnr-himbaechel",
                    "--json",
                    str(json_net),
                    "--device",
                    "GW2AR-LV18QN88C8/I7",
                    "--vopt",
                    "family=GW2A-18C",
                    "--vopt",
                    f"cst={export_dir}/syn/tang20k.cst",
                    "--seed",
                    str(seed),
                    "--freq",
                    str(freq_mhz),
                    "--timing-allow-fail",
                ],
                env=eda_env(),
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "seed": seed,
                "ok": False,
                "rc": -1,
                "fmax_mhz": None,
                "lut4_used": None,
                "ff_used": None,
                "pnr_time_s": 180.0,
            }
        dt = time.perf_counter() - ts
        txt = rp.stdout + "\n" + rp.stderr
        fmax_matches = re.findall(r"Max frequency for clock '[^']+':\s*([\d.]+)\s*MHz", txt)
        m_lut = re.search(r"LUT:\s*(\d+)/\s*(\d+)", txt)
        m_dff = re.search(r"DFF:\s*(\d+)/\s*(\d+)", txt)
        m_alu = re.search(r"ALU:\s*(\d+)/\s*(\d+)", txt)
        routed_fmax = float(fmax_matches[-1]) if fmax_matches else None
        ok = (rp.returncode == 0) and (routed_fmax is not None)
        return {
            "seed": seed,
            "ok": ok,
            "timing_met": bool(ok and routed_fmax >= freq_mhz),
            "rc": rp.returncode,
            "fmax_mhz": routed_fmax,
            "lut4_used": (int(m_lut.group(1)) if m_lut else 0) + (int(m_alu.group(1)) if m_alu else 0),
            "ff_used": int(m_dff.group(1)) if m_dff else None,
            "pnr_time_s": round(dt, 2),
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(seeds)) as ex:
        runs = list(ex.map(_one_seed, seeds))

    ok_runs = [r for r in runs if r["ok"] and r["fmax_mhz"] is not None]
    if not ok_runs:
        return {"ok": False, "stage": "pnr", "synth_time_s": round(synth_s, 2), "runs": runs}
    fmaxs = [r["fmax_mhz"] for r in ok_runs]
    return {
        "ok": True,
        "synth_time_s": round(synth_s, 2),
        "lut4_used": ok_runs[0]["lut4_used"],
        "lut4_pct": round(100.0 * ok_runs[0]["lut4_used"] / 20736.0, 2),
        "ff_used": ok_runs[0]["ff_used"],
        "ff_pct": round(100.0 * ok_runs[0]["ff_used"] / 15552.0, 2) if ok_runs[0]["ff_used"] else None,
        "fmax_median_mhz": round(statistics.median(fmaxs), 2),
        "fmax_best_mhz": round(max(fmaxs), 2),
        "fmax_min_mhz": round(min(fmaxs), 2),
        "pnr_median_s": round(statistics.median(r["pnr_time_s"] for r in ok_runs), 2),
        "runs": runs,
    }


def run_h4_quantized_comparator_ablation(
    export_dir_base: Path, model: flc.Booster, X_eval: np.ndarray
) -> Dict[str, Any]:
    """Compare exact 32-bit IEEE-754 comparator bank vs Conifer-style fixed-point comparators.

    Measures both post-synthesis Xilinx 7-series LUT6 area and routing disagreement rate on data.
    """
    out_exact = export_dir_base / "h4_exact32"
    model.export_fpga(out_exact, input="float32", frac_bits=20, write_test_vectors=False)
    meta = json.loads((out_exact / "model_meta.json").read_text())

    # Synthesize isolated falcata_comparators for exact 32-bit float32.
    syn_exact32 = run_yosys_xilinx7(out_exact, top="falcata_comparators", rtl_glob=f"{out_exact}/rtl/comparators.v")

    # Also synthesize isolated falcata_comparators for 8-bit pre-binned.
    out_bin8 = export_dir_base / "h4_binned8"
    model.export_fpga(out_bin8, input="binned", frac_bits=20, write_test_vectors=False)
    syn_bin8 = run_yosys_xilinx7(out_bin8, top="falcata_comparators", rtl_glob=f"{out_bin8}/rtl/comparators.v")

    # Build synthetic fixed-point comparator banks of width W in {8, 12, 16, 18} matching the EXACT same
    # (feature, threshold) pairs as the model, to measure exact Yosys Xilinx-7 LUT6 comparator cost!
    comp_pairs: List[Tuple[int, float]] = []
    for fm in meta["features"]:
        for edge in fm["bin_edges"]:
            if isinstance(edge, (int, float)):
                comp_pairs.append((fm["index"], float(edge)))

    quant_area: Dict[str, Any] = {
        "exact_float32": syn_exact32,
        "binned_8bit": syn_bin8,
        "num_comparators": len(comp_pairs),
    }

    F = meta["num_features"]
    used_feats = sorted({f for f, _ in comp_pairs})
    for bits, int_bits in [(8, 3), (12, 4), (16, 6), (18, 8)]:
        fb = bits - int_bits
        qdir = export_dir_base / f"h4_q{bits}_{int_bits}"
        (qdir / "rtl").mkdir(parents=True, exist_ok=True)
        (qdir / "syn").mkdir(parents=True, exist_ok=True)
        lo_q = -(1 << (bits - 1))
        hi_q = (1 << (bits - 1)) - 1
        top_mod = f"qcmp_{bits}_{int_bits}"
        lines = [
            f"module {top_mod} #(",
            f"  parameter F = {F}, parameter W = {bits}",
            ") (",
            "  input wire clk, input wire rst, input wire in_valid,",
            "  input wire [F*W-1:0] features,",
            "  output reg s2_valid,",
            f"  output reg [{len(comp_pairs) - 1}:0] dec_out",
            ");",
            "  reg s1_valid;",
        ]
        for f in used_feats:
            lines.append(f"  reg signed [{bits - 1}:0] s1_f{f};")
        lines.append("  always @(posedge clk) begin")
        lines.append("    if (rst) s1_valid <= 1'b0; else s1_valid <= in_valid;")
        for f in used_feats:
            lines.append(f"    s1_f{f} <= features[{(f + 1) * bits - 1}:{f * bits}];")
        lines.append("  end")
        lines.append("  always @(posedge clk) begin")
        lines.append("    if (rst) s2_valid <= 1'b0; else s2_valid <= s1_valid;")
        for i, (f, thr) in enumerate(comp_pairs):
            q = int(np.clip(np.round(thr * (1 << fb)), lo_q, hi_q))
            mask = (1 << bits) - 1
            hex_d = (bits + 3) // 4
            lit = f"{bits}'sh{q & mask:0{hex_d}x}"
            lines.append(f"    dec_out[{i}] <= (s1_f{f} <= {lit});")
        lines.append("  end")
        lines.append("endmodule")
        vpath = qdir / "rtl/qcmp.v"
        vpath.write_text("\n".join(lines) + "\n")
        quant_area[f"ap_fixed_{bits}_{int_bits}"] = run_yosys_xilinx7(qdir, top=top_mod, rtl_glob=str(vpath))

    # Measure Conifer-style fixed-point routing disagreement rate on X_eval!
    # Dump trees from Falcata and evaluate both exact float32 and quantized ap_fixed<W, I>.
    dump = model.dump_model()
    trees = dump["tree_info"]
    ref_leaves = model.predict(X_eval, pred_leaf=True)
    ref_scores = model.predict(X_eval, raw_score=True)

    def _eval_quant_tree(
        node: Dict[str, Any], Xq: np.ndarray, fb: int, lo_q: int, hi_q: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        n = Xq.shape[0]
        leaves = np.empty(n, dtype=np.int32)
        vals = np.empty(n, dtype=np.float64)
        idx_all = np.arange(n)

        def _walk(cur: Dict[str, Any], idxs: np.ndarray):
            if idxs.size == 0:
                return
            if "leaf_index" in cur:
                leaves[idxs] = cur["leaf_index"]
                vals[idxs] = cur["leaf_value"]
                return
            feat = cur["split_feature"]
            thr_q = int(np.clip(np.round(float(cur["threshold"]) * (1 << fb)), lo_q, hi_q))
            go_left = Xq[idxs, feat] <= thr_q
            _walk(cur["left_child"], idxs[go_left])
            _walk(cur["right_child"], idxs[~go_left])

        _walk(node["tree_structure"], idx_all)
        return leaves, vals

    disagreement: Dict[str, Any] = {
        "exact_float32": {
            "row_any_tree_mismatch_pct": 0.0,
            "tree_decision_mismatch_pct": 0.0,
            "max_score_diff": 0.0,
            "rmse_diff": 0.0,
        }
    }
    for bits, int_bits in [(8, 3), (10, 4), (12, 4), (14, 5), (16, 6), (18, 8)]:
        fb = bits - int_bits
        lo_q = -(1 << (bits - 1))
        hi_q = (1 << (bits - 1)) - 1
        Xq = np.clip(np.round(X_eval.astype(np.float64) * (1 << fb)), lo_q, hi_q).astype(np.int64)
        q_leaves = np.empty_like(ref_leaves)
        q_scores = np.zeros(X_eval.shape[0], dtype=np.float64)
        for ti, tr in enumerate(trees):
            lv, vl = _eval_quant_tree(tr, Xq, fb, lo_q, hi_q)
            q_leaves[:, ti] = lv
            q_scores += vl
        mism = q_leaves != ref_leaves
        row_mism_pct = float(100.0 * np.mean(np.any(mism, axis=1)))
        tree_mism_pct = float(100.0 * np.mean(mism))
        score_diff = np.abs(q_scores - ref_scores)
        disagreement[f"ap_fixed_{bits}_{int_bits}"] = {
            "row_any_tree_mismatch_pct": round(row_mism_pct, 4),
            "tree_decision_mismatch_pct": round(tree_mism_pct, 4),
            "max_score_diff": round(float(np.max(score_diff)), 6),
            "rmse_diff": round(float(np.sqrt(np.mean(score_diff**2))), 6),
            "median_sign_flip_pct": round(
                float(100.0 * np.mean((q_scores > np.median(ref_scores)) != (ref_scores > np.median(ref_scores)))), 4
            ),
        }

    return {
        "comparator_area_xc7": quant_area,
        "routing_disagreement": disagreement,
        "h4_ratio_32_over_12": round(
            quant_area["exact_float32"]["lut_total"] / max(1, quant_area["ap_fixed_12_4"]["lut_total"]), 3
        ),
        "h4_ratio_32_over_16": round(
            quant_area["exact_float32"]["lut_total"] / max(1, quant_area["ap_fixed_16_6"]["lut_total"]), 3
        ),
    }


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {
        "meta": {
            "date": "2026-12-20",
            "cpu": "Intel Core Ultra 9 285K (single-core, C++ FLC_BoosterPredictForMatSingleRowFast)",
            "eda_tools": "oss-cad-suite 2026-12-20 (Verilator 5.055, Icarus 14.0, Yosys 0.72, nextpnr-himbaechel, nextpnr-ecp5)",
            "chips": CHIPS,
        },
        "grid": [],
        "pnr_ecp5": [],
        "pnr_tang_nano_20k": [],
        "ablations": {},
        "california_housing": {},
    }

    # Reuse already-trained saved models in WORK_DIR/grid/*/model.txt if present!
    print("=== [1/5] Loading/training full 28-model grid & CPU baselines ===", flush=True)
    grid_specs = [(T, L, F, False) for F in [20, 100, 500] for T in [10, 100, 1000] for L in [15, 63, 255]] + [
        (2000, 127, 100, True)
    ]

    all_cached = all(
        (WORK_DIR / "grid" / (f"prod_T{T}_L{L}_F{F}" if is_prod else f"T{T}_L{L}_F{F}") / "model.txt").is_file()
        for T, L, F, is_prod in grid_specs
    )
    base_models: Dict[Tuple[int, int], flc.Booster] = {}
    prod_model: Optional[flc.Booster] = None
    if not all_cached:
        datasets: Dict[int, Tuple[np.ndarray, np.ndarray, flc.Dataset]] = {}
        for F in [20, 100, 500]:
            X, y = make_tabular_dataset(n=10000, f=F, seed=100 + F)
            datasets[F] = (X, y, flc.Dataset(X, label=y, free_raw_data=False))
        for F in [20, 100, 500]:
            X, y, dtrain = datasets[F]
            for L in [15, 63, 255]:
                base_models[(L, F)] = flc.train(
                    {
                        "objective": "regression",
                        "num_leaves": L,
                        "max_bin": 255,
                        "learning_rate": 0.05,
                        "min_data_in_leaf": 10,
                        "feature_fraction": 0.6 if F == 500 else 1.0,
                        "verbose": -1,
                        "num_threads": 1 if F == 20 else (2 if F == 100 else 4),
                        "seed": 42,
                    },
                    dtrain,
                    num_boost_round=1000,
                )
        prod_model = flc.train(
            {
                "objective": "regression",
                "num_leaves": 127,
                "max_bin": 255,
                "learning_rate": 0.03,
                "min_data_in_leaf": 10,
                "verbose": -1,
                "num_threads": 2,
                "seed": 42,
            },
            datasets[100][2],
            num_boost_round=2000,
        )
    else:
        print("  Reusing all 28 cached trained models from", WORK_DIR / "grid", flush=True)

    trained_models: Dict[Tuple[int, int, int], Tuple[flc.Booster, Path, Path]] = {}

    for T, L, F, is_prod in grid_specs:
        tag = f"prod_T{T}_L{L}_F{F}" if is_prod else f"T{T}_L{L}_F{F}"
        mdir = WORK_DIR / "grid" / tag
        mdir.mkdir(parents=True, exist_ok=True)
        mfile = mdir / "model.txt"
        if not mfile.is_file():
            src_model = prod_model if is_prod else base_models[(L, F)]
            assert src_model is not None
            src_model.save_model(str(mfile), num_iteration=T)
        model = flc.Booster(model_file=str(mfile))
        trained_models[(T, L, F)] = (model, mdir, mfile)

        f32_dir = mdir / "fpga_f32"
        stat_cached = (f32_dir / "syn/xc7_falcata_model.stat").is_file()
        rep_cached = (f32_dir / "report.json").is_file()
        if stat_cached and rep_cached:
            rep = json.loads((f32_dir / "report.json").read_text())
        else:
            rep = model.export_fpga(
                f32_dir,
                target="xc7a100tcsg324-1",
                clock_ns=4.0,
                input="float32",
                frac_bits="auto",
                tolerance=1e-6,
                write_test_vectors=(T <= 100 and F == 20 and L <= 63),
            )

        # CPU single-core single-row latency (1,000,000 rows for T<=100; 100,000 for T=1000; 50,000 for T=2000)
        cpu_cache = mdir / "cpu_latency.json"
        if cpu_cache.is_file():
            cpu = json.loads(cpu_cache.read_text())
        else:
            n_cpu_rows = 1_000_000 if T <= 100 else (100_000 if T == 1000 else 50_000)
            cpu = run_cpu_latency(mfile, n_cpu_rows)
            cpu_cache.write_text(json.dumps(cpu))

        row: Dict[str, Any] = {
            "tag": tag,
            "is_production": is_prod,
            "trees": T,
            "leaves_param": L,
            "features": F,
            "num_internal_nodes": rep["num_internal_nodes"],
            "num_leaves_actual": rep["num_leaves"],
            "num_distinct_comparators": rep["num_distinct_comparators"],
            "sharing_ratio": round(rep["sharing_ratio"], 3),
            "num_adders": rep["num_adders"],
            "pipeline_depth": rep["pipeline_depth"],
            "frac_bits": rep["frac_bits"],
            "score_width": rep["score_width"],
            "theoretical_error_bound": rep["theoretical_error_bound"],
            "exact_max_error_bound": rep["exact_max_error_bound"],
            "export_time_ms": round(rep["export_time_ms"], 2),
            "resource_estimate": rep["resource_estimate"],
            "cpu_single_row": cpu,
            "yosys_xc7": None,
        }
        results["grid"].append(row)
        print(
            f"  {tag:18s} | nodes={rep['num_internal_nodes']:6d} | cmp={rep['num_distinct_comparators']:5d} "
            f"| share={rep['sharing_ratio']:5.2f}x | cyc={rep['pipeline_depth']:2d} "
            f"| estLUT6={int(rep['resource_estimate']['lut6']):7d} "
            f"| CPU p50={cpu['p50_ns']:7.0f}ns p99={cpu['p99_ns']:7.0f}ns tight={cpu['tight_mean_ns']:7.1f}ns "
            f"| exp={rep['export_time_ms']:6.1f}ms",
            flush=True,
        )

    # 2. Real Yosys Xilinx 7-series post-synthesis for grid cells (parallelized across cores!)
    print("\n=== [2/5] Running real Yosys Xilinx 7-series post-synthesis ===", flush=True)
    synth_targets = [
        row for row in results["grid"] if (row["trees"] == 10) or (row["trees"] == 100 and row["leaves_param"] <= 63)
    ]

    def _synth_grid_row(row: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        tag = row["tag"]
        syn = run_yosys_xilinx7(WORK_DIR / "grid" / tag / "fpga_f32", timeout_s=480, use_cache=True)
        return tag, syn

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(_synth_grid_row, r): r for r in synth_targets}
        for fut in concurrent.futures.as_completed(futs):
            row = futs[fut]
            tag, syn = fut.result()
            row["yosys_xc7"] = syn
            if syn.get("ok"):
                lut = syn["lut_total"]
                ff = syn["ff_total"]
                pct100 = 100.0 * lut / CHIPS["artix7_100t"]["luts"]
                pct200 = 100.0 * lut / CHIPS["artix7_200t"]["luts"]
                pctu55 = 100.0 * lut / CHIPS["alveo_u55c"]["luts"]
                print(
                    f"  XC7 {tag:16s} | LUT={lut:7d} (A7-100T:{pct100:5.1f}%, A7-200T:{pct200:5.1f}%, U55C:{pctu55:4.2f}%) "
                    f"| FF={ff:6d} | CARRY4={syn['carry4']:5d} | LTP={syn['ltp_levels']:2d} | {syn['synth_time_s']:.1f}s",
                    flush=True,
                )
            else:
                print(f"  XC7 {tag:16s} | FAILED: {syn.get('error', '')[:120]}", flush=True)

    # 3. Real Open-Source Place & Route (5 seeds each!) on Tang Nano 20K and ECP5-85K
    print("\n=== [3/5] Running 5-seed Place & Route on Tang Nano 20K & ECP5-85K ===", flush=True)
    seeds_5 = [1, 2, 3, 4, 5]

    pnr_specs = [
        (10, 15, 20, "float32", 16),
        (10, 15, 20, "binned", 16),
        (10, 63, 20, "float32", 16),
        (10, 63, 20, "binned", 16),
        (100, 15, 20, "binned", 16),
        (100, 15, 20, "float32", 16),
        (100, 63, 20, "binned", 16),
        (100, 63, 20, "float32", 16),
    ]
    for T, L, F, inp, fb in pnr_specs:
        model, _, _ = trained_models[(T, L, F)]
        pdir = WORK_DIR / "pnr" / f"T{T}_L{L}_F{F}_{inp}"
        rep = model.export_fpga(pdir, input=inp, frac_bits=fb, write_test_vectors=False)
        # ECP5-85K (5 seeds)
        ecp = run_ecp5_pnr_5seeds(pdir, seeds=seeds_5, freq_mhz=100.0)
        lat_med_ns = round(rep["pipeline_depth"] * (1000.0 / ecp["fmax_median_mhz"]), 2) if ecp.get("ok") else None
        lat_best_ns = round(rep["pipeline_depth"] * (1000.0 / ecp["fmax_best_mhz"]), 2) if ecp.get("ok") else None
        results["pnr_ecp5"].append(
            {
                "trees": T,
                "leaves": L,
                "features": F,
                "input": inp,
                "frac_bits": fb,
                "pipeline_depth": rep["pipeline_depth"],
                "latency_median_ns": lat_med_ns,
                "latency_best_ns": lat_best_ns,
                **ecp,
            }
        )
        if ecp.get("ok"):
            print(
                f"  ECP5-85K T={T:3d} L={L:2d} F={F:2d} {inp:7s} | LUT4={ecp['lut4_used']:5d} ({ecp['lut4_pct']:5.1f}%) "
                f"| FF={ecp['ff_used']:5d} ({ecp['ff_pct']:4.1f}%) "
                f"| Fmax med={ecp['fmax_median_mhz']:6.2f} best={ecp['fmax_best_mhz']:6.2f} MHz "
                f"| Lat med={lat_med_ns:5.1f}ns best={lat_best_ns:5.1f}ns",
                flush=True,
            )
        else:
            print(
                f"  ECP5-85K T={T:3d} L={L:2d} F={F:2d} {inp:7s} | DID NOT FIT / FAILED ({ecp.get('stage')})",
                flush=True,
            )

        # Tang Nano 20K (5 seeds) — run on models expected to fit or test boundary (< 25k LUT4)
        if (T == 10) or (T == 100 and L == 15):
            gw = run_gowin_pnr_5seeds(pdir, seeds=seeds_5, freq_mhz=50.0)
            glat_med = round(rep["pipeline_depth"] * (1000.0 / gw["fmax_median_mhz"]), 2) if gw.get("ok") else None
            glat_best = round(rep["pipeline_depth"] * (1000.0 / gw["fmax_best_mhz"]), 2) if gw.get("ok") else None
            results["pnr_tang_nano_20k"].append(
                {
                    "trees": T,
                    "leaves": L,
                    "features": F,
                    "input": inp,
                    "frac_bits": fb,
                    "pipeline_depth": rep["pipeline_depth"],
                    "latency_median_ns": glat_med,
                    "latency_best_ns": glat_best,
                    **gw,
                }
            )
            if gw.get("ok"):
                print(
                    f"  Tang20K  T={T:3d} L={L:2d} F={F:2d} {inp:7s} | LUT4={gw['lut4_used']:5d} ({gw['lut4_pct']:5.1f}%) "
                    f"| FF={gw['ff_used']:5d} | Fmax med={gw['fmax_median_mhz']:6.2f} best={gw['fmax_best_mhz']:6.2f} MHz "
                    f"| Lat med={glat_med:5.1f}ns best={glat_best:5.1f}ns",
                    flush=True,
                )
            else:
                print(f"  Tang20K  T={T:3d} L={L:2d} F={F:2d} {inp:7s} | DID NOT FIT ({gw.get('stage')})", flush=True)

    # 4. All 5 Ablations (exact Yosys Xilinx 7-series synthesis!)
    print("\n=== [4/5] Running all design-doc ablations (Yosys XC7) ===", flush=True)
    ab_dir = WORK_DIR / "ablations"
    ab_dir.mkdir(parents=True, exist_ok=True)

    # Ablation 1 (H2): Shared vs Unshared comparator bank
    ab_sharing = []
    for T, L, F in [(10, 63, 20), (100, 63, 20), (1000, 15, 20), (1000, 63, 20)]:
        model, _, _ = trained_models[(T, L, F)]
        d_sh = ab_dir / f"share_T{T}_L{L}_F{F}_shared"
        d_un = ab_dir / f"share_T{T}_L{L}_F{F}_unshared"
        r_sh = model.export_fpga(d_sh, share_comparators=True, frac_bits=20, write_test_vectors=False)
        model.export_fpga(d_un, share_comparators=False, frac_bits=20, write_test_vectors=False)
        # Synthesize isolated falcata_comparators for BOTH shared and unshared!
        s_cmp_sh = run_yosys_xilinx7(
            d_sh, top="falcata_comparators", rtl_glob=f"{d_sh}/rtl/comparators.v", timeout_s=360, use_cache=False
        )
        s_cmp_un = run_yosys_xilinx7(
            d_un, top="falcata_comparators", rtl_glob=f"{d_un}/rtl/comparators.v", timeout_s=360, use_cache=False
        )
        # Also full-model synth for T=10 and T=100 (shared vs unshared)
        s_full_sh = run_yosys_xilinx7(d_sh, timeout_s=360, use_cache=False) if T <= 100 else None
        s_full_un = run_yosys_xilinx7(d_un, timeout_s=360, use_cache=False) if T <= 100 else None
        cmp_lut_ratio = (
            round(s_cmp_un["lut_total"] / max(1, s_cmp_sh["lut_total"]), 3)
            if (s_cmp_sh.get("ok") and s_cmp_un.get("ok"))
            else None
        )
        entry = {
            "trees": T,
            "leaves": L,
            "features": F,
            "nodes": r_sh["num_numeric_nodes"],
            "distinct_cmp": r_sh["num_distinct_comparators"],
            "sharing_ratio": round(r_sh["sharing_ratio"], 3),
            "cmp_shared_xc7": s_cmp_sh,
            "cmp_unshared_xc7": s_cmp_un,
            "cmp_lut_cut_ratio": cmp_lut_ratio,
            "full_shared_xc7": s_full_sh,
            "full_unshared_xc7": s_full_un,
        }
        ab_sharing.append(entry)
        print(
            f"  [H2 Sharing] T={T:4d} L={L:2d} F={F:2d} | ratio={entry['sharing_ratio']:5.2f}x "
            f"| cmp LUT6: shared={s_cmp_sh.get('lut_total')} vs unshared={s_cmp_un.get('lut_total')} "
            f"(cut={cmp_lut_ratio}x)",
            flush=True,
        )
    results["ablations"]["shared_vs_unshared"] = ab_sharing

    # Ablation 2: Float32 vs Pre-binned (full design XC7)
    ab_input = []
    for T, L, F in [(10, 15, 20), (10, 63, 20), (100, 15, 20), (100, 63, 20), (100, 15, 100)]:
        model, _, _ = trained_models[(T, L, F)]
        df = ab_dir / f"inp_T{T}_L{L}_F{F}_f32"
        db = ab_dir / f"inp_T{T}_L{L}_F{F}_bin"
        model.export_fpga(df, input="float32", frac_bits=20, write_test_vectors=False)
        model.export_fpga(db, input="binned", frac_bits=20, write_test_vectors=False)
        sf = run_yosys_xilinx7(df)
        sb = run_yosys_xilinx7(db)
        ab_input.append(
            {
                "trees": T,
                "leaves": L,
                "features": F,
                "float32_xc7": sf,
                "binned_xc7": sb,
                "lut_savings_pct": round(100.0 * (1.0 - sb["lut_total"] / max(1, sf["lut_total"])), 2),
                "ff_savings_pct": round(100.0 * (1.0 - sb["ff_total"] / max(1, sf["ff_total"])), 2),
            }
        )
        print(
            f"  [Input Mode] T={T:3d} L={L:2d} F={F:3d} | f32 LUT={sf['lut_total']:6d} vs bin8 LUT={sb['lut_total']:6d} "
            f"(-{ab_input[-1]['lut_savings_pct']:.1f}% LUT, -{ab_input[-1]['ff_savings_pct']:.1f}% FF)",
            flush=True,
        )
    results["ablations"]["float32_vs_binned"] = ab_input

    # Ablation 3 (H4 + Conifer quantization baseline) on T=100, L=63, F=20 AND real sklearn California Housing!
    X20_eval, _ = make_tabular_dataset(n=10000, f=20, seed=999)
    h4_syn = run_h4_quantized_comparator_ablation(ab_dir, trained_models[(100, 63, 20)][0], X20_eval)
    results["ablations"]["h4_exact32_vs_quantized"] = h4_syn
    print(
        f"  [H4 Exact vs Quant] 32b LUT={h4_syn['comparator_area_xc7']['exact_float32']['lut_total']} "
        f"vs 12b LUT={h4_syn['comparator_area_xc7']['ap_fixed_12_4']['lut_total']} "
        f"(ratio={h4_syn['h4_ratio_32_over_12']}x) | "
        f"12b row routing mismatch={h4_syn['routing_disagreement']['ap_fixed_12_4']['row_any_tree_mismatch_pct']:.2f}%",
        flush=True,
    )

    # Real sklearn dataset (California Housing or Diabetes fallback if offline)
    try:
        from sklearn.datasets import fetch_california_housing, load_breast_cancer

        try:
            cal = fetch_california_housing()
            X_real = cal.data.astype(np.float32)
            y_real = cal.target.astype(np.float32)
            ds_name = "california_housing"
        except Exception:
            bc = load_breast_cancer()
            X_real = bc.data.astype(np.float32)
            y_real = bc.target.astype(np.float32)
            ds_name = "breast_cancer"
        n_tr = int(0.8 * len(X_real))
        m_real = flc.train(
            {
                "objective": "regression",
                "num_leaves": 31,
                "learning_rate": 0.08,
                "verbose": -1,
                "num_threads": 8,
                "seed": 42,
            },
            flc.Dataset(X_real[:n_tr], label=y_real[:n_tr]),
            num_boost_round=100,
        )
        real_dir = ab_dir / f"real_{ds_name}"
        real_h4 = run_h4_quantized_comparator_ablation(real_dir, m_real, X_real[n_tr:])
        results["california_housing"] = {"dataset": ds_name, "n_features": int(X_real.shape[1]), **real_h4}
        print(
            f"  [Real {ds_name}] 32b/12b cmp LUT ratio={real_h4['h4_ratio_32_over_12']}x | "
            f"ap_fixed<12,4> row mismatch={real_h4['routing_disagreement']['ap_fixed_12_4']['row_any_tree_mismatch_pct']:.2f}%, "
            f"ap_fixed<16,6> row mismatch={real_h4['routing_disagreement']['ap_fixed_16_6']['row_any_tree_mismatch_pct']:.2f}%",
            flush=True,
        )
    except Exception as exc:
        results["california_housing"] = {"error": str(exc)}

    # Ablation 4: frac_bits in {16, 20, 24, 28, 32} on T=100, L=63, F=20
    ab_fb = []
    m100 = trained_models[(100, 63, 20)][0]
    for fb in [16, 20, 24, 28, 32]:
        dfb = ab_dir / f"fb_{fb}"
        rep = m100.export_fpga(dfb, frac_bits=fb, write_test_vectors=False)
        syn = run_yosys_xilinx7(dfb)
        ab_fb.append(
            {
                "frac_bits": fb,
                "score_width": rep["score_width"],
                "theoretical_error_bound": rep["theoretical_error_bound"],
                "exact_max_error_bound": rep["exact_max_error_bound"],
                "xc7": syn,
            }
        )
        print(
            f"  [frac_bits] f={fb:2d} S={rep['score_width']:2d} err<={rep['theoretical_error_bound']:.2e} "
            f"| LUT={syn['lut_total']:6d} FF={syn['ff_total']:5d}",
            flush=True,
        )
    results["ablations"]["frac_bits_sweep"] = ab_fb

    # Ablation 5: Constant leaves (reload="none") vs reloadable leaves (reload="leaves")
    ab_reload = []
    for T, L, F in [(10, 15, 20), (10, 63, 20), (100, 15, 20), (100, 63, 20)]:
        model, _, _ = trained_models[(T, L, F)]
        dn = ab_dir / f"rel_T{T}_L{L}_none"
        dl = ab_dir / f"rel_T{T}_L{L}_leaves"
        model.export_fpga(dn, reload="none", frac_bits=20, write_test_vectors=False)
        model.export_fpga(dl, reload="leaves", frac_bits=20, write_test_vectors=False)
        sn = run_yosys_xilinx7(dn)
        sl = run_yosys_xilinx7(dl)
        ab_reload.append(
            {
                "trees": T,
                "leaves": L,
                "features": F,
                "none_xc7": sn,
                "leaves_xc7": sl,
                "lut_overhead_ratio": round(sl["lut_total"] / max(1, sn["lut_total"]), 3)
                if (sn.get("ok") and sl.get("ok"))
                else None,
                "ff_overhead_ratio": round(sl["ff_total"] / max(1, sn["ff_total"]), 3)
                if (sn.get("ok") and sl.get("ok"))
                else None,
            }
        )
        if sn.get("ok") and sl.get("ok"):
            print(
                f"  [Reload] T={T:3d} L={L:2d} | none LUT={sn['lut_total']:6d} FF={sn['ff_total']:5d} "
                f"| leaves LUT={sl['lut_total']:6d} ({ab_reload[-1]['lut_overhead_ratio']}x) "
                f"FF={sl['ff_total']:5d} ({ab_reload[-1]['ff_overhead_ratio']}x)",
                flush=True,
            )
        else:
            print(f"  [Reload] T={T:3d} L={L:2d} | leaves synth failed/timeout ({sl.get('error', '')})", flush=True)
    results["ablations"]["reload_none_vs_leaves"] = ab_reload

    # 5. End-to-end Verilator verification on grid models (including 100-tree, 63-leaf H1 target!)
    print("\n=== [5/5] Verilator end-to-end bit-exactness on grid models ===", flush=True)
    verilator_checks = []
    for T, L, F in [(10, 15, 20), (10, 63, 20), (100, 15, 20), (100, 63, 20)]:
        tag = f"T{T}_L{L}_F{F}"
        fdir = WORK_DIR / "grid" / tag / "fpga_f32"
        t0 = time.perf_counter()
        rv = subprocess.run(
            ["make", "verilator"], cwd=fdir / "sim", env=eda_env(), capture_output=True, text=True, check=False
        )
        dt = time.perf_counter() - t0
        ok = rv.returncode == 0 and "PASS tb_model" in rv.stdout
        verilator_checks.append(
            {
                "tag": tag,
                "ok": ok,
                "time_s": round(dt, 2),
                "output": rv.stdout.strip().splitlines()[-1] if rv.stdout.strip() else rv.stderr[-200:],
            }
        )
        print(f"  Verilator {tag:14s} | ok={ok} | {dt:.1f}s | {verilator_checks[-1]['output']}", flush=True)
    results["verilator_grid_checks"] = verilator_checks

    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved benchmark results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
