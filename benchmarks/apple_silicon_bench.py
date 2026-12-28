#!/usr/bin/env python3
"""Apple Silicon Metal GPU telemetry and paired CPU vs Metal benchmark harness.

Collects Metal device metadata (chip/GPU name, unified memory working set,
macOS/CPU core topology, pipeline compile cold-start vs warm-cache latency)
and runs paired CPU vs Metal benchmarks across core Falcata workloads.

Usage:
    PYTHONPATH=python-package python3 benchmarks/apple_silicon_bench.py
    PYTHONPATH=python-package python3 benchmarks/apple_silicon_bench.py --quick
    PYTHONPATH=python-package python3 benchmarks/apple_silicon_bench.py --json /tmp/metal_bench.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from typing import Any

import numpy as np

import falcata as flc
from falcata.basic import _has_metal_predictor
from falcata.imbalance import find_tomek_links


def _sysctl(key: str) -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", key], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def _metal_gpu_info() -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        raw = subprocess.check_output(
            ["system_profiler", "SPDisplaysDataType", "-json"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        displays = json.loads(raw).get("SPDisplaysDataType", [])
        if displays:
            d0 = displays[0]
            out["gpu_model"] = d0.get("sppci_model")
            out["gpu_cores"] = d0.get("sppci_cores")
            out["metal_family"] = d0.get("spdisplays_mtlgpufamilysupport")
    except Exception:
        pass
    return out


def _collect_telemetry() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_brand": _sysctl("machdep.cpu.brand_string"),
        "logical_cpus": os.cpu_count(),
        "memsize_gb": round(int(_sysctl("hw.memsize")) / (1024**3), 2) if _sysctl("hw.memsize").isdigit() else None,
        "has_metal": _has_metal_predictor(),
        "metal_binary_archive_env": os.environ.get("FALCATA_METAL_BINARY_ARCHIVE", ""),
    }
    info.update(_metal_gpu_info())
    return info


def _time_paired(cpu_fn, metal_fn, repeats: int = 3, warmup: int = 1) -> tuple[float, float, Any, Any]:
    """Interleaved A/B/A/B timing to avoid thermal drift skewing CPU vs Metal."""
    out_cpu = None
    out_mtl = None
    for _ in range(warmup):
        out_cpu = cpu_fn()
        out_mtl = metal_fn()
    cpu_times = []
    mtl_times = []
    for r in range(repeats):
        if r % 2 == 0:
            t0 = time.perf_counter()
            out_cpu = cpu_fn()
            cpu_times.append((time.perf_counter() - t0) * 1000.0)
            t1 = time.perf_counter()
            out_mtl = metal_fn()
            mtl_times.append((time.perf_counter() - t1) * 1000.0)
        else:
            t1 = time.perf_counter()
            out_mtl = metal_fn()
            mtl_times.append((time.perf_counter() - t1) * 1000.0)
            t0 = time.perf_counter()
            out_cpu = cpu_fn()
            cpu_times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(cpu_times)), float(np.median(mtl_times)), out_cpu, out_mtl


def _bench_gbdt(quick: bool) -> dict[str, Any]:
    rng = np.random.default_rng(42)
    n = 30_000 if quick else 100_000
    p = 64
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (X[:, 0] * 1.8 - X[:, 1] * 1.2 + X[:, 2] * X[:, 3] + rng.normal(0.0, 0.5, n)).astype(np.float32)
    rounds = 40 if quick else 100
    params = {
        "objective": "regression",
        "learning_rate": 0.08,
        "num_leaves": 63,
        "min_data_in_leaf": 20,
        "verbose": -1,
        "seed": 42,
    }
    ds_cpu = flc.Dataset(X, label=y).construct()
    ds_mtl = flc.Dataset(X, label=y, params={"device_type": "metal"}).construct()

    cpu_ms, mtl_ms, b_cpu, b_mtl = _time_paired(
        lambda: flc.train({**params, "device_type": "cpu"}, ds_cpu, num_boost_round=rounds),
        lambda: flc.train({**params, "device_type": "metal"}, ds_mtl, num_boost_round=rounds),
        repeats=3,
    )
    corr = float(np.corrcoef(b_cpu.predict(X[:2000], device="cpu"), b_mtl.predict(X[:2000], device="cpu"))[0, 1])
    return {
        "workload": f"GBDT Regression ({n:,}x{p}, {rounds}r)",
        "cpu_ms": round(cpu_ms, 2),
        "metal_ms": round(mtl_ms, 2),
        "speedup": round(cpu_ms / mtl_ms, 2),
        "parity": f"corr={corr:.5f}",
    }


def _bench_predict(quick: bool) -> dict[str, Any]:
    rng = np.random.default_rng(101)
    n_tr = 20_000
    n_te = 100_000 if quick else 500_000
    p = 48
    X_tr = rng.normal(size=(n_tr, p)).astype(np.float32)
    y_tr = (X_tr[:, 0] - 0.7 * X_tr[:, 1] + rng.normal(0.0, 0.4, n_tr)).astype(np.float32)
    X_te = rng.normal(size=(n_te, p)).astype(np.float32)
    bst = flc.train(
        {
            "objective": "regression",
            "learning_rate": 0.08,
            "num_leaves": 63,
            "device_type": "metal",
            "verbose": -1,
            "seed": 7,
        },
        flc.Dataset(X_tr, label=y_tr, params={"device_type": "metal"}),
        num_boost_round=100,
    )
    cpu_ms, mtl_ms, p_cpu, p_mtl = _time_paired(
        lambda: bst.predict(X_te, device="cpu"),
        lambda: bst.predict(X_te, device="metal"),
        repeats=3,
    )
    max_diff = float(np.max(np.abs(p_cpu - p_mtl)))
    return {
        "workload": f"Batch Predict ({n_te:,}x{p}, 100 trees)",
        "cpu_ms": round(cpu_ms, 2),
        "metal_ms": round(mtl_ms, 2),
        "speedup": round(cpu_ms / mtl_ms, 2),
        "parity": f"max_diff={max_diff:.2e}",
    }


def _bench_subbyte_1bit(quick: bool) -> dict[str, Any]:
    rng = np.random.default_rng(77)
    n = 40_000 if quick else 120_000
    m = 64
    vals = rng.integers(0, 2, size=(n, m), dtype=np.uint8)
    b_col = (n + 7) // 8
    packed = np.packbits(vals.T, axis=1, bitorder="little")[:, :b_col].copy()
    y = (vals[:, 0].astype(np.float32) * 1.5 - vals[:, 3].astype(np.float32) + rng.normal(0.0, 0.4, n)).astype(
        np.float32
    )
    rounds = 30 if quick else 80
    params = {
        "objective": "regression",
        "learning_rate": 0.08,
        "num_leaves": 31,
        "min_data_in_leaf": 20,
        "verbose": -1,
        "seed": 7,
    }
    ds_cpu = flc.dataset_from_packed_bits(
        packed, n_rows=n, n_cols=m, bits_per_value=1, row_major=False, bitorder="little", label=y
    ).construct()
    ds_mtl = flc.dataset_from_packed_bits(
        packed,
        n_rows=n,
        n_cols=m,
        bits_per_value=1,
        row_major=False,
        bitorder="little",
        label=y,
        params={"device_type": "metal"},
    ).construct()
    cpu_ms, mtl_ms, b_cpu, b_mtl = _time_paired(
        lambda: flc.train({**params, "device_type": "cpu"}, ds_cpu, num_boost_round=rounds),
        lambda: flc.train({**params, "device_type": "metal"}, ds_mtl, num_boost_round=rounds),
        repeats=3,
    )
    X_chk = vals[:2000].astype(np.float32)
    corr = float(np.corrcoef(b_cpu.predict(X_chk, device="cpu"), b_mtl.predict(X_chk, device="cpu"))[0, 1])
    return {
        "workload": f"1-bit Packed GBDT ({n:,}x{m}, {rounds}r)",
        "cpu_ms": round(cpu_ms, 2),
        "metal_ms": round(mtl_ms, 2),
        "speedup": round(cpu_ms / mtl_ms, 2),
        "parity": f"corr={corr:.5f}",
    }


def _bench_wide_omics(quick: bool) -> dict[str, Any]:
    rng = np.random.default_rng(55)
    n = 1500 if quick else 4000
    p = 8000 if quick else 16000
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (X[:, :6] @ np.array([2.0, -1.8, 1.5, -1.3, 1.1, -0.9], dtype=np.float32) + rng.normal(0.0, 0.5, n)).astype(
        np.float32
    )
    rounds = 25 if quick else 50
    params = {
        "objective": "regression",
        "learning_rate": 0.08,
        "num_leaves": 31,
        "max_depth": 6,
        "min_data_in_leaf": 20,
        "feature_fraction_bynode": 0.05,
        "wide_bynode_histograms": True,
        "verbose": -1,
        "seed": 42,
    }
    ds_cpu = flc.Dataset(X, label=y).construct()
    ds_mtl = flc.Dataset(X, label=y, params={"device_type": "metal"}).construct()
    cpu_ms, mtl_ms, b_cpu, b_mtl = _time_paired(
        lambda: flc.train({**params, "device_type": "cpu"}, ds_cpu, num_boost_round=rounds),
        lambda: flc.train({**params, "device_type": "metal"}, ds_mtl, num_boost_round=rounds),
        repeats=2,
    )
    corr = float(np.corrcoef(b_cpu.predict(X[:500], device="cpu"), b_mtl.predict(X[:500], device="cpu"))[0, 1])
    return {
        "workload": f"Wide p>>n GBDT ({n:,}x{p:,}, {rounds}r)",
        "cpu_ms": round(cpu_ms, 2),
        "metal_ms": round(mtl_ms, 2),
        "speedup": round(cpu_ms / mtl_ms, 2),
        "parity": f"corr={corr:.5f}",
    }


def _bench_tomek(quick: bool) -> dict[str, Any]:
    rng = np.random.default_rng(99)
    n = 4000 if quick else 10_000
    d = 64
    X = rng.normal(size=(n, d)).astype(np.float32)
    y = (rng.random(n) < 0.25).astype(np.float32)
    cpu_ms, mtl_ms, r_cpu, r_mtl = _time_paired(
        lambda: find_tomek_links(X, y, standardize=True, device="cpu"),
        lambda: find_tomek_links(X, y, standardize=True, device="metal"),
        repeats=3,
    )
    exact = bool(r_cpu[1] == r_mtl[1] and np.array_equal(r_cpu[0], r_mtl[0]))
    return {
        "workload": f"Tomek Links Exact 1-NN ({n:,}x{d})",
        "cpu_ms": round(cpu_ms, 2),
        "metal_ms": round(mtl_ms, 2),
        "speedup": round(cpu_ms / mtl_ms, 2),
        "parity": f"exact={exact}",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Apple Silicon Metal telemetry & CPU vs Metal benchmark harness")
    parser.add_argument("--quick", action="store_true", help="Run smaller problem sizes for quick validation")
    parser.add_argument("--json", type=str, default="", help="Optional path to write JSON report")
    args = parser.parse_args()

    telemetry = _collect_telemetry()
    if not telemetry["has_metal"]:
        print("Metal backend is not available on this host.", file=sys.stderr)
        return 1

    print("=== Apple Silicon Metal Telemetry ===")
    for k, v in telemetry.items():
        print(f"  {k}: {v}")

    # Measure cold-start first Metal train vs warm second Metal train.
    rng = np.random.default_rng(1)
    Xc = rng.normal(size=(4096, 16)).astype(np.float32)
    yc = rng.normal(size=4096).astype(np.float32)
    dc = flc.Dataset(Xc, label=yc, params={"device_type": "metal"}).construct()
    t0 = time.perf_counter()
    flc.train({"objective": "regression", "device_type": "metal", "verbose": -1}, dc, num_boost_round=5)
    cold_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    flc.train({"objective": "regression", "device_type": "metal", "verbose": -1}, dc, num_boost_round=5)
    warm_ms = (time.perf_counter() - t1) * 1000.0
    telemetry["cold_start_ms"] = round(cold_ms, 2)
    telemetry["warm_repeat_ms"] = round(warm_ms, 2)
    print(f"  cold_start_ms: {telemetry['cold_start_ms']} | warm_repeat_ms: {telemetry['warm_repeat_ms']}")
    print()

    results = [
        _bench_gbdt(args.quick),
        _bench_predict(args.quick),
        _bench_subbyte_1bit(args.quick),
        _bench_wide_omics(args.quick),
        _bench_tomek(args.quick),
    ]

    print(f"{'Workload':<42} {'CPU (ms)':>10} {'Metal (ms)':>11} {'Speedup':>9}  {'Parity'}")
    print("-" * 92)
    for r in results:
        print(f"{r['workload']:<42} {r['cpu_ms']:>10.2f} {r['metal_ms']:>11.2f} {r['speedup']:>8.2f}x  {r['parity']}")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"telemetry": telemetry, "benchmarks": results}, f, indent=2)
        print(f"\nWrote JSON report to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
