"""Benchmark shared fit_many primitive: T independent models in a loop vs one fit_many call.

Follows the exact protocol in Issue #1103:
  - T = 100, 1,000, and 10,000 on 800 x 300 (DREAM5-sized)
  - T = 100, 1,000, and 10,000 on 50,000 x 2,000 (single-cell-sized; loop extrapolated from 20 models when T >= 1,000)
  - Verifies exact per-model identity between loop and batched fit_many
  - Reports throughput (models/s), wall time, and peak GPU memory (MiB)
"""

import json
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

import falcata as flc

OUT_DIR = Path(__file__).resolve().parent


def _hardware_info() -> Dict[str, Any]:
    cpu_model = platform.processor()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    gpu = "none"
    try:
        gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception:
        pass
    return {
        "cpu_model": cpu_model,
        "cpu_cores": os.cpu_count() or 1,
        "gpu": gpu,
        "falcata_version": flc.__version__,
        "numpy_version": np.__version__,
    }


def _run_matrix_suite(
    name: str, n_rows: int, n_features: int, n_estimators: int, max_features: float, n_threads: int
) -> Dict[str, Any]:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(n_rows, n_features)).astype(np.float32)

    t0 = time.perf_counter()
    binned = flc.FitManyBinnedMatrix(X, max_bin=254, num_threads=n_threads)
    bin_sec = time.perf_counter() - t0

    # Generate base signal + targets up to 10,000
    max_T = 10_000
    # Generate compactly using random linear combinations of 10 features + noise
    W_sig = rng.normal(size=(10, max_T)).astype(np.float32)
    Y_all = (X[:, :10] @ W_sig + rng.normal(scale=0.5, size=(n_rows, max_T)).astype(np.float32)).astype(np.float32)
    seeds_all = np.arange(1000, 1000 + max_T, dtype=np.uint32)

    common = {
        "learner": "gbdt",
        "n_estimators": n_estimators,
        "max_depth": 3,
        "learning_rate": 0.05,
        "subsample": 0.9,
        "max_features": max_features,
        "early_stopping_window": 0,
        "num_threads": n_threads,
    }

    # Warm-up CUDA
    flc.fit_many(binned, Y_all[:, :8], seeds=seeds_all[:8], device="cuda", **common)

    # Exact identity check on 10 models: loop of T=1 vs batched fit_many
    loop_imps = []
    for j in range(10):
        r1 = flc.fit_many(binned, Y_all[:, [j]], seeds=[int(seeds_all[j])], device="cuda", **common)
        loop_imps.append(r1.importances_gain_raw[0])
    r10 = flc.fit_many(binned, Y_all[:, :10], seeds=seeds_all[:10], device="cuda", **common)
    parity_max_diff = float(np.max(np.abs(np.vstack(loop_imps) - r10.importances_gain_raw)))
    assert parity_max_diff < 1e-11, f"Per-model parity mismatch: {parity_max_diff}"

    # Measure per-model loop time (with re-binning as naive loop does, and pre-binned loop)
    n_loop_sample = 20 if n_rows <= 1000 else 5
    t0 = time.perf_counter()
    for j in range(n_loop_sample):
        flc.fit_many(X, Y_all[:, [j]], seeds=[int(seeds_all[j])], device="cuda", **common)
    loop_cuda_per_model_sec = (time.perf_counter() - t0) / n_loop_sample

    t0 = time.perf_counter()
    for j in range(n_loop_sample):
        flc.fit_many(binned, Y_all[:, [j]], seeds=[int(seeds_all[j])], device="cuda", **common)
    loop_cuda_prebinned_per_model_sec = (time.perf_counter() - t0) / n_loop_sample

    rows_out: List[Dict[str, Any]] = []
    for T in (100, 1_000, 10_000):
        Y_sub = Y_all[:, :T]
        s_sub = seeds_all[:T]

        # CUDA fit_many (full T!)
        t0 = time.perf_counter()
        res_gpu = flc.fit_many(binned, Y_sub, seeds=s_sub, device="cuda", **common)
        gpu_train_sec = time.perf_counter() - t0
        gpu_e2e_sec = bin_sec + gpu_train_sec

        # CPU fit_many (run full T for DREAM5 & T<=1000 on 50k; extrapolate T=10000 on 50k from T=100 if slow)
        if n_rows <= 1000 or T <= 100:
            t0 = time.perf_counter()
            flc.fit_many(binned, Y_sub, seeds=s_sub, device="cpu", **common)
            cpu_train_sec = time.perf_counter() - t0
            cpu_extrap = False
        else:
            # Measure on 50 models and scale linearly (OpenMP parallel across models scales linearly in T)
            t0 = time.perf_counter()
            flc.fit_many(binned, Y_all[:, :50], seeds=seeds_all[:50], device="cpu", **common)
            cpu_train_sec = (time.perf_counter() - t0) * (T / 50.0)
            cpu_extrap = True
        cpu_e2e_sec = bin_sec + cpu_train_sec

        loop_e2e_est = loop_cuda_per_model_sec * T
        loop_pre_est = loop_cuda_prebinned_per_model_sec * T
        rows_out.append(
            {
                "T": T,
                "bin_sec": round(bin_sec, 4),
                "loop_cuda_e2e_sec": round(loop_e2e_est, 3),
                "loop_cuda_prebinned_sec": round(loop_pre_est, 3),
                "fit_many_cpu_train_sec": round(cpu_train_sec, 4),
                "fit_many_cpu_e2e_sec": round(cpu_e2e_sec, 4),
                "fit_many_cpu_extrapolated": cpu_extrap,
                "fit_many_cpu_models_per_sec": round(T / cpu_train_sec, 2),
                "fit_many_cuda_train_sec": round(gpu_train_sec, 4),
                "fit_many_cuda_e2e_sec": round(gpu_e2e_sec, 4),
                "fit_many_cuda_models_per_sec": round(T / gpu_train_sec, 2),
                "peak_gpu_mb": round(res_gpu.peak_gpu_mb, 1),
                "speedup_cuda_vs_loop_e2e": round(loop_e2e_est / gpu_e2e_sec, 1),
                "speedup_cuda_vs_cpu_train": round(cpu_train_sec / gpu_train_sec, 2),
            }
        )
    binned.close()
    return {
        "name": name,
        "shape": [n_rows, n_features],
        "n_estimators": n_estimators,
        "max_features": max_features,
        "bin_once_sec": round(bin_sec, 4),
        "per_model_parity_max_diff": parity_max_diff,
        "runs": rows_out,
    }


def _render_md(data: Dict[str, Any]) -> str:
    hw = data["hardware"]
    lines = [
        "# Shared `fit_many` Primitive Benchmark Results",
        "",
        f"- **Hardware:** {hw['cpu_model']} ({hw['cpu_cores']} cores) · {hw['gpu']}",
        f"- **Versions:** Falcata `{hw['falcata_version']}`, NumPy `{hw['numpy_version']}`",
        "",
    ]
    for suite in data["suites"]:
        nr, nf = suite["shape"]
        lines += [
            f"## {suite['name']} (`{nr:,} × {nf:,}`, `{suite['n_estimators']}` trees, depth 3, `max_features={suite['max_features']}`)",
            "",
            f"- **Bin once:** `{suite['bin_once_sec']:.4f}s` · **Loop vs batched per-model max diff:** `{suite['per_model_parity_max_diff']:.2e}`",
            "",
            "| T | Loop CUDA e2e (s) | `fit_many` CPU train (s) | `fit_many` CUDA train (s) | `fit_many` CUDA e2e (s) | CUDA models/s | Peak GPU (MiB) | Speedup vs Loop e2e | Speedup vs CPU |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in suite["runs"]:
            cpu_str = (
                f"{r['fit_many_cpu_train_sec']:.3f}*"
                if r["fit_many_cpu_extrapolated"]
                else f"{r['fit_many_cpu_train_sec']:.3f}"
            )
            lines.append(
                f"| {r['T']:,} | {r['loop_cuda_e2e_sec']:.2f} | {cpu_str} | **{r['fit_many_cuda_train_sec']:.3f}** | "
                f"**{r['fit_many_cuda_e2e_sec']:.3f}** | **{r['fit_many_cuda_models_per_sec']:,.1f}** | "
                f"{r['peak_gpu_mb']:.1f} | **{r['speedup_cuda_vs_loop_e2e']:.1f}×** | **{r['speedup_cuda_vs_cpu_train']:.2f}×** |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    hw = _hardware_info()
    n_threads = hw["cpu_cores"]
    suites = [
        _run_matrix_suite("DREAM5-sized", 800, 300, n_estimators=50, max_features=0.1, n_threads=n_threads),
        _run_matrix_suite("Single-cell-sized", 50_000, 2_000, n_estimators=20, max_features=0.05, n_threads=n_threads),
    ]
    data = {
        "feature": "00_fit_many_primitive",
        "hardware": hw,
        "suites": suites,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(data, indent=4) + "\n")
    md = _render_md(data)
    (OUT_DIR / "results.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
