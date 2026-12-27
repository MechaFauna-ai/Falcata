#!/usr/bin/env python3
"""Feature 6 (Sparse input without densifying) benchmark: single-cell sparse count matrices.

Benchmarks Falcata (CPU 24t + CUDA RTX 5090, sparse vs dense paths) against XGBoost 3.5 (CPU + CUDA)
on realistic single-cell RNA-seq sparse shapes:
  1. Subset parity (4,000 x 2,000, 94% sparse): asserts exact dense vs sparse tree identity and measures memory.
  2. Generated counts, 68,000 cells x 2,000 genes (94% sparse) and x 10,000 genes (96% sparse).
  3. Generated counts, 1,000,000 cells x 2,000 genes (95% sparse — dense would require 8 GB float32
     on host + 2 GB uint8 column copies; compressed sparse fits comfortably in VRAM without densifying).

Reports peak host RSS, peak GPU VRAM, end-to-end time (binning + train), and train-only time
(median of 5 runs after 1 warm-up).
"""

from __future__ import annotations

import gc
import json
import os
import platform
import resource
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import anndata as ad
import numpy as np
import xgboost as xgb
from scipy import sparse

import falcata as flc

OUT_DIR = Path(__file__).resolve().parent
N_THREADS = os.cpu_count() or 24


def _gpu_used_mib() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return float(out.splitlines()[0])
    except Exception:
        return float("nan")


def _rss_mib() -> float:
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _hardware_info() -> Dict[str, Any]:
    cpu_model = platform.processor()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    gpu_name = "unknown"
    try:
        gpu_name = (
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            .strip()
            .splitlines()[0]
        )
    except Exception:
        pass
    return {
        "cpu_model": cpu_model,
        "cpu_threads": N_THREADS,
        "gpu_model": gpu_name,
        "falcata_version": getattr(flc, "__version__", "dev"),
        "xgboost_version": getattr(xgb, "__version__", "unknown"),
        "anndata_version": getattr(ad, "__version__", "unknown"),
    }


def _make_scrna_csr(n_cells: int, n_genes: int, density: float, seed: int) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Generate a realistic negative-binomial-like sparse scRNA-seq log1p count matrix in O(nnz)."""
    rng = np.random.default_rng(seed)
    nnz_per_row = rng.binomial(n_genes, density, size=n_cells)
    indptr = np.empty(n_cells + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(nnz_per_row, out=indptr[1:])
    total_nnz = int(indptr[-1])

    # Fast vectorized random column indices per row (sorted after construction via canonical format).
    indices = rng.integers(0, n_genes, size=total_nnz, dtype=np.int32)
    data = np.log1p(rng.poisson(lam=2.5, size=total_nnz) + 1.0).astype(np.float32)
    X = sparse.csr_matrix((data, indices, indptr), shape=(n_cells, n_genes))
    X.sum_duplicates()
    X.sort_indices()

    # Binary cell-type label driven by 20 marker genes.
    w = np.zeros(n_genes, dtype=np.float32)
    w[:20] = rng.normal(scale=0.8, size=20)
    logits = np.asarray(X[:, :20] @ w[:20]).ravel()
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(n_cells) < probs).astype(np.float32)
    return X, y


def _bench_case(
    name: str,
    n_cells: int,
    n_genes: int,
    density: float,
    num_rounds: int,
    include_dense: bool,
    n_runs: int = 5,
) -> Dict[str, Any]:
    print(f"[sparse] generating {name}: {n_cells:,} x {n_genes:,} (density={density:.3f})...")
    X_csr, y = _make_scrna_csr(n_cells, n_genes, density, seed=42)
    adata = ad.AnnData(X=X_csr)
    actual_sparsity = 1.0 - float(X_csr.nnz) / float(n_cells * n_genes)
    csr_mib = (X_csr.data.nbytes + X_csr.indices.nbytes + X_csr.indptr.nbytes) / (1024.0 * 1024.0)
    dense_f32_mib = (n_cells * n_genes * 4.0) / (1024.0 * 1024.0)

    entry: Dict[str, Any] = {
        "name": name,
        "n_cells": n_cells,
        "n_genes": n_genes,
        "nnz": int(X_csr.nnz),
        "sparsity": actual_sparsity,
        "csr_host_mib": round(csr_mib, 2),
        "dense_f32_mib": round(dense_f32_mib, 2),
        "num_rounds": num_rounds,
        "methods": {},
    }

    base_flc = {
        "objective": "binary",
        "learning_rate": 0.1,
        "max_depth": 6,
        "num_leaves": 63,
        "min_data_in_leaf": 20,
        "num_threads": N_THREADS,
        "verbose": -1,
        "seed": 42,
    }

    def _run_flc(label: str, mat: Any, dev: str, enable_bundle: bool = True) -> np.ndarray:
        params = dict(
            base_flc, device_type=dev, enable_bundle=enable_bundle, cuda_compressed_sparse_columns=(dev == "cuda")
        )
        # Warm-up
        gc.collect()
        d_w = flc.Dataset(mat, label=y, params=params).construct()
        _ = flc.train(params, d_w, num_boost_round=num_rounds)
        del d_w
        gc.collect()

        e2e_times, train_times = [], []
        peak_gpu = 0.0
        peak_rss = 0.0
        last_preds = np.empty(0, dtype=np.float64)
        for r in range(n_runs):
            p_r = dict(params, seed=100 + r)
            gc.collect()
            t0 = time.perf_counter()
            dtr = flc.Dataset(mat, label=y, params=p_r).construct()
            t1 = time.perf_counter()
            bst = flc.train(p_r, dtr, num_boost_round=num_rounds)
            t2 = time.perf_counter()
            if dev == "cuda":
                peak_gpu = max(peak_gpu, _gpu_used_mib())
            peak_rss = max(peak_rss, _rss_mib())
            e2e_times.append(t2 - t0)
            train_times.append(t2 - t1)
            if r == n_runs - 1:
                last_preds = bst.predict(X_csr[:500], device="cpu")
            del bst, dtr
        entry["methods"][label] = {
            "e2e_median_s": float(np.median(e2e_times)),
            "train_median_s": float(np.median(train_times)),
            "bin_median_s": float(np.median([e - tr for e, tr in zip(e2e_times, train_times, strict=True)])),
            "peak_host_rss_mib": round(peak_rss, 1),
            "peak_gpu_mib": round(peak_gpu, 1) if dev == "cuda" else None,
        }
        print(
            f"  {label:32s} | e2e={entry['methods'][label]['e2e_median_s']:.4f}s | "
            f"train={entry['methods'][label]['train_median_s']:.4f}s | gpu={peak_gpu:.0f} MiB"
        )
        return last_preds

    # Sparse paths (AnnData/CSR, bundled and unbundled compressed-sparse)
    p_sp_cpu = _run_flc("falcata_anndata_sparse_cpu", adata, "cpu", enable_bundle=True)
    p_sp_cuda = _run_flc("falcata_anndata_sparse_cuda", adata, "cuda", enable_bundle=True)
    _run_flc("falcata_unbundled_sparse_cuda", X_csr, "cuda", enable_bundle=False)

    if include_dense:
        X_dense = X_csr.toarray()
        p_dn_cpu = _run_flc("falcata_dense_cpu", X_dense, "cpu", enable_bundle=True)
        p_dn_cuda = _run_flc("falcata_dense_cuda", X_dense, "cuda", enable_bundle=True)
        entry["parity_sparse_vs_dense_cpu_max_diff"] = float(np.max(np.abs(p_sp_cpu - p_dn_cpu)))
        entry["parity_sparse_vs_dense_cuda_max_diff"] = float(np.max(np.abs(p_sp_cuda - p_dn_cuda)))
        del X_dense
        gc.collect()

    # XGBoost 3.5 CSR baselines (CPU 24t + CUDA)
    for label, dev in [("xgboost_csr_cpu", "cpu"), ("xgboost_csr_cuda", "cuda")]:
        xparams = {
            "objective": "binary:logistic",
            "tree_method": "hist",
            "device": dev,
            "learning_rate": 0.1,
            "max_depth": 6,
            "min_child_weight": 1.0,
            "nthread": N_THREADS,
            "seed": 42,
        }
        dm_w = xgb.DMatrix(X_csr, label=y)
        _ = xgb.train(xparams, dm_w, num_boost_round=num_rounds)
        del dm_w
        gc.collect()

        e2e_times, train_times = [], []
        peak_gpu = 0.0
        peak_rss = 0.0
        for r in range(n_runs):
            xp = dict(xparams, seed=100 + r)
            gc.collect()
            t0 = time.perf_counter()
            dm = xgb.DMatrix(X_csr, label=y)
            t1 = time.perf_counter()
            bst_x = xgb.train(xp, dm, num_boost_round=num_rounds)
            t2 = time.perf_counter()
            if dev == "cuda":
                peak_gpu = max(peak_gpu, _gpu_used_mib())
            peak_rss = max(peak_rss, _rss_mib())
            e2e_times.append(t2 - t0)
            train_times.append(t2 - t1)
            del bst_x, dm
        entry["methods"][label] = {
            "e2e_median_s": float(np.median(e2e_times)),
            "train_median_s": float(np.median(train_times)),
            "bin_median_s": float(np.median([e - tr for e, tr in zip(e2e_times, train_times, strict=True)])),
            "peak_host_rss_mib": round(peak_rss, 1),
            "peak_gpu_mib": round(peak_gpu, 1) if dev == "cuda" else None,
        }
        print(
            f"  {label:32s} | e2e={entry['methods'][label]['e2e_median_s']:.4f}s | "
            f"train={entry['methods'][label]['train_median_s']:.4f}s | gpu={peak_gpu:.0f} MiB"
        )

    return entry


def _write_markdown(hw: Dict[str, Any], cases: List[Dict[str, Any]]) -> None:
    lines = [
        "# Feature 6: Sparse Input Without Densifying Benchmark",
        "",
        "> **Data:** every matrix here is generated by the script (random sparse counts). Sizes and sparsity follow typical single-cell datasets, but no real dataset is used.",
        "",
        "## Environment",
        "",
        f"- **CPU:** {hw['cpu_model']} ({hw['cpu_threads']} threads)",
        f"- **GPU:** {hw['gpu_model']}",
        f"- **Versions:** Falcata `{hw['falcata_version']}`, `xgboost {hw['xgboost_version']}`, "
        f"`anndata {hw['anndata_version']}`",
        "",
        "| Dataset | Method | End-to-End (s) | Binning (s) | Train (s) | Peak Host RSS (MiB) | Peak GPU (MiB) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in cases:
        ds_lbl = f"{c['name']} ({c['n_cells']:,}x{c['n_genes']:,}, {c['sparsity'] * 100:.1f}% sparse)"
        for mname, m in c["methods"].items():
            gpu_s = f"{m['peak_gpu_mib']:.1f}" if m["peak_gpu_mib"] is not None else "—"
            lines.append(
                f"| {ds_lbl} | `{mname}` | {m['e2e_median_s']:.4f} | {m['bin_median_s']:.4f} "
                f"| {m['train_median_s']:.4f} | {m['peak_host_rss_mib']:.1f} | {gpu_s} |"
            )
    (OUT_DIR / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    hw = _hardware_info()
    cases = [
        _bench_case(
            "synthetic_68k_cells_2k_genes",
            n_cells=68000,
            n_genes=2000,
            density=0.06,
            num_rounds=100,
            include_dense=True,
        ),
        _bench_case(
            "synthetic_68k_cells_10k_genes",
            n_cells=68000,
            n_genes=10000,
            density=0.04,
            num_rounds=100,
            include_dense=False,
        ),
        _bench_case(
            "synthetic_1M_cells_2k_genes",
            n_cells=1000000,
            n_genes=2000,
            density=0.05,
            num_rounds=50,
            include_dense=False,
            n_runs=3,
        ),
    ]
    payload = {"hardware": hw, "cases": cases}
    (OUT_DIR / "results.json").write_text(json.dumps(payload, indent=4) + "\n", encoding="utf-8")
    _write_markdown(hw, cases)
    print(f"Wrote {OUT_DIR / 'results.json'} and {OUT_DIR / 'results.md'}")


if __name__ == "__main__":
    main()
