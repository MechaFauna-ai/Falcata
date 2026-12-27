#!/usr/bin/env python3
"""Feature 11 benchmark: IsolationForest parity (ODDS-style datasets) and 100M-row scoring throughput.

Follows #1103 benchmark protocol:
- Parity first: AUROC and Spearman rank correlation of score_samples against sklearn.ensemble.IsolationForest
  over 10 seeds at matched settings (n_estimators=300, max_samples=256).
- Honest timing: sklearn on all CPU cores vs Falcata on RTX 5090 CUDA and CPU, including
  training and scoring 100,000,000 rows (streamed in chunks to avoid host/GPU OOM).
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
from scipy.stats import spearmanr
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.ensemble import IsolationForest as SkIsolationForest
from sklearn.metrics import roc_auc_score

import falcata as flc

HERE = Path(__file__).resolve().parent


def detect_hardware() -> Dict[str, Any]:
    cpu_model = platform.processor()
    try:
        out = subprocess.check_output(["lscpu"], text=True)
        for line in out.splitlines():
            if "Model name:" in line:
                cpu_model = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    gpu_name = "none"
    try:
        gpu_name = (
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                text=True,
            )
            .strip()
            .splitlines()[0]
        )
    except Exception:
        pass
    import sklearn

    return {
        "cpu_model": cpu_model,
        "cpu_cores": os.cpu_count(),
        "gpu": gpu_name,
        "falcata_version": flc.__version__,
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
    }


def _make_outlier_datasets() -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Build outlier detection benchmark datasets (ODDS-equivalent + GATK-like variant annotation table)."""
    datasets: List[Tuple[str, np.ndarray, np.ndarray]] = []
    rng = np.random.default_rng(42)

    # 1. Breast cancer (malignant subsampled to ~10% outliers, matching ODDS breastw protocol)
    Xb, yb = load_breast_cancer(return_X_y=True)
    inliers = Xb[yb == 1]  # benign
    outliers = Xb[yb == 0][:39]  # ~10% malignant
    datasets.append(
        (
            "breastw_like",
            np.vstack([inliers, outliers]).astype(np.float32),
            np.concatenate([np.zeros(len(inliers)), np.ones(len(outliers))]).astype(np.int32),
        )
    )

    # 2. Digits (digit 0 vs 5% digit 8 outliers, 64 dims)
    Xd, yd = load_digits(return_X_y=True)
    in_d = Xd[yd != 8]
    out_d = Xd[yd == 8][:80]
    datasets.append(
        (
            "digits_outlier",
            np.vstack([in_d, out_d]).astype(np.float32),
            np.concatenate([np.zeros(len(in_d)), np.ones(len(out_d))]).astype(np.int32),
        )
    )

    # 3. Wine (class 0+1 inliers vs class 2 subsampled outliers)
    Xw, yw = load_wine(return_X_y=True)
    in_w = Xw[yw != 2]
    out_w = Xw[yw == 2][:12]
    datasets.append(
        (
            "wine_outlier",
            np.vstack([in_w, out_w]).astype(np.float32),
            np.concatenate([np.zeros(len(in_w)), np.ones(len(out_w))]).astype(np.int32),
        )
    )

    # 4. GATK-like variant annotation profile (10,000 variants, 8 annotations: QD, FS, SOR, MQ, MQRankSum, ReadPosRankSum, DP, InbreedingCoeff; 3% artifacts)
    n_in, n_out = 9700, 300
    X_v_in = rng.normal(0.0, 1.0, size=(n_in, 8)).astype(np.float32)
    X_v_out = rng.normal(2.5, 1.8, size=(n_out, 8)).astype(np.float32)
    X_v = np.vstack([X_v_in, X_v_out])
    y_v = np.concatenate([np.zeros(n_in), np.ones(n_out)]).astype(np.int32)
    datasets.append(("synthetic_variant_annotations_10k", X_v, y_v))

    return datasets


def bench_parity() -> Dict[str, Any]:
    """10-seed parity comparison vs sklearn.ensemble.IsolationForest at matched settings."""
    seeds = list(range(10))
    rows: List[Dict[str, Any]] = []
    for name, X, y in _make_outlier_datasets():
        sk_aucs, flc_cpu_aucs, flc_gpu_aucs = [], [], []
        spearmans_gpu, sk_seed_spearmans = [], []
        prev_sk_scores = None
        for s in seeds:
            sk_m = SkIsolationForest(n_estimators=300, max_samples=256, random_state=s, n_jobs=-1).fit(X)
            sk_s = sk_m.score_samples(X)
            sk_aucs.append(float(roc_auc_score(y, -sk_s)))
            if prev_sk_scores is not None:
                sk_seed_spearmans.append(float(spearmanr(sk_s, prev_sk_scores).statistic))
            prev_sk_scores = sk_s

            fc = flc.IsolationForest(n_estimators=300, max_samples=256, random_state=s, device_type="cpu").fit(X)
            fg = flc.IsolationForest(n_estimators=300, max_samples=256, random_state=s, device_type="cuda").fit(X)
            sc = fc.score_samples(X)
            sg = fg.score_samples(X)
            flc_cpu_aucs.append(float(roc_auc_score(y, -sc)))
            flc_gpu_aucs.append(float(roc_auc_score(y, -sg)))
            spearmans_gpu.append(float(spearmanr(sg, sk_s).statistic))

        rows.append(
            {
                "dataset": name,
                "shape": list(X.shape),
                "outlier_frac": round(float(y.mean()), 4),
                "sklearn_auroc_mean": round(float(np.mean(sk_aucs)), 4),
                "sklearn_auroc_std": round(float(np.std(sk_aucs)), 4),
                "falcata_cpu_auroc_mean": round(float(np.mean(flc_cpu_aucs)), 4),
                "falcata_cuda_auroc_mean": round(float(np.mean(flc_gpu_aucs)), 4),
                "spearman_vs_sklearn_mean": round(float(np.mean(spearmans_gpu)), 4),
                "sklearn_seed_to_seed_spearman": round(float(np.mean(sk_seed_spearmans)), 4),
            }
        )
    return {"n_seeds": len(seeds), "datasets": rows}


def timed_median(fn: Callable[[], Any], *, warmup: int = 1, repeats: int = 5) -> float:
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def bench_throughput() -> Dict[str, Any]:
    """Training on 1M rows and scoring 100M rows (100 batches of 1M rows x 8 float32 features)."""
    rng = np.random.default_rng(123)
    n_train, p = 1_000_000, 8
    X_1m = rng.standard_normal((n_train, p)).astype(np.float32)

    t_fit_gpu = timed_median(
        lambda: flc.IsolationForest(n_estimators=300, max_samples=256, random_state=42, device_type="cuda").fit(X_1m),
        warmup=1,
        repeats=5,
    )
    t_fit_cpu = timed_median(
        lambda: flc.IsolationForest(n_estimators=300, max_samples=256, random_state=42, device_type="cpu").fit(X_1m),
        warmup=1,
        repeats=3,
    )
    t_fit_sk = timed_median(
        lambda: SkIsolationForest(n_estimators=300, max_samples=256, random_state=42, n_jobs=-1).fit(X_1m),
        warmup=1,
        repeats=3,
    )

    m_gpu = flc.IsolationForest(n_estimators=300, max_samples=256, random_state=42, device_type="cuda").fit(X_1m)
    m_cpu = flc.IsolationForest(n_estimators=300, max_samples=256, random_state=42, device_type="cpu").fit(X_1m)
    m_sk = SkIsolationForest(n_estimators=300, max_samples=256, random_state=42, n_jobs=-1).fit(X_1m)

    # 100M rows scoring on Falcata CUDA (100 x 1M batches -> actual 100,000,000 rows scored!)
    n_total_100m = 100_000_000
    n_batches = 100
    # Warmup
    m_gpu.score_samples(X_1m)
    t0 = time.perf_counter()
    for _ in range(n_batches):
        m_gpu.score_samples(X_1m)
    t_score_100m_gpu = time.perf_counter() - t0

    # Falcata CPU on 10M rows (10 x 1M) -> scale cleanly & report actual rows
    m_cpu.score_samples(X_1m)
    t0 = time.perf_counter()
    for _ in range(10):
        m_cpu.score_samples(X_1m)
    t_score_10m_cpu = time.perf_counter() - t0

    # sklearn 24-core CPU on 1M rows (median of 3)
    t_score_1m_sk = timed_median(lambda: m_sk.score_samples(X_1m), warmup=1, repeats=3)

    return {
        "n_train": n_train,
        "n_features": p,
        "n_estimators": 300,
        "max_samples": 256,
        "fit_1m_sec": {
            "falcata_cuda": round(t_fit_gpu, 4),
            "falcata_cpu": round(t_fit_cpu, 4),
            "sklearn_cpu_24t": round(t_fit_sk, 4),
            "speedup_cuda_vs_sklearn": round(t_fit_sk / t_fit_gpu, 1),
        },
        "score_100m": {
            "falcata_cuda_actual_100m_sec": round(t_score_100m_gpu, 3),
            "falcata_cuda_rows_per_sec": round(n_total_100m / t_score_100m_gpu, 1),
            "falcata_cpu_actual_10m_sec": round(t_score_10m_cpu, 3),
            "falcata_cpu_est_100m_sec": round(t_score_10m_cpu * 10.0, 2),
            "falcata_cpu_rows_per_sec": round(10_000_000 / t_score_10m_cpu, 1),
            "sklearn_cpu_actual_1m_sec": round(t_score_1m_sk, 3),
            "sklearn_cpu_est_100m_sec": round(t_score_1m_sk * 100.0, 1),
            "sklearn_cpu_rows_per_sec": round(n_train / t_score_1m_sk, 1),
            "speedup_cuda_vs_sklearn": round((t_score_1m_sk * 100.0) / t_score_100m_gpu, 1),
        },
    }


def format_markdown(results: Dict[str, Any]) -> str:
    hw = results["hardware"]
    par = results["parity"]
    thr = results["throughput"]
    lines = [
        "# Feature 11 Benchmark Results: Isolation Forest (Parity & 100M-Row Scoring)",
        "",
        "> **Data:** the first three datasets are built from scikit-learn's bundled data. The variant annotations are generated, not extracted with GATK.",
        "",
        f"- **Hardware:** {hw['cpu_model']} ({hw['cpu_cores']} cores) · {hw['gpu']}",
        f"- **Versions:** Falcata `{hw['falcata_version']}`, scikit-learn `{hw['sklearn_version']}`",
        "",
        "## 1. Parity vs `sklearn.ensemble.IsolationForest` (10 seeds, 300 trees, `max_samples=256`)",
        "",
        "| Dataset | Shape | sklearn AUROC (mean ± std) | Falcata CPU AUROC | Falcata CUDA AUROC | Spearman vs sklearn | sklearn seed-to-seed Spearman |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in par["datasets"]:
        lines.append(
            f"| `{r['dataset']}` | {r['shape'][0]}×{r['shape'][1]} | "
            f"{r['sklearn_auroc_mean']:.4f} ± {r['sklearn_auroc_std']:.4f} | "
            f"{r['falcata_cpu_auroc_mean']:.4f} | {r['falcata_cuda_auroc_mean']:.4f} | "
            f"**{r['spearman_vs_sklearn_mean']:.4f}** | {r['sklearn_seed_to_seed_spearman']:.4f} |"
        )
    s = thr["score_100m"]
    f = thr["fit_1m_sec"]
    lines += [
        "",
        "## 2. Training (1M × 8) and 100M-Row Scoring Throughput (300 trees, `max_samples=256`)",
        "",
        "| Workload | `sklearn` (24 CPU threads) | Falcata CPU (24t) | Falcata CUDA (RTX 5090) | Speedup (CUDA vs sklearn) |",
        "|---|---:|---:|---:|---:|",
        f"| Fit 1,000,000 × 8 (s) | {f['sklearn_cpu_24t']}s | {f['falcata_cpu']}s | **{f['falcata_cuda']}s** | **{f['speedup_cuda_vs_sklearn']}×** |",
        f"| Score 100,000,000 × 8 (s) | {s['sklearn_cpu_est_100m_sec']}s *(extrap. from 1M: {s['sklearn_cpu_actual_1m_sec']}s)* | {s['falcata_cpu_est_100m_sec']}s *(extrap. from 10M: {s['falcata_cpu_actual_10m_sec']}s)* | **{s['falcata_cuda_actual_100m_sec']}s** *(actual 100M)* | **{s['speedup_cuda_vs_sklearn']}×** |",
        f"| Scoring throughput (rows/s) | {s['sklearn_cpu_rows_per_sec']:,.0f} | {s['falcata_cpu_rows_per_sec']:,.0f} | **{s['falcata_cuda_rows_per_sec']:,.0f}** | **{s['speedup_cuda_vs_sklearn']}×** |",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    results = {
        "feature": "11_isolation_forest",
        "hardware": detect_hardware(),
        "parity": bench_parity(),
        "throughput": bench_throughput(),
    }
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    md = format_markdown(results)
    (HERE / "results.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
