#!/usr/bin/env python3
# coding: utf-8
"""Benchmark for Feature 4: missForest / missRanger chained imputation (10%, 20%, 30% MCAR + wide omics)."""

import json
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.ensemble import RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

import falcata as flc

OUT_DIR = Path(__file__).resolve().parent
N_THREADS = os.cpu_count() or 24


def _gpu_name() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True, timeout=5
        ).strip()
        return out.splitlines()[0] if out else "none"
    except Exception:
        return "none"


def _cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def _nrmse(true_arr: np.ndarray, imp_arr: np.ndarray, mask: np.ndarray) -> float:
    t = true_arr[mask].astype(np.float64)
    p = imp_arr[mask].astype(np.float64)
    var = float(np.var(true_arr[mask]))
    return float(np.sqrt(np.mean((t - p) ** 2) / max(var, 1e-12)))


def main() -> None:
    print(f"Hardware: CPU={_cpu_name()} ({N_THREADS} threads), GPU={_gpu_name()}")
    records = []

    # Warm up CUDA
    rng_w = np.random.default_rng(0)
    Xw = rng_w.normal(size=(64, 8)).astype(np.float32)
    Xw[rng_w.random(Xw.shape) < 0.1] = np.nan
    flc.impute.missforest(Xw, max_iter=2, n_estimators=20, device="cuda")

    # 1. missForest paper protocol: 10%, 20%, 30% MCAR on Iris & Breast Cancer
    datasets = [
        ("iris_150x4", load_iris().data.astype(np.float32)),
        ("breast_cancer_569x30", load_breast_cancer().data.astype(np.float32)),
    ]

    for ds_name, X_true in datasets:
        for mcar_pct in (10, 20, 30):
            rng = np.random.default_rng(100 + mcar_pct)
            mask = rng.random(X_true.shape) < (mcar_pct / 100.0)
            X_miss = X_true.copy()
            X_miss[mask] = np.nan

            # Baseline: sklearn IterativeImputer(RandomForestRegressor(n_estimators=100, n_jobs=N_THREADS))
            t_sk_runs = []
            sk_nrmse = float("nan")
            for run in range(3):
                t0 = time.perf_counter()
                imp_sk = IterativeImputer(
                    estimator=RandomForestRegressor(n_estimators=100, max_depth=8, n_jobs=N_THREADS, random_state=42),
                    max_iter=5,
                    random_state=42,
                )
                X_sk = imp_sk.fit_transform(X_miss)
                t_sk_runs.append(time.perf_counter() - t0)
                if run == 0:
                    sk_nrmse = _nrmse(X_true, X_sk, mask)
            t_sk = float(statistics.median(t_sk_runs))

            for mode in ("jacobi", "sequential"):
                for dev in ("cpu", "cuda"):
                    if mode == "sequential" and dev == "cuda":
                        continue
                    times = []
                    res = None
                    for _ in range(3):
                        t0 = time.perf_counter()
                        res = flc.impute.missforest(
                            X_miss,
                            max_iter=5,
                            n_estimators=100,
                            max_depth=8,
                            mode=mode,
                            seed=42,
                            device=dev,
                            num_threads=N_THREADS,
                        )
                        times.append(time.perf_counter() - t0)
                    assert isinstance(res, flc.impute.MissForestResult)
                    err = _nrmse(X_true, res.X_imputed, mask)
                    t_med = float(statistics.median(times))
                    rec = {
                        "dataset": ds_name,
                        "mcar_pct": mcar_pct,
                        "method": f"falcata_{mode}_{dev}",
                        "nrmse": err,
                        "oob_nrmse": res.oob_nrmse,
                        "time_s": t_med,
                        "sklearn_rf_nrmse": sk_nrmse,
                        "sklearn_rf_time_s": t_sk,
                        "speedup_vs_sklearn": t_sk / max(t_med, 1e-9),
                    }
                    records.append(rec)
                    print(json.dumps(rec))

    # 2. Wide omics matrix (500 samples x 500 correlated expression features, 15% MCAR)
    rng_o = np.random.default_rng(2026)
    n_o, p_o = 500, 500
    latents = rng_o.normal(size=(n_o, 25)).astype(np.float32)
    loadings = rng_o.normal(size=(25, p_o)).astype(np.float32)
    X_omics = (latents @ loadings + 0.5 * rng_o.normal(size=(n_o, p_o))).astype(np.float32)
    mask_o = rng_o.random(X_omics.shape) < 0.15
    X_omics_miss = X_omics.copy()
    X_omics_miss[mask_o] = np.nan

    print("\n=== wide_omics_500x500 (15% MCAR, 100 trees, max_iter=3) ===")
    for dev in ("cpu", "cuda"):
        t0 = time.perf_counter()
        res_o = flc.impute.missforest(
            X_omics_miss,
            max_iter=3,
            n_estimators=100,
            max_depth=6,
            mode="jacobi",
            seed=42,
            device=dev,
            num_threads=N_THREADS,
        )
        t_o = time.perf_counter() - t0
        assert isinstance(res_o, flc.impute.MissForestResult)
        err_o = _nrmse(X_omics, res_o.X_imputed, mask_o)
        rec_o = {
            "dataset": "wide_omics_500x500",
            "mcar_pct": 15,
            "method": f"falcata_jacobi_{dev}",
            "nrmse": err_o,
            "oob_nrmse": res_o.oob_nrmse,
            "time_s": t_o,
        }
        records.append(rec_o)
        print(json.dumps(rec_o))

    payload = {
        "feature": "missforest_imputation",
        "hardware": {"cpu": _cpu_name(), "cpu_threads": N_THREADS, "gpu": _gpu_name()},
        "reference": {"package": "scikit-learn IterativeImputer(RandomForestRegressor)", "version": "1.9.1"},
        "records": records,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Feature 4 Benchmark: Chained-Forest Imputation (`falcata.impute.missforest`)",
        "",
        f"- **CPU**: `{_cpu_name()}` ({N_THREADS} threads)",
        f"- **GPU**: `{_gpu_name()}`",
        "",
        "| Dataset | MCAR | Method | NRMSE | Ref NRMSE | Time (s) | Ref Time (s) | Speedup |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in records:
        rn = f"{r['sklearn_rf_nrmse']:.4f}" if "sklearn_rf_nrmse" in r else "—"
        rt = f"{r['sklearn_rf_time_s']:.3f}" if "sklearn_rf_time_s" in r else "—"
        sp = f"**{r['speedup_vs_sklearn']:.2f}x**" if "speedup_vs_sklearn" in r else "—"
        lines.append(
            f"| `{r['dataset']}` | {r['mcar_pct']}% | `{r['method']}` | {r['nrmse']:.4f} | {rn} | {r['time_s']:.3f} | {rt} | {sp} |"
        )
    (OUT_DIR / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT_DIR / 'results.json'} and {OUT_DIR / 'results.md'}")


if __name__ == "__main__":
    main()
