#!/usr/bin/env python3
# coding: utf-8
"""Benchmark for Feature 10: scDblFinder iterative doublet scoring (Falcata CPU/CUDA vs XGBoost)."""

import json
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score
from sklearn.neighbors import NearestNeighbors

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


def _sim_dataset(n_cells: int, dbr: float, n_clusters: int, seed: int):
    rng = np.random.default_rng(seed)
    n_pcs = 20
    n_dbl = int(round(n_cells * dbr))
    n_sing = n_cells - n_dbl
    centers = rng.normal(scale=3.0, size=(n_clusters, n_pcs)).astype(np.float32)
    c_ids = rng.integers(0, n_clusters, size=n_sing)
    X_sing = centers[c_ids] + rng.normal(scale=0.95, size=(n_sing, n_pcs)).astype(np.float32)
    p1 = rng.integers(0, n_sing, size=n_dbl)
    p2 = rng.integers(0, n_sing, size=n_dbl)
    w = rng.uniform(0.3, 0.7, size=(n_dbl, 1)).astype(np.float32)
    X_dbl = w * X_sing[p1] + (1.0 - w) * X_sing[p2]
    X_real = np.vstack([X_sing, X_dbl])
    y_real = np.concatenate([np.zeros(n_sing, dtype=np.int32), np.ones(n_dbl, dtype=np.int32)])
    return X_real, y_real


def _prep_knn_features(X_real: np.ndarray, seed: int):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n_art = min(len(X_real), max(1000, len(X_real) // 2))
    a1 = rng.integers(0, len(X_real), size=n_art)
    a2 = rng.integers(0, len(X_real), size=n_art)
    X_art = 0.5 * (X_real[a1] + X_real[a2])
    X_all = np.vstack([X_real, X_art])
    is_art = np.concatenate([np.zeros(len(X_real), dtype=np.int32), np.ones(n_art, dtype=np.int32)])
    nn = NearestNeighbors(n_neighbors=41, n_jobs=N_THREADS).fit(X_all)
    dists, idxs = nn.kneighbors(X_all)
    feats = [X_all]
    for k in (10, 20, 40):
        nbr_art = is_art[idxs[:, 1 : k + 1]]
        ratio = nbr_art.mean(axis=1, keepdims=True).astype(np.float32)
        w_inv = 1.0 / (dists[:, 1 : k + 1] + 1e-3)
        w_ratio = ((nbr_art * w_inv).sum(axis=1, keepdims=True) / w_inv.sum(axis=1, keepdims=True)).astype(np.float32)
        feats.extend([ratio, w_ratio])
    F = np.hstack(feats).astype(np.float32)
    return F, is_art, time.perf_counter() - t0


def _boost_loop(F: np.ndarray, is_art: np.ndarray, engine: str, device: str, seed: int):
    n_real = int((is_art == 0).sum())
    keep = np.ones(len(F), dtype=bool)
    scores = np.zeros(len(F), dtype=np.float64)
    t0 = time.perf_counter()
    for _ in range(3):
        X_tr, y_tr = F[keep], is_art[keep]
        if engine == "falcata":
            params = {
                "objective": "binary",
                "metric": "binary_logloss",
                "max_depth": 4,
                "num_leaves": 16,
                "learning_rate": 0.3,
                "bagging_fraction": 0.75,
                "bagging_freq": 1,
                "min_data_in_leaf": 5,
                "num_threads": N_THREADS,
                "device_type": device,
                "seed": seed,
                "verbose": -1,
            }
            dtr = flc.Dataset(X_tr, label=y_tr, params={"device_type": device})
            bst = flc.train(params, dtr, num_boost_round=50)
            scores = np.asarray(bst.predict(F, device="cpu"), dtype=np.float64)
        else:
            dtr = xgb.DMatrix(X_tr, label=y_tr)
            bst = xgb.train(
                {
                    "objective": "binary:logistic",
                    "eval_metric": "logloss",
                    "max_depth": 4,
                    "eta": 0.3,
                    "subsample": 0.75,
                    "tree_method": "hist",
                    "device": device,
                    "nthread": N_THREADS,
                    "seed": seed,
                },
                dtr,
                num_boost_round=50,
            )
            scores = np.asarray(bst.predict(xgb.DMatrix(F)), dtype=np.float64)
        th = float(np.quantile(scores[:n_real], 0.90))
        keep = np.ones(len(F), dtype=bool)
        keep[:n_real] = scores[:n_real] < th
    return scores[:n_real], time.perf_counter() - t0


def main() -> None:
    print(f"Hardware: CPU={_cpu_name()} ({N_THREADS} threads), GPU={_gpu_name()}")
    # Warm up CUDA
    X0, _ = _sim_dataset(1000, 0.08, 5, seed=0)
    F0, a0, _ = _prep_knn_features(X0, seed=0)
    _boost_loop(F0, a0, "falcata", "cuda", seed=0)
    _boost_loop(F0, a0, "xgboost", "cuda", seed=0)

    configs = [
        ("sc_3k_pbmc_like", 3000, 0.08, 6, 10),
        ("sc_15k_atlas_like", 15000, 0.10, 10, 20),
        ("sc_50k_large_like", 50000, 0.10, 12, 30),
    ]
    records = []
    for name, n_cells, dbr, n_clust, seed in configs:
        X_real, y_real = _sim_dataset(n_cells, dbr, n_clust, seed)
        F, is_art, t_knn = _prep_knn_features(X_real, seed)
        print(f"\n=== {name} (n_real={n_cells}, total_with_art={len(F)}, knn_time={t_knn:.3f}s) ===")
        for eng, dev in (("xgboost", "cpu"), ("xgboost", "cuda"), ("falcata", "cpu"), ("falcata", "cuda")):
            times = []
            auprc = float("nan")
            for run in range(5):
                sc, tb = _boost_loop(F, is_art, eng, dev, seed=42 + run)
                times.append(tb)
                if run == 0:
                    auprc = float(average_precision_score(y_real, sc))
            t_b = float(statistics.median(times))
            rec = {
                "dataset": name,
                "n_real": n_cells,
                "method": f"{eng}_{dev}",
                "auprc": auprc,
                "boost_time_s": t_b,
                "knn_time_s": t_knn,
                "e2e_time_s": t_knn + t_b,
                "boost_share_pct": 100.0 * t_b / max(t_knn + t_b, 1e-9),
            }
            records.append(rec)
            print(json.dumps(rec))

    payload = {
        "feature": "scdblfinder_engine_swap",
        "hardware": {"cpu": _cpu_name(), "cpu_threads": N_THREADS, "gpu": _gpu_name()},
        "reference": {"package": "xgboost", "version": xgb.__version__},
        "records": records,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Feature 10 Benchmark: `scDblFinder` Doublet Detection Engine Swap",
        "",
        "> **Data:** every dataset here is simulated by the script, not one of the 16 labelled datasets of Xi and Li (2021).",
        "",
        f"- **CPU**: `{_cpu_name()}` ({N_THREADS} threads)",
        f"- **GPU**: `{_gpu_name()}`",
        f"- **Reference**: `xgboost` `{xgb.__version__}`",
        "",
        "| Dataset | Method | AUPRC | Boost Time (s) | kNN Prep (s) | End-to-End (s) | Boost Share |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in records:
        lines.append(
            f"| `{r['dataset']}` | `{r['method']}` | {r['auprc']:.4f} | {r['boost_time_s']:.4f} | "
            f"{r['knn_time_s']:.4f} | {r['e2e_time_s']:.4f} | {r['boost_share_pct']:.1f}% |"
        )
    (OUT_DIR / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT_DIR / 'results.json'} and {OUT_DIR / 'results.md'}")


if __name__ == "__main__":
    main()
