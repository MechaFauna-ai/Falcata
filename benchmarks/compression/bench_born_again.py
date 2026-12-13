#!/usr/bin/env python3
# coding: utf-8
"""Comprehensive benchmark for Born-Again Tree Ensembles (Vidal & Schiffer, ICML 2020).

Measures:
  1. Individual RF & GBDT models across real datasets (Breast Cancer, Wine, California Housing,
     and HIGGS / Adult slices) sweeping tree counts and depths.
  2. DiverseEnsemble (train many models -> Ridge / NN-Logistic subset selection -> Born-Again
     single compressed tree).
  3. Fit time, compression time, tree/leaf/depth reduction, exact faithfulness, single-row
     latency (N=1), and batch throughput (N=10k, N=100k).
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.datasets import fetch_california_housing, load_breast_cancer, load_wine
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

import falcata as flc


def bench_predict_ms(predict_fn: Any, X: np.ndarray, repeats: int = 15, warmup: int = 3) -> float:
    for _ in range(warmup):
        predict_fn(X)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        predict_fn(X)
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def bench_single_row_us(predict_fn: Any, x1: np.ndarray, repeats: int = 300, warmup: int = 30) -> float:
    for _ in range(warmup):
        predict_fn(x1)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        predict_fn(x1)
        times.append((time.perf_counter() - t0) * 1e6)
    return float(np.median(times))


def tile_rows(X: np.ndarray, target_n: int) -> np.ndarray:
    if X.shape[0] >= target_n:
        return np.ascontiguousarray(X[:target_n], dtype=np.float32)
    reps = (target_n + X.shape[0] - 1) // X.shape[0]
    return np.ascontiguousarray(np.tile(X, (reps, 1))[:target_n], dtype=np.float32)


def load_datasets() -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]]:
    out: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]] = {}

    X_bc, y_bc = load_breast_cancer(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_bc.astype(np.float32), y_bc.astype(np.float32), test_size=0.25, random_state=42, stratify=y_bc
    )
    out["breast_cancer"] = (X_tr, y_tr, X_te, y_te, "binary")

    X_w, y_w = load_wine(return_X_y=True)
    y_wb = (y_w == 0).astype(np.float32)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_w.astype(np.float32), y_wb, test_size=0.25, random_state=42, stratify=y_wb
    )
    out["wine_bin"] = (X_tr, y_tr, X_te, y_te, "binary")

    higgs_dir = Path("/mnt/drive2/falcata121-bench/data/cache/higgs")
    if (higgs_dir / "X_train.npy").exists():
        Xh_tr = np.load(higgs_dir / "X_train.npy", mmap_mode="r")[:50_000]
        yh_tr = np.load(higgs_dir / "y_train.npy", mmap_mode="r")[:50_000]
        Xh_te = np.load(higgs_dir / "X_test.npy", mmap_mode="r")[:100_000]
        yh_te = np.load(higgs_dir / "y_test.npy", mmap_mode="r")[:100_000]
        out["higgs_50k"] = (
            np.ascontiguousarray(Xh_tr, dtype=np.float32),
            np.ascontiguousarray(yh_tr, dtype=np.float32),
            np.ascontiguousarray(Xh_te, dtype=np.float32),
            np.ascontiguousarray(yh_te, dtype=np.float32),
            "binary",
        )

    try:
        X_cal, y_cal = fetch_california_housing(return_X_y=True)
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_cal.astype(np.float32), y_cal.astype(np.float32), test_size=0.25, random_state=42
        )
        out["california"] = (X_tr, y_tr, X_te, y_te, "regression")
    except Exception:
        pass

    return out


def run_single_model_benchmarks(
    datasets: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    configs = [
        ("breast_cancer", "rf", 5, 2, 4, "sign", "depth_leaves"),
        ("breast_cancer", "rf", 5, 2, 4, "sign", "leaves_depth"),
        ("breast_cancer", "rf", 10, 2, 4, "sign", "depth_leaves"),
        ("breast_cancer", "rf", 15, 2, 4, "sign", "heuristic"),
        ("breast_cancer", "gbdt", 5, 2, 4, "sign", "depth_leaves"),
        ("breast_cancer", "gbdt", 10, 2, 4, "sign", "depth_leaves"),
        ("breast_cancer", "gbdt", 10, 3, 6, "sign", "heuristic"),
        ("wine_bin", "rf", 7, 2, 4, "sign", "depth_leaves"),
        ("wine_bin", "gbdt", 7, 2, 4, "sign", "depth_leaves"),
        ("higgs_50k", "rf", 5, 2, 4, "sign", "depth_leaves"),
        ("higgs_50k", "gbdt", 7, 2, 4, "sign", "depth_leaves"),
        ("higgs_50k", "gbdt", 15, 2, 4, "sign", "heuristic"),
        ("higgs_50k", "rf", 25, 3, 6, "sign", "heuristic"),
        ("california", "gbdt", 5, 2, 3, "exact", "depth_leaves"),
        ("california", "gbdt", 8, 2, 3, "exact", "heuristic"),
    ]

    for ds_name, boosting, n_trees, max_depth, num_leaves, mode, obj in configs:
        if ds_name not in datasets:
            continue
        X_tr, y_tr, X_te, y_te, task = datasets[ds_name]
        params: Dict[str, Any] = {
            "boosting": boosting,
            "objective": "binary" if task == "binary" else "regression",
            "max_depth": max_depth,
            "num_leaves": num_leaves,
            "min_data_in_leaf": 15,
            "verbosity": -1,
            "seed": 42,
            "num_threads": 1,
        }
        if boosting == "rf":
            params.update({"bagging_fraction": 0.8, "bagging_freq": 1, "feature_fraction": 0.7})
        else:
            params.update({"learning_rate": 0.2, "feature_fraction": 0.8})

        t0 = time.perf_counter()
        dtrain = flc.Dataset(X_tr, label=y_tr)
        bst = flc.train(params, dtrain, num_boost_round=n_trees)
        fit_s = time.perf_counter() - t0

        comp = bst.compress(
            "born-again",
            mode=mode,
            objective=obj,
            max_dp_states=200_000,
            max_leaves=200_000,
            time_limit_s=15.0,
        )

        # Faithfulness check
        orig_te = bst.predict(X_te, num_threads=1)
        comp_te = comp.predict(X_te, num_threads=1)
        if mode == "sign":
            agreement = float(np.mean((orig_te > 0.5) == (comp_te > 0.5)))
            max_err = float(np.max(np.abs((orig_te > 0.5).astype(float) - (comp_te > 0.5).astype(float))))
            test_acc = float(accuracy_score(y_te > 0.5, comp_te > 0.5))
        else:
            agreement = float(np.allclose(orig_te, comp_te, atol=1e-6))
            max_err = float(np.max(np.abs(orig_te - comp_te)))
            test_acc = float(np.sqrt(np.mean((comp_te - y_te) ** 2)))

        # Timing: N=1 (1 thread) and N=100,000 (1 thread & 24 threads)
        X_1 = np.ascontiguousarray(X_te[:1], dtype=np.float32)
        X_100k = tile_rows(X_te, 100_000)

        orig_1_us = bench_single_row_us(lambda x, m=bst: m.predict(x, num_threads=1), X_1)
        comp_1_us = bench_single_row_us(lambda x, m=comp: m.predict(x, num_threads=1), X_1)

        orig_100k_1t_ms = bench_predict_ms(lambda x, m=bst: m.predict(x, num_threads=1), X_100k)
        comp_100k_1t_ms = bench_predict_ms(lambda x, m=comp: m.predict(x, num_threads=1), X_100k)

        orig_100k_mt_ms = bench_predict_ms(lambda x, m=bst: m.predict(x, num_threads=24), X_100k)
        comp_100k_mt_ms = bench_predict_ms(lambda x, m=comp: m.predict(x, num_threads=24), X_100k)

        row = {
            "dataset": ds_name,
            "model": f"{boosting}_T{n_trees}_d{max_depth}",
            "mode": mode,
            "objective": obj,
            "fit_s": round(fit_s, 4),
            "compress_s": round(comp.stats.compress_time_s, 4),
            "orig_trees": comp.stats.original_num_trees,
            "orig_leaves": comp.stats.original_num_leaves,
            "orig_depth": comp.stats.extra["original_max_depth"],
            "comp_leaves": comp.stats.extra["compressed_num_leaves"],
            "comp_depth": comp.stats.extra["compressed_max_depth"],
            "dp_states": comp.stats.extra["dp_states_visited"],
            "exact_opt": comp.stats.extra["exact_optimal"],
            "lossless": comp.stats.extra["lossless"],
            "agreement": agreement,
            "max_err": max_err,
            "metric": round(test_acc, 5),
            "orig_1row_us": round(orig_1_us, 2),
            "comp_1row_us": round(comp_1_us, 2),
            "speedup_1row": round(orig_1_us / max(comp_1_us, 1e-9), 2),
            "orig_100k_1t_ms": round(orig_100k_1t_ms, 2),
            "comp_100k_1t_ms": round(comp_100k_1t_ms, 2),
            "speedup_100k_1t": round(orig_100k_1t_ms / max(comp_100k_1t_ms, 1e-9), 2),
            "orig_100k_24t_ms": round(orig_100k_mt_ms, 2),
            "comp_100k_24t_ms": round(comp_100k_mt_ms, 2),
            "speedup_100k_24t": round(orig_100k_mt_ms / max(comp_100k_mt_ms, 1e-9), 2),
        }
        rows.append(row)
        print(
            f"{ds_name:14s} | {row['model']:12s} | {obj:12s} | "
            f"fit={row['fit_s']:.3f}s cmp={row['compress_s']:.4f}s | "
            f"leaves {row['orig_leaves']:4d}->{row['comp_leaves']:6d} depth {row['orig_depth']}->{row['comp_depth']:2d} | "
            f"agree={agreement:.4f} opt={row['exact_opt']} | "
            f"100k(1T) {orig_100k_1t_ms:6.2f}->{comp_100k_1t_ms:6.2f}ms ({row['speedup_100k_1t']:5.2f}x) | "
            f"100k(24T) {orig_100k_mt_ms:5.2f}->{comp_100k_mt_ms:5.2f}ms ({row['speedup_100k_24t']:5.2f}x)",
            flush=True,
        )
    return rows


def run_diverse_ensemble_benchmark(
    datasets: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]],
) -> List[Dict[str, Any]]:
    print("\n=== DiverseEnsemble (Zoo -> NN-Logistic Subset Selection -> Born-Again Single Tree) ===", flush=True)
    results: List[Dict[str, Any]] = []
    ens_configs = [
        ("breast_cancer", "compact_zoo", 2, 3, 2),
        ("breast_cancer", "medium_zoo", 3, 5, 2),
        ("higgs_50k", "compact_zoo", 2, 3, 2),
        ("higgs_50k", "medium_zoo", 3, 5, 2),
    ]
    for ds_name, label, nfold, rounds, max_depth in ens_configs:
        if ds_name not in datasets:
            continue
        X_tr, y_tr, X_te, y_te, _ = datasets[ds_name]
        # Candidate zoo of diverse families (GBDT, ET-GBDT, RF, ERT)
        specs = [
            flc.ModelSpec(
                name="gbdt_d2",
                params={
                    "boosting": "gbdt",
                    "max_depth": max_depth,
                    "num_leaves": 4,
                    "learning_rate": 0.25,
                    "min_data_in_leaf": 15,
                },
                num_boost_round=rounds,
                early_stopping_rounds=0,
            ),
            flc.ModelSpec(
                name="et_gbdt_d2",
                params={
                    "boosting": "gbdt",
                    "extra_trees": True,
                    "max_depth": max_depth,
                    "num_leaves": 4,
                    "learning_rate": 0.25,
                    "min_data_in_leaf": 15,
                },
                num_boost_round=rounds,
                early_stopping_rounds=0,
            ),
            flc.ModelSpec(
                name="rf_d2",
                params={
                    "boosting": "rf",
                    "max_depth": max_depth,
                    "num_leaves": 4,
                    "bagging_fraction": 0.8,
                    "bagging_freq": 1,
                    "feature_fraction": 0.7,
                    "min_data_in_leaf": 15,
                    "rf_breiman_leaves": True,
                },
                num_boost_round=rounds + 1,
                early_stopping_rounds=0,
            ),
            flc.ModelSpec(
                name="ert_d2",
                params={
                    "boosting": "rf",
                    "extra_trees": True,
                    "max_depth": max_depth,
                    "num_leaves": 4,
                    "bagging_fraction": 0.8,
                    "bagging_freq": 1,
                    "feature_fraction": 0.7,
                    "min_data_in_leaf": 15,
                    "rf_breiman_leaves": True,
                },
                num_boost_round=rounds + 1,
                early_stopping_rounds=0,
            ),
        ]

        t0 = time.perf_counter()
        ens = flc.DiverseEnsemble(
            task="binary",
            specs=specs,
            nfold=nfold,
            selector="nn_logistic",
            include_oblique=False,
            device_type="cpu",
            seed=42,
        ).fit(X_tr, y_tr)
        ens_fit_s = time.perf_counter() - t0
        sel_bst = ens.to_booster()

        comp = ens.compress(
            "born-again",
            mode="sign",
            objective="heuristic",
            max_leaves=250_000,
        )

        orig_p = sel_bst.predict(X_te, num_threads=1)
        comp_p = comp.predict(X_te, num_threads=1)
        agree = float(np.mean((orig_p > 0.5) == (comp_p > 0.5)))

        X_100k = tile_rows(X_te, 100_000)
        orig_100k_1t = bench_predict_ms(lambda x, m=sel_bst: m.predict(x, num_threads=1), X_100k)
        comp_100k_1t = bench_predict_ms(lambda x, m=comp: m.predict(x, num_threads=1), X_100k)
        orig_100k_24t = bench_predict_ms(lambda x, m=sel_bst: m.predict(x, num_threads=24), X_100k)
        comp_100k_24t = bench_predict_ms(lambda x, m=comp: m.predict(x, num_threads=24), X_100k)

        row = {
            "dataset": f"{ds_name} ({label})",
            "ens_fit_s": round(ens_fit_s, 3),
            "total_trees_trained": ens.total_trees_trained_,
            "selected_families": ens.selection_.n_selected if ens.selection_ else 0,
            "selected_trees": ens.selected_trees_,
            "selected_leaves": comp.stats.original_num_leaves,
            "compress_s": round(comp.stats.compress_time_s, 4),
            "comp_leaves": comp.stats.extra["compressed_num_leaves"],
            "comp_depth": comp.stats.extra["compressed_max_depth"],
            "lossless": comp.stats.extra["lossless"],
            "agreement": agree,
            "orig_auc": round(float(roc_auc_score(y_te, orig_p)), 5),
            "orig_acc": round(float(accuracy_score(y_te > 0.5, orig_p > 0.5)), 5),
            "comp_acc": round(float(accuracy_score(y_te > 0.5, comp_p > 0.5)), 5),
            "orig_100k_1t_ms": round(orig_100k_1t, 2),
            "comp_100k_1t_ms": round(comp_100k_1t, 2),
            "speedup_100k_1t": round(orig_100k_1t / max(comp_100k_1t, 1e-9), 2),
            "orig_100k_24t_ms": round(orig_100k_24t, 2),
            "comp_100k_24t_ms": round(comp_100k_24t, 2),
            "speedup_100k_24t": round(orig_100k_24t / max(comp_100k_24t, 1e-9), 2),
        }
        results.append(row)
        print(
            f"{row['dataset']:28s} | zoo={row['total_trees_trained']}t -> sel={row['selected_trees']}t "
            f"({row['selected_families']} fam) -> 1 tree ({row['comp_leaves']} leaves, d={row['comp_depth']}) | "
            f"fit={row['ens_fit_s']:.2f}s cmp={row['compress_s']:.4f}s | agree={agree:.4f} lossless={row['lossless']} | "
            f"100k(1T) {orig_100k_1t:.2f}->{comp_100k_1t:.2f}ms ({row['speedup_100k_1t']:.2f}x) | "
            f"100k(24T) {orig_100k_24t:.2f}->{comp_100k_24t:.2f}ms ({row['speedup_100k_24t']:.2f}x)",
            flush=True,
        )
    return results


def main() -> None:
    datasets = load_datasets()
    single_rows = run_single_model_benchmarks(datasets)
    ens_rows = run_diverse_ensemble_benchmark(datasets)
    out_path = Path("/tmp/bench_born_again_results.json")
    out_path.write_text(json.dumps({"single": single_rows, "diverse_ensemble": ens_rows}, indent=2))
    print(f"\nSaved full JSON results to {out_path}")


if __name__ == "__main__":
    main()
