#!/usr/bin/env python3
# coding: utf-8
"""Comprehensive benchmark for Algebraic Decision Diagrams (Gossen & Steffen, ADD-Lib)."""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.datasets import fetch_california_housing, load_breast_cancer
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

    higgs_dir = Path("/mnt/drive2/falcata121-bench/data/cache/higgs")
    if (higgs_dir / "X_train.npy").exists():
        Xh_tr = np.load(higgs_dir / "X_train.npy", mmap_mode="r")[:100_000]
        yh_tr = np.load(higgs_dir / "y_train.npy", mmap_mode="r")[:100_000]
        Xh_te = np.load(higgs_dir / "X_test.npy", mmap_mode="r")[:100_000]
        yh_te = np.load(higgs_dir / "y_test.npy", mmap_mode="r")[:100_000]
        out["higgs_100k"] = (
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


def main() -> None:
    datasets = load_datasets()
    single_rows: List[Dict[str, Any]] = []

    configs = [
        ("breast_cancer", "rf", 10, 3, 7, "sign", 500_000),
        ("breast_cancer", "rf", 25, 3, 7, "sign", 500_000),
        ("breast_cancer", "rf", 50, 3, 7, "exact", 50_000),
        ("breast_cancer", "gbdt", 10, 3, 7, "exact", 500_000),
        ("breast_cancer", "gbdt", 50, 4, 15, "exact", 50_000),
        ("higgs_100k", "rf", 15, 3, 7, "sign", 500_000),
        ("higgs_100k", "rf", 50, 4, 15, "exact", 50_000),
        ("higgs_100k", "gbdt", 20, 3, 7, "exact", 50_000),
        ("higgs_100k", "gbdt", 100, 6, 31, "exact", 50_000),
        ("california", "rf", 20, 3, 7, "exact", 50_000),
        ("california", "gbdt", 50, 4, 15, "exact", 50_000),
    ]

    print("=== Single-Model ADD Benchmarks ===")
    for ds_name, boosting, n_trees, max_depth, num_leaves, mode, max_nodes in configs:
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
            "num_threads": 24,
        }
        if boosting == "rf":
            params.update({"bagging_fraction": 0.8, "bagging_freq": 1, "feature_fraction": 0.7})
        else:
            params.update({"learning_rate": 0.1, "feature_fraction": 0.8})

        t0 = time.perf_counter()
        bst = flc.train(params, flc.Dataset(X_tr, label=y_tr), num_boost_round=n_trees)
        fit_s = time.perf_counter() - t0

        add_m = bst.compress("algebraic-decision-diagram", mode=mode, max_nodes=max_nodes)
        orig_te = bst.predict(X_te, num_threads=1)
        add_te = add_m.predict(X_te, num_threads=1)
        if mode == "sign" and add_m.stats.extra["num_dags"] == 1:
            agree = float(np.mean((orig_te > 0.5) == (add_te > 0.5)))
            max_err = 0.0 if agree == 1.0 else 1.0
        else:
            max_err = float(np.max(np.abs(orig_te - add_te)))
            agree = float(max_err < 1e-7)

        X_100k = tile_rows(X_te, 100_000)
        orig_1t = bench_predict_ms(lambda x, m=bst: m.predict(x, num_threads=1), X_100k)
        add_1t = bench_predict_ms(lambda x, m=add_m: m.predict(x, num_threads=1), X_100k)
        orig_24t = bench_predict_ms(lambda x, m=bst: m.predict(x, num_threads=24), X_100k)
        add_24t = bench_predict_ms(lambda x, m=add_m: m.predict(x, num_threads=24), X_100k)

        ex = add_m.stats.extra
        row = {
            "dataset": ds_name,
            "model": f"{boosting}_T{n_trees}_d{max_depth}",
            "mode": mode,
            "fit_s": round(fit_s, 4),
            "compress_s": round(add_m.stats.compress_time_s, 4),
            "orig_trees": add_m.stats.original_num_trees,
            "orig_nodes": add_m.stats.original_num_nodes,
            "num_dags": ex["num_dags"],
            "dag_nodes": ex["dag_total_nodes"],
            "dag_depth": ex["dag_max_depth"],
            "iso_shares": ex["isomorphic_shares"],
            "infeasible_elim": ex["infeasible_eliminated"],
            "early_sign": ex["early_sign_collapses"],
            "max_err": max_err,
            "agree": agree,
            "orig_100k_1t_ms": round(orig_1t, 2),
            "add_100k_1t_ms": round(add_1t, 2),
            "speedup_1t": round(orig_1t / max(add_1t, 1e-9), 2),
            "orig_100k_24t_ms": round(orig_24t, 2),
            "add_100k_24t_ms": round(add_24t, 2),
            "speedup_24t": round(orig_24t / max(add_24t, 1e-9), 2),
        }
        single_rows.append(row)
        print(
            f"{ds_name:14s} | {row['model']:13s} | {mode:5s} | "
            f"fit={row['fit_s']:.3f}s cmp={row['compress_s']:.4f}s | "
            f"{row['orig_trees']:3d}t->{row['num_dags']:2d} DAGs ({row['dag_nodes']:6d} nodes, d={row['dag_depth']:2d}) | "
            f"iso={row['iso_shares']:6d} inf={row['infeasible_elim']:5d} | err={max_err:.1e} | "
            f"1T {orig_1t:6.2f}->{add_1t:6.2f}ms ({row['speedup_1t']:5.2f}x) | "
            f"24T {orig_24t:5.2f}->{add_24t:5.2f}ms ({row['speedup_24t']:5.2f}x)",
            flush=True,
        )

    print("\n=== DiverseEnsemble (Zoo -> NN-Logistic / NN-Ridge Subset -> ADD) ===")
    ens_rows: List[Dict[str, Any]] = []
    for ds_name in ["breast_cancer", "higgs_100k", "california"]:
        if ds_name not in datasets:
            continue
        X_tr, y_tr, X_te, _, task = datasets[ds_name]
        specs = [
            flc.ModelSpec(
                name="gbdt_shallow",
                params={"boosting": "gbdt", "max_depth": 3, "num_leaves": 7, "learning_rate": 0.1},
                num_boost_round=30,
                early_stopping_rounds=0,
            ),
            flc.ModelSpec(
                name="et_gbdt",
                params={
                    "boosting": "gbdt",
                    "extra_trees": True,
                    "max_depth": 4,
                    "num_leaves": 15,
                    "learning_rate": 0.1,
                },
                num_boost_round=30,
                early_stopping_rounds=0,
            ),
            flc.ModelSpec(
                name="rf_med",
                params={
                    "boosting": "rf",
                    "max_depth": 4,
                    "num_leaves": 15,
                    "bagging_fraction": 0.8,
                    "bagging_freq": 1,
                    "feature_fraction": 0.7,
                    **({"rf_breiman_leaves": True} if task == "binary" else {}),
                },
                num_boost_round=40,
                early_stopping_rounds=0,
            ),
            flc.ModelSpec(
                name="ert_med",
                params={
                    "boosting": "rf",
                    "extra_trees": True,
                    "max_depth": 4,
                    "num_leaves": 15,
                    "bagging_fraction": 0.8,
                    "bagging_freq": 1,
                    "feature_fraction": 0.7,
                    **({"rf_breiman_leaves": True} if task == "binary" else {}),
                },
                num_boost_round=40,
                early_stopping_rounds=0,
            ),
        ]
        t0 = time.perf_counter()
        ens = flc.DiverseEnsemble(
            task=task,
            specs=specs,
            nfold=3,
            selector="nn_logistic" if task == "binary" else "nn_ridge",
            include_oblique=False,
            device_type="cpu",
            seed=42,
        ).fit(X_tr, y_tr)
        ens_fit_s = time.perf_counter() - t0
        sel_bst = ens.to_booster()
        add_m = ens.compress("add", mode="exact", max_nodes=50_000)

        max_err = float(np.max(np.abs(sel_bst.predict(X_te) - add_m.predict(X_te))))
        X_100k = tile_rows(X_te, 100_000)
        orig_1t = bench_predict_ms(lambda x, m=sel_bst: m.predict(x, num_threads=1), X_100k)
        add_1t = bench_predict_ms(lambda x, m=add_m: m.predict(x, num_threads=1), X_100k)
        orig_24t = bench_predict_ms(lambda x, m=sel_bst: m.predict(x, num_threads=24), X_100k)
        add_24t = bench_predict_ms(lambda x, m=add_m: m.predict(x, num_threads=24), X_100k)

        ex = add_m.stats.extra
        row = {
            "dataset": ds_name,
            "ens_fit_s": round(ens_fit_s, 3),
            "zoo_trees": ens.total_trees_trained_,
            "sel_trees": ens.selected_trees_,
            "sel_families": ens.selection_.n_selected if ens.selection_ else 0,
            "compress_s": round(add_m.stats.compress_time_s, 4),
            "num_dags": ex["num_dags"],
            "dag_nodes": ex["dag_total_nodes"],
            "iso_shares": ex["isomorphic_shares"],
            "infeasible_elim": ex["infeasible_eliminated"],
            "max_err": max_err,
            "orig_100k_1t_ms": round(orig_1t, 2),
            "add_100k_1t_ms": round(add_1t, 2),
            "speedup_1t": round(orig_1t / max(add_1t, 1e-9), 2),
            "orig_100k_24t_ms": round(orig_24t, 2),
            "add_100k_24t_ms": round(add_24t, 2),
            "speedup_24t": round(orig_24t / max(add_24t, 1e-9), 2),
        }
        ens_rows.append(row)
        print(
            f"{ds_name:14s} | zoo={row['zoo_trees']}t -> sel={row['sel_trees']}t ({row['sel_families']} fam) -> "
            f"{row['num_dags']} DAGs ({row['dag_nodes']} nodes) | fit={row['ens_fit_s']:.2f}s cmp={row['compress_s']:.4f}s | "
            f"err={max_err:.1e} | 1T {orig_1t:.2f}->{add_1t:.2f}ms ({row['speedup_1t']:.2f}x) | "
            f"24T {orig_24t:.2f}->{add_24t:.2f}ms ({row['speedup_24t']:.2f}x)",
            flush=True,
        )

    Path("/tmp/bench_add_results.json").write_text(
        json.dumps({"single": single_rows, "diverse_ensemble": ens_rows}, indent=2)
    )


if __name__ == "__main__":
    main()
