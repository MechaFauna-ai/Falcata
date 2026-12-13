#!/usr/bin/env python3
# coding: utf-8
"""Comprehensive benchmark for QuickScorer, v-QuickScorer (AVX2), and RapidScorer."""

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


def eval_all_variants(
    label: str,
    ds_name: str,
    bst: flc.Booster,
    X_te: np.ndarray,
    fit_s: float,
    extra_meta: Dict[str, Any],
) -> Dict[str, Any]:
    X_100k = tile_rows(X_te, 100_000)
    orig_ref = bst.predict(X_te, device="cpu", num_threads=1)
    orig_1t = bench_predict_ms(lambda x: bst.predict(x, device="cpu", num_threads=1), X_100k)
    orig_24t = bench_predict_ms(lambda x: bst.predict(x, device="cpu", num_threads=24), X_100k)

    rec: Dict[str, Any] = {
        "dataset": ds_name,
        "model": label,
        "fit_s": round(fit_s, 4),
        "orig_trees": bst.num_trees(),
        "orig_1t_ms": round(orig_1t, 2),
        "orig_24t_ms": round(orig_24t, 2),
        **extra_meta,
    }
    for var in ["quickscorer", "v-quickscorer", "rapidscorer"]:
        m = bst.compress(var)
        max_err = float(np.max(np.abs(m.predict(X_te, num_threads=1) - orig_ref)))
        t_1t = bench_predict_ms(lambda x, mdl=m: mdl.predict(x, num_threads=1), X_100k)
        t_24t = bench_predict_ms(lambda x, mdl=m: mdl.predict(x, num_threads=24), X_100k)
        rec[var] = {
            "cmp_s": round(m.stats.compress_time_s, 4),
            "dedup": round(m.stats.extra["threshold_dedup_ratio"], 2),
            "mem_kb": round(m.stats.extra["memory_bytes"] / 1024.0, 1),
            "max_err": max_err,
            "ms_1t": round(t_1t, 2),
            "sp_1t": round(orig_1t / max(t_1t, 1e-9), 2),
            "ms_24t": round(t_24t, 2),
            "sp_24t": round(orig_24t / max(t_24t, 1e-9), 2),
            "avx2": m.stats.extra["used_avx2"],
        }
    qs = rec["quickscorer"]
    vqs = rec["v-quickscorer"]
    rs = rec["rapidscorer"]
    print(
        f"{ds_name:14s} | {label:18s} | fit={fit_s:.3f}s cmp(RS)={rs['cmp_s']:.4f}s dedup={rs['dedup']:.2f}x | "
        f"1T: orig={orig_1t:6.2f} QS={qs['ms_1t']:6.2f}({qs['sp_1t']:.2f}x) "
        f"vQS={vqs['ms_1t']:6.2f}({vqs['sp_1t']:.2f}x) RS={rs['ms_1t']:6.2f}({rs['sp_1t']:.2f}x) | "
        f"24T: orig={orig_24t:5.2f} vQS={vqs['ms_24t']:5.2f}({vqs['sp_24t']:.2f}x) "
        f"RS={rs['ms_24t']:5.2f}({rs['sp_24t']:.2f}x) | err={rs['max_err']:.1e}",
        flush=True,
    )
    return rec


def main() -> None:
    datasets = load_datasets()
    single_rows: List[Dict[str, Any]] = []
    configs = [
        ("california", "gbdt", 100, 4, 15),
        ("california", "gbdt", 500, 4, 15),
        ("california", "gbdt", 200, 6, 63),
        ("california", "rf", 200, 6, 63),
        ("higgs_100k", "gbdt", 100, 4, 15),
        ("higgs_100k", "gbdt", 500, 4, 15),
        ("higgs_100k", "gbdt", 200, 6, 63),
        ("higgs_100k", "gbdt", 100, 10, 255),
        ("higgs_100k", "rf", 200, 6, 63),
        ("higgs_100k", "rf", 100, 10, 255),
        ("breast_cancer", "gbdt", 200, 4, 15),
    ]
    print("=== Single-Model QuickScorer / v-QuickScorer / RapidScorer Benchmarks (100k rows) ===")
    for ds_name, boosting, n_trees, max_depth, num_leaves in configs:
        if ds_name not in datasets:
            continue
        X_tr, y_tr, X_te, _, task = datasets[ds_name]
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
            params.update({"learning_rate": 0.05, "feature_fraction": 0.8})
        t0 = time.perf_counter()
        bst = flc.train(params, flc.Dataset(X_tr, label=y_tr), num_boost_round=n_trees)
        fit_s = time.perf_counter() - t0
        single_rows.append(eval_all_variants(f"{boosting}_T{n_trees}_L{num_leaves}", ds_name, bst, X_te, fit_s, {}))

    print("\n=== DiverseEnsemble (Zoo -> NN-Logistic / NN-Ridge Subset -> QuickScorer Family) ===")
    ens_rows: List[Dict[str, Any]] = []
    for ds_name in ["california", "higgs_100k"]:
        if ds_name not in datasets:
            continue
        X_tr, y_tr, X_te, _, task = datasets[ds_name]
        specs = [
            flc.ModelSpec(
                name="gbdt_shallow",
                params={"boosting": "gbdt", "max_depth": 4, "num_leaves": 15, "learning_rate": 0.08},
                num_boost_round=100,
                early_stopping_rounds=0,
            ),
            flc.ModelSpec(
                name="gbdt_balanced",
                params={"boosting": "gbdt", "max_depth": 6, "num_leaves": 63, "learning_rate": 0.05},
                num_boost_round=100,
                early_stopping_rounds=0,
            ),
            flc.ModelSpec(
                name="et_gbdt",
                params={
                    "boosting": "gbdt",
                    "extra_trees": True,
                    "max_depth": 6,
                    "num_leaves": 63,
                    "learning_rate": 0.05,
                },
                num_boost_round=100,
                early_stopping_rounds=0,
            ),
            flc.ModelSpec(
                name="rf_med",
                params={
                    "boosting": "rf",
                    "max_depth": 6,
                    "num_leaves": 63,
                    "bagging_fraction": 0.8,
                    "bagging_freq": 1,
                    "feature_fraction": 0.7,
                    **({"rf_breiman_leaves": True} if task == "binary" else {}),
                },
                num_boost_round=100,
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
            device_type="cuda",
            seed=42,
        ).fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0
        sel_bst = ens.to_booster()
        ens_rows.append(
            eval_all_variants(
                f"diverse_{ens.selected_trees_}t",
                ds_name,
                sel_bst,
                X_te,
                fit_s,
                {
                    "zoo_trees": ens.total_trees_trained_,
                    "sel_trees": ens.selected_trees_,
                    "sel_families": ens.selection_.n_selected if ens.selection_ else 0,
                },
            )
        )

    Path("/tmp/bench_quickscorer_results.json").write_text(
        json.dumps({"single": single_rows, "diverse_ensemble": ens_rows}, indent=2)
    )


if __name__ == "__main__":
    main()
