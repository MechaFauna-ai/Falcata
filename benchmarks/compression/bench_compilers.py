#!/usr/bin/env python3
# coding: utf-8
"""Comprehensive benchmark for Model Compilers.

Compares:
  - Treelite/TL2cgen-style native C codegen (compiler-c)
  - lleaves-style direct SSA LLVM IR (compiler-llvm)
  - Hummingbird-style Tensor/GEMM ops (compiler-tensor)
  - cuML FIL-style GPU CUDA inference (compiler-fil: end-to-end & pure device kernel)
vs Falcata native CPU FlatForestF32 (1T & 24T) and native Falcata CUDA predictor.
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.datasets import fetch_california_housing, load_breast_cancer
from sklearn.model_selection import train_test_split

import falcata as flc
from falcata.compressor import CompiledFilGpuModel


def bench_ms(fn: Any, X: np.ndarray, repeats: int = 12, warmup: int = 3) -> float:
    for _ in range(warmup):
        fn(X)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(X)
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


def eval_all_compilers(
    ds_name: str,
    label: str,
    bst: flc.Booster,
    X_te: np.ndarray,
    fit_s: float,
    extra: Dict[str, Any],
) -> Dict[str, Any]:
    X_100k = tile_rows(X_te, 100_000)
    orig_ref = bst.predict(X_te, device="cpu", num_threads=1)
    orig_cpu_1t = bench_ms(lambda x: bst.predict(x, device="cpu", num_threads=1), X_100k)
    orig_cpu_24t = bench_ms(lambda x: bst.predict(x, device="cpu", num_threads=24), X_100k)
    orig_gpu_e2e = bench_ms(lambda x: bst.predict(x, device="cuda"), X_100k)

    rec: Dict[str, Any] = {
        "dataset": ds_name,
        "model": label,
        "fit_s": round(fit_s, 4),
        "trees": bst.num_trees(),
        "orig_cpu_1t_ms": round(orig_cpu_1t, 2),
        "orig_cpu_24t_ms": round(orig_cpu_24t, 2),
        "orig_gpu_e2e_ms": round(orig_gpu_e2e, 2),
        **extra,
    }

    for backend in ["compiler-c", "compiler-llvm", "compiler-tensor", "compiler-fil"]:
        kwargs: Dict[str, Any] = {}
        if backend in ("compiler-c", "compiler-llvm"):
            kwargs["opt_level"] = 2
        m = bst.compress(backend, **kwargs)
        max_err = float(np.max(np.abs(m.predict(X_te, num_threads=1) - orig_ref)))
        entry: Dict[str, Any] = {
            "cmp_s": round(m.stats.compress_time_s, 3),
            "max_err": max_err,
        }
        if backend == "compiler-fil":
            assert isinstance(m, CompiledFilGpuModel)
            e2e_ms = bench_ms(lambda x, mdl=m: mdl.predict(x), X_100k)
            kern_ms, _ = m.benchmark_device_kernel_ms(X_100k, repeats=30)
            entry.update(
                {
                    "gpu_e2e_ms": round(e2e_ms, 2),
                    "gpu_kern_ms": round(kern_ms, 3),
                    "sp_vs_cpu24t": round(orig_cpu_24t / max(e2e_ms, 1e-9), 2),
                    "sp_vs_gpu": round(orig_gpu_e2e / max(e2e_ms, 1e-9), 2),
                }
            )
        elif backend == "compiler-tensor":
            t_ms = bench_ms(lambda x, mdl=m: mdl.predict(x), X_100k, repeats=6, warmup=2)
            entry.update(
                {
                    "ms_24t": round(t_ms, 2),
                    "sp_24t": round(orig_cpu_24t / max(t_ms, 1e-9), 2),
                }
            )
        else:
            t_1t = bench_ms(lambda x, mdl=m: mdl.predict(x, num_threads=1), X_100k)
            t_24t = bench_ms(lambda x, mdl=m: mdl.predict(x, num_threads=24), X_100k)
            entry.update(
                {
                    "ms_1t": round(t_1t, 2),
                    "sp_1t": round(orig_cpu_1t / max(t_1t, 1e-9), 2),
                    "ms_24t": round(t_24t, 2),
                    "sp_24t": round(orig_cpu_24t / max(t_24t, 1e-9), 2),
                }
            )
        rec[backend] = entry

    cc = rec["compiler-c"]
    ll = rec["compiler-llvm"]
    hb = rec["compiler-tensor"]
    fil = rec["compiler-fil"]
    print(
        f"{ds_name:13s} | {label:16s} | fit={fit_s:.2f}s | "
        f"CPU24T orig={orig_cpu_24t:5.2f} C={cc['ms_24t']:5.2f}({cc['sp_24t']:.2f}x, {cc['cmp_s']:.1f}s) "
        f"LLVM={ll['ms_24t']:5.2f}({ll['sp_24t']:.2f}x, {ll['cmp_s']:.1f}s) "
        f"Tensor={hb['ms_24t']:6.1f}({hb['sp_24t']:.2f}x) | "
        f"GPU orig={orig_gpu_e2e:4.2f} FIL={fil['gpu_e2e_ms']:4.2f}(kern={fil['gpu_kern_ms']:.3f}ms, "
        f"{fil['sp_vs_cpu24t']:.1f}x vs CPU24T) | err={fil['max_err']:.1e}",
        flush=True,
    )
    return rec


def main() -> None:
    datasets = load_datasets()
    single_rows: List[Dict[str, Any]] = []
    configs = [
        ("california", "gbdt", 100, 6, 31),
        ("california", "rf", 100, 6, 31),
        ("higgs_100k", "gbdt", 100, 6, 31),
        ("higgs_100k", "gbdt", 200, 6, 63),
        ("higgs_100k", "rf", 100, 8, 127),
        ("breast_cancer", "gbdt", 100, 4, 15),
    ]
    print("=== Single-Model Compiler Benchmarks (100k float32 rows) ===")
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
        single_rows.append(eval_all_compilers(ds_name, f"{boosting}_T{n_trees}_L{num_leaves}", bst, X_te, fit_s, {}))

    print("\n=== DiverseEnsemble (Zoo -> NN-Logistic / NN-Ridge Subset -> Compilers) ===")
    ens_rows: List[Dict[str, Any]] = []
    for ds_name in ["california", "higgs_100k"]:
        if ds_name not in datasets:
            continue
        X_tr, y_tr, X_te, _, task = datasets[ds_name]
        specs = [
            flc.ModelSpec(
                name="gbdt_shallow",
                params={"boosting": "gbdt", "max_depth": 4, "num_leaves": 15, "learning_rate": 0.08},
                num_boost_round=60,
                early_stopping_rounds=0,
            ),
            flc.ModelSpec(
                name="gbdt_balanced",
                params={"boosting": "gbdt", "max_depth": 6, "num_leaves": 63, "learning_rate": 0.05},
                num_boost_round=60,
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
                num_boost_round=60,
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
            eval_all_compilers(
                ds_name,
                f"diverse_{ens.selected_trees_}t",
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

    Path("/tmp/bench_compilers_results.json").write_text(
        json.dumps({"single": single_rows, "diverse_ensemble": ens_rows}, indent=2)
    )


if __name__ == "__main__":
    main()
