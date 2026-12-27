# coding: utf-8
"""Comprehensive benchmark for unified optimal/dynamic compression, hybrid CPU, and CPU/CUDA routing."""

import json
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
from sklearn.datasets import fetch_california_housing, load_breast_cancer

import falcata as flc
from falcata.compressor import AutoCompressedModel, inspect_booster_structure


def _load_higgs(n_train: int = 100_000) -> Tuple[np.ndarray, np.ndarray]:
    cache_dir = Path("/mnt/drive2/falcata121-bench/data/cache/higgs")
    for name in ("higgs.parquet", "data.parquet", "train.parquet"):
        p = cache_dir / name
        if p.exists():
            import pandas as pd

            df = pd.read_parquet(p)
            y = df.iloc[:, 0].to_numpy(dtype=np.float32)
            X = np.ascontiguousarray(df.iloc[:, 1:].to_numpy(dtype=np.float32))
            return X[:n_train], y[:n_train]
    for p in sorted(cache_dir.glob("*.npz")):
        d = np.load(p)
        X = np.ascontiguousarray(d["X"].astype(np.float32))
        y = d["y"].astype(np.float32)
        return X[:n_train], y[:n_train]
    # Fallback to synthetic higgs-like 28-feature dataset if cache missing
    rng = np.random.default_rng(42)
    X = rng.standard_normal((n_train, 28), dtype=np.float32)
    w = rng.standard_normal(28, dtype=np.float32)
    y = ((X @ w + 0.5 * rng.standard_normal(n_train)) > 0).astype(np.float32)
    return X, y


def _tile_rows(X: np.ndarray, target: int, seed: int = 42) -> np.ndarray:
    if len(X) >= target:
        return np.ascontiguousarray(X[:target], dtype=np.float32)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(X), size=target)
    return np.ascontiguousarray(X[idx], dtype=np.float32)


def _best_ms(
    fn: Callable[[], np.ndarray], *, min_repeats: int = 7, max_repeats: int = 40, target_s: float = 0.08
) -> Tuple[float, np.ndarray]:
    out = fn()
    times: List[float] = []
    t_start = time.perf_counter()
    for i in range(max_repeats):
        t0 = time.perf_counter()
        out = fn()
        times.append((time.perf_counter() - t0) * 1000.0)
        if i + 1 >= min_repeats and (time.perf_counter() - t_start) >= target_s:
            break
    times.sort()
    # 25th percentile eliminates OS preemption jitter while avoiding single-run noise.
    return times[len(times) // 4], out


def _build_heterogeneous_ensemble(
    X: np.ndarray,
    y: np.ndarray,
    *,
    objective: str,
    n_shallow: int = 200,
    n_deep: int = 60,
    seed: int = 42,
) -> flc.Booster:
    b_shallow = flc.train(
        {
            "objective": objective,
            "num_leaves": 15,
            "learning_rate": 0.08,
            "min_data_in_leaf": 20,
            "device_type": "cuda",
            "seed": seed,
            "verbose": -1,
        },
        flc.Dataset(X, label=y),
        num_boost_round=n_shallow,
    )
    b_deep = flc.train(
        {
            "objective": objective,
            "boosting": "rf",
            "num_leaves": 255,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "feature_fraction": 0.8,
            "min_data_in_leaf": 10,
            "device_type": "cuda",
            "seed": seed + 1,
            "verbose": -1,
        },
        flc.Dataset(X, label=y),
        num_boost_round=n_deep,
    )
    return flc.merge_boosters([b_shallow, b_deep], weights=[0.7, 0.3])


def main() -> None:
    print("=== Loading datasets ===")
    bc = load_breast_cancer()
    X_bc = np.ascontiguousarray(bc.data, dtype=np.float32)
    y_bc = bc.target.astype(np.float32)
    X_bc_100k = _tile_rows(X_bc, 100_000, seed=1)

    cal = fetch_california_housing()
    X_cal = np.ascontiguousarray(cal.data, dtype=np.float32)
    y_cal = cal.target.astype(np.float32)
    X_cal_100k = _tile_rows(X_cal, 100_000, seed=2)

    X_hig, y_hig = _load_higgs(100_000)
    X_hig_100k = _tile_rows(X_hig, 100_000, seed=3)

    print("=== Training benchmark models ===")
    models: List[Tuple[str, flc.Booster, np.ndarray, np.ndarray]] = []

    bst_bc = flc.train(
        {
            "objective": "binary",
            "num_leaves": 15,
            "learning_rate": 0.08,
            "min_data_in_leaf": 5,
            "device_type": "cpu",
            "num_threads": 24,
            "seed": 42,
            "verbose": -1,
        },
        flc.Dataset(X_bc, label=y_bc),
        num_boost_round=100,
    )
    models.append(("breast_cancer T100_L15", bst_bc, X_bc, X_bc_100k))

    bst_cal_s = flc.train(
        {
            "objective": "regression",
            "num_leaves": 15,
            "learning_rate": 0.08,
            "device_type": "cuda",
            "seed": 42,
            "verbose": -1,
        },
        flc.Dataset(X_cal, label=y_cal),
        num_boost_round=300,
    )
    models.append(("california T300_L15", bst_cal_s, X_cal, X_cal_100k))

    bst_hig_s = flc.train(
        {
            "objective": "binary",
            "num_leaves": 15,
            "learning_rate": 0.08,
            "device_type": "cuda",
            "seed": 42,
            "verbose": -1,
        },
        flc.Dataset(X_hig, label=y_hig),
        num_boost_round=200,
    )
    models.append(("higgs T200_L15", bst_hig_s, X_hig[:8192], X_hig_100k))

    bst_hig_deep = flc.train(
        {
            "objective": "binary",
            "boosting": "rf",
            "num_leaves": 255,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "feature_fraction": 0.8,
            "device_type": "cuda",
            "seed": 42,
            "verbose": -1,
        },
        flc.Dataset(X_hig, label=y_hig),
        num_boost_round=200,
    )
    models.append(("higgs RF T200_L255", bst_hig_deep, X_hig[:8192], X_hig_100k))

    bst_cal_het = _build_heterogeneous_ensemble(X_cal, y_cal, objective="regression", n_shallow=200, n_deep=60)
    models.append(("california Mixed (200xL15 + 60xL255)", bst_cal_het, X_cal, X_cal_100k))

    bst_hig_het = _build_heterogeneous_ensemble(X_hig, y_hig, objective="binary", n_shallow=200, n_deep=60)
    models.append(("higgs Mixed (200xL15 + 60xL255)", bst_hig_het, X_hig[:8192], X_hig_100k))

    print("\n=== TABLE 1: CPU Regime Selection (100k float32 rows, 1T & 24T) ===")
    t1_rows: List[Dict[str, Any]] = []
    for name, bst, X_cal_sample, X_eval in models:
        prof = inspect_booster_structure(bst)
        vqs = bst.compress("v-quickscorer")
        opt = bst.compress("optimal", device="cpu")
        dyn = bst.compress("dynamic", X_sample=X_cal_sample, device="cpu", target_threads=24)

        nat_24, ref_out = _best_ms(lambda b=bst, x=X_eval: b.predict(x, device="cpu", num_threads=24))
        vqs_24, _ = _best_ms(lambda m=vqs, x=X_eval: m.predict(x, num_threads=24))
        opt_24, opt_out = _best_ms(lambda m=opt, x=X_eval: m.predict(x, num_threads=24))
        dyn_24, dyn_out = _best_ms(lambda m=dyn, x=X_eval: m.predict(x, num_threads=24))

        nat_1, _ = _best_ms(
            lambda b=bst, x=X_eval: b.predict(x, device="cpu", num_threads=1), min_repeats=3, max_repeats=8
        )
        vqs_1, _ = _best_ms(lambda m=vqs, x=X_eval: m.predict(x, num_threads=1), min_repeats=3, max_repeats=8)
        opt_1, _ = _best_ms(lambda m=opt, x=X_eval: m.predict(x, num_threads=1), min_repeats=3, max_repeats=8)
        dyn_1, _ = _best_ms(lambda m=dyn, x=X_eval: m.predict(x, num_threads=1), min_repeats=3, max_repeats=8)

        max_err_opt = float(np.max(np.abs(opt_out - ref_out)))
        max_err_dyn = float(np.max(np.abs(dyn_out - ref_out)))

        row = {
            "model": name,
            "trees": prof.num_trees,
            "dedup": round(prof.threshold_dedup_ratio, 2),
            "native_24t_ms": round(nat_24, 2),
            "native_1t_ms": round(nat_1, 2),
            "vqs_24t_ms": round(vqs_24, 2),
            "vqs_1t_ms": round(vqs_1, 2),
            "vqs_vs_nat_24t": round(nat_24 / vqs_24, 2),
            "vqs_vs_nat_1t": round(nat_1 / vqs_1, 2),
            "opt_choice": opt.cpu_method,
            "opt_build_ms": round(opt.stats.compress_time_s * 1000.0, 2),
            "opt_24t_ms": round(opt_24, 2),
            "opt_1t_ms": round(opt_1, 2),
            "opt_vs_nat_24t": round(nat_24 / opt_24, 2),
            "opt_vs_nat_1t": round(nat_1 / opt_1, 2),
            "dyn_choice": dyn.cpu_method,
            "dyn_tune_ms": round(dyn.stats.compress_time_s * 1000.0, 1),
            "dyn_24t_ms": round(dyn_24, 2),
            "dyn_1t_ms": round(dyn_1, 2),
            "dyn_vs_nat_24t": round(nat_24 / dyn_24, 2),
            "dyn_vs_nat_1t": round(nat_1 / dyn_1, 2),
            "max_err": max(max_err_opt, max_err_dyn),
        }
        t1_rows.append(row)
        print(
            f"{name:36s} | Nat(1T/24T)={nat_1:6.1f}/{nat_24:5.1f}ms | vQS={vqs_1:5.1f}/{vqs_24:5.1f}ms ({nat_1 / vqs_1:4.2f}x/{nat_24 / vqs_24:4.2f}x) "
            f"| OPT[{opt.cpu_method:13s}]={opt_1:5.1f}/{opt_24:5.1f}ms ({nat_1 / opt_1:4.2f}x/{nat_24 / opt_24:4.2f}x) "
            f"| DYN[{dyn.cpu_method:13s}]={dyn_1:5.1f}/{dyn_24:5.1f}ms ({nat_1 / dyn_1:4.2f}x/{nat_24 / dyn_24:4.2f}x, tune={row['dyn_tune_ms']:.0f}ms)"
        )

    print("\n=== TABLE 2: Per-Call CPU <-> CUDA Batch-Size Routing (device='auto') ===")
    batch_sizes = [1, 16, 64, 512, 2000, 10000, 100000]
    t2_results: Dict[str, List[Dict[str, Any]]] = {}
    for label, bst, X_full in [
        ("higgs T200_L15", bst_hig_s, X_hig_100k),
        ("higgs Mixed (200xL15 + 60xL255)", bst_hig_het, X_hig_100k),
    ]:
        dyn_auto = bst.compress("dynamic", X_sample=X_full[:16384], device="auto", target_threads=24)
        fil_standalone = bst.compress("compiler-fil")
        print(
            f"\n-- {label} | cpu={dyn_auto.cpu_method}, gpu={dyn_auto.gpu_method}, "
            f"crossover_rows={dyn_auto.crossover_rows} --"
        )
        rows_b: List[Dict[str, Any]] = []
        for n in batch_sizes:
            Xn = X_full[:n]
            nat_cpu_ms, _ = _best_ms(lambda b=bst, x=Xn: b.predict(x, device="cpu", num_threads=24))
            nat_gpu_ms, _ = _best_ms(lambda b=bst, x=Xn: b.predict(x, device="cuda"))
            fil_gpu_ms, _ = _best_ms(lambda m=fil_standalone, x=Xn: m.predict(x))
            auto_ms, _ = _best_ms(lambda m=dyn_auto, x=Xn: m.predict(x, device="auto", num_threads=24))
            routed = dyn_auto.last_device_
            rows_b.append(
                {
                    "N": n,
                    "routed": routed,
                    "native_cpu_24t_ms": round(nat_cpu_ms, 4),
                    "native_cuda_ms": round(nat_gpu_ms, 4),
                    "fil_gpu_ms": round(fil_gpu_ms, 4),
                    "auto_ms": round(auto_ms, 4),
                    "auto_vs_nat_cpu": round(nat_cpu_ms / auto_ms, 2),
                    "auto_vs_nat_cuda": round(nat_gpu_ms / auto_ms, 2),
                }
            )
            print(
                f"  N={n:7d} | routed={routed:4s} | NatCPU24={nat_cpu_ms:7.3f}ms | NatCUDA={nat_gpu_ms:7.3f}ms "
                f"| FIL_GPU={fil_gpu_ms:7.3f}ms | AUTO={auto_ms:7.3f}ms "
                f"({nat_cpu_ms / auto_ms:5.2f}x vs CPU, {nat_gpu_ms / auto_ms:5.2f}x vs NatCUDA)"
            )
        t2_results[label] = rows_b

    print("\n=== TABLE 3: Orthogonal Disk Persistence (.save / .load with Painsky-Rosset) ===")
    t3_rows: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for name, bst, _X_cal_sample, X_eval in models:
            opt = bst.compress("optimal", device="auto")
            p = Path(tmpdir) / f"{name.replace(' ', '_')}.flca"
            t_save0 = time.perf_counter()
            opt.save(p)
            save_ms = (time.perf_counter() - t_save0) * 1000.0
            t_load0 = time.perf_counter()
            loaded = AutoCompressedModel.load(p)
            load_ms = (time.perf_counter() - t_load0) * 1000.0

            txt_b = len(bst.model_to_string().encode("utf-8"))
            falb_b = len(bst.model_to_binary())
            flca_b = p.stat().st_size
            ref = bst.predict(X_eval[:1000], device="cpu")
            got = loaded.predict(X_eval[:1000], device="cpu")
            max_err = float(np.max(np.abs(got - ref)))
            row = {
                "model": name,
                "txt_kb": round(txt_b / 1024.0, 1),
                "falb_kb": round(falb_b / 1024.0, 1),
                "flca_kb": round(flca_b / 1024.0, 1),
                "vs_txt": round(txt_b / flca_b, 2),
                "vs_falb": round(falb_b / flca_b, 2),
                "save_ms": round(save_ms, 2),
                "load_ms": round(load_ms, 2),
                "restored_cpu": loaded.cpu_method,
                "restored_gpu": loaded.gpu_method,
                "max_err": max_err,
            }
            t3_rows.append(row)
            print(
                f"{name:36s} | txt={row['txt_kb']:7.1f}KB | falb={row['falb_kb']:6.1f}KB "
                f"| .flca={row['flca_kb']:6.1f}KB ({row['vs_txt']:5.1f}x vs txt, {row['vs_falb']:4.2f}x vs falb) "
                f"| save={save_ms:5.1f}ms load={load_ms:5.1f}ms | cpu={loaded.cpu_method} gpu={loaded.gpu_method}"
            )

    out_path = Path("benchmarks/compression/results_auto_optimal.json")
    out_path.write_text(
        json.dumps({"table1_cpu": t1_rows, "table2_routing": t2_results, "table3_disk": t3_rows}, indent=2)
    )
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
