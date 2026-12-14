#!/usr/bin/env python3
# coding: utf-8
"""Comprehensive 90:10 eval: Falcata Diverse-Trees Only (+ C++ Compression) vs. SOTA AutoML.

Evaluates 10 real OpenML tabular benchmarks (6 binary classification + 4 regression) on
identical 90:10 splits — using the exact official OpenML AMLB 2023Q2 Fold-0 row indices
for the 6 AMLB datasets (`airlines`, `MiniBooNE`, `diamonds`, `adult`, `bank-marketing`,
`house_16H`) and deterministic stratified/seeded 90:10 splits for the other 4 (`higgs`,
`electricity`, `superconduct`, `california`).

Captures full lifecycle timing & quality:
  - Quality: ROC-AUC, LogLoss, Accuracy (binary); RMSE, MAE, R^2 (regression)
  - Data / preprocessing / ObliquePool fit time
  - GPU diverse-tree training time, trees/sec, peak VRAM
  - Optimization / sparse selection time (C++ nn_logistic / nn_ridge / caruana)
  - Compilation & inference compression time (pruned Booster merge + PR #884 optimal/dynamic)
  - Artifact size (.txt / .falb / .flca vs AutoML model directories)
  - Warmed inference latency across N=1, N=16, N=64, and full 10% test set (CPU 1T/24T & CUDA/auto)
"""

import argparse
import gc
import json
import os
import shutil
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split

# Official OpenML AMLB 2023Q2 task IDs (10-fold CV, 90:10 splits)
AMLB_TASKS: Dict[str, Tuple[int, int, str]] = {
    "airlines": (1169, 189354, "binary"),
    "MiniBooNE": (41150, 359990, "binary"),
    "diamonds": (42225, 233211, "regression"),
    "adult": (1590, 359983, "binary"),
    "bank-marketing": (1461, 359982, "binary"),
    "house_16H": (574, 359952, "regression"),
}

# Full 10-dataset benchmark suite: (name, openml_data_id, task, amlb_task_id_or_None)
BENCHMARK_DATASETS: List[Tuple[str, int, str, Optional[int]]] = [
    ("house_16H", 574, "regression", 359952),
    ("california", 44025, "regression", None),
    ("superconduct", 44148, "regression", None),
    ("diamonds", 42225, "regression", 233211),
    ("bank-marketing", 1461, "binary", 359982),
    ("electricity", 151, "binary", None),
    ("adult", 1590, "binary", 359983),
    ("higgs", 23512, "binary", None),
    ("MiniBooNE", 41150, "binary", 359990),
    ("airlines", 1169, "binary", 189354),
]


def load_openml_dataset(name: str, data_id: int, task: str, cache_dir: Path) -> Tuple[pd.DataFrame, np.ndarray]:
    """Load an OpenML dataset from Parquet cache (downloading via OpenML Parquet URL if missing)."""
    pq_dir = cache_dir / "parquet"
    pq_dir.mkdir(parents=True, exist_ok=True)
    pq_path = pq_dir / f"{name}.parquet"
    meta_path = pq_dir / f"{name}.meta.json"

    if not pq_path.exists() or not meta_path.exists():
        meta = json.loads(
            urllib.request.urlopen(f"https://www.openml.org/api/v1/json/data/{data_id}", timeout=30).read().decode()
        )["data_set_description"]
        target_col = meta["default_target_attribute"]
        if not pq_path.exists():
            df = pd.read_parquet(meta["parquet_url"])
            df.to_parquet(pq_path)
        meta_path.write_text(json.dumps({"target": target_col, "id": data_id, "task": task}))
    else:
        target_col = json.loads(meta_path.read_text())["target"]

    df = pd.read_parquet(pq_path)
    if target_col not in df.columns:
        raise ValueError(
            f"Expected target column {target_col!r} for OpenML dataset {name} (id={data_id}), "
            f"but columns are {list(df.columns)}"
        )

    y_series = df[target_col]
    X = df.drop(columns=[target_col]).copy()

    for col in X.columns:
        dt = X[col].dtype
        if isinstance(dt, pd.CategoricalDtype):
            continue
        if pd.api.types.is_object_dtype(dt) or pd.api.types.is_string_dtype(dt) or pd.api.types.is_bool_dtype(dt):
            X[col] = X[col].astype("category")
        else:
            X[col] = pd.to_numeric(X[col], errors="coerce").astype(np.float32)

    if task == "binary":
        if pd.api.types.is_numeric_dtype(y_series):
            uniq = sorted(y_series.dropna().unique())
            y = (y_series.to_numpy() == uniq[-1]).astype(np.float32)
        else:
            cats = pd.Categorical(y_series)
            y = (cats.codes == (len(cats.categories) - 1)).astype(np.float32)
    else:
        y = pd.to_numeric(y_series, errors="coerce").to_numpy(dtype=np.float32)

    valid = np.isfinite(y)
    if not np.all(valid):
        X = X.loc[valid].reset_index(drop=True)
        y = y[valid]
    return X, y


def load_amlb_split_indices(
    task_id: int,
    fold: int,
    cache_dir: Path,
    *,
    repeat: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Download/cache official OpenML task splits ARFF and return exact (train_idx, test_idx)."""
    splits_dir = cache_dir / "amlb_splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    arff_path = splits_dir / f"Task_{task_id}_splits.arff"
    if not arff_path.exists():
        url = f"https://openml.org/api_splits/get/{task_id}/Task_{task_id}_splits.arff"
        urllib.request.urlretrieve(url, arff_path)

    tr_idx: List[int] = []
    te_idx: List[int] = []
    rep_target = str(repeat)
    fold_target = str(fold)
    in_data = False
    with arff_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("%"):
                continue
            if not in_data:
                if s.lower() == "@data":
                    in_data = True
                continue
            kind, rowid_s, rep_s, fold_s = s.split(",")
            if rep_s == rep_target and fold_s == fold_target:
                if kind == "TRAIN":
                    tr_idx.append(int(rowid_s))
                elif kind == "TEST":
                    te_idx.append(int(rowid_s))
    if not tr_idx or not te_idx:
        raise ValueError(f"Empty OpenML split for task_id={task_id}, repeat={repeat}, fold={fold}")
    return np.asarray(tr_idx, dtype=np.int64), np.asarray(te_idx, dtype=np.int64)


def get_split_90_10(
    name: str,
    data_id: int,
    task: str,
    amlb_task_id: Optional[int],
    cache_dir: Path,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, str]:
    """Return exact 90:10 (X_tr, X_te, y_tr, y_te, split_tag)."""
    X, y = load_openml_dataset(name, data_id, task, cache_dir)
    n_rows = len(X)
    if amlb_task_id is not None:
        tr_idx, te_idx = load_amlb_split_indices(amlb_task_id, 0, cache_dir, repeat=0)
        if len(tr_idx) + len(te_idx) != n_rows or int(max(tr_idx.max(), te_idx.max())) >= n_rows:
            raise ValueError(f"Split mismatch for {name}: n_rows={n_rows}, tr={len(tr_idx)}, te={len(te_idx)}")
        X_tr = X.iloc[tr_idx].reset_index(drop=True)
        X_te = X.iloc[te_idx].reset_index(drop=True)
        y_tr = y[tr_idx]
        y_te = y[te_idx]
        split_tag = f"amlb_task_{amlb_task_id}_fold0_90_10"
    else:
        stratify_labels = y if task == "binary" else None
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.1, random_state=seed, stratify=stratify_labels)
        X_tr = X_tr.reset_index(drop=True)
        X_te = X_te.reset_index(drop=True)
        split_tag = f"seeded_90_10_s{seed}"
    return X_tr, X_te, y_tr, y_te, split_tag


def df_to_falcata_float32(df: pd.DataFrame) -> np.ndarray:
    """Convert DataFrame (with pandas category codes) to contiguous float32 matching Dataset._data_from_pandas."""
    cols: List[np.ndarray] = []
    for col in df.columns:
        s = df[col]
        if isinstance(s.dtype, pd.CategoricalDtype):
            codes = s.cat.codes.to_numpy(dtype=np.float32)
            codes = np.where(codes < 0, np.nan, codes).astype(np.float32)
            cols.append(codes)
        else:
            cols.append(s.to_numpy(dtype=np.float32))
    return np.ascontiguousarray(np.column_stack(cols), dtype=np.float32)


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray, task: str) -> Dict[str, float]:
    """Compute primary + secondary predictive quality metrics."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if task == "binary":
        p = np.clip(yp, 1e-15, 1.0 - 1e-15)
        return {
            "roc_auc": float(roc_auc_score(yt, p)),
            "logloss": float(log_loss(yt, p)),
            "accuracy": float(accuracy_score(yt >= 0.5, p >= 0.5)),
        }
    rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))
    return {
        "rmse": rmse,
        "mae": float(mean_absolute_error(yt, yp)),
        "r2": float(r2_score(yt, yp)),
    }


def bench_ms(
    fn: Callable[[], Any],
    *,
    min_repeats: int = 5,
    max_repeats: int = 30,
    target_s: float = 0.08,
) -> Tuple[float, Any]:
    """Run one warmup call then measure p25 wall latency in milliseconds."""
    out = fn()
    times_ms: List[float] = []
    t_start = time.perf_counter()
    for i in range(max_repeats):
        t0 = time.perf_counter()
        out = fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        if i + 1 >= min_repeats and (time.perf_counter() - t_start) >= target_s:
            break
    times_ms.sort()
    return float(times_ms[len(times_ms) // 4]), out


def dir_size_bytes(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            fp = Path(root) / fn
            if fp.is_file():
                total += fp.stat().st_size
    return total


_PRESERVE_EXACT_FLOAT_KEYS = frozenset(
    {
        "df_vs_f32_max_diff",
        "parity_cpu_max_diff",
        "parity_auto_max_diff",
        "flca_reload_max_diff",
    }
)


def _round_json(obj: Any, *, key: Optional[str] = None) -> Any:
    if isinstance(obj, (np.floating, float)):
        if key in _PRESERVE_EXACT_FLOAT_KEYS:
            return float(obj)
        return round(float(obj), 6)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _round_json(v, key=str(k)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round_json(v) for v in obj]
    return obj


def _benchmark_falcata_booster_inference(
    booster: Any,
    X_tr_f32: np.ndarray,
    X_te_f32: np.ndarray,
    X_te_df: pd.DataFrame,
    y_te: np.ndarray,
    task: str,
    *,
    cpu_threads: int = 24,
) -> Dict[str, Any]:
    """Benchmark native + PR #884 optimal/dynamic compression, disk size, and multi-batch latency."""
    from falcata.compressor import AutoCompressedModel, inspect_booster_structure  # noqa: PLC0415

    n_te = len(X_te_f32)
    X_te_1 = np.ascontiguousarray(X_te_f32[:1], dtype=np.float32)
    X_te_16 = np.ascontiguousarray(X_te_f32[: min(16, n_te)], dtype=np.float32)
    X_te_64 = np.ascontiguousarray(X_te_f32[: min(64, n_te)], dtype=np.float32)

    prof = inspect_booster_structure(booster)

    # Verify float32 coded input parity vs DataFrame predict
    ref_df = np.asarray(booster.predict(X_te_df, device="cpu", num_threads=cpu_threads), dtype=np.float64)
    ref_f32 = np.asarray(booster.predict(X_te_f32, device="cpu", num_threads=cpu_threads), dtype=np.float64)
    df_vs_f32_diff = float(np.max(np.abs(ref_df - ref_f32)))

    # Native inference timings
    nat_n1_cpu1_ms, _ = bench_ms(lambda: booster.predict(X_te_1, device="cpu", num_threads=1))
    nat_n16_cpu24_ms, _ = bench_ms(lambda: booster.predict(X_te_16, device="cpu", num_threads=cpu_threads))
    nat_n64_cpu24_ms, _ = bench_ms(lambda: booster.predict(X_te_64, device="cpu", num_threads=cpu_threads))
    nat_full_cpu1_ms, _ = bench_ms(
        lambda: booster.predict(X_te_f32, device="cpu", num_threads=1), min_repeats=3, max_repeats=10
    )
    nat_full_cpu24_ms, _ = bench_ms(
        lambda: booster.predict(X_te_f32, device="cpu", num_threads=cpu_threads), min_repeats=5, max_repeats=15
    )
    nat_full_cuda_ms, nat_cuda_pred = bench_ms(
        lambda: booster.predict(X_te_f32, device="cuda"), min_repeats=5, max_repeats=15
    )
    nat_full_auto_ms, _ = bench_ms(
        lambda: booster.predict(X_te_f32, device=None, num_threads=cpu_threads), min_repeats=5, max_repeats=15
    )

    # Calibration subset for PR #884 dynamic tuner (up to 4096 rows from train set)
    cal_n = min(4096, len(X_tr_f32))
    X_cal = np.ascontiguousarray(X_tr_f32[:cal_n], dtype=np.float32)

    # PR #884 compression="optimal" (static C++ planner)
    t_opt = time.perf_counter()
    opt_model = booster.compress("optimal", device="auto", target_threads=cpu_threads)
    opt_compress_s = time.perf_counter() - t_opt

    opt_n1_ms, _ = bench_ms(lambda: opt_model.predict(X_te_1, device="auto", num_threads=1))
    opt_n1_dev = opt_model.last_device_
    opt_n16_ms, _ = bench_ms(lambda: opt_model.predict(X_te_16, device="auto", num_threads=cpu_threads))
    opt_n64_ms, _ = bench_ms(lambda: opt_model.predict(X_te_64, device="auto", num_threads=cpu_threads))
    opt_full_cpu1_ms, _ = bench_ms(
        lambda: opt_model.predict(X_te_f32, device="cpu", num_threads=1), min_repeats=3, max_repeats=10
    )
    opt_full_cpu24_ms, opt_cpu_pred = bench_ms(
        lambda: opt_model.predict(X_te_f32, device="cpu", num_threads=cpu_threads), min_repeats=5, max_repeats=15
    )
    opt_full_auto_ms, opt_auto_pred = bench_ms(
        lambda: opt_model.predict(X_te_f32, device="auto", num_threads=cpu_threads), min_repeats=5, max_repeats=15
    )
    opt_full_dev = opt_model.last_device_
    opt_parity_cpu = float(np.max(np.abs(np.asarray(opt_cpu_pred) - ref_f32)))
    opt_parity_auto = float(np.max(np.abs(np.asarray(opt_auto_pred) - ref_f32)))

    # PR #884 compression="dynamic" (empirical C++ micro-tuner + calibrated CPU<->CUDA router)
    t_dyn = time.perf_counter()
    dyn_model = booster.compress("dynamic", X_sample=X_cal, device="auto", target_threads=cpu_threads)
    dyn_compress_s = time.perf_counter() - t_dyn

    dyn_n1_ms, _ = bench_ms(lambda: dyn_model.predict(X_te_1, device="auto", num_threads=1))
    dyn_n1_dev = dyn_model.last_device_
    dyn_n16_ms, _ = bench_ms(lambda: dyn_model.predict(X_te_16, device="auto", num_threads=cpu_threads))
    dyn_n64_ms, _ = bench_ms(lambda: dyn_model.predict(X_te_64, device="auto", num_threads=cpu_threads))
    dyn_full_cpu1_ms, _ = bench_ms(
        lambda: dyn_model.predict(X_te_f32, device="cpu", num_threads=1), min_repeats=3, max_repeats=10
    )
    dyn_full_cpu24_ms, dyn_cpu_pred = bench_ms(
        lambda: dyn_model.predict(X_te_f32, device="cpu", num_threads=cpu_threads), min_repeats=5, max_repeats=15
    )
    dyn_full_auto_ms, dyn_auto_pred = bench_ms(
        lambda: dyn_model.predict(X_te_f32, device="auto", num_threads=cpu_threads), min_repeats=5, max_repeats=15
    )
    dyn_full_dev = dyn_model.last_device_
    dyn_parity_cpu = float(np.max(np.abs(np.asarray(dyn_cpu_pred) - ref_f32)))
    dyn_parity_auto = float(np.max(np.abs(np.asarray(dyn_auto_pred) - ref_f32)))

    # Model artifact disk sizes (.txt, .falb, .flca lossless entropy-coded)
    with tempfile.TemporaryDirectory(prefix="flc_size_") as td:
        td_p = Path(td)
        txt_p = td_p / "model.txt"
        falb_p = td_p / "model.falb"
        flca_p = td_p / "model.flca"
        booster.save_model(str(txt_p))
        booster.save_model(str(falb_p), format="falb")
        t_save = time.perf_counter()
        dyn_model.save(str(flca_p))
        flca_save_ms = (time.perf_counter() - t_save) * 1000.0
        t_load = time.perf_counter()
        reloaded = AutoCompressedModel.load(str(flca_p))
        flca_load_ms = (time.perf_counter() - t_load) * 1000.0
        reload_pred = reloaded.predict(X_te_f32[: min(256, n_te)], device="cpu", num_threads=cpu_threads)
        flca_reload_max_diff = float(np.max(np.abs(np.asarray(reload_pred) - ref_f32[: min(256, n_te)])))
        txt_kb = txt_p.stat().st_size / 1024.0
        falb_kb = falb_p.stat().st_size / 1024.0
        flca_kb = flca_p.stat().st_size / 1024.0

    # Also measure DataFrame predict latency for strict end-to-end apples-to-apples vs AutoGluon/FLAML
    df_n1 = X_te_df.iloc[:1]
    df_n64 = X_te_df.iloc[: min(64, n_te)]
    nat_df_n1_ms, _ = bench_ms(lambda: booster.predict(df_n1, device="cpu", num_threads=1))
    nat_df_n64_ms, _ = bench_ms(lambda: booster.predict(df_n64, device="cpu", num_threads=cpu_threads))
    nat_df_full_auto_ms, _ = bench_ms(
        lambda: booster.predict(X_te_df, device=None, num_threads=cpu_threads), min_repeats=5, max_repeats=15
    )

    return {
        "structure": {
            "num_trees": prof.num_trees,
            "total_nodes": prof.total_nodes,
            "total_leaves": prof.total_leaves,
            "max_leaves": prof.max_leaves,
            "max_depth": prof.max_depth,
            "has_cat": prof.has_cat,
            "has_oblique": prof.has_oblique,
            "num_trees_le_32": prof.num_trees_le_32,
            "num_trees_33_64": prof.num_trees_33_64,
            "num_trees_gt_64": prof.num_trees_gt_64,
            "threshold_dedup_ratio": prof.threshold_dedup_ratio,
        },
        "metrics_cpu": eval_metrics(y_te, ref_f32, task),
        "metrics_cuda": eval_metrics(y_te, np.asarray(nat_cuda_pred, dtype=np.float64), task),
        "df_vs_f32_max_diff": df_vs_f32_diff,
        "artifact_kb": {
            "txt_kb": txt_kb,
            "falb_kb": falb_kb,
            "flca_kb": flca_kb,
            "flca_save_ms": flca_save_ms,
            "flca_load_ms": flca_load_ms,
            "flca_reload_max_diff": flca_reload_max_diff,
        },
        "native_ms": {
            "n1_cpu1": nat_n1_cpu1_ms,
            "n16_cpu24": nat_n16_cpu24_ms,
            "n64_cpu24": nat_n64_cpu24_ms,
            "full_cpu1": nat_full_cpu1_ms,
            "full_cpu24": nat_full_cpu24_ms,
            "full_cuda": nat_full_cuda_ms,
            "full_auto": nat_full_auto_ms,
            "df_n1_cpu1": nat_df_n1_ms,
            "df_n64_cpu24": nat_df_n64_ms,
            "df_full_auto": nat_df_full_auto_ms,
            "full_cuda_rows_per_sec": (n_te / (nat_full_cuda_ms / 1000.0)) if nat_full_cuda_ms > 0 else 0.0,
        },
        "optimal": {
            "compress_s": opt_compress_s,
            "cpu_method": opt_model.cpu_method,
            "gpu_method": opt_model.gpu_method,
            "crossover_rows": opt_model.crossover_rows,
            "n1_auto_ms": opt_n1_ms,
            "n1_device": opt_n1_dev,
            "n16_auto_ms": opt_n16_ms,
            "n64_auto_ms": opt_n64_ms,
            "full_cpu1_ms": opt_full_cpu1_ms,
            "full_cpu24_ms": opt_full_cpu24_ms,
            "full_auto_ms": opt_full_auto_ms,
            "full_device": opt_full_dev,
            "full_auto_rows_per_sec": (n_te / (opt_full_auto_ms / 1000.0)) if opt_full_auto_ms > 0 else 0.0,
            "parity_cpu_max_diff": opt_parity_cpu,
            "parity_auto_max_diff": opt_parity_auto,
        },
        "dynamic": {
            "compress_s": dyn_compress_s,
            "cpu_method": dyn_model.cpu_method,
            "gpu_method": dyn_model.gpu_method,
            "crossover_rows": dyn_model.crossover_rows,
            "n1_auto_ms": dyn_n1_ms,
            "n1_device": dyn_n1_dev,
            "n16_auto_ms": dyn_n16_ms,
            "n64_auto_ms": dyn_n64_ms,
            "full_cpu1_ms": dyn_full_cpu1_ms,
            "full_cpu24_ms": dyn_full_cpu24_ms,
            "full_auto_ms": dyn_full_auto_ms,
            "full_device": dyn_full_dev,
            "full_auto_rows_per_sec": (n_te / (dyn_full_auto_ms / 1000.0)) if dyn_full_auto_ms > 0 else 0.0,
            "parity_cpu_max_diff": dyn_parity_cpu,
            "parity_auto_max_diff": dyn_parity_auto,
        },
    }


def run_falcata_dataset(
    name: str,
    data_id: int,
    task: str,
    amlb_task_id: Optional[int],
    cache_dir: Path,
    *,
    seed: int = 42,
    cpu_threads: int = 24,
    existing: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run all Falcata pure-tree evaluations on one dataset (exact 90:10 split)."""
    import falcata as flc  # noqa: PLC0415

    X_tr, X_te, y_tr, y_te, split_tag = get_split_90_10(name, data_id, task, amlb_task_id, cache_dir, seed=seed)
    n_cats = sum(1 for c in X_tr.columns if isinstance(X_tr[c].dtype, pd.CategoricalDtype))
    X_tr_f32 = df_to_falcata_float32(X_tr)
    X_te_f32 = df_to_falcata_float32(X_te)
    default_sel = "nn_logistic" if task == "binary" else "nn_ridge"

    print(
        f"\n{'=' * 78}\n[Falcata] {name} (OpenML {data_id}, {task}, {split_tag}) "
        f"train={len(X_tr):,} test={len(X_te):,} cols={X_tr.shape[1]} (cats={n_cats})\n{'=' * 78}",
        flush=True,
    )

    cache_compatible = (
        isinstance(existing, dict)
        and existing.get("seed", 42) == seed
        and existing.get("cpu_threads", 24) == cpu_threads
        and existing.get("split") == split_tag
        and existing.get("n_train") == int(len(X_tr))
        and existing.get("n_test") == int(len(X_te))
    )
    out: Dict[str, Any] = {
        "dataset": name,
        "openml_id": data_id,
        "amlb_task_id": amlb_task_id,
        "task": task,
        "split": split_tag,
        "seed": int(seed),
        "cpu_threads": int(cpu_threads),
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "n_cols": int(X_tr.shape[1]),
        "n_cats": int(n_cats),
        "variants": dict(existing["variants"]) if (cache_compatible and "variants" in existing) else {},
    }

    # 1. Single 5-fold CV GPU GBDT baseline
    single_spec = [
        flc.ModelSpec(
            name="gbdt_balanced",
            params={
                "boosting": "gbdt",
                "max_depth": 6,
                "num_leaves": 63,
                "learning_rate": 0.05,
                "feature_fraction": 0.75,
                "min_data_in_leaf": 20,
                "lambda_l2": 1.0,
            },
        )
    ]

    variant_configs: List[Tuple[str, Dict[str, Any]]] = [
        (
            "single_gbdt_2500r",
            {
                "specs": single_spec,
                "nfold": 5,
                "num_boost_round": 2500,
                "early_stopping_rounds": 75,
                "selector": "best",
                "include_oblique": False,
                "batch_mode": "by_family",
            },
        ),
        (
            "diverse_trees_fast",
            {
                "preset": "fast",
                "nfold": 5,
                "num_boost_round": 1000,
                "early_stopping_rounds": 50,
                "selector": default_sel,
                "include_oblique": True,
                "batch_mode": "all_at_once",
            },
        ),
        (
            "diverse_trees_full_2500r",
            {
                "preset": "automl",
                "nfold": 5,
                "num_boost_round": 2500,
                "early_stopping_rounds": 75,
                "selector": default_sel,
                "include_oblique": True,
                "batch_mode": "all_at_once",
            },
        ),
    ]
    if n_cats == 0:
        variant_configs.append(
            (
                "diverse_trees_axis_2500r",
                {
                    "preset": "automl",
                    "nfold": 5,
                    "num_boost_round": 2500,
                    "early_stopping_rounds": 75,
                    "selector": default_sel,
                    "include_oblique": False,
                    "batch_mode": "all_at_once",
                },
            )
        )

    for vname, cfg in variant_configs:
        if vname in out["variants"]:
            print(f"  [{vname:25s}] (cached, skipping)", flush=True)
            continue
        t0 = time.perf_counter()
        ens = flc.DiverseEnsemble(task=task, device_type="cuda", seed=seed, **cfg)
        ens.fit(X_tr, y_tr)
        fit_wall_s = time.perf_counter() - t0

        bst = ens.to_booster()
        primary_timings = dict(ens.timings_)
        primary_selected_trees = int(ens.selected_trees_)
        primary_n_selected = int(ens.selection_.n_selected) if ens.selection_ is not None else 0
        primary_summary_rows = list(ens.selected_summary())
        inf = _benchmark_falcata_booster_inference(
            bst,
            X_tr_f32,
            X_te_f32,
            X_te,
            y_te,
            task,
            cpu_threads=cpu_threads,
        )

        # Also record Caruana selector quality on the exact same OOF matrix (for ROC-AUC vs LogLoss)
        alt_caruana: Optional[Dict[str, Any]] = None
        if vname.startswith("diverse_trees_") and len(ens.specs_) > 1:
            t_c = time.perf_counter()
            res_c = ens.select("caruana")
            sel_c_s = time.perf_counter() - t_c
            c_pred = ens.predict(X_te_f32, device="cuda")
            alt_caruana = {
                "selector_s": sel_c_s,
                "n_selected": int(res_c.n_selected),
                "selected_trees": int(ens.selected_trees_),
                "metrics": eval_metrics(y_te, c_pred, task),
            }
            # Restore primary selector
            ens.select(default_sel)

        tot_trees = int(ens.total_trees_trained_)
        sel_trees = primary_selected_trees
        pruned_pct = 100.0 * (1.0 - (sel_trees / max(1, tot_trees)))
        train_s = float(primary_timings.get("train_total_s", fit_wall_s))
        selected_families = [
            {
                "name": r["name"],
                "weight": float(r["weight"]),
                "oof_metric": float(r.get("oof_metric", 0.0)),
                "effective_trees": int(r.get("effective_trees", 0)),
            }
            for r in primary_summary_rows
            if float(r["weight"]) > 0.0
        ]
        fam_vram = [
            float(st.get("peak_vram_mb", 0.0)) for st in getattr(ens, "family_stats_", []) if isinstance(st, dict)
        ]
        peak_vram_mb = max(fam_vram) if fam_vram else float(getattr(ens, "peak_vram_mb_", 0.0))

        out["variants"][vname] = {
            "fit_wall_s": fit_wall_s,
            "timings": primary_timings,
            "num_families": len(ens.specs_),
            "n_selected_families": primary_n_selected,
            "total_trees_trained": tot_trees,
            "selected_trees": sel_trees,
            "pruned_pct": pruned_pct,
            "trees_per_sec": (tot_trees / train_s) if train_s > 0 else 0.0,
            "peak_vram_mb": peak_vram_mb,
            "selected_families": selected_families,
            "alt_caruana": alt_caruana,
            "inference": inf,
        }
        m = inf["metrics_cpu"]
        primary_str = (
            f"AUC={m['roc_auc']:.5f} LL={m['logloss']:.5f} Acc={m['accuracy']:.4f}"
            if task == "binary"
            else f"RMSE={m['rmse']:.4f} R2={m['r2']:.5f}"
        )
        print(
            f"  [{vname:25s}] {primary_str} | fit={fit_wall_s:.2f}s (sel={ens.timings_.get('selector_s', 0):.3f}s "
            f"cmp={ens.timings_.get('compile_s', 0):.3f}s) | trees={tot_trees:,}->{sel_trees:,} ({pruned_pct:.1f}% pruned) | "
            f"opt={inf['optimal']['cpu_method']}({inf['optimal']['compress_s'] * 1e3:.1f}ms) "
            f"dyn={inf['dynamic']['cpu_method']}/{inf['dynamic']['gpu_method']}({inf['dynamic']['compress_s']:.2f}s) | "
            f"N=1:{inf['dynamic']['n1_auto_ms']:.3f}ms full:{inf['dynamic']['full_auto_ms']:.2f}ms({inf['dynamic']['full_device']})",
            flush=True,
        )
        del ens, bst
        gc.collect()

    return out


def run_autogluon_dataset(
    name: str,
    data_id: int,
    task: str,
    amlb_task_id: Optional[int],
    cache_dir: Path,
    *,
    ag_med_limit: int = 120,
    ag_best_limit: int = 240,
    ag_num_gpus: int = 0,
    existing: Optional[Dict[str, Any]] = None,
    seed: int = 42,
    cpu_threads: int = 24,
    work_parent: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run live AutoGluon 1.6.3 (medium & best) in isolation (no flaml OpenMP conflict)."""
    from autogluon.tabular import TabularPredictor  # noqa: PLC0415

    X_tr, X_te, y_tr, y_te, split_tag = get_split_90_10(name, data_id, task, amlb_task_id, cache_dir, seed=seed)
    n_te = len(X_te)
    print(
        f"\n{'=' * 78}\n[AutoGluon] {name} (OpenML {data_id}, {task}, {split_tag}) "
        f"train={len(X_tr):,} test={n_te:,}\n{'=' * 78}",
        flush=True,
    )

    cache_compatible = (
        isinstance(existing, dict)
        and existing.get("seed", 42) == seed
        and existing.get("split") == split_tag
        and existing.get("n_train") == int(len(X_tr))
        and existing.get("n_test") == int(n_te)
    )
    out: Dict[str, Any] = {
        "dataset": name,
        "openml_id": data_id,
        "amlb_task_id": amlb_task_id,
        "task": task,
        "split": split_tag,
        "seed": int(seed),
        "n_train": int(len(X_tr)),
        "n_test": int(n_te),
        "baselines": dict(existing["baselines"]) if (cache_compatible and "baselines" in existing) else {},
    }

    target_col = "__target__"
    tr_df = X_tr.copy()
    tr_df[target_col] = y_tr.astype(np.int32) if task == "binary" else y_tr.astype(np.float32)

    X_te_1 = X_te.iloc[:1].copy()
    X_te_16 = X_te.iloc[: min(16, n_te)].copy()
    X_te_64 = X_te.iloc[: min(64, n_te)].copy()

    ag_metric = "log_loss" if task == "binary" else "root_mean_squared_error"
    ag_problem = "binary" if task == "binary" else "regression"

    if work_parent is not None:
        work_parent.mkdir(parents=True, exist_ok=True)
    for preset_key, preset_name, time_limit in [
        ("autogluon_medium", "medium_quality", ag_med_limit),
        ("autogluon_best", "best_quality", ag_best_limit),
    ]:
        cached_entry = out["baselines"].get(preset_key)
        if (
            isinstance(cached_entry, dict)
            and cached_entry.get("time_limit_s") == time_limit
            and cached_entry.get("cpu_threads", 24) == cpu_threads
            and cached_entry.get("ag_num_gpus", 0) == ag_num_gpus
        ):
            print(f"  [{preset_key:18s}] (cached, skipping)", flush=True)
            continue
        work_dir = Path(
            tempfile.mkdtemp(
                prefix=f"ag_{name}_{preset_key}_",
                dir=str(work_parent) if work_parent is not None else None,
            )
        )
        try:
            t0 = time.perf_counter()
            predictor = TabularPredictor(
                label=target_col,
                problem_type=ag_problem,
                eval_metric=ag_metric,
                path=str(work_dir),
                verbosity=0,
            ).fit(
                train_data=tr_df,
                presets=preset_name,
                time_limit=time_limit,
                num_cpus=cpu_threads,
                num_gpus=ag_num_gpus,
            )
            fit_wall_s = time.perf_counter() - t0

            def _ag_pred(df_in: pd.DataFrame, _pred: Any = predictor) -> np.ndarray:
                if task == "binary":
                    return np.asarray(_pred.predict_proba(df_in, as_multiclass=False), dtype=np.float64)
                return np.asarray(_pred.predict(df_in), dtype=np.float64)

            n1_ms, _ = bench_ms(lambda: _ag_pred(X_te_1), min_repeats=3, max_repeats=10, target_s=0.15)
            n16_ms, _ = bench_ms(lambda: _ag_pred(X_te_16), min_repeats=3, max_repeats=10, target_s=0.15)
            n64_ms, _ = bench_ms(lambda: _ag_pred(X_te_64), min_repeats=3, max_repeats=10, target_s=0.15)
            full_ms, full_pred = bench_ms(lambda: _ag_pred(X_te), min_repeats=2, max_repeats=5, target_s=0.3)

            lb = predictor.leaderboard(silent=True)
            best_model = str(predictor.model_best)
            best_row = lb[lb["model"] == best_model].iloc[0] if len(lb) > 0 else None
            ens_fit_s = (
                float(best_row["fit_time_marginal"])
                if best_row is not None and "fit_time_marginal" in lb.columns
                else 0.0
            )
            disk_mb = dir_size_bytes(work_dir) / (1024.0 * 1024.0)
            metrics = eval_metrics(y_te, full_pred, task)

            out["baselines"][preset_key] = {
                "preset": preset_name,
                "time_limit_s": time_limit,
                "cpu_threads": int(cpu_threads),
                "ag_num_gpus": int(ag_num_gpus),
                "fit_wall_s": fit_wall_s,
                "ensemble_fit_s": ens_fit_s,
                "models_trained": int(len(lb)),
                "best_model": best_model,
                "disk_mb": disk_mb,
                "metrics": metrics,
                "inference_ms": {
                    "n1": n1_ms,
                    "n16": n16_ms,
                    "n64": n64_ms,
                    "full": full_ms,
                    "full_rows_per_sec": (n_te / (full_ms / 1000.0)) if full_ms > 0 else 0.0,
                },
            }
            p_str = (
                f"AUC={metrics['roc_auc']:.5f} LL={metrics['logloss']:.5f} Acc={metrics['accuracy']:.4f}"
                if task == "binary"
                else f"RMSE={metrics['rmse']:.4f} R2={metrics['r2']:.5f}"
            )
            print(
                f"  [{preset_key:18s}] {p_str} | fit={fit_wall_s:.1f}s models={len(lb)} best={best_model} "
                f"disk={disk_mb:.1f}MB | N=1:{n1_ms:.2f}ms N=64:{n64_ms:.2f}ms full:{full_ms:.1f}ms",
                flush=True,
            )
            del predictor
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
            gc.collect()

    return out


def run_flaml_dataset(
    name: str,
    data_id: int,
    task: str,
    amlb_task_id: Optional[int],
    cache_dir: Path,
    *,
    flaml_limit: int = 120,
    existing: Optional[Dict[str, Any]] = None,
    seed: int = 42,
    cpu_threads: int = 24,
) -> Dict[str, Any]:
    """Run live same-hardware FLAML 2.8.0 in isolation."""
    from flaml import AutoML  # noqa: PLC0415

    X_tr, X_te, y_tr, y_te, split_tag = get_split_90_10(name, data_id, task, amlb_task_id, cache_dir, seed=seed)
    n_te = len(X_te)
    print(
        f"\n{'=' * 78}\n[FLAML] {name} (OpenML {data_id}, {task}, {split_tag}) "
        f"train={len(X_tr):,} test={n_te:,}\n{'=' * 78}",
        flush=True,
    )

    cache_compatible = (
        isinstance(existing, dict)
        and existing.get("seed", 42) == seed
        and existing.get("split") == split_tag
        and existing.get("n_train") == int(len(X_tr))
        and existing.get("n_test") == int(n_te)
    )
    out: Dict[str, Any] = {
        "dataset": name,
        "openml_id": data_id,
        "amlb_task_id": amlb_task_id,
        "task": task,
        "split": split_tag,
        "seed": int(seed),
        "n_train": int(len(X_tr)),
        "n_test": int(n_te),
        "baselines": dict(existing["baselines"]) if (cache_compatible and "baselines" in existing) else {},
    }
    cached_flaml = out["baselines"].get("flaml")
    if (
        isinstance(cached_flaml, dict)
        and cached_flaml.get("time_limit_s") == flaml_limit
        and cached_flaml.get("cpu_threads", 24) == cpu_threads
    ):
        print("  [flaml             ] (cached, skipping)", flush=True)
        return out

    X_te_1 = X_te.iloc[:1].copy()
    X_te_16 = X_te.iloc[: min(16, n_te)].copy()
    X_te_64 = X_te.iloc[: min(64, n_te)].copy()

    flaml_metric = "log_loss" if task == "binary" else "rmse"
    flaml_task = "classification" if task == "binary" else "regression"
    y_tr_flaml = y_tr.astype(np.int32) if task == "binary" else y_tr.astype(np.float32)

    automl = AutoML()
    t0 = time.perf_counter()
    automl.fit(
        X_train=X_tr,
        y_train=y_tr_flaml,
        task=flaml_task,
        metric=flaml_metric,
        time_budget=flaml_limit,
        estimator_list=["lgbm", "xgboost", "catboost", "rf", "extra_tree"],
        n_jobs=cpu_threads,
        seed=seed,
        verbose=0,
    )
    flaml_fit_s = time.perf_counter() - t0

    def _flaml_pred(df_in: pd.DataFrame, _am: Any = automl) -> np.ndarray:
        if task == "binary":
            return np.asarray(_am.predict_proba(df_in)[:, 1], dtype=np.float64)
        return np.asarray(_am.predict(df_in), dtype=np.float64)

    f_n1_ms, _ = bench_ms(lambda: _flaml_pred(X_te_1), min_repeats=3, max_repeats=15, target_s=0.1)
    f_n16_ms, _ = bench_ms(lambda: _flaml_pred(X_te_16), min_repeats=3, max_repeats=15, target_s=0.1)
    f_n64_ms, _ = bench_ms(lambda: _flaml_pred(X_te_64), min_repeats=3, max_repeats=15, target_s=0.1)
    f_full_ms, f_full_pred = bench_ms(lambda: _flaml_pred(X_te), min_repeats=3, max_repeats=10, target_s=0.2)

    import pickle  # noqa: PLC0415

    flaml_disk_mb = len(pickle.dumps(automl.model)) / (1024.0 * 1024.0)
    f_metrics = eval_metrics(y_te, f_full_pred, task)
    out["baselines"]["flaml"] = {
        "time_limit_s": flaml_limit,
        "cpu_threads": int(cpu_threads),
        "fit_wall_s": flaml_fit_s,
        "best_estimator": str(automl.best_estimator),
        "best_config_train_time_s": float(getattr(automl, "best_config_train_time", 0.0) or 0.0),
        "time_to_find_best_s": float(getattr(automl, "time_to_find_best_model", 0.0) or 0.0),
        "disk_mb": flaml_disk_mb,
        "metrics": f_metrics,
        "inference_ms": {
            "n1": f_n1_ms,
            "n16": f_n16_ms,
            "n64": f_n64_ms,
            "full": f_full_ms,
            "full_rows_per_sec": (n_te / (f_full_ms / 1000.0)) if f_full_ms > 0 else 0.0,
        },
    }
    p_str = (
        f"AUC={f_metrics['roc_auc']:.5f} LL={f_metrics['logloss']:.5f} Acc={f_metrics['accuracy']:.4f}"
        if task == "binary"
        else f"RMSE={f_metrics['rmse']:.4f} R2={f_metrics['r2']:.5f}"
    )
    print(
        f"  [{'flaml':18s}] {p_str} | fit={flaml_fit_s:.1f}s best={automl.best_estimator} "
        f"disk={flaml_disk_mb:.2f}MB | N=1:{f_n1_ms:.2f}ms N=64:{f_n64_ms:.2f}ms full:{f_full_ms:.1f}ms",
        flush=True,
    )
    del automl
    gc.collect()
    return out


def extract_amlb_reference(csv_path: Path) -> Dict[str, Any]:
    """Extract official AMLB 2023Q2 fold-0 results for all 6 matched tasks."""
    df = pd.read_csv(csv_path)
    fws = [
        "AutoGluon_benchmark",
        "AutoGluon_hq",
        "AutoGluon_hq_il001",
        "lightautoml",
        "flaml",
        "H2OAutoML",
        "autosklearn2",
    ]
    ref: Dict[str, Any] = {}
    for name, (_, tid, task) in AMLB_TASKS.items():
        sub = df[(df["id"].astype(str).str.endswith("/" + str(tid))) & (df["fold"] == 0) & (df["framework"].isin(fws))]
        sub = sub.drop_duplicates(subset=["framework", "constraint"], keep="last")
        entries: Dict[str, Any] = {}
        for _, row in sub.iterrows():
            key = f"{row['framework']}_{row['constraint']}"
            entries[key] = {
                "framework": str(row["framework"]),
                "constraint": str(row["constraint"]),
                "training_duration_s": float(row["training_duration"]) if pd.notna(row["training_duration"]) else None,
                "predict_duration_s": float(row["predict_duration"]) if pd.notna(row["predict_duration"]) else None,
                "infer_n1_ms": float(row["infer_batch_size_df_1"]) * 1000.0
                if pd.notna(row.get("infer_batch_size_df_1"))
                else None,
                "models_count": int(row["models_count"]) if pd.notna(row.get("models_count")) else None,
                "metrics": (
                    {
                        "roc_auc": float(row["auc"]) if pd.notna(row["auc"]) else None,
                        "logloss": float(row["logloss"]) if pd.notna(row["logloss"]) else None,
                        "accuracy": float(row["acc"]) if pd.notna(row["acc"]) else None,
                    }
                    if task == "binary"
                    else {
                        "rmse": float(row["rmse"]) if pd.notna(row["rmse"]) else None,
                        "mae": float(row["mae"]) if pd.notna(row["mae"]) else None,
                        "r2": float(row["r2"]) if pd.notna(row["r2"]) else None,
                    }
                ),
            }
        ref[name] = {"amlb_task_id": tid, "task": task, "entries": entries}
    return ref


def main() -> None:
    parser = argparse.ArgumentParser(description="Falcata Diverse-Trees Only vs SOTA AutoML (90:10 splits)")
    parser.add_argument("--phase", choices=["falcata", "autogluon", "flaml", "merge"], required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/falcata-automl-datasets"))
    parser.add_argument("--out-dir", type=Path, default=Path("./results/diverse_trees_vs_sota_automl"))
    parser.add_argument("--datasets", nargs="*", default=None, help="Optional subset of dataset names")
    parser.add_argument("--ag-med-limit", type=int, default=120)
    parser.add_argument("--ag-best-limit", type=int, default=240)
    parser.add_argument("--flaml-limit", type=int, default=120)
    parser.add_argument("--ag-num-gpus", type=int, default=0)
    parser.add_argument("--skip-flaml", action="store_true")
    parser.add_argument("--cpu-threads", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    selected = (
        [d for d in BENCHMARK_DATASETS if d[0] in set(args.datasets)] if args.datasets else list(BENCHMARK_DATASETS)
    )

    if args.phase == "falcata":
        out_path = args.out_dir / "falcata_results.json"
        data: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.exists() else {"datasets": {}}
        for name, did, task, tid in selected:
            res = run_falcata_dataset(
                name,
                did,
                task,
                tid,
                args.cache_dir,
                seed=args.seed,
                cpu_threads=args.cpu_threads,
                existing=data["datasets"].get(name),
            )
            data["datasets"][name] = res
            out_path.write_text(json.dumps(_round_json(data), indent=2))
        print(f"\nSaved Falcata results -> {out_path}", flush=True)

    elif args.phase == "autogluon":
        out_path = args.out_dir / "automl_results.json"
        data = json.loads(out_path.read_text()) if out_path.exists() else {"datasets": {}}
        for name, did, task, tid in selected:
            res = run_autogluon_dataset(
                name,
                did,
                task,
                tid,
                args.cache_dir,
                ag_med_limit=args.ag_med_limit,
                ag_best_limit=args.ag_best_limit,
                ag_num_gpus=args.ag_num_gpus,
                existing=data["datasets"].get(name),
                seed=args.seed,
                cpu_threads=args.cpu_threads,
                work_parent=args.out_dir / "_ag_tmp",
            )
            data["datasets"][name] = res
            out_path.write_text(json.dumps(_round_json(data), indent=2))
        print(f"\nSaved AutoGluon results -> {out_path}", flush=True)

    elif args.phase == "flaml":
        out_path = args.out_dir / "automl_results.json"
        data = json.loads(out_path.read_text()) if out_path.exists() else {"datasets": {}}
        for name, did, task, tid in selected:
            res = run_flaml_dataset(
                name,
                did,
                task,
                tid,
                args.cache_dir,
                flaml_limit=args.flaml_limit,
                existing=data["datasets"].get(name),
                seed=args.seed,
                cpu_threads=args.cpu_threads,
            )
            data["datasets"][name] = res
            out_path.write_text(json.dumps(_round_json(data), indent=2))
        print(f"\nSaved FLAML results -> {out_path}", flush=True)

    elif args.phase == "merge":
        flc_data = json.loads((args.out_dir / "falcata_results.json").read_text())
        aml_data = json.loads((args.out_dir / "automl_results.json").read_text())
        for ds_name, flc_rec in flc_data["datasets"].items():
            aml_rec = aml_data["datasets"].get(ds_name)
            if aml_rec is None:
                continue
            for field in ("split", "n_train", "n_test"):
                if flc_rec.get(field) != aml_rec.get(field):
                    raise ValueError(
                        f"Merge mismatch for {ds_name!r} on {field}: "
                        f"falcata={flc_rec.get(field)!r} vs automl={aml_rec.get(field)!r}"
                    )
            if flc_rec.get("seed", 42) != aml_rec.get("seed", 42):
                raise ValueError(
                    f"Merge seed mismatch for {ds_name!r}: "
                    f"falcata={flc_rec.get('seed', 42)!r} vs automl={aml_rec.get('seed', 42)!r}"
                )
        amlb_csv = args.cache_dir / "amlb_ref" / "amlb_2023Q2.csv"
        amlb_ref = extract_amlb_reference(amlb_csv) if amlb_csv.exists() else {}
        merged = {
            "benchmark": "diverse_trees_only_vs_sota_automl_90_10",
            "hardware": "NVIDIA GeForce RTX 5090 (32 GB VRAM, SM 120) + Intel Core Ultra 9 285K (24 cores, AVX2)",
            "falcata": flc_data["datasets"],
            "automl_live": aml_data["datasets"],
            "amlb_2023q2_fold0": amlb_ref,
        }
        final_path = args.out_dir / "merged_results.json"
        final_path.write_text(json.dumps(_round_json(merged), indent=2))
        print(f"Merged full results -> {final_path}", flush=True)


if __name__ == "__main__":
    main()
