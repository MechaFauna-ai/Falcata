#!/usr/bin/env python3
# coding: utf-8
"""Comprehensive benchmark for Painsky & Rosset Lossless Entropy Encoding.

Compares on-disk/in-RAM size, encode/decode time, per-stream bit breakdown, and
inference latency against:
  - Falcata Text model (.txt)
  - Falcata Text + gzip (level 9)
  - Falcata FALB binary (raw, uncompressed)
  - Falcata FALB binary + zlib (default)
  - Painsky & Rosset Lossless Entropy Encoding (with and without interval narrowing)
"""

import gzip
import json
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.datasets import fetch_california_housing, load_breast_cancer
from sklearn.model_selection import train_test_split

import falcata as flc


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


def measure_model(
    ds_name: str,
    label: str,
    bst: flc.Booster,
    X_te: np.ndarray,
    fit_s: float,
    extra: Dict[str, Any],
) -> Dict[str, Any]:
    txt_bytes = bst.model_to_string().encode("utf-8")
    txt_gz_bytes = gzip.compress(txt_bytes, compresslevel=9)

    with tempfile.TemporaryDirectory() as td:
        falb_raw_path = Path(td) / "raw.falb"
        falb_z_path = Path(td) / "zlib.falb"
        falb_slim_path = Path(td) / "slim.falb"
        bst.save_model(str(falb_raw_path), format="falb", compress_level=0)
        bst.save_model(str(falb_z_path), format="falb", compress_level=6)
        bst.save_model(
            str(falb_slim_path),
            format="falb",
            compress_level=6,
            with_stats=False,
            with_diagnostics=False,
        )
        falb_raw_sz = falb_raw_path.stat().st_size
        falb_z_sz = falb_z_path.stat().st_size
        falb_slim_sz = falb_slim_path.stat().st_size

    enc = bst.compress("lossless-encoding", use_interval_narrowing=True, use_depth_conditioning=True)
    enc_plain = bst.compress("lossless-encoding", use_interval_narrowing=False, use_depth_conditioning=False)

    rebuilt = enc.to_booster()
    dec_s = enc.last_decompress_time_s
    max_err = float(np.max(np.abs(rebuilt.predict(X_te) - bst.predict(X_te))))

    ex = enc.stats.extra
    row = {
        "dataset": ds_name,
        "model": label,
        "fit_s": round(fit_s, 4),
        "trees": enc.stats.original_num_trees,
        "nodes": enc.stats.original_num_nodes,
        "txt_kb": round(len(txt_bytes) / 1024.0, 1),
        "txt_gz_kb": round(len(txt_gz_bytes) / 1024.0, 1),
        "falb_raw_kb": round(falb_raw_sz / 1024.0, 1),
        "falb_z_kb": round(falb_z_sz / 1024.0, 1),
        "falb_slim_kb": round(falb_slim_sz / 1024.0, 1),
        "pr_kb": round(enc.stats.compressed_size_bytes / 1024.0, 1),
        "pr_no_cond_kb": round(enc_plain.stats.compressed_size_bytes / 1024.0, 1),
        "ratio_vs_txt": round(len(txt_bytes) / max(enc.stats.compressed_size_bytes, 1), 2),
        "ratio_vs_txt_gz": round(len(txt_gz_bytes) / max(enc.stats.compressed_size_bytes, 1), 2),
        "ratio_vs_falb_z": round(falb_z_sz / max(enc.stats.compressed_size_bytes, 1), 2),
        "ratio_vs_falb_slim": round(falb_slim_sz / max(enc.stats.compressed_size_bytes, 1), 2),
        "bits_per_node": round(ex["bits_per_node"], 2),
        "enc_ms": round(enc.stats.compress_time_s * 1000.0, 2),
        "dec_ms": round(dec_s * 1000.0, 2),
        "max_err": max_err,
        "topo_kb": round(ex["topology_bytes"] / 1024.0, 2),
        "feat_kb": round(ex["feature_bytes"] / 1024.0, 2),
        "thr_kb": round((ex["threshold_dict_bytes"] + ex["threshold_idx_bytes"]) / 1024.0, 2),
        "leaf_kb": round(ex["leaf_bytes"] / 1024.0, 2),
        "used_leaf_dict": ex["used_leaf_dict"],
        **extra,
    }
    print(
        f"{ds_name:14s} | {label:18s} | txt={row['txt_kb']:7.1f}KB gz={row['txt_gz_kb']:6.1f}KB "
        f"falb_z={row['falb_z_kb']:6.1f}KB slim={row['falb_slim_kb']:6.1f}KB | PR={row['pr_kb']:6.1f}KB "
        f"({row['ratio_vs_txt']:5.1f}x vs txt, {row['ratio_vs_falb_slim']:.2f}x vs falb_slim, {row['bits_per_node']:5.1f} b/node) | "
        f"enc={row['enc_ms']:6.1f}ms dec={row['dec_ms']:5.1f}ms err={max_err:.1e}",
        flush=True,
    )
    return row


def main() -> None:
    datasets = load_datasets()
    single_rows: List[Dict[str, Any]] = []
    configs = [
        ("california", "gbdt", 200, 6, 63),
        ("california", "rf", 200, 6, 63),
        ("california", "rf", 100, 10, 512),
        ("higgs_100k", "gbdt", 200, 6, 63),
        ("higgs_100k", "gbdt", 500, 6, 63),
        ("higgs_100k", "rf", 200, 8, 255),
        ("higgs_100k", "rf", 100, -1, 1024),
        ("breast_cancer", "rf", 200, 6, 31),
    ]
    print("=== Single-Model Lossless Entropy Encoding Benchmarks ===")
    for ds_name, boosting, n_trees, max_depth, num_leaves in configs:
        if ds_name not in datasets:
            continue
        X_tr, y_tr, X_te, _, task = datasets[ds_name]
        params: Dict[str, Any] = {
            "boosting": boosting,
            "objective": "binary" if task == "binary" else "regression",
            "max_depth": max_depth,
            "num_leaves": num_leaves,
            "min_data_in_leaf": 10,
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
        single_rows.append(measure_model(ds_name, f"{boosting}_T{n_trees}_L{num_leaves}", bst, X_te, fit_s, {}))

    print("\n=== DiverseEnsemble (Zoo -> NN-Logistic / NN-Ridge Subset -> Lossless Entropy Encoding) ===")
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
                name="rf_deep",
                params={
                    "boosting": "rf",
                    "max_depth": 10,
                    "num_leaves": 255,
                    "bagging_fraction": 0.8,
                    "bagging_freq": 1,
                    "feature_fraction": 0.7,
                    **({"rf_breiman_leaves": True} if task == "binary" else {}),
                },
                num_boost_round=100,
                early_stopping_rounds=0,
            ),
            flc.ModelSpec(
                name="ert_deep",
                params={
                    "boosting": "rf",
                    "extra_trees": True,
                    "max_depth": 10,
                    "num_leaves": 255,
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
            measure_model(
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

    Path("/tmp/bench_lossless_encoding_results.json").write_text(
        json.dumps({"single": single_rows, "diverse_ensemble": ens_rows}, indent=2)
    )


if __name__ == "__main__":
    main()
