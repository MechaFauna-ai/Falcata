#!/usr/bin/env python3
"""Apple Silicon (M4) benchmark suite for Falcata.

Measures dataset construction, training throughput, dense prediction latency
(raw & normal), held-out quality metrics, model MD5 fingerprints, and per-regime
peak RSS across 8 representative tabular workloads on ``cpu`` or ``metal``.

Synthetic tabular datasets (correlated features, realistic non-linear signal,
~2% NaNs, plus a mixed numeric + categorical variant) are deterministically
generated and cached as ``.npz`` files in ``/tmp/falcata_m4_bench_cache``.

Each regime executes in an isolated worker subprocess so peak RSS reflects
that regime alone and allocator/GPU state does not leak across regimes.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

# Ensure python-package is importable when run directly without PYTHONPATH.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_PY_PKG = _REPO_ROOT / "python-package"
if str(_PY_PKG) not in sys.path:
    sys.path.insert(0, str(_PY_PKG))

import falcata as lgb  # noqa: E402

DEFAULT_CACHE_DIR = Path("/tmp/falcata_m4_bench_cache")
DEFAULT_SEED = 42

REGIME_ORDER = [
    "reg_shallow",
    "bin_deep",
    "wide_ff01",
    "wide_ff10",
    "large_higgs",
    "multiclass_7",
    "cat_bin",
    "predict_dense",
]

REGIMES: Dict[str, Dict[str, Any]] = {
    "reg_shallow": {
        "dataset": "ds_200k_50_reg",
        "task": "regression",
        "objective": "regression",
        "max_depth": 6,
        "num_leaves": 63,
        "rounds": 200,
        "learning_rate": 0.1,
    },
    "bin_deep": {
        "dataset": "ds_200k_50_bin",
        "task": "binary",
        "objective": "binary",
        "max_depth": 10,
        "num_leaves": 1023,
        "rounds": 100,
        "learning_rate": 0.1,
    },
    "wide_ff01": {
        "dataset": "ds_200k_500_reg",
        "task": "regression",
        "objective": "regression",
        "max_depth": 8,
        "num_leaves": 255,
        "feature_fraction": 0.1,
        "rounds": 100,
        "learning_rate": 0.1,
    },
    "wide_ff10": {
        "dataset": "ds_200k_500_reg",
        "task": "regression",
        "objective": "regression",
        "max_depth": 8,
        "num_leaves": 255,
        "feature_fraction": 1.0,
        "rounds": 100,
        "learning_rate": 0.1,
    },
    "large_higgs": {
        "dataset": "ds_1m_28_bin",
        "task": "binary",
        "objective": "binary",
        "max_depth": 8,
        "num_leaves": 255,
        "rounds": 100,
        "learning_rate": 0.1,
    },
    "multiclass_7": {
        "dataset": "ds_200k_54_mc7",
        "task": "multiclass",
        "objective": "multiclass",
        "num_class": 7,
        "max_depth": 8,
        "num_leaves": 255,
        "rounds": 30,
        "learning_rate": 0.1,
    },
    "cat_bin": {
        "dataset": "ds_200k_20_cat",
        "task": "binary",
        "objective": "binary",
        "max_depth": 8,
        "num_leaves": 255,
        "rounds": 100,
        "learning_rate": 0.1,
        "categorical_feature": [15, 16, 17, 18, 19],
    },
    "predict_dense": {
        "task": "predict",
        "workloads": [
            {
                "name": "200k_50_500t",
                "dataset": "ds_200k_50_bin",
                "n_rows": 200_000,
                "n_features": 50,
                "rounds": 500,
                "max_depth": 8,
                "num_leaves": 255,
            },
            {
                "name": "1m_28_200t",
                "dataset": "ds_1m_28_bin",
                "n_rows": 1_000_000,
                "n_features": 28,
                "rounds": 200,
                "max_depth": 8,
                "num_leaves": 255,
            },
        ],
    },
}


def _peak_rss_mb() -> float:
    """Return peak RSS of the current process in MiB (macOS reports bytes, Linux KiB)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(ru) / (1024.0 * 1024.0)
    return float(ru) / 1024.0


def _tree_md5(model_str: str) -> str:
    """MD5 over the tree section (excluding trailing parameters block)."""
    tree_section = model_str.split("\nparameters:", maxsplit=1)[0]
    return hashlib.md5(tree_section.encode("utf-8")).hexdigest()


def _correlated_features(rng: np.random.Generator, n: int, m: int) -> np.ndarray:
    """Generate correlated float32 tabular features quickly via a low-rank factor + AR(1) mix."""
    k_factors = min(m, 16)
    z = rng.standard_normal((n, k_factors), dtype=np.float32)
    w = rng.standard_normal((k_factors, m), dtype=np.float32) / math.sqrt(k_factors)
    eps = rng.standard_normal((n, m), dtype=np.float32)
    X = 0.65 * (z @ w) + 0.75 * eps
    # Add short-range neighbor correlation across adjacent columns.
    if m > 1:
        X[:, 1:] = 0.85 * X[:, 1:] + 0.35 * X[:, :-1]
    return np.ascontiguousarray(X, dtype=np.float32)


def _nonlinear_signal(rng: np.random.Generator, X: np.ndarray) -> np.ndarray:
    """Compute a realistic non-linear tabular signal spread across all columns."""
    n, m = X.shape
    w_lin = rng.standard_normal(m, dtype=np.float32) / math.sqrt(m)
    sig = X @ w_lin

    # Non-linear interactions across strided feature triples so feature_fraction < 1.0 stays informative.
    n_terms = max(8, min(32, m // 2))
    idx_a = rng.integers(0, m, size=n_terms)
    idx_b = rng.integers(0, m, size=n_terms)
    idx_c = rng.integers(0, m, size=n_terms)
    weights = rng.standard_normal(n_terms, dtype=np.float32) / math.sqrt(n_terms)

    for t in range(n_terms):
        xa = X[:, idx_a[t]]
        xb = X[:, idx_b[t]]
        xc = X[:, idx_c[t]]
        mode = t % 4
        if mode == 0:
            term = np.sin(xa * 1.3) * np.maximum(xb, 0.0)
        elif mode == 1:
            term = np.tanh(xa - xb) * (xc * 0.5)
        elif mode == 2:
            term = np.where(xa > 0.25, xb * xb * 0.4, -np.abs(xc) * 0.6)
        else:
            term = np.cos(xa + xb * 0.7) + 0.3 * xa * xc
        sig += weights[t] * term.astype(np.float32)
    return sig.astype(np.float32)


def _inject_nans(rng: np.random.Generator, X: np.ndarray, nan_frac: float = 0.02) -> np.ndarray:
    """Inject ~nan_frac NaNs using uint8 threshold mask to keep peak memory small."""
    if nan_frac <= 0.0:
        return X
    thresh = max(1, int(round(nan_frac * 256.0)))
    mask = rng.integers(0, 256, size=X.shape, dtype=np.uint8) < thresh
    X[mask] = np.nan
    return X


def _generate_dataset(name: str, cache_dir: Path) -> Path:
    """Generate and atomically cache a deterministic dataset .npz if missing."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"{name}.npz"
    if out_path.exists():
        return out_path

    if name in ("ds_200k_50_reg", "ds_200k_50_bin"):
        # Share the exact same 200K+50K x 50 feature matrix seed, vary target type.
        rng = np.random.default_rng(1001)
        n_tr, n_te, m = 200_000, 50_000, 50
        X = _correlated_features(rng, n_tr + n_te, m)
        sig = _nonlinear_signal(rng, X)
        _inject_nans(rng, X, 0.02)
        if name == "ds_200k_50_reg":
            y = (sig + 0.25 * np.std(sig) * rng.standard_normal(n_tr + n_te, dtype=np.float32)).astype(np.float32)
        else:
            logits = 2.0 * (sig - np.median(sig)) / max(float(np.std(sig)), 1e-6)
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
            y = (rng.random(n_tr + n_te, dtype=np.float32) < probs).astype(np.float32)

    elif name == "ds_200k_500_reg":
        rng = np.random.default_rng(1002)
        n_tr, n_te, m = 200_000, 50_000, 500
        X = _correlated_features(rng, n_tr + n_te, m)
        sig = _nonlinear_signal(rng, X)
        _inject_nans(rng, X, 0.02)
        y = (sig + 0.25 * np.std(sig) * rng.standard_normal(n_tr + n_te, dtype=np.float32)).astype(np.float32)

    elif name == "ds_1m_28_bin":
        rng = np.random.default_rng(1003)
        n_tr, n_te, m = 1_000_000, 100_000, 28
        X = _correlated_features(rng, n_tr + n_te, m)
        sig = _nonlinear_signal(rng, X)
        _inject_nans(rng, X, 0.02)
        logits = 2.0 * (sig - np.median(sig)) / max(float(np.std(sig)), 1e-6)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
        y = (rng.random(n_tr + n_te, dtype=np.float32) < probs).astype(np.float32)

    elif name == "ds_200k_54_mc7":
        rng = np.random.default_rng(1004)
        n_tr, n_te, m, k_cls = 200_000, 50_000, 54, 7
        X = _correlated_features(rng, n_tr + n_te, m)
        logits = np.empty((n_tr + n_te, k_cls), dtype=np.float32)
        for c in range(k_cls):
            logits[:, c] = _nonlinear_signal(rng, X)
        _inject_nans(rng, X, 0.02)
        logits += 0.35 * rng.standard_normal(logits.shape, dtype=np.float32)
        y = np.argmax(logits, axis=1).astype(np.float32)

    elif name == "ds_200k_20_cat":
        rng = np.random.default_rng(1005)
        n_tr, n_te, m = 200_000, 50_000, 20
        n_tot = n_tr + n_te
        X_num = _correlated_features(rng, n_tot, 15)
        sig = _nonlinear_signal(rng, X_num)
        _inject_nans(rng, X_num, 0.02)

        cat_cards = [12, 25, 48, 75, 100]
        X_cat = np.empty((n_tot, 5), dtype=np.float32)
        for j, card in enumerate(cat_cards):
            probs_cat = 1.0 / (np.arange(1, card + 1, dtype=np.float64) ** 1.1)
            probs_cat /= probs_cat.sum()
            codes = rng.choice(card, size=n_tot, p=probs_cat).astype(np.int32)
            cat_eff = rng.standard_normal(card, dtype=np.float32) * 0.45
            sig += cat_eff[codes] * (1.0 + 0.3 * np.tanh(np.nan_to_num(X_num[:, j])))
            col_f32 = codes.astype(np.float32)
            # ~2% missing in categorical columns as well
            nan_mask = rng.integers(0, 256, size=n_tot, dtype=np.uint8) < 5
            col_f32[nan_mask] = np.nan
            X_cat[:, j] = col_f32

        X = np.ascontiguousarray(np.hstack([X_num, X_cat]), dtype=np.float32)
        logits = 2.0 * (sig - np.median(sig)) / max(float(np.std(sig)), 1e-6)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
        y = (rng.random(n_tot, dtype=np.float32) < probs).astype(np.float32)

    else:
        raise ValueError(f"Unknown dataset name: {name}")

    X_train = np.ascontiguousarray(X[:n_tr], dtype=np.float32)
    y_train = np.ascontiguousarray(y[:n_tr], dtype=np.float32)
    X_test = np.ascontiguousarray(X[n_tr:], dtype=np.float32)
    y_test = np.ascontiguousarray(y[n_tr:], dtype=np.float32)

    tmp_path = cache_dir / f".tmp_{name}_{os.getpid()}.npz"
    np.savez(tmp_path, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test)
    os.replace(tmp_path, out_path)
    return out_path


def _load_dataset(name: str, cache_dir: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    path = _generate_dataset(name, cache_dir)
    with np.load(path) as data:
        X_train = np.ascontiguousarray(data["X_train"], dtype=np.float32)
        y_train = np.ascontiguousarray(data["y_train"], dtype=np.float32)
        X_test = np.ascontiguousarray(data["X_test"], dtype=np.float32)
        y_test = np.ascontiguousarray(data["y_test"], dtype=np.float32)
    return X_train, y_train, X_test, y_test


def _roc_auc_fast(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact empirical ROC AUC in pure NumPy (avoids importing sklearn OpenMP runtime)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_true == 1
    n_pos = int(pos.sum())
    n_neg = len(y_true) - n_pos
    order = np.argsort(y_score, kind="mergesort")
    s = y_score[order]
    starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
    ends = np.r_[starts[1:], len(s)]
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.repeat((starts + ends - 1) * 0.5, ends - starts)
    return float((ranks[pos].sum() - n_pos * (n_pos - 1) * 0.5) / (n_pos * n_neg))


def _compute_quality(task: str, y_test: np.ndarray, preds: np.ndarray) -> Dict[str, float]:
    eps = 1e-12
    if task == "regression":
        rmse = float(np.sqrt(np.mean((preds.astype(np.float64) - y_test.astype(np.float64)) ** 2)))
        return {"rmse": rmse}
    if task == "binary":
        p = np.clip(preds.astype(np.float64), eps, 1.0 - eps)
        yt = y_test.astype(np.float64)
        logloss = float(-np.mean(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p)))
        auc = _roc_auc_fast(yt, p)
        return {"auc": auc, "logloss": logloss}
    if task == "multiclass":
        yt = y_test.astype(np.int64)
        p = np.clip(preds.astype(np.float64), eps, 1.0)
        p /= p.sum(axis=1, keepdims=True)
        multi_logloss = float(-np.mean(np.log(p[np.arange(len(yt)), yt])))
        accuracy = float(np.mean(np.argmax(p, axis=1) == yt))
        return {"multi_logloss": multi_logloss, "accuracy": accuracy}
    raise ValueError(f"Unknown task: {task}")


def _build_params(cfg: Dict[str, Any], device: str, threads: int, quant_mode: str) -> Dict[str, Any]:
    params: Dict[str, Any] = {
        "objective": cfg["objective"],
        "learning_rate": cfg["learning_rate"],
        "max_depth": cfg["max_depth"],
        "num_leaves": cfg["num_leaves"],
        "max_bin": 255,
        "device_type": device,
        "num_threads": threads,
        "seed": DEFAULT_SEED,
        "verbose": -1,
        "metric": "None",
    }
    if "num_class" in cfg:
        params["num_class"] = cfg["num_class"]
    if "feature_fraction" in cfg:
        params["feature_fraction"] = cfg["feature_fraction"]
    if device == "cpu":
        params["quant_mode"] = "none"
    elif quant_mode != "auto":
        params["quant_mode"] = quant_mode
    return params


def _run_train_regime(
    *,
    name: str,
    cfg: Dict[str, Any],
    device: str,
    threads: int,
    quant_mode: str,
    warmup: int,
    repeats: int,
    cache_dir: Path,
) -> Dict[str, Any]:
    X_train, y_train, X_test, y_test = _load_dataset(cfg["dataset"], cache_dir)
    params = _build_params(cfg, device, threads, quant_mode)
    cat_feat = cfg.get("categorical_feature", "auto")

    # 1. Time Dataset construction (warmup + repeats)
    construct_times: List[float] = []
    dtrain = None
    for i in range(warmup + repeats):
        dtrain = None
        t0 = time.perf_counter()
        ds = lgb.Dataset(X_train, label=y_train, params=params, categorical_feature=cat_feat)
        ds.construct()
        dt = time.perf_counter() - t0
        if i >= warmup:
            construct_times.append(dt)
        dtrain = ds

    assert dtrain is not None
    # 2. Time Booster training (warmup + repeats) on constructed Dataset
    train_times: List[float] = []
    bst = None
    for i in range(warmup + repeats):
        t0 = time.perf_counter()
        model = lgb.train(params, dtrain, num_boost_round=cfg["rounds"])
        dt = time.perf_counter() - t0
        if i >= warmup:
            train_times.append(dt)
        bst = model

    assert bst is not None
    num_trees = int(bst.num_trees())

    # 3. Time prediction on held-out X_test (warmup + repeats)
    predict_times: List[float] = []
    preds = None
    for i in range(warmup + repeats):
        t0 = time.perf_counter()
        out = bst.predict(X_test, device=device)
        dt = time.perf_counter() - t0
        if i >= warmup:
            predict_times.append(dt)
        preds = out

    assert isinstance(preds, np.ndarray)
    quality = _compute_quality(cfg["task"], y_test, preds)
    model_md5 = _tree_md5(bst.model_to_string())

    construct_med = float(np.median(construct_times))
    train_med = float(np.median(train_times))
    predict_med = float(np.median(predict_times))

    return {
        "regime": name,
        "device": device,
        "task": cfg["task"],
        "n_train": int(X_train.shape[0]),
        "n_test": int(X_test.shape[0]),
        "n_features": int(X_train.shape[1]),
        "rounds": int(cfg["rounds"]),
        "num_trees": num_trees,
        "dataset_construct_s": construct_med,
        "train_s": train_med,
        "train_times_s": [float(x) for x in train_times],
        "ms_per_tree": (train_med * 1000.0) / max(num_trees, 1),
        "predict_s": predict_med,
        "predict_times_s": [float(x) for x in predict_times],
        "quality": quality,
        "model_md5": model_md5,
        "peak_rss_mb": _peak_rss_mb(),
    }


def _get_or_train_predict_model(
    wl: Dict[str, Any],
    cache_dir: Path,
    threads: int,
) -> Path:
    """Train (once) and cache a deterministic CPU FALB model for predict_dense."""
    models_dir = cache_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / f"predict_{wl['name']}.falb"
    if model_path.exists():
        return model_path

    X_train, y_train, _, _ = _load_dataset(wl["dataset"], cache_dir)
    params = {
        "objective": "binary",
        "learning_rate": 0.1,
        "max_depth": wl["max_depth"],
        "num_leaves": wl["num_leaves"],
        "max_bin": 255,
        "device_type": "cpu",
        "num_threads": threads,
        "seed": DEFAULT_SEED,
        "verbose": -1,
        "metric": "None",
    }
    ds = lgb.Dataset(X_train, label=y_train, params=params)
    ds.construct()
    bst = lgb.train(params, ds, num_boost_round=wl["rounds"])
    tmp_path = models_dir / f".tmp_{wl['name']}_{os.getpid()}.falb"
    bst.save_model(str(tmp_path), format="falb")
    os.replace(tmp_path, model_path)
    return model_path


def _run_predict_dense(
    *,
    cfg: Dict[str, Any],
    device: str,
    threads: int,
    warmup: int,
    repeats: int,
    cache_dir: Path,
) -> Dict[str, Any]:
    sub_results: Dict[str, Any] = {}
    total_predict_s = 0.0
    md5_parts: List[str] = []
    last_quality: Dict[str, float] = {}

    for wl in cfg["workloads"]:
        model_path = _get_or_train_predict_model(wl, cache_dir, threads)
        bst = lgb.Booster(model_file=str(model_path))
        md5_parts.append(_tree_md5(bst.model_to_string())[:12])

        X_train, _, X_test, y_test = _load_dataset(wl["dataset"], cache_dir)
        # Predict on exact requested row count (200K x 50 and 1M x 28 float32).
        X_pred = np.ascontiguousarray(X_train[: wl["n_rows"]], dtype=np.float32)

        for mode_name, raw_flag in (("raw", True), ("normal", False)):
            times: List[float] = []
            for i in range(warmup + repeats):
                t0 = time.perf_counter()
                _ = bst.predict(X_pred, raw_score=raw_flag, device=device, num_threads=threads)
                dt = time.perf_counter() - t0
                if i >= warmup:
                    times.append(dt)
            med = float(np.median(times))
            total_predict_s += med
            sub_results[f"{wl['name']}_{mode_name}"] = {
                "n_rows": int(wl["n_rows"]),
                "n_features": int(wl["n_features"]),
                "num_trees": int(bst.num_trees()),
                "raw_score": raw_flag,
                "predict_s": med,
                "times_s": [float(x) for x in times],
                "m_rows_per_s": (wl["n_rows"] / 1e6) / max(med, 1e-9),
            }

        # Held-out sanity metric on X_test
        preds_te = bst.predict(X_test, raw_score=False, device=device, num_threads=threads)
        assert isinstance(preds_te, np.ndarray)
        last_quality = _compute_quality("binary", y_test, preds_te)

    return {
        "regime": "predict_dense",
        "device": device,
        "task": "predict",
        "dataset_construct_s": 0.0,
        "train_s": 0.0,
        "ms_per_tree": 0.0,
        "predict_s": total_predict_s,
        "predict_workloads": sub_results,
        "quality": last_quality,
        "model_md5": "+".join(md5_parts),
        "peak_rss_mb": _peak_rss_mb(),
    }


def _format_quality(q: Dict[str, float]) -> str:
    if not q:
        return "-"
    parts = []
    for k, v in q.items():
        parts.append(f"{k}={v:.5f}")
    return " ".join(parts)


def _print_summary(results: Dict[str, Dict[str, Any]]) -> None:
    print()
    hdr = (
        f"{'Regime':<14} {'Construct(s)':>12} {'Train(s)':>10} {'ms/tree':>9} "
        f"{'Predict(s)':>10} {'RSS(MB)':>8} {'MD5':>14}  {'Quality'}"
    )
    print(hdr)
    print("-" * len(hdr) + "------------------------")
    for name in REGIME_ORDER:
        if name not in results:
            continue
        r = results[name]
        md5_disp = r["model_md5"][:12] if len(r["model_md5"]) > 14 else r["model_md5"]
        print(
            f"{name:<14} {r['dataset_construct_s']:>12.3f} {r['train_s']:>10.3f} "
            f"{r['ms_per_tree']:>9.3f} {r['predict_s']:>10.4f} {r['peak_rss_mb']:>8.1f} "
            f"{md5_disp:>14}  {_format_quality(r['quality'])}"
        )
        if "predict_workloads" in r:
            for wk_name, wk in r["predict_workloads"].items():
                print(
                    f"  └─ {wk_name:<20} {'-':>6} {'-':>10} {'-':>9} "
                    f"{wk['predict_s']:>10.4f} {'-':>8} {'-':>14}  "
                    f"({wk['m_rows_per_s']:.2f} Mrows/s, {wk['num_trees']}t)"
                )
    print()


def _print_comparison(current: Dict[str, Dict[str, Any]], baseline_path: Path) -> None:
    with open(baseline_path, "r", encoding="utf-8") as f:
        base_doc = json.load(f)
    base_res = base_doc.get("results", {})

    print(f"Comparison vs baseline: {baseline_path}")
    hdr = (
        f"{'Regime':<14} {'Base Train':>10} {'Cur Train':>10} {'Speedup':>8} "
        f"{'Base Pred':>10} {'Cur Pred':>10} {'Pred Spd':>8} {'Quality Delta'}"
    )
    print(hdr)
    print("-" * len(hdr) + "----------------")
    for name in REGIME_ORDER:
        if name not in current or name not in base_res:
            continue
        c = current[name]
        b = base_res[name]
        t_spd = (b["train_s"] / c["train_s"]) if c["train_s"] > 0 and b["train_s"] > 0 else 0.0
        p_spd = (b["predict_s"] / c["predict_s"]) if c["predict_s"] > 0 and b["predict_s"] > 0 else 0.0
        q_deltas = []
        for k, cv in c.get("quality", {}).items():
            if k in b.get("quality", {}):
                q_deltas.append(f"{k}:{cv - b['quality'][k]:+.5f}")
        print(
            f"{name:<14} {b['train_s']:>10.3f} {c['train_s']:>10.3f} {t_spd:>7.2f}x "
            f"{b['predict_s']:>10.4f} {c['predict_s']:>10.4f} {p_spd:>7.2f}x "
            f"{' '.join(q_deltas)}"
        )
        if "predict_workloads" in c and "predict_workloads" in b:
            for wk_name, wk in c["predict_workloads"].items():
                if wk_name in b["predict_workloads"]:
                    bwk = b["predict_workloads"][wk_name]
                    wspd = bwk["predict_s"] / max(wk["predict_s"], 1e-9)
                    print(
                        f"  └─ {wk_name:<20} {'-':>1} {'-':>10} {'-':>8} "
                        f"{bwk['predict_s']:>10.4f} {wk['predict_s']:>10.4f} {wspd:>7.2f}x"
                    )
    print()


def _system_metadata(device: str, threads: int, quant_mode: str) -> Dict[str, Any]:
    chip = platform.processor()
    if sys.platform == "darwin":
        try:
            chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        except Exception:
            pass
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "chip": chip,
        "cpu_count": os.cpu_count(),
        "device": device,
        "num_threads": threads,
        "quant_mode": quant_mode,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def _worker_main(args: argparse.Namespace) -> int:
    name = args.regimes[0]
    cache_dir = Path(args.cache_dir)
    if name == "predict_dense":
        res = _run_predict_dense(
            cfg=REGIMES["predict_dense"],
            device=args.device,
            threads=args.threads,
            warmup=args.warmup,
            repeats=args.repeats,
            cache_dir=cache_dir,
        )
    else:
        res = _run_train_regime(
            name=name,
            cfg=REGIMES[name],
            device=args.device,
            threads=args.threads,
            quant_mode=args.quant_mode,
            warmup=args.warmup,
            repeats=args.repeats,
            cache_dir=cache_dir,
        )
    print("BENCH_RESULT_JSON " + json.dumps(res))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Falcata Apple Silicon (M4) benchmark suite")
    ap.add_argument("--device", choices=["cpu", "metal"], default="cpu")
    ap.add_argument(
        "--regimes",
        nargs="+",
        default=["all"],
        help=f"Regimes to run ('all' or subset of: {', '.join(REGIME_ORDER)})",
    )
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 10)
    ap.add_argument("--quant-mode", choices=["auto", "none", "fixedpoint", "stochastic"], default="auto")
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    ap.add_argument("--json-out", default=None, help="Path to write JSON benchmark report")
    ap.add_argument("--compare", default=None, help="Path to baseline JSON to compare against")
    ap.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args._worker:
        return _worker_main(args)

    selected = list(REGIME_ORDER) if "all" in args.regimes else args.regimes
    for r in selected:
        if r not in REGIMES:
            ap.error(f"Unknown regime {r!r}; valid: {', '.join(REGIME_ORDER)}")

    cache_dir = Path(args.cache_dir)
    # Pre-generate required datasets in cache before timed workers start.
    needed_datasets = set()
    for r in selected:
        cfg = REGIMES[r]
        if r == "predict_dense":
            for wl in cfg["workloads"]:
                needed_datasets.add(wl["dataset"])
        else:
            needed_datasets.add(cfg["dataset"])
    for ds_name in sorted(needed_datasets):
        t0 = time.perf_counter()
        path = _generate_dataset(ds_name, cache_dir)
        print(f"[cache] {ds_name}: {path} ({time.perf_counter() - t0:.2f}s)", flush=True)

    # Pre-cache predict_dense models outside timed runs so worker timings only measure inference.
    if "predict_dense" in selected:
        for wl in REGIMES["predict_dense"]["workloads"]:
            t0 = time.perf_counter()
            mpath = _get_or_train_predict_model(wl, cache_dir, args.threads)
            print(f"[cache] predict model {wl['name']}: {mpath} ({time.perf_counter() - t0:.2f}s)", flush=True)

    results: Dict[str, Dict[str, Any]] = {}
    for r in selected:
        print(f"[run] {r} (device={args.device}, warmup={args.warmup}, repeats={args.repeats})...", flush=True)
        cmd = [
            sys.executable,
            __file__,
            "--_worker",
            "--device",
            args.device,
            "--regimes",
            r,
            "--repeats",
            str(args.repeats),
            "--warmup",
            str(args.warmup),
            "--threads",
            str(args.threads),
            "--quant-mode",
            args.quant_mode,
            "--cache-dir",
            str(cache_dir),
        ]
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{_PY_PKG}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(_PY_PKG)
        proc = subprocess.run(cmd, check=False, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            sys.stderr.write(proc.stdout)
            sys.stderr.write(proc.stderr)
            raise RuntimeError(f"Worker failed for regime {r} (exit={proc.returncode})")
        parsed = None
        for line in proc.stdout.splitlines():
            if line.startswith("BENCH_RESULT_JSON "):
                parsed = json.loads(line[len("BENCH_RESULT_JSON ") :])
                break
        if parsed is None:
            raise RuntimeError(f"Worker produced no BENCH_RESULT_JSON for {r}:\n{proc.stdout}\n{proc.stderr}")
        results[r] = parsed

    _print_summary(results)

    if args.compare:
        _print_comparison(results, Path(args.compare))

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        doc = {
            "meta": _system_metadata(args.device, args.threads, args.quant_mode),
            "results": results,
        }
        out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON results to {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
