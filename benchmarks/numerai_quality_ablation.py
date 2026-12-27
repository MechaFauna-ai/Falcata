#!/usr/bin/env python3
r"""Controlled Numerai quality-gap ablation: Falcata vs. XGBoost.

Isolates gradient quantization (none / stochastic 4-bin / stochastic 64-bin /
fixedpoint 64-bin / quant_train_renew_leaf), regularization and minimum leaf
size defaults (lambda_l2 = 0 vs. 1, min_data_in_leaf / min_child_weight = 20
vs. 1), tree-growth policy (depth-wise vs. lossguide), and feature sampling
(colsample = 0.1 across 3 seeds vs. zero-sampling colsample = 1.0 control).

Run each library from its own virtual environment against the same float32
Numerai cache produced by ``benchmarks/datasets.py``::

    FALCATA_BENCH_ROOT=/path/to/bench \
        $FALCATA_BENCH_ROOT/env-falcata/bin/python benchmarks/numerai_quality_ablation.py \
            --library falcata --out-json falcata_numerai_ablation.json

    FALCATA_BENCH_ROOT=/path/to/bench \
        $FALCATA_BENCH_ROOT/env-competitors/bin/python benchmarks/numerai_quality_ablation.py \
            --library xgboost --out-json xgboost_numerai_ablation.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import norm, rankdata

# Allow direct invocation as ``python benchmarks/numerai_quality_ablation.py``.
_BENCH_DIR = Path(__file__).resolve().parent
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

from common import CACHE_DIR  # noqa: E402

FALCATA_CONFIGS: list[dict[str, Any]] = [
    # Multi-seed defaults (d=5, L=32, 2000 rounds, colsample=0.1)
    {"name": "flc_noquant_def_s42", "quant_mode": "none", "l2": 0.0, "min_data": 20, "seed": 42},
    {"name": "flc_noquant_def_s43", "quant_mode": "none", "l2": 0.0, "min_data": 20, "seed": 43},
    {"name": "flc_noquant_def_s44", "quant_mode": "none", "l2": 0.0, "min_data": 20, "seed": 44},
    # Aligned to XGBoost defaults (l2=1, min_data=1) and isolated single-factor flips
    {"name": "flc_noquant_l2=1_md=20_s42", "quant_mode": "none", "l2": 1.0, "min_data": 20, "seed": 42},
    {"name": "flc_noquant_l2=0_md=1_s42", "quant_mode": "none", "l2": 0.0, "min_data": 1, "seed": 42},
    {"name": "flc_noquant_xgbdef_s42", "quant_mode": "none", "l2": 1.0, "min_data": 1, "seed": 42},
    {"name": "flc_noquant_xgbdef_s43", "quant_mode": "none", "l2": 1.0, "min_data": 1, "seed": 43},
    {"name": "flc_noquant_xgbdef_s44", "quant_mode": "none", "l2": 1.0, "min_data": 1, "seed": 44},
    # Quantization modes (stochastic 4-bin auto, stochastic 64-bin, renew_leaf, fixedpoint 64-bin)
    {"name": "flc_stoch4_def_s42", "quant_mode": "stochastic", "l2": 0.0, "min_data": 20, "seed": 42},
    {"name": "flc_stoch4_def_s43", "quant_mode": "stochastic", "l2": 0.0, "min_data": 20, "seed": 43},
    {"name": "flc_stoch4_def_s44", "quant_mode": "stochastic", "l2": 0.0, "min_data": 20, "seed": 44},
    {
        "name": "flc_stoch64_def_s42",
        "quant_mode": "stochastic",
        "quant_bins": 64,
        "l2": 0.0,
        "min_data": 20,
        "seed": 42,
    },
    {
        "name": "flc_stoch4_renew_def_s42",
        "quant_mode": "stochastic",
        "renew_leaf": True,
        "l2": 0.0,
        "min_data": 20,
        "seed": 42,
    },
    {"name": "flc_stoch4_xgbdef_s42", "quant_mode": "stochastic", "l2": 1.0, "min_data": 1, "seed": 42},
    {"name": "flc_fixed64_def_s42", "quant_mode": "fixedpoint", "l2": 0.0, "min_data": 20, "seed": 42},
    {"name": "flc_fixed64_xgbdef_s42", "quant_mode": "fixedpoint", "l2": 1.0, "min_data": 1, "seed": 42},
    # Zero-sampling control (colsample=1.0, 500 rounds, identical feature pool each tree)
    {
        "name": "flc_noquant_cs1_l2=1_md=1_500r",
        "quant_mode": "none",
        "colsample": 1.0,
        "l2": 1.0,
        "min_data": 1,
        "rounds": 500,
        "seed": 42,
    },
    {
        "name": "flc_stoch4_cs1_l2=1_md=1_500r",
        "quant_mode": "stochastic",
        "colsample": 1.0,
        "l2": 1.0,
        "min_data": 1,
        "rounds": 500,
        "seed": 42,
    },
    {
        "name": "flc_fixed64_cs1_l2=1_md=1_500r",
        "quant_mode": "fixedpoint",
        "colsample": 1.0,
        "l2": 1.0,
        "min_data": 1,
        "rounds": 500,
        "seed": 42,
    },
]

XGBOOST_CONFIGS: list[dict[str, Any]] = [
    {"name": "xgb_def_s42", "l2": 1.0, "min_data": 1.0, "seed": 42},
    {"name": "xgb_def_s43", "l2": 1.0, "min_data": 1.0, "seed": 43},
    {"name": "xgb_def_s44", "l2": 1.0, "min_data": 1.0, "seed": 44},
    {"name": "xgb_flcdef_s42", "l2": 0.0, "min_data": 20.0, "seed": 42},
    {"name": "xgb_flcdef_s43", "l2": 0.0, "min_data": 20.0, "seed": 43},
    {"name": "xgb_flcdef_s44", "l2": 0.0, "min_data": 20.0, "seed": 44},
    {"name": "xgb_l2=1_md=20_s42", "l2": 1.0, "min_data": 20.0, "seed": 42},
    {"name": "xgb_l2=0_md=1_s42", "l2": 0.0, "min_data": 1.0, "seed": 42},
    {"name": "xgb_lossguide_def_s42", "l2": 1.0, "min_data": 1.0, "grow_policy": "lossguide", "leaves": 32, "seed": 42},
    {"name": "xgb_cs1_l2=1_md=1_500r", "colsample": 1.0, "l2": 1.0, "min_data": 1.0, "rounds": 500, "seed": 42},
]


def numerai_corr_np(preds: np.ndarray, targets: np.ndarray) -> float:
    """Official Numerai per-era correlation (rank -> gaussianize -> power 1.5 -> Pearson)."""
    preds_f64 = np.asarray(preds, dtype=np.float64)
    targets_f64 = np.asarray(targets, dtype=np.float64)
    n = preds_f64.shape[0]
    if n < 2:
        return float("nan")
    ranked = (rankdata(preds_f64, method="average") - 0.5) / n
    gauss = norm.ppf(ranked)
    gauss_p = np.sign(gauss) * (np.abs(gauss) ** 1.5)
    t_c = targets_f64 - targets_f64.mean()
    t_p = np.sign(t_c) * (np.abs(t_c) ** 1.5)
    return float(np.corrcoef(gauss_p, t_p)[0, 1])


def eval_numerai(preds: np.ndarray, y_test: np.ndarray, eras_test: np.ndarray) -> dict[str, float]:
    """Evaluate per-era Numerai correlation mean/std/Sharpe and overall RMSE."""
    uniq = np.unique(eras_test)
    corrs = np.asarray([numerai_corr_np(preds[eras_test == e], y_test[eras_test == e]) for e in uniq], dtype=np.float64)
    mean_c = float(np.nanmean(corrs))
    std_c = float(np.nanstd(corrs, ddof=0))
    sharpe = float(mean_c / std_c) if std_c > 0 else 0.0
    rmse = float(np.sqrt(np.mean((preds.astype(np.float64) - y_test.astype(np.float64)) ** 2)))
    return {
        "corr_mean": round(mean_c, 6),
        "corr_std": round(std_c, 6),
        "sharpe": round(sharpe, 4),
        "rmse": round(rmse, 6),
    }


def load_numerai(cache_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    meta = json.loads((cache_dir / "meta.json").read_text())
    n_rows, n_feat = int(meta["n_rows"]), int(meta["n_features"])
    train_end, test_start = int(meta["train_end"]), int(meta["test_start"])
    X = np.memmap(cache_dir / "X.f32.mem", dtype=np.float32, mode="r", shape=(n_rows, n_feat))
    y = np.load(cache_dir / "y.npy")
    eras = np.load(cache_dir / "era_codes.npy")
    return X[:train_end], y[:train_end], X[test_start:], y[test_start:], eras[test_start:], meta


def run_falcata_configs(cache_dir: Path, configs: list[dict[str, Any]]) -> dict[str, Any]:
    import falcata as flc  # noqa: PLC0415

    X_tr, y_tr, X_te, y_te, eras_te, meta = load_numerai(cache_dir)
    t_ds = time.perf_counter()
    ds = flc.Dataset(
        X_tr,
        label=y_tr,
        params={"max_bin": 255, "feature_pre_filter": False, "verbose": -1},
        free_raw_data=False,
    )
    ds.construct()
    dataset_s = round(time.perf_counter() - t_ds, 2)
    print(f"[falcata] Dataset constructed in {dataset_s:.2f}s", flush=True)

    runs: list[dict[str, Any]] = []
    for cfg in configs:
        rounds = int(cfg.get("rounds", 2000))
        params: dict[str, Any] = {
            "device_type": "cuda",
            "objective": "regression",
            "learning_rate": float(cfg.get("lr", 0.01)),
            "max_depth": int(cfg.get("depth", 5)),
            "num_leaves": int(cfg.get("leaves", 32)),
            "max_bin": 255,
            "feature_pre_filter": False,
            "feature_fraction": float(cfg.get("colsample", 0.1)),
            "lambda_l2": float(cfg.get("l2", 0.0)),
            "min_data_in_leaf": int(cfg.get("min_data", 20)),
            "quant_mode": str(cfg.get("quant_mode", "none")),
            "seed": int(cfg.get("seed", 42)),
            "verbose": -1,
        }
        if "quant_bins" in cfg:
            params["num_grad_quant_bins"] = int(cfg["quant_bins"])
        if cfg.get("renew_leaf"):
            params["quant_train_renew_leaf"] = True
        t0 = time.perf_counter()
        bst = flc.train(params, ds, num_boost_round=rounds)
        train_s = round(time.perf_counter() - t0, 2)
        preds = bst.predict(X_te, device="cuda")
        rec = {"lib": "falcata", "name": cfg["name"], "train_s": train_s, **eval_numerai(preds, y_te, eras_te)}
        runs.append(rec)
        print(json.dumps(rec), flush=True)
    return {
        "library": "falcata",
        "version": getattr(flc, "__version__", "unknown"),
        "dataset_construct_s": dataset_s,
        "dataset_meta": meta,
        "runs": runs,
    }


def run_xgb_configs(cache_dir: Path, configs: list[dict[str, Any]]) -> dict[str, Any]:
    import xgboost as xgb  # noqa: PLC0415

    X_tr, y_tr, X_te, y_te, eras_te, meta = load_numerai(cache_dir)
    t_ds = time.perf_counter()
    dtrain = xgb.QuantileDMatrix(X_tr, label=y_tr, max_bin=255)
    dataset_s = round(time.perf_counter() - t_ds, 2)
    dtest = xgb.DMatrix(X_te)
    print(f"[xgboost] QuantileDMatrix constructed in {dataset_s:.2f}s", flush=True)

    runs: list[dict[str, Any]] = []
    for cfg in configs:
        rounds = int(cfg.get("rounds", 2000))
        params: dict[str, Any] = {
            "device": "cuda",
            "tree_method": "hist",
            "objective": "reg:squarederror",
            "learning_rate": float(cfg.get("lr", 0.01)),
            "max_depth": int(cfg.get("depth", 5)),
            "max_bin": 255,
            "colsample_bytree": float(cfg.get("colsample", 0.1)),
            "reg_lambda": float(cfg.get("l2", 1.0)),
            "min_child_weight": float(cfg.get("min_data", 1.0)),
            "seed": int(cfg.get("seed", 42)),
            "verbosity": 0,
        }
        if cfg.get("grow_policy"):
            params["grow_policy"] = str(cfg["grow_policy"])
            params["max_leaves"] = int(cfg.get("leaves", 32))
        t0 = time.perf_counter()
        bst = xgb.train(params, dtrain, num_boost_round=rounds)
        train_s = round(time.perf_counter() - t0, 2)
        preds = bst.predict(dtest)
        rec = {"lib": "xgboost", "name": cfg["name"], "train_s": train_s, **eval_numerai(preds, y_te, eras_te)}
        runs.append(rec)
        print(json.dumps(rec), flush=True)
    return {
        "library": "xgboost",
        "version": getattr(xgb, "__version__", "unknown"),
        "dataset_construct_s": dataset_s,
        "dataset_meta": meta,
        "runs": runs,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Numerai quality-gap ablation: Falcata vs. XGBoost.")
    parser.add_argument("--library", choices=("falcata", "xgboost"), help="Library to benchmark in this process.")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(CACHE_DIR) / "numerai",
        help="Path to the float32 Numerai cache directory (default: $FALCATA_BENCH_ROOT/data/cache/numerai).",
    )
    parser.add_argument("--only", nargs="+", help="Optional subset of config names to run.")
    parser.add_argument("--out-json", type=Path, help="Optional output JSON file for run records.")
    parser.add_argument("--list", action="store_true", help="List configured ablation cells and exit.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list:
        for cfg in FALCATA_CONFIGS + XGBOOST_CONFIGS:
            print(cfg["name"])
        return
    if not args.library:
        raise SystemExit("--library is required unless --list is set")

    configs = FALCATA_CONFIGS if args.library == "falcata" else XGBOOST_CONFIGS
    if args.only:
        known = {c["name"] for c in configs}
        unknown = sorted(set(args.only) - known)
        if unknown:
            raise SystemExit(f"Unknown --only config(s) for {args.library}: {unknown}")
        wanted = set(args.only)
        configs = [c for c in configs if c["name"] in wanted]

    payload = (
        run_falcata_configs(args.cache_dir, configs)
        if args.library == "falcata"
        else run_xgb_configs(args.cache_dir, configs)
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
