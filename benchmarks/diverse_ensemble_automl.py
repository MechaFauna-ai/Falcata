#!/usr/bin/env python3
# coding: utf-8
"""Comprehensive AutoML benchmark for Falcata's DiverseEnsemble & native C++ selectors.

Evaluates 10 real OpenML tabular benchmark datasets (6 binary classification + 4 regression),
comparing single-model baselines, all individual tree families (GBDT, Extra-Trees GBDT, DART,
RF, ERT, CatRandomSearch, Oblique GBDT/ET/ERT), and all combination/selection strategies
(best, mean, prob_mean, rank_mean, top_k, caruana, nn_ridge, nn_ridge_simplex, nn_logistic),
with full timing breakdowns, trees/sec, peak VRAM, pruning ratios, and inference speedups.
"""

import argparse
import json
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split

import falcata as flc

DATASETS: List[Tuple[str, int, str]] = [
    ("adult", 1590, "binary"),
    ("electricity", 151, "binary"),
    ("bank-marketing", 1461, "binary"),
    ("higgs", 23512, "binary"),
    ("MiniBooNE", 41150, "binary"),
    ("airlines", 1169, "binary"),
    ("california", 44025, "regression"),
    ("diamonds", 42225, "regression"),
    ("house_16H", 574, "regression"),
    ("superconduct", 44148, "regression"),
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
        target_col = df.columns[-1]

    y_series = df[target_col]
    X = df.drop(columns=[target_col]).copy()

    # Clean column types: object/string/bool -> category, numeric -> float32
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


def eval_metrics(y_true: np.ndarray, preds: np.ndarray, task: str) -> Dict[str, float]:
    """Compute primary & secondary evaluation metrics."""
    y_t = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(preds, dtype=np.float64)
    if task == "binary":
        p_clip = np.clip(p, 1e-15, 1.0 - 1e-15)
        return {
            "logloss": float(log_loss(y_t, p_clip)),
            "roc_auc": float(roc_auc_score(y_t, p_clip)),
            "brier": float(np.mean((p_clip - y_t) ** 2)),
            "accuracy": float(np.mean((p_clip >= 0.5) == (y_t > 0.5))),
        }
    diff = p - y_t
    return {
        "rmse": float(np.sqrt(np.mean(diff * diff))),
        "mae": float(mean_absolute_error(y_t, p)),
        "r2": float(r2_score(y_t, p)),
    }


def benchmark_dataset(
    name: str,
    data_id: int,
    task: str,
    *,
    cache_dir: Path,
    preset: str = "automl",
    nfold: int = 5,
    num_boost_round: int = 500,
    early_stopping_rounds: int = 50,
    batch_mode: str = "by_family",
    include_oblique: bool = True,
    oblique_projections: int = 64,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run full leak-free baseline + DiverseEnsemble + all-selectors benchmark on one dataset."""
    print(
        f"\n{'=' * 78}\nDataset: {name} (OpenML {data_id}, task={task}, preset={preset}, mode={batch_mode})\n{'=' * 78}",
        flush=True,
    )
    X, y = load_openml_dataset(name, data_id, task, cache_dir)
    n_rows, n_cols = X.shape
    n_cats = sum(1 for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype))
    print(f"Shape: {n_rows:,} rows x {n_cols} features ({n_cats} categorical)", flush=True)

    stratify_labels = y if task == "binary" else None
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=stratify_labels)
    X_tr = X_tr.reset_index(drop=True)
    X_te = X_te.reset_index(drop=True)

    # 1. Single default GPU GBDT baseline (no ensembling, 15% internal early-stopping val split)
    t_base = time.perf_counter()
    X_btr, X_bval, y_btr, y_bval = train_test_split(
        X_tr, y_tr, test_size=0.15, random_state=seed, stratify=(y_tr if task == "binary" else None)
    )
    base_single_params = {
        "objective": "binary" if task == "binary" else "regression",
        "device_type": "cuda",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "verbose": -1,
    }
    ds_btr = flc.Dataset(X_btr, label=y_btr, params=base_single_params, free_raw_data=True).construct()
    ds_bval = flc.Dataset(
        X_bval, label=y_bval, reference=ds_btr, params=base_single_params, free_raw_data=True
    ).construct()
    single_bst = flc.train(
        base_single_params,
        ds_btr,
        num_boost_round=num_boost_round,
        valid_sets=[ds_bval],
        callbacks=[flc.early_stopping(early_stopping_rounds, verbose=False)],
    )
    base_train_s = time.perf_counter() - t_base
    t_bp = time.perf_counter()
    base_preds = single_bst.predict(X_te)
    base_pred_ms = (time.perf_counter() - t_bp) * 1000.0
    base_metrics = eval_metrics(y_te, base_preds, task)
    print(
        f"  [Baseline single GBDT] train={base_train_s:.2f}s, trees={single_bst.best_iteration or single_bst.num_trees()}, "
        f"pred={base_pred_ms:.1f}ms, metrics={base_metrics}",
        flush=True,
    )

    # 2. Fit DiverseEnsemble across all families
    default_sel = "nn_logistic" if task == "binary" else "nn_ridge"
    ens = flc.DiverseEnsemble(
        task=task,
        preset=preset,
        nfold=nfold,
        num_boost_round=num_boost_round,
        early_stopping_rounds=early_stopping_rounds,
        selector=default_sel,
        include_oblique=include_oblique,
        oblique_projections=oblique_projections,
        batch_mode=batch_mode,
        device_type="cuda",
        seed=seed,
    ).fit(X_tr, y_tr)

    total_trees = ens.total_trees_trained_
    total_eff_trees = sum(int(st.get("effective_trees", 0)) for st in ens.family_stats_)
    train_total_s = ens.timings_["train_total_s"]
    agg_tps = total_trees / max(train_total_s, 1e-9)
    peak_vram = max((float(st.get("peak_vram_mb", 0.0)) for st in ens.family_stats_), default=0.0)
    print(
        f"  [DiverseEnsemble fit] families={len(ens.specs_)}, models={len(ens.specs_) * nfold}, "
        f"trees_trained={total_trees:,} (effective={total_eff_trees:,}), "
        f"wall={ens.timings_['total_s']:.2f}s (train={train_total_s:.2f}s, {agg_tps:,.0f} trees/s), "
        f"peak_vram={peak_vram:.0f} MB",
        flush=True,
    )

    # Evaluate each individual 5-fold CV family on test set for apples-to-apples family comparison
    family_test_results: List[Dict[str, Any]] = []
    for idx, st in enumerate(ens.family_stats_):
        # Build single-family merged booster directly
        sp = ens.specs_[idx]
        fbsts = ens.family_boosters_[idx]
        fam_merged = flc.merge_boosters(fbsts, weights=[1.0 / len(fbsts)] * len(fbsts), use_best_iteration=True)
        X_eval = ens._transform_oblique(X_te) if sp.oblique and ens.oblique_pool_ is not None else X_te
        p_fam = fam_merged.predict(X_eval)
        m_fam = eval_metrics(y_te, p_fam, task)
        row = dict(st)
        row["test_metrics"] = m_fam
        family_test_results.append(row)

    # 3. Evaluate ALL combination & selection strategies on cached OOF + compiled test inference!
    if task == "binary":
        methods = [
            "best",
            "mean",
            "prob_mean",
            "rank_mean",
            "top_k",
            "caruana",
            "caruana_auc",
            "nn_ridge",
            "nn_ridge_simplex",
            "nn_logistic",
            "nn_logistic_simplex",
        ]
    else:
        methods = [
            "best",
            "mean",
            "top_k",
            "caruana",
            "nn_ridge",
            "nn_ridge_simplex",
        ]

    selector_results: Dict[str, Any] = {}
    for meth in methods:
        sel = ens.select(method=meth, top_k=5, caruana_steps=60)
        # Warm-up + timed test prediction
        _ = ens.predict(X_te)
        t_p = time.perf_counter()
        preds_te = ens.predict(X_te)
        pred_ms = (time.perf_counter() - t_p) * 1000.0

        # For rank_mean, logloss/brier aren't calibrated probabilities; ROC-AUC is exact.
        m_te = eval_metrics(y_te, preds_te, task)
        selected_families = [
            {"name": ens.specs_[i].name, "weight": float(sel.weights[i])}
            for i in np.argsort(-sel.weights)
            if sel.weights[i] > 0.0
        ]
        pruned_pct = 100.0 * (1.0 - (ens.selected_trees_ / max(total_eff_trees, 1)))
        selector_results[meth] = {
            "oof_metric": sel.oof_metric,
            "test_metrics": m_te,
            "n_selected_families": sel.n_selected,
            "n_total_families": len(ens.specs_),
            "selected_trees": ens.selected_trees_,
            "total_effective_trees": total_eff_trees,
            "pruned_tree_pct": float(pruned_pct),
            "alpha": sel.alpha,
            "intercept": sel.intercept,
            "selector_ms": sel.fit_time_s * 1000.0,
            "compile_ms": ens.timings_.get("compile_s", 0.0) * 1000.0,
            "predict_ms": float(pred_ms),
            "selected_families": selected_families,
        }
        primary = "logloss" if task == "binary" else "rmse"
        if meth == "rank_mean":
            metric_str = f"auc={m_te['roc_auc']:.5f} (rank-only)"
        else:
            extra = f" auc={m_te['roc_auc']:.5f}" if task == "binary" else f" r2={m_te['r2']:.5f}"
            metric_str = f"{primary}={m_te[primary]:.5f}{extra}"
        print(
            f"    {meth:20s}: {metric_str} | "
            f"fam={sel.n_selected:2d}/{len(ens.specs_):2d} | trees={ens.selected_trees_:6,d} "
            f"(-{pruned_pct:4.1f}%) | sel={sel.fit_time_s * 1000:5.1f}ms | pred={pred_ms:5.1f}ms",
            flush=True,
        )

    # Also test pure axis-aligned single-Booster export when include_oblique=True to verify zero-overhead path
    return {
        "dataset": name,
        "openml_id": data_id,
        "task": task,
        "n_rows": n_rows,
        "n_cols": n_cols,
        "n_cats": n_cats,
        "n_train": len(X_tr),
        "n_test": len(X_te),
        "preset": preset,
        "batch_mode": batch_mode,
        "nfold": nfold,
        "num_boost_round": num_boost_round,
        "baseline_single_gbdt": {
            "train_s": float(base_train_s),
            "predict_ms": float(base_pred_ms),
            "trees": int(single_bst.best_iteration or single_bst.num_trees()),
            "test_metrics": base_metrics,
        },
        "timings": ens.timings_,
        "total_trees_trained": int(total_trees),
        "total_effective_trees": int(total_eff_trees),
        "trees_per_sec": float(agg_tps),
        "peak_vram_mb": float(peak_vram),
        "families": family_test_results,
        "selectors": selector_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Falcata DiverseEnsemble AutoML benchmark")
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/falcata-automl-datasets"))
    parser.add_argument("--output", type=Path, default=Path("/tmp/falcata-automl-results.json"))
    parser.add_argument("--datasets", nargs="*", default=None, help="Subset of dataset names to run")
    parser.add_argument("--preset", choices=["fast", "standard", "automl"], default="automl")
    parser.add_argument("--nfold", type=int, default=5)
    parser.add_argument("--num-boost-round", type=int, default=500)
    parser.add_argument("--early-stopping-rounds", type=int, default=50)
    parser.add_argument("--batch-mode", choices=["by_family", "all_at_once"], default="by_family")
    parser.add_argument("--no-oblique", action="store_true")
    parser.add_argument("--oblique-projections", type=int, default=64)
    parser.add_argument("--compare-batch-modes", action="store_true")
    args = parser.parse_args()

    selected = DATASETS
    if args.datasets:
        wanted = set(args.datasets)
        selected = [d for d in DATASETS if d[0] in wanted]

    all_results: Dict[str, Any] = {
        "config": {
            "preset": args.preset,
            "nfold": args.nfold,
            "num_boost_round": args.num_boost_round,
            "early_stopping_rounds": args.early_stopping_rounds,
            "batch_mode": args.batch_mode,
            "include_oblique": not args.no_oblique,
            "oblique_projections": args.oblique_projections,
        },
        "runs": [],
        "batch_mode_comparison": [],
    }

    for name, did, task in selected:
        res = benchmark_dataset(
            name,
            did,
            task,
            cache_dir=args.cache_dir,
            preset=args.preset,
            nfold=args.nfold,
            num_boost_round=args.num_boost_round,
            early_stopping_rounds=args.early_stopping_rounds,
            batch_mode=args.batch_mode,
            include_oblique=not args.no_oblique,
            oblique_projections=args.oblique_projections,
        )
        all_results["runs"].append(res)
        args.output.write_text(json.dumps(all_results, indent=2))

    if args.compare_batch_modes:
        for name, did, task in [("higgs", 23512, "binary"), ("MiniBooNE", 41150, "binary")]:
            for bm in ("by_family", "all_at_once"):
                res = benchmark_dataset(
                    name,
                    did,
                    task,
                    cache_dir=args.cache_dir,
                    preset="standard",
                    nfold=5,
                    num_boost_round=400,
                    early_stopping_rounds=40,
                    batch_mode=bm,
                    include_oblique=False,
                )
                all_results["batch_mode_comparison"].append(res)
                args.output.write_text(json.dumps(all_results, indent=2))

    print(f"\nSaved full results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
