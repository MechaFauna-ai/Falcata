#!/usr/bin/env python3
# coding: utf-8
"""Reproducible v2 AutoML benchmark for Falcata's DiverseEnsemble across 10 OpenML datasets.

Evaluates the full v2 stack (PRs #870-#874):
- Non-quantized sparse batched GPU histograms (#870)
- Per-member column masks, multi-scale ObliquePool(128, (2, 3, 5)), and unified single-Dataset (#871)
- Native 2-D multi-family OOF output & dynamic slot work-stealing (#872)
- Breiman log-odds binary RF/ERT leaves & unconstrained deep GPU RF/ERT (#873)
- Uncapped preset rounds (2500/4000 w/ early stopping), Layer-2 GBDT stacker, and optional GPU TabM (#874)

Compares Trees-only Layer-1, Trees-only + Layer-2 blend, Trees + GPU TabM Layer-1, and
Trees + GPU TabM + Layer-2 blend against the PR #869 v1 baseline on identical 80/20 splits,
plus an optional apples-to-apples matched 500-round speedup probe on categorical-heavy datasets.
"""

import argparse
import json
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from diverse_ensemble_automl import DATASETS, eval_metrics, load_openml_dataset
from sklearn.model_selection import train_test_split

import falcata as flc
from falcata.diverse_ensemble import _L2_SAFE_BASE_PARAMS, _build_fold_ids_native
from falcata.ensemble import _stable_sigmoid

MATCHED_500R_DATASETS = [
    ("adult", 1590, "binary"),
    ("bank-marketing", 1461, "binary"),
    ("airlines", 1169, "binary"),
]

# Official OpenML AMLB 2023Q2 task IDs (10-fold CV, 90:10 splits) matching our datasets.
AMLB_TASKS: Dict[str, Tuple[int, int, str]] = {
    "house_16H": (574, 359952, "regression"),
    "airlines": (1169, 189354, "binary"),
    "MiniBooNE": (41150, 359990, "binary"),
    "diamonds": (42225, 233211, "regression"),
    "adult": (1590, 359983, "binary"),
    "bank-marketing": (1461, 359982, "binary"),
}


def load_amlb_split_indices(
    task_id: int,
    fold: int,
    cache_dir: Path,
    *,
    repeat: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Download/cache official OpenML task splits ARFF and return exact (train_idx, test_idx) for a fold."""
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


def _round_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return round(obj, 6)
    if isinstance(obj, dict):
        return {k: _round_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round_json(v) for v in obj]
    return obj


def _detect_hardware_str() -> str:
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = int(round(props.total_memory / (1024**3)))
            cuda_ver = torch.version.cuda or "unknown"
            return f"{props.name} ({vram_gb} GB VRAM), CUDA {cuda_ver}, PyTorch {torch.__version__}"
    except ImportError:
        pass
    return "CUDA GPU (PyTorch not installed)"


def run_dataset_v2(
    name: str,
    data_id: int,
    task: str,
    cache_dir: Path,
    v1_entry: Optional[Dict[str, Any]],
    *,
    include_neural: bool = True,
    layer2_holdout_frac: float = 0.0,
    seed: int = 42,
    amlb_task_id: Optional[int] = None,
    amlb_fold: Optional[int] = None,
) -> Dict[str, Any]:
    """Run full v2 DiverseEnsemble benchmark + ablation breakdown on one OpenML dataset."""
    split_tag = (
        f"AMLB task {amlb_task_id} fold {amlb_fold} (90:10)" if amlb_task_id is not None else "80:20 random_state=42"
    )
    print(f"\n{'=' * 78}\n[v2] Dataset: {name} (OpenML {data_id}, task={task}, {split_tag})\n{'=' * 78}", flush=True)
    X, y = load_openml_dataset(name, data_id, task, cache_dir)
    n_rows, n_cols = X.shape
    n_cats = sum(1 for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype))
    print(f"Shape: {n_rows:,} rows x {n_cols} features ({n_cats} categorical)", flush=True)

    if amlb_task_id is not None and amlb_fold is not None:
        tr_idx, te_idx = load_amlb_split_indices(amlb_task_id, amlb_fold, cache_dir)
        if len(tr_idx) + len(te_idx) != n_rows or int(max(tr_idx.max(), te_idx.max())) >= n_rows:
            raise ValueError(
                f"OpenML split row count mismatch for {name} (task {amlb_task_id}): "
                f"n_rows={n_rows}, train={len(tr_idx)}, test={len(te_idx)}"
            )
        X_tr = X.iloc[tr_idx].reset_index(drop=True)
        X_te = X.iloc[te_idx].reset_index(drop=True)
        y_tr = y[tr_idx]
        y_te = y[te_idx]
    else:
        stratify_labels = y if task == "binary" else None
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=stratify_labels)
        X_tr = X_tr.reset_index(drop=True)
        X_te = X_te.reset_index(drop=True)

    default_sel = "nn_logistic" if task == "binary" else "nn_ridge"
    tabm_epochs = 25 if len(X_tr) >= 150_000 else (40 if len(X_tr) >= 50_000 else 60)
    ens = flc.DiverseEnsemble(
        task=task,
        preset="automl",
        nfold=5,
        selector=default_sel,
        include_oblique=True,
        oblique_projections=128,
        oblique_density=(2.0, 3.0, 5.0),
        batch_mode="all_at_once",
        device_type="cuda",
        seed=seed,
        include_neural=include_neural,
        neural_params={"k": 16, "d_block": 256, "n_blocks": 3, "max_epochs": tabm_epochs, "patience": 10},
        stack_layer2=True,
        layer2_model="gbdt",
        layer2_passthrough=False,
        layer2_blend=True,
        layer2_holdout_frac=layer2_holdout_frac,
    ).fit(X_tr, y_tr)

    m_tree = len(ens.specs_)
    m_ext = len(ens.external_specs_)
    nfold = ens.nfold
    total_trees = ens.total_trees_trained_
    total_eff_trees = sum(int(st.get("effective_trees", 0)) for st in ens.family_stats_)
    trees_wall_s = (
        ens.timings_["total_s"] - ens.timings_.get("train_external_s", 0.0) - ens.timings_.get("layer2_s", 0.0)
    )
    tree_train_s = ens.timings_["train_total_s"] - ens.timings_.get("train_external_s", 0.0)
    agg_tps = total_trees / max(tree_train_s, 1e-9)
    peak_vram = max((float(st.get("peak_vram_mb", 0.0)) for st in ens.family_stats_), default=0.0)

    print(
        f"  [Fit] tree_fams={m_tree}, ext_fams={m_ext}, trees_trained={total_trees:,} (eff={total_eff_trees:,}), "
        f"trees_wall={trees_wall_s:.2f}s (train={tree_train_s:.2f}s, {agg_tps:,.0f} trees/s), "
        f"tabm={ens.timings_['train_external_s']:.2f}s, l2={ens.timings_['layer2_s']:.2f}s, "
        f"total={ens.timings_['total_s']:.2f}s, peak_vram={peak_vram:.0f} MB",
        flush=True,
    )

    sig_scale = float(ens.base_params.get("sigmoid", 1.0)) if task == "binary" else 1.0
    Z_te_raw = ens._predict_layer1_matrix(X_te, sig_scale)
    family_results: List[Dict[str, Any]] = []
    for idx, st in enumerate(ens.family_stats_):
        col_raw = Z_te_raw[:, idx]
        col_pred = _stable_sigmoid(sig_scale * col_raw) if task == "binary" else col_raw
        row = dict(st)
        row["test_metrics"] = eval_metrics(y_te, col_pred, task)
        family_results.append(row)

    assert ens.oof_raw_ is not None
    assert ens.y_train_ is not None
    base_mask = getattr(ens, "_l1_fit_mask_", None)
    eval_mask = getattr(ens, "layer2_eval_mask_", None)
    oof_fit_src = ens.oof_raw_[base_mask] if base_mask is not None else ens.oof_raw_
    y_fit_src = ens.y_train_[base_mask] if base_mask is not None else ens.y_train_
    oof_trees = oof_fit_src[:, :m_tree]
    Z_te_trees = Z_te_raw[:, :m_tree]

    sel_trees = flc.select_ensemble_weights(
        oof_trees * sig_scale, y_fit_src, task=task, method=default_sel, fold_ids=ens.fold_ids_
    )
    trees_scaled_te = (Z_te_trees * sig_scale) @ sel_trees.weights + sel_trees.intercept
    trees_only_metrics = eval_metrics(
        y_te, _stable_sigmoid(trees_scaled_te) if task == "binary" else trees_scaled_te, task
    )
    trees_selected_fams = [
        {"name": ens.specs_[i].name, "weight": float(sel_trees.weights[i])}
        for i in np.argsort(-sel_trees.weights)
        if sel_trees.weights[i] > 0.0
    ]

    # Compile and time pure-tree single pruned native Booster (end-to-end including oblique feature transform).
    trees_bsts: List[Any] = []
    trees_ws: List[float] = []
    for idx, _sp in enumerate(ens.specs_):
        w = float(sel_trees.weights[idx])
        if w == 0.0:
            continue
        fold_bsts = ens.family_boosters_[idx]
        per_fold_w = w / float(len(fold_bsts))
        for b in fold_bsts:
            trees_bsts.append(b)
            trees_ws.append(per_fold_w)
    trees_only_selected_trees = 0
    trees_only_predict_ms = 0.0
    if trees_bsts:
        trees_only_booster = flc.merge_boosters(
            trees_bsts,
            weights=trees_ws,
            use_best_iteration=True,
            strided_members=False,
            intercept=float(sel_trees.intercept) / sig_scale,
        )
        trees_only_selected_trees = int(trees_only_booster.num_trees())
        t_tp = time.perf_counter()
        X_te_trees = ens.transform_features(X_te) if ens.oblique_pool_ is not None else X_te
        _ = trees_only_booster.predict(X_te_trees, raw_score=(task != "binary"))
        trees_only_predict_ms = (time.perf_counter() - t_tp) * 1000.0

    sel_trees_caruana = flc.select_ensemble_weights(
        oof_trees * sig_scale, y_fit_src, task=task, method="caruana", fold_ids=ens.fold_ids_, caruana_steps=60
    )
    tc_scaled = (Z_te_trees * sig_scale) @ sel_trees_caruana.weights + sel_trees_caruana.intercept
    trees_caruana_metrics = eval_metrics(y_te, _stable_sigmoid(tc_scaled) if task == "binary" else tc_scaled, task)

    assert ens.selection_ is not None
    t_l1p = time.perf_counter()
    l1_all_pred_te = ens._predict_layer1(X_te)
    l1_all_predict_ms = (time.perf_counter() - t_l1p) * 1000.0
    l1_all_metrics = eval_metrics(y_te, l1_all_pred_te, task)
    all_names = [sp.name for sp in ens.specs_] + list(ens._external_names_)
    l1_all_selected = [
        {"name": all_names[i], "weight": float(ens.selection_.weights[i])}
        for i in np.argsort(-ens.selection_.weights)
        if ens.selection_.weights[i] > 0.0
    ]

    assert ens.layer2_booster_ is not None
    l2_raw_te = np.asarray(ens.layer2_booster_.predict(Z_te_raw, raw_score=True), dtype=np.float64)
    l2_pure_metrics = eval_metrics(
        y_te, _stable_sigmoid(sig_scale * l2_raw_te) if task == "binary" else l2_raw_te, task
    )

    t_p = time.perf_counter()
    l2_blend_pred_te = ens.predict(X_te)
    pred_ms = (time.perf_counter() - t_p) * 1000.0
    l2_blend_metrics = eval_metrics(y_te, l2_blend_pred_te, task)

    # Independent trees-only Layer-2 GBDT blend ablation mirroring DiverseEnsemble._fit_layer2.
    t_l2t = time.perf_counter()
    l2_tree_params: Dict[str, Any] = {
        "objective": "binary" if task == "binary" else "regression",
        "device_type": "cuda",
        "boosting": "gbdt",
        "max_depth": 3,
        "num_leaves": 7,
        "learning_rate": 0.03,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "min_data_in_leaf": max(15, min(50, len(y_fit_src) // 50)),
        "lambda_l2": 10.0,
        "feature_pre_filter": False,
        "verbosity": -1,
    }
    for key in _L2_SAFE_BASE_PARAMS:
        if key in ens.base_params and key not in l2_tree_params:
            l2_tree_params[key] = ens.base_params[key]
    ds_l2t = flc.Dataset(
        oof_trees, label=y_fit_src.astype(np.float32), params=l2_tree_params, free_raw_data=True
    ).construct()
    ens_l2t = flc.Ensemble(
        params=l2_tree_params, members=flc.Bags(k=nfold, base_seed=seed + 7777), num_boost_round=400
    ).fit(
        ds_l2t,
        fold_ids=ens.fold_ids_,
        early_stopping_rounds=40,
        early_stopping_mode="per_fold",
        return_oof=True,
        oof_raw_score=True,
    )
    l2t_bst = flc.merge_boosters(ens_l2t.boosters_, weights=[1.0 / nfold] * nfold, use_best_iteration=True)
    if eval_mask is not None:
        oof_trees_ev = ens.oof_raw_[eval_mask, :m_tree]
        y_ev = ens.y_train_[eval_mask]
        l1t_ev = (oof_trees_ev * sig_scale) @ sel_trees.weights + sel_trees.intercept
        l2t_ev = np.asarray(l2t_bst.predict(oof_trees_ev, raw_score=True), dtype=np.float64) * sig_scale
        n_ev = int(y_ev.shape[0])
        ev_folds = min(nfold, max(2, n_ev // 4)) if n_ev >= 4 else 0
        fids_ev: Optional[np.ndarray] = None
        if ev_folds >= 2:
            if task == "binary":
                pos_cnt = int(np.sum(y_ev > 0.5))
                ev_folds = min(ev_folds, pos_cnt, n_ev - pos_cnt)
            if ev_folds >= 2:
                fids_ev = _build_fold_ids_native(
                    n_ev,
                    ev_folds,
                    mode=(1 if task == "binary" else 0),
                    shuffle=True,
                    seed=seed + 8888,
                    labels=y_ev.astype(np.float64) if task == "binary" else None,
                )
        l2t_blend_sel = flc.select_ensemble_weights(
            np.column_stack([l1t_ev, l2t_ev]), y_ev, task=task, method=default_sel, fold_ids=fids_ev
        )
    else:
        l2t_oof = np.asarray(ens_l2t.oof_predictions_, dtype=np.float64) * sig_scale
        l1t_oof = (oof_trees * sig_scale) @ sel_trees.weights + sel_trees.intercept
        l2t_blend_sel = flc.select_ensemble_weights(
            np.column_stack([l1t_oof, l2t_oof]), y_fit_src, task=task, method=default_sel, fold_ids=ens.fold_ids_
        )
    l2t_raw_te = np.asarray(l2t_bst.predict(Z_te_trees, raw_score=True), dtype=np.float64)
    l2t_comb_te = (
        l2t_blend_sel.weights[0] * trees_scaled_te
        + l2t_blend_sel.weights[1] * (l2t_raw_te * sig_scale)
        + l2t_blend_sel.intercept
    )
    trees_l2_metrics = eval_metrics(y_te, _stable_sigmoid(l2t_comb_te) if task == "binary" else l2t_comb_te, task)
    l2_trees_s = time.perf_counter() - t_l2t

    def _fmt(m: Dict[str, float]) -> str:
        if task == "binary":
            return f"ll={m['logloss']:.5f} auc={m['roc_auc']:.5f}"
        return f"rmse={m['rmse']:.5f} r2={m['r2']:.5f}"

    v1_str = ""
    if v1_entry is not None:
        v1_m = v1_entry["selectors"][default_sel]["test_metrics"]
        v1_str = f" | v1: {_fmt(v1_m)} wall={v1_entry['timings']['total_s']:.2f}s"
    print(f"  [Trees-only v2 L1]        {_fmt(trees_only_metrics)} | wall={trees_wall_s:.2f}s{v1_str}", flush=True)
    print(f"  [Trees-only v2 + L2]      {_fmt(trees_l2_metrics)}", flush=True)
    if include_neural:
        print(
            f"  [Trees + TabM v2 L1]      {_fmt(l1_all_metrics)} | tabm_w={float(ens.selection_.weights[-1]):.3f}",
            flush=True,
        )
        print(f"  [Trees + TabM v2 + L2]    {_fmt(l2_blend_metrics)}", flush=True)

    result: Dict[str, Any] = {
        "dataset": name,
        "openml_id": data_id,
        "amlb_task_id": amlb_task_id,
        "amlb_fold": amlb_fold,
        "task": task,
        "n_rows": n_rows,
        "n_cols": n_cols,
        "n_cats": n_cats,
        "n_train": len(X_tr),
        "n_test": len(X_te),
        "total_trees_trained": int(total_trees),
        "total_effective_trees": int(total_eff_trees),
        "trees_only_selected_trees": int(trees_only_selected_trees),
        "trees_per_sec": float(agg_tps),
        "peak_vram_mb": float(peak_vram),
        "timings": {
            **ens.timings_,
            "trees_only_wall_s": float(trees_wall_s),
            "trees_only_train_s": float(tree_train_s),
            "trees_only_l2_s": float(l2_trees_s),
            "trees_only_predict_ms": float(trees_only_predict_ms),
            "l1_all_predict_ms": float(l1_all_predict_ms),
            "predict_ms": float(pred_ms),
        },
        "trees_only_l1": {
            "method": default_sel,
            "oof_metric": float(sel_trees.oof_metric),
            "test_metrics": trees_only_metrics,
            "n_selected": int(sel_trees.n_selected),
            "selected_families": trees_selected_fams,
        },
        "trees_only_caruana": {
            "oof_metric": float(sel_trees_caruana.oof_metric),
            "test_metrics": trees_caruana_metrics,
        },
        "trees_only_l2_blend": {
            "oof_metric": float(l2t_blend_sel.oof_metric),
            "test_metrics": trees_l2_metrics,
            "blend_weights": [float(x) for x in l2t_blend_sel.weights],
        },
        "families": family_results,
    }
    if include_neural:
        result["trees_plus_tabm_l1"] = {
            "method": default_sel,
            "oof_metric": float(ens.selection_.oof_metric),
            "test_metrics": l1_all_metrics,
            "n_selected": int(ens.selection_.n_selected),
            "tabm_weight": float(ens.selection_.weights[-1]),
            "selected_families": l1_all_selected,
        }
        result["trees_plus_tabm_l2_pure"] = {
            "oof_metric": float(ens.layer2_oof_metric_ or 0.0),
            "test_metrics": l2_pure_metrics,
        }
        result["trees_plus_tabm_l2_blend"] = {
            "oof_metric": float(ens.layer2_blend_oof_metric_ or 0.0),
            "test_metrics": l2_blend_metrics,
            "blend_weights": [float(x) for x in ens.layer2_blend_selection_.weights]
            if ens.layer2_blend_selection_ is not None
            else [],
        }
    return result


def run_matched_500r_speedup_probe(
    cache_dir: Path,
    v1_by_name: Dict[str, Any],
    *,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run apples-to-apples 500-round capped probe against v1 on categorical-heavy binary datasets."""
    out: Dict[str, Any] = {}
    for name, did, task in MATCHED_500R_DATASETS:
        X, y = load_openml_dataset(name, did, task, cache_dir)
        X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
        X_tr = X_tr.reset_index(drop=True)
        has_cats = any(isinstance(X_tr[c].dtype, pd.CategoricalDtype) for c in X_tr.columns)
        specs500 = [
            flc.ModelSpec(
                name=sp.name,
                params=sp.params,
                num_boost_round=min(500, sp.num_boost_round) if sp.num_boost_round is not None else 500,
                oblique=sp.oblique,
                early_stopping_rounds=min(50, sp.early_stopping_rounds) if sp.early_stopping_rounds is not None else 50,
            )
            for sp in flc.default_diverse_specs(
                task=task, has_categoricals=has_cats, include_oblique=True, preset="automl"
            )
            if sp.name not in ("gbdt_slow_lr015", "oblique_dart")
        ]
        t0 = time.perf_counter()
        ens500 = flc.DiverseEnsemble(
            task=task,
            specs=specs500,
            nfold=5,
            num_boost_round=500,
            early_stopping_rounds=50,
            selector="nn_logistic",
            include_oblique=True,
            oblique_projections=64,
            oblique_density=3.0,
            batch_mode="all_at_once",
            device_type="cuda",
            seed=seed,
        ).fit(X_tr, y_tr)
        dt = time.perf_counter() - t0
        v1_entry = v1_by_name.get(name)
        v1_s = float(v1_entry["timings"]["total_s"]) if v1_entry is not None else 0.0
        out[name] = {
            "v1_total_s": v1_s,
            "v2_500r_total_s": float(dt),
            "speedup_x": float(v1_s / dt) if v1_s > 0.0 else 0.0,
            "v1_trees": int(v1_entry["total_trees_trained"]) if v1_entry is not None else 0,
            "v2_500r_trees": int(ens500.total_trees_trained_),
            "v1_tps": float(v1_entry["trees_per_sec"]) if v1_entry is not None else 0.0,
            "v2_500r_tps": float(ens500.total_trees_trained_ / max(ens500.timings_["train_total_s"], 1e-9)),
            "oof_predict_s": float(sum(float(st.get("oof_predict_s", 0.0)) for st in ens500.family_stats_)),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Falcata DiverseEnsemble v2 AutoML benchmark across 10 OpenML datasets."
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/falcata-automl-datasets"))
    parser.add_argument(
        "--v1-json",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "docs/2026-12-13_diverse-tree-ensemble-automl-results.json",
    )
    parser.add_argument("--out-json", type=Path, default=Path("diverse_ensemble_v2_results.json"))
    parser.add_argument("--datasets", nargs="*", default=None, help="Optional subset of dataset names to run.")
    parser.add_argument("--no-neural", action="store_true", help="Disable GPU TabularTabM candidate.")
    parser.add_argument(
        "--layer2-holdout-frac",
        type=float,
        default=0.0,
        help="Outer meta-holdout fraction for Layer-2 (0.0 = AutoGluon-style same-fold K-fold stacking; 0.15 = disjoint holdout).",
    )
    parser.add_argument(
        "--skip-matched-500r",
        action="store_true",
        help="Skip the matched 500-round categorical speedup probe on adult/bank-marketing/airlines.",
    )
    parser.add_argument(
        "--amlb-fold",
        type=int,
        default=None,
        help="Evaluate on exact OpenML AMLB 10-fold CV (90:10) split for this fold index (0..9) across the 6 AMLB tasks.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.amlb_fold is not None:
        if not (0 <= args.amlb_fold <= 9):
            raise ValueError(f"--amlb-fold must be in 0..9, got {args.amlb_fold}")
        valid_names = set(AMLB_TASKS.keys())
        if args.datasets:
            unknown = sorted(set(args.datasets) - valid_names)
            if unknown:
                raise ValueError(f"Unknown AMLB dataset name(s): {unknown}; valid choices: {sorted(valid_names)}")
            selected_amlb = [(n, AMLB_TASKS[n][0], AMLB_TASKS[n][1], AMLB_TASKS[n][2]) for n in args.datasets]
        else:
            selected_amlb = [(n, did, tid, t) for n, (did, tid, t) in AMLB_TASKS.items()]
        selected_runs = selected_amlb
    else:
        valid_names = {d[0] for d in DATASETS}
        if args.datasets:
            unknown = sorted(set(args.datasets) - valid_names)
            if unknown:
                raise ValueError(f"Unknown dataset name(s): {unknown}; valid choices: {sorted(valid_names)}")
            selected = [d for d in DATASETS if d[0] in set(args.datasets)]
        else:
            selected = list(DATASETS)
        selected_runs = [(n, did, None, t) for n, did, t in selected]

    v1_by_name: Dict[str, Any] = {}
    if args.v1_json.exists():
        v1_data = json.loads(args.v1_json.read_text())
        for d in v1_data.get("runs", []):
            v1_by_name[d["dataset"]] = d

    t_all = time.perf_counter()
    results = [
        run_dataset_v2(
            name,
            data_id,
            task,
            args.cache_dir,
            v1_by_name.get(name),
            include_neural=not args.no_neural,
            layer2_holdout_frac=args.layer2_holdout_frac,
            seed=args.seed,
            amlb_task_id=amlb_tid,
            amlb_fold=args.amlb_fold,
        )
        for name, data_id, amlb_tid, task in selected_runs
    ]
    total_wall_s = float(time.perf_counter() - t_all)

    matched_500r: Dict[str, Any] = {}
    if not args.skip_matched_500r and args.amlb_fold is None:
        matched_500r = run_matched_500r_speedup_probe(args.cache_dir, v1_by_name, seed=args.seed)

    payload = _round_json(
        {
            "benchmark": (
                f"diverse_ensemble_v2_amlb_fold{args.amlb_fold}"
                if args.amlb_fold is not None
                else "diverse_ensemble_v2_vs_v1"
            ),
            "hardware": _detect_hardware_str(),
            "config": {
                "split": (
                    {"type": "openml_amlb_cv10", "repeat": 0, "fold": int(args.amlb_fold)}
                    if args.amlb_fold is not None
                    else {"type": "train_test_split_80_20", "seed": int(args.seed)}
                ),
                "preset": "automl",
                "nfold": 5,
                "num_boost_round": 2500,
                "gbdt_slow_lr015_rounds": 4000,
                "early_stopping_rounds": 100,
                "batch_mode": "all_at_once",
                "include_oblique": True,
                "oblique_projections": 128,
                "oblique_density": [2.0, 3.0, 5.0],
                "include_neural": not args.no_neural,
                "neural_model": "TabularTabM(k=16, d_block=256, n_blocks=3)" if not args.no_neural else None,
                "stack_layer2": True,
                "layer2_model": "gbdt",
                "layer2_blend": True,
                "layer2_holdout_frac": float(args.layer2_holdout_frac),
                "seed": int(args.seed),
            },
            "total_wall_s": total_wall_s,
            "matched_500r_speedups": matched_500r,
            "datasets": results,
        }
    )
    args.out_json.write_text(json.dumps(payload, indent=4) + "\n")
    print(f"\nCompleted {len(results)} datasets in {total_wall_s:.1f}s -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
