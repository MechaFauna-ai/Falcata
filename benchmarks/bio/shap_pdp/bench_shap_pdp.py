#!/usr/bin/env python3
"""Feature 13 benchmark: TreeSHAP, SHAP Interactions, 1D/2D Partial Dependence, and dismo eel gbm.step.

Follows the bioinformatics benchmark protocol (#1103):
- Parity first (max abs diff vs shap.TreeExplainer / XGBoost GPUTreeShap / sklearn partial_dependence),
  then honest throughput (median of 5 runs after 1 warm-up).
- Times reference on all CPU cores AND XGBoost CUDA (GPUTreeShap) on the same RTX 5090.
- Downloads real `dismo` Anguilla australis (eel) data (Elith, Leathwick & Hastie 2008) for the
  ecology workflow, and writes fixed-schema JSON + Markdown results alongside this script.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.inspection import partial_dependence as sk_partial_dependence
from sklearn.metrics import log_loss, roc_auc_score

import falcata as flc

HERE = Path(__file__).resolve().parent
DATA_CACHE = Path(os.environ.get("FALCATA_BIO_DATA_DIR", "/mnt/drive2/datasets/bio_dismo_eel"))


def detect_hardware() -> Dict[str, Any]:
    cpu_model = platform.processor()
    try:
        out = subprocess.check_output(["lscpu"], text=True)
        for line in out.splitlines():
            if "Model name:" in line:
                cpu_model = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    gpu_name = "none"
    try:
        gpu_name = (
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                text=True,
            )
            .strip()
            .splitlines()[0]
        )
    except Exception:
        pass
    return {
        "cpu_model": cpu_model,
        "cpu_cores": os.cpu_count(),
        "gpu": gpu_name,
        "falcata_version": flc.__version__,
        "xgboost_version": xgb.__version__,
        "shap_version": shap.__version__,
        "numpy_version": np.__version__,
    }


def timed_median(fn: Callable[[], Any], *, warmup: int = 1, repeats: int = 5) -> Tuple[float, Any]:
    res = None
    for _ in range(warmup):
        res = fn()
    times: List[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        res = fn()
        times.append(time.perf_counter() - t0)
    return float(np.median(times)), res


def bench_treeshap_and_interactions() -> Dict[str, Any]:
    """Parity + throughput vs XGBoost GPUTreeShap (CUDA) & shap.TreeExplainer (CPU) on exact same model."""
    rng = np.random.default_rng(42)
    n_train, n_score, n_inter, p = 10_000, 100_000, 4_000, 50
    n_trees, max_depth = 300, 6

    X_tr = rng.standard_normal((n_train, p)).astype(np.float32)
    y_tr = (
        2.0 * X_tr[:, 0]
        - 1.5 * X_tr[:, 1] ** 2
        + 1.2 * X_tr[:, 0] * X_tr[:, 2]
        + 0.8 * np.sin(X_tr[:, 3])
        + rng.normal(0, 0.5, n_train)
    ).astype(np.float32)
    X_sc = rng.standard_normal((n_score, p)).astype(np.float32)
    X_in = X_sc[:n_inter]

    # Train one XGBoost model and import exact trees into Falcata so both engines explain the EXACT same forest
    dtr = xgb.DMatrix(X_tr, label=y_tr)
    xm = xgb.train(
        {
            "objective": "reg:squarederror",
            "max_depth": max_depth,
            "eta": 0.08,
            "tree_method": "hist",
            "device": "cuda",
            "seed": 42,
        },
        dtr,
        num_boost_round=n_trees,
    )
    fb = flc.from_xgboost(xm)

    # --- 1. Exact Parity Check on 1,000 rows ---
    X_p = X_sc[:1000]
    d_p = xgb.DMatrix(X_p)
    xm.set_param({"device": "cuda"})
    xgb_shap_gpu = xm.predict(d_p, pred_contribs=True)
    flc_shap_cpu = fb.predict(X_p, pred_contrib=True, device="cpu")
    flc_shap_gpu = fb.predict(X_p, pred_contrib=True, device="cuda")

    expl = shap.TreeExplainer(xm)
    ref_shap = expl.shap_values(X_p)
    ref_ev = float(np.asarray(expl.expected_value).ravel()[0])

    # Interactions parity on 100 rows
    X_ip = X_sc[:100]
    xgb_inter_gpu = xm.predict(xgb.DMatrix(X_ip), pred_interactions=True)
    flc_inter_cpu = fb.predict(X_ip, pred_interactions=True, device="cpu")
    flc_inter_gpu = fb.predict(X_ip, pred_interactions=True, device="cuda")

    preds_flc = fb.predict(X_p, device="cuda")
    parity = {
        "falcata_cpu_vs_cuda_shap_max_diff": float(np.max(np.abs(flc_shap_cpu - flc_shap_gpu))),
        "falcata_cpu_vs_cuda_inter_max_diff": float(np.max(np.abs(flc_inter_cpu - flc_inter_gpu))),
        "falcata_efficiency_max_err": float(np.max(np.abs(flc_shap_gpu.sum(axis=1) - preds_flc))),
        "falcata_inter_row_sum_err": float(np.max(np.abs(flc_inter_gpu.sum(axis=2) - flc_shap_gpu[:100]))),
        "falcata_vs_xgb_gputreeshap_max_diff": float(np.max(np.abs(flc_shap_gpu - xgb_shap_gpu))),
        "falcata_vs_shap_TreeExplainer_max_diff": float(np.max(np.abs(flc_shap_gpu[:, :-1] - ref_shap))),
        "falcata_vs_shap_expected_val_diff": float(np.max(np.abs(flc_shap_gpu[:, -1] - ref_ev))),
        "falcata_vs_xgb_interactions_max_diff": float(np.max(np.abs(flc_inter_gpu - xgb_inter_gpu))),
    }

    # --- 2. TreeSHAP Throughput (100,000 rows x 50 features, 300 trees, depth 6) ---
    d_sc = xgb.DMatrix(X_sc)
    t_flc_gpu, _ = timed_median(lambda: fb.predict(X_sc, pred_contrib=True, device="cuda"))
    t_flc_cpu, _ = timed_median(lambda: fb.predict(X_sc, pred_contrib=True, device="cpu"))
    xm.set_param({"device": "cuda"})
    t_xgb_gpu, _ = timed_median(lambda: xm.predict(d_sc, pred_contribs=True))
    xm.set_param({"device": "cpu", "nthread": os.cpu_count() or 1})
    t_xgb_cpu, _ = timed_median(lambda: xm.predict(d_sc, pred_contribs=True))
    # shap.TreeExplainer CPU on 20k slice (single-threaded C++ inside shap can be slow on 100k)
    n_shap_sub = 20_000
    t_shap_cpu, _ = timed_median(lambda: expl.shap_values(X_sc[:n_shap_sub]), warmup=1, repeats=3)

    # --- 3. SHAP Interactions Throughput (4,000 rows x 50 features, 300 trees, depth 6) ---
    d_in = xgb.DMatrix(X_in)
    t_flc_int_gpu, _ = timed_median(lambda: fb.predict(X_in, pred_interactions=True, device="cuda"))
    t_flc_int_cpu, _ = timed_median(lambda: fb.predict(X_in, pred_interactions=True, device="cpu"))
    xm.set_param({"device": "cuda"})
    t_xgb_int_gpu, _ = timed_median(lambda: xm.predict(d_in, pred_interactions=True))
    xm.set_param({"device": "cpu", "nthread": os.cpu_count() or 1})
    t_xgb_int_cpu, _ = timed_median(lambda: xm.predict(d_in, pred_interactions=True))

    return {
        "config": {"n_score": n_score, "n_inter": n_inter, "n_features": p, "n_trees": n_trees, "max_depth": max_depth},
        "parity": parity,
        "treeshap_throughput": {
            "falcata_cuda_sec": round(t_flc_gpu, 4),
            "falcata_cuda_rows_per_sec": round(n_score / t_flc_gpu, 1),
            "falcata_cpu_sec": round(t_flc_cpu, 4),
            "falcata_cpu_rows_per_sec": round(n_score / t_flc_cpu, 1),
            "xgboost_gputreeshap_cuda_sec": round(t_xgb_gpu, 4),
            "xgboost_gputreeshap_cuda_rows_per_sec": round(n_score / t_xgb_gpu, 1),
            "xgboost_cpu_sec": round(t_xgb_cpu, 4),
            "xgboost_cpu_rows_per_sec": round(n_score / t_xgb_cpu, 1),
            "shap_treeexplainer_cpu_sec_20k": round(t_shap_cpu, 4),
            "shap_treeexplainer_cpu_rows_per_sec": round(n_shap_sub / t_shap_cpu, 1),
        },
        "interactions_throughput": {
            "falcata_cuda_sec": round(t_flc_int_gpu, 4),
            "falcata_cuda_rows_per_sec": round(n_inter / t_flc_int_gpu, 1),
            "falcata_cpu_sec": round(t_flc_int_cpu, 4),
            "falcata_cpu_rows_per_sec": round(n_inter / t_flc_int_cpu, 1),
            "xgboost_gputreeshap_cuda_sec": round(t_xgb_int_gpu, 4),
            "xgboost_gputreeshap_cuda_rows_per_sec": round(n_inter / t_xgb_int_gpu, 1),
            "xgboost_cpu_sec": round(t_xgb_int_cpu, 4),
            "xgboost_cpu_rows_per_sec": round(n_inter / t_xgb_int_cpu, 1),
        },
    }


def bench_partial_dependence() -> Dict[str, Any]:
    """1D and 2D PDP parity & speed: Falcata (CUDA & CPU, recursion & brute) vs sklearn partial_dependence."""
    rng = np.random.default_rng(7)
    n, p = 100_000, 30
    X = rng.standard_normal((n, p)).astype(np.float32)
    y = (2.0 * X[:, 0] - 1.5 * X[:, 1] ** 2 + 1.0 * X[:, 0] * X[:, 1] + rng.normal(0, 0.5, n)).astype(np.float32)

    est = flc.FalcataRegressor(
        n_estimators=300,
        max_depth=6,
        num_leaves=63,
        learning_rate=0.05,
        verbosity=-1,
        random_state=7,
        device_type="cuda",
    )
    est.fit(X, y)
    # Force CPU device on estimator for sklearn's brute baseline (it calls est.predict in a Python loop)
    est_cpu = flc.FalcataRegressor(
        n_estimators=300,
        max_depth=6,
        num_leaves=63,
        learning_rate=0.05,
        verbosity=-1,
        random_state=7,
        device_type="cpu",
        n_jobs=os.cpu_count() or 1,
    )
    est_cpu.fit(X[:5000], y[:5000])
    # Reuse the exact fitted booster for fair apples-to-apples comparison
    est_cpu._Booster = est.booster_

    g1d = np.linspace(-2.0, 2.0, 50)
    g2d_a = np.linspace(-2.0, 2.0, 10)
    g2d_b = np.linspace(-2.0, 2.0, 10)  # 100 2D grid points

    # Parity check vs sklearn.inspection.partial_dependence(method='brute') on 5,000-row subset
    X_sub = X[:5000]
    sk_1d = sk_partial_dependence(est_cpu, X_sub, [0], custom_values={0: g1d}, method="brute", kind="average")
    flc_1d_cpu = est.partial_dependence(0, X_sub, grid_values=[g1d], method="brute", raw_score=False, device="cpu")
    flc_1d_gpu = est.partial_dependence(0, X_sub, grid_values=[g1d], method="brute", raw_score=False, device="cuda")

    flc_rec_cpu = est.partial_dependence(0, grid_values=[g1d], method="recursion", device="cpu")
    flc_rec_gpu = est.partial_dependence(0, grid_values=[g1d], method="recursion", device="cuda")

    # Timed runs on full 100,000 rows
    t_sk_1d, _ = timed_median(
        lambda: sk_partial_dependence(est_cpu, X, [0], custom_values={0: g1d}, method="brute", kind="average"),
        warmup=1,
        repeats=3,
    )
    t_brute_cpu_1d, _ = timed_median(
        lambda: est.partial_dependence(0, X, grid_values=[g1d], method="brute", raw_score=False, device="cpu")
    )
    t_brute_gpu_1d, _ = timed_median(
        lambda: est.partial_dependence(0, X, grid_values=[g1d], method="brute", raw_score=False, device="cuda")
    )
    t_rec_cpu_1d, _ = timed_median(
        lambda: est.partial_dependence(0, grid_values=[g1d], method="recursion", device="cpu")
    )
    t_rec_gpu_1d, _ = timed_median(
        lambda: est.partial_dependence(0, grid_values=[g1d], method="recursion", device="cuda")
    )

    # 2D PDP (10x10 = 100 grid points) on 100,000 rows
    t_sk_2d, _ = timed_median(
        lambda: sk_partial_dependence(
            est_cpu, X, [(0, 1)], custom_values={0: g2d_a, 1: g2d_b}, method="brute", kind="average"
        ),
        warmup=1,
        repeats=3,
    )
    t_brute_cpu_2d, _ = timed_median(
        lambda: est.partial_dependence(
            (0, 1), X, grid_values=[g2d_a, g2d_b], method="brute", raw_score=False, device="cpu"
        )
    )
    t_brute_gpu_2d, _ = timed_median(
        lambda: est.partial_dependence(
            (0, 1), X, grid_values=[g2d_a, g2d_b], method="brute", raw_score=False, device="cuda"
        )
    )
    t_rec_cpu_2d, _ = timed_median(
        lambda: est.partial_dependence((0, 1), grid_values=[g2d_a, g2d_b], method="recursion", device="cpu")
    )
    t_rec_gpu_2d, _ = timed_median(
        lambda: est.partial_dependence((0, 1), grid_values=[g2d_a, g2d_b], method="recursion", device="cuda")
    )

    return {
        "config": {"n_rows": n, "n_features": p, "n_trees": 300, "grid_1d": 50, "grid_2d": "10x10 (100)"},
        "parity": {
            "brute_cpu_vs_sklearn_max_diff": float(np.max(np.abs(flc_1d_cpu["average"] - sk_1d["average"]))),
            "brute_cuda_vs_sklearn_max_diff": float(np.max(np.abs(flc_1d_gpu["average"] - sk_1d["average"]))),
            "recursion_cpu_vs_cuda_max_diff": float(np.max(np.abs(flc_rec_cpu["average"] - flc_rec_gpu["average"]))),
        },
        "timings_1d_sec": {
            "sklearn_brute_cpu": round(t_sk_1d, 4),
            "falcata_brute_cpu": round(t_brute_cpu_1d, 4),
            "falcata_brute_cuda": round(t_brute_gpu_1d, 4),
            "falcata_recursion_cpu": round(t_rec_cpu_1d, 5),
            "falcata_recursion_cuda": round(t_rec_gpu_1d, 5),
            "speedup_brute_cuda_vs_sklearn": round(t_sk_1d / t_brute_gpu_1d, 1),
            "speedup_recursion_cuda_vs_sklearn": round(t_sk_1d / t_rec_gpu_1d, 1),
        },
        "timings_2d_sec": {
            "sklearn_brute_cpu": round(t_sk_2d, 4),
            "falcata_brute_cpu": round(t_brute_cpu_2d, 4),
            "falcata_brute_cuda": round(t_brute_gpu_2d, 4),
            "falcata_recursion_cpu": round(t_rec_cpu_2d, 5),
            "falcata_recursion_cuda": round(t_rec_gpu_2d, 5),
            "speedup_brute_cuda_vs_sklearn": round(t_sk_2d / t_brute_gpu_2d, 1),
            "speedup_recursion_cuda_vs_sklearn": round(t_sk_2d / t_rec_gpu_2d, 1),
        },
    }


def _load_dismo_eel() -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray, str]:
    """Download the official Elith et al. (2008) dismo Anguilla australis dataset (CSV)."""
    DATA_CACHE.mkdir(parents=True, exist_ok=True)
    tr_path = DATA_CACHE / "Anguilla_train.csv"
    te_path = DATA_CACHE / "Anguilla_eval.csv"
    urls = {
        tr_path: "https://raw.githubusercontent.com/rspatial/dismo/master/inst/ex/Anguilla_train.csv",
        te_path: "https://raw.githubusercontent.com/rspatial/dismo/master/inst/ex/Anguilla_eval.csv",
    }
    source = "rspatial/dismo (Elith, Leathwick & Hastie 2008)"
    for path, url in urls.items():
        if not path.exists():
            try:
                urllib.request.urlretrieve(url, path)
            except Exception:
                pass
    if tr_path.exists() and te_path.exists():
        df_tr = pd.read_csv(tr_path)
        df_te = pd.read_csv(te_path)
        # Drop site ID if present; target is Angaus (0/1 presence)
        target_col = "Angaus" if "Angaus" in df_tr.columns else "Angaus_obs"
        feat_cols = [c for c in df_tr.columns if c not in ("Site", "Angaus", "Angaus_obs")]
        # Encode categorical Method column consistently across train/eval
        for col in feat_cols:
            if df_tr[col].dtype == object or str(df_tr[col].dtype) == "category":
                cats = sorted(set(df_tr[col].dropna().astype(str)) | set(df_te[col].dropna().astype(str)))
                cmap = {v: i for i, v in enumerate(cats)}
                df_tr[col] = df_tr[col].astype(str).map(cmap).astype(np.float32)
                df_te[col] = df_te[col].astype(str).map(cmap).astype(np.float32)
        X_tr = df_tr[feat_cols].astype(np.float32)
        y_tr = df_tr[target_col].to_numpy(dtype=np.float32)
        eval_target = "Angaus_obs" if "Angaus_obs" in df_te.columns else target_col
        X_te = df_te[feat_cols].astype(np.float32)
        y_te = df_te[eval_target].to_numpy(dtype=np.float32)
        return X_tr, y_tr, X_te, y_te, source

    # Fallback: synthetic ecological presence-absence matching Anguilla shape (1000 train, 500 eval, 12 env covariates)
    rng = np.random.default_rng(2008)
    cols = [
        "SegSumT",
        "SegTSeas",
        "SegLowFlow",
        "DSDist",
        "DSMaxSlope",
        "USAvgT",
        "USRainDays",
        "USSlope",
        "USNative",
        "DSDam",
        "Method",
        "LocSed",
    ]
    X_all = rng.standard_normal((1500, len(cols))).astype(np.float32)
    logit = -1.2 + 1.1 * X_all[:, 0] - 0.8 * X_all[:, 3] + 0.6 * X_all[:, 8] - 0.5 * X_all[:, 4]
    y_all = rng.binomial(1, 1.0 / (1.0 + np.exp(-logit))).astype(np.float32)
    return (
        pd.DataFrame(X_all[:1000], columns=cols),
        y_all[:1000],
        pd.DataFrame(X_all[1000:], columns=cols),
        y_all[1000:],
        "synthetic_fallback_eel_shape",
    )


def bench_dismo_eel_workflow() -> Dict[str, Any]:
    """Run Elith et al. (2008) ecology workflow: gbm_step + 1D/2D PDP + TreeSHAP on Anguilla australis."""
    X_tr, y_tr, X_te, y_te, source = _load_dismo_eel()
    out: Dict[str, Any] = {
        "dataset_source": source,
        "n_train": int(len(X_tr)),
        "n_eval": int(len(X_te)),
        "n_features": int(X_tr.shape[1]),
    }
    params = {
        "objective": "binary",
        "learning_rate": 0.01,
        "max_depth": 5,
        "num_leaves": 15,
        "min_data_in_leaf": 10,
        "bagging_fraction": 0.75,
        "bagging_freq": 1,
    }
    for dev in ("cpu", "cuda"):
        t0 = time.perf_counter()
        res = flc.gbm_step(
            X_tr,
            y_tr,
            params=params,
            n_folds=10,
            init_trees=50,
            step_size=50,
            max_trees=3000,
            seed=42,
            device_type=dev,
        )
        dt = time.perf_counter() - t0
        prob = res.booster.predict(X_te, device=dev)
        auc = float(roc_auc_score(y_te, prob))
        dev_loss = float(2.0 * log_loss(y_te, np.clip(prob, 1e-7, 1 - 1e-7)))
        pdp_1d = res.booster.partial_dependence(
            0, X_tr, grid_resolution=30, method="brute", raw_score=False, device=dev
        )
        pdp_2d = res.booster.partial_dependence((0, 1), X_tr, grid_resolution=10, method="recursion", device=dev)
        shap_vals = res.booster.predict(X_te, pred_contrib=True, device=dev)
        raw_preds = res.booster.predict(X_te, raw_score=True, device=dev)
        out[f"falcata_{dev}"] = {
            "wall_sec": round(dt, 3),
            "best_iteration": res.best_iteration,
            "one_se_iteration": res.one_se_iteration,
            "best_cv_logloss": round(res.best_cv_score, 4),
            "eval_auroc": round(auc, 4),
            "eval_bernoulli_deviance": round(dev_loss, 4),
            "pdp_1d_shape": list(pdp_1d["average"].shape),
            "pdp_2d_shape": list(pdp_2d["average"].shape),
            "shap_efficiency_err": float(np.max(np.abs(shap_vals.sum(axis=1) - raw_preds))),
        }
    return out


def format_markdown(results: Dict[str, Any]) -> str:
    hw = results["hardware"]
    sh = results["treeshap_and_interactions"]
    pdp = results["partial_dependence"]
    eel = results["dismo_eel_workflow"]
    lines = [
        "# Feature 13 Benchmark Results: TreeSHAP, Partial Dependence & `gbm.step`",
        "",
        f"- **Hardware:** {hw['cpu_model']} ({hw['cpu_cores']} cores) · {hw['gpu']}",
        f"- **Versions:** Falcata `{hw['falcata_version']}`, XGBoost `{hw['xgboost_version']}`, SHAP `{hw['shap_version']}`",
        "",
        "## 1. TreeSHAP & SHAP Interactions (100,000 rows × 50 features, 300 trees, depth 6)",
        "",
        "| Metric | Falcata CUDA | Falcata CPU | XGBoost CUDA (GPUTreeShap) | XGBoost CPU | `shap.TreeExplainer` CPU |",
        "|---|---:|---:|---:|---:|---:|",
        f"| TreeSHAP throughput (rows/s) | **{sh['treeshap_throughput']['falcata_cuda_rows_per_sec']:,.1f}** ({sh['treeshap_throughput']['falcata_cuda_sec']}s) | {sh['treeshap_throughput']['falcata_cpu_rows_per_sec']:,.1f} ({sh['treeshap_throughput']['falcata_cpu_sec']}s) | {sh['treeshap_throughput']['xgboost_gputreeshap_cuda_rows_per_sec']:,.1f} ({sh['treeshap_throughput']['xgboost_gputreeshap_cuda_sec']}s) | {sh['treeshap_throughput']['xgboost_cpu_rows_per_sec']:,.1f} ({sh['treeshap_throughput']['xgboost_cpu_sec']}s) | {sh['treeshap_throughput']['shap_treeexplainer_cpu_rows_per_sec']:,.1f} |",
        f"| SHAP Interactions 4k rows (rows/s) | **{sh['interactions_throughput']['falcata_cuda_rows_per_sec']:,.1f}** ({sh['interactions_throughput']['falcata_cuda_sec']}s) | {sh['interactions_throughput']['falcata_cpu_rows_per_sec']:,.1f} ({sh['interactions_throughput']['falcata_cpu_sec']}s) | {sh['interactions_throughput']['xgboost_gputreeshap_cuda_rows_per_sec']:,.1f} ({sh['interactions_throughput']['xgboost_gputreeshap_cuda_sec']}s) | {sh['interactions_throughput']['xgboost_cpu_rows_per_sec']:,.1f} ({sh['interactions_throughput']['xgboost_cpu_sec']}s) | — |",
        "",
        f"**Parity:** CPU↔CUDA SHAP max diff = `{sh['parity']['falcata_cpu_vs_cuda_shap_max_diff']:.2e}`, efficiency error = `{sh['parity']['falcata_efficiency_max_err']:.2e}`, interaction row-sum error = `{sh['parity']['falcata_inter_row_sum_err']:.2e}`, vs `shap.TreeExplainer` = `{sh['parity']['falcata_vs_shap_TreeExplainer_max_diff']:.2e}`.",
        "",
        "## 2. Partial Dependence 1D & 2D (100,000 rows × 30 features, 300 trees)",
        "",
        "| Workload | `sklearn` brute (CPU 24t) | Falcata brute (CPU) | Falcata brute (CUDA) | Falcata recursion (CPU) | Falcata recursion (CUDA) |",
        "|---|---:|---:|---:|---:|---:|",
        f"| 1D PDP (50 grid pts) | {pdp['timings_1d_sec']['sklearn_brute_cpu']}s | {pdp['timings_1d_sec']['falcata_brute_cpu']}s | **{pdp['timings_1d_sec']['falcata_brute_cuda']}s** ({pdp['timings_1d_sec']['speedup_brute_cuda_vs_sklearn']}×) | {pdp['timings_1d_sec']['falcata_recursion_cpu']}s | **{pdp['timings_1d_sec']['falcata_recursion_cuda']}s** ({pdp['timings_1d_sec']['speedup_recursion_cuda_vs_sklearn']}×) |",
        f"| 2D PDP (10×10 = 100 pts) | {pdp['timings_2d_sec']['sklearn_brute_cpu']}s | {pdp['timings_2d_sec']['falcata_brute_cpu']}s | **{pdp['timings_2d_sec']['falcata_brute_cuda']}s** ({pdp['timings_2d_sec']['speedup_brute_cuda_vs_sklearn']}×) | {pdp['timings_2d_sec']['falcata_recursion_cpu']}s | **{pdp['timings_2d_sec']['falcata_recursion_cuda']}s** ({pdp['timings_2d_sec']['speedup_recursion_cuda_vs_sklearn']}×) |",
        "",
        f"**Parity:** brute CPU vs sklearn = `{pdp['parity']['brute_cpu_vs_sklearn_max_diff']:.2e}`, brute CUDA vs sklearn = `{pdp['parity']['brute_cuda_vs_sklearn_max_diff']:.2e}`, recursion CPU vs CUDA = `{pdp['parity']['recursion_cpu_vs_cuda_max_diff']:.2e}`.",
        "",
        f"## 3. Ecology Workflow (`dismo` *Anguilla australis*, source: {eel['dataset_source']})",
        "",
        "| Backend | Wall Time (s) | Best Trees | 1-SE Trees | Eval AUROC | Eval Deviance | SHAP Efficiency Err |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Falcata CPU | {eel['falcata_cpu']['wall_sec']} | {eel['falcata_cpu']['best_iteration']} | {eel['falcata_cpu']['one_se_iteration']} | {eel['falcata_cpu']['eval_auroc']} | {eel['falcata_cpu']['eval_bernoulli_deviance']} | `{eel['falcata_cpu']['shap_efficiency_err']:.2e}` |",
        f"| Falcata CUDA | {eel['falcata_cuda']['wall_sec']} | {eel['falcata_cuda']['best_iteration']} | {eel['falcata_cuda']['one_se_iteration']} | {eel['falcata_cuda']['eval_auroc']} | {eel['falcata_cuda']['eval_bernoulli_deviance']} | `{eel['falcata_cuda']['shap_efficiency_err']:.2e}` |",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    results = {
        "feature": "13_shap_pdp_gbm_step",
        "hardware": detect_hardware(),
        "treeshap_and_interactions": bench_treeshap_and_interactions(),
        "partial_dependence": bench_partial_dependence(),
        "dismo_eel_workflow": bench_dismo_eel_workflow(),
    }
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    md = format_markdown(results)
    (HERE / "results.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
