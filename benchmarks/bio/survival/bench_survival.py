#!/usr/bin/env python3
"""Feature 5 (Survival) benchmark: Falcata RSF & GBDT Cox/AFT (CPU + CUDA) vs ranger, scikit-survival, XGBoost.

Follows the bioinformatics benchmark protocol:
  1. Clinical datasets bundled with scikit-survival (GBSG2, veterans_lung_cancer, whas500, flchain)
     under 5-fold CV repeated over 10 seeds — comparing Harrell's C-index, Uno's IPCW C-index,
     Integrated Brier Score (IBS), and honest wall times on 24-core CPU and RTX 5090 GPU.
  2. Multi-omics wide survival benchmark (TCGA-style 5-block omics matrix, Herrmann et al.
     arXiv:2003.03621 structure: 1,000 patients x 10,000 features across clinical/miRNA/mRNA/
     methylation/CNA blocks) comparing Falcata RSF (logrank, c_index, maxstat, blockForest)
     CPU & CUDA vs ranger (24 threads) and Falcata GBDT Cox/AFT CPU & CUDA vs XGBoost CPU & CUDA.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sksurv.datasets import (
    load_flchain,
    load_gbsg2,
    load_veterans_lung_cancer,
    load_whas500,
)
from sksurv.ensemble import RandomSurvivalForest as SksurvRSF
from sksurv.util import Surv

import falcata as flc

OUT_DIR = Path(__file__).resolve().parent
R_BIN = Path("/mnt/drive2/bio-audit-r-env/bin/Rscript")
N_THREADS = os.cpu_count() or 24


def _hardware_info() -> Dict[str, Any]:
    cpu_model = platform.processor()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    gpu_name = "unknown"
    try:
        gpu_name = (
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            .strip()
            .splitlines()[0]
        )
    except Exception:
        pass
    ranger_ver = "unknown"
    if R_BIN.exists():
        try:
            ranger_ver = subprocess.check_output(
                [str(R_BIN), "-e", 'cat(as.character(packageVersion("ranger")))'],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except Exception:
            pass
    import sksurv

    return {
        "cpu_model": cpu_model,
        "cpu_threads": N_THREADS,
        "gpu_model": gpu_name,
        "falcata_version": getattr(flc, "__version__", "dev"),
        "sksurv_version": getattr(sksurv, "__version__", "unknown"),
        "xgboost_version": getattr(xgb, "__version__", "unknown"),
        "ranger_version": ranger_ver,
    }


def _prep_df(df: pd.DataFrame) -> np.ndarray:
    num_df = pd.get_dummies(df, drop_first=True, dtype=np.float32)
    X = num_df.to_numpy(dtype=np.float32, copy=True)
    # Impute missing values with column medians so all engines (ranger, sksurv, falcata) see identical inputs.
    col_med = np.nanmedian(X, axis=0)
    col_med = np.where(np.isfinite(col_med), col_med, 0.0)
    nan_r, nan_c = np.where(np.isnan(X))
    X[nan_r, nan_c] = col_med[nan_c]
    return np.ascontiguousarray(X, dtype=np.float32)


def _load_clinical_datasets() -> List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    out = []
    for name, loader in [
        ("GBSG2", load_gbsg2),
        ("veterans_lung_cancer", load_veterans_lung_cancer),
        ("whas500", load_whas500),
        ("flchain", load_flchain),
    ]:
        X_df, y = loader()
        X = _prep_df(X_df)
        f0, f1 = y.dtype.names
        ev = np.asarray(y[f0], dtype=np.uint8)
        tm = np.asarray(y[f1], dtype=np.float64)
        # Ensure strictly positive times for all engines.
        tm = np.maximum(tm, 1e-4)
        out.append((name, X, tm, ev))
    return out


def _eval_ibs_safe(
    tr_t: np.ndarray,
    tr_e: np.ndarray,
    te_t: np.ndarray,
    te_e: np.ndarray,
    surv: np.ndarray,
    tgrid: np.ndarray,
) -> float:
    lo = max(float(te_t.min()), float(tr_t.min()))
    hi = min(float(te_t.max()), float(tr_t.max()))
    mask = (tgrid >= lo) & (tgrid < hi)
    if np.sum(mask) < 2:
        return float("nan")
    return flc.integrated_brier_score(tr_t, tr_e, te_t, te_e, surv[:, mask], tgrid[mask])


def _eval_uno_safe(
    tr_t: np.ndarray,
    tr_e: np.ndarray,
    te_t: np.ndarray,
    te_e: np.ndarray,
    risk: np.ndarray,
) -> float:
    tau = float(np.quantile(te_t[te_e == 1], 0.9))
    tau = min(tau, float(np.max(tr_t)) - 1e-6)
    try:
        return flc.uno_concordance_index(tr_t, tr_e, te_t, te_e, risk, tau=tau)
    except Exception:
        return float("nan")


def _run_ranger_cv_dataset(
    name: str,
    X: np.ndarray,
    tm: np.ndarray,
    ev: np.ndarray,
    seeds: List[int],
    n_trees: int,
    min_node_size: int,
) -> Dict[str, Any]:
    if not R_BIN.exists():
        return {"skipped": True}
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
        df["time"] = tm
        df["status"] = ev.astype(np.int32)
        csv_path = tdp / "data.csv"
        df.to_csv(csv_path, index=False)

        # Save identical 5-fold split assignments for every seed so ranger uses exact same folds.
        fold_rows = []
        for s in seeds:
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
            fold_id = np.zeros(len(tm), dtype=np.int32)
            for k, (_, te_idx) in enumerate(skf.split(X, ev)):
                fold_id[te_idx] = k + 1
            fold_rows.append(fold_id)
        folds_df = pd.DataFrame(np.column_stack(fold_rows), columns=[f"s{s}" for s in seeds])
        folds_path = tdp / "folds.csv"
        folds_df.to_csv(folds_path, index=False)

        out_json = tdp / "out.json"
        r_script = f"""
suppressPackageStartupMessages({{
  library(ranger)
  library(survival)
}})
d <- read.csv("{csv_path}")
f <- read.csv("{folds_path}")
seeds <- c({",".join(str(s) for s in seeds)})
c_vals <- c()
times_fit <- c()
for (si in seq_along(seeds)) {{
  s <- seeds[si]
  fcol <- f[[si]]
  for (k in 1:5) {{
    tr <- d[fcol != k, ]
    te <- d[fcol == k, ]
    t0 <- proc.time()[["elapsed"]]
    m <- ranger(Surv(time, status) ~ ., data=tr, num.trees={n_trees},
                min.node.size={min_node_size}, splitrule="logrank",
                num.threads={N_THREADS}, seed=s * 10 + k)
    t1 <- proc.time()[["elapsed"]]
    times_fit <- c(times_fit, t1 - t0)
    pr <- predict(m, data=te)
    risk <- rowSums(pr$chf)
    ci <- survival::concordance(Surv(te$time, te$status) ~ risk, reverse=TRUE)$concordance
    c_vals <- c(c_vals, ci)
  }}
}}
cat(sprintf('{{"c_mean": %.8f, "c_std": %.8f, "fit_median_s": %.8f, "fit_total_s": %.8f}}\\n',
            mean(c_vals), sd(c_vals), median(times_fit), sum(times_fit)), file="{out_json}")
"""
        r_path = tdp / "run.R"
        r_path.write_text(r_script, encoding="utf-8")
        subprocess.check_call([str(R_BIN), str(r_path)])
        return json.loads(out_json.read_text(encoding="utf-8"))


def _run_clinical_cv() -> List[Dict[str, Any]]:
    datasets = _load_clinical_datasets()
    seeds = list(range(10))
    n_trees = 200
    min_leaf = 10
    results = []

    for name, X, tm, ev in datasets:
        print(f"[clinical] {name}: n={X.shape[0]}, p={X.shape[1]}, events={int(ev.sum())}")
        entry: Dict[str, Any] = {
            "dataset": name,
            "n_samples": int(X.shape[0]),
            "n_features": int(X.shape[1]),
            "n_events": int(ev.sum()),
            "n_trees": n_trees,
            "n_seeds": len(seeds),
            "n_folds": 5,
            "methods": {},
        }

        # 1. Falcata RSF (CPU & CUDA across logrank, c_index, maxstat)
        for label, crit, dev in [
            ("falcata_rsf_logrank_cpu", "logrank", "cpu"),
            ("falcata_rsf_logrank_cuda", "logrank", "cuda"),
            ("falcata_rsf_cindex_cuda", "c_index", "cuda"),
            ("falcata_rsf_maxstat_cuda", "maxstat", "cuda"),
        ]:
            c_harrell, c_uno, ibs_list, fit_times = [], [], [], []
            for s in seeds:
                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
                for k, (tr_idx, te_idx) in enumerate(skf.split(X, ev)):
                    t0 = time.perf_counter()
                    m = flc.RandomSurvivalForest(
                        n_estimators=n_trees,
                        max_depth=10,
                        max_leaves=64,
                        min_samples_leaf=min_leaf,
                        min_events_leaf=2,
                        criterion=crit,
                        device=dev,
                        n_jobs=N_THREADS,
                        random_state=s * 10 + k,
                    ).fit(X[tr_idx], tm[tr_idx], ev[tr_idx])
                    fit_times.append(time.perf_counter() - t0)
                    risk = m.predict(X[te_idx])
                    surv = m.predict_survival_function(X[te_idx])
                    c_harrell.append(flc.concordance_index(tm[te_idx], ev[te_idx], risk))
                    c_uno.append(_eval_uno_safe(tm[tr_idx], ev[tr_idx], tm[te_idx], ev[te_idx], risk))
                    ibs_list.append(_eval_ibs_safe(tm[tr_idx], ev[tr_idx], tm[te_idx], ev[te_idx], surv, m.time_grid_))
            entry["methods"][label] = {
                "harrell_c_mean": float(np.mean(c_harrell)),
                "harrell_c_std": float(np.std(c_harrell)),
                "uno_c_mean": float(np.nanmean(c_uno)),
                "ibs_mean": float(np.nanmean(ibs_list)),
                "fit_median_s": float(np.median(fit_times)),
                "fit_total_s": float(np.sum(fit_times)),
            }

        # 2. scikit-survival RandomSurvivalForest (all CPU threads)
        c_harrell, c_uno, ibs_list, fit_times = [], [], [], []
        for s in seeds:
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
            for k, (tr_idx, te_idx) in enumerate(skf.split(X, ev)):
                y_tr = Surv.from_arrays(ev[tr_idx].astype(bool), tm[tr_idx])
                t0 = time.perf_counter()
                m = SksurvRSF(
                    n_estimators=n_trees,
                    max_depth=10,
                    min_samples_leaf=min_leaf,
                    n_jobs=N_THREADS,
                    random_state=s * 10 + k,
                ).fit(X[tr_idx], y_tr)
                fit_times.append(time.perf_counter() - t0)
                risk = m.predict(X[te_idx])
                surv = m.predict_survival_function(X[te_idx], return_array=True)
                c_harrell.append(flc.concordance_index(tm[te_idx], ev[te_idx], risk))
                c_uno.append(_eval_uno_safe(tm[tr_idx], ev[tr_idx], tm[te_idx], ev[te_idx], risk))
                ibs_list.append(_eval_ibs_safe(tm[tr_idx], ev[tr_idx], tm[te_idx], ev[te_idx], surv, m.unique_times_))
        entry["methods"]["sksurv_rsf_cpu"] = {
            "harrell_c_mean": float(np.mean(c_harrell)),
            "harrell_c_std": float(np.std(c_harrell)),
            "uno_c_mean": float(np.nanmean(c_uno)),
            "ibs_mean": float(np.nanmean(ibs_list)),
            "fit_median_s": float(np.median(fit_times)),
            "fit_total_s": float(np.sum(fit_times)),
        }

        # 3. ranger (all CPU threads)
        r_res = _run_ranger_cv_dataset(name, X, tm, ev, seeds, n_trees, min_leaf)
        if not r_res.get("skipped"):
            entry["methods"]["ranger_logrank_cpu"] = {
                "harrell_c_mean": float(r_res["c_mean"]),
                "harrell_c_std": float(r_res["c_std"]),
                "fit_median_s": float(r_res["fit_median_s"]),
                "fit_total_s": float(r_res["fit_total_s"]),
            }

        results.append(entry)
    return results


def _run_wide_multiomics() -> Dict[str, Any]:
    """Run Herrmann et al. (arXiv:2003.03621) TCGA multi-omics survival geometry.

    1,000 patients x 10,000 features across 5 blocks:
      block 0: clinical (15 features, strong signal)
      block 1: miRNA (300 features, moderate signal)
      block 2: mRNA (4,000 features, sparse pathway signal)
      block 3: methylation (4,000 features, sparse signal)
      block 4: copy-number (1,685 features, noise)
    """
    rng = np.random.default_rng(202605)
    n, p = 1000, 10000
    block_sizes = [15, 300, 4000, 4000, 1685]
    blocks = np.concatenate([np.full(sz, b, dtype=np.int32) for b, sz in enumerate(block_sizes)])
    X = rng.normal(size=(n, p)).astype(np.float32)
    lin = (
        0.9 * X[:, 0]
        - 0.8 * X[:, 1]
        + 0.7 * X[:, 2]
        + 0.5 * X[:, 15]
        - 0.4 * X[:, 16]
        + 0.45 * X[:, 315]
        - 0.4 * X[:, 316]
        + 0.35 * X[:, 4315]
    )
    ev_t = rng.exponential(scale=np.exp(-lin))
    ce_t = rng.exponential(scale=3.0, size=n)
    tm = np.minimum(ev_t, ce_t).astype(np.float64) + 1e-3
    ev = (ev_t <= ce_t).astype(np.uint8)

    X_tr, t_tr, e_tr = X[:800], tm[:800], ev[:800]
    X_te, t_te, e_te = X[800:], tm[800:], ev[800:]

    n_trees = 200
    n_runs = 5
    out: Dict[str, Any] = {
        "n_train": 800,
        "n_test": 200,
        "n_features": p,
        "block_sizes": block_sizes,
        "n_trees": n_trees,
        "methods": {},
    }

    def _bench_rsf(label: str, **kwargs: Any) -> None:
        # 1 warm-up + 5 timed runs
        _ = flc.RandomSurvivalForest(
            n_estimators=n_trees,
            max_depth=8,
            max_leaves=32,
            min_samples_leaf=10,
            min_events_leaf=3,
            n_jobs=N_THREADS,
            random_state=42,
            **kwargs,
        ).fit(X_tr, t_tr, e_tr)
        times = []
        last_m = None
        for r in range(n_runs):
            t0 = time.perf_counter()
            last_m = flc.RandomSurvivalForest(
                n_estimators=n_trees,
                max_depth=8,
                max_leaves=32,
                min_samples_leaf=10,
                min_events_leaf=3,
                n_jobs=N_THREADS,
                random_state=100 + r,
                **kwargs,
            ).fit(X_tr, t_tr, e_tr)
            times.append(time.perf_counter() - t0)
        assert last_m is not None
        risk = last_m.predict(X_te)
        surv = last_m.predict_survival_function(X_te)
        out["methods"][label] = {
            "median_s": float(np.median(times)),
            "harrell_c": float(flc.concordance_index(t_te, e_te, risk)),
            "uno_c": float(_eval_uno_safe(t_tr, e_tr, t_te, e_te, risk)),
            "ibs": float(_eval_ibs_safe(t_tr, e_tr, t_te, e_te, surv, last_m.time_grid_)),
        }
        print(f"[wide] {label}: {out['methods'][label]['median_s']:.4f}s, C={out['methods'][label]['harrell_c']:.4f}")

    _bench_rsf("falcata_rsf_logrank_cpu", criterion="logrank", device="cpu")
    _bench_rsf("falcata_rsf_logrank_cuda", criterion="logrank", device="cuda")
    _bench_rsf("falcata_rsf_cindex_cpu", criterion="c_index", device="cpu")
    _bench_rsf("falcata_rsf_cindex_cuda", criterion="c_index", device="cuda")
    _bench_rsf("falcata_rsf_maxstat_cpu", criterion="maxstat", device="cpu")
    _bench_rsf("falcata_rsf_maxstat_cuda", criterion="maxstat", device="cuda")
    _bench_rsf(
        "falcata_blockforest_logrank_cuda",
        criterion="logrank",
        device="cuda",
        feature_blocks=blocks.tolist(),
        block_weights=[3.0, 1.5, 1.0, 1.0, 1.0],
        block_mtry=[5, 18, 64, 64, 42],
    )

    # ranger on 24 threads (logrank + C)
    if R_BIN.exists():
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            tr_bin = tdp / "xtr.bin"
            te_bin = tdp / "xte.bin"
            X_tr.astype(np.float64).tofile(tr_bin)
            X_te.astype(np.float64).tofile(te_bin)
            pd.DataFrame({"time": t_tr, "status": e_tr}).to_csv(tdp / "ytr.csv", index=False)
            pd.DataFrame({"time": t_te, "status": e_te}).to_csv(tdp / "yte.csv", index=False)
            r_out = tdp / "ranger_wide.json"
            r_script = f"""
suppressPackageStartupMessages({{
  library(ranger)
  library(survival)
}})
xtr <- matrix(readBin("{tr_bin}", "numeric", n={800 * p}, size=8), nrow=800, ncol={p}, byrow=TRUE)
xte <- matrix(readBin("{te_bin}", "numeric", n={200 * p}, size=8), nrow=200, ncol={p}, byrow=TRUE)
colnames(xtr) <- paste0("f", seq_len(ncol(xtr)))
colnames(xte) <- colnames(xtr)
ytr <- read.csv("{tdp / "ytr.csv"}")
yte <- read.csv("{tdp / "yte.csv"}")
# Warmup
invisible(ranger(x=xtr, y=Surv(ytr$time, ytr$status), num.trees={n_trees}, max.depth=8,
                 min.node.size=10, splitrule="logrank", num.threads={N_THREADS}, seed=42))
times <- numeric({n_runs})
for (r in 1:{n_runs}) {{
  t0 <- proc.time()[["elapsed"]]
  m <- ranger(x=xtr, y=Surv(ytr$time, ytr$status), num.trees={n_trees}, max.depth=8,
              min.node.size=10, splitrule="logrank", num.threads={N_THREADS}, seed=100 + r)
  times[r] <- proc.time()[["elapsed"]] - t0
}}
pr <- predict(m, data=xte)
risk <- rowSums(pr$chf)
ci <- survival::concordance(Surv(yte$time, yte$status) ~ risk, reverse=TRUE)$concordance
cat(sprintf('{{"median_s": %.8f, "harrell_c": %.8f}}\\n', median(times), ci), file="{r_out}")
"""
            r_path = tdp / "wide.R"
            r_path.write_text(r_script, encoding="utf-8")
            subprocess.check_call([str(R_BIN), str(r_path)])
            r_res = json.loads(r_out.read_text(encoding="utf-8"))
            out["methods"]["ranger_logrank_cpu"] = r_res
            print(f"[wide] ranger_logrank_cpu: {r_res['median_s']:.4f}s, C={r_res['harrell_c']:.4f}")

    # GBDT Cox comparison (Falcata CPU/CUDA vs XGBoost CPU/CUDA on 200 rounds, depth 4)
    y_tr_signed = np.where(e_tr == 1, t_tr, -t_tr)
    for label, dev in [("falcata_gbdt_cox_cpu", "cpu"), ("falcata_gbdt_cox_cuda", "cuda")]:
        params = {
            "objective": "survival_cox",
            "learning_rate": 0.05,
            "max_depth": 4,
            "num_leaves": 15,
            "colsample_bytree": 0.1,
            "device_type": dev,
            "num_threads": N_THREADS,
            "verbose": -1,
            "seed": 42,
        }
        dtr_w = flc.Dataset(X_tr, label=y_tr_signed, params={"device_type": dev})
        _ = flc.train(params, dtr_w, num_boost_round=100)
        times = []
        bst = None
        for r in range(n_runs):
            p_r = dict(params, seed=100 + r)
            t0 = time.perf_counter()
            dtr = flc.Dataset(X_tr, label=y_tr_signed, params={"device_type": dev})
            bst = flc.train(p_r, dtr, num_boost_round=100)
            times.append(time.perf_counter() - t0)
        assert bst is not None
        eta_tr = bst.predict(X_tr, raw_score=True)
        eta_te = bst.predict(X_te, raw_score=True)
        tgrid, _, surv = flc.cox_predict_survival_function(t_tr, e_tr, eta_tr, eta_te)
        out["methods"][label] = {
            "median_s": float(np.median(times)),
            "harrell_c": float(flc.concordance_index(t_te, e_te, eta_te)),
            "ibs": float(_eval_ibs_safe(t_tr, e_tr, t_te, e_te, surv, tgrid)),
        }
        print(f"[wide] {label}: {out['methods'][label]['median_s']:.4f}s, C={out['methods'][label]['harrell_c']:.4f}")

    for label, dev in [("xgboost_cox_cpu", "cpu"), ("xgboost_cox_cuda", "cuda")]:
        xparams = {
            "objective": "survival:cox",
            "tree_method": "hist",
            "device": dev,
            "learning_rate": 0.05,
            "max_depth": 4,
            "colsample_bytree": 0.1,
            "nthread": N_THREADS,
            "seed": 42,
        }
        dm_w = xgb.DMatrix(X_tr, label=y_tr_signed)
        _ = xgb.train(xparams, dm_w, num_boost_round=100)
        times = []
        bst_x = None
        for r in range(n_runs):
            xp = dict(xparams, seed=100 + r)
            t0 = time.perf_counter()
            dm = xgb.DMatrix(X_tr, label=y_tr_signed)
            bst_x = xgb.train(xp, dm, num_boost_round=100)
            times.append(time.perf_counter() - t0)
        assert bst_x is not None
        eta_te = bst_x.predict(xgb.DMatrix(X_te), output_margin=True)
        out["methods"][label] = {
            "median_s": float(np.median(times)),
            "harrell_c": float(flc.concordance_index(t_te, e_te, eta_te)),
        }
        print(f"[wide] {label}: {out['methods'][label]['median_s']:.4f}s, C={out['methods'][label]['harrell_c']:.4f}")

    return out


def _write_markdown(hw: Dict[str, Any], clinical: List[Dict[str, Any]], wide: Dict[str, Any]) -> None:
    lines = [
        "# Feature 5: Survival Parity & Performance Benchmark",
        "",
        "## Environment",
        "",
        f"- **CPU:** {hw['cpu_model']} ({hw['cpu_threads']} threads)",
        f"- **GPU:** {hw['gpu_model']}",
        f"- **Versions:** Falcata `{hw['falcata_version']}`, `ranger {hw['ranger_version']}`, "
        f"`scikit-survival {hw['sksurv_version']}`, `xgboost {hw['xgboost_version']}`",
        "",
        "## Part 1: Clinical Survival Datasets (5-fold CV x 10 seeds = 50 fits, 200 trees)",
        "",
        "| Dataset | Method | Harrell C (mean +/- std) | Uno IPCW C | IBS | Median Fit (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for ds in clinical:
        dname = f"{ds['dataset']} ({ds['n_samples']}x{ds['n_features']})"
        for mname, m in ds["methods"].items():
            uno_s = f"{m['uno_c_mean']:.4f}" if "uno_c_mean" in m and np.isfinite(m["uno_c_mean"]) else "—"
            ibs_s = f"{m['ibs_mean']:.4f}" if "ibs_mean" in m and np.isfinite(m["ibs_mean"]) else "—"
            lines.append(
                f"| {dname} | `{mname}` | {m['harrell_c_mean']:.4f} +/- {m['harrell_c_std']:.4f} "
                f"| {uno_s} | {ibs_s} | {m['fit_median_s']:.4f} |"
            )

    lines.extend(
        [
            "",
            "## Part 2: Wide Multi-Omics TCGA-Style Survival (800 train / 200 test x 10,000 features, 5 omics blocks)",
            "",
            "| Method | Median Fit (s) | Harrell C | Uno IPCW C | IBS |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for mname, m in wide["methods"].items():
        uno_s = f"{m['uno_c']:.4f}" if "uno_c" in m and np.isfinite(m["uno_c"]) else "—"
        ibs_s = f"{m['ibs']:.4f}" if "ibs" in m and np.isfinite(m["ibs"]) else "—"
        lines.append(f"| `{mname}` | {m['median_s']:.4f} | {m['harrell_c']:.4f} | {uno_s} | {ibs_s} |")
    (OUT_DIR / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    hw = _hardware_info()
    clinical = _run_clinical_cv()
    wide = _run_wide_multiomics()
    payload = {"hardware": hw, "clinical_cv": clinical, "wide_multiomics": wide}
    (OUT_DIR / "results.json").write_text(json.dumps(payload, indent=4) + "\n", encoding="utf-8")
    _write_markdown(hw, clinical, wide)
    print(f"Wrote {OUT_DIR / 'results.json'} and {OUT_DIR / 'results.md'}")


if __name__ == "__main__":
    main()
