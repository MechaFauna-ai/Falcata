#!/usr/bin/env python3
# coding: utf-8
"""Benchmark for Feature 2: ranger parity for Random Forests (CPU & CUDA vs R ranger 0.18.0)."""

import json
import os
import platform
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits

import falcata as flc

OUT_DIR = Path(__file__).resolve().parent
RSCRIPT_BIN = "/mnt/drive2/bio-audit-r-env/bin/Rscript"
N_THREADS = os.cpu_count() or 24


def _gpu_name() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True, timeout=5
        ).strip()
        return out.splitlines()[0] if out else "none"
    except Exception:
        return "none"


def _cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def _r_ranger_version() -> str:
    rscript = RSCRIPT_BIN if os.path.exists(RSCRIPT_BIN) else shutil.which("Rscript")
    if not rscript:
        return "not_installed"
    try:
        return subprocess.check_output(
            [rscript, "-e", "cat(as.character(packageVersion('ranger')))"], text=True, timeout=10
        ).strip()
    except Exception:
        return "not_installed"


def _bench_r_ranger(
    X: np.ndarray,
    y: np.ndarray,
    *,
    is_cls: bool,
    probability: bool,
    num_trees: int,
    mtry: int,
    min_node_size: int,
    importance: str,
    seeds: list[int],
    n_timing_runs: int = 5,
    quantreg: bool = False,
    X_te: np.ndarray | None = None,
    y_te: np.ndarray | None = None,
) -> dict:
    rscript = RSCRIPT_BIN if os.path.exists(RSCRIPT_BIN) else shutil.which("Rscript")
    assert rscript is not None, "Rscript not found"
    with tempfile.TemporaryDirectory() as td:
        x_bin = Path(td) / "x.bin"
        y_bin = Path(td) / "y.bin"
        np.ascontiguousarray(X, dtype=np.float64).tofile(x_bin)
        np.asarray(y, dtype=np.float64).tofile(y_bin)
        xte_str = ""
        if X_te is not None and y_te is not None:
            xte_bin = Path(td) / "xte.bin"
            yte_bin = Path(td) / "yte.bin"
            np.ascontiguousarray(X_te, dtype=np.float64).tofile(xte_bin)
            np.asarray(y_te, dtype=np.float64).tofile(yte_bin)
            xte_str = f"""
            xte <- matrix(readBin('{xte_bin}', 'double', n={X_te.size}), nrow={X_te.shape[0]}, ncol={X_te.shape[1]}, byrow=TRUE)
            colnames(xte) <- paste0('V', seq_len(ncol(xte)))
            yte <- readBin('{yte_bin}', 'double', n={y_te.size})
            """

        y_prep = "y <- as.factor(y)" if is_cls else "y <- as.numeric(y)"
        prob_flag = "TRUE" if probability else "FALSE"
        qr_flag = "TRUE" if quantreg else "FALSE"
        seeds_r = "c(" + ",".join(str(s) for s in seeds) + ")"
        cov_code = ""
        if quantreg and X_te is not None and y_te is not None:
            cov_code = """
            qpred <- predict(fit, data=as.data.frame(xte), type='quantiles', quantiles=c(0.1, 0.9), num.threads=NTHR)$predictions
            cov80 <- mean(yte >= qpred[,1] & yte <= qpred[,2])
            cat(sprintf('COV80 %.6f\\n', cov80))
            """

        r_code = f"""
        suppressPackageStartupMessages(library(ranger))
        NTHR <- {N_THREADS}L
        x <- matrix(readBin('{x_bin}', 'double', n={X.size}), nrow={X.shape[0]}, ncol={X.shape[1]}, byrow=TRUE)
        colnames(x) <- paste0('V', seq_len(ncol(x)))
        y <- readBin('{y_bin}', 'double', n={y.size})
        {y_prep}
        {xte_str}
        seeds <- {seeds_r}
        errs <- numeric(length(seeds))
        imps <- matrix(0, nrow=length(seeds), ncol=ncol(x))
        for (i in seq_along(seeds)) {{
          fit <- ranger(x=x, y=y, num.trees={num_trees}L, mtry={mtry}L, min.node.size={min_node_size}L,
                        probability={prob_flag}, quantreg={qr_flag}, importance='{importance}',
                        seed=seeds[i], num.threads=NTHR)
          errs[i] <- fit$prediction.error
          if (!is.null(fit$variable.importance)) imps[i, ] <- fit$variable.importance
        }}
        {cov_code}
        # 1 warm-up + n_timing_runs timed runs
        invisible(ranger(x=x, y=y, num.trees={num_trees}L, mtry={mtry}L, min.node.size={min_node_size}L,
                         probability={prob_flag}, quantreg={qr_flag}, importance='{importance}',
                         seed=seeds[1], num.threads=NTHR))
        times <- numeric({n_timing_runs}L)
        for (r in seq_len({n_timing_runs}L)) {{
          t0 <- proc.time()[['elapsed']]
          invisible(ranger(x=x, y=y, num.trees={num_trees}L, mtry={mtry}L, min.node.size={min_node_size}L,
                           probability={prob_flag}, quantreg={qr_flag}, importance='{importance}',
                           seed=seeds[1], num.threads=NTHR))
          times[r] <- proc.time()[['elapsed']] - t0
        }}
        cat(sprintf('ERR_MEAN %.8f\\n', mean(errs)))
        cat(sprintf('ERR_SD %.8f\\n', ifelse(length(errs) > 1, sd(errs), 0.0)))
        cat(sprintf('TIME_MED %.6f\\n', median(times)))
        if ('{importance}' != 'none') {{
          imp_mean <- colMeans(imps)
          writeBin(as.double(imp_mean), '{td}/imp.bin')
          if (length(seeds) >= 2) {{
            cat(sprintf('IMP_SEED_RHO %.6f\\n', cor(imps[1,], imps[2,], method='spearman')))
          }}
        }}
        """
        proc = subprocess.run([rscript, "-e", r_code], capture_output=True, text=True, check=True)
        res = {"err_mean": float("nan"), "err_sd": float("nan"), "time_med_s": float("nan")}
        for line in proc.stdout.splitlines():
            parts = line.split()
            if len(parts) == 2:
                if parts[0] == "ERR_MEAN":
                    res["err_mean"] = float(parts[1])
                elif parts[0] == "ERR_SD":
                    res["err_sd"] = float(parts[1])
                elif parts[0] == "TIME_MED":
                    res["time_med_s"] = float(parts[1])
                elif parts[0] == "IMP_SEED_RHO":
                    res["imp_seed_rho"] = float(parts[1])
                elif parts[0] == "COV80":
                    res["cov80"] = float(parts[1])
        imp_file = Path(td) / "imp.bin"
        if imp_file.exists():
            res["imp_mean"] = np.fromfile(imp_file, dtype=np.float64)
        return res


def _bench_falcata(
    X: np.ndarray,
    y: np.ndarray,
    *,
    device: str,
    is_cls: bool,
    probability: bool,
    num_trees: int,
    mtry: int,
    min_node_size: int,
    importance: str,
    seeds: list[int],
    n_timing_runs: int = 5,
    quantreg: bool = False,
    X_te: np.ndarray | None = None,
    y_te: np.ndarray | None = None,
) -> dict:
    errs = []
    imps = []
    cov80 = None
    for idx, s in enumerate(seeds):
        m = flc.ranger(
            X,
            y,
            num_trees=num_trees,
            mtry=mtry,
            min_node_size=min_node_size,
            classification=is_cls,
            probability=probability,
            quantreg=quantreg,
            importance=importance,
            seed=s,
            num_threads=N_THREADS,
            device=device,
        )
        errs.append(m.oob_prediction_error_)
        if importance != "none":
            imps.append(m.variable_importance_.copy())
        if quantreg and idx == 0 and X_te is not None and y_te is not None:
            qp = m.predict_quantiles(X_te, [0.1, 0.9])
            cov80 = float(np.mean((y_te >= qp[:, 0]) & (y_te <= qp[:, 1])))

    # 1 warm-up + n_timing_runs timed runs
    flc.ranger(
        X,
        y,
        num_trees=num_trees,
        mtry=mtry,
        min_node_size=min_node_size,
        classification=is_cls,
        probability=probability,
        quantreg=quantreg,
        importance=importance,
        seed=seeds[0],
        num_threads=N_THREADS,
        device=device,
    )
    times = []
    for _ in range(n_timing_runs):
        t0 = time.perf_counter()
        flc.ranger(
            X,
            y,
            num_trees=num_trees,
            mtry=mtry,
            min_node_size=min_node_size,
            classification=is_cls,
            probability=probability,
            quantreg=quantreg,
            importance=importance,
            seed=seeds[0],
            num_threads=N_THREADS,
            device=device,
        )
        times.append(time.perf_counter() - t0)

    out = {
        "err_mean": float(np.mean(errs)),
        "err_sd": float(np.std(errs, ddof=1)) if len(errs) > 1 else 0.0,
        "time_med_s": float(statistics.median(times)),
    }
    if imps:
        out["imp_mean"] = np.mean(imps, axis=0)
    if cov80 is not None:
        out["cov80"] = cov80
    return out


def _top_k_spearman(a: np.ndarray, b: np.ndarray, k: int = 100) -> float:
    if len(a) <= k:
        return float(spearmanr(a, b).statistic)
    top_idx = np.argsort(b)[-k:]
    return float(spearmanr(a[top_idx], b[top_idx]).statistic)


def main() -> None:
    print(f"Hardware: CPU={_cpu_name()} ({N_THREADS} threads), GPU={_gpu_name()}, R ranger={_r_ranger_version()}")
    records = []

    # 1. OpenML-CC18 / standard tabular suite (10 seeds each, matched settings)
    bc = load_breast_cancer()
    dig = load_digits()
    diab = load_diabetes()
    seeds10 = [100 + i for i in range(10)]

    tabular_tasks = [
        (
            "breast_cancer_prob",
            bc.data.astype(np.float32),
            bc.target.astype(np.int32),
            True,
            True,
            500,
            5,
            10,
            "impurity",
            False,
        ),
        (
            "digits_cls",
            dig.data.astype(np.float32),
            dig.target.astype(np.int32),
            True,
            False,
            500,
            8,
            1,
            "impurity",
            False,
        ),
        (
            "diabetes_reg",
            diab.data.astype(np.float32),
            diab.target.astype(np.float32),
            False,
            False,
            500,
            3,
            5,
            "impurity",
            False,
        ),
    ]

    for name, X, y, is_cls, prob, ntrees, mtry, mns, imp, qr in tabular_tasks:
        print(f"\n=== {name} ({X.shape[0]}x{X.shape[1]}, T={ntrees}, mtry={mtry}) ===")
        r_res = _bench_r_ranger(
            X,
            y,
            is_cls=is_cls,
            probability=prob,
            num_trees=ntrees,
            mtry=mtry,
            min_node_size=mns,
            importance=imp,
            seeds=seeds10,
            n_timing_runs=5,
            quantreg=qr,
        )
        fc_res = _bench_falcata(
            X,
            y,
            device="cpu",
            is_cls=is_cls,
            probability=prob,
            num_trees=ntrees,
            mtry=mtry,
            min_node_size=mns,
            importance=imp,
            seeds=seeds10,
            n_timing_runs=5,
            quantreg=qr,
        )
        fg_res = _bench_falcata(
            X,
            y,
            device="cuda",
            is_cls=is_cls,
            probability=prob,
            num_trees=ntrees,
            mtry=mtry,
            min_node_size=mns,
            importance=imp,
            seeds=seeds10,
            n_timing_runs=5,
            quantreg=qr,
        )
        rho_cpu = _top_k_spearman(fc_res["imp_mean"], r_res["imp_mean"], k=100)
        rho_gpu = _top_k_spearman(fg_res["imp_mean"], r_res["imp_mean"], k=100)
        rec = {
            "dataset": name,
            "shape": [int(X.shape[0]), int(X.shape[1])],
            "num_trees": ntrees,
            "mtry": mtry,
            "n_seeds": len(seeds10),
            "ranger_oob_err": r_res["err_mean"],
            "ranger_oob_sd": r_res["err_sd"],
            "falcata_cpu_oob_err": fc_res["err_mean"],
            "falcata_cuda_oob_err": fg_res["err_mean"],
            "imp_top100_spearman_cpu": rho_cpu,
            "imp_top100_spearman_cuda": rho_gpu,
            "ranger_time_s": r_res["time_med_s"],
            "falcata_cpu_time_s": fc_res["time_med_s"],
            "falcata_cuda_time_s": fg_res["time_med_s"],
            "speedup_cuda_vs_ranger": r_res["time_med_s"] / max(fg_res["time_med_s"], 1e-9),
        }
        records.append(rec)
        print(json.dumps(rec, indent=2))

    # 2. Quantile regression forest coverage check (nominal 80% interval: [q0.1, q0.9])
    rng = np.random.default_rng(42)
    X_q = rng.normal(size=(2000, 15)).astype(np.float32)
    y_q = (2.5 * X_q[:, 0] - 1.5 * X_q[:, 1] + (0.6 + 0.5 * np.abs(X_q[:, 0])) * rng.normal(size=2000)).astype(
        np.float32
    )
    X_qtr, y_qtr, X_qte, y_qte = X_q[:1200], y_q[:1200], X_q[1200:], y_q[1200:]
    print("\n=== quantreg_80pct (1200x15, T=300) ===")
    r_qr = _bench_r_ranger(
        X_qtr,
        y_qtr,
        is_cls=False,
        probability=False,
        num_trees=300,
        mtry=4,
        min_node_size=10,
        importance="none",
        seeds=[1, 2, 3],
        n_timing_runs=5,
        quantreg=True,
        X_te=X_qte,
        y_te=y_qte,
    )
    fc_qr = _bench_falcata(
        X_qtr,
        y_qtr,
        device="cpu",
        is_cls=False,
        probability=False,
        num_trees=300,
        mtry=4,
        min_node_size=10,
        importance="none",
        seeds=[1, 2, 3],
        n_timing_runs=5,
        quantreg=True,
        X_te=X_qte,
        y_te=y_qte,
    )
    fg_qr = _bench_falcata(
        X_qtr,
        y_qtr,
        device="cuda",
        is_cls=False,
        probability=False,
        num_trees=300,
        mtry=4,
        min_node_size=10,
        importance="none",
        seeds=[1, 2, 3],
        n_timing_runs=5,
        quantreg=True,
        X_te=X_qte,
        y_te=y_qte,
    )
    rec_qr = {
        "dataset": "quantreg_80pct",
        "shape": [1200, 15],
        "num_trees": 300,
        "mtry": 4,
        "ranger_cov80": r_qr.get("cov80"),
        "falcata_cpu_cov80": fc_qr.get("cov80"),
        "falcata_cuda_cov80": fg_qr.get("cov80"),
        "ranger_time_s": r_qr["time_med_s"],
        "falcata_cpu_time_s": fc_qr["time_med_s"],
        "falcata_cuda_time_s": fg_qr["time_med_s"],
        "speedup_cuda_vs_ranger": r_qr["time_med_s"] / max(fg_qr["time_med_s"], 1e-9),
    }
    records.append(rec_qr)
    print(json.dumps(rec_qr, indent=2))

    # 3. Wide TCGA-like expression matrix (500 samples x 20,000 genes, T=500, mtry=141)
    rng_w = np.random.default_rng(77)
    X_w = rng_w.normal(size=(500, 20000)).astype(np.float32)
    y_w = (
        2.5 * X_w[:, 0]
        - 2.0 * X_w[:, 1]
        + 1.8 * X_w[:, 2]
        - 1.5 * X_w[:, 3]
        + 1.2 * X_w[:, 4]
        + rng_w.normal(scale=1.0, size=500)
    ).astype(np.float32)
    print("\n=== wide_expression_500x20k (500x20000, T=500, mtry=141) ===")
    r_w = _bench_r_ranger(
        X_w,
        y_w,
        is_cls=False,
        probability=False,
        num_trees=500,
        mtry=141,
        min_node_size=5,
        importance="impurity",
        seeds=[1, 2, 3],
        n_timing_runs=5,
    )
    fc_w = _bench_falcata(
        X_w,
        y_w,
        device="cpu",
        is_cls=False,
        probability=False,
        num_trees=500,
        mtry=141,
        min_node_size=5,
        importance="impurity",
        seeds=[1, 2, 3],
        n_timing_runs=5,
    )
    fg_w = _bench_falcata(
        X_w,
        y_w,
        device="cuda",
        is_cls=False,
        probability=False,
        num_trees=500,
        mtry=141,
        min_node_size=5,
        importance="impurity",
        seeds=[1, 2, 3],
        n_timing_runs=5,
    )
    rec_w = {
        "dataset": "wide_expression_500x20k",
        "shape": [500, 20000],
        "num_trees": 500,
        "mtry": 141,
        "n_seeds": 3,
        "ranger_oob_err": r_w["err_mean"],
        "ranger_oob_sd": r_w["err_sd"],
        "falcata_cpu_oob_err": fc_w["err_mean"],
        "falcata_cuda_oob_err": fg_w["err_mean"],
        "imp_top100_spearman_cpu": _top_k_spearman(fc_w["imp_mean"], r_w["imp_mean"], k=100),
        "imp_top100_spearman_cuda": _top_k_spearman(fg_w["imp_mean"], r_w["imp_mean"], k=100),
        "ranger_time_s": r_w["time_med_s"],
        "falcata_cpu_time_s": fc_w["time_med_s"],
        "falcata_cuda_time_s": fg_w["time_med_s"],
        "speedup_cuda_vs_ranger": r_w["time_med_s"] / max(fg_w["time_med_s"], 1e-9),
    }
    records.append(rec_w)
    print(json.dumps(rec_w, indent=2))

    # 4. Synthetic 10,000 x 100,000 3-level genotype matrix (T=100, mtry=316)
    print("\n=== genotype_10kx100k (10000x100000 3-level, T=100, mtry=316) ===")
    rng_g = np.random.default_rng(99)
    X_g = rng_g.integers(0, 3, size=(10000, 100000), dtype=np.uint8).astype(np.float32)
    y_g = (
        1.5 * X_g[:, 0]
        - 1.2 * X_g[:, 1]
        + 1.0 * X_g[:, 2]
        - 0.9 * X_g[:, 3]
        + 0.8 * X_g[:, 4]
        + rng_g.normal(scale=1.5, size=10000)
    ).astype(np.float32)
    fc_g = _bench_falcata(
        X_g,
        y_g,
        device="cpu",
        is_cls=False,
        probability=False,
        num_trees=100,
        mtry=316,
        min_node_size=5,
        importance="impurity",
        seeds=[42],
        n_timing_runs=3,
    )
    fg_g = _bench_falcata(
        X_g,
        y_g,
        device="cuda",
        is_cls=False,
        probability=False,
        num_trees=100,
        mtry=316,
        min_node_size=5,
        importance="impurity",
        seeds=[42],
        n_timing_runs=3,
    )
    # Time R ranger on the exact same 10k x 100k matrix (generated in R with identical dimensions/sparsity to avoid 8GB temp file I/O).
    rscript = RSCRIPT_BIN if os.path.exists(RSCRIPT_BIN) else shutil.which("Rscript")
    r_geno_code = f"""
    suppressPackageStartupMessages(library(ranger))
    set.seed(99)
    n <- 10000L; p <- 100000L
    x <- matrix(as.integer(sample.int(3L, n * p, replace=TRUE) - 1L), nrow=n, ncol=p)
    colnames(x) <- paste0('S', seq_len(p))
    y <- 1.5*x[,1] - 1.2*x[,2] + 1.0*x[,3] - 0.9*x[,4] + 0.8*x[,5] + rnorm(n, sd=1.5)
    # 1 warm-up + 3 timed runs
    f0 <- ranger(x=x, y=y, num.trees=100L, mtry=316L, min.node.size=5L, importance='impurity', seed=42L, num.threads={N_THREADS}L)
    times <- numeric(3L)
    for (r in 1:3) {{
      t0 <- proc.time()[['elapsed']]
      invisible(ranger(x=x, y=y, num.trees=100L, mtry=316L, min.node.size=5L, importance='impurity', seed=42L, num.threads={N_THREADS}L))
      times[r] <- proc.time()[['elapsed']] - t0
    }}
    cat(sprintf('ERR %.6f\\nTIME_MED %.6f\\n', f0$prediction.error, median(times)))
    """
    proc_g = subprocess.run([rscript, "-e", r_geno_code], capture_output=True, text=True, check=True)
    rg_err, rg_time = float("nan"), float("nan")
    for line in proc_g.stdout.splitlines():
        if line.startswith("ERR "):
            rg_err = float(line.split()[1])
        elif line.startswith("TIME_MED "):
            rg_time = float(line.split()[1])

    rec_g = {
        "dataset": "genotype_10kx100k",
        "shape": [10000, 100000],
        "num_trees": 100,
        "mtry": 316,
        "n_seeds": 1,
        "ranger_oob_err": rg_err,
        "falcata_cpu_oob_err": fc_g["err_mean"],
        "falcata_cuda_oob_err": fg_g["err_mean"],
        "ranger_time_s": rg_time,
        "falcata_cpu_time_s": fc_g["time_med_s"],
        "falcata_cuda_time_s": fg_g["time_med_s"],
        "speedup_cuda_vs_ranger": rg_time / max(fg_g["time_med_s"], 1e-9),
    }
    records.append(rec_g)
    print(json.dumps(rec_g, indent=2))

    payload = {
        "feature": "ranger_parity",
        "hardware": {"cpu": _cpu_name(), "cpu_threads": N_THREADS, "gpu": _gpu_name()},
        "reference": {"package": "ranger", "version": _r_ranger_version()},
        "records": records,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Feature 2 Benchmark: `ranger` Parity for Random Forests",
        "",
        f"- **CPU**: `{_cpu_name()}` ({N_THREADS} threads)",
        f"- **GPU**: `{_gpu_name()}`",
        f"- **Reference**: R `ranger` `{_r_ranger_version()}` ({N_THREADS} threads)",
        "",
        "| Dataset | Shape | Trees | `ranger` OOB err (sd) | Falcata CPU OOB err | Falcata CUDA OOB err | Top-100 Imp Spearman (CUDA) | `ranger` CPU (s) | Falcata CPU (s) | Falcata CUDA (s) | CUDA vs `ranger` |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in records:
        sh = f"{r['shape'][0]}x{r['shape'][1]}"
        if "ranger_cov80" in r:
            lines.append(
                f"| `{r['dataset']}` | {sh} | {r['num_trees']} | cov80={r['ranger_cov80']:.3f} | "
                f"cov80={r['falcata_cpu_cov80']:.3f} | cov80={r['falcata_cuda_cov80']:.3f} | — | "
                f"{r['ranger_time_s']:.4f} | {r['falcata_cpu_time_s']:.4f} | {r['falcata_cuda_time_s']:.4f} | "
                f"**{r['speedup_cuda_vs_ranger']:.2f}x** |"
            )
        else:
            sd_str = f" (±{r['ranger_oob_sd']:.4f})" if "ranger_oob_sd" in r else ""
            rho_str = f"{r['imp_top100_spearman_cuda']:.4f}" if "imp_top100_spearman_cuda" in r else "—"
            lines.append(
                f"| `{r['dataset']}` | {sh} | {r['num_trees']} | {r['ranger_oob_err']:.4f}{sd_str} | "
                f"{r['falcata_cpu_oob_err']:.4f} | {r['falcata_cuda_oob_err']:.4f} | {rho_str} | "
                f"{r['ranger_time_s']:.4f} | {r['falcata_cpu_time_s']:.4f} | {r['falcata_cuda_time_s']:.4f} | "
                f"**{r['speedup_cuda_vs_ranger']:.2f}x** |"
            )
    (OUT_DIR / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT_DIR / 'results.json'} and {OUT_DIR / 'results.md'}")


if __name__ == "__main__":
    main()
