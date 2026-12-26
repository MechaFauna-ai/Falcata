#!/usr/bin/env python3
# coding: utf-8
"""Benchmark for Feature 3: Boruta, Altmann, and Vita (Degenhardt et al. 2019 protocol) vs R ranger."""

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
from sklearn.datasets import load_breast_cancer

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


def _make_degenhardt_sim(n: int = 500, p: int = 200, n_true: int = 10, seed: int = 42):
    """Degenhardt, Seifert & Szymczak (2019) correlated-block + independent-noise omics design."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    # 5 correlated blocks around first 5 true features + 5 independent true features + p-10 noise
    for j in range(5):
        for c in range(1, 3):
            idx = n_true + j * 2 + (c - 1)
            if idx < p:
                X[:, idx] = 0.4 * X[:, j] + np.sqrt(1.0 - 0.16) * X[:, idx]
    coef = np.linspace(2.5, 1.2, n_true, dtype=np.float32) * np.array([1, -1] * (n_true // 2), dtype=np.float32)
    y = (X[:, :n_true] @ coef + rng.normal(scale=1.0, size=n)).astype(np.float32)
    return X, y, set(range(n_true))


def _sens_fdr(selected: set[int], truth: set[int]) -> tuple[float, float]:
    sens = len(selected & truth) / max(1, len(truth))
    fdr = len(selected - truth) / max(1, len(selected))
    return float(sens), float(fdr)


def _run_r_ranger_pvalues(
    X: np.ndarray, y: np.ndarray, method: str, n_trees: int, n_perm: int, n_runs: int = 3
) -> dict:
    rscript = RSCRIPT_BIN if os.path.exists(RSCRIPT_BIN) else shutil.which("Rscript")
    assert rscript is not None
    with tempfile.TemporaryDirectory() as td:
        xb = Path(td) / "x.bin"
        yb = Path(td) / "y.bin"
        np.ascontiguousarray(X, dtype=np.float64).tofile(xb)
        np.asarray(y, dtype=np.float64).tofile(yb)
        if method == "altmann":
            fit_call = f"fit <- ranger(y ~ ., data=df, num.trees={n_trees}L, importance='impurity', seed=42L, num.threads={N_THREADS}L)"
            call = f"p <- importance_pvalues(fit, method='altmann', num.permutations={n_perm}L, formula=y ~ ., data=df, num.threads={N_THREADS}L)[,'pvalue']"
        else:
            fit_call = f"fit <- ranger(y ~ ., data=df, num.trees={n_trees}L, importance='impurity_corrected', seed=42L, num.threads={N_THREADS}L)"
            call = "p <- importance_pvalues(fit, method='janitza')[,'pvalue']"
        r_code = f"""
        suppressPackageStartupMessages(library(ranger))
        x <- matrix(readBin('{xb}', 'double', n={X.size}), nrow={X.shape[0]}, ncol={X.shape[1]}, byrow=TRUE)
        colnames(x) <- paste0('V', seq_len(ncol(x)))
        df <- as.data.frame(x)
        df$y <- readBin('{yb}', 'double', n={y.size})
        # Warm-up
        {fit_call}
        {call}
        times <- numeric({n_runs}L)
        for (r in seq_len({n_runs}L)) {{
          t0 <- proc.time()[['elapsed']]
          {fit_call}
          {call}
          times[r] <- proc.time()[['elapsed']] - t0
        }}
        cat(sprintf('TIME_MED %.6f\\n', median(times)))
        cat('PVALS', paste(sprintf('%.8f', p), collapse=' '), '\\n')
        """
        proc = subprocess.run([rscript, "-e", r_code], capture_output=True, text=True, check=True)
        t_med = float("nan")
        pvals = np.ones(X.shape[1])
        for line in proc.stdout.splitlines():
            if line.startswith("TIME_MED "):
                t_med = float(line.split()[1])
            elif line.startswith("PVALS "):
                pvals = np.array([float(v) for v in line.split()[1:]], dtype=np.float64)
        return {"time_s": t_med, "pvals": pvals}


def main() -> None:
    print(f"Hardware: CPU={_cpu_name()} ({N_THREADS} threads), GPU={_gpu_name()}")
    records = []

    X_sim, y_sim, true_set = _make_degenhardt_sim(n=500, p=200, n_true=10, seed=42)
    # Warm up CUDA
    flc.select.altmann(X_sim[:, :20], y_sim, n_permutations=4, n_estimators=20, device="cuda")

    # 1. Altmann (n_permutations=100, n_estimators=500) on 500x200 Degenhardt design
    print("\n=== Altmann (500x200, 100 perms, 500 trees) ===")
    r_alt = _run_r_ranger_pvalues(X_sim, y_sim, "altmann", n_trees=500, n_perm=100, n_runs=3)
    r_sens, r_fdr = _sens_fdr(set(np.flatnonzero(r_alt["pvals"] <= 0.05).tolist()), true_set)

    for dev in ("cpu", "cuda"):
        times = []
        res = None
        for _ in range(3):
            t0 = time.perf_counter()
            res = flc.select.altmann(
                X_sim,
                y_sim,
                n_permutations=100,
                n_estimators=500,
                max_depth=7,
                seed=42,
                device=dev,
                num_threads=N_THREADS,
            )
            times.append(time.perf_counter() - t0)
        assert res is not None
        sel = set(np.flatnonzero(res.pvalue <= 0.05).tolist())
        sens, fdr = _sens_fdr(sel, true_set)
        rec = {
            "dataset": "degenhardt_500x200",
            "method": f"altmann_{dev}",
            "sensitivity": sens,
            "fdr": fdr,
            "time_s": float(statistics.median(times)),
            "ref_sensitivity": r_sens,
            "ref_fdr": r_fdr,
            "ref_time_s": r_alt["time_s"],
            "speedup_vs_ref": r_alt["time_s"] / max(float(statistics.median(times)), 1e-9),
        }
        records.append(rec)
        print(json.dumps(rec, indent=2))

    # 2. Boruta (max_runs=50, n_estimators=500) on 500x200 Degenhardt design
    print("\n=== Boruta (500x200, 50 runs, 500 trees) ===")
    for dev in ("cpu", "cuda"):
        times = []
        res_b = None
        for _ in range(3):
            t0 = time.perf_counter()
            res_b = flc.select.boruta(
                X_sim,
                y_sim,
                max_runs=50,
                p_value=0.01,
                n_estimators=500,
                max_depth=7,
                seed=42,
                device=dev,
                num_threads=N_THREADS,
            )
            times.append(time.perf_counter() - t0)
        assert res_b is not None
        sel = set(np.flatnonzero(res_b.support_).tolist())
        sens, fdr = _sens_fdr(sel, true_set)
        rec = {
            "dataset": "degenhardt_500x200",
            "method": f"boruta_{dev}",
            "sensitivity": sens,
            "fdr": fdr,
            "n_runs": res_b.n_runs,
            "time_s": float(statistics.median(times)),
        }
        records.append(rec)
        print(json.dumps(rec, indent=2))

    # 3. Vita / Janitza (2-fold CV permutation, 500 trees) on 500x200 Degenhardt design
    print("\n=== Vita / Janitza (500x200, 500 trees) ===")
    r_jan = _run_r_ranger_pvalues(X_sim, y_sim, "janitza", n_trees=500, n_perm=0, n_runs=5)
    rj_sens, rj_fdr = _sens_fdr(set(np.flatnonzero(r_jan["pvals"] <= 0.05).tolist()), true_set)
    for dev in ("cpu", "cuda"):
        times = []
        res_v = None
        for _ in range(3):
            t0 = time.perf_counter()
            res_v = flc.select.vita(
                X_sim, y_sim, n_folds=2, n_estimators=500, max_depth=7, seed=42, device=dev, num_threads=N_THREADS
            )
            times.append(time.perf_counter() - t0)
        assert res_v is not None
        sel = set(np.flatnonzero(res_v.pvalue <= 0.05).tolist())
        sens, fdr = _sens_fdr(sel, true_set)
        rec = {
            "dataset": "degenhardt_500x200",
            "method": f"vita_{dev}",
            "sensitivity": sens,
            "fdr": fdr,
            "time_s": float(statistics.median(times)),
            "ref_sensitivity": rj_sens,
            "ref_fdr": rj_fdr,
            "ref_time_s": r_jan["time_s"],
            "speedup_vs_ref": r_jan["time_s"] / max(float(statistics.median(times)), 1e-9),
        }
        records.append(rec)
        print(json.dumps(rec, indent=2))

    # 4. Real dataset: Breast Cancer (569x30) overlap vs ranger Altmann
    bc = load_breast_cancer()
    X_bc = bc.data.astype(np.float32)
    y_bc = bc.target.astype(np.int32)
    r_bc = _run_r_ranger_pvalues(X_bc, y_bc.astype(np.float64), "altmann", n_trees=500, n_perm=50, n_runs=3)
    f_bc = flc.select.altmann(X_bc, y_bc, task="binary", n_permutations=50, n_estimators=500, seed=42, device="cuda")
    s_r = set(np.flatnonzero(r_bc["pvals"] <= 0.05).tolist())
    s_f = set(np.flatnonzero(f_bc.pvalue <= 0.05).tolist())
    jaccard = len(s_r & s_f) / max(1, len(s_r | s_f))
    rec_bc = {
        "dataset": "breast_cancer_569x30",
        "method": "altmann_cuda_vs_ranger",
        "jaccard_selected": float(jaccard),
        "n_selected_falcata": len(s_f),
        "n_selected_ranger": len(s_r),
    }
    records.append(rec_bc)
    print(json.dumps(rec_bc, indent=2))

    payload = {
        "feature": "feature_selection",
        "hardware": {"cpu": _cpu_name(), "cpu_threads": N_THREADS, "gpu": _gpu_name()},
        "reference": {"package": "ranger", "env": RSCRIPT_BIN},
        "records": records,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Feature 3 Benchmark: Boruta, Altmann, and Vita (`falcata.select`)",
        "",
        f"- **CPU**: `{_cpu_name()}` ({N_THREADS} threads)",
        f"- **GPU**: `{_gpu_name()}`",
        f"- **Reference**: R `ranger::importance_pvalues` ({N_THREADS} threads)",
        "",
        "| Dataset | Method | Sensitivity | FDR | Falcata (s) | Reference (s) | Speedup |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in records:
        if "jaccard_selected" in r:
            continue
        rt = f"{r['ref_time_s']:.3f}" if "ref_time_s" in r else "—"
        sp = f"**{r['speedup_vs_ref']:.2f}x**" if "speedup_vs_ref" in r else "—"
        lines.append(
            f"| `{r['dataset']}` | `{r['method']}` | {r['sensitivity']:.2f} | {r['fdr']:.2f} | "
            f"{r['time_s']:.3f} | {rt} | {sp} |"
        )
    (OUT_DIR / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT_DIR / 'results.json'} and {OUT_DIR / 'results.md'}")


if __name__ == "__main__":
    main()
