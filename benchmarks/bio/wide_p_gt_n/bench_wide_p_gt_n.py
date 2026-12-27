#!/usr/bin/env python3
"""Feature 8 (p >> n ultra-wide omics) benchmark: Falcata CPU + CUDA vs ranger (24 threads).

Measures:
  1. Synthetic 500 x 500,000 methylation-scale matrix with 50 planted informative features
     (450k-850k methylation array regime): OOB/test MSE, recovery of planted features, and wall time
     against ranger 0.18.0 on 24 CPU cores.
  2. Scaling against mtry at fixed width (p = 20,000, n = 300; mtry = 50, 141, 500, 1000, 2000).
  3. Scaling against total width p at fixed mtry = 150 (n = 300; p = 5,000, 20,000, 100,000, 250,000).
  4. Out-of-core / chunked GPU column streaming vs resident GPU slab parity & timing.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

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
    return {
        "cpu_model": cpu_model,
        "cpu_threads": N_THREADS,
        "gpu_model": gpu_name,
        "falcata_version": getattr(flc, "__version__", "dev"),
        "ranger_version": ranger_ver,
    }


def _make_wide_dataset(n: int, p: int, n_planted: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    w = rng.choice([-1.0, 1.0], size=n_planted).astype(np.float32) * np.linspace(1.8, 0.7, n_planted, dtype=np.float32)
    y = (X[:, :n_planted] @ w + rng.normal(scale=1.0, size=n)).astype(np.float32)
    return X, y


def _bench_ranger(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    n_trees: int,
    mtry: int,
    n_planted: int,
    n_runs: int = 5,
) -> Dict[str, Any]:
    if not R_BIN.exists():
        return {"skipped": True}
    n_tr, p = X_tr.shape
    n_te = X_te.shape[0]
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        tr_bin = tdp / "xtr.bin"
        te_bin = tdp / "xte.bin"
        ytr_bin = tdp / "ytr.bin"
        yte_bin = tdp / "yte.bin"
        X_tr.astype(np.float32).tofile(tr_bin)
        X_te.astype(np.float32).tofile(te_bin)
        y_tr.astype(np.float64).tofile(ytr_bin)
        y_te.astype(np.float64).tofile(yte_bin)
        out_json = tdp / "ranger.json"
        r_script = f"""
suppressPackageStartupMessages(library(ranger))
xtr <- matrix(readBin("{tr_bin}", "numeric", n={n_tr * p}, size=4), nrow={n_tr}, ncol={p}, byrow=TRUE)
xte <- matrix(readBin("{te_bin}", "numeric", n={n_te * p}, size=4), nrow={n_te}, ncol={p}, byrow=TRUE)
colnames(xtr) <- paste0("V", seq_len(ncol(xtr)))
colnames(xte) <- colnames(xtr)
ytr <- readBin("{ytr_bin}", "numeric", n={n_tr}, size=8)
yte <- readBin("{yte_bin}", "numeric", n={n_te}, size=8)
invisible(ranger(x=xtr, y=ytr, num.trees={n_trees}, mtry={mtry}, min.node.size=5,
                 importance="impurity", num.threads={N_THREADS}, seed=42))
times <- numeric({n_runs})
for (r in 1:{n_runs}) {{
  t0 <- proc.time()[["elapsed"]]
  m <- ranger(x=xtr, y=ytr, num.trees={n_trees}, mtry={mtry}, min.node.size=5,
              importance="impurity", num.threads={N_THREADS}, seed=100 + r)
  times[r] <- proc.time()[["elapsed"]] - t0
}}
pred <- predict(m, data=xte)$predictions
mse <- mean((yte - pred)^2)
top_k <- order(m$variable.importance, decreasing=TRUE)[1:{n_planted * 2}]
rec <- sum(top_k <= {n_planted})
cat(sprintf('{{"train_median_s": %.6f, "test_mse": %.6f, "oob_mse": %.6f, "recovered_top2x": %d}}\\n',
            median(times), mse, m$prediction.error, rec), file="{out_json}")
"""
        r_path = tdp / "run.R"
        r_path.write_text(r_script, encoding="utf-8")
        subprocess.check_call([str(R_BIN), str(r_path)])
        return json.loads(out_json.read_text(encoding="utf-8"))


def _bench_falcata_rf(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    n_trees: int,
    mtry: int,
    n_planted: int,
    device: str,
    n_runs: int = 5,
    budget_mb: int | None = None,
) -> Dict[str, Any]:
    p = X_tr.shape[1]
    base_params = {
        "objective": "regression",
        "boosting": "rf",
        "learning_rate": 1.0,
        "num_leaves": 31,
        "max_depth": 8,
        "min_data_in_leaf": 5,
        "feature_pre_filter": False,
        "bagging_fraction": 0.632,
        "bagging_freq": 1,
        "feature_fraction_bynode": float(mtry) / float(p),
        "wide_bynode_histograms": True,
        "device_type": device,
        "num_threads": N_THREADS,
        "verbose": -1,
        "seed": 42,
    }
    old_env = os.environ.get("FALCATA_WIDE_GPU_COL_BUDGET_MB")
    try:
        if budget_mb is not None:
            os.environ["FALCATA_WIDE_GPU_COL_BUDGET_MB"] = str(budget_mb)
        # Pre-binned dataset for train-only timing + warmup
        t_bin0 = time.perf_counter()
        dtr = flc.Dataset(
            X_tr,
            label=y_tr,
            params={
                "device_type": device,
                "num_threads": N_THREADS,
                "min_data_in_leaf": 5,
                "feature_pre_filter": False,
            },
        ).construct()
        t_bin = time.perf_counter() - t_bin0
        _ = flc.train(base_params, dtr, num_boost_round=n_trees)

        train_times = []
        last_bst = None
        for r in range(n_runs):
            pr = dict(base_params, seed=100 + r)
            t0 = time.perf_counter()
            last_bst = flc.train(pr, dtr, num_boost_round=n_trees)
            train_times.append(time.perf_counter() - t0)
        assert last_bst is not None
        preds = last_bst.predict(X_te, device="cpu")
        mse = float(np.mean((y_te - preds) ** 2))
        imp = last_bst.feature_importance(importance_type="gain")
        top2x = set(np.argsort(imp)[-(n_planted * 2) :].tolist())
        rec = len(top2x.intersection(set(range(n_planted))))
        return {
            "bin_s": round(t_bin, 4),
            "train_median_s": round(float(np.median(train_times)), 4),
            "e2e_s": round(t_bin + float(np.median(train_times)), 4),
            "test_mse": round(mse, 4),
            "recovered_top2x": int(rec),
        }
    finally:
        if budget_mb is not None:
            if old_env is None:
                os.environ.pop("FALCATA_WIDE_GPU_COL_BUDGET_MB", None)
            else:
                os.environ["FALCATA_WIDE_GPU_COL_BUDGET_MB"] = old_env


def main() -> None:
    hw = _hardware_info()

    # 1. Headline benchmark: 500 x 500,000 methylation-scale (400 train / 100 test, 50 planted features)
    print("[wide] 1. Methylation-scale 500 x 500,000 (50 planted features, 100 trees, mtry=707)...")
    X500k, y500k = _make_wide_dataset(n=500, p=500000, n_planted=50, seed=2026)
    Xtr_500k, ytr_500k = X500k[:400], y500k[:400]
    Xte_500k, yte_500k = X500k[400:], y500k[400:]
    mtry_500k = int(round(np.sqrt(500000)))
    meth_500k = {
        "n_train": 400,
        "n_test": 100,
        "p": 500000,
        "mtry": mtry_500k,
        "n_planted": 50,
        "n_trees": 100,
        "falcata_rf_cpu": _bench_falcata_rf(
            Xtr_500k, ytr_500k, Xte_500k, yte_500k, n_trees=100, mtry=mtry_500k, n_planted=50, device="cpu", n_runs=5
        ),
        "falcata_rf_cuda_resident": _bench_falcata_rf(
            Xtr_500k, ytr_500k, Xte_500k, yte_500k, n_trees=100, mtry=mtry_500k, n_planted=50, device="cuda", n_runs=5
        ),
        "falcata_rf_cuda_streaming": _bench_falcata_rf(
            Xtr_500k,
            ytr_500k,
            Xte_500k,
            yte_500k,
            n_trees=100,
            mtry=mtry_500k,
            n_planted=50,
            device="cuda",
            n_runs=5,
            budget_mb=0,
        ),
        "ranger_cpu_24t": _bench_ranger(
            Xtr_500k, ytr_500k, Xte_500k, yte_500k, n_trees=100, mtry=mtry_500k, n_planted=50, n_runs=3
        ),
    }
    del X500k, Xtr_500k, Xte_500k
    print("  500x500k:", json.dumps(meth_500k, indent=2))

    # 2. Scaling with mtry at fixed width p = 20,000 (n = 300, 100 trees)
    print("[wide] 2. Scaling with mtry at fixed p = 20,000...")
    X20k, y20k = _make_wide_dataset(n=400, p=20000, n_planted=10, seed=42)
    mtry_scaling: List[Dict[str, Any]] = []
    for mtry in [50, 141, 500, 1000, 2000]:
        row = {
            "p": 20000,
            "mtry": mtry,
            "falcata_cpu_s": _bench_falcata_rf(
                X20k[:300], y20k[:300], X20k[300:], y20k[300:], n_trees=100, mtry=mtry, n_planted=10, device="cpu"
            )["train_median_s"],
            "falcata_cuda_s": _bench_falcata_rf(
                X20k[:300], y20k[:300], X20k[300:], y20k[300:], n_trees=100, mtry=mtry, n_planted=10, device="cuda"
            )["train_median_s"],
            "ranger_cpu_s": _bench_ranger(
                X20k[:300], y20k[:300], X20k[300:], y20k[300:], n_trees=100, mtry=mtry, n_planted=10
            ).get("train_median_s"),
        }
        mtry_scaling.append(row)
        print(" ", row)
    del X20k

    # 3. Scaling with total width p at fixed mtry = 150 (n = 300, 100 trees)
    print("[wide] 3. Scaling with total width p at fixed mtry = 150...")
    width_scaling: List[Dict[str, Any]] = []
    for p in [5000, 20000, 100000, 250000]:
        Xw, yw = _make_wide_dataset(n=400, p=p, n_planted=10, seed=7)
        row = {
            "p": p,
            "mtry": 150,
            "falcata_cpu_s": _bench_falcata_rf(
                Xw[:300], yw[:300], Xw[300:], yw[300:], n_trees=100, mtry=150, n_planted=10, device="cpu"
            )["train_median_s"],
            "falcata_cuda_s": _bench_falcata_rf(
                Xw[:300], yw[:300], Xw[300:], yw[300:], n_trees=100, mtry=150, n_planted=10, device="cuda"
            )["train_median_s"],
            "ranger_cpu_s": _bench_ranger(
                Xw[:300], yw[:300], Xw[300:], yw[300:], n_trees=100, mtry=150, n_planted=10, n_runs=3
            ).get("train_median_s"),
        }
        width_scaling.append(row)
        print(" ", row)
        del Xw

    payload = {
        "hardware": hw,
        "methylation_500x500k": meth_500k,
        "mtry_scaling_p20k": mtry_scaling,
        "width_scaling_mtry150": width_scaling,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(payload, indent=4) + "\n", encoding="utf-8")

    lines = [
        "# Feature 8: Ultra-Wide (`p >> n`) Omics Benchmark",
        "",
        f"- **CPU:** {hw['cpu_model']} ({hw['cpu_threads']} threads)",
        f"- **GPU:** {hw['gpu_model']}",
        f"- **Versions:** Falcata `{hw['falcata_version']}`, `ranger {hw['ranger_version']}`",
        "",
        "## 1. Methylation-Scale Synthetic Benchmark (400 train / 100 test x 500,000 features, 50 planted, 100 trees, mtry=707)",
        "",
        "| Method | Train Median (s) | Bin (s) | Test MSE | Planted Recovered (top 100) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for k in ("falcata_rf_cpu", "falcata_rf_cuda_resident", "falcata_rf_cuda_streaming", "ranger_cpu_24t"):
        v = meth_500k[k]
        if v.get("skipped"):
            continue
        bin_s = f"{v['bin_s']:.4f}" if "bin_s" in v else "—"
        lines.append(
            f"| `{k}` | {v['train_median_s']:.4f} | {bin_s} | {v['test_mse']:.4f} | {v['recovered_top2x']}/50 |"
        )

    lines.extend(
        [
            "",
            "## 2. Training Time Scaling vs `mtry` at Fixed Width (`n=300, p=20,000`, 100 trees)",
            "",
            "| `mtry` | Falcata CPU (s) | Falcata CUDA (s) | `ranger` 24t (s) |",
            "| ---: | ---: | ---: | ---: |",
        ]
    )
    for r in mtry_scaling:
        lines.append(
            f"| {r['mtry']} | {r['falcata_cpu_s']:.4f} | {r['falcata_cuda_s']:.4f} | {r['ranger_cpu_s']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Training Time Scaling vs Total Width `p` at Fixed `mtry=150` (`n=300`, 100 trees)",
            "",
            "| Total Width `p` | Falcata CPU (s) | Falcata CUDA (s) | `ranger` 24t (s) |",
            "| ---: | ---: | ---: | ---: |",
        ]
    )
    for r in width_scaling:
        lines.append(f"| {r['p']:,} | {r['falcata_cpu_s']:.4f} | {r['falcata_cuda_s']:.4f} | {r['ranger_cpu_s']:.4f} |")

    (OUT_DIR / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'results.json'} and {OUT_DIR / 'results.md'}")


if __name__ == "__main__":
    main()
