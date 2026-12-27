#!/usr/bin/env python3
# coding: utf-8
"""Benchmark for Feature 9: Multi-label & multi-output (L=10..5,000 labels) vs XGBoost."""

import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score, f1_score

import falcata as flc

OUT_DIR = Path(__file__).resolve().parent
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


def _make_go_embeddings(n: int, d_emb: int, n_labels: int, seed: int):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d_emb)).astype(np.float32)
    # Sparse low-rank protein-function structure (typical GO term hierarchy)
    factors = rng.normal(size=(d_emb, 16)).astype(np.float32)
    loadings = rng.normal(scale=0.6, size=(16, n_labels)).astype(np.float32)
    logits = (X @ factors) @ loadings - 1.2
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -12, 12)))
    Y = (rng.random((n, n_labels)) < probs).astype(np.int32)
    # Guarantee at least 1 positive and 1 negative per column for clean AP scoring
    Y[0, :] = 1
    Y[1, :] = 0
    return X, Y


def _eval_ml(Y_true: np.ndarray, P_pred: np.ndarray) -> tuple[float, float, float]:
    Y_hat = (P_pred >= 0.5).astype(np.int32)
    micro_f1 = float(f1_score(Y_true, Y_hat, average="micro", zero_division=0))
    macro_f1 = float(f1_score(Y_true, Y_hat, average="macro", zero_division=0))
    # Average precision across columns that have both classes in Y_true
    valid = [j for j in range(Y_true.shape[1]) if 0 < Y_true[:, j].sum() < len(Y_true)]
    macro_ap = (
        float(np.mean([average_precision_score(Y_true[:, j], P_pred[:, j]) for j in valid])) if valid else float("nan")
    )
    return micro_f1, macro_f1, macro_ap


def main() -> None:
    print(f"Hardware: CPU={_cpu_name()} ({N_THREADS} threads), GPU={_gpu_name()}, XGBoost={xgb.__version__}")
    # Warm-up CUDA
    X0, Y0 = _make_go_embeddings(200, 16, 4, seed=0)
    flc.multilabel.MultiOutputFalcataClassifier(n_estimators=10, device="cuda").fit(X0, Y0)

    records = []

    # 1. Parity & accuracy on Yeast-like (2417x103, L=14) and Genbase-like (662x128, L=27)
    for name, n_tr, n_te, p, n_lbl, seed in (
        ("yeast_like_L14", 1800, 600, 103, 14, 10),
        ("genbase_like_L27", 500, 162, 128, 27, 20),
    ):
        X, Y = _make_go_embeddings(n_tr + n_te, p, n_lbl, seed)
        X_tr, Y_tr, X_te, Y_te = X[:n_tr], Y[:n_tr], X[n_tr:], Y[n_tr:]
        print(f"\n=== {name} ({n_tr}x{p}, L={n_lbl}) ===")

        # Falcata fit_many binary relevance (CPU & CUDA)
        for dev in ("cpu", "cuda"):
            t0 = time.perf_counter()
            m = flc.multilabel.MultiOutputFalcataClassifier(
                n_estimators=60, max_depth=4, learning_rate=0.1, seed=42, device=dev, num_threads=N_THREADS
            ).fit(X_tr, Y_tr)
            dt = time.perf_counter() - t0
            mi, ma, ap = _eval_ml(Y_te, m.predict_proba(X_te))
            rec = {
                "dataset": name,
                "n_labels": n_lbl,
                "method": f"falcata_fit_many_{dev}",
                "micro_f1": mi,
                "macro_f1": ma,
                "macro_ap": ap,
                "time_s": dt,
            }
            records.append(rec)
            print(json.dumps(rec))

        # Falcata Classifier Chain Ensemble (3 chains, CUDA)
        t0 = time.perf_counter()
        mc = flc.multilabel.FalcataClassifierChainEnsemble(
            n_chains=3, n_estimators=60, max_depth=4, learning_rate=0.1, seed=42, device="cuda"
        ).fit(X_tr, Y_tr)
        dt = time.perf_counter() - t0
        mi, ma, ap = _eval_ml(Y_te, mc.predict_proba(X_te))
        rec = {
            "dataset": name,
            "n_labels": n_lbl,
            "method": "falcata_chain_ens3_cuda",
            "micro_f1": mi,
            "macro_f1": ma,
            "macro_ap": ap,
            "time_s": dt,
        }
        records.append(rec)
        print(json.dumps(rec))

        # Falcata Vector-Leaf SketchBoost (CUDA)
        t0 = time.perf_counter()
        mv = flc.multilabel.VectorLeafMultiLabelClassifier(
            n_estimators=60,
            num_leaves=16,
            learning_rate=0.1,
            sketch_method="top_k",
            sketch_dim=min(12, n_lbl),
            seed=42,
            device="cuda",
        ).fit(X_tr, Y_tr)
        dt = time.perf_counter() - t0
        mi, ma, ap = _eval_ml(Y_te, mv.predict_proba(X_te))
        rec = {
            "dataset": name,
            "n_labels": n_lbl,
            "method": "falcata_vector_leaf_cuda",
            "micro_f1": mi,
            "macro_f1": ma,
            "macro_ap": ap,
            "time_s": dt,
        }
        records.append(rec)
        print(json.dumps(rec))

        # XGBoost per-label loop (CPU, 24 threads)
        t0 = time.perf_counter()
        P_xgb = np.empty((n_te, n_lbl), dtype=np.float64)
        for j in range(n_lbl):
            clf_x = xgb.XGBClassifier(
                n_estimators=60, max_depth=4, learning_rate=0.1, tree_method="hist", n_jobs=N_THREADS, random_state=42
            )
            clf_x.fit(X_tr, Y_tr[:, j])
            P_xgb[:, j] = clf_x.predict_proba(X_te)[:, 1]
        dt = time.perf_counter() - t0
        mi, ma, ap = _eval_ml(Y_te, P_xgb)
        rec = {
            "dataset": name,
            "n_labels": n_lbl,
            "method": "xgboost_loop_cpu",
            "micro_f1": mi,
            "macro_f1": ma,
            "macro_ap": ap,
            "time_s": dt,
        }
        records.append(rec)
        print(json.dumps(rec))

        # XGBoost vector-leaf multi_output_tree (CUDA)
        t0 = time.perf_counter()
        clf_xv = xgb.XGBClassifier(
            n_estimators=60,
            max_depth=4,
            learning_rate=0.1,
            tree_method="hist",
            device="cuda",
            multi_strategy="multi_output_tree",
            random_state=42,
        )
        clf_xv.fit(X_tr, Y_tr)
        dt = time.perf_counter() - t0
        P_xv = clf_xv.predict_proba(X_te)
        mi, ma, ap = _eval_ml(Y_te, P_xv)
        rec = {
            "dataset": name,
            "n_labels": n_lbl,
            "method": "xgboost_vector_leaf_cuda",
            "micro_f1": mi,
            "macro_f1": ma,
            "macro_ap": ap,
            "time_s": dt,
        }
        records.append(rec)
        print(json.dumps(rec))

    # 2. CAFA-style GO term scaling from L = 10 to L = 5,000 labels (n=1,500 proteins, d=64 embeddings)
    for n_lbl in (10, 100, 1000, 5000):
        X, Y = _make_go_embeddings(1500, 64, n_lbl, seed=500 + n_lbl)
        print(f"\n=== CAFA_GO_scaling (1500x64, L={n_lbl}, 50 rounds) ===")
        for dev in ("cpu", "cuda"):
            if dev == "cpu" and n_lbl > 1000:
                continue
            t0 = time.perf_counter()
            flc.fit_many(
                X,
                Y.astype(np.float32),
                learner="gbdt",
                tasks="binary",
                n_estimators=50,
                max_depth=3,
                learning_rate=0.1,
                device=dev,
                num_threads=N_THREADS,
                keep_models=False,
            )
            dt = time.perf_counter() - t0
            rec = {
                "dataset": f"cafa_go_L{n_lbl}",
                "n_labels": n_lbl,
                "method": f"falcata_fit_many_{dev}",
                "time_s": dt,
                "labels_per_sec": n_lbl / max(dt, 1e-9),
            }
            records.append(rec)
            print(json.dumps(rec))

    payload = {
        "feature": "multilabel_multioutput",
        "hardware": {"cpu": _cpu_name(), "cpu_threads": N_THREADS, "gpu": _gpu_name()},
        "reference": {"package": "xgboost", "version": xgb.__version__},
        "records": records,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Feature 9 Benchmark: Multi-Label & Multi-Output (`falcata.multilabel`)",
        "",
        "> **Data:** every dataset here is generated by the script. The names give the size they imitate (`yeast`, `genbase`, CAFA GO terms).",
        "",
        f"- **CPU**: `{_cpu_name()}` ({N_THREADS} threads)",
        f"- **GPU**: `{_gpu_name()}`",
        f"- **Reference**: `xgboost` `{xgb.__version__}`",
        "",
        "| Dataset | Labels | Method | Micro-F1 | Macro-F1 | Macro-AP | Time (s) |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for r in records:
        mi = f"{r['micro_f1']:.4f}" if "micro_f1" in r else "—"
        ma = f"{r['macro_f1']:.4f}" if "macro_f1" in r else "—"
        ap = f"{r['macro_ap']:.4f}" if "macro_ap" in r else "—"
        lines.append(
            f"| `{r['dataset']}` | {r['n_labels']} | `{r['method']}` | {mi} | {ma} | {ap} | {r['time_s']:.3f} |"
        )
    (OUT_DIR / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT_DIR / 'results.json'} and {OUT_DIR / 'results.md'}")


if __name__ == "__main__":
    main()
