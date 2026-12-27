# coding: utf-8
"""Tests for Feature 10: scDblFinder doublet detection engine parity (Falcata vs XGBoost + R wrapper syntax)."""

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import average_precision_score
from sklearn.neighbors import NearestNeighbors

import falcata as flc

HAS_CUDA = os.environ.get("TASK") == "cuda"
DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]
RSCRIPT_BIN = "/mnt/drive2/bio-audit-r-env/bin/Rscript"


def _simulate_scdblfinder_features(n_singlets: int = 1200, n_true_doublets: int = 120, n_pcs: int = 15, seed: int = 42):
    """Simulate a single-cell PCA + artificial doublets + scDblFinder neighborhood feature table."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=3.0, size=(5, n_pcs)).astype(np.float32)
    c_ids = rng.integers(0, 5, size=n_singlets)
    X_sing = centers[c_ids] + rng.normal(scale=0.9, size=(n_singlets, n_pcs)).astype(np.float32)

    # True heterotypic doublets = convex combination of cells from distinct clusters
    p1 = rng.integers(0, n_singlets, size=n_true_doublets)
    p2 = rng.integers(0, n_singlets, size=n_true_doublets)
    w = rng.uniform(0.35, 0.65, size=(n_true_doublets, 1)).astype(np.float32)
    X_dbl_true = w * X_sing[p1] + (1.0 - w) * X_sing[p2]

    X_real = np.vstack([X_sing, X_dbl_true])
    y_true_real = np.concatenate([np.zeros(n_singlets, dtype=np.int32), np.ones(n_true_doublets, dtype=np.int32)])

    # Generate artificial doublets from real cells (exact scDblFinder mechanism)
    n_art = n_singlets // 2
    a1 = rng.integers(0, len(X_real), size=n_art)
    a2 = rng.integers(0, len(X_real), size=n_art)
    X_art = 0.5 * (X_real[a1] + X_real[a2])

    X_all = np.vstack([X_real, X_art])
    is_art = np.concatenate([np.zeros(len(X_real), dtype=np.int32), np.ones(n_art, dtype=np.int32)])

    # Neighborhood doublet proportion features across k = 10, 20, 40 + PCs
    nn = NearestNeighbors(n_neighbors=41).fit(X_all)
    dists, idxs = nn.kneighbors(X_all)
    feats = [X_all]
    for k in (10, 20, 40):
        nbr_art = is_art[idxs[:, 1 : k + 1]]
        ratio = nbr_art.mean(axis=1, keepdims=True).astype(np.float32)
        w_inv = 1.0 / (dists[:, 1 : k + 1] + 1e-3)
        w_ratio = ((nbr_art * w_inv).sum(axis=1, keepdims=True) / w_inv.sum(axis=1, keepdims=True)).astype(np.float32)
        feats.extend([ratio, w_ratio])
    F = np.hstack(feats).astype(np.float32)
    return F, is_art, y_true_real, len(X_real)


def _run_iterative_scdblfinder(F: np.ndarray, is_art: np.ndarray, engine: str, device: str, n_iter: int = 3):
    """Exact scDblFinder iterative training loop: exclude high-scoring real cells each round."""
    n_real = int((is_art == 0).sum())
    keep = np.ones(len(F), dtype=bool)
    scores = np.zeros(len(F), dtype=np.float64)

    for _ in range(n_iter):
        X_tr = F[keep]
        y_tr = is_art[keep]
        if engine == "falcata":
            params = {
                "objective": "binary",
                "metric": "binary_logloss",
                "max_depth": 4,
                "num_leaves": 16,
                "learning_rate": 0.3,
                "bagging_fraction": 0.75,
                "bagging_freq": 1,
                "min_data_in_leaf": 5,
                "device_type": device,
                "seed": 42,
                "verbose": -1,
            }
            dtr = flc.Dataset(X_tr, label=y_tr, params={"device_type": device})
            bst = flc.train(params, dtr, num_boost_round=35)
            scores = np.asarray(bst.predict(F, device="cpu"), dtype=np.float64)
        else:
            import xgboost as xgb  # noqa: PLC0415

            dtr = xgb.DMatrix(X_tr, label=y_tr)
            bst = xgb.train(
                {
                    "objective": "binary:logistic",
                    "eval_metric": "logloss",
                    "max_depth": 4,
                    "eta": 0.3,
                    "subsample": 0.75,
                    "seed": 42,
                    "nthread": 4,
                },
                dtr,
                num_boost_round=35,
            )
            scores = np.asarray(bst.predict(xgb.DMatrix(F)), dtype=np.float64)

        # Exclude top likely real doublets (top 10% of real cells) from next training iteration
        real_scores = scores[:n_real]
        th = float(np.quantile(real_scores, 0.90))
        keep = np.ones(len(F), dtype=bool)
        keep[:n_real] = real_scores < th

    return scores[:n_real]


@pytest.mark.parametrize("device", DEVICES)
def test_scdblfinder_iterative_auprc_parity_vs_xgboost(device: str) -> None:
    """Falcata matches XGBoost AUPRC within noise on the scDblFinder iterative doublet-scoring loop."""
    pytest.importorskip("xgboost")
    F, is_art, y_true_real, _ = _simulate_scdblfinder_features(n_singlets=1200, n_true_doublets=120, seed=42)
    s_xgb = _run_iterative_scdblfinder(F, is_art, engine="xgboost", device="cpu")
    s_flc = _run_iterative_scdblfinder(F, is_art, engine="falcata", device=device)

    auprc_xgb = float(average_precision_score(y_true_real, s_xgb))
    auprc_flc = float(average_precision_score(y_true_real, s_flc))
    assert auprc_flc > 0.55
    assert abs(auprc_flc - auprc_xgb) < 0.08, f"AUPRC gap too wide: falcata={auprc_flc:.4f} vs xgb={auprc_xgb:.4f}"


def test_r_scdblfinder_wrapper_parses_cleanly() -> None:
    """Verify R-package/R/falcata.scdblfinder.R parses without syntax errors and defines expected functions."""
    r_file = Path(__file__).resolve().parents[2] / "R-package" / "R" / "falcata.scdblfinder.R"
    assert r_file.exists()
    rscript = RSCRIPT_BIN if os.path.exists(RSCRIPT_BIN) else shutil.which("Rscript")
    if rscript is None:
        pytest.skip("Rscript not installed")
    code = f"""
    env <- new.env()
    sys.source('{r_file}', envir=env)
    stopifnot(is.function(env$falcata.xgbtrain))
    stopifnot(is.function(env$falcata.use_in_scDblFinder))
    """
    subprocess.run([rscript, "-e", code], check=True)
