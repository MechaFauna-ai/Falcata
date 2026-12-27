# coding: utf-8
"""Regression tests for CUDA non-blocking stream ordering in multi-slot ensemble training.

Exercises concurrent CUDAEnsembleTrainer slots running on cudaStreamNonBlocking across
heterogeneous member configs (varying num_leaves, max_depth, max_cat_threshold,
extra_trees, cat_random_search, quant_train_renew_leaf, max_bin > 256) with raw
categorical and numerical features so ResetConfig, EnsureHybridLevelCapacity,
AllocateCatVectorsKernel, InitCUDARandomKernel, LaunchSyncBestSplitForLeafKernel,
LaunchFindBestFromAllSplitsKernel, BatchConstructCatBitsetsKernel,
RenewDiscretizedTreeLeavesKernel, and ReadCategoricalRecordOneCopy execute cleanly
without stream-0 races, and match a single-slot reference run.
"""

import os

import numpy as np
import pandas as pd
import pytest

import falcata as flc
from falcata.diverse_ensemble import ModelSpec

_REQUIRES_CUDA = pytest.mark.skipif(
    os.environ.get("TASK", "") != "cuda",
    reason="CUDA test requires TASK=cuda",
)


def _make_mixed_cat_dataset(n_rows: int = 2400, seed: int = 123):
    rng = np.random.default_rng(seed)
    data = {}
    for j in range(6):
        data[f"num_{j}"] = rng.normal(size=n_rows).astype(np.float32)
    # Introduce NaNs in numeric columns to exercise na_as_missing + forward/reverse scans
    data["num_0"][rng.random(n_rows) < 0.05] = np.nan
    for c in range(10):
        card = 6 + (c % 5) * 10  # cardinalities 6..46 -> both one-hot and partition cat splits
        codes = rng.integers(0, card, size=n_rows)
        data[f"cat_{c}"] = pd.Series([f"v_{v}" for v in codes], dtype="category")
    X = pd.DataFrame(data)
    logit = (
        0.9 * np.nan_to_num(data["num_0"])
        - 0.7 * data["num_1"]
        + 0.6 * (X["cat_0"].cat.codes.to_numpy() % 3 == 0).astype(np.float32)
        - 0.7 * (X["cat_3"].cat.codes.to_numpy() % 4 == 1).astype(np.float32)
        + rng.normal(scale=0.5, size=n_rows)
    )
    y = (logit > np.median(logit)).astype(np.float32)
    return X, y


@_REQUIRES_CUDA
@pytest.mark.parametrize("use_quantized_grad", [True, False])
def test_cuda_multislot_heterogeneous_categorical_stream_safety(use_quantized_grad, monkeypatch):
    """Stress multi-slot CUDAEnsembleTrainer ResetConfig + level growth + cat thresholds."""
    X, y = _make_mixed_cat_dataset(n_rows=2000, seed=7)
    X_tr, y_tr = X.iloc[:1600].reset_index(drop=True), y[:1600]
    X_te, y_te = X.iloc[1600:].reset_index(drop=True), y[1600:]

    specs = [
        ModelSpec(
            name="shallow_depth_cat",
            params={
                "num_leaves": 31,
                "max_depth": 5,
                "max_cat_threshold": 8,
                "learning_rate": 0.1,
                "extra_trees": False,
            },
        ),
        ModelSpec(
            name="wide_cat_et",
            params={
                "num_leaves": 127,
                "max_depth": 6,
                "max_cat_threshold": 32,
                "learning_rate": 0.08,
                "extra_trees": True,
                "cat_random_search": 8,
            },
        ),
        ModelSpec(
            name="deep_cat",
            params={
                "num_leaves": 255,
                "max_cat_threshold": 16,
                "learning_rate": 0.06,
                "path_smooth": 2.0,
            },
        ),
        ModelSpec(
            name="deep_cat_l1",
            params={
                "num_leaves": 63,
                "max_cat_threshold": 24,
                "lambda_l1": 0.5,
                "learning_rate": 0.08,
            },
        ),
    ]

    base_params = {
        "max_bin": 511,
        "use_quantized_grad": use_quantized_grad,
        "deterministic": True,
    }
    if use_quantized_grad:
        base_params["quant_train_renew_leaf"] = True

    def _fit_and_predict():
        ens = flc.DiverseEnsemble(
            task="binary",
            preset="fast",
            specs=specs,
            nfold=3,
            num_boost_round=40,
            early_stopping_rounds=20,
            device_type="cuda",
            seed=42,
            base_params=base_params,
            cat_ctr=False,
            include_oblique=False,
            include_linear_trees=False,
            feature_interactions=False,
            groupby_aggs=False,
            promote_binary_cats=False,
        )
        ens.fit(X_tr, y_tr)
        return ens.predict(X_te)

    # Multi-slot concurrent execution on cudaStreamNonBlocking
    preds_multi = _fit_and_predict()
    assert preds_multi.shape == (len(X_te),)
    assert np.all(np.isfinite(preds_multi))
    assert np.all((preds_multi >= 0.0) & (preds_multi <= 1.0))

    # Compare against serialized 1-slot execution to catch silent race corruption
    monkeypatch.setenv("FALCATA_ENSEMBLE_SLOTS", "1")
    preds_single = _fit_and_predict()
    np.testing.assert_allclose(preds_multi, preds_single, rtol=1e-4, atol=1e-4)

    # Verify the model actually learned the signal (not degenerate/corrupted trees)
    acc = float(np.mean((preds_multi >= 0.5) == (y_te >= 0.5)))
    assert acc > 0.72, f"Expected accuracy > 0.72, got {acc:.4f}"
