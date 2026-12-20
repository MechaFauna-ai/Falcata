# coding: utf-8
"""Tests for native C++ max_cat_bins high-cardinality categorical demotion and CUDA VRAM budgeting (#901)."""

import os

import numpy as np
import pandas as pd
import pytest

import falcata as flc

cuda_only = pytest.mark.skipif(
    os.getenv("TASK", "") != "cuda",
    reason="requires CUDA-enabled Falcata build (set TASK=cuda)",
)


def test_dataset_max_cat_bins_demotes_high_cardinality_natively():
    """C++ BinMapper::FindBin demotes categorical features exceeding max_cat_bins to <= max_bin numerical bins."""
    rng = np.random.default_rng(901)
    n = 1500
    hi = rng.integers(0, 600, size=n).astype(np.float32)
    lo = rng.integers(0, 20, size=n).astype(np.float32)
    x_num = rng.standard_normal(n).astype(np.float32)
    X = np.column_stack([hi, lo, x_num])
    y = ((hi < 200).astype(np.float32) + (lo < 5).astype(np.float32) + x_num > 0.5).astype(np.float32)

    ds_no_cap = flc.Dataset(
        X,
        label=y,
        categorical_feature=[0, 1],
        params={"max_bin": 255, "min_data_in_bin": 1, "max_cat_bins": 0, "device_type": "cpu"},
    ).construct()
    ds_capped = flc.Dataset(
        X,
        label=y,
        categorical_feature=[0, 1],
        params={"max_bin": 255, "min_data_in_bin": 1, "max_cat_bins": 256, "device_type": "cpu"},
    ).construct()

    assert ds_no_cap.feature_num_bin(0) > 256
    assert ds_capped.feature_num_bin(0) <= 255
    # Low-cardinality column remains an exact categorical feature untouched.
    assert ds_capped.feature_num_bin(1) == ds_no_cap.feature_num_bin(1)

    with pytest.raises(flc.basic.FalcataError, match="max_cat_bins"):
        flc.train({"objective": "binary", "max_cat_bins": 128, "verbose": -1}, ds_capped, num_boost_round=1)

    bst = flc.train(
        {"objective": "binary", "num_leaves": 15, "device_type": "cpu", "verbose": -1},
        ds_capped,
        num_boost_round=10,
    )
    preds = bst.predict(X[:50])
    assert preds.shape == (50,)
    assert np.all(np.isfinite(preds))


@cuda_only
def test_diverse_ensemble_unordered_high_card_cuda_parity():
    """Unordered pandas high-card categoricals use C++ max_cat_bins with exact Booster & compress parity."""
    rng = np.random.default_rng(2026)
    n_tr, n_te = 1200, 300
    n_tot = n_tr + n_te
    hi_ids = rng.integers(0, 600, size=n_tot)
    lo_ids = rng.integers(0, 24, size=n_tot)
    hi_effect = rng.normal(0.0, 1.2, size=600)
    lo_effect = rng.normal(0.0, 0.8, size=24)
    x_num = rng.standard_normal((n_tot, 4)).astype(np.float32)
    z = hi_effect[hi_ids] + lo_effect[lo_ids] + 0.7 * x_num[:, 0] - 0.5 * x_num[:, 1]
    y = (z + 0.5 * rng.standard_normal(n_tot) > 0.0).astype(np.float32)

    df = pd.DataFrame(
        {
            "hi_cat": pd.Categorical([f"h_{v}" for v in hi_ids], ordered=False),
            "lo_cat": pd.Categorical([f"l_{v}" for v in lo_ids], ordered=False),
            "x0": x_num[:, 0],
            "x1": x_num[:, 1],
            "x2": x_num[:, 2],
            "x3": x_num[:, 3],
        }
    )
    X_tr, X_te = df.iloc[:n_tr].reset_index(drop=True), df.iloc[n_tr:].reset_index(drop=True)
    y_tr = y[:n_tr]

    ens = flc.DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=3,
        num_boost_round=60,
        early_stopping_rounds=15,
        device_type="cuda",
        cat_ctr="auto",
        cat_high_card_threshold=256,
        seed=42,
    ).fit(X_tr, y_tr)

    assert ens.cat_ctr_applied_ is True
    p_ens = ens.predict(X_te)
    bst = ens.to_booster()
    p_bst = bst.predict(X_te)
    assert np.all(np.isfinite(p_ens))
    np.testing.assert_allclose(p_ens, p_bst, rtol=1e-6, atol=1e-6)

    comp = ens.compress("auto", X_sample=X_tr)
    p_comp = comp.predict(X_te)
    np.testing.assert_allclose(p_comp, p_ens, rtol=1e-5, atol=1e-5)
