"""CUDA training on a Dataset subset through the packed per-tree column view.

A subset's CUDAColumnData (CUDAColumnData::CopySubrow) did not carry the per-column sparse flags, which
SetCompactPackedColumnView reads: cv() on CUDA (its folds are subsets) segfaulted once the packed read served 8-bit
rows (#613, split_packed_read8); with nibble rows (max_bin <= 15) the same path was reachable before.

The full Dataset is trained on once first: its device columns are built on first use, and only a parent whose columns
are on the device makes CopySubrow build the folds from them. Without that, each fold builds its own column data
(CUDAColumnData::Init, which sets the flags) and the test passes with or without the fix.
"""

import numpy as np
import pytest

import falcata as flc

from .utils import BuildInfo


@pytest.mark.skipif(not BuildInfo.has_cuda, reason="the packed column view exists only on CUDA")
@pytest.mark.parametrize("max_bin", [15, 255])
@pytest.mark.parametrize("feature_fraction", [1.0, 0.5])
@pytest.mark.parametrize("orig_split_view", ["on", "off"])
def test_cv_folds_train_through_the_packed_view(max_bin, feature_fraction, orig_split_view):
    rng = np.random.default_rng(11)
    X = rng.normal(size=(1500, 12))
    y = X[:, 0] - 0.5 * X[:, 1] + rng.normal(size=1500) * 0.1
    params = {
        "device_type": "cuda",
        "objective": "regression",
        "verbose": -1,
        "max_bin": max_bin,
        "feature_fraction": feature_fraction,
        "deterministic": True,
        "cuda_plan": f"auto,orig_split_view:{orig_split_view}",
    }
    ds = flc.Dataset(X, y, params={"max_bin": max_bin}, free_raw_data=False)
    flc.train(params, ds, num_boost_round=1)  # puts the parent's columns on the device, so the folds copy from them
    res = flc.cv(params, ds, num_boost_round=5, nfold=3, stratified=False, shuffle=False, return_cvbooster=True)
    for booster in res["cvbooster"].boosters:
        assert np.all(np.isfinite(booster.predict(X)))


@pytest.mark.skipif(not BuildInfo.has_cuda, reason="requires CUDA")
@pytest.mark.parametrize("max_bin", [15, 255])
def test_orig_split_view_bit_identical_and_deferred_classic_fallback(max_bin):
    """orig_split_view:on matches orig_split_view:off bit-for-bit, and the deferred slot-metadata
    upload inside EnsureClassicColumnView works when a classic tail triggers."""
    rng = np.random.default_rng(17)
    X = rng.normal(size=(4000, 24)).astype(np.float32)
    y = (X[:, 0] * 1.3 - X[:, 1] * 0.7 + rng.normal(size=4000) * 0.2).astype(np.float32)
    base = {
        "device_type": "cuda",
        "objective": "regression",
        "verbose": -1,
        "max_bin": max_bin,
        "feature_fraction": 0.5,
        "num_leaves": 31,
        "max_depth": 6,
        "deterministic": True,
        "seed": 7,
    }
    ds = flc.Dataset(X, y, params={"max_bin": max_bin, "verbose": -1}).construct()
    m_on = flc.train({**base, "cuda_plan": "auto,orig_split_view:on"}, ds, num_boost_round=10)
    m_off = flc.train({**base, "cuda_plan": "auto,orig_split_view:off"}, ds, num_boost_round=10)
    m_classic = flc.train(
        {**base, "cuda_plan": "auto,orig_split_view:off,hybrid:off"}, ds, num_boost_round=10
    )
    np.testing.assert_array_equal(m_on.predict(X), m_off.predict(X))
    np.testing.assert_array_equal(m_on.predict(X), m_classic.predict(X))
