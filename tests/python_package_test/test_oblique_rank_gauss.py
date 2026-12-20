# coding: utf-8
"""Tests for PR 16: EmbeddedObliquePool v2 (native C++/CUDA monotone piecewise-linear RankGauss)."""

import os
import pickle

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import falcata as flc


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_oblique_pool_v2_rank_gauss_skewed_clamping_persistence_and_parity(device_type, tmp_path):
    """RankGauss clamps extreme outliers smoothly, matches CPU/CUDA/CSR/CSC/.txt/.falb/JSON, and preserves v1 compat."""
    if device_type == "cuda" and os.environ.get("TASK", "") != "cuda":
        pytest.skip("CUDA tests run under TASK=cuda")

    rng = np.random.default_rng(1601)
    n = 600
    # Col 0: heavy lognormal skew; Col 1: zero-inflated spiky sensor; Col 2: clean symmetric Gaussian; Col 3: binary 0/1
    x0 = np.exp(rng.normal(0.0, 2.0, size=n))
    x1 = np.where(rng.uniform(size=n) < 0.78, 0.0, np.exp(rng.normal(1.0, 1.5, size=n)))
    x2 = rng.normal(0.0, 1.0, size=n)
    x3 = rng.integers(0, 2, size=n).astype(np.float64)
    X = np.column_stack([x0, x1, x2, x3]).astype(np.float32)
    X[5, 0] = np.nan
    y = (np.log1p(x0) - 0.5 * np.log1p(x1) + 0.8 * x2 + rng.normal(scale=0.3, size=n)).astype(np.float64)

    # Auto mode activates RankGauss on cols 0 (heavy tail) and 1 (zero-inflated spiky), leaving binary col 3 linear!
    pool_auto = flc.ObliquePool(num_projections=32, density=(2.0, 3.0), seed=17, rank_gauss="auto")
    X_aug = pool_auto.fit_transform(X, y=y, supervised_fraction=0.5, ridge_lambda=5.0)
    assert pool_auto.has_rank_gauss_ is True
    assert pool_auto.rg_offsets_ is not None
    assert pool_auto.rg_offsets_[1] - pool_auto.rg_offsets_[0] >= 4  # skewed col 0
    assert pool_auto.rg_offsets_[2] - pool_auto.rg_offsets_[1] >= 4  # spiky col 1
    assert pool_auto.rg_offsets_[4] - pool_auto.rg_offsets_[3] == 0  # binary col 3 stays linear
    assert X_aug.shape == (n, 4 + 32)
    assert np.all(np.isfinite(X_aug[:, 4:]))

    # Extreme test-time outliers (1e12, -1e12, +inf, -inf, NaN) must clamp smoothly into finite [-3, +3] per term!
    X_te = X[:40].copy()
    X_te[0, 0] = 1e12
    X_te[1, 0] = -1e12
    X_te[2, 1] = np.inf
    X_te[3, 1] = -np.inf
    X_te[4, 0] = np.nan
    out_te = pool_auto.transform(X_te)
    assert np.all(np.isfinite(out_te[:, 4:]))
    # Clamping invariance: 1e12 and 1e18 on heavy-tailed col 0 produce identical projections!
    X_te2 = X_te.copy()
    X_te2[0, 0] = 1e18
    np.testing.assert_allclose(pool_auto.transform(X_te2)[:, 4:], out_te[:, 4:], rtol=1e-6, atol=1e-6)

    # JSON save/load & pickle round-trip parity.
    json_path = tmp_path / "rg_pool.json"
    pool_auto.save(json_path)
    pool_re = flc.ObliquePool.load(json_path)
    assert pool_re.has_rank_gauss_ is True
    np.testing.assert_allclose(pool_re.transform(X_te)[:, 4:], out_te[:, 4:], rtol=1e-6, atol=1e-6)
    pool_pk = pickle.loads(pickle.dumps(pool_auto))
    np.testing.assert_allclose(pool_pk.transform(X_te)[:, 4:], out_te[:, 4:], rtol=1e-6, atol=1e-6)

    # Embed inside Booster: CPU, CUDA, CSR, CSC, .txt, and .falb exact parity!
    bst = flc.train(
        {"objective": "regression", "num_leaves": 15, "verbose": -1, "num_threads": 2},
        flc.Dataset(X_aug, label=y),
        num_boost_round=15,
    )
    bst.set_oblique_pool(pool_auto)
    txt_model = bst.model_to_string()
    assert "oblique_pool:\nversion=2\n" in txt_model
    assert "rg_offsets=" in txt_model
    assert "rg_knots_x=" in txt_model
    assert "rg_knots_z=" in txt_model

    p_cpu = bst.predict(X_te, device="cpu")
    np.testing.assert_allclose(bst.predict(sparse.csr_matrix(X_te), device="cpu"), p_cpu, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(bst.predict(sparse.csc_matrix(X_te), device="cpu"), p_cpu, rtol=1e-5, atol=1e-5)
    if device_type == "cuda":
        np.testing.assert_allclose(bst.predict(X_te, device="cuda"), p_cpu, rtol=1e-4, atol=1e-4)

    falb = str(tmp_path / f"rg_v2_{device_type}.falb")
    txt_f = str(tmp_path / f"rg_v2_{device_type}.txt")
    bst.save_model(falb)
    bst.save_model(txt_f)
    bst_f = flc.Booster(model_file=falb)
    bst_t = flc.Booster(model_file=txt_f)
    assert bst_f.has_oblique_pool is True
    assert bst_t.has_oblique_pool is True
    np.testing.assert_allclose(bst_f.predict(X_te, device="cpu"), p_cpu, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(bst_t.predict(X_te, device="cpu"), p_cpu, rtol=1e-5, atol=1e-5)
    if device_type == "cuda":
        np.testing.assert_allclose(bst_f.predict(X_te, device="cuda"), p_cpu, rtol=1e-4, atol=1e-4)

    # Backward compatibility: rank_gauss=False still serializes as version=1 with zero rg_* fields!
    pool_v1 = flc.ObliquePool(num_projections=16, density=2.0, seed=17, rank_gauss=False)
    X_aug1 = pool_v1.fit_transform(X)
    assert pool_v1.has_rank_gauss_ is False
    bst1 = flc.train(
        {"objective": "regression", "num_leaves": 15, "verbose": -1, "num_threads": 2},
        flc.Dataset(X_aug1, label=y),
        num_boost_round=10,
    )
    bst1.set_oblique_pool(pool_v1)
    assert "oblique_pool:\nversion=1\n" in bst1.model_to_string()
    assert "rg_offsets=" not in bst1.model_to_string()


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_diverse_ensemble_oblique_rank_gauss_with_cats_and_na_summary(device_type):
    """End-to-end DiverseEnsemble with mixed categoricals, missing summary, FeaturePool, and RankGauss ObliquePool v2."""
    if device_type == "cuda" and os.environ.get("TASK", "") != "cuda":
        pytest.skip("CUDA tests run under TASK=cuda")

    rng = np.random.default_rng(1602)
    n = 450
    c0 = rng.integers(0, 6, size=n)
    x0 = np.exp(rng.normal(0.0, 2.2, size=n)).astype(np.float32)
    x1 = np.where(rng.uniform(size=n) < 0.75, 0.0, np.exp(rng.normal(0.5, 1.8, size=n))).astype(np.float32)
    x2 = rng.normal(size=n).astype(np.float32)
    x0[rng.uniform(size=n) < 0.05] = np.nan
    df = pd.DataFrame(
        {
            "cat0": pd.Categorical([f"g{v}" for v in c0]),
            "x0": x0,
            "x1": x1,
            "x2": x2,
        }
    )
    y = ((np.log1p(np.nan_to_num(x0)) - 0.5 * np.log1p(x1) + x2 + (c0 % 2)) > 1.5).astype(np.float32)

    ens = flc.DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=3,
        include_oblique=True,
        oblique_rank_gauss="auto",
        include_linear_trees=False,
        num_boost_round=15,
        early_stopping_rounds=0,
        base_params={"num_threads": 2} if device_type == "cpu" else {},
        device_type=device_type,
        seed=23,
    ).fit(df.iloc[:360], y[:360])
    assert ens.oblique_pool_ is not None
    assert ens.oblique_pool_.has_rank_gauss_ is True
    bst = ens.to_booster()
    X_te = df.iloc[360:].copy()
    p_cpu = bst.predict(X_te, device="cpu")
    np.testing.assert_allclose(ens.predict(X_te), p_cpu, rtol=1e-4, atol=1e-4)
    if device_type == "cuda":
        np.testing.assert_allclose(bst.predict(X_te, device="cuda"), p_cpu, rtol=1e-4, atol=1e-4)
