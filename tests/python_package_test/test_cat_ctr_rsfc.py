# coding: utf-8
"""Tests for PR 15: EmbeddedCatCTRPool v3 (k-way RSFC Random Subset Feature Compression, CPU & CUDA)."""

import os
import pickle

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import falcata as flc


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_cat_ctr_v3_rsfc_3way_xor_binary_all_numeric_and_persistence(device_type, tmp_path):
    """RSFC discovers a pure 3-way binary XOR signature with 0 categoricals, exact CPU/CUDA/.falb/CSR parity."""
    if device_type == "cuda" and os.environ.get("TASK", "") != "cuda":
        pytest.skip("CUDA tests run under TASK=cuda")

    rng = np.random.default_rng(1501)
    n = 900
    # 6 binary 0/1 columns (like NATICUSdroid); y is driven by exact 3-way XOR of cols 0, 1, 2!
    # Every 1-way marginal is ~0.5 (pure noise marginally), while the 3-way tuple (b0, b1, b2) has huge signal!
    X = rng.integers(0, 2, size=(n, 6)).astype(np.float32)
    xor3 = X[:, 0].astype(int) ^ X[:, 1].astype(int) ^ X[:, 2].astype(int)
    prob = np.where(xor3 == 1, 0.90, 0.10)
    y = (rng.uniform(size=n) < prob).astype(np.float64)
    fids = (np.arange(n) % 5).astype(np.uint8)

    pool = flc.CatCTRPool(max_rsfc_specs=6, rsfc_min_gain=0.05, priors=(1.0, 10.0), seed=42)
    X_aug = pool.fit_transform(X, y, categorical_cols=[], fold_ids=fids, copy_orig=True, dtype=np.float32)
    assert pool.is_fitted_ is True
    assert pool.num_rsfc_specs_ >= 1
    assert pool.num_specs_ == pool.num_rsfc_specs_
    assert X_aug.shape == (n, 6 + pool.num_ctr_features_)
    assert np.all(np.isfinite(X_aug[:, 6:]))

    txt = pool.to_string()
    assert "version=3\n" in txt
    assert "rsfc_spec_offsets=" in txt
    assert "col_bin_offsets=" in txt

    # Text & pickle round-trip parity.
    p_re = flc.CatCTRPool.from_string(txt)
    assert p_re.num_rsfc_specs_ == pool.num_rsfc_specs_
    X_te = rng.integers(0, 2, size=(40, 6)).astype(np.float32)
    X_te[0, 0] = np.nan
    np.testing.assert_allclose(p_re.transform(X_te, copy_orig=False), pool.transform(X_te, copy_orig=False), atol=1e-6)
    p_pk = pickle.loads(pickle.dumps(pool))
    np.testing.assert_allclose(p_pk.transform(X_te, copy_orig=False), pool.transform(X_te, copy_orig=False), atol=1e-6)

    # Embed inside Booster: CPU, CUDA, CSR, CSC, .txt, and .falb exact parity!
    bst = flc.train(
        {"objective": "binary", "num_leaves": 15, "verbose": -1, "num_threads": 2},
        flc.Dataset(X_aug, label=y),
        num_boost_round=15,
    )
    bst.set_cat_ctr_pool(pool)
    p_cpu = bst.predict(X_te, device="cpu")
    np.testing.assert_allclose(bst.predict(sparse.csr_matrix(X_te), device="cpu"), p_cpu, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(bst.predict(sparse.csc_matrix(X_te), device="cpu"), p_cpu, rtol=1e-5, atol=1e-5)
    if device_type == "cuda":
        np.testing.assert_allclose(bst.predict(X_te, device="cuda"), p_cpu, rtol=1e-4, atol=1e-4)

    falb = str(tmp_path / f"rsfc_v3_{device_type}.falb")
    txt_m = str(tmp_path / f"rsfc_v3_{device_type}.txt")
    bst.save_model(falb)
    bst.save_model(txt_m)
    bst_f = flc.Booster(model_file=falb)
    bst_t = flc.Booster(model_file=txt_m)
    assert bst_f.has_cat_ctr_pool is True
    assert bst_t.has_cat_ctr_pool is True
    np.testing.assert_allclose(bst_f.predict(X_te, device="cpu"), p_cpu, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(bst_t.predict(X_te, device="cpu"), p_cpu, rtol=1e-5, atol=1e-5)
    if device_type == "cuda":
        np.testing.assert_allclose(bst_f.predict(X_te, device="cuda"), p_cpu, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_cat_ctr_v3_rsfc_continuous_quantiles_fold_clean_and_multiclass(device_type):
    """RSFC quantile-binned continuous numerics must be strictly fold-clean, float32/64 identical, and work on multiclass."""
    if device_type == "cuda" and os.environ.get("TASK", "") != "cuda":
        pytest.skip("CUDA tests run under TASK=cuda")

    rng = np.random.default_rng(1502)
    n = 800
    # 4 continuous numerics where sign(x0 * x1 * x2) drives a 3-way non-linear target!
    X = rng.normal(size=(n, 4)).astype(np.float64)
    prod3 = X[:, 0] * X[:, 1] * X[:, 2]
    y_reg = (5.0 * np.sign(prod3) + rng.normal(scale=0.5, size=n)).astype(np.float64)
    fids = (np.arange(n) % 4).astype(np.uint8)

    pool_a = flc.CatCTRPool(max_rsfc_specs=4, rsfc_min_gain=0.05, priors=(10.0,), seed=7)
    out_a = pool_a.fit_transform(X, y_reg, categorical_cols=[], fold_ids=fids, copy_orig=False, dtype=np.float32)
    assert pool_a.is_fitted_ is True
    assert pool_a.num_rsfc_specs_ >= 1

    # Fold-clean OOF test: perturb fold-0 labels AND fold-0 features (leaving row 0 untouched) -> row 0 OOF is unchanged!
    X_mut = X.copy()
    y_mut = y_reg.copy()
    other_f0 = (fids == 0) & (np.arange(n) != 0)
    X_mut[other_f0, 0] += 25.0
    y_mut[other_f0] = 100.0
    pool_b = flc.CatCTRPool(max_rsfc_specs=4, rsfc_min_gain=0.05, priors=(10.0,), seed=7)
    out_b = pool_b.fit_transform(X_mut, y_mut, categorical_cols=[], fold_ids=fids, copy_orig=False, dtype=np.float32)
    assert pool_b.num_specs_ == pool_a.num_specs_
    # If the exact same spec set was selected, row 0's OOF values must match bit-for-bit!
    if "rsfc_spec_cols=" in pool_a.to_string():
        s_a = [ln for ln in pool_a.to_string().splitlines() if ln.startswith("rsfc_spec_cols=")][0]
        s_b = [ln for ln in pool_b.to_string().splitlines() if ln.startswith("rsfc_spec_cols=")][0]
        if s_a == s_b:
            np.testing.assert_allclose(out_a[0], out_b[0], rtol=1e-6, atol=1e-6)

    # Exact float64 vs float32 transform parity!
    X_te = rng.normal(size=(30, 4)).astype(np.float64)
    X_te[0, 1] = np.nan
    np.testing.assert_array_equal(
        pool_a.transform(X_te, copy_orig=False, dtype=np.float32),
        pool_a.transform(X_te.astype(np.float32), copy_orig=False, dtype=np.float32),
    )

    # Multiclass (3 classes) mixed categorical + continuous RSFC inside DiverseEnsemble on CPU & CUDA!
    c0 = rng.integers(0, 6, size=n)
    df = pd.DataFrame(
        {
            "c0": pd.Categorical([f"c{v}" for v in c0], categories=[f"c{i}" for i in range(6)]),
            "x0": X[:, 0].astype(np.float32),
            "x1": X[:, 1].astype(np.float32),
            "x2": X[:, 2].astype(np.float32),
        }
    )
    y_mc = np.where(prod3 > 0.3, 2, np.where(prod3 < -0.3, 0, 1)).astype(np.int32)
    ens = flc.DiverseEnsemble(
        task="multiclass",
        num_class=3,
        preset="fast",
        nfold=3,
        cat_ctr=True,
        cat_ctr_rsfc=True,
        feature_interactions=False,
        groupby_aggs=False,
        include_oblique=False,
        num_boost_round=15,
        early_stopping_rounds=0,
        base_params={"num_threads": 2} if device_type == "cpu" else {},
        device_type=device_type,
        seed=9,
    ).fit(df.iloc[:650], y_mc[:650])
    assert ens.cat_ctr_applied_ is True
    assert ens.cat_ctr_pool_ is not None
    assert ens.cat_ctr_pool_.num_rsfc_specs_ >= 1
    bst = ens.to_booster()
    p_cpu = bst.predict(df.iloc[650:], device="cpu")
    np.testing.assert_allclose(ens.predict(df.iloc[650:]), p_cpu, rtol=1e-4, atol=1e-4)
    if device_type == "cuda":
        np.testing.assert_allclose(bst.predict(df.iloc[650:], device="cuda"), p_cpu, rtol=1e-4, atol=1e-4)


def test_cat_ctr_v3_pure_noise_returns_unfitted_and_validation_rejects_malformed():
    """RSFC-only on pure noise must return is_fitted_ == False; malformed v3 strings must be rejected."""
    rng = np.random.default_rng(1503)
    X_noise = rng.normal(size=(300, 5)).astype(np.float32)
    y_noise = rng.normal(size=300).astype(np.float64)
    p_none = flc.CatCTRPool(max_rsfc_specs=6, rsfc_min_gain=0.10, seed=1)
    out = p_none.fit_transform(X_noise, y_noise, categorical_cols=[], copy_orig=True)
    assert p_none.is_fitted_ is False
    assert out.shape == X_noise.shape

    # Ensure v1/v2 pools without RSFC STILL serialize as version=1 / version=2 (zero breaking change!).
    X_cat = np.column_stack([rng.integers(0, 5, size=200), rng.normal(size=200)]).astype(np.float32)
    p_v1 = flc.CatCTRPool(max_order=1, max_rsfc_specs=0)
    p_v1.fit_transform(X_cat, rng.normal(size=200), categorical_cols=[0])
    assert "version=1\n" in p_v1.to_string()
    assert p_v1.num_rsfc_specs_ == 0

    # Malformed v3 text (missing rsfc_spec_cols) must raise FalcataError.
    bad_v3 = (
        "cat_ctr_pool:\nversion=3\nnum_raw_features=3\nnum_specs=1\nnum_targets=1\n"
        "global_priors=0.5\npriors=10\nspec_col0=-1\nspec_col1=-1\n"
        "rsfc_spec_offsets=0 2\ncol_bin_offsets=0 0 0 0\ncol_bin_edges=\n"
        "table_offsets=0 0\ntable_keys=\ntable_counts=\ntable_sums=\nend of cat_ctr_pool\n"
    )
    with pytest.raises(flc.basic.FalcataError, match="missing required v3"):
        flc.CatCTRPool.from_string(bad_v3)
