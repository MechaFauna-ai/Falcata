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
    n = 1200
    # 4 continuous numerics where sign(x0 * x1 * x2) drives a 3-way non-linear target!
    X = rng.normal(size=(n, 4)).astype(np.float64)
    prod3 = X[:, 0] * X[:, 1] * X[:, 2]
    y_reg = (5.0 * np.sign(prod3) + rng.normal(scale=0.5, size=n)).astype(np.float64)
    fids = (np.arange(n) % 4).astype(np.uint8)

    pool_a = flc.CatCTRPool(max_rsfc_specs=4, rsfc_min_gain=0.05, priors=(10.0,), seed=7)
    pool_a.fit_transform(X, y_reg, categorical_cols=[], fold_ids=fids, copy_orig=False, dtype=np.float32)
    assert pool_a.is_fitted_ is True
    assert pool_a.num_rsfc_specs_ >= 1

    # Unconditional fold-clean OOF test on exactly 3 columns (only 1 possible 3-way subset: [0, 1, 2]):
    # 1) Perturb fold-0 continuous features + labels (leaving row 0 untouched) -> row 0 OOF matches bit-for-bit!
    #    Use rsfc_min_gain=0.0 so the single 3-column subset (0, 1, 2) is pinned even under huge fold-0 shifts.
    X3 = X[:, :3].copy()
    pool_3a = flc.CatCTRPool(max_rsfc_specs=4, rsfc_min_gain=0.0, priors=(10.0,), seed=7)
    out_3a = pool_3a.fit_transform(X3, y_reg, categorical_cols=[], fold_ids=fids, copy_orig=False, dtype=np.float32)
    assert pool_3a.num_rsfc_specs_ == 1
    assert "rsfc_spec_cols=0 1 2\n" in pool_3a.to_string()

    X3_mut = X3.copy()
    y3_mut = y_reg.copy()
    other_f0 = (fids == 0) & (np.arange(n) != 0)
    X3_mut[other_f0, 0] += 25.0
    y3_mut[other_f0] = -3.0 * y3_mut[other_f0]
    pool_3b = flc.CatCTRPool(max_rsfc_specs=4, rsfc_min_gain=0.0, priors=(10.0,), seed=7)
    out_3b = pool_3b.fit_transform(
        X3_mut, y3_mut, categorical_cols=[], fold_ids=fids, copy_orig=False, dtype=np.float32
    )
    assert pool_3b.num_rsfc_specs_ == 1
    assert "rsfc_spec_cols=0 1 2\n" in pool_3b.to_string()
    np.testing.assert_array_equal(out_3a[0], out_3b[0])

    # 2) Discrete-to-binned transition inside fold 0 (8 distinct integers -> 9th level in fold 0):
    #    fold-0 complement is identical, so untouched row 0 OOF must remain bit-for-bit identical!
    X_disc = np.column_stack(
        [
            rng.integers(0, 8, size=n).astype(np.float64),
            rng.integers(0, 2, size=n).astype(np.float64),
            rng.integers(0, 2, size=n).astype(np.float64),
        ]
    )
    y_disc = (((X_disc[:, 0].astype(int) & 1) ^ X_disc[:, 1].astype(int) ^ X_disc[:, 2].astype(int)) == 1).astype(
        np.float64
    )
    p_da = flc.CatCTRPool(max_rsfc_specs=4, rsfc_min_gain=0.05, priors=(10.0,), seed=11)
    out_da = p_da.fit_transform(X_disc, y_disc, categorical_cols=[], fold_ids=fids, copy_orig=False, dtype=np.float32)
    assert p_da.num_rsfc_specs_ == 1
    X_disc_mut = X_disc.copy()
    # Introduce a 9th integer level exclusively on another row in fold 0!
    f0_other_idx = np.where((fids == 0) & (np.arange(n) != 0))[0][0]
    X_disc_mut[f0_other_idx, 0] = 8.0
    p_db = flc.CatCTRPool(max_rsfc_specs=4, rsfc_min_gain=0.05, priors=(10.0,), seed=11)
    out_db = p_db.fit_transform(
        X_disc_mut, y_disc, categorical_cols=[], fold_ids=fids, copy_orig=False, dtype=np.float32
    )
    assert p_db.num_rsfc_specs_ == 1
    np.testing.assert_array_equal(out_da[0], out_db[0])

    # Exact float64 vs float32 transform parity (including inf/-inf/NaN)!
    X_te = rng.normal(size=(30, 4)).astype(np.float64)
    X_te[0, 1] = np.nan
    X_te[1, 0] = np.inf
    X_te[2, 2] = -np.inf
    X_te[3, 0] = 1e300  # overflows float32 -> inf -> missing code 0 on both float64 & float32!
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
    y_mc = np.where(prod3 > 0.05, 2, np.where(prod3 < -0.05, 0, 1)).astype(np.int32)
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
    ).fit(df.iloc[:1000], y_mc[:1000])
    assert ens.cat_ctr_applied_ is True
    assert ens.cat_ctr_pool_ is not None
    assert ens.cat_ctr_pool_.num_rsfc_specs_ >= 1
    bst = ens.to_booster()
    p_cpu = bst.predict(df.iloc[1000:], device="cpu")
    np.testing.assert_allclose(ens.predict(df.iloc[1000:]), p_cpu, rtol=1e-4, atol=1e-4)
    if device_type == "cuda":
        np.testing.assert_allclose(bst.predict(df.iloc[1000:], device="cuda"), p_cpu, rtol=1e-4, atol=1e-4)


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

    # Malformed v3 text (missing rsfc_spec_cols, empty global_priors=, or zero RSFC specs) must raise FalcataError.
    bad_v3 = (
        "cat_ctr_pool:\nversion=3\nnum_raw_features=3\nnum_specs=1\nnum_targets=1\n"
        "global_priors=0.5\npriors=10\nspec_col0=-1\nspec_col1=-1\n"
        "rsfc_spec_offsets=0 2\ncol_bin_offsets=0 0 0 0\ncol_bin_edges=\n"
        "table_offsets=0 0\ntable_keys=\ntable_counts=\ntable_sums=\nend of cat_ctr_pool\n"
    )
    with pytest.raises(flc.basic.FalcataError, match="missing required v3"):
        flc.CatCTRPool.from_string(bad_v3)

    bad_empty_gp = (
        "cat_ctr_pool:\nversion=3\nnum_raw_features=3\nnum_specs=1\nnum_targets=1\n"
        "global_priors=\npriors=10\nspec_col0=-1\nspec_col1=-1\n"
        "rsfc_spec_offsets=0 2\nrsfc_spec_cols=0 1\ncol_bin_offsets=0 0 0 0\ncol_bin_edges=\n"
        "table_offsets=0 0\ntable_keys=\ntable_counts=\ntable_sums=\nend of cat_ctr_pool\n"
    )
    with pytest.raises(flc.basic.FalcataError, match="global_priors size"):
        flc.CatCTRPool.from_string(bad_empty_gp)

    bad_no_rsfc_v3 = (
        "cat_ctr_pool:\nversion=3\nnum_raw_features=3\nnum_specs=1\nnum_targets=1\n"
        "global_priors=0.5\npriors=10\nspec_col0=0\nspec_col1=-1\n"
        "rsfc_spec_offsets=0 0\nrsfc_spec_cols=\ncol_bin_offsets=0 0 0 0\ncol_bin_edges=\n"
        "table_offsets=0 0\ntable_keys=\ntable_counts=\ntable_sums=\nend of cat_ctr_pool\n"
    )
    with pytest.raises(flc.basic.FalcataError, match="at least one non-empty RSFC spec"):
        flc.CatCTRPool.from_string(bad_no_rsfc_v3)

    # Verify v2 multiclass pool without RSFC still serializes as version=2 and round-trips cleanly.
    p_v2 = flc.CatCTRPool(max_order=1, max_rsfc_specs=0)
    p_v2.fit_transform(X_cat, rng.integers(0, 3, size=200), categorical_cols=[0], num_classes=3)
    txt_v2 = p_v2.to_string()
    assert "version=2\n" in txt_v2
    assert flc.CatCTRPool.from_string(txt_v2).to_string() == txt_v2

    # Unfitted pool clears metadata cleanly.
    assert p_none.categorical_cols_ == []
    assert p_none._pandas_categorical is None
    assert p_none._input_columns is None


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_cat_ctr_v3_rsfc_ots_zero_weight_cat_vocab_and_3stage_composition(device_type):
    """Test RSFC-only OTS, zero-weight invariance, unordered pandas category invariance, and full 3-stage composition."""
    if device_type == "cuda" and os.environ.get("TASK", "") != "cuda":
        pytest.skip("CUDA tests run under TASK=cuda")

    rng = np.random.default_rng(1504)
    n = 600
    # 1) RSFC-only OTS (fold_ids=None) + alternating label resilience + zero-weight row exclusion.
    X3 = rng.normal(size=(n, 3)).astype(np.float64)
    y_xor = (X3[:, 0] * X3[:, 1] * X3[:, 2] > 0.0).astype(np.float64)
    # Sort rows so labels strictly alternate 0, 1, 0, 1, ...
    pos_idx = np.where(y_xor == 1.0)[0]
    neg_idx = np.where(y_xor == 0.0)[0]
    m_pair = min(len(pos_idx), len(neg_idx))
    alt_idx = np.empty(2 * m_pair, dtype=int)
    alt_idx[0::2] = neg_idx[:m_pair]
    alt_idx[1::2] = pos_idx[:m_pair]
    X_alt = X3[alt_idx]
    y_alt = y_xor[alt_idx]
    p_ots = flc.CatCTRPool(max_rsfc_specs=4, rsfc_min_gain=0.05, priors=(10.0,), seed=3)
    out_ots = p_ots.fit_transform(X_alt, y_alt, categorical_cols=[], fold_ids=None, copy_orig=False)
    assert p_ots.is_fitted_ is True
    assert p_ots.num_rsfc_specs_ == 1
    assert np.all(np.isfinite(out_ots))

    # Zero-weight extreme outlier rows must not alter fitted quantile bin edges!
    X_zw = np.vstack([X_alt, np.full((80, 3), 1e6)])
    y_zw = np.concatenate([y_alt, np.ones(80)])
    w_zw = np.concatenate([np.ones(len(y_alt)), np.zeros(80)])
    p_zw = flc.CatCTRPool(max_rsfc_specs=4, rsfc_min_gain=0.05, priors=(10.0,), seed=3)
    p_zw.fit_transform(X_zw, y_zw, categorical_cols=[], sample_weight=w_zw, fold_ids=None, copy_orig=False)
    edges_a = [ln for ln in p_ots.to_string().splitlines() if ln.startswith("col_bin_edges=")][0]
    edges_b = [ln for ln in p_zw.to_string().splitlines() if ln.startswith("col_bin_edges=")][0]
    assert edges_a == edges_b

    # 2) RSFC-only unordered categorical hashing (max_order=0) preserves categorical semantics (no quantile binning)
    #    even for 10-level unordered categoricals when standard CatCTR is disabled.
    c0 = rng.integers(0, 10, size=n)
    c1 = rng.integers(0, 3, size=n)
    c2 = rng.integers(0, 3, size=n)
    y_cat = (((c0 % 2) ^ (c1 % 2) ^ (c2 % 2)) == 1).astype(np.float64)
    cats_a = [f"v{i}" for i in range(10)]
    cats_b = list(reversed(cats_a))
    df_a = pd.DataFrame(
        {
            "c0": pd.Categorical([f"v{v}" for v in c0], categories=cats_a),
            "c1": pd.Categorical([f"a{v}" for v in c1]),
            "c2": pd.Categorical([f"b{v}" for v in c2]),
        }
    )
    df_b = df_a.copy()
    df_b["c0"] = df_b["c0"].cat.reorder_categories(cats_b)
    p_ca = flc.CatCTRPool(max_order=0, max_rsfc_specs=4, rsfc_min_gain=0.05, priors=(10.0,), seed=5)
    p_cb = flc.CatCTRPool(max_order=0, max_rsfc_specs=4, rsfc_min_gain=0.05, priors=(10.0,), seed=5)
    out_ca = p_ca.fit_transform(df_a, y_cat, fold_ids=(np.arange(n) % 4).astype(np.uint8), copy_orig=False)
    out_cb = p_cb.fit_transform(df_b, y_cat, fold_ids=(np.arange(n) % 4).astype(np.uint8), copy_orig=False)
    assert p_ca.num_rsfc_specs_ == 1
    assert p_ca.num_specs_ == 1  # Zero 1-way/2-way specs!
    assert "col_bin_edges=\n" in p_ca.to_string()  # Unordered categorical was NOT quantile-binned!
    np.testing.assert_allclose(out_ca.to_numpy(), out_cb.to_numpy(), rtol=1e-6, atol=1e-6)

    # 3) Full 3-stage pipeline composition: CatCTR v3 (RSFC) + FeaturePool v2 + ObliquePool + linear_tree +
    #    pickle + lossless compression + CPU/CUDA parity!
    df_comp = pd.DataFrame(
        {
            "b0": rng.integers(0, 2, size=n).astype(np.float32),
            "b1": rng.integers(0, 2, size=n).astype(np.float32),
            "b2": rng.integers(0, 2, size=n).astype(np.float32),
            "x0": X3[:, 0].astype(np.float32),
            "x1": X3[:, 1].astype(np.float32),
            "x2": (X3[:, 0] - X3[:, 1] + rng.normal(scale=0.1, size=n)).astype(np.float32),
        }
    )
    y_comp = ((df_comp["b0"].astype(int) ^ df_comp["b1"].astype(int) ^ df_comp["b2"].astype(int)) == 1).astype(
        np.float32
    )
    ens = flc.DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=3,
        cat_ctr_rsfc=True,
        feature_interactions=True,
        groupby_aggs=False,
        include_oblique=True,
        include_linear_trees=True,
        num_boost_round=15,
        early_stopping_rounds=0,
        base_params={"num_threads": 2} if device_type == "cpu" else {},
        device_type=device_type,
        seed=17,
    ).fit(df_comp.iloc[:500], y_comp[:500])
    assert ens.cat_ctr_applied_ is True
    assert ens.cat_ctr_pool_ is not None
    assert ens.cat_ctr_pool_.num_rsfc_specs_ >= 1
    X_te_df = df_comp.iloc[500:]
    p_ens = ens.predict(X_te_df)
    p_ens_pk = pickle.loads(pickle.dumps(ens)).predict(X_te_df)
    np.testing.assert_allclose(p_ens_pk, p_ens, rtol=1e-5, atol=1e-5)

    # Single-Booster export + lossless compression + CPU/CUDA parity across all 3 embedded pools.
    ens_bst = flc.DiverseEnsemble(
        task="binary",
        preset="fast",
        nfold=3,
        cat_ctr_rsfc=True,
        feature_interactions=True,
        groupby_aggs=False,
        include_oblique=True,
        include_linear_trees=False,
        num_boost_round=15,
        early_stopping_rounds=0,
        base_params={"num_threads": 2} if device_type == "cpu" else {},
        device_type=device_type,
        seed=17,
    ).fit(df_comp.iloc[:500], y_comp[:500])
    assert ens_bst.cat_ctr_applied_ is True
    bst = ens_bst.to_booster()
    p_cpu = bst.predict(X_te_df, device="cpu")
    np.testing.assert_allclose(ens_bst.predict(X_te_df), p_cpu, rtol=1e-4, atol=1e-4)
    p_pk = pickle.loads(pickle.dumps(bst)).predict(X_te_df, device="cpu")
    np.testing.assert_allclose(p_pk, p_cpu, rtol=1e-5, atol=1e-5)
    bst_c = bst.compress("lossless-encoding")
    np.testing.assert_allclose(bst_c.predict(X_te_df, device="cpu"), p_cpu, rtol=1e-4, atol=1e-4)
    if device_type == "cuda":
        np.testing.assert_allclose(bst.predict(X_te_df, device="cuda"), p_cpu, rtol=1e-4, atol=1e-4)
